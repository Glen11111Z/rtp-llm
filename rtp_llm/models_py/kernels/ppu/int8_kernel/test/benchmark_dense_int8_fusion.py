"""Benchmark fused INT8 producers and the complete Linear on PPU.

Manual experiment harness for launch-parameter selection. It never changes
production defaults; a candidate is only promoted by a separate code change
after numerical, graph and multi-stream checks plus stable timing wins.
"""

import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
from unittest.mock import patch

import torch

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.int8_kernel.test.test_dense_int8_fusion import (
    comparison_metrics,
)


def measure(operation, warmup, iterations):
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    begin = time.perf_counter()
    for _ in range(iterations):
        operation()
    submitted = time.perf_counter()
    stop.record()
    stop.synchronize()
    finished = time.perf_counter()
    return {
        "device_ms": start.elapsed_time(stop) / iterations,
        "host_submit_ms": (submitted - begin) * 1000 / iterations,
        "host_complete_ms": (finished - begin) * 1000 / iterations,
    }


def revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        text=True, capture_output=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def candidates(warps, stages):
    yield {"label": "default", "warps": None, "stages": None}
    for warps_value in warps:
        for stages_value in stages:
            if (warps_value, stages_value) == (None, None):
                continue
            yield {
                "label": f"w{warps_value}s{stages_value}",
                "warps": warps_value,
                "stages": stages_value,
            }


def build_case(rows, operation, k_override):
    from rtp_llm.models_py.kernels.ppu.int8_kernel import (
        fused_dense_silu_mul_int8_quant,
        fused_rmsnorm_int8_quant,
    )
    from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import per_token_quant_int8
    from rtp_llm.models_py.modules.base import FusedSiluAndMul, RMSNorm
    from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
        PpuInt8DeepGemmLinearFast as PpuInt8DeepGemmLinear,
    )

    args = {"device": "cuda", "dtype": torch.bfloat16}
    if operation == "silu":
        k = 3072 if k_override is None else k_override
        n = 1024
        x = torch.randn(rows, 2 * k, **args)
        x[:, :k] *= 6
        x[:, k:] += 2
        activation = FusedSiluAndMul()
        baseline_activation = lambda: activation(x)
        launcher = fused_dense_silu_mul_int8_quant._launch_dense_silu
        fused_quant = fused_dense_silu_mul_int8_quant.silu_mul_per_token_quant_int8_dense
        pre_q = torch.empty((rows, k), dtype=torch.int8, **{"device": "cuda"})
        pre_scale = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    else:
        k = 1024 if k_override is None else k_override
        n = 4096 if operation == "attention_norm" else 6144
        x = torch.randn(rows, k, **args)
        gamma = torch.linspace(0.05, 2.0, k, **args)
        norm = RMSNorm(gamma, eps=1e-6)
        baseline_activation = lambda: norm(x)
        launcher = fused_rmsnorm_int8_quant._launch_dense_rmsnorm
        fused_quant = (
            lambda tensor, **kw: fused_rmsnorm_int8_quant
            .rmsnorm_per_token_quant_int8_dense(
                tensor, gamma, norm.variance_epsilon, **kw
            )
        )
        pre_q = torch.empty((rows, k), dtype=torch.int8, device="cuda")
        pre_scale = torch.empty((rows, 1), dtype=torch.float32, device="cuda")

    weight = torch.randint(-15, 16, (n, k), dtype=torch.int8, device=x.device)
    scale = torch.full((n, 1), 0.001, dtype=torch.float32, device=x.device)
    with patch.dict(os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"):
        linear = PpuInt8DeepGemmLinear(weight.reshape(k, n), scale)

    def quant(cfg):
        return fused_quant(x, num_warps=cfg["warps"], num_stages=cfg["stages"])

    def preallocated(cfg):
        if operation == "silu":
            launcher(
                x.view(rows, 2 * k), pre_q, pre_scale,
                num_warps=cfg["warps"], num_stages=cfg["stages"],
            )
        else:
            launcher(
                x.view(rows, k), gamma, pre_q, pre_scale,
                norm.variance_epsilon,
                num_warps=cfg["warps"], num_stages=cfg["stages"],
            )

    def complete(cfg):
        q, s = quant(cfg)
        return linear.forward_quantized(q, s, output_dtype=x.dtype)

    reference_q = per_token_quant_int8(baseline_activation())
    reference_y = linear(baseline_activation())

    def baseline_complete(_cfg=None):
        return linear(baseline_activation())

    return {
        "rows": rows,
        "operation": operation,
        "k": k,
        "n": n,
        "x": x,
        "reference_q": reference_q,
        "reference_y": reference_y,
        "quant": quant,
        "preallocated": preallocated,
        "complete": complete,
        "baseline_quant": lambda _cfg: per_token_quant_int8(baseline_activation()),
        "baseline_complete": baseline_complete,
    }


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        if not record["compiled"]:
            continue
        key = (
            record["operation"], record["M"], record["K"], record["N"],
            record["label"], record["warps"], record["stages"],
        )
        grouped[key].append(record)

    summary = []
    default_by_task = defaultdict(list)
    for key, entries in grouped.items():
        if key[4] == "default":
            for entry in entries:
                default_by_task[(key[0], key[1])].append(entry)
    default_median = {}
    for task, entries in default_by_task.items():
        for layer in ("activation_quant", "with_gemm", "activation_quant_prealloc"):
            samples = [
                entry[layer]["device_ms"] for entry in entries if layer in entry
            ]
            if samples:
                default_median[(task[0], task[1], layer)] = statistics.median(samples)

    for key, entries in sorted(grouped.items()):
        operation, rows, k, n, label, warps, stages = key
        row = {
            "operation": operation,
            "M": rows,
            "K": k,
            "N": n,
            "label": label,
            "warps": warps,
            "stages": stages,
            "rounds": len(entries),
        }
        for layer in ("activation_quant", "with_gemm", "activation_quant_prealloc"):
            samples = [
                entry[layer]["device_ms"] for entry in entries if layer in entry
            ]
            if not samples:
                continue
            row[f"{layer}_median_ms"] = statistics.median(samples)
            row[f"{layer}_p10_ms"] = percentile(samples, 0.1)
            row[f"{layer}_p90_ms"] = percentile(samples, 0.9)
            row[f"{layer}_stdev_ms"] = (
                statistics.stdev(samples) if len(samples) > 1 else 0.0
            )
            reference = default_median.get((operation, rows, layer))
            if reference and label != "default" and reference > 0:
                ratios = [
                    entry[layer]["device_ms"] / reference
                    for entry in entries if layer in entry
                ]
                row[f"{layer}_ratio_vs_default"] = statistics.median(ratios)
        summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Benchmark image reference or digest")
    parser.add_argument("--driver", help="PPU driver version")
    parser.add_argument("--commit", default=revision(), help="RTP-LLM source commit")
    parser.add_argument("--rows", type=int, nargs="+", default=[45, 512, 1520, 2279, 4096, 6133])
    parser.add_argument("--k", type=int, nargs="+", help="Override fused widths (K)")
    parser.add_argument("--warps", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--round-seed", type=int, default=20261204)
    parser.add_argument("--model-seed", type=int, default=8122)
    parser.add_argument("--preallocate", action="store_true")
    parser.add_argument("--output", type=Path, help="Also write JSON to this file")
    parser.add_argument("--csv", type=Path, help="CSV summary path (default: next to --output)")
    args = parser.parse_args()
    if not is_ppu():
        parser.error("benchmark requires a PPU runtime")
    if not args.commit:
        parser.error("--commit is required when the source Git metadata is unavailable")
    if args.warmup < 1 or args.iterations < 1 or args.rounds < 1 or min(args.rows) < 1:
        parser.error("rows, warmup, iterations and rounds must be positive")
    if any(value < 1 for value in args.warps + args.stages):
        parser.error("warps and stages must be positive")
    if args.k is not None and any(value < 1 for value in args.k):
        parser.error("K must be positive")

    import deep_gemm
    import flashinfer
    import triton

    configs = list(candidates(args.warps, args.stages))
    widths = args.k if args.k is not None else [None]
    tasks = [
        (operation, rows, width)
        for width in widths
        for operation in ("silu", "attention_norm", "mlp_norm")
        for rows in args.rows
    ]

    torch.manual_seed(args.model_seed)
    cases = {}
    case_errors = {}
    with torch.inference_mode():
        for operation, rows, width in tasks:
            try:
                cases[(operation, rows, width)] = build_case(rows, operation, width)
            except Exception as error:  # record unsupported GEMM/layout combinations
                case_errors[(operation, rows, width)] = repr(error)

    # Compile and validate every candidate before any timing.
    validation = {}
    for task, case in cases.items():
        operation = case["operation"]
        for cfg in configs:
            key = task + (cfg["label"],)
            if cfg["label"] == "default":
                quant_fn, complete_fn = case["baseline_quant"], case["baseline_complete"]
            else:
                quant_fn, complete_fn = case["quant"], case["complete"]
            try:
                q, scale = quant_fn(cfg)
                if cfg["label"] != "default":
                    errors = comparison_metrics(case["reference_q"], (q, scale))
                else:
                    errors = None
                y = complete_fn(cfg)
                validation[key] = {
                    "compiled": True,
                    "error_against_off": errors,
                    "gemm_exact": torch.equal(y, case["reference_y"]),
                }
            except Exception as error:
                validation[key] = {
                    "compiled": False,
                    "compile_error": repr(error),
                }

    records = []
    rng = random.Random(args.round_seed)
    with torch.inference_mode():
        for round_index in range(args.rounds):
            order = list(tasks)
            rng.shuffle(order)
            for order_index, task in enumerate(order):
                case = cases.get(task)
                if case is None:
                    continue
                operation, rows, width = task
                shuffled = list(configs)
                rng.shuffle(shuffled)
                for cfg in shuffled:
                    status = validation[task + (cfg["label"],)]
                    record = {
                        "round": round_index,
                        "order": order_index,
                        "operation": operation,
                        "M": rows,
                        "K": case["k"],
                        "N": case["n"],
                        "label": cfg["label"],
                        "warps": cfg["warps"],
                        "stages": cfg["stages"],
                        **status,
                    }
                    if not status["compiled"]:
                        records.append(record)
                        continue
                    if cfg["label"] == "default":
                        quant_fn, complete_fn = (
                            case["baseline_quant"], case["baseline_complete"]
                        )
                    else:
                        quant_fn, complete_fn = case["quant"], case["complete"]
                    try:
                        record["activation_quant"] = measure(
                            lambda: quant_fn(cfg), args.warmup, args.iterations
                        )
                        record["with_gemm"] = measure(
                            lambda: complete_fn(cfg), args.warmup, args.iterations
                        )
                        if args.preallocate and cfg["label"] != "default":
                            record["activation_quant_prealloc"] = measure(
                                lambda: case["preallocated"](cfg),
                                args.warmup, args.iterations,
                            )
                    except Exception as error:
                        record["compiled"] = False
                        record["compile_error"] = repr(error)
                    records.append(record)

    summary = summarize(records)
    artifact = {
        "commit": args.commit,
        "image": args.image,
        "driver": args.driver,
        "device": torch.cuda.get_device_name(),
        "runtime_cuda": torch.version.cuda,
        "versions": {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "flashinfer": flashinfer.__version__,
            "deep_gemm": getattr(deep_gemm, "__version__", None),
        },
        "configs": configs,
        "model_seed": args.model_seed,
        "round_seed": args.round_seed,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "rounds": args.rounds,
        "preallocate": args.preallocate,
        "case_errors": [
            {"operation": key[0], "M": key[1], "requested_k": key[2], "error": error}
            for key, error in case_errors.items()
        ],
        "summary": summary,
        "records": records,
    }
    result_json = json.dumps(artifact, allow_nan=False, indent=2)
    if args.output is not None:
        args.output.write_text(result_json + "\n")
    csv_path = args.csv or (args.output.with_suffix(".csv") if args.output else None)
    if csv_path is not None:
        fieldnames = []
        for row in summary:
            for field in row:
                if field not in fieldnames:
                    fieldnames.append(field)
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary)
    print(result_json)


if __name__ == "__main__":
    main()
