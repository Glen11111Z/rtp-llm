"""Benchmark the operator pair and complete Linear on the actual PPU runtime."""

import argparse
import json
import os
from pathlib import Path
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


def cases(rows, operation, warmup, iterations):
    from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_dense_silu_mul_int8_quant import (
        silu_mul_per_token_quant_int8_dense,
    )
    from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
        rmsnorm_per_token_quant_int8_dense,
    )
    from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import per_token_quant_int8
    from rtp_llm.models_py.modules.base import FusedSiluAndMul, RMSNorm
    from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear import (
        PpuInt8DeepGemmLinear,
    )

    args = {"device": "cuda", "dtype": torch.bfloat16}
    if operation == "silu":
        k, n = 3072, 1024
        x = torch.randn(rows, 2 * k, **args)
        x[:, :k] *= 6
        x[:, k:] += 2
        activation = FusedSiluAndMul()

        def baseline_activation():
            return activation(x)

        def fused_quant():
            return silu_mul_per_token_quant_int8_dense(x)
    else:
        k, n = 1024, 4096 if operation == "attention_norm" else 6144
        x = torch.randn(rows, k, **args)
        gamma = torch.linspace(0.05, 2.0, k, **args)
        norm = RMSNorm(gamma, eps=1e-6)

        def baseline_activation():
            return norm(x)

        def fused_quant():
            return rmsnorm_per_token_quant_int8_dense(x, gamma, norm.variance_epsilon)

    weight = torch.randint(-15, 16, (n, k), dtype=torch.int8, device=x.device)
    scale = torch.full((n, 1), 0.001, dtype=torch.float32, device=x.device)
    with patch.dict(
        os.environ,
        PPU_INT8_QUANT_FUSION="silu" if operation == "silu" else "norm",
        RTP_LLM_PPU_DEEPGEMM_WARMUP="skip",
    ):
        linear = PpuInt8DeepGemmLinear(weight.reshape(k, n), scale)

    def baseline_quant():
        return per_token_quant_int8(baseline_activation())

    def baseline_gemm():
        return linear(baseline_activation())

    def fused_gemm():
        if operation == "silu":
            return linear.forward_silu_and_mul_quantized(x)
        return linear.forward_rmsnorm_quantized(x, gamma, norm.variance_epsilon)

    reference_q = baseline_quant()
    candidate_q = fused_quant()
    reference_y = baseline_gemm()
    candidate_y = fused_gemm()
    if candidate_y is None:
        raise RuntimeError(f"Fused benchmark case {operation} fell back before launch")
    errors = comparison_metrics(reference_q, candidate_q)
    errors["int8_mismatch_fraction"] = errors["int8_mismatches"] / reference_q[0].numel()
    errors["gemm_max_abs"] = (reference_y.float() - candidate_y.float()).abs().max().item()
    errors["gemm_exact"] = torch.equal(reference_y, candidate_y)

    for mode, quant, complete in (
        ("off", baseline_quant, baseline_gemm),
        ("silu" if operation == "silu" else "norm", fused_quant, fused_gemm),
    ):
        yield {
            "operation": operation,
            "mode": mode,
            "M": rows,
            "K": k,
            "N": n,
            "activation_quant": measure(quant, warmup, iterations),
            "with_gemm": measure(complete, warmup, iterations),
            "error_against_off": errors if mode != "off" else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Benchmark image reference or digest")
    parser.add_argument("--driver", help="PPU driver version")
    parser.add_argument("--commit", default=revision(), help="RTP-LLM source commit")
    parser.add_argument("--rows", type=int, nargs="+", default=[45, 512, 1520, 2279, 4096, 6133])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=8122)
    parser.add_argument("--output", type=Path, help="Also write JSON to this file")
    args = parser.parse_args()
    if not is_ppu():
        parser.error("benchmark requires a PPU runtime")
    if not args.commit:
        parser.error("--commit is required when the source Git metadata is unavailable")
    if args.warmup < 1 or args.iterations < 1 or min(args.rows) < 1:
        parser.error("rows, warmup and iterations must be positive")

    import deep_gemm
    import flashinfer
    import triton

    torch.manual_seed(args.seed)
    with torch.inference_mode():
        results = [
            result
            for rows in args.rows
            for operation in ("silu", "attention_norm", "mlp_norm")
            for result in cases(rows, operation, args.warmup, args.iterations)
        ]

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
        "seed": args.seed,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "results": results,
    }
    result_json = json.dumps(artifact, allow_nan=False, indent=2)
    if args.output is not None:
        args.output.write_text(result_json + "\n")
    print(result_json)


if __name__ == "__main__":
    main()
