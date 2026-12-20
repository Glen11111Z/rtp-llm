"""Export deterministic Qwen3-0.6B PPU artifact for cross-version comparison.

Run one process per fixed checkout/weight set (B0, B1, C) with the same inputs.
The script only performs an offline prefill; it is not part of the serving path.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


def _sha256_file(path: Path, chunk=1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _source_hashes() -> dict:
    import rtp_llm.models_py.model_desc.qwen3 as qwen3
    import rtp_llm.models_py.modules.hybrid.causal_attention as causal_attention
    import rtp_llm.models_py.modules.hybrid.dense_mlp as dense_mlp
    import rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear as linear

    modules = {
        "qwen3.py": qwen3,
        "causal_attention.py": causal_attention,
        "dense_mlp.py": dense_mlp,
        "int8_deepgemm_linear.py": linear,
    }
    try:
        import rtp_llm.models_py.model_desc.qwen3_ppu_int8_fusion as fusion
        modules["qwen3_ppu_int8_fusion.py"] = fusion
    except ImportError:
        pass
    return {
        name: _sha256_file(Path(module.__file__).resolve())
        for name, module in modules.items()
    }


def _checkpoint_hashes(model_path: str) -> dict:
    root = Path(model_path)
    if not root.is_dir():
        return {"model_path": model_path, "files": {}}
    files = {}
    for name in ("config.json", "generation_config.json", "tokenizer.json"):
        path = root / name
        if path.is_file():
            files[name] = {
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
    for path in sorted(root.glob("*.safetensors")) + sorted(
        root.glob("*.safetensors.index.json")
    ):
        files[path.name] = {"size": path.stat().st_size, "sha256": _sha256_file(path)}
    return {"model_path": model_path, "files": files}


def _auto_model_class(tp_size: int, world_rank: int):
    """Build an AutoModel subclass with explicit parallelism before config build."""
    from rtp_llm.models_py.standalone.auto_model import AutoModel

    class _Configured(AutoModel):
        def _set_configs(self):
            super()._set_configs()
            pc = self.py_env_configs.parallelism_config
            pc.tp_size = tp_size
            pc.world_rank = world_rank
            pc.local_world_size = 1

    return _Configured


def _enable_capture(model) -> list[int]:
    layer_ids = list(model.layer_ids())
    model.config.hidden_state_capture_layer_ids = layer_ids
    model._init_capture_context(
        model._capture_canonical_layer, model._capture_canonical_final
    )
    return layer_ids


def run_dump(args) -> None:
    from rtp_llm.ops.compute_ops import PyModelInputs

    auto_class = _auto_model_class(args.tp_size, args.rank)
    auto = auto_class.from_pretrained(
        args.model_path,
        max_total_tokens=max(args.max_total_tokens, len(args.input_ids) + 8),
        tokens_per_block=64,
        stop_id_list=[],
    )
    model = auto.model
    layer_ids = _enable_capture(model)

    input_ids = torch.tensor(args.input_ids, dtype=torch.int32, device=auto.device)
    attention_inputs = auto._prepare_prefill_attention_inputs(len(args.input_ids))
    model_inputs = PyModelInputs(input_ids=input_ids, attention_inputs=attention_inputs)
    model_inputs.capture_hidden_states = True
    with torch.inference_mode():
        outputs = model.forward(model_inputs)

    packed = outputs.hidden_states
    hidden_width = model.config.hidden_size
    expected = (len(layer_ids) + 1) * hidden_width
    if packed.shape[-1] != expected:
        raise RuntimeError(
            f"captured width {packed.shape[-1]} != {expected}; "
            "hidden-state capture layout changed"
        )
    chunks = packed.reshape(*packed.shape[:-1], len(layer_ids) + 1, hidden_width)
    final_hidden = chunks[..., -1, :].contiguous()
    layers = chunks[..., :-1, :].permute(len(chunks.shape) - 2, 0, 1)

    lm_head = auto.lm_head_weight
    logits = torch.matmul(
        final_hidden.reshape(-1, hidden_width).to(lm_head.dtype), lm_head.t()
    ).float()
    next_token = int(torch.argmax(logits[-1]).item())

    meta = {
        "git_commit": _git_commit(),
        "source_root": str(Path.cwd()),
        "source_hashes": _source_hashes(),
        "checkpoint": _checkpoint_hashes(args.model_path),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": _package_version("triton"),
        "deep_gemm": _package_version("deep_gemm"),
        "dtype": str(auto.compute_dtype),
        "tp_size": args.tp_size,
        "rank": args.rank,
        "layer_ids": layer_ids,
        "hidden_width": hidden_width,
        "mode": os.environ.get("PPU_QWEN3_W8A8_KERNEL_FUSION", "off"),
        "quant_method": _quant_method(auto.model_config.quant_config),
        "seed": args.seed,
        "input_ids": args.input_ids,
        "max_total_tokens": args.max_total_tokens,
    }
    np.savez_compressed(
        args.output,
        input_ids=np.asarray(args.input_ids, dtype=np.int64),
        hidden_layers=layers.to(torch.float32).cpu().numpy(),
        final_hidden=final_hidden.to(torch.float32).cpu().numpy(),
        logits=logits.to(torch.float32).cpu().numpy(),
        next_token_id=np.asarray([next_token], dtype=np.int64),
        meta=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    print(json.dumps({"output": str(args.output), "meta": meta}, indent=2))


def _git_commit():
    import subprocess

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _package_version(name):
    try:
        module = __import__(name)
    except ImportError:
        return None
    return getattr(module, "__version__", None)


def _quant_method(config):
    get_method = getattr(config, "get_method", None)
    if not callable(get_method):
        return None
    try:
        return get_method()
    except Exception:
        return None


def _parse_ids(value):
    if value is None:
        return list(range(100, 132))
    return [int(item) for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Local checkpoint directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-ids", default=None, help="Comma separated token ids")
    parser.add_argument("--max-total-tokens", type=int, default=4096)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    args.input_ids = _parse_ids(args.input_ids)
    if not args.input_ids:
        parser.error("input ids must not be empty")
    if args.tp_size < 1 or not 0 <= args.rank < args.tp_size:
        parser.error("invalid tp-size/rank")
    if not torch.cuda.is_available():
        parser.error("dump requires the target accelerator runtime")
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_dump(args)


if __name__ == "__main__":
    main()
