"""PPU RMSNorm with dense per-token INT8 quantization."""

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from rtp_llm.device.device_type import is_ppu


_IS_PPU = is_ppu()


@triton.jit
def _quantize_dense_row(x):
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale = absmax / 127.0
    x_q = tl.clamp((x / absmax) * 127.0, -128.0, 127.0)
    x_q = tldevice.round(x_q).to(tl.int8)
    return x_q, scale

# PPU Triton resource boundary for a single normalized row. Wider rows fall
# back to the ordinary producer + per_token_quant_int8 path.
DENSE_FUSION_MAX_BLOCK = 8192


def dense_fusion_supported_width(width: int) -> bool:
    return 0 < width <= DENSE_FUSION_MAX_BLOCK


@triton.jit
def _fused_rmsnorm_int8_quant_kernel(x, gamma, output, scales, eps, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
    values = tl.load(x + row * K + cols).to(tl.float32)
    weights = tl.load(gamma + cols).to(tl.float32)
    mean_square = tl.sum(values * values, axis=0) / K
    normalized = (values * tl.rsqrt(mean_square + eps)) * weights
    rounded = normalized.to(tl.bfloat16).to(tl.float32)
    q, scale = _quantize_dense_row(rounded)
    tl.store(output + row * K + cols, q)
    tl.store(scales + row, scale)


@triton.jit
def _fused_rmsnorm_int8_quant_masked_kernel(
    x, gamma, output, scales, eps, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < K
    values = tl.load(x + row * K + cols, mask=valid, other=0.0).to(tl.float32)
    weights = tl.load(gamma + cols, mask=valid, other=0.0).to(tl.float32)
    mean_square = tl.sum(values * values, axis=0) / K
    normalized = (values * tl.rsqrt(mean_square + eps)) * weights
    rounded = normalized.to(tl.bfloat16).to(tl.float32)
    q, scale = _quantize_dense_row(rounded)
    tl.store(output + row * K + cols, q, mask=valid)
    tl.store(scales + row, scale)


def _resolve_launch(block: int, num_warps, num_stages) -> tuple[int, int]:
    warps = min(max(block // 256, 1), 8) if num_warps is None else int(num_warps)
    stages = 1 if num_stages is None else int(num_stages)
    if warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError(f"num_warps must be one of 1,2,4,8,16,32, got {num_warps}")
    if stages < 1:
        raise ValueError(f"num_stages must be positive, got {num_stages}")
    return warps, stages


def _launch_dense_rmsnorm(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    q_2d: torch.Tensor,
    scale_2d: torch.Tensor,
    eps: float,
    *,
    num_warps=None,
    num_stages=None,
) -> None:
    """Launch into caller-provided buffers (experiment/diagnostic entry)."""
    rows, width = x_2d.shape
    if rows == 0:
        return
    block = triton.next_power_of_2(width)
    warps, stages = _resolve_launch(block, num_warps, num_stages)
    if block == width:
        # Exact B1 fast path for the current 1024-wide hidden size.
        _fused_rmsnorm_int8_quant_kernel[(rows,)](
            x_2d, weight, q_2d, scale_2d, eps, K=width,
            num_warps=warps, num_stages=stages,
        )
    else:
        _fused_rmsnorm_int8_quant_masked_kernel[(rows,)](
            x_2d, weight, q_2d, scale_2d, eps, K=width, BLOCK=block,
            num_warps=warps, num_stages=stages,
        )


def rmsnorm_per_token_quant_int8_dense(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    num_warps=None,
    num_stages=None,
    out_q: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not _IS_PPU
        or x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or x.ndim < 1
        or not x.is_contiguous()
    ):
        raise ValueError("Dense RMSNorm INT8 fusion requires contiguous PPU BF16 [..., K]")

    width = x.shape[-1]
    if not dense_fusion_supported_width(width):
        raise ValueError(
            f"Dense RMSNorm INT8 fusion does not support width {width}"
        )
    if (
        weight.device != x.device
        or weight.dtype != torch.bfloat16
        or weight.shape != (width,)
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"Dense RMSNorm INT8 fusion requires contiguous BF16 gamma [{width}] "
            "on x's device"
        )

    if out_q is None:
        q = x.new_empty(x.shape, dtype=torch.int8)
        scale = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
    else:
        q, scale = out_q, out_scale
        if (
            q.dtype != torch.int8
            or q.shape != x.shape
            or q.device != x.device
            or not q.is_contiguous()
            or scale is None
            or scale.dtype != torch.float32
            or scale.shape != (*x.shape[:-1], 1)
            or scale.device != x.device
            or not scale.is_contiguous()
        ):
            raise ValueError(
                "rmsnorm_per_token_quant_int8_dense got incompatible out buffers"
            )
    if x.ndim == 2:
        x_2d, q_2d, scale_2d = x, q, scale
    else:
        x_2d = x.view(-1, width)
        q_2d = q.view(-1, width)
        scale_2d = scale.view(-1, 1)
    _launch_dense_rmsnorm(
        x_2d, weight, q_2d, scale_2d, eps,
        num_warps=num_warps, num_stages=num_stages,
    )
    return q, scale
