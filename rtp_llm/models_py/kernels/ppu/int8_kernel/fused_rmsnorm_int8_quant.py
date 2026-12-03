"""PPU RMSNorm with dense per-token INT8 quantization."""

import torch
import triton
import triton.language as tl

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import _quantize_dense_row


_IS_PPU = is_ppu()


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


def rmsnorm_per_token_quant_int8_dense(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not _IS_PPU
        or x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 1024
        or not x.is_contiguous()
    ):
        raise ValueError("RMSNorm INT8 fusion requires contiguous PPU BF16 [M, 1024]")
    if (
        weight.device != x.device
        or weight.dtype != torch.bfloat16
        or weight.shape != (1024,)
        or not weight.is_contiguous()
    ):
        raise ValueError("RMSNorm INT8 fusion requires contiguous BF16 gamma [1024] on x's device")

    rows = x.shape[0]
    q = x.new_empty((rows, 1024), dtype=torch.int8)
    scale = x.new_empty((rows, 1), dtype=torch.float32)
    if rows:
        _fused_rmsnorm_int8_quant_kernel[(rows,)](
            x, weight, q, scale, eps, K=1024, num_warps=4, num_stages=1
        )
    return q, scale
