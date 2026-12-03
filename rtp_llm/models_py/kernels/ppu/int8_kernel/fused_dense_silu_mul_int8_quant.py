"""PPU quantization of dense SwiGLU activations in gate | up order."""

import torch
import triton
import triton.language as tl

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import _quantize_dense_row


_IS_PPU = is_ppu()


@triton.jit
def _fused_dense_silu_mul_int8_quant_kernel(gate_up, output, scales, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 4096)
    valid = cols < K
    gate_ptr = gate_up + row * (2 * K) + cols
    gate = tl.load(gate_ptr, valid, 0).to(tl.float32)
    up = tl.load(gate_ptr + K, valid, 0).to(tl.float32)
    activated = (gate / (1.0 + tl.exp(-gate))) * up
    rounded = activated.to(tl.bfloat16).to(tl.float32)
    q, scale = _quantize_dense_row(rounded)
    tl.store(output + row * K + cols, q, valid)
    tl.store(scales + row, scale)


def silu_mul_per_token_quant_int8_dense(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not _IS_PPU
        or gate_up.device.type != "cuda"
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or gate_up.shape[1] != 6144
        or not gate_up.is_contiguous()
    ):
        raise ValueError("Dense SiLU INT8 fusion requires contiguous PPU BF16 [M, 6144]")

    rows = gate_up.shape[0]
    q = gate_up.new_empty((rows, 3072), dtype=torch.int8)
    scale = gate_up.new_empty((rows, 1), dtype=torch.float32)
    if rows:
        _fused_dense_silu_mul_int8_quant_kernel[(rows,)](
            gate_up, q, scale, K=3072, num_warps=8, num_stages=1
        )
    return q, scale
