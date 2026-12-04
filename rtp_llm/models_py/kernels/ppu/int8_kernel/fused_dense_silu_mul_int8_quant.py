"""PPU quantization of dense SwiGLU activations in gate | up order."""

import torch
import triton
import triton.language as tl

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import _quantize_dense_row
from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
    _resolve_launch,
    dense_fusion_supported_width,
)


_IS_PPU = is_ppu()


@triton.jit
def _fused_dense_silu_mul_int8_quant_kernel(
    gate_up,
    output,
    scales,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BF16_ROUND: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < K
    gate_ptr = gate_up + row * (2 * K) + cols
    gate = tl.load(gate_ptr, mask=valid, other=0.0)
    up = tl.load(gate_ptr + K, mask=valid, other=0.0)
    if BF16_ROUND:
        # FusedSiluAndMul falls back to bf16 torch ops when d is not a
        # multiple of the 16-byte vector width; round each step like it does.
        gate_bf = gate.to(tl.bfloat16)
        sig = (1.0 / (1.0 + tl.exp(-gate_bf.to(tl.float32)))).to(tl.bfloat16)
        activated = (sig * gate_bf).to(tl.bfloat16)
        activated = (activated * up.to(tl.bfloat16)).to(tl.bfloat16)
        rounded = activated.to(tl.float32)
    else:
        gate_f32 = gate.to(tl.float32)
        up_f32 = up.to(tl.float32)
        activated = (gate_f32 / (1.0 + tl.exp(-gate_f32))) * up_f32
        rounded = activated.to(tl.bfloat16).to(tl.float32)
    q, scale = _quantize_dense_row(rounded)
    tl.store(output + row * K + cols, q, mask=valid)
    tl.store(scales + row, scale)


def _launch_dense_silu(
    gate_up_2d: torch.Tensor,
    q_2d: torch.Tensor,
    scale_2d: torch.Tensor,
    *,
    num_warps=None,
    num_stages=None,
) -> None:
    """Launch into caller-provided buffers (experiment/diagnostic entry)."""
    rows, gate_up_width = gate_up_2d.shape
    if rows == 0:
        return
    width = gate_up_width // 2
    block = triton.next_power_of_2(width)
    warps, stages = _resolve_launch(block, num_warps, num_stages)
    # FusedSiluAndMul uses a vectorized flashinfer kernel (fp32 math) only
    # when d is a multiple of 16 bytes / element size.
    bf16_round = width % (16 // gate_up_2d.element_size()) != 0
    _fused_dense_silu_mul_int8_quant_kernel[(rows,)](
        gate_up_2d, q_2d, scale_2d, K=width, BLOCK=block, BF16_ROUND=bf16_round,
        num_warps=warps, num_stages=stages,
    )


def silu_mul_per_token_quant_int8_dense(
    gate_up: torch.Tensor,
    *,
    num_warps=None,
    num_stages=None,
    out_q: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not _IS_PPU
        or gate_up.device.type != "cuda"
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim < 1
        or not gate_up.is_contiguous()
    ):
        raise ValueError("Dense SiLU INT8 fusion requires contiguous PPU BF16 [..., 2K]")

    gate_up_width = gate_up.shape[-1]
    if gate_up_width == 0 or gate_up_width % 2:
        raise ValueError(
            f"Dense SiLU INT8 fusion requires an even last dimension, got {gate_up_width}"
        )
    width = gate_up_width // 2
    if not dense_fusion_supported_width(width):
        raise ValueError(f"Dense SiLU INT8 fusion does not support width {width}")

    if out_q is None:
        q = gate_up.new_empty((*gate_up.shape[:-1], width), dtype=torch.int8)
        scale = gate_up.new_empty((*gate_up.shape[:-1], 1), dtype=torch.float32)
    else:
        q, scale = out_q, out_scale
        if (
            q.dtype != torch.int8
            or q.shape != (*gate_up.shape[:-1], width)
            or q.device != gate_up.device
            or not q.is_contiguous()
            or scale is None
            or scale.dtype != torch.float32
            or scale.shape != (*gate_up.shape[:-1], 1)
            or scale.device != gate_up.device
            or not scale.is_contiguous()
        ):
            raise ValueError(
                "silu_mul_per_token_quant_int8_dense got incompatible out buffers"
            )
    if gate_up.ndim == 2:
        gate_up_2d, q_2d, scale_2d = gate_up, q, scale
    else:
        gate_up_2d = gate_up.view(-1, gate_up_width)
        q_2d = q.view(-1, width)
        scale_2d = scale.view(-1, 1)
    _launch_dense_silu(
        gate_up_2d, q_2d, scale_2d,
        num_warps=num_warps, num_stages=num_stages,
    )
    return q, scale
