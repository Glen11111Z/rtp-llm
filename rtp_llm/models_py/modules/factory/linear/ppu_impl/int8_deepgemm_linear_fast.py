"""Branch-local fast path on top of the migrated PPU W8A8 Linear.

The migrated implementation pays host-side overhead that the fused Qwen3
decoder does not need:

* a per-GEMM ``configure_deep_gemm_num_sms`` context manager whose get/set is a
  semantic no-op (the wheel default is already in effect process-wide), and
* redundant ``view``/``reshape``/same-dtype ``to`` calls on already-2D
  activations.

Both are reimplemented here as an override instead of editing the migrated
files, so the baseline module stays byte-identical. ``install_fast_linear``
replaces the registered baseline strategy; every other caller (benchmarks,
unit tests) keeps using the original class.
"""

import logging

import torch
import triton

from rtp_llm.models_py.kernels.ppu.deepgemm_wrapper import int8_gemm_nt
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
    _per_token_quant_int8_kernel,
    per_token_quant_int8,
)
from rtp_llm.models_py.modules.factory.linear import LinearFactory

from .int8_deepgemm_linear import PpuInt8DeepGemmLinear

logger = logging.getLogger(__name__)


def _per_token_quant_int8_2d(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Skip the contiguous + view chain when ``x`` is already 2D contiguous."""
    if x.dim() != 2 or not x.is_contiguous():
        return per_token_quant_int8(x)

    x_q = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(
        (x.shape[0], 1),
        device=x.device,
        dtype=torch.float32,
    )
    if x.numel() == 0:
        return x_q, scales

    n_cols = x.shape[-1]
    block = triton.next_power_of_2(n_cols)
    num_warps = min(max(block // 256, 1), 8)
    _per_token_quant_int8_kernel[(x.shape[0],)](
        x,
        x_q,
        scales,
        stride_x=x.stride(-2),
        stride_xq=x_q.stride(-2),
        n_cols=n_cols,
        BLOCK=block,
        num_warps=num_warps,
        num_stages=1,
    )
    return x_q, scales


class PpuInt8DeepGemmLinearFast(PpuInt8DeepGemmLinear):
    """Same math as ``PpuInt8DeepGemmLinear`` with the 2D host fast paths."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.shape[-1] != self.k:
            raise ValueError(
                f"W8A8 Linear expected input K={self.k}, got {input.shape[-1]}"
            )
        input_2d = input if input.ndim == 2 else input.reshape(-1, self.k)
        if input_2d.shape[0] == 0:
            return input.new_empty((*input.shape[:-1], self.n))

        input_q, input_scale = _per_token_quant_int8_2d(input_2d)
        output = self.forward_quantized(input_q, input_scale, output_dtype=input.dtype)
        return output if output.ndim == input.ndim else output.view(*input.shape[:-1], self.n)

    def forward_quantized(
        self,
        input_q: torch.Tensor,
        input_scale: torch.Tensor,
        *,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if input_q.ndim == 0 or input_q.shape[-1] != self.k:
            raise ValueError(f"Expected quantized activation [..., {self.k}], got {input_q.shape}")
        if (
            input_q.dtype != torch.int8
            or input_scale.dtype != torch.float32
            or input_scale.shape != (*input_q.shape[:-1], 1)
            or input_q.device != self.weight.device
            or input_scale.device != input_q.device
            or not input_q.is_contiguous()
            or not input_scale.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous INT8 activation and FP32 scale [..., 1] "
                "on the Linear weight device"
            )

        output_shape = (*input_q.shape[:-1], self.n)
        if input_q.ndim != 2 or input_q.shape[-1] != self.k:
            input_q = input_q.view(-1, self.k)
        if input_scale.ndim != 2 or input_scale.shape[-1] != 1:
            input_scale = input_scale.view(-1, 1)
        rows = input_q.shape[0]
        if rows == 0:
            return input_q.new_empty(output_shape, dtype=output_dtype)

        output = input_q.new_empty((rows, self.n), dtype=torch.bfloat16)
        # num_sms is the wheel default, already in effect process-wide; the
        # migrated per-call context manager only added pybind round trips.
        int8_gemm_nt(
            (input_q, input_scale),
            (self.weight, self.weight_scale),
            output,
        )
        if self.bias is not None:
            output.add_(self.bias.to(output.dtype))
        if output.dtype != output_dtype:
            output = output.to(output_dtype)
        return output if output.shape == output_shape else output.view(output_shape)


def install_fast_linear() -> bool:
    """Swap the registered baseline strategy for the fast subclass.

    Returns ``False`` (and leaves the baseline in place) when the factory shape
    is not what we expect, so callers can fall back without failing model load.
    """
    strategies = LinearFactory._strategies
    if PpuInt8DeepGemmLinearFast in strategies:
        return True
    try:
        strategies.remove(PpuInt8DeepGemmLinear)
    except ValueError:
        logger.warning(
            "[ppu int8 fast linear] baseline strategy not registered yet; "
            "keeping the migrated implementation"
        )
        return False
    strategies.append(PpuInt8DeepGemmLinearFast)
    logger.info("[ppu int8 fast linear] registered host-fast W8A8 Linear strategy")
    return True
