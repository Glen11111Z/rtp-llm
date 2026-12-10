"""DeepGEMM backend for the branch-local PPU W8A8 fast Linear.

Host fast paths (quant scratch, RMSNorm+quant / SiLU+quant entry points) live
in ``PpuInt8CustomFastLinearBase``; this module only supplies the DeepGEMM
GEMM call. ``install_fast_linear`` selects between this backend and the
acblasLt one at model load.
"""

import logging
import os

import torch

from rtp_llm.models_py.kernels.ppu.deepgemm_wrapper import int8_gemm_nt
from rtp_llm.models_py.modules.factory.linear import LinearFactory

from .int8_custom_linear_base import PpuInt8CustomFastLinearBase
from .int8_deepgemm_linear import PpuInt8DeepGemmLinear

logger = logging.getLogger(__name__)


class PpuInt8DeepGemmLinearFast(PpuInt8CustomFastLinearBase):
    """Same math as ``PpuInt8DeepGemmLinear`` with the host fast paths."""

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
    """Swap the registered baseline strategy for a branch-local backend.

    ``PPU_INT8_GEMM_BACKEND=acblaslt`` selects the acblasLt backend; anything
    else keeps DeepGEMM. Returns ``False`` (and leaves the baseline in place)
    when the factory shape is not what we expect.
    """
    backend = os.environ.get("PPU_INT8_GEMM_BACKEND", "deepgemm").strip().lower()
    strategy = PpuInt8DeepGemmLinearFast
    if backend == "acblaslt":
        try:
            from .int8_acblaslt_backend import PpuInt8AcblasLtLinearFast

            strategy = PpuInt8AcblasLtLinearFast
        except Exception:  # noqa: BLE001 - keep DeepGEMM if the backend is unusable
            logger.exception(
                "[ppu int8 fast linear] acblasLt backend unavailable; using DeepGEMM"
            )

    strategies = LinearFactory._strategies
    if strategy in strategies:
        return True
    try:
        strategies.remove(PpuInt8DeepGemmLinear)
    except ValueError:
        logger.warning(
            "[ppu int8 fast linear] baseline strategy not registered yet; "
            "keeping the migrated implementation"
        )
        return False
    strategies.append(strategy)
    logger.info(
        "[ppu int8 fast linear] registered %s strategy", strategy.__name__
    )
    return True
