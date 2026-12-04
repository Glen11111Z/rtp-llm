"""PPU DeepGEMM W8A8 INT8 dense Linear implementation."""

import logging
from typing import Optional

import torch

from rtp_llm.device.device_type import is_ppu

from rtp_llm.models_py.kernels.ppu.deepgemm_warmup import (
    get_deep_gemm_warmup_mode,
    resolve_deep_gemm_warmup_max_tokens,
    warmup_dense_int8_gemm,
)
from rtp_llm.models_py.kernels.ppu.deepgemm_wrapper import (
    deep_gemm_default_num_sms,
    has_deep_gemm_int8_dense,
    int8_gemm_nt,
)
from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
    dense_fusion_supported_width,
)
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
    per_token_quant_int8,
)
from rtp_llm.models_py.modules.factory.linear import LinearBase
from rtp_llm.ops import HWKernelConfig

logger = logging.getLogger(__name__)

_IS_PPU = is_ppu()


class PpuInt8DeepGemmLinear(LinearBase):
    """Static per-channel INT8 weights with dynamic per-token activations."""

    QUANT_METHOD = "W8A8_INT8_PER_CHANNEL_COMPRESSED"

    @classmethod
    def can_handle(
        cls,
        quant_config: object,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor],
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        weight_scale_2: Optional[torch.Tensor] = None,
        input_scale: Optional[torch.Tensor] = None,
    ) -> bool:
        return (
            weight.dtype == torch.int8
            and weight_scales is not None
            and weight_scales.dtype == torch.float32
            and quant_config is not None
            and quant_config.get_method() == cls.QUANT_METHOD
            and has_deep_gemm_int8_dense()
        )

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        quant_config: object = None,
        weight_scale_2: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            weight, weight_scales, input_scales, bias, quant_config, weight_scale_2
        )
        if weight.dim() != 2 or weight_scales is None or weight_scales.dim() != 2:
            raise ValueError(
                "W8A8 dense weight and scale must be 2D, got "
                f"{tuple(weight.shape)} and "
                f"{None if weight_scales is None else tuple(weight_scales.shape)}"
            )

        # RTP-LLM stores dense kernels as a [K, N] view over checkpoint [N, K]
        # storage. DeepGEMM consumes row-major [N, K].
        self.k, self.n = weight.shape
        self.weight = weight.reshape(self.n, self.k).contiguous()
        self.weight_scale = weight_scales.reshape(self.n, 1).contiguous()
        self.bias = bias

        # The wheel's own grid width, for every shape, with no knob -- see
        # deep_gemm_default_num_sms(). One source for warmup and execution
        # both: num_sms is not part of DeepGEMM's JIT key but the tile config
        # it picks is, so resolving it differently in the two places makes
        # warmup compile kernels that forward() never looks up.
        self.num_gemm_sms = deep_gemm_default_num_sms()

        self._maybe_warmup()

    def _maybe_warmup(self) -> None:
        """Compile-only JIT the dense kernel so the first request skips JIT.

        Independent of the engine ``--warm_up`` forward: that only exercises a
        single (max) M, whereas this sweeps the decode/prefill M range. Errors
        are non-fatal; execution falls back to lazy JIT.
        """
        try:
            mode = get_deep_gemm_warmup_mode()
            if mode == "skip":
                return
            warmup_dense_int8_gemm(
                (self.weight, self.weight_scale),
                max_m=resolve_deep_gemm_warmup_max_tokens(),
                mode=mode,
                num_sms=self.num_gemm_sms,
            )
        except Exception:
            logger.exception(
                "DeepGEMM dense INT8 warmup failed; execution will use lazy JIT"
            )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.shape[-1] != self.k:
            raise ValueError(
                f"W8A8 Linear expected input K={self.k}, got {input.shape[-1]}"
            )
        input_2d = input if input.ndim == 2 else input.reshape(-1, self.k)
        if input_2d.shape[0] == 0:
            return input.new_empty((*input.shape[:-1], self.n))

        input_q, input_scale = per_token_quant_int8(input_2d)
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
        # ``num_gemm_sms`` is the DeepGEMM wheel's own grid width, resolved at
        # init and already in effect process-wide; re-setting it around every
        # launch only adds a device-query round trip.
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

    def _supports_fusion_input(self, x: torch.Tensor, width: int) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.device == self.weight.device
            and x.ndim >= 1
            and x.shape[-1] == width
            and x.is_contiguous()
        )

    def supports_ppu_dense_fusion(self, operation: str, width: int) -> bool:
        """Explicit capability probe for the Qwen3 PPU INT8 decoder only.

        Deliberately not exposed through the generic ``supports_fused_silu_quant``
        protocol, so ordinary DenseMLP callers never auto-enter these kernels.
        """
        if self.weight.device.type != "cuda" or not _IS_PPU:
            return False
        if operation == "rmsnorm":
            return width == self.k and dense_fusion_supported_width(width)
        if operation == "silu":
            return width == 2 * self.k and dense_fusion_supported_width(self.k)
        raise ValueError(f"Unknown PPU dense fusion operation {operation!r}")

    def forward_silu_and_mul_quantized(
        self, gate_up: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if not self.supports_ppu_dense_fusion(
            "silu", gate_up.shape[-1] if gate_up.ndim else 0
        ) or not self._supports_fusion_input(gate_up, 2 * self.k):
            return None

        from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_dense_silu_mul_int8_quant import (
            silu_mul_per_token_quant_int8_dense,
        )

        q, scale = silu_mul_per_token_quant_int8_dense(gate_up)
        return self.forward_quantized(q, scale, output_dtype=gate_up.dtype)

    def forward_rmsnorm_quantized(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> Optional[torch.Tensor]:
        if (
            not self.supports_ppu_dense_fusion("rmsnorm", self.k)
            or not self._supports_fusion_input(x, self.k)
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
            or weight.shape != (self.k,)
            or not weight.is_contiguous()
        ):
            return None

        from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
            rmsnorm_per_token_quant_int8_dense,
        )

        q, scale = rmsnorm_per_token_quant_int8_dense(x, weight, eps)
        return self.forward_quantized(q, scale, output_dtype=x.dtype)
