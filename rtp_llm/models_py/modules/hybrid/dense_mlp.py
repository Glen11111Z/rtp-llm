"""Unified dense MLP implementation supporting multiple activation types."""

from typing import Dict, Optional, Type

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.modules.base import FusedSiluAndMul
from rtp_llm.models_py.modules.base.common.norm import BaseNorm
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.ops import ActivationType, HWKernelConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W

_ACTIVATION_FUNC_MAP: Dict[ActivationType, Type[nn.Module]] = {
    ActivationType.Swiglu: FusedSiluAndMul,
    ActivationType.Gelu: nn.GELU,
}

_GATED_ACTIVATION_TYPE_LIST = [ActivationType.Swiglu]


class DenseMLP(nn.Module):
    """
    Unified DenseMLP implementation supporting both SiGLU and GELU activations.

    - For SiGLU (Swiglu): Uses gate_up_proj + fused silu_and_mul + down_proj
    - For GELU (Gelu): Uses intermediate_proj + GELU activation + output_proj
    """

    def __init__(
        self,
        activation_type: ActivationType,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        quant_config: object,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        linear_factory=None,
    ):
        super().__init__()
        self.linear_factory = linear_factory or LinearFactory

        self.activation_type = activation_type
        self.parallelism_config = parallelism_config
        ffn_tp_size = parallelism_config.get_ffn_tp_size()
        self.is_ffn_tp1 = (
            ffn_tp_size == 1
            and getattr(parallelism_config, "ffn_tp_size", ffn_tp_size) == 1
        )
        if self.activation_type not in _ACTIVATION_FUNC_MAP:
            raise ValueError(f"Unsupported activation type: {activation_type}")
        self.act_fn = _ACTIVATION_FUNC_MAP[activation_type]()
        self.is_gated = activation_type in _GATED_ACTIVATION_TYPE_LIST

        if self.is_gated:
            if W.ffn_w13 not in weights:
                self.up_proj = self.linear_factory.create_merged_linear(
                    weights,
                    weight_keys=[W.ffn_w1, W.ffn_w3],
                    scale_keys=[W.ffn_s1, W.ffn_s3],
                    bias_keys=[W.ffn_b1, W.ffn_b3],
                    quant_config=quant_config,
                    dim=-1,
                    hw_kernel_config=hw_kernel_config,
                    scale2_keys=[W.ffn_w1_s2, W.ffn_w3_s2],
                    input_scale_keys=[W.ffn_w1_i_s, W.ffn_w3_i_s],
                )
            else:
                self.up_proj = self.linear_factory.create_linear_from_weights(
                    weights,
                    W.ffn_w13,
                    W.ffn_s13,
                    W.ffn_b13,
                    quant_config=quant_config,
                    hw_kernel_config=hw_kernel_config,
                    weight_scale_2_key=W.ffn_w13_s2,
                    input_scale_key=W.ffn_w13_i_s,
                )

        else:
            self.up_proj = self.linear_factory.create_linear_from_weights(
                weights,
                W.ffn_w3,
                W.ffn_s3,
                W.ffn_b3,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.ffn_w3_s2,
                input_scale_key=W.ffn_w3_i_s,
            )

        self.down_proj = self.linear_factory.create_linear_from_weights(
            weights,
            W.ffn_w2,
            W.ffn_s2,
            W.ffn_b2,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
            weight_scale_2_key=W.ffn_w2_s2,
            input_scale_key=W.ffn_w2_i_s,
        )

        self.fused_silu_quant_enabled = (
            self.is_gated
            and getattr(self.down_proj, "supports_fused_silu_quant", False)
            and (
                self.is_ffn_tp1
                or not getattr(self.down_proj, "fused_silu_quant_requires_tp1", False)
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        skip_allreduce: bool = False,
        *,
        input_norm: Optional[BaseNorm] = None,
    ) -> torch.Tensor:
        output = None
        if not self.is_gated and self.activation_type == ActivationType.Gelu:
            if input_norm is not None:
                x = input_norm(x)
            activated = self.up_proj.forward_with_bias_gelu(x)
        else:
            up = None
            if input_norm is not None:
                if self.is_ffn_tp1 and getattr(
                    self.up_proj, "supports_fused_rmsnorm_quant", False
                ):
                    up = self.up_proj.forward_rmsnorm_quantized(
                        x, input_norm.weight, input_norm.variance_epsilon
                    )
                if up is None:
                    x = input_norm(x)
            if up is None:
                up = self.up_proj(x)
            if self.fused_silu_quant_enabled:
                output = self.down_proj.forward_silu_and_mul_quantized(up)
            if output is None:
                activated = self.act_fn(up)

        if output is None:
            output = self.down_proj(activated)
        if not skip_allreduce and self.parallelism_config.get_ffn_tp_size() > 1:
            output = all_reduce(output, group=Group.TP)
        return output
