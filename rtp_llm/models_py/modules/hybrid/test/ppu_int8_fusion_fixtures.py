"""Shared CPU fixtures for Qwen3 PPU INT8 fusion routing tests."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer
from rtp_llm.models_py.model_desc.qwen3_ppu_int8_fusion import (
    Qwen3PpuInt8DecoderLayer,
)
from rtp_llm.models_py.modules.hybrid import causal_attention, dense_mlp
from rtp_llm.ops import ActivationType
from rtp_llm.utils.model_weight import W


class CountingNorm(nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps
        self.inputs = []

    @staticmethod
    def normalized(x, weight, eps):
        return (x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
                * weight.float()).to(x.dtype)

    def forward(self, x):
        self.inputs.append(x.clone())
        return self.normalized(x, self.weight, self.variance_epsilon)


class Activation(nn.Module):
    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up


class CountingProjection(nn.Module):
    def __init__(self, transform, mode="all", fallback=False, k=4, n=4):
        super().__init__()
        self.transform = transform
        self.fallback = fallback
        self.k = k
        self.n = n
        self.mode = mode
        self.plain_inputs = []
        self.norm_inputs = []
        self.silu_calls = 0

    def supports_ppu_dense_fusion(self, operation, width):
        if operation == "rmsnorm":
            return self.mode in ("norm", "all") and width == self.k
        if operation == "silu":
            return self.mode in ("silu", "all") and width == 2 * self.k
        raise ValueError(operation)

    def forward(self, x):
        self.plain_inputs.append(x.clone())
        return self.transform(x)

    def forward_with_bias_gelu(self, x):
        return torch.nn.functional.gelu(self(x))

    def maybe_cache_quant_scale(self, size):
        pass

    def forward_rmsnorm_quantized(self, x, weight, eps):
        self.norm_inputs.append(x.clone())
        if self.fallback:
            return None
        return self.transform(CountingNorm.normalized(x, weight, eps))

    def forward_silu_and_mul_quantized(self, gate_up):
        self.silu_calls += 1
        if self.fallback:
            return None
        return self.transform(Activation()(gate_up))


def make_config(activation_type=ActivationType.Swiglu):
    return SimpleNamespace(
        activation_type=activation_type,
        layernorm_eps=1e-6,
        getAttentionConfigs=lambda _: SimpleNamespace(
            head_num=1, kv_head_num=1, size_per_head=4,
        ),
    )


def build_layer(mode="all", fallback=False, gated=True, tp=2):
    config = make_config(ActivationType.Swiglu if gated else ActivationType.Gelu)
    parallel = SimpleNamespace(
        tp_size=tp,
        ffn_tp_size=tp,
        get_attn_tp_size=lambda: tp,
        get_ffn_tp_size=lambda: tp,
    )
    weights = {
        W.pre_ln_gamma: torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.bfloat16),
        W.post_ln_gamma: torch.tensor([2.0, 1.5, 1.0, 0.5], dtype=torch.bfloat16),
        W.ffn_w13: None,
    }
    projections = {
        W.attn_qkv_w: CountingProjection(lambda x: x * 2, mode, fallback, 4, 4),
        W.attn_o_w: CountingProjection(lambda x: x - 1, mode, fallback, 4, 4),
        W.ffn_w13: CountingProjection(
            lambda x: torch.cat((x * 0.5, x + 1), dim=-1), mode, fallback, 4, 8
        ),
        W.ffn_w3: CountingProjection(lambda x: x * 0.5, mode, fallback, 4, 4),
        W.ffn_w2: CountingProjection(lambda x: x * 0.25, mode, fallback, 4, 4),
    }
    factory = SimpleNamespace(
        create_linear_from_weights=lambda _, key, *args, **kwargs: projections[key]
    )
    with ExitStack() as patches:
        patches.enter_context(patch(
            Qwen3DecoderLayer.__module__ + ".RMSNorm", CountingNorm
        ))
        patches.enter_context(patch.object(causal_attention, "LinearFactory", factory))
        patches.enter_context(patch.object(dense_mlp, "LinearFactory", factory))
        patches.enter_context(patch.dict(
            dense_mlp._ACTIVATION_FUNC_MAP, {ActivationType.Swiglu: Activation}
        ))
        if not gated or mode == "off":
            layer = Qwen3DecoderLayer(config, parallel, 0, weights)
        else:
            layer = Qwen3PpuInt8DecoderLayer(
                config, parallel, 0, weights, fusion_mode=mode
            )
    return layer


def run_layer(layer):
    x = torch.tensor([[1.0, -2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    fmha = SimpleNamespace(forward=lambda qkv, cache, layer_idx: qkv * 0.75)
    with patch.object(causal_attention, "all_reduce", side_effect=lambda x, **_: x) as attention_reduce:
        with patch.object(dense_mlp, "all_reduce", side_effect=lambda x, **_: x) as mlp_reduce:
            y = layer(x, fmha)
    return x, y, (attention_reduce.call_count, mlp_reduce.call_count)
