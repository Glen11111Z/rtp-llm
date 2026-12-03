"""Exercise Qwen3 residuals and projection dispatch using CPU tensors."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer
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
    fused_silu_quant_requires_tp1 = True

    def __init__(self, transform, mode, fallback):
        super().__init__()
        self.transform = transform
        self.fallback = fallback
        self.supports_fused_silu_quant = mode in ("silu", "all")
        self.supports_fused_rmsnorm_quant = mode in ("norm", "all")
        self.plain_inputs = []
        self.norm_inputs = []
        self.silu_calls = 0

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


class Qwen3PpuInt8FusionTest(unittest.TestCase):
    def make_layer(self, mode="off", tp=1, fallback=False, gated=True):
        self.config = SimpleNamespace(
            activation_type=ActivationType.Swiglu if gated else ActivationType.Gelu,
            layernorm_eps=1e-6,
            getAttentionConfigs=lambda _: SimpleNamespace(
                head_num=1, kv_head_num=1, size_per_head=4,
            ),
        )
        parallel = SimpleNamespace(
            tp_size=tp,
            ffn_tp_size=tp,
            get_attn_tp_size=lambda: tp,
            get_ffn_tp_size=lambda: tp,
        )
        self.weights = {
            W.pre_ln_gamma: torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.bfloat16),
            W.post_ln_gamma: torch.tensor([2.0, 1.5, 1.0, 0.5], dtype=torch.bfloat16),
            W.ffn_w13: None,
        }
        self.projections = {
            W.attn_qkv_w: CountingProjection(lambda x: x * 2, mode, fallback),
            W.attn_o_w: CountingProjection(lambda x: x - 1, mode, fallback),
            W.ffn_w13: CountingProjection(
                lambda x: torch.cat((x * 0.5, x + 1), dim=-1), mode, fallback
            ),
            W.ffn_w3: CountingProjection(lambda x: x * 0.5, mode, fallback),
            W.ffn_w2: CountingProjection(lambda x: x * 0.25, mode, fallback),
        }
        factory = SimpleNamespace(
            create_linear_from_weights=lambda _, key, *args, **kwargs: self.projections[key]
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
            return Qwen3DecoderLayer(self.config, parallel, 0, self.weights)

    def run_layer(self, layer):
        x = torch.tensor([[1.0, -2.0, 3.0, 4.0]], dtype=torch.bfloat16)
        fmha = SimpleNamespace(forward=lambda qkv, cache, layer_idx: qkv * 0.75)
        with patch.object(causal_attention, "all_reduce", side_effect=lambda x, **_: x) as attention_reduce:
            with patch.object(dense_mlp, "all_reduce", side_effect=lambda x, **_: x) as mlp_reduce:
                y = layer(x, fmha)
        return x, y, (attention_reduce.call_count, mlp_reduce.call_count)

    def test_modes_preserve_residuals_and_call_each_projection_once(self):
        off = self.make_layer()
        x, expected, _ = self.run_layer(off)
        for mode in ("off", "silu", "norm", "all"):
            with self.subTest(mode=mode):
                layer = self.make_layer(mode)
                _, actual, reductions = self.run_layer(layer)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(reductions, (0, 0))
                norm = mode in ("norm", "all")
                silu = mode in ("silu", "all")
                self.assertEqual(len(layer.input_layernorm.inputs), int(not norm))
                self.assertEqual(len(layer.post_attention_layernorm.inputs), int(not norm))
                for proj in (layer.self_attn.qkv_proj, layer.mlp.up_proj):
                    self.assertEqual(len(proj.norm_inputs), int(norm))
                    self.assertEqual(len(proj.plain_inputs), int(not norm))
                if norm:
                    torch.testing.assert_close(layer.self_attn.qkv_proj.norm_inputs[0], x)
                    torch.testing.assert_close(
                        layer.mlp.up_proj.norm_inputs[0], off.post_attention_layernorm.inputs[0]
                    )
                self.assertEqual(layer.mlp.down_proj.silu_calls, int(silu))
                self.assertEqual(len(layer.mlp.down_proj.plain_inputs), int(not silu))

    def test_unsupported_inputs_fall_back_and_tensor_parallelism_bypasses_fusion(self):
        _, expected, _ = self.run_layer(self.make_layer())
        for tp in (1, 2):
            with self.subTest(tp=tp):
                layer = self.make_layer("all", tp=tp, fallback=True)
                _, output, reductions = self.run_layer(layer)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                self.assertEqual(len(layer.input_layernorm.inputs), 1)
                self.assertEqual(len(layer.post_attention_layernorm.inputs), 1)
                self.assertEqual(len(layer.self_attn.qkv_proj.norm_inputs), int(tp == 1))
                self.assertEqual(len(layer.mlp.up_proj.norm_inputs), int(tp == 1))
                self.assertEqual(layer.mlp.down_proj.silu_calls, int(tp == 1))
                self.assertEqual(reductions, (int(tp > 1), int(tp > 1)))

    def test_direct_tp_consumers_use_plain_norm(self):
        layer = self.make_layer("all", tp=2)
        x = torch.tensor([[1.0, -2.0, 3.0, 4.0]], dtype=torch.bfloat16)
        fmha = SimpleNamespace(forward=lambda qkv, cache, layer_idx: qkv)
        with patch.object(causal_attention, "all_reduce", side_effect=lambda x, **_: x):
            layer.self_attn(x, fmha, None, input_norm=layer.input_layernorm)
        layer.mlp(x, skip_allreduce=True, input_norm=layer.post_attention_layernorm)

        for norm, proj in (
            (layer.input_layernorm, layer.self_attn.qkv_proj),
            (layer.post_attention_layernorm, layer.mlp.up_proj),
        ):
            with self.subTest(projection=proj):
                self.assertEqual(len(proj.norm_inputs), 0)
                self.assertEqual(len(norm.inputs), 1)
                self.assertEqual(len(proj.plain_inputs), 1)
                torch.testing.assert_close(
                    proj.plain_inputs[0], norm.normalized(x, norm.weight, norm.variance_epsilon)
                )

    def test_non_gated_mlp_keeps_gelu(self):
        _, expected, _ = self.run_layer(self.make_layer(gated=False))
        layer = self.make_layer("all", gated=False)
        _, output, _ = self.run_layer(layer)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(layer.mlp.down_proj.silu_calls, 0)


if __name__ == "__main__":
    unittest.main()
