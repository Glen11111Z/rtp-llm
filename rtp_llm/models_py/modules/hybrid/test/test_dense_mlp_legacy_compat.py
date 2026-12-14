"""Legacy DenseMLP construction, dynamic dispatch and communication regressions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.modules.hybrid import dense_mlp
from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
from rtp_llm.ops import ActivationType


class Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


class GeluProjection(Scale):
    def forward_with_bias_gelu(self, x):
        return torch.nn.functional.gelu(self(x))


class FusedProjection(Scale):
    supports_fused_silu_quant = True

    def __init__(self, factor):
        super().__init__(factor)
        self.fused_calls = 0

    def forward_silu_and_mul_quantized(self, gate_up):
        self.fused_calls += 1
        return gate_up * self.factor


class PpuOnlyProjection(Scale):
    def __init__(self, factor):
        super().__init__(factor)
        self.ppu_fusion_calls = 0

    def supports_ppu_dense_fusion(self, operation, width):
        return True

    def forward_silu_and_mul_quantized(self, gate_up):
        self.ppu_fusion_calls += 1
        return gate_up * self.factor


def make_mlp(is_gated=True, activation_type=ActivationType.Swiglu, ffn_tp=1):
    mlp = DenseMLP.__new__(DenseMLP)
    nn.Module.__init__(mlp)
    mlp.is_gated = is_gated
    mlp.activation_type = activation_type
    mlp.parallelism_config = SimpleNamespace(get_ffn_tp_size=lambda: ffn_tp)
    mlp.act_fn = Scale(3)
    mlp.up_proj = Scale(2)
    mlp.down_proj = Scale(5)
    return mlp


class DenseMlpLegacyCompatTest(unittest.TestCase):
    def test_legacy_object_without_new_fields(self):
        mlp = make_mlp()
        x = torch.tensor([[1.0, -2.0]])
        self.assertTrue(torch.equal(mlp(x), x * 30))

    def test_dynamic_projection_replacement_is_observed_each_forward(self):
        mlp = make_mlp()
        x = torch.tensor([[1.0, -2.0]])
        fused = FusedProjection(15)
        mlp.down_proj = fused
        self.assertTrue(torch.equal(mlp(x), x * 30))
        self.assertEqual(fused.fused_calls, 1)
        mlp.down_proj = Scale(5)
        self.assertTrue(torch.equal(mlp(x), x * 30))
        mlp.down_proj = fused
        self.assertTrue(torch.equal(mlp(x), x * 30))
        self.assertEqual(fused.fused_calls, 2)

    def test_gelu_path_uses_original_projection_entry(self):
        mlp = make_mlp(is_gated=False, activation_type=ActivationType.Gelu)
        mlp.up_proj = GeluProjection(2)
        x = torch.tensor([[1.0, -2.0]])
        expected = torch.nn.functional.gelu(x * 2) * 5
        self.assertTrue(torch.equal(mlp(x), expected))

    def test_skip_allreduce_keeps_original_condition(self):
        mlp = make_mlp(ffn_tp=2)
        x = torch.tensor([[1.0, -2.0]])
        with patch.object(dense_mlp, "all_reduce", side_effect=lambda x, **_: x) as reduce:
            self.assertTrue(torch.equal(mlp(x), x * 30))
            self.assertEqual(reduce.call_count, 1)
            self.assertTrue(torch.equal(mlp(x, skip_allreduce=True), x * 30))
            self.assertEqual(reduce.call_count, 1)

    def test_ppu_only_capability_does_not_auto_fuse_generic_mlp(self):
        mlp = make_mlp()
        down = PpuOnlyProjection(5)
        mlp.down_proj = down
        x = torch.tensor([[1.0, -2.0]])
        self.assertTrue(torch.equal(mlp(x), x * 30))
        self.assertEqual(down.ppu_fusion_calls, 0)

    def test_generic_forward_signatures_match_b0(self):
        import inspect

        from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer
        from rtp_llm.models_py.modules.hybrid.causal_attention import CausalAttention

        self.assertEqual(
            list(inspect.signature(DenseMLP.forward).parameters)[:3],
            ["self", "x", "skip_allreduce"],
        )
        self.assertEqual(
            list(inspect.signature(CausalAttention.forward).parameters)[:5],
            ["self", "hidden_states", "fmha_impl", "kv_cache", "gate"],
        )
        self.assertEqual(
            list(inspect.signature(Qwen3DecoderLayer.forward).parameters),
            ["self", "hidden_states", "fmha_impl", "kv_cache"],
        )
        self.assertFalse(hasattr(CausalAttention, "_forward_from_qkv_attn_only"))
        self.assertFalse(hasattr(DenseMLP, "_apply_output_allreduce"))


if __name__ == "__main__":
    unittest.main()
