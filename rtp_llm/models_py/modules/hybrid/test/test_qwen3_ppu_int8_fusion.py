"""Exercise the dedicated Qwen3 PPU INT8 decoder routing on CPU tensors."""

import unittest

import torch

from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer

from rtp_llm.models_py.modules.hybrid.test.ppu_int8_fusion_fixtures import build_layer, run_layer


class Qwen3PpuInt8FusionTest(unittest.TestCase):
    def test_consistent_prefill_chunks_projections_but_not_attention(self):
        from types import SimpleNamespace as NS
        from rtp_llm.models_py.model_desc.qwen3_ppu_int8_fusion import (
            Qwen3PpuInt8DecoderLayer as Decoder,
            _FusionPlan,
        )

        calls = []

        class Projection:
            k = 4
            n = 4
            bias = None
            weight_scale = None
            supports_attn_block = True
            consistent_prefill = True
            _fast_linear = object()
            _rmsnorm_op = True
            forward_quantized_int32 = forward_rmsnorm_quantized_int32 = None
            forward_silu_and_mul_from_acc = dequant_add = None
            silu_and_mul_quant_int32_from_acc = forward_prequantized_int32 = None

            def forward_rmsnorm_quantized(self, x, *args):
                calls.append(("qkv", len(x)))
                return x * 2

            def mlp_block_from_attn(self, o, up, x, scale, bias, residual, *args):
                calls.append(("block", len(x)))
                return x + residual

        qkv, o, up, down = [Projection() for _ in range(4)]
        up.n = 8
        norm = NS(weight=None, variance_epsilon=1e-6)
        plan = _FusionPlan(True, True, True)
        layer = NS(
            fusion_mode="all",
            self_attn=NS(qkv_proj=qkv, o_proj=o, tp_size=1, qk_fuse_norm=None, layer_idx=0),
            mlp=NS(parallelism_config=NS(get_ffn_tp_size=lambda: 1)),
            input_layernorm=norm, post_attention_layernorm=norm,
            _fusion_plan=plan, _acc_fusion_broken=False,
        )
        layer._forward_chunked_prefill = Decoder._forward_chunked_prefill.__get__(layer)
        cache = object()

        def attention(z, kv, idx):
            self.assertIs(kv, cache)
            calls.append(("attention", len(z)))
            # Mix rows across chunk boundaries to catch per-chunk attention.
            return z.roll(1, dims=0)

        for cap in (4, 8):
            for op in (qkv, o, up, down):
                op.max_int32_rows = cap
            down.consistent_prefill = False
            self.assertFalse(Decoder._build_mlp_acc(layer, plan, up, down).chunk_fused)
            down.consistent_prefill = True
            layer._mlp_acc = Decoder._build_mlp_acc(layer, plan, up, down)
            self.assertTrue(layer._mlp_acc.chunk_fused)
            for m in (cap - 1, cap, cap + 1, 2 * cap + 1):
                calls.clear()
                x = torch.arange(m * 4).view(m, 4).to(torch.bfloat16)
                y = Decoder._forward_qwen3_ppu_fused(layer, x, NS(forward=attention), cache)
                torch.testing.assert_close(y, x + 2 * x.roll(1, dims=0), rtol=0, atol=0)
                sizes = [len(t) for t in x.split(cap)]
                self.assertEqual(
                    calls,
                    [("qkv", n) for n in sizes] + [("attention", m)]
                    + [("block", n) for n in sizes],
                )

    def test_modes_preserve_residuals_and_fuse_requested_segments(self):
        _, expected, _ = run_layer(build_layer("all"))
        for mode in ("norm", "silu", "all"):
            with self.subTest(mode=mode):
                layer = build_layer(mode)
                _, actual, reductions = run_layer(layer)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(reductions, (1, 1))
                norm = mode in ("norm", "all")
                silu = mode in ("silu", "all")
                self.assertEqual(len(layer.input_layernorm.inputs), int(not norm))
                self.assertEqual(len(layer.post_attention_layernorm.inputs), int(not norm))
                for proj in (layer.self_attn.qkv_proj, layer.mlp.up_proj):
                    self.assertEqual(len(proj.norm_inputs), int(norm))
                    self.assertEqual(len(proj.plain_inputs), int(not norm))
                self.assertEqual(layer.mlp.down_proj.silu_calls, int(silu))
                self.assertEqual(len(layer.mlp.down_proj.plain_inputs), int(not silu))

    def test_kernel_fallbacks_keep_original_module_calls(self):
        _, expected, _ = run_layer(build_layer("all"))
        layer = build_layer("all", fallback=True)
        _, output, _ = run_layer(layer)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(len(layer.input_layernorm.inputs), 1)
        self.assertEqual(len(layer.post_attention_layernorm.inputs), 1)
        self.assertEqual(len(layer.self_attn.qkv_proj.norm_inputs), 1)
        self.assertEqual(len(layer.mlp.up_proj.norm_inputs), 1)
        self.assertEqual(len(layer.self_attn.qkv_proj.plain_inputs), 1)
        self.assertEqual(len(layer.mlp.up_proj.plain_inputs), 1)
        self.assertEqual(layer.mlp.down_proj.silu_calls, 1)
        self.assertEqual(len(layer.mlp.down_proj.plain_inputs), 1)

    def test_tensor_parallel_no_longer_disables_fusion(self):
        layer = build_layer("all")
        _, _, reductions = run_layer(layer)
        self.assertEqual(reductions, (1, 1))
        self.assertEqual(layer.fusion_summary(), (True, True, True))

    def test_non_gated_mlp_uses_base_gelu_path(self):
        layer = build_layer(gated=False)
        _, output, _ = run_layer(layer)
        self.assertIs(type(layer), Qwen3DecoderLayer)
        self.assertEqual(len(layer.mlp.up_proj.plain_inputs), 1)
        self.assertEqual(output.shape, (1, 4))

    def test_off_mode_uses_generic_decoder(self):
        layer = build_layer("off")
        self.assertIs(type(layer), Qwen3DecoderLayer)


if __name__ == "__main__":
    unittest.main()
