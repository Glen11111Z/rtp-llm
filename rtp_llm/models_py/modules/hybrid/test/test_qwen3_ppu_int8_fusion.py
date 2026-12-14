"""Exercise the dedicated Qwen3 PPU INT8 decoder routing on CPU tensors."""

import unittest

import torch

from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer

from rtp_llm.models_py.modules.hybrid.test.ppu_int8_fusion_fixtures import build_layer, run_layer


class Qwen3PpuInt8FusionTest(unittest.TestCase):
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
