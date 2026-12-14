"""Hooks, custom forwards, module replacement and selection semantics."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc import qwen3_ppu_int8_fusion as fusion
from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer
from rtp_llm.models_py.model_desc.qwen3_ppu_int8_fusion import (
    Qwen3PpuInt8DecoderLayer,
    select_ppu_qwen3_layer_class,
)
from rtp_llm.utils.model_weight import W

from rtp_llm.models_py.modules.hybrid.test.ppu_int8_fusion_fixtures import CountingProjection, build_layer, run_layer


def _with_hook(layer, module, kind, hook):
    name = "register_forward_pre_hook" if kind == "pre" else "register_forward_hook"
    getattr(module, name)(hook)


class Qwen3FusionSemanticsTest(unittest.TestCase):
    def test_norm_pre_hook_is_respected_and_disables_fusion(self):
        fused = build_layer("all")
        base = build_layer("off")
        hook = lambda module, args: (args[0] * 2,)
        _with_hook(fused, fused.input_layernorm, "pre", hook)
        _with_hook(base, base.input_layernorm, "pre", hook)
        _, fused_output, _ = run_layer(fused)
        _, base_output, _ = run_layer(base)
        torch.testing.assert_close(fused_output, base_output, rtol=0, atol=0)
        self.assertEqual(fused.fusion_summary(), (False, False, False))

    def test_projection_output_hook_is_respected(self):
        fused = build_layer("all")
        base = build_layer("off")
        hook = lambda module, args, output: output + 1
        _with_hook(fused, fused.mlp.down_proj, "post", hook)
        _with_hook(base, base.mlp.down_proj, "post", hook)
        _, fused_output, _ = run_layer(fused)
        _, base_output, _ = run_layer(base)
        torch.testing.assert_close(fused_output, base_output, rtol=0, atol=0)
        self.assertEqual(fused.mlp.down_proj.silu_calls, 0)

    def test_global_forward_hook_forces_base_path(self):
        layer = build_layer("all")
        calls = []

        def global_hook(module, args, output):
            calls.append(module)

        handle = torch.nn.modules.module.register_module_forward_hook(global_hook)
        try:
            run_layer(layer)
            self.assertEqual(layer.fusion_summary(), (False, False, False))
            self.assertTrue(calls)
        finally:
            handle.remove()
        run_layer(layer)
        self.assertEqual(layer.fusion_summary(), (True, True, True))

    def test_instance_forward_replacement_forces_base_path(self):
        layer = build_layer("all")

        def custom_forward(self, x):
            return x * 0.5

        layer.input_layernorm.forward = types.MethodType(
            custom_forward, layer.input_layernorm
        )
        run_layer(layer)
        self.assertEqual(layer.fusion_summary(), (False, False, False))

    def test_class_forward_replacement_forces_base_path(self):
        layer = build_layer("all")
        original = CountingProjection.forward

        def custom_forward(self, x):
            self.plain_inputs.append(x.clone())
            return self.transform(x) + 0.25

        with patch.object(CountingProjection, "forward", custom_forward):
            run_layer(layer)
            self.assertEqual(layer.fusion_summary(), (False, False, False))
            self.assertEqual(layer.mlp.down_proj.silu_calls, 0)
        self.assertIs(CountingProjection.forward, original)

    def test_same_class_module_replacement_rebuilds_plan(self):
        layer = build_layer("all")
        old = layer.mlp.down_proj
        new = CountingProjection(lambda x: x * 0.5, "all", k=4, n=4)
        layer.mlp.down_proj = new
        run_layer(layer)
        self.assertEqual(new.silu_calls, 1)
        self.assertEqual(old.silu_calls, 0)
        self.assertEqual(layer.fusion_summary(), (True, True, True))

    def test_plain_module_replacement_falls_back_and_recovers(self):
        layer = build_layer("all")
        original = layer.mlp.down_proj
        layer.mlp.down_proj = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
        _, output, _ = run_layer(layer)
        self.assertEqual(output.shape, (1, 4))
        self.assertEqual(layer.fusion_summary(), (False, False, False))
        layer.mlp.down_proj = original
        run_layer(layer)
        self.assertEqual(layer.fusion_summary(), (True, True, True))
        self.assertEqual(original.silu_calls, 1)

    def test_removing_hook_recovers_fusion(self):
        layer = build_layer("all")
        handle = layer.mlp.down_proj.register_forward_hook(lambda *_: None)
        run_layer(layer)
        self.assertEqual(layer.fusion_summary(), (False, False, False))
        handle.remove()
        run_layer(layer)
        self.assertEqual(layer.fusion_summary(), (True, True, True))

    def test_gradient_tracking_falls_back(self):
        layer = build_layer("all")
        layer.mlp.down_proj.register_parameter(
            "trainable", nn.Parameter(torch.zeros(1))
        )
        self.assertTrue(torch.is_grad_enabled())
        run_layer(layer)
        self.assertEqual(layer.fusion_summary(), (False, False, False))

    def test_selection_requires_target_w8a8_and_ppu(self):
        weights = {
            W.pre_ln_gamma: torch.zeros(1024),
            W.ffn_w2: torch.zeros(3072, 1024),
        }
        config = SimpleNamespace()
        parallel = SimpleNamespace()
        w8a8 = SimpleNamespace(get_method=lambda: "W8A8_INT8_PER_CHANNEL_COMPRESSED")
        other = SimpleNamespace(get_method=lambda: "FP8")
        with patch.object(fusion, "is_ppu", return_value=True):
            self.assertIs(
                select_ppu_qwen3_layer_class(config, parallel, weights, w8a8, "all"),
                Qwen3PpuInt8DecoderLayer,
            )
            self.assertIs(
                select_ppu_qwen3_layer_class(config, parallel, weights, w8a8, "off"),
                Qwen3DecoderLayer,
            )
            self.assertIs(
                select_ppu_qwen3_layer_class(config, parallel, weights, other, "all"),
                Qwen3DecoderLayer,
            )
            self.assertIs(
                select_ppu_qwen3_layer_class(config, parallel, weights, None, "all"),
                Qwen3DecoderLayer,
            )
        with patch.object(fusion, "is_ppu", return_value=False):
            self.assertIs(
                select_ppu_qwen3_layer_class(config, parallel, weights, w8a8, "all"),
                Qwen3DecoderLayer,
            )

    def test_production_wiring_is_qwen3_only(self):
        from pathlib import Path

        import rtp_llm.models_py.model_desc as desc

        root = Path(desc.__file__).resolve().parent
        offenders = sorted(
            path.name
            for path in root.glob("*.py")
            if path.name not in ("qwen3.py", "qwen3_ppu_int8_fusion.py")
            and "qwen3_ppu_int8_fusion" in path.read_text()
        )
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
