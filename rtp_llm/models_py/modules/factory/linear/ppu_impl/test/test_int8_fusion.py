"""Tests for PPU dense W8A8 fusion configuration and Linear contracts."""

import importlib.util
import os
from pathlib import Path
import unittest
from importlib.util import find_spec
from unittest.mock import patch

# Configuration also runs on hosts without the engine extensions.
_config_path = Path(__file__).resolve().parents[1] / "int8_fusion_config.py"


class FusionConfigTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("int8_fusion_config", _config_path)
        self.config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.config)

    def test_default_is_off(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(self.config.get_int8_quant_fusion_mode(), "off")

    def test_valid_modes(self):
        for mode in ("off", "silu", "norm", "all"):
            with self.subTest(mode=mode), patch.dict(
                os.environ, PPU_QWEN3_W8A8_KERNEL_FUSION=mode
            ):
                self.assertEqual(self.config.get_int8_quant_fusion_mode(), mode)

    def test_invalid_modes_raise(self):
        for mode in ("", "ON", "silu,norm"):
            with self.subTest(mode=mode), patch.dict(
                os.environ, PPU_QWEN3_W8A8_KERNEL_FUSION=mode
            ):
                with self.assertRaisesRegex(ValueError, "PPU_QWEN3_W8A8_KERNEL_FUSION"):
                    self.config.get_int8_quant_fusion_mode()

    def test_backend_defaults_and_explicit_overrides(self):
        for mode in ("off", "silu", "norm", "all"):
            with self.subTest(mode=mode), patch.dict(
                os.environ, {"PPU_QWEN3_W8A8_KERNEL_FUSION": mode}, clear=True
            ):
                expected = "acblaslt" if mode == "all" else "deepgemm"
                self.assertEqual(self.config.get_int8_gemm_backend(), expected)
                for override in ("deepgemm", "acblaslt"):
                    os.environ["PPU_INT8_GEMM_BACKEND"] = override
                    self.assertEqual(self.config.get_int8_gemm_backend(), override)

    def test_model_and_device_guards(self):
        from types import SimpleNamespace

        self.assertFalse(self.config.is_w8a8_config(None))
        self.assertFalse(self.config.is_w8a8_config(SimpleNamespace(get_method=lambda: "FP8")))
        self.assertTrue(self.config.is_w8a8_config(SimpleNamespace(
            get_method=lambda: "W8A8_INT8_PER_CHANNEL_COMPRESSED"
        )))
        self.assertTrue(self.config.use_zw610e_plans("PPU-ZW610E"))
        for other in ("PPU-ZW610", "PPU-ZW610EX", "Other"):
            self.assertFalse(self.config.use_zw610e_plans(other))

    def test_only_w8a8_enters_qwen3_fusion(self):
        from types import SimpleNamespace

        w8a8 = SimpleNamespace(get_method=lambda: "W8A8_INT8_PER_CHANNEL_COMPRESSED")
        fp8 = SimpleNamespace(get_method=lambda: "FP8")
        for mode in ("off", "norm", "silu", "all"):
            with patch.dict(os.environ, PPU_QWEN3_W8A8_KERNEL_FUSION=mode):
                self.assertEqual(self.config.resolve_qwen3_fusion_mode(w8a8), mode)
                self.assertEqual(self.config.resolve_qwen3_fusion_mode(fp8), "off")
                self.assertEqual(self.config.resolve_qwen3_fusion_mode(None), "off")

    def test_host_opt_off_has_no_side_effect(self):
        self.assertFalse(self.config.enable_ppu_int8_host_opt("off"))


if find_spec("torch") is not None:
    import torch

    def ppu_available():
        return torch.cuda.is_available() and (
            os.environ.get("PPU_HOME") or "ppu" in torch.__version__.lower()
        )
else:
    def ppu_available():
        return False


@unittest.skipUnless(ppu_available(), "requires the PPU wheel and hardware")
class DenseInt8LinearTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl import (
            int8_custom_linear_base,
            int8_deepgemm_linear_fast,
        )
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )

        cls.implementation = int8_deepgemm_linear_fast
        cls.quant_module = int8_custom_linear_base
        cls.linear = int8_deepgemm_linear_fast.PpuInt8DeepGemmLinearFast
        cls.quantize = staticmethod(per_token_quant_int8)

    def make_linear(self, k=1024, n=1024, bias=None):
        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.full((n, 1), 0.001, device="cuda")
        with patch.dict(
            os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"
        ):
            return self.linear(weight.reshape(k, n), scales, bias=bias)

    def test_shared_gemm_preserves_dtype_shape_and_bias(self):
        torch.manual_seed(851)
        bias = torch.linspace(-0.7, 1.1, 1024, device="cuda")
        linear = self.make_linear(bias=bias)
        x = torch.randn(2, 3, 1024, dtype=torch.float16, device="cuda")
        q, scale = self.quantize(x)
        actual = linear.forward_quantized(q, scale, output_dtype=x.dtype)
        self.assertEqual(actual.dtype, x.dtype)
        self.assertEqual(actual.shape, x.shape)
        torch.testing.assert_close(actual, linear(x), rtol=0, atol=0)
        linear.bias = None
        without_bias = linear.forward_quantized(q, scale, output_dtype=torch.bfloat16)
        expected = (without_bias + bias.bfloat16()).to(x.dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fusion_and_prequantized_paths_do_not_requantize(self):
        linear = self.make_linear()
        down = self.make_linear(3072, 1024)
        qkv = self.make_linear(1024, 4096)
        up = self.make_linear(1024, 6144)
        x = torch.ones(1, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.ones_like(x[0])
        gate_up = torch.ones(1, 6144, dtype=x.dtype, device=x.device)
        q, scale = self.quantize(x)
        steps = (
            ("ordinary", lambda: linear(x), 1),
            ("prequantized", lambda: linear.forward_quantized(
                q, scale, output_dtype=x.dtype
            ), 0),
            ("silu", lambda: down.forward_silu_and_mul_quantized(gate_up), 0),
            ("qkv_norm", lambda: qkv.forward_rmsnorm_quantized(x, gamma, 1e-6), 0),
            ("up_norm", lambda: up.forward_rmsnorm_quantized(x, gamma, 1e-6), 0),
        )
        for name, run, expected_quantize_count in steps:
            with self.subTest(name=name), patch.object(
                self.quant_module, "_per_token_quant_int8_2d",
                wraps=self.quant_module._per_token_quant_int8_2d,
            ) as quantize, patch.object(
                self.implementation, "int8_gemm_nt",
                wraps=self.implementation.int8_gemm_nt,
            ) as gemm:
                self.assertIsNotNone(run())
                self.assertEqual(quantize.call_count, expected_quantize_count)
                self.assertEqual(gemm.call_count, 1)

    def test_empty_gemm_preserves_shape(self):
        linear = self.make_linear()
        q = torch.empty((2, 0, 1024), dtype=torch.int8, device="cuda")
        scale = torch.empty((2, 0, 1), dtype=torch.float32, device="cuda")
        output = linear.forward_quantized(q, scale, output_dtype=torch.float16)
        self.assertEqual(output.shape, (2, 0, 1024))
        self.assertEqual(output.dtype, torch.float16)

    def test_gemm_rejects_invalid_contract(self):
        linear = self.make_linear()
        q = torch.empty((2, 1024), dtype=torch.int8, device="cuda")
        scale = torch.empty((2, 1), dtype=torch.float32, device="cuda")
        for args in (
            (q.float(), scale),
            (q, scale.bfloat16()),
            (q, scale.view(1, 2)),
            (q, scale.cpu()),
            (q[:, ::2], scale),
            (q[:, :512].repeat(1, 2).T.contiguous().T, scale),
        ):
            with self.subTest(shapes=[t.shape for t in args]), self.assertRaises(ValueError):
                linear.forward_quantized(*args, output_dtype=torch.bfloat16)

    def test_fused_gemm_on_multiple_streams(self):
        from rtp_llm.models_py.modules.base import FusedSiluAndMul

        torch.manual_seed(413)
        linear = self.make_linear(3072, 1024)
        activation = FusedSiluAndMul()
        first, second = (
            torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16)
            for rows in (45, 129)
        )
        expected = (linear(activation(first)), linear(activation(second)))
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        torch.cuda.synchronize()
        results = []
        for stream, x in zip(streams, (first, second)):
            with torch.cuda.stream(stream):
                results.append(linear.forward_silu_and_mul_quantized(x))
        for stream in streams:
            stream.synchronize()
        for actual, reference in zip(results, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_capture_replay_reads_current_input(self):
        from rtp_llm.models_py.modules.base import RMSNorm

        torch.manual_seed(614)
        linear = self.make_linear(1024, 4096)
        x = torch.randn(45, 1024, device="cuda", dtype=torch.bfloat16)
        gamma = torch.ones(1024, device=x.device, dtype=x.dtype)
        norm = RMSNorm(gamma)
        eps = norm.variance_epsilon
        linear.forward_rmsnorm_quantized(x, gamma, eps)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.graph(graph, stream=stream):
            actual = linear.forward_rmsnorm_quantized(x, gamma, eps)
        for _ in range(2):
            x.normal_()
            expected = linear(norm(x))
            graph.replay()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_graph_recapture_uses_lifetime_inputs(self):
        from rtp_llm.models_py.modules.base import RMSNorm

        torch.manual_seed(615)
        linear = self.make_linear(1024, 4096)
        x = torch.randn(45, 1024, device="cuda", dtype=torch.bfloat16)
        gamma = torch.ones(1024, device=x.device, dtype=x.dtype)
        norm = RMSNorm(gamma)
        eps = norm.variance_epsilon
        linear.forward_rmsnorm_quantized(x, gamma, eps)
        torch.cuda.synchronize()
        graphs = []
        captured = []
        for _ in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                captured.append(linear.forward_rmsnorm_quantized(x, gamma, eps))
            graphs.append(graph)
        x.normal_()
        expected = linear(norm(x))
        for graph, output in zip(graphs, captured):
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_capabilities_follow_widths_not_env_mode(self):
        down = self.make_linear(3072, 1024)
        up = self.make_linear(1024, 6144)
        qkv = self.make_linear(1024, 4096)
        self.assertTrue(down.supports_ppu_dense_fusion("silu", 6144))
        self.assertFalse(down.supports_ppu_dense_fusion("silu", 4096))
        self.assertTrue(qkv.supports_ppu_dense_fusion("rmsnorm", 1024))
        self.assertFalse(qkv.supports_ppu_dense_fusion("rmsnorm", 512))
        with self.assertRaisesRegex(ValueError, "PPU dense fusion operation"):
            up.supports_ppu_dense_fusion("gelu", 1024)
        wide = self.make_linear(16384, 8)
        self.assertFalse(wide.supports_ppu_dense_fusion("rmsnorm", 16384))
        self.assertFalse(wide.supports_ppu_dense_fusion("silu", 32768))
        with patch.dict(os.environ, PPU_QWEN3_W8A8_KERNEL_FUSION="invalid"):
            self.assertIsNotNone(self.make_linear())
            self.assertIsNotNone(self.make_linear(3072, 1024)(torch.ones(
                1, 3072, dtype=torch.bfloat16, device="cuda"
            )))

    def test_dense_widths_are_not_a_whitelist(self):
        for k in (64, 127, 128, 512, 1024, 3072, 4096, 6144, 8192):
            with self.subTest(k=k):
                linear = self.make_linear(k, 8)
                self.assertTrue(linear.supports_ppu_dense_fusion("rmsnorm", k))
                self.assertTrue(
                    linear.supports_ppu_dense_fusion("silu", 2 * k)
                )
        linear = self.make_linear(8192, 8)
        self.assertFalse(linear.supports_ppu_dense_fusion("rmsnorm", 8192 * 2))
        self.assertFalse(
            linear.supports_ppu_dense_fusion("silu", 8192 * 4)
        )

    def test_fusion_input_fallbacks_are_explicit(self):
        down = self.make_linear(3072, 1024)
        up = self.make_linear(1024, 6144)
        x = torch.zeros(2, 1024, device="cuda", dtype=torch.bfloat16)
        gamma = torch.ones(1024, device=x.device, dtype=x.dtype)
        self.assertIsNone(up.forward_rmsnorm_quantized(x.float(), gamma, 1e-6))
        self.assertIsNone(up.forward_rmsnorm_quantized(x, gamma.float(), 1e-6))
        self.assertIsNone(up.forward_rmsnorm_quantized(
            x.T.contiguous().T, gamma, 1e-6
        ))
        self.assertIsNone(down.forward_silu_and_mul_quantized(x))
        self.assertIsNone(down.forward_silu_and_mul_quantized(
            torch.empty(6144, 2, device=x.device, dtype=x.dtype).T
        ))

    def test_prefix_shapes_are_preserved(self):
        down = self.make_linear(3072, 1024)
        up = self.make_linear(1024, 6144)
        x = torch.ones(2, 3, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.ones(1024, device=x.device, dtype=x.dtype)
        normalized = up.forward_rmsnorm_quantized(x, gamma, 1e-6)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized.shape, (2, 3, 6144))
        gate_up = torch.ones(2, 3, 6144, dtype=x.dtype, device=x.device)
        activated = down.forward_silu_and_mul_quantized(gate_up)
        self.assertIsNotNone(activated)
        self.assertEqual(activated.shape, (2, 3, 1024))


if __name__ == "__main__":
    unittest.main()
