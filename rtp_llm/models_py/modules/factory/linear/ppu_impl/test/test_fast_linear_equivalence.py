"""Bitwise equivalence between the migrated W8A8 Linear and its fast subclass.

The fast subclass only removes host-side views/casts and a semantic no-op
num_sms context manager, so every output must match the migrated implementation
bit for bit on the same weights and inputs.
"""

import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch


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
class FastLinearEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear import (
            PpuInt8DeepGemmLinear,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            PpuInt8DeepGemmLinearFast,
            _per_token_quant_int8_2d,
            _quant_scratch,
            linear_out_scratch,
        )

        cls.quantize = staticmethod(per_token_quant_int8)
        cls.quantize_2d = staticmethod(_per_token_quant_int8_2d)
        cls.scratch = staticmethod(_quant_scratch)
        cls.out_scratch = staticmethod(linear_out_scratch)
        cls.classes = (PpuInt8DeepGemmLinear, PpuInt8DeepGemmLinearFast)

    def make_pair(self, k=1024, n=1024, bias=None):
        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.full((n, 1), 0.001, device="cuda")
        with patch.dict(os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"):
            return [
                cls(weight.reshape(k, n), scales, bias=bias)
                for cls in self.classes
            ]

    def assert_identical(self, actual, expected):
        if expected is None:
            self.assertIsNone(actual)
            return
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual, expected))

    def test_quantize_2d_fast_path_is_bitwise_identical(self):
        for shape in ((1, 1024), (22, 1024), (256, 3072)):
            x = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
            q_ref, s_ref = self.quantize(x)
            q_fast, s_fast = self.quantize_2d(x)
            self.assertTrue(torch.equal(q_ref, q_fast))
            self.assertTrue(torch.equal(s_ref, s_fast))

    def test_forward_matches_for_2d_and_3d_inputs(self):
        torch.manual_seed(851)
        base, fast = self.make_pair()
        for dtype in (torch.bfloat16, torch.float16):
            for shape in ((1, 1024), (22, 1024), (7, 22, 1024)):
                x = torch.randn(*shape, dtype=dtype, device="cuda")
                with self.subTest(dtype=dtype, shape=shape):
                    self.assert_identical(fast(x), base(x))

    def test_forward_matches_with_bias(self):
        bias = torch.linspace(-0.7, 1.1, 1024, device="cuda")
        base, fast = self.make_pair(bias=bias)
        x = torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")
        self.assert_identical(fast(x), base(x))

    def test_empty_input_preserves_shape(self):
        base, fast = self.make_pair()
        x = torch.empty(0, 1024, dtype=torch.bfloat16, device="cuda")
        self.assert_identical(fast(x), base(x))

    def test_quant_scratch_reuses_storage_within_bucket(self):
        q10, s10 = self.scratch(10, 1024, torch.device("cuda"))
        q20, s20 = self.scratch(20, 1024, torch.device("cuda"))
        self.assertIsNotNone(q10)
        self.assertEqual(q10.shape, (10, 1024))
        self.assertEqual(q20.shape, (20, 1024))
        self.assertEqual(q10.data_ptr(), q20.data_ptr())
        self.assertEqual(s10.data_ptr(), s20.data_ptr())
        q10_again, s10_again = self.scratch(10, 1024, torch.device("cuda"))
        self.assertIs(q10_again, q10)
        self.assertIs(s10_again, s10)

        q_wide, _ = self.scratch(20, 3072, torch.device("cuda"))
        self.assertNotEqual(q20.data_ptr(), q_wide.data_ptr())

        q_big, s_big = self.scratch(8192, 1024, torch.device("cuda"))
        self.assertIsNone(q_big)
        self.assertIsNone(s_big)

    def test_linear_out_scratch_reuses_view(self):
        o10 = self.out_scratch(10, 4096, torch.device("cuda"))
        o20 = self.out_scratch(20, 4096, torch.device("cuda"))
        self.assertEqual(o10.shape, (10, 4096))
        self.assertEqual(o10.dtype, torch.bfloat16)
        self.assertEqual(o10.data_ptr(), o20.data_ptr())
        self.assertIs(self.out_scratch(10, 4096, torch.device("cuda")), o10)
        self.assertIsNone(self.out_scratch(8192, 4096, torch.device("cuda")))

    def test_out_buffer_paths_match_allocating_paths(self):
        base, fast = self.make_pair()
        base_up, fast_up = self.make_pair(1024, 6144)
        base_down, fast_down = self.make_pair(3072, 1024)
        x = torch.randn(30, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        gate_up = torch.randn(30, 6144, dtype=torch.bfloat16, device="cuda")

        q, scale = self.quantize(x)
        out = self.out_scratch(30, 1024, torch.device("cuda"))
        self.assert_identical(
            fast.forward_quantized(q, scale, output_dtype=x.dtype, out=out),
            base.forward_quantized(q, scale, output_dtype=x.dtype),
        )
        out_ref = self.out_scratch(30, 4096, torch.device("cuda"))
        self.assert_identical(
            fast.forward_rmsnorm_quantized(x, gamma, 1e-6, out=out_ref),
            base.forward_rmsnorm_quantized(x, gamma, 1e-6),
        )
        out_up = self.out_scratch(30, 6144, torch.device("cuda"))
        self.assert_identical(
            fast_up.forward_rmsnorm_quantized(x, gamma, 1e-6, out=out_up),
            base_up.forward_rmsnorm_quantized(x, gamma, 1e-6),
        )
        out_down = self.out_scratch(30, 1024, torch.device("cuda"))
        self.assert_identical(
            fast_down.forward_silu_and_mul_quantized(gate_up, out=out_down),
            base_down.forward_silu_and_mul_quantized(gate_up),
        )

    def test_repeated_calls_across_shapes_stay_bitwise_equal(self):
        torch.manual_seed(97)
        base, fast = self.make_pair()
        # 22 and 30 share the 64-row bucket, which exercises scratch reuse.
        for rows in (22, 30, 22, 1, 64):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            with self.subTest(rows=rows):
                self.assert_identical(fast(x), base(x))

    def test_fused_paths_match(self):
        x = torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        gate_up = torch.randn(22, 6144, dtype=torch.bfloat16, device="cuda")
        base_qkv, fast_qkv = self.make_pair(1024, 4096)
        base_up, fast_up = self.make_pair(1024, 6144)
        base_down, fast_down = self.make_pair(3072, 1024)
        with self.subTest("rmsnorm"):
            self.assert_identical(
                fast_qkv.forward_rmsnorm_quantized(x, gamma, 1e-6),
                base_qkv.forward_rmsnorm_quantized(x, gamma, 1e-6),
            )
        with self.subTest("silu"):
            self.assert_identical(
                fast_down.forward_silu_and_mul_quantized(gate_up),
                base_down.forward_silu_and_mul_quantized(gate_up),
            )
        with self.subTest("prequantized"):
            q, scale = self.quantize(x)
            self.assert_identical(
                fast_up.forward_quantized(q, scale, output_dtype=x.dtype),
                base_up.forward_quantized(q, scale, output_dtype=x.dtype),
            )
        # 3D inputs bypass the scratch pool and fall back to the migrated path.
        x3 = torch.randn(2, 22, 1024, dtype=torch.bfloat16, device="cuda")
        gate_up3 = torch.randn(2, 22, 6144, dtype=torch.bfloat16, device="cuda")
        with self.subTest("rmsnorm_3d"):
            self.assert_identical(
                fast_qkv.forward_rmsnorm_quantized(x3, gamma, 1e-6),
                base_qkv.forward_rmsnorm_quantized(x3, gamma, 1e-6),
            )
        with self.subTest("silu_3d"):
            self.assert_identical(
                fast_down.forward_silu_and_mul_quantized(gate_up3),
                base_down.forward_silu_and_mul_quantized(gate_up3),
            )


if __name__ == "__main__":
    unittest.main()
