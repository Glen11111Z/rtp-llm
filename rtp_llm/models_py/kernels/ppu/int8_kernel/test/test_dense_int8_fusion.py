"""Compare the experimental kernels with the installed PPU wheel's operations."""

import unittest

import torch

from rtp_llm.device.device_type import is_ppu


ROWS = (0, 1, 45, 127, 128, 129, 512, 1520, 2279, 4096, 6133)


def comparison_metrics(reference, actual):
    ref_q, ref_scale = reference
    q, scale = actual
    if q.numel() == 0:
        return {"int8_mismatches": 0, "int8_max_difference": 0,
                "scale_max_abs": 0.0, "scale_max_rel": 0.0}
    q_diff = (ref_q.to(torch.int16) - q.to(torch.int16)).abs()
    scale_diff = (ref_scale - scale).abs()
    return {
        "int8_mismatches": (q_diff != 0).sum().item(),
        "int8_max_difference": q_diff.max().item(),
        "scale_max_abs": scale_diff.max().item(),
        "scale_max_rel": (scale_diff / ref_scale.abs()).max().item(),
    }


@unittest.skipUnless(is_ppu(), "requires the PPU wheel and hardware")
class DenseInt8FusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.kernels.ppu.int8_kernel import (
            fused_dense_silu_mul_int8_quant,
            fused_rmsnorm_int8_quant,
        )
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )
        from rtp_llm.models_py.modules.base import FusedSiluAndMul, RMSNorm

        cls.silu = staticmethod(fused_dense_silu_mul_int8_quant.silu_mul_per_token_quant_int8_dense)
        cls.norm = staticmethod(fused_rmsnorm_int8_quant.rmsnorm_per_token_quant_int8_dense)
        cls.quantize = staticmethod(per_token_quant_int8)
        cls.activation = FusedSiluAndMul()
        cls.rms_norm = RMSNorm(
            torch.linspace(0.05, 2.0, 1024, device="cuda", dtype=torch.bfloat16),
            eps=1e-6,
        )

    def assert_quantized_equal(self, reference, actual, rows, width):
        q, scale = actual
        self.assertEqual(q.shape, (rows, width))
        self.assertEqual(scale.shape, (rows, 1))
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertTrue(q.is_contiguous() and scale.is_contiguous())
        self.assertTrue(torch.equal(reference[0], q) and torch.equal(reference[1], scale),
                        comparison_metrics(reference, actual))

    def test_gate_first_silu_matches_wheel(self):
        torch.manual_seed(438)
        for rows in ROWS:
            with self.subTest(rows=rows):
                data = torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16)
                data[:, :3072] *= 6
                data[:, 3072:] += 2
                if rows:
                    data[0].zero_()
                activated = self.activation(data) if rows else data[:, :3072]
                self.assert_quantized_equal(self.quantize(activated), self.silu(data), rows, 3072)

    def test_rmsnorm_matches_wheel(self):
        torch.manual_seed(649)
        for rows in ROWS:
            with self.subTest(rows=rows):
                data = torch.randn(rows, 1024, device="cuda", dtype=torch.bfloat16)
                if rows:
                    data[0].mul_(1e-8)
                    data[-1].mul_(1e6)
                normalized = self.rms_norm(data) if rows else data
                self.assert_quantized_equal(
                    self.quantize(normalized),
                    self.norm(data, self.rms_norm.weight, self.rms_norm.variance_epsilon),
                    rows,
                    1024,
                )

    def test_quant_reference_rounds_signed_half_ties_away_from_zero(self):
        data = torch.zeros((1, 1024), device="cuda", dtype=torch.bfloat16)
        data[0, :5] = torch.tensor([127, 0.5, -0.5, 2.5, -2.5], device="cuda")
        q, scale = self.quantize(data)
        self.assertEqual(q[0, :5].tolist(), [127, 1, -1, 3, -3])
        self.assertEqual(scale.item(), 1.0)

    def test_nonfinite_rows_match_wheel(self):
        for width, baseline, fused in (
            (6144, self.activation, self.silu),
            (1024, self.rms_norm, lambda x: self.norm(
                x, self.rms_norm.weight, self.rms_norm.variance_epsilon
            )),
        ):
            with self.subTest(width=width):
                x = torch.ones(4, width, device="cuda", dtype=torch.bfloat16)
                x[0, 1] = float("nan")
                x[1, 2] = float("inf")
                x[2, 3] = float("-inf")
                x[3, 4] = torch.finfo(x.dtype).max
                expected_q, expected_scale = self.quantize(baseline(x))
                q, scale = fused(x)
                torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
                torch.testing.assert_close(
                    scale, expected_scale, rtol=0, atol=0, equal_nan=True
                )

    def test_rejects_unsupported_inputs_before_launch(self):
        args = {"device": "cuda", "dtype": torch.bfloat16}
        for gate_up in (
            torch.empty(2, 6144),
            torch.empty(2, 6144, **args).float(),
            torch.empty(2, 6143, **args),
            torch.empty(6144, 2, **args).T,
            torch.empty(1, 2, 6144, **args),
        ):
            with self.assertRaises(ValueError):
                self.silu(gate_up)
        x = torch.empty(2, 1024, **args)
        for weight in (
            torch.empty(1024),
            torch.empty(1024, **args).float(),
            torch.empty(1023, **args),
            torch.empty(2048, **args)[::2],
        ):
            with self.assertRaises(ValueError):
                self.norm(x, weight, 1e-6)


if __name__ == "__main__":
    unittest.main()
