"""Reproduce the acb + DeepGEMM coexistence crash inside one process.

Creates an acblasLt linear and a DeepGEMM linear for the same projection,
alternates calls, and forces DeepGEMM lazy JIT with large M so both GEMM
stacks are live at once. Any glibc abort fails the test with 134.
"""

import os
import threading
import unittest
from unittest.mock import patch

import torch


def ppu_available():
    return torch.cuda.is_available() and (
        os.environ.get("PPU_HOME") or "ppu" in torch.__version__.lower()
    )


@unittest.skipUnless(ppu_available(), "requires the PPU wheel and hardware")
class AcblasLtMixStressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )

        cls.quantize = staticmethod(per_token_quant_int8)

    def _pair(self, k, n):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            PpuInt8AcblasLtLinearFast,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            PpuInt8DeepGemmLinearFast,
        )

        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.rand((n, 1), device="cuda") * 0.002 + 0.0005
        with patch.dict(os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"):
            acb = PpuInt8AcblasLtLinearFast(weight.reshape(k, n), scales)
            dg = PpuInt8DeepGemmLinearFast(weight.reshape(k, n), scales)
        return acb, dg

    def test_acb_and_deepgemm_coexist(self):
        torch.manual_seed(3)
        shapes = ((1024, 4096), (3072, 1024))
        pairs = [self._pair(k, n) for k, n in shapes]
        errors = []

        def worker(idx):
            try:
                gen = torch.Generator(device="cuda").manual_seed(50 + idx)
                for i in range(120):
                    k, n = shapes[i % len(shapes)]
                    acb, dg = pairs[i % len(pairs)]
                    # acb: within the 640-row budget (fused path)
                    rows = int(torch.randint(8, 641, (1,), generator=gen).item())
                    x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
                    q, s = self.quantize(x)
                    out = acb.forward_quantized(q, s, output_dtype=torch.bfloat16)
                    if not torch.isfinite(out.float()).all():
                        raise AssertionError(f"acb non-finite rows={rows}")
                    # DeepGEMM: >640 forces the lazy JIT path in-process
                    big = int(torch.randint(700, 1600, (1,), generator=gen).item())
                    xb = torch.randn(big, k, dtype=torch.bfloat16, device="cuda")
                    y = dg.forward(xb)
                    if not torch.isfinite(y.float()).all():
                        raise AssertionError(f"dg non-finite rows={big}")
                    if i % 5 == 0:
                        acc, _, r = acb.forward_quantized_int32(x)
                        self.assertGreaterEqual(acc.shape[0], r)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=900)
        self.assertEqual(errors, [], f"worker errors: {errors!r}")
        torch.cuda.synchronize()
        print("\nmix stress OK: acb + deepgemm coexist", flush=True)
