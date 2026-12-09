"""Concurrency stress for the prebuilt acblasLt op inside the linear wrapper."""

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
class AcblasLtStressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )

        cls.quantize = staticmethod(per_token_quant_int8)

    def make(self, k, n):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            PpuInt8AcblasLtLinearFast,
        )

        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.rand((n, 1), device="cuda") * 0.002 + 0.0005
        with patch.dict(os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"):
            return PpuInt8AcblasLtLinearFast(weight.reshape(k, n), scales)

    def test_concurrent_varied_m(self):
        torch.manual_seed(7)
        shapes = ((1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024))
        linears = [self.make(k, n) for k, n in shapes]
        errors = []
        stop = threading.Event()

        def worker(idx):
            try:
                gen = torch.Generator(device="cuda").manual_seed(100 + idx)
                for i in range(400):
                    k, n = shapes[i % len(shapes)]
                    rows = int(torch.randint(8, 641, (1,), generator=gen).item())
                    lin = linears[i % len(linears)]
                    x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
                    q, s = self.quantize(x)
                    out = lin.forward_quantized(q, s, output_dtype=torch.bfloat16)
                    if not torch.isfinite(out.float()).all():
                        raise AssertionError(f"non-finite out rows={rows}")
                    if i % 7 == 0:
                        acc, act_s, r = lin.forward_quantized_int32(x)
                        self.assertGreaterEqual(acc.shape[0], r)
                stop.set()
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)
                stop.set()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=600)
        self.assertTrue(stop.is_set(), "workers did not finish")
        self.assertEqual(errors, [], f"worker errors: {errors!r}")
        torch.cuda.synchronize()
        print("\nstress OK: 4 threads x 400 forwards", flush=True)
