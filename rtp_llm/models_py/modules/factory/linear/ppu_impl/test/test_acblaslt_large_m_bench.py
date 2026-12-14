"""Compare DeepGEMM vs acblasLt linear at real batched-prefill M.

The earlier microbench only covered M=22..128. Service batches often land at
M=320..2048, where acb chunks above 640 rows, so this sweeps those shapes and
reports host launch time and stream time per call.
"""

import os
import sys
import time
import unittest
from unittest.mock import patch

import torch


def ppu_available():
    return torch.cuda.is_available() and (
        os.environ.get("PPU_HOME") or "ppu" in torch.__version__.lower()
    )


SHAPES = ((1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024))
ROWS = (40, 320, 640, 1024, 2048)
ITERS = 50


@unittest.skipUnless(ppu_available(), "requires the PPU wheel and hardware")
class AcblasLtLargeMBench(unittest.TestCase):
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
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            PpuInt8DeepGemmLinearFast,
        )

        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.rand((n, 1), device="cuda") * 0.002 + 0.0005
        with patch.dict(os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"):
            dg = PpuInt8DeepGemmLinearFast(weight.reshape(k, n), scales)
            acb = PpuInt8AcblasLtLinearFast(weight.reshape(k, n), scales)
        return dg, acb

    @staticmethod
    def _time(fn):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        for _ in range(ITERS):
            fn()
        end.record()
        host_us = (time.perf_counter() - t0) * 1e6 / ITERS
        end.synchronize()
        return host_us, start.elapsed_time(end) * 1e3 / ITERS

    def test_large_m(self):
        torch.manual_seed(5)
        for k, n in SHAPES:
            dg, acb = self.make(k, n)
            for rows in ROWS:
                x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
                q, s = self.quantize(x)
                h_dg, s_dg = self._time(
                    lambda: dg.forward_quantized(q, s, output_dtype=x.dtype)
                )
                h_acb, s_acb = self._time(
                    lambda: acb.forward_quantized(q, s, output_dtype=x.dtype)
                )
                sys.stderr.write(
                    f"[{rows}x{k}->{n}] host dg={h_dg:.1f} acb={h_acb:.1f} "
                    f"({h_acb / h_dg:.3f}x) | stream dg={s_dg:.1f} acb={s_acb:.1f} "
                    f"({s_acb / s_dg:.3f}x)\n"
                )
                sys.stderr.flush()


    def test_full_step_host(self):
        """28 layers x 4 projections: compare per-step launch host + stream."""
        torch.manual_seed(9)
        layers = [self.make(k, n) for k, n in SHAPES]
        for rows in (320, 640, 1024):
            xs = [
                (
                    torch.randn(rows, k, dtype=torch.bfloat16, device="cuda"),
                    self.quantize(
                        torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
                    ),
                )
                for k, _ in SHAPES
            ]
            bf16_weights = [
                torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
                for k, n in SHAPES
            ]
            candidates = (
                ("dg", 0),
                ("acb", 1),
                ("bf16", None),
            )
            for tag, idx in candidates:
                if idx is None:
                    linears = bf16_weights
                else:
                    linears = [layer[idx] for layer in layers]

                def call():
                    for _ in range(28):
                        for (k, _n), (x, (q, s)), lin in zip(SHAPES, xs, linears):
                            if tag == "bf16":
                                torch.nn.functional.linear(x, lin)
                            else:
                                lin.forward_quantized(q, s, output_dtype=torch.bfloat16)
                # 112 launches per call; warmup once, then time 5 iterations.
                call()
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                start.record()
                for _ in range(5):
                    call()
                end.record()
                host_us = (time.perf_counter() - t0) * 1e6 / 5
                end.synchronize()
                stream_us = start.elapsed_time(end) * 1e3 / 5
                sys.stderr.write(
                    f"[step M={rows} {tag}] host={host_us:.0f}us "
                    f"stream={stream_us:.0f}us per 112 GEMM\n"
                )
                sys.stderr.flush()


    def test_host_stream_breakdown(self):
        """Four paths at the same shape: BF16, DG raw, acb GEMM-only, acb fused."""
        from rtp_llm.models_py.kernels.ppu.deepgemm_wrapper import int8_gemm_nt
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            _acc_scratch,
        )

        torch.manual_seed(11)
        for k, n in SHAPES:
            dg, acb = self.make(k, n)
            w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
            for rows in (320, 640):
                x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
                q, s = self.quantize(x)
                out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
                acc = _acc_scratch(rows, n, x.device)
                gemm = acb._acblas_state(q, acc)
                paths = (
                    ("bf16", lambda: torch.nn.functional.linear(x, w_bf16)),
                    (
                        "dg_raw",
                        lambda: int8_gemm_nt(
                            (q, s), (dg.weight, dg.weight_scale), out
                        ),
                    ),
                    ("acb_gemm", lambda: gemm.run_gemm()),
                    (
                        "acb_fused",
                        lambda: gemm.run(s, acb.weight_scale, out, rows, torch.Tensor()),
                    ),
                )
                for tag, fn in paths:
                    h, st = self._time(fn)
                    sys.stderr.write(
                        f"[break {rows}x{k}->{n} {tag}] host={h:.1f}us stream={st:.1f}us\n"
                    )
                    sys.stderr.flush()


if __name__ == "__main__":
    unittest.main()
