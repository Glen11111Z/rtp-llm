"""Local tuning sweep for the acblasLt INT8 backend.

Sweeps the knobs that do not need new kernels:
  * which heuristic candidate the library returned (0..7) is fastest,
  * workspace cap (heuristic filter),
  * Triton dequant BLOCK / num_warps.

Manual target; prints tables. Production defaults are unchanged by this test.
"""

import os
import statistics
import time
import unittest
from importlib.util import find_spec

import torch


def ppu_available():
    return find_spec("torch") and torch.cuda.is_available() and (
        os.environ.get("PPU_HOME") or "ppu" in torch.__version__.lower()
    )


SHAPES = (
    (24, 1024, 4096),
    (48, 1024, 4096),
    (24, 1024, 6144),
    (48, 3072, 1024),
    (24, 1024, 1024),
)
WS_SIZES = (1, 1 << 20, 8 << 20, 64 << 20)


@unittest.skipUnless(ppu_available(), "requires the PPU wheel and hardware")
class AcblasLtTuningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl import (
            int8_acblaslt_backend as backend,
        )

        cls.quantize = staticmethod(per_token_quant_int8)
        cls.backend = backend
        cls.ext = backend._load_ext()
        torch.manual_seed(7)

    @staticmethod
    def stream_us(fn, iters=300):
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1e3 / iters

    @staticmethod
    def host_us(fn, iters=80):
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e6)
        torch.cuda.synchronize()
        return statistics.median(ts)

    def make_inputs(self, rows, k, n):
        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        q, s = self.quantize(x)
        acc = torch.empty((rows, n), dtype=torch.int32, device="cuda")
        ws = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
        return weight, q, s, acc, ws

    def test_sweep(self):
        for rows, k, n in SHAPES:
            weight, q, s, acc, ws64 = self.make_inputs(rows, k, n)
            ref = None
            cands = []
            gems = []
            print(f"\n=== shape {rows}x{k}->{n} ===", flush=True)
            for pick in range(8):
                try:
                    g = self.ext.Int8Gemm(q, weight, acc, ws64, pick)
                except RuntimeError:
                    continue
                g.run()
                torch.cuda.synchronize()
                out = acc.clone()
                if ref is None:
                    ref = out
                    exact = True
                else:
                    exact = torch.equal(out, ref)
                st = self.stream_us(g.run)
                hs = self.host_us(g.run)
                cands.append((st, pick, g.algo(), g.workspace_required(), hs, exact))
                gems.append((pick, g))
                print(
                    f"pick={pick} algo={g.algo()} ws_need={g.workspace_required()} "
                    f"stream={st:.1f}us host={hs:.1f}us exact={exact}",
                    flush=True,
                )
            if not cands:
                print("no usable candidates", flush=True)
                continue
            # Second pass: every algo binary is now warm; this is what the 111
            # remaining layers see. Last match per algo id wins.
            warm = []
            for pick, g in gems:
                st = self.stream_us(g.run)
                warm.append((st, pick, g.algo()))
                print(f"warm pick={pick} algo={g.algo()} stream={st:.1f}us", flush=True)
            warm.sort()
            best_stream, best_pick = warm[0][0], warm[0][1]
            pick0_warm = next((w[0] for w in warm if w[1] == 0), float("nan"))
            print(
                f"-> best warm pick={best_pick} stream={best_stream:.1f}us "
                f"(pick0 warm={pick0_warm:.1f}us)",
                flush=True,
            )

            for wsb in WS_SIZES:
                ws = torch.empty(wsb, dtype=torch.uint8, device="cuda")
                try:
                    g = self.ext.Int8Gemm(q, weight, acc, ws, best_pick)
                    g.run()
                    torch.cuda.synchronize()
                    st = self.stream_us(g.run)
                    print(
                        f"ws={wsb / (1 << 20):.1f}MB stream={st:.1f}us "
                        f"algo={g.algo()} need={g.workspace_required()}",
                        flush=True,
                    )
                except RuntimeError as exc:
                    print(f"ws={wsb / (1 << 20):.1f}MB failed: {exc}", flush=True)

            # dequant sweep on the best candidate's int32 output
            g = self.ext.Int8Gemm(q, weight, acc, ws64, best_pick)
            g.run()
            torch.cuda.synchronize()
            out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
            wscale = torch.full((n, 1), 0.001, device="cuda")
            ref_out = None
            results = []
            for block in (256, 1024, 2048, 4096, 8192):
                for warps in (4, 8, 16):
                    if block < n // 2 and block != 256:
                        continue
                    def run_dq(block=block, warps=warps):
                        self.backend._dequant(
                            acc, s, wscale, out, block=block, warps=warps
                        )
                    run_dq()
                    torch.cuda.synchronize()
                    if ref_out is None:
                        ref_out = out.clone()
                        exact = True
                    else:
                        exact = torch.equal(out, ref_out)
                    st = self.stream_us(run_dq, iters=2000)
                    results.append((st, block, warps, exact))
                    print(
                        f"dequant block={block} warps={warps} stream={st:.2f}us "
                        f"exact={exact}",
                        flush=True,
                    )
            results.sort()
            print(
                f"-> best dequant block={results[0][1]} warps={results[0][2]} "
                f"stream={results[0][0]:.2f}us",
                flush=True,
            )

            # combined gemm+dequant with best knobs vs defaults
            def run_best():
                g.run()
                self.backend._dequant(
                    acc, s, wscale, out,
                    block=results[0][1], warps=results[0][2],
                )

            def run_default():
                g.run()
                self.backend._dequant(acc, s, wscale, out)

            print(
                f"combined: best={self.stream_us(run_best):.1f}us "
                f"default={self.stream_us(run_default):.1f}us",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
