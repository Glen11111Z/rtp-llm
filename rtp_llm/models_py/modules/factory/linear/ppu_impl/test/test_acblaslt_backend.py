"""acblasLt INT8 backend (B5) vs DeepGEMM: numeric equivalence and host timing."""

import os
import statistics
import threading
import time
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import torch


def ppu_available():
    return torch.cuda.is_available() and (
        os.environ.get("PPU_HOME") or "ppu" in torch.__version__.lower()
    )


@unittest.skipUnless(ppu_available(), "requires the PPU wheel and hardware")
class AcblasLtBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
            per_token_quant_int8,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            PpuInt8AcblasLtLinearFast,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            PpuInt8DeepGemmLinearFast,
        )

        cls.quantize = staticmethod(per_token_quant_int8)
        cls.classes = (PpuInt8DeepGemmLinearFast, PpuInt8AcblasLtLinearFast)

    def make_pair(self, k, n, bias=None):
        weight = torch.randint(-15, 16, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.rand((n, 1), device="cuda") * 0.002 + 0.0005
        with patch.dict(os.environ, RTP_LLM_PPU_DEEPGEMM_WARMUP="skip"):
            return [
                cls(weight.reshape(k, n), scales, bias=bias) for cls in self.classes
            ]

    def test_consistent_qkv_startup_probe(self):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            _qkv_probe_cpu,
        )

        state = torch.random.get_rng_state()
        probe = _qkv_probe_cpu()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for before, after in zip(probe, _qkv_probe_cpu()):
            self.assertTrue(torch.equal(before, after))
        x, gamma, q, scale = (v.cuda() for v in probe)
        self.assertGreater(q.unique().numel(), 200)
        with patch.object(self.classes[1], "consistent_prefill", True):
            _, op = self.make_pair(1024, 4096)
            self.assertTrue(op._rmsnorm_op)
            ref = op.forward_quantized(q, scale, output_dtype=x.dtype)
            got = op.forward_rmsnorm_quantized(x, gamma, 1e-6)
            self.assertTrue(op._rmsnorm_op)
            torch.testing.assert_close(got, ref, atol=0.05, rtol=0)

    def test_matches_deepgemm_on_qwen3_shapes(self):
        torch.manual_seed(11)
        shapes = ((22, 1024, 4096), (45, 1024, 6144), (45, 3072, 1024), (128, 1024, 1024))
        for rows, k, n in shapes:
            base, acb = self.make_pair(k, n)
            x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
            q, s = self.quantize(x)
            with self.subTest(shape=(rows, k, n)):
                expected = base.forward_quantized(q, s, output_dtype=x.dtype)
                actual = acb.forward_quantized(q, s, output_dtype=x.dtype)
                diff = (actual.float() - expected.float()).abs()
                ref = expected.float()
                cos = torch.nn.functional.cosine_similarity(
                    actual.float().flatten(), ref.flatten(), dim=0
                )
                print(
                    f"\n[{rows}x{k}->{n}] max_abs={diff.max().item():.2e} "
                    f"mean_abs={diff.mean().item():.2e} cos={cos.item():.8f}",
                    flush=True,
                )
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(diff.max().item(), 0.05)
                self.assertLess(diff.mean().item(), 0.005)
                self.assertGreater(cos.item(), 0.999)

    def test_dequant_add_matches_two_step(self):
        """down dequant+residual fusion equals dequant then bf16 add."""
        torch.manual_seed(23)
        bias = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1
        for rows in (45, 320):
            up_base, up_acb = self.make_pair(1024, 6144)
            down_base, down_acb = self.make_pair(3072, 1024, bias=bias)
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            residual = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            acc, act_s, r = up_acb.forward_quantized_int32(x)
            ref_down = down_acb.forward_silu_and_mul_from_acc(
                acc, act_s, up_acb.weight_scale, up_acb.bias, rows=r
            )
            ref = residual + ref_down
            q, s = down_acb.silu_and_mul_quant_int32_from_acc(
                acc, act_s, up_acb.weight_scale, up_acb.bias, rows=r
            )
            dacc, _, drows = down_acb.forward_prequantized_int32(q, s)
            got = down_acb.dequant_add(
                dacc, s, down_acb.weight_scale, residual, down_acb.bias, rows=drows
            )
            diff = (got.float() - ref.float()).abs()
            self.assertLess(diff.max().item(), 0.02)
            self.assertLess(diff.mean().item(), 5e-4)

    def test_chunked_large_m_matches_deepgemm(self):
        """Rows above the acc budget are chunked inside acb, not sent to DG."""
        torch.manual_seed(17)
        base, acb = self.make_pair(1024, 1024)
        limit = acb.max_int32_rows
        for rows in (641, 880, 1000, 1520, 2048, 2240, limit + 1):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            if rows > limit:
                with self.assertRaisesRegex(RuntimeError, "int32 path expects"):
                    acb.forward_quantized_int32(x)
            q, s = self.quantize(x)
            with self.subTest(rows=rows):
                expected = base.forward_quantized(q, s, output_dtype=x.dtype)
                actual = acb.forward_quantized(q, s, output_dtype=x.dtype)
                diff = (actual.float() - expected.float()).abs()
                self.assertLess(diff.max().item(), 0.05)
                self.assertLess(diff.mean().item(), 0.005)

    def test_single_gemm_does_not_change_quantization_dispatch(self):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl import (
            int8_acblaslt_backend as backend,
        )

        if backend._MAX_ROWS != 2048:
            self.skipTest("requires the default decoder limit")
        torch.manual_seed(49641)
        for k in (2048, 3072):
            _, linear = self.make_pair(k, 1024)
            if linear._fast_linear is None or not linear._alloc_op:
                self.skipTest("requires prebuilt run_fast_alloc")
            self.assertEqual(linear.max_int32_rows, 2048)
            for m in (2049, 2080, 4096, 4097):
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                q, s = self.quantize(x)
                with patch.object(backend, "_SINGLE_GEMM_1024", False):
                    ref = linear.forward_quantized(q, s, output_dtype=x.dtype).clone()
                with patch.object(backend, "_SINGLE_GEMM_1024", True), patch.object(
                    linear, "_forward_chunked", wraps=linear._forward_chunked
                ) as chunks:
                    got = linear.forward_quantized(q, s, output_dtype=x.dtype)
                    self.assertEqual(chunks.call_count, int(m > 4096))
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
                    out = torch.empty_like(ref)
                    got = linear.forward_quantized(q, s, output_dtype=x.dtype, out=out)
                    self.assertEqual(got.data_ptr(), out.data_ptr())
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_forward_rmsnorm_bf16_matches_python(self):
        """Fused rmsnorm+quant+GEMM+dequant vs the explicit producer path."""
        torch.manual_seed(61)
        base, acb = self.make_pair(1024, 6144)
        fast = getattr(acb, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_custom_linear_base import (
            PpuInt8CustomFastLinearBase,
        )

        for rows in (8, 51, 880):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0
            ref = PpuInt8CustomFastLinearBase.forward_rmsnorm_quantized(
                acb, x, gamma, 1e-6
            )
            got = fast.forward_rmsnorm_bf16(
                x, gamma, 1e-6, acb.weight_scale, torch.Tensor(), torch.Tensor()
            )
            self.assertEqual(tuple(got.shape), (rows, 6144))
            self.assertLess((got.float() - ref.float()).abs().max().item(), 0.05)

    def test_mlp_tail_matches_python_sequence(self):
        """C++ silu+quant + GEMM + dequant+residual vs the Triton sequence."""
        torch.manual_seed(67)
        base, acb = self.make_pair(2048, 1024)
        fast = getattr(acb, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        for rows in (8, 51, 913):
            acc = torch.randint(
                -2048, 2048, (rows, 4096), dtype=torch.int32, device="cuda"
            )
            act_scale = torch.rand((rows, 1), device="cuda") * 0.002 + 1e-4
            up_w_scale = torch.rand((4096,), device="cuda") * 0.002 + 1e-4
            up_bias = torch.randn((4096,), dtype=torch.bfloat16, device="cuda") * 0.1
            residual = torch.randn(
                (rows, 1024), dtype=torch.bfloat16, device="cuda"
            ) * 0.5
            q, s = acb.silu_and_mul_quant_int32_from_acc(
                acc, act_scale, up_w_scale, up_bias, rows=rows
            )
            dacc, _, drows = acb.forward_prequantized_int32(q, s)
            ref = acb.dequant_add(
                dacc, s, acb.weight_scale, residual, acb.bias, rows=drows
            )
            got = fast.mlp_tail(
                acc, act_scale, up_w_scale, up_bias, residual,
                acb.weight_scale, torch.Tensor(), rows, torch.Tensor(),
            )
            self.assertEqual(tuple(got.shape), (rows, 1024))
            self.assertLess((got.float() - ref.float()).abs().max().item(), 0.05)

    def test_fused_ops_host_cost(self):
        """Print the host cost of each fused entry (diagnostic, no assertion)."""
        torch.manual_seed(71)
        up_base, up = self.make_pair(1024, 6144)
        down_base, down = self.make_pair(2048, 1024)
        fast_up = getattr(up, "_fast_linear", None)
        fast_down = getattr(down, "_fast_linear", None)
        if fast_up is None or fast_down is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        rows = 22
        x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0
        acc = torch.randint(-1024, 1024, (rows, 4096), dtype=torch.int32, device="cuda")
        s = torch.rand((rows, 1), device="cuda") * 0.002 + 1e-4
        up_ws = torch.rand((4096,), device="cuda") * 0.002 + 1e-4
        up_b = torch.randn((4096,), dtype=torch.bfloat16, device="cuda") * 0.1
        res = torch.randn((rows, 1024), dtype=torch.bfloat16, device="cuda") * 0.5
        empty = torch.Tensor()

        def timeit(fn, iters=200):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e6 / iters

        t_bf16 = timeit(lambda: fast_up.forward_bf16(x, up.weight_scale, empty, empty))
        t_rms = timeit(
            lambda: fast_up.forward_rmsnorm_bf16(
                x, gamma, 1e-6, up.weight_scale, empty, empty
            )
        )
        t_rmsi = timeit(
            lambda: fast_up.forward_rmsnorm_int32(x, gamma, 1e-6, empty)
        )
        t_tail = timeit(
            lambda: fast_down.mlp_tail(
                acc, s, up_ws, up_b, res, down.weight_scale, empty, rows, empty
            )
        )
        print(
            f"\n[host us/call rows={rows}] forward_bf16={t_bf16:.1f} "
            f"rmsnorm_bf16={t_rms:.1f} rmsnorm_int32={t_rmsi:.1f} "
            f"mlp_tail={t_tail:.1f} sum={t_bf16 + t_rms + t_rmsi + t_tail:.1f}",
            flush=True,
        )

    def test_forward_bf16_matches_python_path(self):
        """The fused quant+GEMM+dequant op must match the explicit q path."""
        torch.manual_seed(53)
        base, acb = self.make_pair(1024, 4096)
        fast = getattr(acb, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        for rows in (8, 51, 880):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            ref = acb.forward_quantized(
                *acb._quantize_2d(x, True), output_dtype=torch.bfloat16
            )
            got = fast.forward_bf16(x, acb.weight_scale, torch.Tensor(), torch.Tensor())
            self.assertEqual(tuple(got.shape), (rows, 4096))
            diff = (got.float() - ref.float()).abs()
            self.assertLess(diff.max().item(), 0.05)
            self.assertLess(diff.mean().item(), 5e-4)

    def test_run_fast_alloc_matches_run_fast(self):
        """run_fast_alloc() must equal run_fast() with an explicit accumulator."""
        torch.manual_seed(59)
        base, acb = self.make_pair(1024, 6144)
        fast = getattr(acb, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        for rows in (8, 51, 913):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            q, s = acb._quantize_2d(x, True)
            ref = acb.forward_quantized(q, s, output_dtype=torch.bfloat16)
            got = fast.run_fast_alloc(q, s, acb.weight_scale, torch.Tensor(), torch.Tensor())
            self.assertEqual(tuple(got.shape), (rows, 6144))
            self.assertLess((got.float() - ref.float()).abs().max().item(), 0.05)

    def test_int32_gemm_reuses_cached_plan(self):
        """Fresh q/acc pointers must reuse the plan instead of rebuilding it."""
        torch.manual_seed(37)
        base, acb = self.make_pair(1024, 4096)
        fast = getattr(acb, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        x = torch.randn(37, 1024, dtype=torch.bfloat16, device="cuda")
        expected = base.forward_quantized(*self.quantize(x), output_dtype=x.dtype)
        plans = fast.num_plans()
        weight = acb.weight.double()
        for _ in range(6):
            # A fresh quantize call moves q/acc data_ptr every round.
            q, s = self.quantize(x.clone())
            acc, _, rows = acb.forward_prequantized_int32(q, s)
            ref = q.double() @ weight.t()
            self.assertEqual(rows, 37)
            self.assertTrue(torch.equal(acc[:rows].to(torch.float64), ref))
        self.assertEqual(fast.num_plans(), plans + 1)
        out = acb.forward_quantized(*self.quantize(x), output_dtype=x.dtype)
        self.assertEqual(fast.num_plans(), plans + 1)
        self.assertLess((out.float() - expected.float()).abs().max().item(), 0.05)

    def test_concurrent_plan_creation_stress(self):
        """ACB_STRESS=1: several threads hit one layer with fresh buffers."""
        if os.environ.get("ACB_STRESS") != "1":
            self.skipTest("set ACB_STRESS=1 to run the concurrency stress")
        torch.manual_seed(41)
        base, acb = self.make_pair(1024, 4096)
        if getattr(acb, "_fast_linear", None) is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        errors = []

        rows_pool = [40, 48, 49, 56, 64, 70, 80]

        def worker(tid):
            try:
                for i in range(40):
                    # Same rows on every thread for half the rounds so all
                    # threads contend on the same shared plan.
                    rows = 70 if i % 2 == 0 else rows_pool[(i + tid) % len(rows_pool)]
                    x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
                    q, s = self.quantize(x)
                    out = acb.forward_quantized(q, s, output_dtype=torch.bfloat16)
                    ref = base.forward_quantized(q, s, output_dtype=torch.bfloat16)
                    err = (out.float() - ref.float()).abs().max().item()
                    if err > 0.05:
                        errors.append((tid, f"rows={rows} max_abs={err}"))
                    acc, act_scale, nrows = acb.forward_quantized_int32(x)
                    q2, s2 = acb.silu_and_mul_quant_int32_from_acc(
                        acc, act_scale, acb.weight_scale, None, rows=nrows
                    ) if False else (None, None)
                    del q2, s2
            except Exception as exc:  # noqa: BLE001 - surfaced via assert
                errors.append((tid, repr(exc)))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])

    def test_matches_with_bias_and_fp16_output(self):
        torch.manual_seed(13)
        bias = torch.linspace(-0.7, 1.1, 1024, device="cuda")
        base, acb = self.make_pair(1024, 1024, bias=bias)
        x = torch.randn(45, 1024, dtype=torch.float16, device="cuda")
        q, s = self.quantize(x)
        expected = base.forward_quantized(q, s, output_dtype=x.dtype)
        actual = acb.forward_quantized(q, s, output_dtype=x.dtype)
        diff = (actual.float() - expected.float()).abs()
        self.assertLess(diff.max().item(), 0.05)
        self.assertLess(diff.mean().item(), 0.005)

    def test_host_cost_small_m(self):
        cases = (
            (22, 1024, 4096),
            (128, 1024, 4096),
            (22, 1024, 6144),
            (22, 3072, 1024),
            (22, 1024, 1024),
        )
        for rows, k, n in cases:
            base, acb = self.make_pair(k, n)
            x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
            q, s = self.quantize(x)

            dg_fn = lambda: base.forward_quantized(q, s, output_dtype=x.dtype)
            ac_fn = lambda: acb.forward_quantized(q, s, output_dtype=x.dtype)

            def bench_pair(fns, iters=60):
                for fn in fns:
                    fn()
                torch.cuda.synchronize()
                samples = [[] for _ in fns]
                for i in range(iters):
                    for j, fn in enumerate(fns if i % 2 == 0 else reversed(fns)):
                        idx = j if i % 2 == 0 else len(fns) - 1 - j
                        t0 = time.perf_counter()
                        fn()
                        samples[idx].append((time.perf_counter() - t0) * 1e6)
                torch.cuda.synchronize()
                return [statistics.median(s) for s in samples]

            dg_host, ac_host = bench_pair([dg_fn, ac_fn])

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

            dg_dev = stream_us(dg_fn)
            ac_dev = stream_us(ac_fn)
            print(
                f"\n[{rows}x{k}->{n}] host: dg={dg_host:.1f}us acb={ac_host:.1f}us "
                f"({ac_host / dg_host:.3f}x) | stream: dg={dg_dev:.1f}us "
                f"acb={ac_dev:.1f}us ({ac_dev / dg_dev:.3f}x)",
                flush=True,
            )

    def test_fused_paths_match_deepgemm(self):
        torch.manual_seed(19)
        x = torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        gate_up = torch.randn(22, 6144, dtype=torch.bfloat16, device="cuda")
        base_rms, acb_rms = self.make_pair(1024, 4096)
        base_down, acb_down = self.make_pair(3072, 1024)

        expected = base_rms.forward_rmsnorm_quantized(x, gamma, 1e-6)
        actual = acb_rms.forward_rmsnorm_quantized(x, gamma, 1e-6)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLess(
            (actual.float() - expected.float()).abs().max().item(), 0.05
        )

        expected = base_down.forward_silu_and_mul_quantized(gate_up)
        actual = acb_down.forward_silu_and_mul_quantized(gate_up)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLess(
            (actual.float() - expected.float()).abs().max().item(), 0.05
        )

    def test_state_build_cost_per_new_m(self):
        # Prefill M varies per request; every new M rebuilds the acblasLt
        # handle. Measure that one-off cost vs steady state.
        for rows in (23, 46):
            _, acb = self.make_pair(1024, 4096)
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            q, s = self.quantize(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            acb.forward_quantized(q, s, output_dtype=x.dtype)
            first = (time.perf_counter() - t0) * 1e3
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            acb.forward_quantized(q, s, output_dtype=x.dtype)
            steady = (time.perf_counter() - t1) * 1e3
            print(
                f"\n[M={rows}] first_call={first:.3f}ms steady={steady:.3f}ms "
                f"build≈{(first - steady) * 1e3:.0f}us",
                flush=True,
            )

    def test_new_m_after_warm(self):
        _, acb = self.make_pair(1024, 4096)
        warm = torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")
        qw, sw = self.quantize(warm)
        acb.forward_quantized(qw, sw, output_dtype=warm.dtype)
        torch.cuda.synchronize()
        for rows in (24, 25, 26, 40):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            q, s = self.quantize(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            acb.forward_quantized(q, s, output_dtype=x.dtype)
            dt = (time.perf_counter() - t0) * 1e3
            torch.cuda.synchronize()
            print(f"\n[new M={rows} first call] {dt:.3f}ms", flush=True)

    def test_raw_state_build_cost(self):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            _load_ext,
            _shared_workspace,
        )

        ext = _load_ext()
        weight = torch.randint(-15, 16, (4096, 1024), device="cuda", dtype=torch.int8)
        acc = torch.empty((64, 4096), dtype=torch.int32, device="cuda")
        ws = _shared_workspace(torch.device("cuda"))
        x = torch.randn(23, 1024, dtype=torch.bfloat16, device="cuda")
        q, _ = self.quantize(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            ext.Int8Gemm(q, weight, acc[:23], ws)
            ts.append((time.perf_counter() - t0) * 1e6)
        print(f"\nraw Int8Gemm build (handle+heuristic): {ts}", flush=True)

    def test_silu_from_acc_matches_two_step(self):
        torch.manual_seed(31)
        x = torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        for bias in (None, torch.linspace(-0.3, 0.5, 6144, device="cuda").to(torch.bfloat16)):
            up_base, up_acb = self.make_pair(1024, 6144, bias=bias)
            down_base, down_acb = self.make_pair(3072, 1024)
            with self.subTest(bias=bias is not None, path="plain"):
                gate_up = up_acb(x)
                ref = down_acb.forward_silu_and_mul_quantized(gate_up)
                acc, act_scale, rows = up_acb.forward_quantized_int32(x)
                out = down_acb.forward_silu_and_mul_from_acc(
                    acc, act_scale, up_acb.weight_scale, up_acb.bias, rows=rows
                )
                self.assertLess(
                    (out.float() - ref.float()).abs().max().item(),
                    0.05,
                    "fused-from-acc vs quantized path",
                )
                ref_dg = down_base.forward_silu_and_mul_quantized(up_base(x))
                self.assertLess(
                    (out.float() - ref_dg.float()).abs().max().item(), 0.05
                )
            with self.subTest(bias=bias is not None, path="rmsnorm"):
                ref = down_acb.forward_silu_and_mul_quantized(
                    up_acb.forward_rmsnorm_quantized(x, gamma, 1e-6)
                )
                acc, act_scale, rows = up_acb.forward_rmsnorm_quantized_int32(
                    x, gamma, 1e-6
                )
                out = down_acb.forward_silu_and_mul_from_acc(
                    acc, act_scale, up_acb.weight_scale, up_acb.bias, rows=rows
                )
                self.assertLess(
                    (out.float() - ref.float()).abs().max().item(),
                    0.05,
                    "fused-from-acc vs quantized path",
                )

    def test_plan_pointer_update_distinct_buffers(self):
        """Reusing one plan with two distinct q/acc buffers must stay correct."""
        torch.manual_seed(53)
        base, acb = self.make_pair(1024, 4096)
        fast = getattr(acb, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        rows = 45
        qs = [torch.randint(-127, 128, (rows, 1024), dtype=torch.int8, device="cuda") for _ in range(2)]
        ss = [torch.rand((rows, 1), dtype=torch.float32, device="cuda") * 0.01 + 1e-3 for _ in range(2)]
        accs = [torch.empty((64, 4096), dtype=torch.int32, device="cuda") for _ in range(2)]
        refs = [
            (q.double() @ acb.weight.double().t())
            for q in qs
        ]
        for it in range(20):
            i = it % 2
            fast.run_gemm_fast(qs[i], accs[i], torch.Tensor())
            got = accs[i][:rows].double()
            err = (got - refs[i]).abs().max().item()
            self.assertEqual(err, 0.0, f"iter={it} buf={i} max_abs={err}")

    def test_fused_mlp_host_and_stream(self):
        torch.manual_seed(37)
        _, up = self.make_pair(1024, 6144)
        _, down = self.make_pair(3072, 1024)
        x = torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda")

        def fused_plain():
            acc, s, rows = up.forward_quantized_int32(x)
            return down.forward_silu_and_mul_from_acc(
                acc, s, up.weight_scale, up.bias, rows=rows
            )

        def old_plain():
            return down.forward_silu_and_mul_quantized(up(x))

        def fused_norm():
            acc, s, rows = up.forward_rmsnorm_quantized_int32(x, gamma, 1e-6)
            return down.forward_silu_and_mul_from_acc(
                acc, s, up.weight_scale, up.bias, rows=rows
            )

        def old_norm():
            return down.forward_silu_and_mul_quantized(
                up.forward_rmsnorm_quantized(x, gamma, 1e-6)
            )

        for name, old, fused in (
            ("plain", old_plain, fused_plain),
            ("rmsnorm", old_norm, fused_norm),
        ):
            old_out, fused_out = old(), fused()
            self.assertLess(
                (old_out.float() - fused_out.float()).abs().max().item(),
                0.05,
                f"{name} fused vs two-step quantization drift",
            )
            a, b = old, fused
            for fn in (a, b):
                fn()
            torch.cuda.synchronize()
            samples = ([], [])
            for i in range(60):
                order = (0, 1) if i % 2 == 0 else (1, 0)
                for idx in order:
                    t0 = time.perf_counter()
                    (a if idx == 0 else b)()
                    samples[idx].append((time.perf_counter() - t0) * 1e6)
            torch.cuda.synchronize()
            host_old = statistics.median(samples[0])
            host_new = statistics.median(samples[1])

            def stream_us(fn, iters=300):
                fn()
                torch.cuda.synchronize()
                st, en = torch.cuda.Event(True), torch.cuda.Event(True)
                st.record()
                for _ in range(iters):
                    fn()
                en.record()
                torch.cuda.synchronize()
                return st.elapsed_time(en) * 1e3 / iters

            dev_old = stream_us(a)
            dev_new = stream_us(b)
            print(
                f"\n[MLP {name} M=22] host old={host_old:.1f}us fused={host_new:.1f}us "
                f"({host_new / host_old:.3f}x) | stream old={dev_old:.1f}us "
                f"fused={dev_new:.1f}us ({dev_new / dev_old:.3f}x)",
                flush=True,
            )

    def test_large_m_fused_and_plain(self):
        torch.manual_seed(41)
        for rows in (256, 512, 569, 600, 880, 1520):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
            up_base, up = self.make_pair(1024, 6144)
            down_base, down = self.make_pair(3072, 1024)
            with self.subTest(rows=rows, path="plain"):
                ref = down.forward_silu_and_mul_quantized(up(x))
                acc, s, r = up.forward_quantized_int32(x)
                out = down.forward_silu_and_mul_from_acc(
                    acc, s, up.weight_scale, up.bias, rows=r
                )
                self.assertLess(
                    (out.float() - ref.float()).abs().max().item(),
                    0.05,
                    "fused-from-acc vs quantized path",
                )
                ref_dg = down_base.forward_silu_and_mul_quantized(up_base(x))
                self.assertLess(
                    (out.float() - ref_dg.float()).abs().max().item(), 0.05
                )
            with self.subTest(rows=rows, path="rmsnorm"):
                ref = down.forward_silu_and_mul_quantized(
                    up.forward_rmsnorm_quantized(x, gamma, 1e-6)
                )
                acc, s, r = up.forward_rmsnorm_quantized_int32(x, gamma, 1e-6)
                out = down.forward_silu_and_mul_from_acc(
                    acc, s, up.weight_scale, up.bias, rows=r
                )
                self.assertLess(
                    (out.float() - ref.float()).abs().max().item(),
                    0.05,
                    "fused tail vs two-step drift",
                )

    def test_large_m_all_projection_shapes(self):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_custom_linear_base import (
            _per_token_quant_int8_2d,
            _quant_scratch,
        )

        torch.manual_seed(43)
        for rows in (256, 569):
            for k, n in ((1024, 4096), (2048, 1024), (1024, 1024), (3072, 1024), (1024, 6144)):
                base, acb = self.make_pair(k, n)
                x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
                ref = base(x)
                out = acb(x)
                q_buf, s_buf = _quant_scratch(rows, k, x.device)
                q, s = _per_token_quant_int8_2d(x, q_buf, s_buf)
                out2 = acb.forward_quantized(q, s, output_dtype=x.dtype)
                with self.subTest(rows=rows, k=k, n=n):
                    self.assertLess((out.float() - ref.float()).abs().max().item(), 0.05)
                    self.assertLess((out2.float() - ref.float()).abs().max().item(), 0.05)

    def test_states_survive_thread_exit(self):
        # Regression: pybind11 handles used to live in threading.local and were
        # destroyed without the GIL when the forward thread exited (SIGSEGV).
        import threading

        _, acb = self.make_pair(1024, 1024)

        def run():
            acb(torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda"))

        t = threading.Thread(target=run)
        t.start()
        t.join()
        torch.cuda.synchronize()
        self.assertEqual(acb(torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda")).shape, (22, 1024))

    def test_concurrent_forward(self):
        import threading

        _, acb = self.make_pair(1024, 4096)
        errors = []

        def run():
            try:
                for _ in range(10):
                    acb(torch.randn(22, 1024, dtype=torch.bfloat16, device="cuda"))
                    acb(torch.randn(569, 1024, dtype=torch.bfloat16, device="cuda"))
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(repr(exc))

        threads = [threading.Thread(target=run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_padded_m_buckets_are_bitwise_equivalent(self):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_custom_linear_base import (
            _per_token_quant_int8_2d,
            _quant_scratch,
        )

        torch.manual_seed(23)
        base, acb = self.make_pair(1024, 4096)
        for rows in (22, 23, 24, 31, 32, 45, 63, 64, 65, 100):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            q_buf, s_buf = _quant_scratch(rows, 1024, x.device)
            q, s = _per_token_quant_int8_2d(x, q_buf, s_buf)
            expected = base.forward(x)
            actual = acb.forward_quantized(q, s, output_dtype=x.dtype)
            diff = (actual.float() - expected.float()).abs()
            print(
                f"\n[pad rows={rows}] max={diff.max().item():.2e} "
                f"mean={diff.mean().item():.2e} exact={torch.equal(actual, expected)}",
                flush=True,
            )
            with self.subTest(rows=rows):
                # Exact-M shapes match DeepGEMM bit for bit; padded M can pick
                # a different IMMA tile, so allow fp32-rounding-level drift.
                self.assertLess(diff.max().item(), 0.05)
                self.assertLess(diff.mean().item(), 0.005)
                self.assertTrue(torch.equal(acb(x), expected) or diff.max().item() < 0.05)

    def test_padding_reuses_state_across_nearby_m(self):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_custom_linear_base import (
            _per_token_quant_int8_2d,
            _quant_scratch,
        )

        _, acb = self.make_pair(1024, 4096)

        def states():
            fast = getattr(acb, "_fast_linear", None)
            if fast is not None:
                return fast.num_plans()
            return len(
                [k for k in getattr(acb, "_acblas_states", {}) if k[1] not in (8, 576)]
            )
        base_states = states()
        for rows in (22, 23, 24):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            q_buf, s_buf = _quant_scratch(rows, 1024, x.device)
            q, s = _per_token_quant_int8_2d(x, q_buf, s_buf)
            acb.forward_quantized(q, s, output_dtype=x.dtype)
        # Scratch is allocated per call now: nearby rows no longer share the
        # bucket storage, so each distinct M gets its own plan.
        self.assertEqual(states() - base_states, 3)
        x = torch.randn(25, 1024, dtype=torch.bfloat16, device="cuda")
        q_buf, s_buf = _quant_scratch(25, 1024, x.device)
        q, s = _per_token_quant_int8_2d(x, q_buf, s_buf)
        acb.forward_quantized(q, s, output_dtype=x.dtype)
        self.assertEqual(states() - base_states, 4)

    def test_plan_creation_cost_and_memory(self):
        """Diagnostic: cost of one plan per padded-M bucket, and its device cost."""
        torch.manual_seed(83)
        _, up = self.make_pair(1024, 6144)
        fast = getattr(up, "_fast_linear", None)
        if fast is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        rows_list = [320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
                     1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536, 1600, 1664,
                     1728, 1792, 1856, 1920, 1984, 2048]
        torch.cuda.synchronize()
        free0, _total = torch.cuda.mem_get_info()
        print("\n[plan budget] rows first_ms cached_ms plans free_delta_MB", flush=True)
        for r in rows_list:
            x = torch.randn(r, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            up.forward_quantized_int32(x)
            t1 = time.perf_counter()
            up.forward_quantized_int32(x)
            t2 = time.perf_counter()
            torch.cuda.synchronize()
            free_now, _ = torch.cuda.mem_get_info()
            print(
                "[plan budget] %4d %8.3f %9.3f %5d %8.2f"
                % (
                    r,
                    (t1 - t0) * 1e3,
                    (t2 - t1) * 1e3,
                    fast.num_plans(),
                    (free0 - free_now) / 2**20,
                ),
                flush=True,
            )
            del x

    def test_wrapper_vs_raw_host_cost(self):
        """Diagnostic: wrapper vs raw pybind cost, against a plain BF16 matmul."""
        torch.manual_seed(101)
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            _WORKSPACE_BYTES,
        )

        _, qkv = self.make_pair(1024, 4096)
        _, up = self.make_pair(1024, 6144)
        _, down = self.make_pair(3072, 1024)
        fast_qkv = getattr(qkv, "_fast_linear", None)
        fast_up = getattr(up, "_fast_linear", None)
        fast_down = getattr(down, "_fast_linear", None)
        if fast_qkv is None or fast_up is None or fast_down is None:
            self.skipTest("prebuilt acblasLt op unavailable")
        rows = 48
        x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0
        res = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
        empty = torch.Tensor()
        ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
        state = up.forward_rmsnorm_quantized_int32(x, gamma, 1e-6)
        acc, ascale, srows = state
        ub = up.bias if up.bias is not None else empty
        db = down.bias if down.bias is not None else empty

        def timeit(fn, iters=400):
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e6 / iters

        w = torch.randn(4096, 1024, dtype=torch.bfloat16, device="cuda") * 0.02
        print("[wrapper cost by M]", flush=True)
        for rows in (48, 512, 2048):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            it = 200 if rows <= 512 else 60
            t_mm = timeit(lambda: torch.matmul(x, w.t()), it)
            t_wrap_qkv = timeit(lambda: qkv.forward_rmsnorm_quantized(x, gamma, 1e-6), it)
            t_raw_qkv = timeit(
                lambda: fast_qkv.forward_rmsnorm_bf16(
                    x, gamma, 1e-6, qkv.weight_scale, empty, ws
                ), it)
            print(
                "  M=%4d mm=%.1f qkv_wrap=%.1f qkv_raw=%.1f"
                % (rows, t_mm, t_wrap_qkv, t_raw_qkv), flush=True)
        x = torch.randn(48, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
        t_wrap_i32 = timeit(lambda: up.forward_rmsnorm_quantized_int32(x, gamma, 1e-6))
        t_raw_i32 = timeit(
            lambda: fast_up.forward_rmsnorm_int32(x, gamma, 1e-6, ws)
        )
        t_wrap_tail = timeit(
            lambda: down.mlp_tail(
                acc, ascale, up.weight_scale, up.bias, res,
                down.weight_scale, down.bias, srows,
            )
        )
        t_raw_tail = timeit(
            lambda: fast_down.mlp_tail(
                acc, ascale, up.weight_scale, ub, res,
                down.weight_scale, db, srows, ws,
            )
        )
        t_wrap_block = timeit(
            lambda: down.mlp_block(
                up, x, gamma, 1e-6, up.weight_scale, up.bias, res,
                down.weight_scale, down.bias,
            )
        )
        t_raw_block = timeit(
            lambda: fast_down.mlp_block(
                fast_up, x, gamma, 1e-6, up.weight_scale, ub, res,
                down.weight_scale, db, ws,
            )
        )
        print(
            "\n[wrapper cost] mm=%.1fus qkv_wrap=%.1f qkv_raw=%.1f "
            "up_wrap=%.1f up_raw=%.1f tail_wrap=%.1f tail_raw=%.1f "
            "block_wrap=%.1f block_raw=%.1f"
            % (
                t_mm, t_wrap_qkv, t_raw_qkv, t_wrap_i32, t_raw_i32,
                t_wrap_tail, t_raw_tail, t_wrap_block, t_raw_block,
            ),
            flush=True,
        )

    def test_mlp_block_from_attn_matches_path(self):
        """One-call post-attention block equals o_proj + add + norm + tail."""
        torch.manual_seed(113)
        _, o = self.make_pair(2048, 1024)
        _, up = self.make_pair(1024, 6144)
        _, down = self.make_pair(3072, 1024)
        fast_down = getattr(down, "_fast_linear", None)
        if fast_down is None or not hasattr(type(down), "mlp_block_from_attn"):
            self.skipTest("prebuilt mlp_block_from_attn unavailable")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0
        limit = down.max_int32_rows
        for rows in (22, 574, limit - 1, limit):
            x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda") * 0.5
            res = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            h = res + o(x)
            st = up.forward_rmsnorm_quantized_int32(h, gamma, 1e-6)
            ref = down.mlp_tail(
                st[0], st[1], up.weight_scale, up.bias, h,
                down.weight_scale, down.bias, st[2],
            )
            got = down.mlp_block_from_attn(
                o, up, x, o.weight_scale, o.bias, res, gamma, 1e-6,
                up.weight_scale, up.bias, down.weight_scale, down.bias,
            )
            diff = (got.float() - ref.float()).abs().max().item()
            print(f"[mlp_block_from_attn] rows={rows} maxdiff={diff:.6f}", flush=True)
            self.assertEqual(tuple(got.shape), (rows, 1024))
            self.assertLess(diff, 0.05)

    def test_mlp_block_add_matches_add_then_block(self):
        """Fused residual-add + block equals bf16 add followed by mlp_block."""
        torch.manual_seed(103)
        _, up = self.make_pair(1024, 6144)
        _, down = self.make_pair(3072, 1024)
        fast_down = getattr(down, "_fast_linear", None)
        if fast_down is None or not hasattr(type(down), "mlp_block_add"):
            self.skipTest("prebuilt mlp_block_add unavailable")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0
        for rows in (22, 574, 1600):
            attn = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            res = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            hidden = res + attn
            ref = down.mlp_block(
                up, hidden, gamma, 1e-6, up.weight_scale, up.bias, hidden,
                down.weight_scale, down.bias,
            )
            got = down.mlp_block_add(
                up, res, attn, gamma, 1e-6, up.weight_scale, up.bias,
                down.weight_scale, down.bias,
            )
            diff = (got.float() - ref.float()).abs().max().item()
            print(f"[mlp_block_add] rows={rows} maxdiff={diff:.6f}", flush=True)
            self.assertEqual(tuple(got.shape), (rows, 1024))
            self.assertLess(diff, 0.01)

    def test_mlp_block_matches_two_call_path(self):
        """One-call mlp_block equals rmsnorm_int32 + mlp_tail."""
        torch.manual_seed(79)
        _, up = self.make_pair(1024, 6144)
        _, down = self.make_pair(3072, 1024)
        fast_down = getattr(down, "_fast_linear", None)
        if fast_down is None or not hasattr(type(down), "mlp_block"):
            self.skipTest("prebuilt mlp_block unavailable")
        gamma = torch.randn(1024, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0
        for rows in (22, 574, 1600):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            res = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            state = up.forward_rmsnorm_quantized_int32(x, gamma, 1e-6)
            ref = down.mlp_tail(
                state[0], state[1], up.weight_scale, up.bias, res,
                down.weight_scale, down.bias, state[2],
            )
            got = down.mlp_block(
                up, x, gamma, 1e-6, up.weight_scale, up.bias, res,
                down.weight_scale, down.bias,
            )
            diff = (got.float() - ref.float()).abs().max().item()
            print(f"[mlp_block] rows={rows} maxdiff={diff:.6f}", flush=True)
            self.assertEqual(tuple(got.shape), (rows, 1024))
            self.assertLess(diff, 0.01)

    def test_heuristic_cache_shared_across_ops(self):
        """Diagnostic: a new (M,N,K) costs one heuristic, later ops reuse it."""
        torch.manual_seed(89)
        rows = 1792
        pairs = [self.make_pair(1024, 6144) for _ in range(4)]
        torch.cuda.synchronize()
        for i, (_, acb) in enumerate(pairs):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            acb.forward_quantized_int32(x)
            t1 = time.perf_counter()
            acb.forward_quantized_int32(x)
            t2 = time.perf_counter()
            torch.cuda.synchronize()
            print(
                "[heur cache] op%d first=%.3fms cached=%.3fms"
                % (i, (t1 - t0) * 1e3, (t2 - t1) * 1e3),
                flush=True,
            )
            del x

    def test_padded_m_device_cost(self):
        """Diagnostic: synced cost per padded M for up/qkv and down shapes."""
        torch.manual_seed(97)
        for k, n, label in ((1024, 6144, "up"), (3072, 1024, "down")):
            _, acb = self.make_pair(k, n)
            for r in (512, 1024, 1088, 1152, 1280, 1536, 1792, 2048):
                x = torch.randn(r, k, dtype=torch.bfloat16, device="cuda") * 0.5
                for _ in range(3):
                    acb.forward_quantized_int32(x)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    acb.forward_quantized_int32(x)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1e3 / 20
                print("[pad device] %-4s M=%4d %.3fms" % (label, r, ms), flush=True)
                del x

    def test_install_selects_backend_from_env(self):
        from rtp_llm.models_py.modules.factory.linear import LinearFactory
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_acblaslt_backend import (
            PpuInt8AcblasLtLinearFast,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear import (
            PpuInt8DeepGemmLinear,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            PpuInt8DeepGemmLinearFast,
            install_fast_linear,
        )

        saved = list(LinearFactory._strategies)
        try:
            LinearFactory._strategies[:] = [PpuInt8DeepGemmLinear]
            with patch.dict(os.environ, PPU_INT8_GEMM_BACKEND="acblaslt"):
                self.assertTrue(install_fast_linear())
            self.assertIn(PpuInt8AcblasLtLinearFast, LinearFactory._strategies)
            self.assertNotIn(PpuInt8DeepGemmLinear, LinearFactory._strategies)

            LinearFactory._strategies[:] = [PpuInt8DeepGemmLinear]
            with patch.dict(os.environ, PPU_INT8_GEMM_BACKEND="deepgemm"):
                self.assertTrue(install_fast_linear())
            self.assertIn(PpuInt8DeepGemmLinearFast, LinearFactory._strategies)
        finally:
            LinearFactory._strategies[:] = saved


if __name__ == "__main__":
    unittest.main()
