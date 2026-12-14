"""Hy4-flash MoE kernel tests: DeepGEMM FP8 l-MoE, mega_moe_fp8, stage_ep, routers."""

import contextlib
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash import moe as moe_mod
from rtp_llm.models_py.modules.hy4flash import router_kernels as rk
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import _attn_fp8_runtime_ok
from rtp_llm.models_py.modules.hy4flash.block import Hy4DecoderBlock, Hy4DenseMlp
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as th
from rtp_llm.utils.model_weight import W

torch.manual_seed(0)
E, DIM, INTER, LATENT, TOPK = 8, 512, 256, 512, 2
_BF, _F32, _F8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
_I32, _I64, _U8 = torch.int32, torch.int64, torch.uint8


def _bf(*sh, s=1.0, dev="cuda"):
    return (torch.randn(*sh, device=dev) * s).to(_BF)


def _eq(tc, *pairs):
    for a, b in pairs:
        tc.assertTrue(torch.equal(a, b))


def _close(a, b, tol=1e-2):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _epack(t, l_p, k, dev="cuda"):
    x = torch.empty((t, l_p), dtype=_F8, device=dev)
    s = torch.empty((t, l_p // 128), dtype=_I32, device=dev)
    return (
        x,
        s,
        torch.empty((t, k), dtype=_I64, device=dev),
        torch.empty((t, k), dtype=_F32, device=dev),
    )


def _margs(lim=10.0, shared=1, **kw) -> Hy4Args:
    b = dict(dim=DIM, n_layers=2, vocab_size=64, swa_heads=2, n_routed_experts=E)
    b.update(n_activated_experts=TOPK, n_shared_experts=shared, moe_inter_dim=INTER)
    b.update(routed_expert_hidden=LATENT, swiglu_limit=lim)
    b.update(layer_types=["indexed_attention", "sliding_attention"])
    b.update(kw)
    return th._mini_args(mlp_layer_types=["dense", "sparse"], **b)


def _rel(a, b):
    return (a.float() - b.float()).abs().mean().item() / (
        b.float().abs().mean().item() + 1e-6
    )


def _cos(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), 0).item()


def _ov(a, b):
    t, k = int(a.shape[0]), int(a.shape[1])
    return sum(len(set(a[r].tolist()) & set(b[r].tolist())) for r in range(t)) / (t * k)


def _zero_ev(tc, fn, needle="at::native"):
    acts = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as pr:
        fn()
    torch.cuda.synchronize()
    tc.assertEqual([ev.key for ev in pr.key_averages() if needle in ev.key], [])


@contextlib.contextmanager
def _local_nccl_pg():
    td = None
    if not torch.distributed.is_initialized():
        td = tempfile.TemporaryDirectory(prefix="hy4_moe_ut_")
        st = torch.distributed.FileStore(os.path.join(td.name, "s"), 1)
        torch.distributed.init_process_group("nccl", store=st, rank=0, world_size=1)
    try:
        yield
    finally:
        if td is not None:
            torch.distributed.destroy_process_group()
            td.cleanup()


def _fp8_lw(
    et, el, dim, lat, it, dev, seed, gdt=_BF, zeros=False, eager=True, nrand=False
):
    from rtp_llm.models_py.kernels.cuda.fp8_kernel import fp8_kernel as fk

    gen = torch.Generator(device=dev).manual_seed(seed)

    def r(*sh, sc=0.1, dt=_BF):
        return torch.randn(*sh, generator=gen, dtype=dt, device=dev) * sc

    sh = {W.moe_gate: r(et, dim, sc=0.2 if gdt == _BF else 0.02, dt=gdt)}
    sh[W.e_score_correction_b] = r(et, dt=_F32)
    sh[Hy4W.hy4_routed_expert_down_w] = r(lat, dim, sc=0.05)
    sh[Hy4W.hy4_routed_expert_up_w] = r(dim, lat, sc=0.05)
    sh[Hy4W.hy4_shared_w1], sh[Hy4W.hy4_shared_w2] = r(it, dim), r(dim, it)
    sh[Hy4W.hy4_shared_w3] = r(it, dim)
    nm = r(dim, sc=0.2) + 1.0 if nrand else torch.ones(dim, dtype=_BF, device=dev)
    sh[Hy4W.hy4_moe_norm] = nm
    q1 = torch.zeros((el, 2 * it, lat), dtype=_F8, device=dev)
    q2 = torch.zeros((el, lat, it), dtype=_F8, device=dev)
    s1 = torch.ones((el, 2 * it // 128, lat // 128), device=dev)
    s2 = torch.ones((el, lat // 128, it // 128), device=dev)
    if not zeros:
        w1, w2 = r(el, 2 * it, lat, sc=0.15), r(el, lat, it, sc=0.15)
        for e in range(el):
            q1[e], s1[e] = fk.per_block_cast_to_fp8(w1[e], use_ue8m0=False)
            q2[e], s2[e] = fk.per_block_cast_to_fp8(w2[e], use_ue8m0=False)
    lw_f = {**sh, W.moe_w1: q1, W.moe_s1: s1, W.moe_w2: q2, W.moe_s2: s2}
    if not eager:
        return None, lw_f
    lw_e = {**sh, W.moe_w1: fk.block_quant_dequant(q1, s1, [128, 128], _BF)}
    lw_e[W.moe_w2] = fk.block_quant_dequant(q2, s2, [128, 128], _BF)
    return lw_e, lw_f


class _Sm9PlusMoeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm
        from rtp_llm.models_py.utils.arch import get_sm

        if not (torch.cuda.is_available() and has_deep_gemm() and get_sm()[0] >= 9):
            raise AssertionError("CUDA + deep_gemm on SM>=9 required")
        cls.device = "cuda"

    def _chk_wiring(self, fused):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor import (
            DeepGemmHybridExecutor,
        )

        self.assertIsNotNone(fused.fused_moe)
        self.assertEqual(fused.fused_moe.strategy_name, "fp8_per_block_no_dp")
        self.assertIsInstance(fused.fused_moe.fused_experts, DeepGemmHybridExecutor)
        self.assertEqual(fused.fused_moe.fused_experts.swiglu_limit, fused.limit)


class Hy4FusedMoeEquivalenceTest(_Sm9PlusMoeCase):
    @torch.inference_mode()
    def test_fused_matches_eager_clamp_and_ep2_sentinel(self):
        from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
            recompute_topk_ids_sum_expert_count,
        )

        torch.manual_seed(20261119)
        lw_e, lw_f = _fp8_lw(E, E, DIM, LATENT, INTER, self.device, 20261119)
        for lim, sh, toks_l in (
            (10.0, 1, (24, 300)),
            (10.0, 0, (24,)),
            (0.0, 1, (24,)),
        ):
            eager = moe_mod.Hy4LatentMoe(_margs(lim, sh), lw_e, use_fused_moe=False)
            fused = moe_mod.Hy4LatentMoe(_margs(lim, sh), lw_f, use_fused_moe=True)
            self._chk_wiring(fused)
            for toks in toks_l:
                x = _bf(2, toks, DIM)
                ye, yf = eager(x).clone(), fused(x)
                self.assertTrue(yf.shape == x.shape and _rel(yf, ye) < 0.10)

        x = _bf(2, 24, DIM)
        for uf, lw in ((True, lw_f), (False, lw_e)):
            yc = moe_mod.Hy4LatentMoe(_margs(0.5), lw, use_fused_moe=uf)(x).clone()
            yp = moe_mod.Hy4LatentMoe(_margs(0.0), lw, use_fused_moe=uf)(x).clone()
            self.assertGreater(_rel(yc, yp), 1e-3)

        ref = moe_mod.Hy4LatentMoe(_margs(), lw_f, use_fused_moe=True)
        y_ref, bank, outs = ref(x).clone(), [], {}
        ks = (W.moe_w1, W.moe_w2, W.moe_s1, W.moe_s2)
        for r in (1, 0):
            sl = slice(r * (E // 2), (r + 1) * (E // 2))
            slw = {**lw_f, **{k: lw_f[k][sl].contiguous() for k in ks}}
            a_r = replace(_margs(), ep_size=2, ep_rank=r)
            moe = moe_mod.Hy4LatentMoe(a_r, slw, use_fused_moe=True)
            self._chk_wiring(moe)
            fn_r = th.banked_reducer(bank) if r == 1 else th.replay_reducer(bank)
            moe.tp_all_reduce = fn_r
            outs[r] = moe(x)
        self.assertTrue(len(bank) == 0 and _rel(outs[0], y_ref) < 0.10)
        _, ti, _ = moe.route(x)
        loc = ti - moe.local_expert_start
        in_w = (loc >= 0) & (loc < moe.local_expert_num)
        adj, cnts = recompute_topk_ids_sum_expert_count(
            torch.where(in_w, loc, torch.full_like(loc, -1)), 0, moe.local_expert_num
        )
        ok_s = torch.all(adj[~in_w] == -1) and int(cnts.sum()) == int(in_w.sum())
        self.assertTrue(ok_s)


class RouterKernelTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_router_selection_gates_ep_prefix_pad_silu_and_bf16_accuracy(self):
        import deep_gemm

        torch.manual_seed(0)
        gw = torch.randn(512, 3072, device="cuda") * 0.02
        bias, full = torch.randn(512, device="cuda") * 0.05, _bf(128, 3072, s=0.5)

        def _er(fl, b_in, k, sc):
            s = F.linear(fl.float(), gw.float()).sigmoid()
            ti = torch.topk(
                s if b_in is None else s + b_in, k, -1, sorted=False
            ).indices
            tw = s.gather(1, ti)
            return tw / (tw.sum(-1, keepdim=True) + 1e-20) * sc, ti

        with torch.inference_mode():
            for fl, b_in in ((full[:1], bias), (full[:8], None)):
                self.assertTrue(rk._can_use_router(fl, gw, 16))
                w, i = rk.router_fused(fl, gw, b_in, 16, 3.998)
                rw, ri = _er(fl, b_in, 16, 3.998)
                k1, k2 = i.sort(-1).indices, ri.sort(-1).indices
                _eq(self, (i.gather(1, k1).long(), ri.gather(1, k2).long()))
                dw = (w.gather(1, k1) - rw.gather(1, k2)).abs().max().item()
                self.assertLessEqual(dw, 5e-7)

            w_ep, i_ep = rk.router_fused(
                full[:64], gw, bias, 12, 2.5, ep_start=128, ep_window=128
            )
            rw, ri = _er(full[:64], bias, 12, 2.5)
            loc = ri - 128
            ref_ep = torch.where(
                (loc >= 0) & (loc < 128), loc, torch.full_like(loc, -1)
            )
            _eq(self, (i_ep.sort(-1).values.long(), ref_ep.sort(-1).values.long()))
            dw = (w_ep.sort(-1).values - rw.sort(-1).values).abs().max().item()
            self.assertLessEqual(dw, 5e-7)

            wf, if_ = rk.router_fused(full, gw, bias, 16, 3.998)
            ws, is_ = rk.router_fused(full[:48].contiguous(), gw, bias, 16, 3.998)
            wp, ip = rk.router_fused(
                full[:6].contiguous(), gw, bias, 16, 3.998, pad_m=12
            )
            _eq(self, (is_, if_[:48]), (ws, wf[:48]))
            _eq(self, (ip[:6], if_[:6]), (wp[:6], wf[:6]))
            self.assertTrue(torch.all(wp[6:] == 0.0) and torch.all(ip[6:] == -1))

            g_bf = gw.to(_BF).contiguous()
            cb_i = rk.cublas_router_bf16(full, g_bf, bias, 16, 3.998)[1]
            self.assertGreater(_ov(if_, cb_i), 0.95)
            _, ibf = rk.router_select_from_logits(F.linear(full, g_bf), bias, 16, 3.998)
            self.assertGreater(_ov(if_, ibf), 0.92)
            e1i = torch.empty((128, 16), dtype=_I64, device="cuda")
            e1w = torch.empty((128, 16), device="cuda")
            if torch.cuda.get_device_capability()[0] == 10:
                if rk.router_bf16_mega_gate_into(
                    full, g_bf, bias, 16, 3.998, e1i, e1w, ep_rank=0
                ):
                    mg_a = (full, g_bf, 16, False, 0, 3.998, 0, "sigmoid")
                    deep_gemm.bf16_mega_gate(*mg_a, bias=bias, out=(e1i, e1w))
                    self.assertGreater(_ov(if_, e1i), 0.95)

            xs = _bf(16, 4096, s=0.5)
            g0, u0 = xs.chunk(2, dim=-1)
            _close(rk.silu_and_mul(xs), F.silu(g0) * u0)
            gr, ob = th.capture_cuda_graph(lambda: rk.silu_and_mul(xs))
            xs.copy_(_bf(*xs.shape, s=0.8))
            gr.replay()
            torch.cuda.synchronize()
            g2, u2 = xs.chunk(2, dim=-1)
            _close(ob, F.silu(g2) * u2)

        f2, gw2 = _bf(2, 64, s=0.5), torch.randn(32, 64, device="cuda")
        bad = rk._can_use_router(f2, gw2, 64) or rk._can_use_router(
            f2, gw2.bfloat16(), 4
        )
        self.assertFalse(bad or rk._can_use_router(f2.cpu(), gw2, 4))
        with torch.enable_grad():
            self.assertFalse(rk._can_use_router(f2, gw2, 4))


class Hy4FastMaskedMegaAndStageEpTest(_Sm9PlusMoeCase):
    @torch.inference_mode()
    def test_stage_ep2_and_descending_cg_buckets(self):
        torch.manual_seed(20261125)
        _, lw_f = _fp8_lw(E, E, DIM, LATENT, INTER, self.device, 20261125, eager=False)
        ref = moe_mod.Hy4LatentMoe(_margs(), lw_f, use_fused_moe=True)
        ks = (W.moe_w1, W.moe_w2, W.moe_s1, W.moe_s2)
        xs_in = (_bf(1, 6, DIM), _bf(1, 0, DIM))
        refs = (ref(xs_in[0]).clone(), xs_in[1].new_empty(xs_in[1].shape))
        moes = []
        for r in (0, 1):
            sl = slice(r * (E // 2), (r + 1) * (E // 2))
            slw = {**lw_f, **{k: lw_f[k][sl].contiguous() for k in ks}}
            m = moe_mod.Hy4LatentMoe(
                replace(_margs(), ep_size=2, ep_rank=r, dp_size=2),
                slw,
                use_fused_moe=True,
            )
            m.stage_all_reduce_max = lambda _n: 6
            moes.append(m)
        ags, rs_in = [[], []], [None, None]
        for r, (m, x) in enumerate(zip(moes, xs_in)):
            m.stage_all_gather = lambda t, _r=r: (
                ags[_r].append(t.clone()),
                torch.cat([t, t], 0),
            )[1]
            m.stage_reduce_scatter = lambda t: t[: t.shape[0] // 2]
            _ = m(x)
        gath = [torch.cat([a, b], 0) for a, b in zip(ags[0], ags[1])]
        for r, (m, x) in enumerate(zip(moes, xs_in)):
            it = iter(gath)
            m.stage_all_gather = lambda _t, _it=it: next(_it)
            m.stage_reduce_scatter = lambda t, _r=r: (
                rs_in.__setitem__(_r, t.clone()),
                t[_r * 6 : (_r + 1) * 6],
            )[1]
            _ = m(x)
        rs_sum = rs_in[0] + rs_in[1]
        for r, (m, x, exp) in enumerate(zip(moes, xs_in, refs)):
            it = iter(gath)
            m.stage_all_gather = lambda _t, _it=it: next(_it)
            m.stage_reduce_scatter = lambda _t, _r=r: rs_sum[_r * 6 : (_r + 1) * 6]
            got = m(x)
            self.assertEqual(got.shape, exp.shape)
            if exp.numel():
                self.assertLess(_rel(got, exp), 0.10)

        xb, xs = _bf(1, 48, DIM), _bf(1, 6, DIM)
        gb, ob = th.capture_cuda_graph(
            lambda: ref(xb), warmup_fn=lambda: (ref(xb), ref(xs))
        )
        gs, os_ = th.capture_cuda_graph(lambda: ref(xs))
        nb, ns = torch.randn_like(xb), torch.randn_like(xs)
        xb.copy_(nb)
        xs.copy_(ns)
        gs.replay()
        gb.replay()
        torch.cuda.synchronize()
        _close(os_, ref(ns))
        _close(ob, ref(nb))

    @torch.inference_mode()
    def test_silu_mul_clamp_prod_fast_masked_and_mega_moe_fp8(self):
        from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper as dgw
        from rtp_llm.models_py.triton_kernels.common import activation as act_m

        if dgw.is_deep_gemm_e8m0_used():
            torch.manual_seed(101)
            ug = _bf(64, 64, 3072, s=3.0)
            mm = torch.randint(0, 12, (64,), dtype=_I32, device="cuda")
            mm[:3] = torch.tensor([0, 1, 19], dtype=_I32, device="cuda")
            for lim in (0.0, 10.0):
                rq = torch.zeros((64, 64, 1536), dtype=_F8, device="cuda")
                rs = act_m.create_packed_scale_tensor(64, 64, 3072, 128, "cuda")
                rs.fill_(0x7F7F7F7F)
                gq, gsc = torch.zeros_like(rq), rs.clone()
                fn_s = act_m.silu_and_mul_masked_post_quant_packed_fwd
                fn_s(ug, rq, rs, 128, mm, lim)
                rk.silu_mul_clamp_ue8m0_masked(
                    ug, mm, gq, gsc, clamp_limit=lim, expected_m=2
                )
                for e in range(64):
                    m = int(mm[e])
                    if m > 0:
                        _eq(self, (rs[e, :m], gsc[e, :m]))
                        _eq(self, (rq[e, :m].view(_U8), gq[e, :m].view(_U8)))

            p = dict(dim=3072, n_routed_experts=512, n_activated_experts=16, ep_size=8)
            p.update(moe_inter_dim=1536, routed_expert_hidden=1536, ep_rank=0)
            args_p = _margs(10.0, masked_max_token_num=512, **p)
            _, lw_p = _fp8_lw(
                512, 64, 3072, 1536, 1536, "cuda", 7, gdt=_F32, eager=False
            )
            moe_opt = moe_mod.Hy4LatentMoe(args_p, lw_p, use_fused_moe=True)
            moe_base = moe_mod.Hy4LatentMoe(args_p, lw_p, use_fused_moe=True)
            moe_opt.tp_all_reduce = moe_base.tp_all_reduce = lambda t: t
            self.assertTrue(moe_opt._fast_masked_enabled)
            moe_base._fast_masked_enabled = False
            moe_base._routed_up_shared_w2 = moe_base._ru_sw2_fp8 = None
            moe_base._gate_rd_sw13 = moe_base._rd_sw13_fp8 = None
            moe_base.gate_w = lw_p[W.moe_gate]
            for t in (6,):
                x = _bf(1, t, 3072, s=0.5)
                yo, yb = moe_opt(x), moe_base(x)
                self.assertTrue(_cos(yo, yb) > 0.99 and _rel(yo, yb) < 0.085)
                _zero_ev(self, lambda: moe_opt(x))

        cap_fn = moe_mod._resolve_mega_moe_fp8_capacity
        for ep, cp, want in ((8, False, 1920), (2, True, 32768), (8, True, 8192)):
            self.assertEqual(cap_fn(ep, 512, 16, 1536, 1536, cp_enabled=cp), want)
        if torch.cuda.get_device_capability()[0] != 10:
            return
        with _local_nccl_pg():
            p = dict(dim=3072, n_routed_experts=64, n_activated_experts=16, ep_size=1)
            p.update(moe_inter_dim=1536, routed_expert_hidden=1536, ep_rank=0)
            args_m = _margs(10.0, masked_max_token_num=512, **p)
            lw_e, lw_f = _fp8_lw(64, 64, 3072, 1536, 1536, "cuda", 17, nrand=True)
            eager_p = moe_mod.Hy4LatentMoe(args_m, lw_e, use_fused_moe=False)
            mkw = dict(use_fused_moe=True, use_mega_moe_fp8=True)
            mega_p = moe_mod.Hy4LatentMoe(
                args_m, lw_f, mega_moe_max_tokens_per_rank=48, **mkw
            )
            self.assertIsNotNone(mega_p._mega_executor)
            self.assertEqual(mega_p.fused_moe.strategy_name, "mega_moe_fp8")
            xr = _bf(1, 16, 3072)
            ye, ym = eager_p(xr).clone(), mega_p(xr)
            self.assertTrue(_cos(ym, ye) > 0.99 and _rel(ym, ye) < 0.13)
            del eager_p, lw_e

            xc = _bf(1, 80, 3072)
            y_sn = hy4_rmsnorm(
                mega_p(xc, skip_post_norm=True), mega_p.combine_norm, mega_p.eps
            )
            _close(y_sn, mega_p(xc))
            z0 = torch.empty(1, 0, 3072, dtype=_BF, device="cuda")
            self.assertEqual(tuple(mega_p(z0).shape), (1, 0, 3072))
            x48, x6 = _bf(1, 48, 3072), _bf(1, 6, 3072)
            _ = mega_p(x48), mega_p(x6)
            torch.cuda.synchronize()
            _zero_ev(self, lambda: mega_p(x6))
            g48, y48 = th.capture_cuda_graph(lambda: mega_p(x48))
            g6, y6 = th.capture_cuda_graph(lambda: mega_p(x6))
            n48, n6 = torch.randn_like(x48), torch.randn_like(x6)
            x48.copy_(n48)
            x6.copy_(n6)
            g6.replay()
            g48.replay()
            torch.cuda.synchronize()
            _close(y6, mega_p(n6))
            _close(y48, mega_p(n48))

            _, lw_z = _fp8_lw(
                64, 64, 3072, 1536, 1536, "cuda", 37, zeros=True, eager=False
            )
            mega_16k = moe_mod.Hy4LatentMoe(
                args_m, lw_z, mega_moe_max_tokens_per_rank=16384, **mkw
            )
            x16 = _bf(1, 16384, 3072)
            y16 = mega_16k(x16, skip_post_norm=True)
            self.assertEqual(tuple(y16.shape), (1, 16384, 3072))
            self.assertTrue(torch.isfinite(y16).all())
            _zero_ev(self, lambda: mega_16k(x16, skip_post_norm=True))

    @torch.inference_mode()
    def test_stage_pad_pack_copy_split_route_quant_and_block_fusion(self):
        from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper as dgw
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import fp8_kernel as fk
        from rtp_llm.models_py.triton_kernels.moe import mega_moe_input_pack as mip

        dev = torch.device("cuda:0")
        se_kw = dict(all_reduce_max_fn=lambda _: 1 / 0, fixed_pad_tokens=512)
        with moe_mod.stage_ep_step(512, dev, **se_kw) as st:
            got_p = (st.pad_tokens, st.local_tokens, moe_mod._active_stage_ep_pad(512))
            self.assertEqual(got_p, (512, 512, 512))
            self.assertIsNone(moe_mod._active_stage_ep_pad(256))
        self.assertIsNone(moe_mod._active_stage_ep_pad(512))
        s64 = torch.randint(-1, 512, (256, 16), dtype=_I64, device=dev)
        ref32 = s64.to(_I32)
        _ = rk.cast_i64_to_i32(s64)
        out32: List[torch.Tensor] = []
        _zero_ev(self, lambda: out32.append(rk.cast_i64_to_i32(s64)))
        _eq(self, (out32[0], ref32))

        torch.manual_seed(303)
        e_p, l_p, i_p = 512, 1536, 1536
        bias = (torch.randn(e_p, device=dev) * 0.1).contiguous()
        lg, rs = _bf(48, e_p, s=0.5, dev=dev), _bf(48, l_p + 2 * i_p, s=0.5, dev=dev)
        b0 = _epack(48, l_p, 16, dev)
        b1, b2, br = ([torch.empty_like(t) for t in b0] for _ in range(3))
        cat = torch.cat([lg, rs], 1).contiguous()
        sh0 = rk.route_pack_mega_moe_fp8(cat, bias, *b0, e_p, l_p, i_p, 16, 2.5)
        sh1 = moe_mod.split_route_pack_mega_moe_fp8(
            lg, rs, bias, *b1, l_p, i_p, 16, 2.5
        )
        rk.router_select_from_logits(
            lg, bias, 16, 2.5, out_weights=b2[3], out_ids=b2[2], ids_int64=True
        )
        sh2 = rk.pack_mega_moe_fp8_only(rs, b2[0], b2[1], l_p, i_p)
        mip.fused_pack_mega_moe_inputs_optimized(
            rs[:, :l_p].contiguous(), b2[3], b2[2], *br
        )
        for bx in (b1, b2, br):
            _eq(self, (b0[0].view(_U8), bx[0].view(_U8)), (b0[1], bx[1]))
        _eq(self, (b0[2], b1[2]), (b0[3], b1[3]), (sh0, sh1), (sh1, sh2))
        self.assertIsNone(
            rk.pack_mega_moe_fp8_only(rs[:, :l_p].contiguous(), b0[0], b0[1], l_p, 0)
        )

        qkw = dict(group_size=128, column_major_scales=True, scale_tma_aligned=True)
        q0, _ = moe_mod.quant_pair_fp8_ue8m0(_bf(0, 640, dev=dev), _bf(0, 256, dev=dev))
        self.assertEqual((tuple(q0.shape), q0.dtype), ((0, 896), _F8))
        if not (_attn_fp8_runtime_ok(dev) and dgw.is_deep_gemm_e8m0_used()):
            return
        a, b = _bf(17, 1536, s=0.25, dev=dev), _bf(17, 1536, s=0.25, dev=dev)
        qg, sg = moe_mod.quant_pair_fp8_ue8m0(a, b)
        rf, rs2 = fk.sgl_per_token_group_quant_fp8(
            torch.cat([a, b], -1), scale_ue8m0=True, **qkw
        )
        wq, ws = fk.per_block_cast_to_fp8(_bf(512, 3072, s=0.1, dev=dev), False)
        wu, wsu = fk.requant_weight_ue8m0(wq, ws.float())
        yn, yr = torch.empty((17, 512), dtype=_BF, device=dev), torch.empty(
            (17, 512), dtype=_BF, device=dev
        )
        dgw.fp8_gemm_nt((qg, sg), (wu, wsu), yn, disable_ue8m0_cast=False)
        dgw.fp8_gemm_nt((rf, rs2), (wu, wsu), yr, disable_ue8m0_cast=False)
        _close(yn, yr)

        bk = dict(dim=512, heads=4, swa_heads=4, q_lora_rank=128, kv_lora_rank=512)
        bk.update(qk_nope=64, qk_rope=64, v_head=64, mrope_section=[16, 8, 8])
        bk.update(indexer_head_dim=32, n_routed_experts=64, n_activated_experts=4)
        bk.update(moe_inter_dim=512, routed_expert_hidden=512, dense_inter_dim=512)
        bk.update(layer_types=["indexed_attention"] * 2, indexer_types=["full"] * 2)
        args_b = _margs(10.0, fused_moe_executor=True, **bk)
        lw0 = th.make_bf16_model_weights(args_b, device=str(dev)).weights[0]
        lw1_e, lw1_f = _fp8_lw(64, 64, 512, 512, 512, dev, 1204, gdt=_F32)
        rope = Hy4Rope(args_b)
        blk0 = Hy4DecoderBlock(args_b, lw0, 0, rope)
        blk1 = Hy4DecoderBlock(args_b, {**lw0, **lw1_f}, 1, rope)
        m1 = blk1.mlp
        self.assertTrue(blk0.mlp._w13_fp8 is not None and m1._rd_sw13_fp8 is not None)
        self.assertTrue(
            m1._gate_rd_sw13 is None and blk0._mlp_wants_fp8 and blk1._mlp_wants_fp8
        )
        x_in = _bf(2, 4, 512, s=0.3, dev=dev)
        mlp0_ref = Hy4DenseMlp(args_b, lw0)
        mlp0_ref._w13_fp8 = mlp0_ref._w2_fp8 = None
        mlp0_ref._w13 = torch.cat(
            [lw0[Hy4W.hy4_dense_w1], lw0[Hy4W.hy4_dense_w3]], 0
        ).contiguous()
        self.assertGreater(_cos(blk0.mlp(x_in), mlp0_ref(x_in)), 0.995)
        e1_y = moe_mod.Hy4LatentMoe(args_b, lw1_e, use_fused_moe=False)(x_in)
        self.assertGreater(_cos(m1(x_in), e1_y), 0.995)
        st_b = _bf(1, 8, args_b.hc_mult, 512, s=0.3, dev=dev)
        pos_b = torch.arange(8, device=dev).view(1, 8)

        def _fstep():
            for bl in (blk0, blk1):
                bl._forward_step(st_b, pos_b, cache=th.OracleKVCache())

        _fstep()
        _zero_ev(self, _fstep, needle="copy_2d")

        x_full = _bf(1040, 512, s=0.4, dev=dev)
        sx_q, sx_s = fk.sgl_per_token_group_quant_fp8(x_full, scale_ue8m0=True, **qkw)
        orig_ev, seen_pre = m1._eval_rd_sw13_fp8, []

        def _spy(cf, pf=None):
            seen_pre.append((int(cf.shape[0]), pf is not None))
            return orig_ev(cf, pf)

        x_u = x_full.unsqueeze(0)
        for skip_n, pre_arg in ((True, (sx_q, sx_s)), (False, None)):
            outs_c = []
            for cap in (512, 1040):
                seen_pre.clear()
                m1._mega_executor = SimpleNamespace(
                    _mega_buf=SimpleNamespace(num_max_tokens_per_rank=cap),
                    prepacked_input_views=lambda ct: _epack(ct, 512, 4, dev),
                    forward_prepacked=lambda xf: (xf.to(_BF) * 0.25).contiguous(),
                )
                with patch.object(m1, "_eval_rd_sw13_fp8", side_effect=_spy):
                    out_s = m1._stage_ep_mega_forward(
                        x_u, skip_post_norm=skip_n, pre_fp8=pre_arg
                    )
                    outs_c.append(out_s)
                if pre_arg is not None:
                    self.assertEqual(seen_pre, [(1040, True)])
            _close(outs_c[0], outs_c[1])


if __name__ == "__main__":
    unittest.main()
