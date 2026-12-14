"""Zero-sync verification tests for ERNIE-5.5 prefill forward and profiler trace."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.profiler import ProfilerActivity

from rtp_llm.models_py.distributed import collective_torch as ct
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
from rtp_llm.models_py.modules.ernie55.fused_moe import dp_ep_dispatcher as dm
from rtp_llm.models_py.modules.ernie55.fused_moe import latent_moe_fp8 as lmoe
from rtp_llm.models_py.modules.ernie55.fused_moe import rebalance as reb
from rtp_llm.models_py.modules.ernie55.prefill import forward as pf
from rtp_llm.models_py.modules.ernie55.sparse_attn import step_meta as sm
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import chunked_layer
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf

cl = chunked_layer


class _MegaStub:
    """Stand-in for a MegaMoE-enabled ``ErnieFusedLatentMoe`` (shared dispatch)."""

    _mega_moe_enabled = True
    use_mega_moe = True


cl._uses_chunked_mega_moe.register(_MegaStub)(
    lmoe._ernie_latent_moe_uses_chunked_mega_moe
)

_BF, _I32, _I64, _F32 = torch.bfloat16, torch.int32, torch.int64, torch.float32
_S1 = "cudaStreamSynchronize cudaDeviceSynchronize cudaEventSynchronize"
_SYNC = (_S1 + " pageable_htod dtoh").split()
_FLOOR = {"v": None}
_t32 = lambda v, d=None: torch.tensor(v, dtype=_I32, device=d)


def _profile_zs(dev, fn, *, forbid_item=False):
    orig = torch.Tensor.item

    def _ban(t):
        if t.is_cuda:
            raise AssertionError("Unexpected CUDA .item() during zero-sync prefill")
        return orig(t)

    def _once(target):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "trace.json")
            acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
            with torch.inference_mode(), torch.profiler.profile(activities=acts) as pr:
                res = target()
            torch.cuda.synchronize(dev)
            pr.export_chrome_trace(p)
            evs = json.load(open(p, encoding="utf-8"))
        cnt = {k: 0 for k in _SYNC}
        for ev in evs["traceEvents"] if "traceEvents" in evs else ():
            nm = ev["name"] if "name" in ev else ""
            if nm in cnt:
                cnt[nm] += 1
            elif "Memcpy HtoD (Pageable" in nm:
                cnt["pageable_htod"] += 1
            elif "Memcpy DtoH" in nm:
                cnt["dtoh"] += 1
        return res, cnt

    if _FLOOR["v"] is None:
        _, _FLOOR["v"] = _once(lambda: torch.ones(1, device="cuda") + 1)
    torch.Tensor.item = _ban if forbid_item else orig
    try:
        res, raw = _once(fn)
    finally:
        torch.Tensor.item = orig
    fl = _FLOOR["v"]
    return res, {k: raw[k] - (fl[k] if k in fl else 0) for k in raw}


def _fake_layer(lid, moe, cr=None):
    def _fwd(h, fn, *, is_decode=False, **_k):
        _ = fn(h, None)
        if moe is None:
            return h
        return cr(h, is_decode) if cr else moe.forward(h, is_decode=is_decode)

    kw = dict(layer_id=lid, is_h=lid % 6 == 0, use_fused=True, stream_dtype=_F32)
    kw.update(_attn_map_f32=None, moe=moe, forward_with_attn=_fwd)
    return NS(attn=NS(forward_paged=lambda n, *a, **k: n), **kw)


_D1 = "input_lengths input_lengths_device prefix_lengths prefix_lengths_device"
_D2 = " kv_cache_kernel_block_id kv_cache_kernel_block_id_device cache_store_writer"
_DK = (_D1 + _D2).split()
_da = lambda: NS(is_prefill=True, is_s_padded=False, **dict.fromkeys(_DK))


def _fake_tf(dev, dim, layers, *, args_ns=None, rand_emb=False):
    def _emb(ids):
        t = torch.randn((int(ids.numel()), dim), dtype=_BF, device=ids.device)
        return t * 0.1 if rand_emb else torch.ones_like(t)

    ans = args_ns or NS(dim=dim, n_layers=len(layers), norm_eps=1e-6)
    hh = lambda h, return_pre_hc=False, **_k: (h, h) if return_pre_hc else h
    kw = dict(use_fused=True, embed=torch.empty(16, dim, dtype=_BF, device=dev))
    kw.update(args=ans, n=1, layers=layers, embed_streams_forward=_emb)
    return NS(head_hidden_forward=hh, **kw)


def _make_42l_mega(args, seed, dev, *, args_ns=None, cap=256):
    lw = sf.build_layer_weights(args, False, seed, dev, jitter_attn_norm=False)
    kw = dict(ep_size=1, ep_rank=0, use_mega_moe=False, mega_moe_prefill_rebalance=True)
    moe = lmoe.ErnieFusedLatentMoe.from_layer_weights(lw, args, **kw)
    moe._mega_l1_w = moe._mega_l1_sf = moe._mega_l2_w = moe._mega_l2_sf = None
    ld, tk = moe.latent_dim, moe.topk
    em = lambda s, dt: torch.empty(s, dtype=dt, device=dev)
    b = NS(num_max_tokens_per_rank=cap, x=em((cap, ld), torch.float8_e4m3fn))
    b.x_sf, b.topk_idx = em((cap, ld // 128), _I32), em((cap, tk), _I64)
    b.topk_weights = em((cap, tk), _F32)
    moe._mega_buf, moe._mega_y = b, torch.zeros((cap, ld), dtype=_BF, device=dev)
    moe._mega_moe_enabled, moe.ep_size, moe.mega_moe_prefill_rebalance = True, 4, True
    ls = [_fake_layer(0, None)] + [_fake_layer(i, moe) for i in range(1, 42)]
    return moe, _fake_tf(dev, args.dim, ls, args_ns=args_ns, rand_emb=True)


def _cp_ctx(d, sf_l, pfx, nt, hpl, **ex):
    kw = dict(seq_len_full=sf_l, prefix_length=pfx, input_lengths_global_host=[sf_l])
    kw.update(prefix_lengths_host=[pfx] if hpl else None)
    kw.update(input_lengths_global=_t32([sf_l], d), prefix_lengths=_t32([pfx], d))
    kw.update(global_positions=torch.arange(pfx, pfx + nt, dtype=_I32))
    return NS(req_id_per_token=torch.zeros(nt, dtype=_I32), **kw, **ex)


@contextlib.contextmanager
def _patch_dist(pg, extra=(), **kw):
    with contextlib.ExitStack() as st:
        ec, po = st.enter_context, mock.patch.object
        ec(po(ct, "_stage_gloo_group", pg))
        for k in ("is_available", "is_initialized"):
            ec(po(dist, k, return_value=True))
        if "fmeta" in kw and kw["fmeta"] is not None:
            fn = lambda *a, _m=kw["fmeta"], **k: _m
            ops = (None, None, None, fn, fn, None)
            ec(po(pf, "_get_fused_prefill_ops", return_value=ops))
        pm = (
            (dist, "get_process_group_ranks", "ranks", 0),
            (pf, "primary_attention_inputs", "attn", 0),
            (pf, "build_ernie55_prefill_cp_ctx", "cp", 0),
            (dist, "all_reduce", "ar", 1),
            (dist, "all_gather_into_tensor", "ag", 1),
            (dist, "all_to_all_single", "a2a", 1),
        )
        for o, a, k, se in pm:
            if k in kw and kw[k] is not None:
                pk = {"side_effect": kw[k]} if se else {"return_value": kw[k]}
                ec(po(o, a, **pk))
        if "mega" in kw and kw["mega"] is not None:
            import deep_gemm

            ec(po(deep_gemm, "fp8_fp4_mega_moe", side_effect=kw["mega"]))
        for o, a, pk in extra:
            ec(po(o, a, **pk))
        yield


class Ernie55PrefillZeroSyncTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.dev = dev = torch.device("cuda:0")
        Ernie55Model._mtp_hidden_requested = False
        cls.args, mw, _, _ = sf.build_full_model_weights(dev, max_seq_len=2048)
        cfg = sf.model_config_from_args(cls.args)
        cls.model = Ernie55Model(cfg, None, mw, None, max_generate_batch_size=8)
        ckw = dict(stride_pad=96, gen_num_per_cycle=4)
        cls.cache = fk.FakeKVCache([fk.H_TAGS, fk.D_TAGS], 2, 48, dev, cls.args, **ckw)
        cls.model.initialize(NS(kv_cache=cls.cache, is_speculative=False))
        assert cls.model.transformer.use_fused

    def _assert_zs(self, cnt, ctx="", *, all5=True):
        ks = _SYNC if all5 else (_SYNC[0], _SYNC[3], _SYNC[4])
        for k in ks:
            self.assertEqual(cnt[k], 0, (ctx, cnt))

    def _run_42l(self, tf, attn, pg, ids, pkw, clr, ctx="", fi=True, chk=None):
        with _patch_dist(pg, **pkw), torch.inference_mode():
            pf.forward_prefill(tf, None, ids, {"d_kv": attn})
        torch.cuda.synchronize(self.dev)
        clr()

        def _meas():
            with _patch_dist(pg, **pkw):
                out = pf.forward_prefill(tf, None, ids, {"d_kv": attn})
                if chk is not None:
                    chk()
                return out

        out, cnt = _profile_zs(self.dev, _meas, forbid_item=fi)
        self.assertEqual(tuple(out.shape), (int(ids.numel()), tf.args.dim))
        if ids.numel() > 0:
            self.assertTrue(bool(torch.isfinite(out).all()))
        self._assert_zs(cnt, ctx)

    def test_01_fused_model_prefill_profiler_zero_sync(self) -> None:
        d, v, bmi = self.dev, self.args.vocab_size, sf.build_model_inputs
        torch.cuda.synchronize(d)
        r0, r1 = fk.FakeRequest(self.cache), fk.FakeRequest(self.cache)
        r0.ensure(192)
        r1.ensure(256)
        rids = lambda n: torch.randint(0, v, (n,), device=d, dtype=_I64)
        mk = lambda rs, n, il, pl: bmi(rs, rids(n), il, pl, is_prefill=True, device=d)
        with torch.inference_mode():
            for rs, n, il, pl in ([r0], 64, [64], [0]), ([r1], 128, [128], [0]):
                self.model.forward(mk(rs, n, il, pl))
            self.model.forward(mk([r0, r1], 80, [32, 48], [64, 128]))
        inp = mk([r0, r1], 80, [32, 48], [96, 176])
        torch.cuda.synchronize(d)
        fn = lambda: self.model.forward(inp).hidden_states
        out, cnt = _profile_zs(d, fn, forbid_item=True)
        self.assertEqual(tuple(out.shape), (80, self.args.dim))
        self.assertTrue(bool(torch.isfinite(out).all()))
        self._assert_zs(cnt, "test_01")

    def test_01b_chunked_mega_moe_dispatch_registered_for_ernie_latent_moe(
        self,
    ) -> None:
        self.assertIs(
            cl._uses_chunked_mega_moe.dispatch(lmoe.ErnieFusedLatentMoe),
            lmoe._ernie_latent_moe_uses_chunked_mega_moe,
        )
        self.assertTrue(cl._uses_chunked_mega_moe(_MegaStub()))
        decode = _MegaStub()
        decode._is_decode_role = True
        self.assertFalse(cl._uses_chunked_mega_moe(decode))

    def test_02_42l_megamoe_one_gloo_and_prefill_meta_zero_sync(self) -> None:
        d, cc, pg, gc = self.dev, [], object(), []

        def _run(h, is_d):
            cs = []
            cc.append(cs)
            cb = lambda s, e, _o: cs.append((s, e)) or h[s:e]
            return cl.run_moe_chunks(h, 16384, cb, is_decode_forward=is_d)

        m_ns = _MegaStub()
        lyrs = [_fake_layer(i, m_ns if i > 0 else None, _run) for i in range(42)]
        tf, attn = _fake_tf(d, 64, lyrs), _da()
        fm = NS(positions_i32=torch.empty(0, dtype=_I32, device=d))

        def _red(t, op=None, group=None):
            gc.append((t.device.type, t.dtype, group))
            t.fill_(65536)

        pkw, ids = dict(attn=attn, fmeta=fm, ar=_red), torch.arange(256, dtype=_I32)
        clr = lambda: (gc.clear(), cc.clear())
        self._run_42l(tf, attn, pg, ids, pkw, clr, "t02", False)
        self.assertEqual((gc, len(cc)), ([("cpu", _I64, pg)], 41))
        exp = [(0, 256), (256, 256), (256, 256), (256, 256)]
        self.assertTrue(all(c == exp for c in cc))

        B, reqs = 12, [fk.FakeRequest(self.cache) for _ in range(12)]
        for r in reqs:
            r.ensure(64)
        ids_b, bmi = torch.arange(B * 16, dtype=_I64, device=d), sf.build_model_inputs
        b12 = bmi(reqs, ids_b, [16] * B, [8] * B, is_prefill=True, device=d)

        def _dbt(req, il, pl_h, pl_d, ctx_kv=None):
            out, z = {}, torch.empty(0, dtype=_I32)
            for tag in self.cache.group_tags:
                t = _t32([req.tables[tag]])
                ns = NS(is_prefill=True, is_s_padded=False, input_lengths=z)
                ns.prefix_lengths, ns.input_lengths_device = pl_h, _t32([il], d)
                ns.prefix_lengths_device, ns.kv_cache_block_id = _t32([pl_d], d), t
                ns.kv_cache_kernel_block_id = t
                ns.kv_cache_kernel_block_id_device = t.to(d)
                if ctx_kv is not None:
                    ns.context_total_kv_length = ctx_kv
                out[tag] = ns
            return out

        bt1 = _dbt(reqs[0], 32, _t32([16]), 16)
        btd = _dbt(reqs[0], 32, torch.empty(0, dtype=_I32), 16, 48)
        cp1, cpd = _cp_ctx(d, 64, 0, 32, True), _cp_ctx(d, 48, 16, 24, False)
        a, c = self.args, self.cache
        bf, bcf = sm.build_fused_prefill_meta, sm.build_fused_cp_prefill_meta

        def _ms():
            r0 = [bf(a, c, bt1, 32, d), bcf(a, c, bt1, cp1, 32, d)]
            r1 = [bf(a, c, b12.attention_inputs, B * 16, d), bf(a, c, btd, 32, d)]
            return r0 + r1 + [bcf(a, c, btd, cpd, 24, d)]

        _ms()
        torch.cuda.synchronize(d)
        ms, cnt = _profile_zs(d, _ms)
        self.assertEqual(tuple(m.num_tokens for m in ms), (32, 64, B * 16, 32, 48))
        p3, p4 = int(ms[3].req_prefix_i32[0]), int(ms[4].req_prefix_i32[0])
        self.assertEqual((p3, p4), (16, 16))
        self._assert_zs(cnt, "test_03", all5=False)

    def test_04_dp_ep_dispatcher_and_d_indexer_ref_zero_sync(self) -> None:
        d, MG = self.dev, mock.MagicMock
        spg, sg = MG(spec=dist.ProcessGroup), MG(spec=dist.ProcessGroup)
        sg.size.return_value = 4
        ex = [(dist, "get_world_size", {"return_value": 8})]
        ex += [(dm.collective_torch, "_get_group", {"return_value": spg})]
        with _patch_dist(sg, extra=ex):
            dkw = dict(ep_size=4, ep_rank=0, latent_dim=2048, topk=10, device=d)
            dp = dm.ErnieDpEpDispatcher(**dkw)
            self.assertIs(dp._cpu_group, sg)
            self.assertIs(dp.process_group, spg)

        torch.cuda.synchronize(d)
        g = torch.Generator("cpu").manual_seed(77)
        cql, ckl = [0, 6, 6, 30, 38], [0, 8, 12, 48, 56]
        qi = torch.randn(38, 8, 64, generator=g).to(d, _BF)
        ki = torch.randn(56, 64, generator=g).to(d, _BF)
        hw = torch.randn(38, 8, generator=g).to(d, _F32)
        qp = torch.cat([torch.arange(2, 8), torch.arange(10, 34), torch.arange(0, 8)])
        qpd, cqd = qp.to(d, _I32), _t32(cql, d)
        kw = dict(cu_seqlens_kv=_t32(ckl, d), window_size=6, topk=8, return_scores=True)
        fn = lambda: sf.d_indexer_hadamard_fp32_ref(qi, ki, hw, qpd, cqd, **kw)
        fn()
        torch.cuda.synchronize(d)
        (oi, ol, msk), cnt = _profile_zs(d, fn, forbid_item=True)
        self._assert_zs(cnt, "test_05", all5=False)
        self.assertEqual((tuple(ol.shape), int(ol[0]), int(ol[-1])), ((38,), 3, 8))
        self.assertEqual((int(oi[0, 0, 0]), tuple(msk.shape)), (0, (38, 56)))

    def test_08_4rank_real_gloo_rebalancer_caches_counts_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arg = (os.path.join(tmp, "gloo_rdv"),)
            mp.spawn(_gloo_rebalance_worker, args=arg, nprocs=4, join=True)

    def test_09_ernie_fused_latent_moe_rebalance_and_cp_eq_ep_zero_sync(self) -> None:
        d = self.dev
        torch.cuda.synchronize(d)
        moe, tf = _make_42l_mega(self.args, 901, d)
        attn = _da()
        fm = NS(positions_i32=torch.empty(0, dtype=_I32, device=d))
        ban_ag = mock.Mock(side_effect=AssertionError("Unexpected all_gather"))

        def _mg(*, y, _s=None, **_k):
            _s["mega"] += 1
            y.zero_()

        def _red(t, op=None, group=None, _c=None, _s=None):
            _s["gloo"] += 1
            self.assertEqual((t.device.type, t.dtype), ("cpu", _I64))
            t[0] = max(_c)
            if t.numel() in (len(_c), 1 + len(_c)):
                off = int(t.numel() == 1 + len(_c))
                for i, v in enumerate(_c):
                    t[off + i] = v

        def _a2a(o, _i, *_a, _s=None, **_k):
            _s["a2a"] += 1
            if o.numel() > 0:
                o.zero_()

        for nm, rk, cbr, er, ea, em in (
            ("balanced", 0, [256, 256, 256, 256], False, 0, 41),
            ("imbal_multi", 0, [1280, 0, 0, 0], True, 82, 82),
            ("imbal_idle", 1, [0, 512, 0, 0], True, 82, 41),
        ):
            moe.ep_rank, moe._mega_prefill_rebalancer = rk, None
            pg = moe.ep_group = NS(size=lambda: 4, rank=lambda _r=rk: _r)
            lt, st = cbr[rk], {"gloo": 0, "mega": 0, "a2a": 0}

            def _chk(_l=lt, _c=cbr, _e=er):
                g_c = moe._get_mega_prefill_rebalancer(d).gather_counts(_l)
                self.assertEqual((g_c, reb.needs_ep_input_rebalance(_c)), (_c, _e))

            ar_f = lambda t, op=None, group=None, _c=cbr, _s=st: _red(t, _c=_c, _s=_s)
            pkw = dict(attn=attn, fmeta=fm, ag=ban_ag, ranks=[0, 1, 2, 3], ar=ar_f)
            pkw.update(a2a=lambda o, i, *a, _s=st, **k: _a2a(o, i, _s=_s))
            pkw.update(mega=lambda *, y, _s=st, **k: _mg(y=y, _s=_s))
            ids = torch.arange(lt, dtype=_I32, device=d)
            clr = lambda _s=st: _s.update(gloo=0, mega=0, a2a=0)
            self._run_42l(tf, attn, pg, ids, pkw, clr, nm, True, _chk)
            self.assertEqual((st["gloo"], st["mega"], st["a2a"]), (2, em, ea), (nm, st))

        akw = dict(dim=self.args.dim, n_layers=42, norm_eps=1e-6, dp_size=1)
        akw.update(ep_size=4, cp_size=4, tp_size=4)
        moe_cp, tf_cp = _make_42l_mega(self.args, 902, d, args_ns=NS(**akw))
        pg = NS(size=lambda: 4, rank=lambda: 0)
        moe_cp.ep_rank, moe_cp.ep_group, moe_cp._mega_prefill_rebalancer = 0, pg, None
        fcp = NS(chunk_length=256, seq_len_full=1024, padded_seq_len=1024, cp_size=4)
        fcp.gather_restore_positions = None
        fm_cp = NS(num_tokens=1024, positions_i32=torch.empty(0, dtype=_I32, device=d))
        st_cp = {"gloo": 0, "mega": 0}
        ban_gl = mock.Mock(side_effect=AssertionError("Unexpected Gloo in DP1 CP==EP"))
        pkw = dict(attn=attn, fmeta=fm_cp, ar=ban_gl, ag=ban_ag, cp=fcp)
        pkw.update(ranks=[0, 1, 2, 3], mega=lambda *, y, **k: _mg(y=y, _s=st_cp))
        ids = torch.arange(256, dtype=_I32, device=d)
        clr = lambda: st_cp.update(gloo=0, mega=0)
        self._run_42l(tf_cp, attn, pg, ids, pkw, clr, "cp")
        self.assertEqual((st_cp["gloo"], st_cp["mega"]), (0, 41))

    def test_11_resolve_cp_uniform_moe_plan_guards_and_eager_fused_parity(self) -> None:
        pg, bpg = NS(size=lambda: 4, rank=lambda: 0), NS(size=lambda: 2, rank=lambda: 0)
        ls, bls = [NS(moe=NS(ep_group=pg))], [NS(moe=NS(ep_group=bpg))]
        ba = NS(dp_size=1, cp_size=4, ep_size=4, tp_size=4, dim=8)
        bcp = NS(cp_size=4, chunk_length=256, seq_len_full=1024, padded_seq_len=1024)
        bcp.gather_restore_positions = None
        mod = lambda b, ov: NS(**{**b.__dict__, **ov}) if ov else b
        ok, z0 = (256, [256] * 4), torch.empty(0)
        zcp = {"chunk_length": 0, "padded_seq_len": 0}
        rcp = {"gather_restore_positions": z0}
        cases = (
            ("ok_exp", {}, {}, 256, 1024, 0, 0, ok),
            ("ok_no_exp", {}, {}, 256, None, 0, 0, ok),
            ("zero_T", {}, zcp, 0, 1024, 0, 0, None),
            ("bad_tp", {"tp_size": 2}, {}, 256, 1024, 0, 0, None),
            ("bad_pad", {}, {"padded_seq_len": 1280}, 256, 1024, 0, 0, None),
            ("restore", {}, rcp, 256, 1024, 0, 0, None),
            ("bad_exp", {}, {}, 256, 900, 0, 0, None),
            ("bad_lpg", {}, {}, 256, 1024, 1, 0, None),
            ("bad_spg", {}, {}, 256, 1024, 0, 1, None),
        )
        fn = pf._resolve_cp_uniform_moe_plan
        for nm, ao, co, tv, ef, bl, bs, exp in cases:
            with self.subTest(case=nm), _patch_dist(bpg if bs else pg):
                kw = {} if ef is None else {"expected_full_tokens": ef}
                got = fn(mod(ba, ao), bls if bl else ls, mod(bcp, co), tv, **kw)
                self.assertEqual(got, (None, None) if exp is None else exp)

        rec, d = [], self.dev
        z48 = torch.zeros((4, 8), dtype=_BF, device=d)
        fcp = _cp_ctx(d, 16, 0, 4, True, cp_size=4, chunk_length=4, padded_seq_len=16)
        fcp.gather_restore_positions = None
        fcp.input_lengths_global = fcp.prefix_lengths = None
        fcp.global_positions = torch.arange(4, device=d)
        fcp.req_id_per_token = torch.zeros(4, dtype=torch.long, device=d)
        fm = NS(num_tokens=16, positions_i32=torch.arange(4, dtype=_I32, device=d))

        def _rec(_l, _t, _d, **k):
            rec.append((k["synchronized_tokens"], k["synchronized_rank_counts"]))
            return contextlib.nullcontext()

        ex = [(pf, "synchronized_moe_chunk_plan", {"side_effect": _rec})]
        ex += [(pf, "ErniePagedPools", {"return_value": NS()})]
        ex += [(pf, "block_tables_for", {"return_value": None})]
        ex += [(pf, "embed_streams", {"return_value": z48})]
        for fused in (False, True):
            m = _fake_tf(d, 8, [], args_ns=ba)
            m.use_fused, m.final_norm = fused, lambda x: x
            m.begin_dp_ep_step = m.end_dp_ep_step = lambda *a, **k: None
            m.hc_head = NS(head=lambda x: x.squeeze(1))
            with _patch_dist(pg, extra=ex, fmeta=fm, cp=fcp):
                pf.forward_prefill(m, None, torch.zeros(4, dtype=_I32, device=d), None)
        self.assertEqual(rec, [(4, [4, 4, 4, 4]), (4, [4, 4, 4, 4])])


def _gloo_rebalance_worker(rank: int, store_path: str) -> None:
    kw = dict(init_method=f"file://{store_path}", rank=rank, world_size=4)
    dist.init_process_group("gloo", timeout=timedelta(seconds=30), **kw)
    prev, oar, calls = ct._stage_gloo_group, dist.all_reduce, {"ar": 0}
    ct._stage_gloo_group = dist.group.WORLD
    ban_ag = mock.Mock(side_effect=AssertionError("Unexpected all_gather in Gloo"))
    ar_fn = lambda *a, **k: calls.__setitem__("ar", calls["ar"] + 1) or oar(*a, **k)
    try:
        m = _MegaStub()
        lyrs = [NS(moe=None)] + [NS(moe=m) for _ in range(41)]
        dev, R = torch.device("cuda:0"), reb.MegaMoePrefillRebalancer
        rkw = dict(device=dev, latent_dim=2048, topk=4, num_experts=16)
        rb = R(ep_rank=rank, ep_size=4, group=dist.group.WORLD, **rkw)
        assert rb.uses_stage_group
        sub = dist.new_group([0, 1])
        ex = ((torch.cuda, "is_available", {"return_value": False}),)
        with _patch_dist(dist.group.WORLD, extra=ex, ar=ar_fn, ag=ban_ag):
            for cbr in ([256, 256, 256, 256], [512, 0, 256, 0], [19, 0, 16385, 7]):
                lt, calls["ar"] = cbr[rank], 0
                with cl.synchronized_moe_chunk_plan(lyrs, lt, dev):
                    assert cl.planned_moe_tokens() == max(cbr)
                    assert cl.planned_moe_rank_counts() == tuple(cbr)
                    for _ in range(41):
                        assert rb.gather_counts(lt) == cbr
                        assert cl.synchronize_moe_chunk_tokens(lt, dev) == max(cbr)
                    assert calls["ar"] == 1
                    if rank in (0, 1):
                        sr = R(ep_rank=rank, ep_size=2, group=sub, **rkw)
                        assert not sr._planned_counts_match_group()
                        assert sr.uses_stage_group and sr.gather_counts(lt) == cbr[:2]
                assert cl.planned_moe_rank_counts() is None
                calls["ar"] = 0
                assert rb.gather_counts(lt) == cbr and calls["ar"] == 1
    finally:
        ct._stage_gloo_group = prev
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
