"""Hy4-flash engram UVA host-table lookup, R9 row-sharding, and async prefetch tests."""

import contextlib
import importlib.util
import unittest
from dataclasses import replace
from unittest import mock

import torch
from rtp_llm.models_py.modules.hy4flash import _engram_uva
from rtp_llm.models_py.modules.hy4flash import engram as eng_mod
from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as th

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = importlib.util.find_spec("triton") is not None
_SKIP = unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
_BF, _F32, _I16, _I32 = torch.bfloat16, torch.float32, torch.int16, torch.int32
_I64, _U8 = torch.int64, torch.uint8


def _eq(tc, *pairs):
    for a, b in pairs:
        tc.assertTrue(torch.equal(a, b))


def _close(a, b, tol=1e-2):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _bf(*sh, s=0.5, dev="cuda:0"):
    return (torch.randn(*sh, device=dev) * s).to(_BF)


def _qtbl(table):
    mx, tf = torch.finfo(torch.float8_e4m3fn).max, table.float()
    s = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / mx
    return (tf / s).clamp(-mx, mx).to(torch.float8_e4m3fn), s.squeeze(-1).contiguous()


def _reg(rows, hd, dev, *, lo=0, hi=None, seed=0):
    torch.manual_seed(seed)
    q, s = _qtbl(torch.randn(rows, hd, dtype=_F32) * 0.5)
    hi = rows if hi is None else hi
    wq = q[lo:hi].contiguous() if (lo or hi != rows) else q
    ws = s[lo:hi].contiguous() if (lo or hi != rows) else s
    wv, wf = _engram_uva.register_host_tensor(wq.view(_U8), dev, "|u1")
    sv, sf = _engram_uva.register_host_tensor(ws, dev, "<f4")
    return q, s, wv, sv, (wf, sf)


def _erows(q, s, ids, hd, lo=0, hi=None):
    fl, hi = ids.reshape(-1), (q.shape[0] if hi is None else hi)
    own = (fl >= lo) & (fl < hi)
    sf = torch.where(own, fl, torch.zeros_like(fl))
    rows = (q[sf].float() * s[sf].unsqueeze(-1)).to(_BF)
    rows = rows.view(*ids.shape, hd).masked_fill(~own.view(*ids.shape, 1), 0.0)
    return torch.where(rows == 0.0, 0.0, rows)


def _bf16_ew(args, dev):
    out = {}
    for k, v in th.make_engram_weights(args, "cpu").items():
        out[k] = (
            [t.to(dev, dtype=_BF) for t in v]
            if type(v) is list
            else v.to(dev, dtype=_BF)
        )
    return out


def _mkl(args, tbl, lkp=None, *, dev="cpu", clone=True, **rep):
    a = replace(args, **rep) if rep else args
    l_t = torch.arange(10, dtype=_I32) if lkp is None else lkp
    t = tbl.clone() if clone else tbl
    return eng_mod.Hy4EngramLayer(a, 1, th.make_engram_weights(args, dev), t, l_t)


def _prod(dev, seed):
    torch.manual_seed(seed)
    hv = {2: [th.DEFAULT_MINI_PRIMES[0], th.DEFAULT_MINI_PRIMES[1]]}
    ak = dict(dim=3072, hc_mult=4, engram_max_ngram=3, engram_n_head_per_ngram=8)
    ak.update(
        engram_n_embed_per_ngram=768, engram_pad_id=2, engram_lookup_table_size=256
    )
    args = th.make_engram_args(engram_head_vocab_sizes=hv, **ak)
    nr = sum(th.DEFAULT_MINI_PRIMES[0] + th.DEFAULT_MINI_PRIMES[1])
    tbl, lkp = (torch.randn(nr, 96) * 0.5).to(_BF), torch.arange(256, dtype=_I32)
    lay = eng_mod.Hy4EngramLayer(args, 1, _bf16_ew(args, dev), tbl.clone(), lkp)
    return args, tbl, lkp, lay


def _srun(tc, args, tbl, st, ng, mk, tp, *, dev="cpu", lkp=None):
    bank, layers, outs = [], {}, {}
    for r in range(tp - 1, -1, -1):
        lr = _mkl(args, tbl, lkp, dev=dev, tp_size=tp, tp_rank=r)
        if r > 0:
            lr.tp_all_reduce = th.banked_reducer(bank)
        else:
            lr.tp_all_reduce = (
                th.replay_reducer(bank) if tp == 2 else th.sum_banked_reducer(bank)
            )
        layers[r], outs[r] = lr, lr(st, ng, mk)
    tc.assertEqual(len(bank), 0)
    return layers, outs


def _cin(args, dev="cpu"):
    torch.manual_seed(5)
    st = torch.randn(1, 3, args.hc_mult, args.dim, device=dev) * 0.5
    ng = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=_I64, device=dev)
    return st, ng, torch.tensor([[True, True, False]], device=dev)


def _tin(b, s, dev):
    ids = torch.randint(0, 64, (b, s), device=dev)
    pos = torch.arange(s, device=dev).view(1, 1, s).expand(3, b, s).contiguous()
    ng = torch.randint(0, 64, (b, s, 3), device=dev)
    return ids, pos, ng, torch.ones((b, s), dtype=torch.bool, device=dev)


def _rtr(tr, ids, pos, ng, mk, cache=None):
    kw = {} if cache is None else dict(cache=cache)
    return tr(input_ids=ids, position_ids=pos, ngram_tokens=ng, engram_mask=mk, **kw)


def _spy(obj, name, fn):
    orig = obj.__getattribute__(name)

    def _w(*a, **kw):
        fn(a, kw)
        return orig(*a, **kw)

    return mock.patch.object(obj, name, side_effect=_w)


def _cstream(dev):
    return torch.cuda.current_stream(dev).cuda_stream


class EngramCpuShardAndViewTest(unittest.TestCase):
    def test_uva_interface_shard_range_guards_and_tp_equivalence(self):
        eq, sr, B = self.assertEqual, eng_mod.shard_range, [0, 3, 8, 15, 26]
        ci = _engram_uva._UvaArrayInterface(torch.zeros(4, 96), 0x1000, "<f4", 4)
        d = ci.__cuda_array_interface__
        eq((d["shape"], d["typestr"], d["strides"]), ((4, 96), "<f4", (384, 4)))
        eq((d["data"], d["version"]), ((0x1000, False), 3))
        eq(
            (sr(26, B, 0, 1), sr(26, B, 0, 2), sr(26, B, 1, 2)),
            ((0, 26), (0, 8), (8, 26)),
        )
        eq([sr(26, B, r, 3) for r in range(3)], [(0, 8), (8, 17), (17, 26)])
        with self.assertRaisesRegex(ValueError, "HY4_ENGRAM_SHARD_BOUNDS"):
            sr(26, [0, 3, 8, 15, 25], 0, 2)

        torch.manual_seed(4)
        args, tbl = th.make_engram_args(), (torch.rand(26, 4) + 0.5).to(_BF)
        l1 = _mkl(args, tbl, tp_size=2, tp_rank=1)
        l0, full = _mkl(args, tbl, tp_size=2, tp_rank=0), _mkl(args, tbl)
        eq((l1.row_start, l1.row_end, l1.rows_local), (8, 26, 18))
        _eq(self, (l1.table_q, full.table_q[8:26]), (l0.table_q, full.table_q[:8]))
        _eq(self, (l1.table_s, full.table_s[8:26]))
        a_bf = th.make_engram_args(engram_fp8_embedding=False)
        self.assertIs(_mkl(a_bf, tbl, clone=False).table, tbl)
        for tag, kw in (
            ("HY4_ENGRAM_SHARD_DP", dict(tp_size=2, dp_size=2)),
            ("HY4_ENGRAM_SHARD_RANK", dict(tp_size=2, tp_rank=2)),
        ):
            with self.assertRaisesRegex(ValueError, tag):
                _mkl(args, tbl, **kw)

        st, ng, mk = _cin(args)
        hooked = _mkl(args, tbl)

        def _no_red(_):
            raise AssertionError("tp1")

        hooked.tp_all_reduce = _no_red
        _eq(self, (hooked(st, ng, mk).view(_I16), full(st, ng, mk).view(_I16)))
        for fp8, tp in ((True, 2), (True, 3), (False, 2)):
            a_c = th.make_engram_args(engram_fp8_embedding=fp8)
            _, outs = _srun(self, a_c, tbl, st, ng, mk, tp)
            _eq(self, (outs[0], _mkl(a_c, tbl)(st, ng, mk)))
            self.assertTrue(torch.all(outs[0][:, 2] == 0))

        a_e = th.make_engram_args(
            engram_n_head_per_ngram=1,
            engram_n_embed_per_ngram=4,
            engram_head_vocab_sizes={2: [[1, 1]]},
        )
        t2, (se, ne, me) = (torch.rand(2, 4) + 0.5).to(_BF), _cin(a_e)
        ls_e, oe = _srun(self, a_e, t2, se, ne, me, 4)
        eq((ls_e[0].rows_local, ls_e[2].rows_local), (0, 0))
        _eq(self, (oe[0], _mkl(a_e, t2)(se, ne, me)))


@_SKIP
class EngramUvaKernelAndLayerTest(unittest.TestCase):
    def test_lookup_host_rows_guards_negzero_and_cuda_graph(self):
        dev, lkp = torch.device("cuda:0"), _engram_uva.lookup_host_rows
        for lo, hi, seed in ((0, None, 0), (1000, 3000, 2)):
            q, s, wv, sv, fins = _reg(4096, 96, dev, lo=lo, hi=hi, seed=seed)
            try:
                ids = torch.randint(0, 4096, (33, 16), dtype=_I64, device=dev)
                if hi is not None:
                    ids[0, :4] = torch.tensor([lo - 1, lo, hi - 1, hi], device=dev)
                kw = {} if hi is None else dict(row_lo=lo, row_hi=hi)
                out = lkp(wv, sv, ids, 4, 96, **kw)
                _eq(self, (out.cpu(), _erows(q, s, ids.cpu(), 96, lo, hi)))
                if hi is not None:
                    self.assertTrue(
                        torch.all(out[0, 0] == 0) and torch.all(out[0, 3] == 0)
                    )
            finally:
                for fn in fins:
                    fn()

        q, s, wv, sv, fins = _reg(64, 96, dev)
        try:
            q[0, 0] = -0.0
            ids = torch.randint(0, 64, (4, 4), dtype=_I64, device=dev)
            ids[0, 0] = 0
            d_o = lkp(wv, sv, ids, 4, 96)
            e_o = lkp(wv, sv, ids, 4, 96, row_lo=0, row_hi=64)
            _eq(self, (d_o.view(_I16), e_o.view(_I16)))
            self.assertEqual(d_o.view(_I16)[0, 0, 0].item(), 0)
            inv = torch.full((4, 4), -1, dtype=_I64, device=dev)
            inv[0, 0] = 12345
            self.assertTrue(torch.all(lkp(wv, sv, inv, 4, 96) == 0))
            z0 = torch.zeros((0, 4), dtype=_I64, device=dev)
            self.assertEqual(tuple(lkp(wv, sv, z0, 4, 96).shape), (0, 4, 96))
            for lo, hi in ((0, 65), (40, 10)):
                with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_WINDOW"):
                    lkp(wv, sv, ids, 4, 96, row_lo=lo, row_hi=hi)
        finally:
            for fn in fins:
                fn()

        with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_HOST_ONLY"):
            _engram_uva.register_host_tensor(torch.zeros(4, 96, device=dev), dev, "|u1")
        with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_CONTIGUOUS"):
            _engram_uva.register_host_tensor(torch.zeros(4, 96)[:, ::2], dev, "<f4")

        nsms = torch.cuda.get_device_properties(dev).multi_processor_count
        q, s, wv, sv, fins = _reg(2048, 96, dev, lo=512, hi=1536)
        try:
            ib = torch.zeros((5, 16), dtype=_I64, device=dev)

            def _cg_lkp():
                return lkp(wv, sv, ib, nsms, 96, row_lo=512, row_hi=1536)

            gr, cap = th.capture_cuda_graph(_cg_lkp)
            ib.copy_(torch.randint(0, 2048, (5, 16), dtype=_I64, device=dev))
            ib[0, 0], ib[0, 1] = 511, 1536
            gr.replay()
            torch.cuda.synchronize()
            _eq(self, (cap.cpu(), _erows(q, s, ib.cpu(), 96, 512, 1536)))
        finally:
            for fn in fins:
                fn()

    @torch.inference_mode()
    def test_layer_uva_tp2_late_init_prod_zero_native_and_cg(self):
        dev, eq = torch.device("cuda:0"), self.assertEqual
        torch.manual_seed(4)
        args = th.make_engram_args()
        tbl, lkp = (torch.rand(26, 4) + 0.5).to(_BF), torch.arange(10, dtype=_I32)
        cpu_l, gpu_l = _mkl(args, tbl, lkp), _mkl(args, tbl, lkp, dev=dev)
        sc, nc, mc = _cin(args)
        sg, ng, mg = sc.to(dev), nc.to(dev), mc.to(dev)
        oc, og = cpu_l(sc, nc, mc), gpu_l(sg, ng, mg)
        _close(og.cpu(), oc)
        self.assertTrue(gpu_l._cuda_state is not None and gpu_l.table is None)

        late = _mkl(args, tbl, lkp)
        z_g = torch.zeros(1, 2, 4, dtype=_I64, device=dev)
        p_cap = mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        )
        with p_cap, self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_LATE_INIT"):
            late._lookup(z_g, out_device=dev)
        p_no = mock.patch.object(
            _engram_uva, "lookup_host_rows", side_effect=AssertionError("no")
        )
        with p_no:
            o_cpu = late._lookup(torch.zeros(1, 2, 4, dtype=_I64))
        eq((tuple(o_cpu.shape), o_cpu.dtype), ((1, 2, 4, 4), _BF))

        ls, outs = _srun(self, args, tbl, sg, ng, mg, 2, dev=dev, lkp=lkp)
        _eq(self, (outs[0].cpu(), og.cpu()))
        eq(
            (ls[0]._cuda_state.weight.shape[0], ls[1]._cuda_state.weight.shape[0]),
            (8, 18),
        )

        a_e = th.make_engram_args(
            engram_n_head_per_ngram=1,
            engram_n_embed_per_ngram=4,
            engram_head_vocab_sizes={2: [[1, 1]]},
        )
        t_e = (torch.rand(2, 4) + 0.5).to(_BF)
        le = _mkl(a_e, t_e, lkp, dev=dev, tp_size=4, tp_rank=0)
        le.tp_all_reduce = lambda t: t
        st2 = torch.randn(1, 2, a_e.hc_mult, a_e.dim, device=dev) * 0.5
        ng2 = torch.tensor([[[1, 3, 4], [2, 5, 6]]], dtype=_I64, device=dev)
        oe = le(st2, ng2, torch.ones(1, 2, dtype=torch.bool, device=dev))
        self.assertTrue(le.rows_local == 0 and le._cuda_state.weight is None)
        self.assertTrue(torch.isfinite(oe).all())

        pa, pt, pl, p_gpu = _prod(dev, seed=11)
        p_cpu = eng_mod.Hy4EngramLayer(pa, 1, _bf16_ew(pa, "cpu"), pt.clone(), pl)
        s_c, n_c = _bf(1, 6, 4, 3072, dev="cpu"), torch.randint(
            0, 260, (1, 6, 3), dtype=_I64
        )
        m_c = torch.tensor([[True, False, True, True, False, True]])
        s_g, n_g, m_g = s_c.to(dev), n_c.to(dev), m_c.to(dev)
        got = p_gpu(s_g, n_g, m_g)
        _close(got.cpu(), p_cpu(s_c, n_c, m_c))
        self.assertTrue(torch.all(got[:, 1] == 0) and torch.all(got[:, 4] == 0))
        acts = [torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as pr:
            _ = p_gpu(s_g, n_g, m_g)
        torch.cuda.synchronize()
        eq([ev.key for ev in pr.key_averages() if "at::native" in ev.key], [])
        gr, op = th.capture_cuda_graph(lambda: p_gpu(s_g, n_g, m_g))
        s2, n2 = _bf(1, 6, 4, 3072, dev="cpu"), torch.randint(
            0, 260, (1, 6, 3), dtype=_I64
        )
        m2 = torch.tensor([[False, True, False, True, True, False]])
        s_g.copy_(s2.to(dev))
        n_g.copy_(n2.to(dev))
        m_g.copy_(m2.to(dev))
        gr.replay()
        torch.cuda.synchronize()
        _close(op.cpu(), p_cpu(s2, n2, m2))


class _StaticCache(th.OracleKVCache):
    def __init__(self, lens):
        super().__init__()
        self._lens = lens

    def kv_lens(self, _l):
        return self._lens

    def update(self, _l, kl, kr):
        return kl, kr

    def update_indexer(self, _l, tk):
        return tk


@_SKIP
class TestHy4EngramAsyncPrefetch(unittest.TestCase):
    def _fix(self, nl=6, lids=(0, 1, 4, 5), tp=1, tr=0, la=1, mc=None, seed=123, **kw):
        torch.manual_seed(seed)
        dev, po = torch.device("cuda:0"), [[8291, 8293], [8297, 8311]]
        ak = dict(dim=64, n_layers=nl, vocab_size=64, heads=4, swa_heads=4)
        ak.update(q_lora_rank=16, kv_lora_rank=16, qk_nope=8, qk_rope=8, v_head=8)
        ak.update(sliding_window=64, mrope_section=[2, 1, 1], dense_inter_dim=32)
        ak.update(hc_mult=4, layer_types=["sliding_attention"] * nl)
        ak.update(mlp_layer_types=["dense"] * nl, engram_layer_ids=list(lids))
        ak.update(engram_n_head_per_ngram=2, engram_n_embed_per_ngram=16)
        ak.update(engram_lookup_table_size=64, engram_seed=7)
        ak.update(engram_head_vocab_sizes={i + 1: po for i in lids})
        ak.update(engram_prefetch_lookahead=la, engram_prefetch_max_ctas=mc)
        args = th.make_engram_args(**ak, **kw)
        mw = th.make_bf16_model_weights(args, device=str(dev))
        lkp, ea, els = (
            torch.arange(64, dtype=_I32),
            replace(args, tp_size=tp, tp_rank=tr),
            {},
        )
        for lid in lids:
            torch.manual_seed(seed + 500 + lid)
            tbl = (torch.randn(sum(ea.engram_head_vocab_flat(lid)), 8) * 0.5).to(_BF)
            els[lid] = eng_mod.Hy4EngramLayer(
                ea, lid, _bf16_ew(ea, dev), tbl, lkp.clone()
            )
        tr_m = Hy4Transformer(args, mw.global_weights, mw.weights, engram_layers=els)
        return args, tr_m, dev

    def test_grid_stride_and_token_dedup_mixed_scale_parity(self):
        dev = torch.device("cuda:0")
        torch.manual_seed(404)
        nh, hd = 16, 96
        primes = [((33000 // nh) | 1) + 2 * i for i in range(nh)]
        offs = [0]
        for p in primes[:-1]:
            offs.append(offs[-1] + p)
        tot = sum(primes)
        c_sc = torch.cat([torch.full((32,), v) for v in (24.0, 1.0, 0.05)])
        q, s = _qtbl((torch.randn(tot, hd) * c_sc[None]).to(_BF))
        wv, wf = _engram_uva.register_host_tensor(q.view(_U8), dev, "|u1")
        sv, sf = _engram_uva.register_host_tensor(s, dev, "<f4")
        try:
            lkp = torch.arange(128, dtype=_I32, device=dev)
            mults = torch.arange(1, 6, 2, dtype=_I64, device=dev)
            mods = torch.tensor(primes, dtype=_I64, device=dev)
            offt = torch.tensor(offs, dtype=_I64, device=dev)
            pad_c = torch.tensor([2], dtype=_I32, device=dev)
            hn = (torch.randn(nh, hd, device=dev) * c_sc.to(dev)).to(_BF)
            bkw = dict(
                max_ngram=3, n_head_per_ngram=8, head_dim=hd, eps=1e-5, out_dtype=_BF
            )
            cases = (
                (True, 0, 0, tot, 1),
                (True, 513, tot // 3, (2 * tot) // 3, 32),
                (False, 513, 0, tot, 1),
                (True, 192, 0, tot, 8),
            )
            for an, t, lo, hi, cap in cases:
                toks = torch.randint(-5, 140, (t, 3), dtype=_I64, device=dev)
                base = (toks, lkp, mults, mods, offt, pad_c, wv, sv, hn)
                kw = dict(row_lo=lo, row_hi=hi, apply_norm=an, **bkw)
                ref = _engram_uva.lookup_hash_and_norm(*base, max_ctas=None, **kw)
                got = _engram_uva.lookup_hash_and_norm(*base, max_ctas=cap, **kw)
                if an and t > 0 and cap < t * nh:
                    _close(got, ref)
                else:
                    _eq(self, (got, ref))
        finally:
            wf()
            sf()

    @torch.inference_mode()
    def test_async_prefetch_overlap_edges_cg_tp_cp_and_alignment(self):
        args, tr, dev = self._fix(la=0)
        ids, pos, ng, _ = _tin(3, 9, dev)
        mk = (torch.arange(27, device=dev).view(3, 9) % 4) != 0
        ref = _rtr(tr, ids, pos, ng, mk)
        torch.cuda.synchronize()
        for la, cap in ((2, 3), (10, 32)):
            tr.engram_prefetch_lookahead, tr.engram_prefetch_max_ctas = la, cap
            _eq(self, (_rtr(tr, ids, pos, ng, mk), ref))

        tr.engram_prefetch_lookahead, tr.engram_prefetch_max_ctas = 1, None
        ast, ms = tr._ensure_engram_async_state(dev), torch.cuda.current_stream(dev)
        obs = []
        with contextlib.ExitStack() as stk:
            for lid in tr._engram_indices:
                eg = tr.blocks[lid].engram

                def _rp(_a, _k, _l=lid):
                    obs.append(("p", _l, _cstream(dev)))

                def _rc(_a, kw, _l=lid):
                    ok = "prefetched" in kw and kw["prefetched"] is not None
                    obs.append(("c", _l, _cstream(dev), ok))

                stk.enter_context(_spy(eg, "prefetch_lookup", _rp))
                stk.enter_context(_spy(eg, "forward", _rc))
            _eq(self, (_rtr(tr, ids, pos, ng, mk), ref))
        pe, ce = [e for e in obs if e[0] == "p"], [e for e in obs if e[0] == "c"]
        self.assertEqual([e[1] for e in pe], [0, 1, 4, 5])
        self.assertTrue(all(e[2] == ast.stream.cuda_stream for e in pe))
        self.assertTrue(all(e[2] == ms.cuda_stream and e[3] for e in ce))
        pp = {e[1]: i for i, e in enumerate(obs) if e[0] == "p"}
        cp_ = {e[1]: i for i, e in enumerate(obs) if e[0] == "c"}
        self.assertTrue(all(pp[i] < cp_[i] for i in (0, 1, 4, 5)))

        ng_nc = ng.transpose(0, 1).contiguous().transpose(0, 1)
        _eq(self, (_rtr(tr, ids, pos, ng_nc, mk), ref))
        en_t = torch.empty((1, 0, 3), dtype=_I64, device=dev)
        p0_out = tr.blocks[0].engram.prefetch_lookup(
            dev, en_t, _BF, use_fused_norm=True
        )
        self.assertEqual(p0_out[1].shape[0], 0)
        self.assertEqual(tuple(_rtr(tr, ids, pos, None, None).shape), (3, 9, args.dim))
        p_err = mock.patch.object(
            tr.blocks[3], "_forward_step", side_effect=RuntimeError("boom")
        )
        with p_err, self.assertRaisesRegex(RuntimeError, "boom"):
            _rtr(tr, ids, pos, ng, mk)
        _eq(self, (_rtr(tr, ids, pos, ng, mk), ref))

        _, tr_g, _ = self._fix(nl=6, lids=(1, 4), la=1, seed=207)
        ast_g, seen = tr_g._ensure_engram_async_state(dev), []
        ig, pg, n_g, mg = _tin(2, 6, dev)
        c = _StaticCache(torch.full((2,), 6, dtype=_I64, device=dev))
        _rtr(tr_g, ig, pg, n_g, mg, c)

        def _rec(_a, _k):
            seen.append(_cstream(dev))

        p1 = _spy(tr_g.blocks[1].engram, "prefetch_lookup", _rec)
        p2 = _spy(tr_g.blocks[4].engram, "prefetch_lookup", _rec)
        with p1, p2:
            gr, og = th.capture_cuda_graph(lambda: _rtr(tr_g, ig, pg, n_g, mg, c))
        tr_g.engram_prefetch_lookahead = 0
        ig.copy_(torch.randint(0, 64, (2, 6), device=dev))
        n_g.copy_(torch.randint(0, 64, (2, 6, 3), device=dev))
        gr.replay()
        torch.cuda.synchronize()
        _eq(self, (og, _rtr(tr_g, ig, pg, n_g, mg, c)))
        self.assertEqual(seen, [ast_g.stream.cuda_stream] * 2)

        _, tr_r, _ = self._fix(nl=4, lids=(1, 3), tp=1, tr=0, la=0, seed=309)
        _, tr_0, _ = self._fix(nl=4, lids=(1, 3), tp=2, tr=0, la=1, seed=309)
        _, tr_1, _ = self._fix(nl=4, lids=(1, 3), tp=2, tr=1, la=1, seed=309)
        it, pt, nt, mt = _tin(2, 7, dev)
        coll, bank = [], {1: [], 3: []}
        for lid in (1, 3):
            tr_1.blocks[lid].engram.tp_all_reduce = th.banked_reducer(bank[lid])
            rf = th.replay_reducer(bank[lid])

            def _r0(t, _f=rf):
                coll.append(_cstream(dev))
                return _f(t)

            tr_0.blocks[lid].engram.tp_all_reduce = _r0
        ref_tp = _rtr(tr_r, it, pt, nt, mt)
        _ = _rtr(tr_1, it, pt, nt, mt)
        got_tp = _rtr(tr_0, it, pt, nt, mt)
        torch.cuda.synchronize()
        _eq(self, (got_tp, ref_tp))
        self.assertEqual((bank, coll), ({1: [], 3: []}, [ms.cuda_stream] * 2))

        _, tr_cp, _ = self._fix(
            nl=4, lids=(1, 3), la=0, seed=411, cp_enabled=True, cp_size=2
        )
        ci, cp2, cng, cmk = _tin(1, 11, dev)
        cmk[0, ::3] = False
        r_cp = _rtr(tr_cp, ci, cp2, cng, cmk)
        tr_cp.engram_prefetch_lookahead = 1
        _eq(self, (_rtr(tr_cp, ci, cp2, cng, cmk), r_cp))

        a42, tr42, _ = self._fix(nl=42, lids=(1, 11, 21, 31), la=6, mc=8, seed=909)
        idx_l = {0} | set(range(1, 42, 4))
        for lid, blk in enumerate(tr42.blocks):
            lt = "indexed_attention" if lid in idx_l else "sliding_attention"
            blk.attn.layer_type = lt
        ng42 = torch.randint(0, 64, (2, 4, 3), device=dev)
        mk42 = torch.ones((2, 4), dtype=torch.bool, device=dev)
        eq = self.assertEqual
        pf_fn = tr42._plan_engram_prefetch
        pre, tmap, pf_ng = pf_fn(dev, _BF, a42.dim, ng42, mk42, lookahead=6)
        self.assertTrue(pf_ng is not None and [lid for lid, _ in pre] == [1])
        got_t = sorted((t, vs[0][0]) for t, vs in tmap.items())
        eq(got_t, [(5, 11), (13, 21), (25, 31)])
        eq(tr42._resolve_engram_trigger(11, 0), -1)
        eq(tr42._resolve_engram_trigger(11, 10), 0)
        tr42.blocks[0].attn.layer_type = "sliding_attention"
        eq(tr42._resolve_engram_trigger(11, 10), 1)


if __name__ == "__main__":
    unittest.main()
