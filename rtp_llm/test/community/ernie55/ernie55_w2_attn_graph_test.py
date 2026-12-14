"""ERNIE-5.5 CUDA-Graph decode/MTP, ``is_s_padded``, DP+EP, and 66K chunked tests."""

from __future__ import annotations

import contextlib
import copy
import math
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.model_desc.ernie55 import dspark_model as dm
from rtp_llm.models_py.modules.ernie55 import paged_pools as pp
from rtp_llm.models_py.modules.ernie55.hc_kernels import hc_aux_ops as hao
from rtp_llm.models_py.modules.ernie55.hc_kernels import mhc_triton as mt
from rtp_llm.models_py.modules.ernie55.prefill import forward as pf
from rtp_llm.models_py.modules.ernie55.sparse_attn import d_fp8_sparse_decode as fd
from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_scoring as dis
from rtp_llm.models_py.modules.ernie55.sparse_attn import h_kv_kernels as hkv
from rtp_llm.models_py.modules.ernie55.sparse_attn import step_meta as sm
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55Transformer
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf

_BF, _F32, _I32, _I64 = torch.bfloat16, torch.float32, torch.int32, torch.int64
_t32 = lambda v, d=None: torch.tensor(v, dtype=_I32, device=d)
_ulp = lambda a, b: int((sf.bf16_ordered_int(a) - sf.bf16_ordered_int(b)).abs().max())


def _bmi(*a, **kw):
    return sf.build_model_inputs(*a, auto_proxy_large_batch=True, **kw)


@contextlib.contextmanager
def _patches(obj, *specs, create=False):
    mk = {"r": "return_value", "s": "side_effect", "n": "new"}
    with contextlib.ExitStack() as st:
        for k, m, v in specs:
            st.enter_context(mock.patch.object(obj, k, create=create, **{mk[m]: v}))
        yield


def _cap_graph(dev, fn):
    s, cur = torch.cuda.Stream(device=dev), torch.cuda.current_stream(dev)
    s.wait_stream(cur)
    with torch.cuda.stream(s):
        fn(), fn()
    cur.wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        cap = fn()
    torch.cuda.synchronize(dev)
    return g, cap


def _copy_bts(sbts, reqs, lv, mb, dev):
    B = next(iter(sbts.values())).shape[0]
    for tag, dst in sbts.items():
        bt = torch.zeros(B, mb, dtype=_I32)
        for b in range(lv):
            row = reqs[b].tables[tag]
            bt[b, : len(row)] = _t32(row)
        dst.copy_(bt.to(dev))


def _clone_state(m_dst, c_src, r_src):
    c_dst = m_dst.kv_cache = c_src.clone_deep()
    r_dst = [fk.FakeRequest(c_dst) for _ in r_src]
    for d, s in zip(r_dst, r_src):
        d.tables = copy.deepcopy(s.tables)
    return c_dst, r_dst


def _mk_cg(cache, B, ql, mb, dev, *, is_p, is_tv, pl0=0, hw=0):
    z = lambda sh, dt=_I32: torch.zeros(sh, dtype=dt, device=dev)
    ids, sp1 = z(B * ql), torch.ones(B, dtype=_I32, device=dev)
    il = torch.full((B,), ql, dtype=_I32, device=dev)
    pl = torch.full((B,), pl0, dtype=_I32, device=dev)
    bts, bm, use_p = {t: z((B, mb)) for t in cache.group_tags}, {}, bool(is_p or is_tv)
    for tag in cache.group_tags:
        a = PyAttentionInputs()
        a.is_prefill, a.is_target_verify = bool(is_p), bool(is_tv)
        a.input_lengths = torch.full((B,), ql, dtype=_I32)
        a.kv_cache_kernel_block_id_device = bts[tag]
        if use_p:
            a.prefix_lengths = torch.full((B,), pl0, dtype=_I32)
            pkw = dict(input_lengths_device=il, prefix_lengths_device=pl)
            a = sf.PyAttentionInputsDeviceProxy(a, **pkw)
        else:
            a.sequence_lengths = torch.zeros(B, dtype=_I32)
            a.sequence_lengths_plus_1_device = sp1
        bm[tag] = a
    hid = z((B * ql, hw), _BF) if hw > 0 else None
    inp = (NS if use_p else PyModelInputs)(input_ids=ids, attention_inputs=bm)
    if use_p and hid is not None:
        inp.input_hiddens = hid
    return inp, ids, sp1, il, pl, bts, hid


class Ernie55AttnGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.dev = torch.device("cuda")
        Ernie55Model._mtp_hidden_requested = False
        ta, tmw, ma, mmw = sf.build_full_model_weights(cls.dev)
        cls.t_args, cls.t_mw, cls.m_args, cls.m_mw = ta, tmw, ma, mmw
        cls.eager_target = Ernie55Transformer(ta, tmw)

    def _eager_forward(self, ids, *, positions=None, cu_seqlens=None, aux_buf=None):
        m, t, d = self.eager_target, ids.shape[0], ids.device
        pos = torch.arange(t, device=d) if positions is None else positions
        cu = torch.tensor([0, t], device=d, dtype=_I64)
        if cu_seqlens is not None:
            cu = cu_seqlens
        h = m.embed_streams_forward(ids)
        for lid, layer in enumerate(m.layers):
            fn = lambda normed, x_prequant=None, _a=layer.attn: _a(normed, pos, cu)
            h = layer.forward_with_attn(h, fn)
            if aux_buf is not None:
                m.capture_aux_hidden(lid, h, aux_buf)
        return m.head_hidden_forward(h)

    def setUp(self):
        Ernie55Model._mtp_hidden_requested = False

    tearDown = setUp

    def _ids(self, n, seed):
        g, v = torch.Generator(device="cpu").manual_seed(seed), self.t_args.vocab_size
        return torch.randint(0, v, (n,), generator=g, dtype=_I64).to(self.dev)

    def _mk_fused(self, *, draft=False, nb=32, mgbs=8, fp8=False, spec=False, aux=None):
        args, mw = (self.m_args, self.m_mw) if draft else (self.t_args, self.t_mw)
        cfg = sf.model_config_from_args(args)
        if aux is not None:
            cfg.capture_aux_hidden_layer_ids = list(aux)
        cls = Ernie55MtpModel if draft else Ernie55Model
        m = cls(cfg, None, mw, None, max_generate_batch_size=mgbs)
        tags = [fk.D_TAGS] if draft else [fk.H_TAGS, fk.D_TAGS]
        ckw = dict(stride_pad=0, gen_num_per_cycle=4)
        ckw["d_kv_entry_bytes"] = 656 if fp8 else None
        c = fk.FakeKVCache(tags, 2, nb, self.dev, args, **ckw)
        m.initialize(NS(kv_cache=c, is_speculative=bool(spec or draft)))
        self.assertTrue(bool(m.transformer.use_fused))
        return m, c

    def _blk0_clean(self, cache):
        self.assertTrue(all(bool((p[0] == 0xFF).all()) for p in cache.pools.values()))

    def test_01_is_s_padded_vs_unallocated_fail_loud(self):
        m, c, d = *self._mk_fused(nb=8), self.dev
        dum = fk.FakeRequest(c)
        for tag in c.group_tags:
            dum.tables[tag] = [0, 0]
        ip, id_ = self._ids(16, 601), self._ids(1, 602)
        with torch.inference_mode():
            for ic, ls, p, nr in ((ip, [16], True, 16), (id_, [1], False, 1)):
                pos = [0] if p else [127]
                kw = dict(is_prefill=p, is_s_padded=True, device=d)
                out = m.forward(_bmi([dum], ic, ls, pos, **kw)).hidden_states
                self.assertEqual(tuple(out.shape), (nr, self.t_args.dim))
                self.assertTrue(bool(torch.isfinite(out).all()))
                kw["is_s_padded"] = False
                with self.assertRaisesRegex(RuntimeError, pp.UNALLOCATED_TAG):
                    m.forward(_bmi([dum], ic, ls, [0] if p else [5], **kw))
            self._blk0_clean(c)

    def _run_cg_suite(self, *, ql, is_tv, fp8=False, aux=None):
        Ernie55Model._mtp_hidden_requested = False
        B, mb, d = 4, 4, self.dev
        m_cg, c_cg = self._mk_fused(nb=40, fp8=fp8, spec=bool(aux), aux=aux)
        m_ge, _ = self._mk_fused(nb=40, fp8=fp8, spec=bool(aux), aux=aux)
        lens = [125, 60, 253, 15] if ql == 1 else [123, 50, 250, 20]
        seqs = [self._ids(max(lens) + 6 * ql + 4, 700 + b * 17 + ql) for b in range(B)]
        with torch.inference_mode():
            orcs = [self._eager_forward(s) for s in seqs]
            r_cg = [fk.FakeRequest(c_cg) for _ in range(B)]
            for b in range(B):
                r_cg[b].ensure(lens[b])
            pf_ids = torch.cat([seqs[b][: lens[b]] for b in range(B)])
            m_cg.forward(_bmi(r_cg, pf_ids, lens, [0] * B, is_prefill=True, device=d))
            if aux is not None:
                nt, wd = sum(lens), len(aux) * self.t_args.dim
                ap = m_cg.get_mtp_target_hidden_states(nt)
                self.assertEqual(tuple(ap.shape), (nt, wd))
                self.assertTrue(bool(torch.isfinite(ap).all()))
                oa = torch.empty((nt, wd), dtype=_BF, device=d)
                self.eager_target.set_aux_hidden_capture_layer_ids(tuple(aux))
                try:
                    ps = torch.cat([torch.arange(l, device=d) for l in lens])
                    cu = torch.tensor([0] + lens, dtype=_I64, device=d).cumsum(0)
                    self._eager_forward(pf_ids, positions=ps, cu_seqlens=cu, aux_buf=oa)
                finally:
                    self.eager_target.set_aux_hidden_capture_layer_ids(())
                self.assertGreater(sf.cosine_sim(ap, oa), 0.999)
            c_ge, r_ge = _clone_state(m_ge, c_cg, r_cg)
            kw = dict(is_p=is_tv, is_tv=is_tv)
            cg_i, s_id, s_p1, _, s_pl, s_bt, _ = _mk_cg(c_cg, B, ql, mb, d, **kw)
            ge_i, e_id, e_p1, _, e_pl, e_bt, _ = _mk_cg(c_ge, B, ql, mb, d, **kw)
            f_cg = m_cg.prepare_fmha_impl(cg_i, is_cuda_graph=True)
            self.assertTrue(f_cg.support_cuda_graph())
            f_ge = m_ge.prepare_fmha_impl(ge_i, is_cuda_graph=True)
            pptr = f_cg.meta.positions_i32.data_ptr()
            bptrs = {t: bt.data_ptr() for t, bt in f_cg.meta.block_tables.items()}
            g, cap = _cap_graph(d, lambda: m_cg.forward(cg_i, fmha_impl=f_cg))
            cp = list(lens)
            for st in range(6):
                cbs = 4 if st < 4 else 2
                toks = torch.zeros(B * ql, dtype=_I32, device=d)
                for b in range(cbs):
                    toks[b * ql : (b + 1) * ql] = seqs[b][cp[b] : cp[b] + ql].to(_I32)
                    for r in (r_cg[b], r_ge[b]):
                        if is_tv:
                            sf.ensure_spec_verify(r, cp[b], ql)
                        else:
                            r.ensure(cp[b] + ql)
                s_id.copy_(toks)
                e_id.copy_(toks)
                pv = 0 if is_tv else 1
                v = _t32([cp[b] + pv if b < cbs else pv for b in range(B)], d)
                for dst in (s_pl, e_pl) if is_tv else (s_p1, e_p1):
                    dst.copy_(v)
                _copy_bts(s_bt, r_cg, cbs, mb, d)
                _copy_bts(e_bt, r_ge, cbs, mb, d)
                f_cg.prepare_cuda_graph(cg_i.attention_inputs)
                self.assertEqual(f_cg.meta.positions_i32.data_ptr(), pptr)
                gp = {t: f_cg.meta.block_tables[t].data_ptr() for t in bptrs}
                self.assertEqual(gp, bptrs)
                g.replay()
                rh = cap.hidden_states.clone()
                f_ge.prepare_cuda_graph(ge_i.attention_inputs)
                eh = m_ge.forward(ge_i, fmha_impl=f_ge).hidden_states
                nr = cbs * ql
                df = float((rh[:nr].float() - eh[:nr].float()).abs().max())
                self.assertEqual(df, 0.0)
                if aux is not None:
                    ma = m_cg.get_mtp_target_hidden_states(nr).clone()
                    mb_h = m_ge.get_mtp_target_hidden_states(nr).clone()
                    self.assertTrue(torch.equal(ma, mb_h))
                orc = torch.cat([orcs[b][cp[b] : cp[b] + ql] for b in range(cbs)])
                self.assertGreater(sf.cosine_sim(rh[:nr], orc), 0.995 if fp8 else 0.999)
                for b in range(cbs):
                    cp[b] += ql
                    if is_tv:
                        sf.commit_spec_verify(r_cg[b], cp[b])
                        sf.commit_spec_verify(r_ge[b], cp[b])
            g.reset()

    def test_02_decode_fmha_impl_cudagraph_capture_and_multistep_replay(self):
        for fp8 in (False, True):
            for ql, tv in ((1, False), (3, True)):
                aux = [0, 1] if (not fp8 and not tv) else None
                self._run_cg_suite(ql=ql, is_tv=tv, fp8=fp8, aux=aux)

    def _run_mtp_cg_suite(self, *, fp8=False):
        B, lanes, mb, d = 3, 2, 4, self.dev
        w = self.m_args.hc_mult * self.m_args.dim
        dcg, ccg = self._mk_fused(draft=True, nb=24, fp8=fp8)
        self.assertTrue(dcg.cuda_graph_draft_prefill_uses_request_lanes())
        dref, _ = self._mk_fused(draft=True, nb=24, fp8=fp8)
        lens = [126, 40, 250]
        tot = max(lens) + 12
        toks = [self._ids(tot, 910 + b * 23) for b in range(B)]
        g_hc = torch.Generator(device="cpu").manual_seed(9901)
        hcs = [torch.randn(tot, w, generator=g_hc).to(d, _BF) for _ in range(B)]
        ar32 = lambda a, b: torch.arange(a, b, dtype=_I32, device=d)
        with torch.inference_mode():
            rcg = [fk.FakeRequest(ccg) for _ in range(B)]
            for b in range(B):
                rcg[b].ensure(lens[b])
            p_id = torch.cat([toks[b][: lens[b]] for b in range(B)])
            p_hc = torch.cat([hcs[b][: lens[b]] for b in range(B)])
            p_cp = torch.cat([ar32(1, lens[b] + 1) for b in range(B)])
            kw0 = dict(is_prefill=True, input_hiddens=p_hc, device=d)
            dcg.forward(_bmi(rcg, p_id, lens, [0] * B, combo_position_ids=p_cp, **kw0))
            _, rref = _clone_state(dref, ccg, rcg)
            pl0 = self.m_args.max_seq_len - lanes
            mkw = dict(is_p=True, is_tv=False, pl0=pl0, hw=w)
            ci, s_id, _, s_il, s_pl, s_bt, s_hd = _mk_cg(ccg, B, lanes, mb, d, **mkw)
            fcg = dcg.prepare_fmha_impl(ci, is_cuda_graph=True)
            self.assertTrue(fcg.config.is_draft_prefill)
            g, cap = _cap_graph(d, lambda: dcg.forward(ci, fmha_impl=fcg))
            cp = list(lens)
            for acc in ([2, 1, 2], [1, 1, 1], [2, 2, 2], [1, 2, 0]):
                nr, lv = sum(acc), sum(1 for x in acc if x > 0)
                pi = torch.cat([toks[b][cp[b] : cp[b] + acc[b]] for b in range(lv)])
                ph = torch.cat([hcs[b][cp[b] : cp[b] + acc[b]] for b in range(lv)])
                for b in range(lv):
                    rcg[b].ensure(cp[b] + acc[b])
                    rref[b].ensure(cp[b] + acc[b])
                for dst, src in ((s_id, pi.to(_I32)), (s_hd, ph)):
                    dst.zero_()
                    dst[:nr].copy_(src)
                s_il.copy_(_t32(acc, d))
                s_pl.copy_(_t32([cp[b] if acc[b] > 0 else 0 for b in range(B)], d))
                _copy_bts(s_bt, rcg, lv, mb, d)
                fcg.prepare_cuda_graph(ci.attention_inputs)
                g.replay()
                rp = torch.cat([ar32(cp[b], cp[b] + acc[b]) for b in range(lv)])
                rkw = dict(is_prefill=True, input_hiddens=ph, combo_position_ids=rp)
                ri = _bmi(rref[:lv], pi, acc[:lv], cp[:lv], device=d, **rkw)
                ro = dref.forward(ri)
                c1 = sf.cosine_sim(cap.hidden_states[:nr].clone(), ro.hidden_states)
                cm = cap.mtp_target_hidden_states[:nr].clone()
                c2 = sf.cosine_sim(cm, ro.mtp_target_hidden_states)
                self.assertTrue(c1 > 0.9999 and c2 > 0.9999)
                for b in range(lv):
                    cp[b] += acc[b]
            self._blk0_clean(ccg)

    def test_03_mtp_draft_prefill_cudagraph_and_fp8_speculative_lifecycle(self):
        for fp8 in (False, True):
            self._run_mtp_cg_suite(fp8=fp8)
        d = self.dev
        tgt, tc = self._mk_fused(nb=24, fp8=True, spec=True)
        drf, dc = self._mk_fused(draft=True, nb=24, fp8=True)
        toks, bad = self._ids(140, 1409), self._ids(8, 2409)
        tr, dr = fk.FakeRequest(tc), fk.FakeRequest(dc)

        def _f(m, r, t, il, pl, p=False, tv=False, ih=None):
            if not tv:
                r.ensure(pl + il)
            kw = dict(is_prefill=p, is_target_verify=tv, input_hiddens=ih, device=d)
            return m.forward(_bmi([r], t, [il], [pl], **kw))

        with torch.inference_mode():
            orc = self._eager_forward(toks[:132])
            tp = _f(tgt, tr, toks[:126], 126, 0, p=True)
            self.assertGreater(sf.cosine_sim(tp.hidden_states, orc[:126]), 0.995)
            mh = tp.mtp_target_hidden_states
            dp = _f(drf, dr, toks[1:127], 126, 0, p=True, ih=mh)
            dmh = dp.mtp_target_hidden_states[-1:]
            dpr = _f(drf, dr, toks[127:128], 1, 126, ih=dmh)
            self.assertEqual(tuple(dpr.hidden_states.shape), (1, self.m_args.dim))
            sf.ensure_spec_verify(tr, 126, 4)
            tv = _f(tgt, tr, torch.cat([toks[126:128], bad[:2]]), 4, 126, tv=True)
            sf.commit_spec_verify(tr, 128)
            self.assertGreater(sf.cosine_sim(tv.hidden_states[:2], orc[126:128]), 0.995)
            vmh = tv.mtp_target_hidden_states[:2]
            dpo = _f(drf, dr, toks[127:129], 2, 126, p=True, ih=vmh)
            self.assertEqual(tuple(dpo.hidden_states.shape), (2, self.m_args.dim))
            tdec = _f(tgt, tr, toks[128:129], 1, 128)
            self.assertGreater(sf.cosine_sim(tdec.hidden_states, orc[128:129]), 0.995)
            self._blk0_clean(tc)
            self._blk0_clean(dc)

    def test_04_scope_guard_dp_ep_hooks_and_prewarm_contracts(self):
        t_cfg, d = sf.model_config_from_args(self.t_args), self.dev
        for tp, ep, atp in ((2, 2, 1), (1, 1, 2)):
            bad = NS(tp_size=tp, tp_rank=0, dp_size=1, dp_rank=0, ep_size=ep, ep_rank=0)
            bad.prefill_cp_config, bad.get_attn_tp_size = None, lambda _a=atp: _a
            with self.assertRaisesRegex(ValueError, "ERNIE55_TP_SHARDING_UNSUPPORTED"):
                Ernie55Model(t_cfg, bad, self.t_mw, None, max_generate_batch_size=8)

        m, c = self._mk_fused(nb=12, mgbs=16)
        log = []

        def _beg(lt, *, is_cuda_graph=False, fixed_pad_tokens=None):
            log.append(("begin", int(lt), bool(is_cuda_graph), fixed_pad_tokens))

        m.transformer.begin_dp_ep_step = _beg
        m.transformer.end_dp_ep_step = lambda: log.append(("end",))
        req, ids = fk.FakeRequest(c), self._ids(16, 901)
        req.ensure(16)
        with torch.inference_mode():
            m.forward(_bmi([req], ids[:8], [8], [0], is_prefill=True, device=d))
            dkw = dict(is_prefill=False, is_target_verify=True, device=d)
            di = _bmi([req], ids[8:11], [3], [8], use_device_length_proxy=True, **dkw)
            m.forward(di, fmha_impl=m.prepare_fmha_impl(di, is_cuda_graph=True))
        exp = [("begin", 8, False, None), ("end",), ("begin", 3, True, 48), ("end",)]
        self.assertEqual(log, exp)

        seen, moe = [], m.transformer.layers[1].moe
        ws_fn = lambda _d, mm: seen.append(int(mm))
        with (
            _patches(m.transformer.args, ("ep_size", "n", 8)),
            _patches(moe, ("ensure_decode_workspace", "n", ws_fn)),
        ):
            m.prepare_fmha_impl(di, is_cuda_graph=True)
        self.assertEqual(seen, [16 * 3 * 8])

        sent, saved, calls = object(), dict(fd._SCHED_META_CACHE), []
        fd._SCHED_META_CACHE.clear()
        try:
            mk_f = lambda **kw: (calls.append(kw), (None, None))[1]
            ps = [("is_sm12x", "r", False), ("get_mla_metadata", "r", (sent, None))]
            ps += [("_FLASH_MLA_FP8_AVAILABLE", "n", True)]
            ps += [("flash_mla_with_kvcache", "s", mk_f)]
            with _patches(fd, *ps, create=True):
                fd.prewarm_sched_meta(4, 3, 64, 2176, d)
                self.assertIs(fd._SCHED_META_CACHE[((12, 1, 64), 2176)], sent)
                self.assertEqual(tuple(calls[-1]["q"].shape), (12, 1, 64, 576))
                self.assertEqual(tuple(calls[-1]["indices"].shape), (12, 1, 2176))
        finally:
            fd._SCHED_META_CACHE.clear()
            fd._SCHED_META_CACHE.update(saved)

    def test_05_long_66k_h_kv_gather_grid_and_chunked_d_indexer(self):
        d, nq, nb, B = self.dev, 65536, 512, 2
        mr, t32 = nq + nb, lambda v: _t32(v, d)
        z = lambda sh, dt=_BF: torch.zeros(sh, dtype=dt, device=d)
        kvr = torch.randn((nq + 128, 512), dtype=_BF, device=d)
        sp, sbt = z((2, 1024)), z((B, 1), _I32)
        hp = torch.randn((nb + 3, 1024), dtype=_BF, device=d)
        hbt = z((B, nb // 2 + 2), _I32)
        hbt[0, : nb // 2] = torch.arange(1, nb // 2 + 1, dtype=_I32, device=d)
        hbt[1, 0] = nb // 2 + 1
        ko = torch.empty((mr + 129, 512), dtype=_BF, device=d)
        ga = [t32([0, nq]), t32([nq, 128]), t32([0, 0]), t32([nq, 128]), t32([0, mr])]
        ga += [t32([nq, mr + 128]), kvr, sp, sbt, hp, hbt, ko, B, mr, 256, 0]
        ga += [kvr.stride(0), sbt.stride(0), 1, 256, 130, sp.stride(0), hbt.stride(0)]
        ga += [int(hbt.shape[1]), 256, 2, hp.stride(0)]
        gk = hkv._ernie_h_attn_kv_gather_kernel[(mr, B)]
        gk(*ga, IS_FIXED_STRIDE=False, num_warps=4)
        ok = self.assertTrue
        ok(torch.equal(ko[0], kvr[0]) and torch.equal(ko[65535], kvr[65535]))
        ok(torch.equal(ko[66047], hp[256, 512:1024]))
        ok(torch.equal(ko[mr + 127], kvr[nq + 127]))
        qfn = dis._prefill_score_chunk_q
        got = (qfn(65536, 65536), qfn(131072, 131072), qfn(2048, 4096))
        self.assertEqual(got, (2048, 1024, 2048))
        g, f8 = torch.Generator(device=d).manual_seed(20261119), torch.float8_e4m3fn
        qf = (torch.randn((384, 64, 128), generator=g, device=d) * 0.5).to(f8)
        kf = (torch.randn((384, 128), generator=g, device=d) * 0.5).to(f8)
        ksc = torch.ones((384,), device=d)
        hw = torch.rand((384, 64), generator=g, device=d) * 0.05
        z200, f184 = torch.zeros(200, dtype=_I32), torch.full((184,), 200, dtype=_I32)
        ks = torch.cat([z200, f184]).to(d)
        a200, a184 = torch.arange(200, dtype=_I32), torch.arange(184, dtype=_I32)
        rl, sel = torch.cat([a200, a184]).to(d), dis._score_and_select_remote_topk_impl
        for tk in (64, 2048):
            i0, _ = sel(qf, kf, ksc, hw, ks, ks + rl, rl, topk=tk, score_chunk_q=None)
            i1, _ = sel(qf, kf, ksc, hw, ks, ks + rl, rl, topk=tk, score_chunk_q=80)
            ok(torch.equal(i0, i1))

    def test_06_aux_hidden_capture_fusion_parity_and_mhc(self):
        d, dim, ns, sls, ok = self.dev, 4096, 4, 3, self.assertTrue
        w, g = ns * dim, torch.Generator(device=self.dev).manual_seed(20261125)
        rn = lambda sh, dt=_F32: torch.randn(sh, dtype=dt, device=d, generator=g)

        def _cap(x, o, off, n=ns):
            hao.ernie_capture_aux_hidden(x, o, aux_col_offset=off, n=n, dim=dim)

        _cap(rn((3, w)), torch.empty((16, sls * dim), dtype=_BF, device=d), 0)
        torch.cuda.synchronize(d)
        kfn = hao._ernie_capture_aux_hidden_kernel
        cached, acts = sf.triton_cache_size(kfn), [torch.profiler.ProfilerActivity.CUDA]
        for T in (0, 1, 7, 16, 128, 2048):
            ac = torch.full((max(T + 4, 8), sls * dim), -7.0, dtype=_BF, device=d)
            ar, xs = ac.clone(), [rn((T, w)) for _ in range(sls)]
            pr = torch.profiler.profile(activities=acts) if T == 16 else None
            with pr if pr is not None else contextlib.nullcontext():
                for sl, x in enumerate(xs):
                    _cap(x, ac, sl * dim)
            if pr is not None:
                is_at = lambda k: k and ("at::native" in k or "aten::" in k)
                ks_a = [e.key for e in pr.key_averages() if e.device_time_total > 0]
                self.assertEqual([k for k in ks_a if is_at(k)], [])
            if T > 0:
                for sl, x in enumerate(xs):
                    m_x = x.view(T, ns, dim).mean(1).to(_BF)
                    ar[:T, sl * dim : (sl + 1) * dim].copy_(m_x)
                self.assertLessEqual(_ulp(ac[:T], ar[:T]), 1)
            ok(torch.equal(ac[T:], ar[T:]))
        self.assertEqual(sf.triton_cache_size(kfn), cached)
        x2, a2 = rn((5, 2 * dim)), torch.empty((5, dim), dtype=_BF, device=d)
        _cap(x2, a2, 0, n=2)
        self.assertLessEqual(_ulp(a2, x2.view(5, 2, dim).mean(1).to(_BF)), 1)
        mo, t1 = ns * ns + 2 * ns, lambda v: torch.tensor([v], device=d)
        mn, mo_m = rn((w, mo)) / math.sqrt(w), rn((w, mo)) / math.sqrt(w)
        av = mt.pack_ernie_hc_alpha(t1(0.85), t1(0.65), t1(1.15), n=ns)
        bv = rn((mo,)) * 0.2
        gv = torch.ones((dim,), dtype=_BF, device=d) + 0.05 * rn((dim,)).to(_BF)
        gv = gv.contiguous()
        pfn, hfn = mt.ernie_mhc_post_pre_rmsnorm, mt.ernie_mhc_head_rmsnorm
        for Tc in (1, 16, 640):
            xi, yi = rn((Tc, w)), rn((Tc, dim), _BF)
            hr = torch.eye(ns, device=d)[None].expand(Tc, -1, -1).contiguous()
            hp = torch.full((Tc, ns), 0.5, device=d)
            ae = torch.empty((Tc + 2, sls * dim), dtype=_BF, device=d)
            astd, pkw = torch.empty_like(ae), dict(n=ns, dim=dim, emit_fp8_ue8m0=True)
            pp = lambda xm: pfn(xi.clone(), hr, hp, yi, xm, av, bv, gv, **pkw)
            with mt.mhc_aux_capture_scope(ae, dim, mn) as sc:
                pp(mo_m)
                self.assertFalse(sc.captured)
                _, nw, hpw, hrw, _ = pp(mn)
                ok(sc.captured)
            xr, nr, hpr, hrr, _ = pp(mn)
            ok(torch.equal(nw, nr) and torch.equal(hpw, hpr) and torch.equal(hrw, hrr))
            _cap(xr, astd, dim)
            sl_e = ae[:Tc, dim : 2 * dim]
            ok(torch.equal(sl_e, astd[:Tc, dim : 2 * dim]))
            self.assertLessEqual(_ulp(sl_e, xr.view(Tc, ns, dim).mean(1).to(_BF)), 1)
        fnh, bh = rn((w, ns)) * 0.02, torch.zeros((ns,), device=d)
        sh, xh = t1(0.5), rn((16, w))
        ah = torch.empty((20, sls * dim), dtype=_BF, device=d)
        ahr = torch.empty_like(ah)
        oh = hfn(xh, fnh, bh, sh, gv, n=ns, dim=dim, aux_out=ah, aux_col_offset=2 * dim)
        ok(torch.equal(oh, hfn(xh, fnh, bh, sh, gv, n=ns, dim=dim)))
        _cap(xh, ahr, 2 * dim)
        ok(torch.equal(ah[:16, 2 * dim :], ahr[:16, 2 * dim :]))

    def test_07_prefill_max_pos_none_and_runtime_flags(self):
        t_cfg = sf.model_config_from_args(sf.full_args(max_seq_len=256))
        t = Ernie55Model(t_cfg, None, None, None, max_generate_batch_size=4)
        self.assertTrue(
            t.eager_outputs_owned() and not t.needs_context_total_kv_length()
        )
        self.assertFalse(t.needs_host_attention_mirrors())
        d, ta, L0, L1 = self.dev, self.t_args, 12, 8

        def _mk():
            c = fk.FakeKVCache([fk.H_TAGS, fk.D_TAGS], 2, 16, d, ta, stride_pad=0)
            for p in c.pools.values():
                p.zero_()
            r = fk.FakeRequest(c)
            r.ensure(L0 + L1)
            kw = dict(is_prefill=True, is_s_padded=True, device=d)
            ai = _bmi([r], torch.arange(L0, dtype=_I32, device=d), [L0], [0], **kw)
            bt = pp.block_tables_for(c, ai.attention_inputs)
            return pp.ErniePagedPools(c, bt, ta, kv_dtype=_BF, is_s_padded=True)

        pr, pt = _mk(), _mk()
        chs = []
        for s, L in ((0, L0), (L0, L1)):
            x = (torch.randn(L, ta.dim, device=d) * 0.1).to(_BF)
            chs.append((x, torch.arange(s, s + L, device=d), [(0, L, s)], s + L))
        orig = torch.Tensor.item
        ha, da = self.eager_target.layers[0].attn, self.eager_target.layers[1].attn

        def _ban(x):
            if x.is_cuda:
                raise AssertionError("Unexpected CUDA .item() sync")
            return orig(x)

        def _step(pl, x, p, rs, mp):
            ho = pf.h_prefill_attention(ha, x, p, rs, pl, 0, max_pos=mp)
            return ho, pf.d_prefill_attention(da, x, p, rs, pl, 1, max_pos=mp)

        with torch.inference_mode():
            refs = [_step(pr, *ch) for ch in chs]
            torch.Tensor.item = _ban
            try:
                outs = [_step(pt, x, p, rs, None) for x, p, rs, _ in chs]
            finally:
                torch.Tensor.item = orig
            for (ho, do), (hr, dr) in zip(outs, refs):
                self.assertTrue(bool(torch.isfinite(ho).all()))
                self.assertTrue(torch.equal(ho, hr) and torch.equal(do, dr))

    def test_08_aot_meta_parity_and_sm10x_block_cap(self):
        self.assertIsNotNone(sm._CPP_UPDATE_DECODE_GRAPH_META)
        self.assertIsNotNone(sm._CPP_UPDATE_DRAFT_PREFILL_GRAPH_META)
        self.assertIsNotNone(dm._CPP_PADDED_COPY_2D)
        d, ta = self.dev, sf.full_args(max_seq_len=2048)
        ckw = dict(stride_pad=0, gen_num_per_cycle=4)
        pools = fk.FakeKVCache([fk.H_TAGS, fk.D_TAGS], 2, 16, d, ta, **ckw)
        f1 = "positions_i32 doc_ids_i32 req_start_q_i32 req_len_q_i32 req_prefix_i32"
        f2 = " req_seq_end_i32 h_indices_i32 h_topk_len_i32 d_remote_lens_i32"
        flds = (f1 + f2 + " d_zero_offsets_i32").split()
        caps, ga = {t: 8 for t in sm.ALL_ERNIE55_TAGS}, object.__getattribute__

        def _mkm(mbs, ql, tv, dp):
            kw = dict(args=ta, kv_cache=pools, max_batch_size=mbs, q_len=ql)
            kw.update(is_target_verify=tv, device=d, block_table_caps=caps)
            m = sm.allocate_decode_graph_meta(is_draft_prefill=dp, **kw)
            for v in [ga(m, f) for f in flds] + list(m.block_tables.values()):
                if v is not None:
                    v.fill_(-99)
            return m

        upd = sm.update_decode_graph_meta_in_place
        nps = [("_CPP_UPDATE_DECODE_GRAPH_META", "n", None)]
        nps += [("_CPP_UPDATE_DRAFT_PREFILL_GRAPH_META", "n", None)]
        shs = [(1, 1, 1, 0, 0), (7, 5, 3, 1, 0), (25, 19, 4, 0, 0), (19, 13, 3, 0, 1)]
        for mbs, sbs, ql, tv, dp in shs:
            sbts = {}
            for ki, tag in enumerate(sm.ALL_ERNIE55_TAGS):
                cols = 2 + (ki + sbs) % 5
                bt = torch.randint(1, 120, (sbs, cols), dtype=_I32, device=d)
                if sbs >= 2:
                    bt[1].zero_()
                    bt[-1, 0] = 0
                sbts[tag] = bt
            sl = _t32([5 + (i * 61) % 300 for i in range(sbs)], d)
            sin = None
            if dp:
                sin = _t32([0 if i == 1 else 1 + i % ql for i in range(sbs)], d)
            tvb, dpb = bool(tv), bool(dp)
            gm, rm = _mkm(mbs, ql, tvb, dpb), _mkm(mbs, ql, tvb, dpb)
            kw = dict(primary_live_tag=sm.D_KV_TAG, src_input_lengths_dev=sin)
            upd(gm, sl, sbts, is_draft_prefill=dpb, **kw)
            with _patches(sm, *nps):
                upd(rm, sl, sbts, is_draft_prefill=dpb, **kw)
            g_vs = [ga(gm, f) for f in flds] + list(gm.block_tables.values())
            r_vs = [ga(rm, f) for f in flds] + list(rm.block_tables.values())
            for gv, rv in zip(g_vs, r_vs):
                if gv is not None:
                    self.assertTrue(torch.equal(gv, rv))

        for br, bc, r, c in ((5, 11, 3, 7), (17, 300, 11, 259), (9, 64, 0, 0)):
            src = torch.randint(1, 500, (r, c), dtype=_I32, device=d) if r > 0 else None
            gd = torch.full((br, bc), -77, dtype=_I32, device=d)
            rd = gd.clone()
            dm._triton_padded_copy_2d(gd, src, r, c)
            with mock.patch.object(dm, "_CPP_PADDED_COPY_2D", None):
                dm._triton_padded_copy_2d(rd, src, r, c)
            self.assertTrue(torch.equal(gd, rd))

        me, qfn = dis._MAX_PREFILL_LOGITS_ELEMS_SM10X, dis._prefill_score_chunk_q
        q1 = qfn(40000, 512, max_elems=me, max_q_rows=32768)
        q2 = qfn(40000, 100000, max_elems=me, max_q_rows=32768)
        self.assertEqual((q1, q2), (32768, 21248))
        nq, nk, tk, f8 = 40960, 1024, 512, torch.float8_e4m3fn
        z = lambda sh, dt=_F32: torch.zeros(sh, dtype=dt, device=d)
        qf, kf = z((nq, 64, 128), f8), z((nk, 128), f8)
        ksc, wf = torch.ones((nk,), device=d), z((nq, 64))
        ks, ke = z((nq,), _I32), torch.full((nq,), nk, dtype=_I32, device=d)
        sel = dis._score_and_select_remote_topk_impl
        for mdk, kz in ((512, False), (0, True)):
            seen = []

            def _raw(qc, *_a, _m=mdk, **kw):
                seen.append(int(qc.shape[0]))
                p = "pack_to_row_start" in kw and kw["pack_to_row_start"]
                return torch.zeros((int(qc.shape[0]), _m if p else nk), device=d)

            ps = [("get_sm", "r", (10, 0)), ("is_sm12x", "r", False)]
            ps += [("_can_use_sm10x_topk_v3", "r", True), ("deep_gemm", "n", NS())]
            ps += [("_get_sm10x_topk_v3_workspace", "r", torch.empty(0, device=d))]
            ps += [("rtp_llm_ops", "n", NS(topk_v3=lambda *a, **k: None))]
            ps += [("_score_mqa_logits_raw", "s", _raw)]
            with _patches(dis, *ps):
                kw = dict(topk=tk, max_doc_kv=mdk, ks_is_zero=kz)
                ti, _ = sel(qf, kf, ksc, wf, ks, ke, ke.clone(), **kw)
            self.assertEqual((tuple(ti.shape), seen), ((nq, tk), [32768, 8192]))


if __name__ == "__main__":
    unittest.main()
