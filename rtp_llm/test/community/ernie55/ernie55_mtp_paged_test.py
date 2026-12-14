"""ERNIE-5.5 ECHO MTP + multi-token ``is_target_verify`` paged tests."""

import unittest
from types import SimpleNamespace

import torch as T
import torch.nn.functional as F

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.models_py.modules.ernie55.transformer import (
    Ernie55MtpTransformer,
    Ernie55Transformer,
)
from rtp_llm.ops.compute_ops import PyModelInputs
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.model_weight import W

_NS, _BF, _I32 = SimpleNamespace, T.bfloat16, T.int32


def _promote_fp32(mw):
    def conv(d):
        out = {}
        for k, v in d.items():
            out[k] = v.float() if T.is_tensor(v) and v.dtype == _BF else v
        for wk, sk in sf.FP8_2D_PAIRS:
            if wk in out and sk in out and out[wk].dtype == T.float8_e4m3fn:
                out[wk] = sf.dequant_fp8_2d_to_fp32(out[wk], out[sk])
        return out

    ws = [conv(ly) for ly in mw.weights]
    return _NS(global_weights=conv(mw.global_weights), weights=ws)


def _cache(tags, isz, nb, dev, a, gen=4):
    kw = {"gen_num_per_cycle": gen, "indexer_kv_entry_bytes": a.index_head_dim * isz}
    return fk.FakeKVCache(tags, isz, nb, dev, a, **kw)


def _unpaged(m, ids, pre=None, *, lm=False, ret_pre=False):
    L, dev = int(ids.numel()), ids.device
    pos = T.arange(L, device=dev)
    cu = T.tensor([0, L], dtype=T.int64, device=dev)
    h = m.embed_streams_forward(ids) if pre is None else m.fuse_streams(ids, pre)
    for ly in m.layers:
        h = ly.forward_with_attn(h, lambda u, ly=ly: ly.attn(u, pos, cu))
    out = m.head_hidden_forward(h, return_pre_hc=ret_pre)
    if not lm:
        return out
    lg = fk._logits(m, out[0] if ret_pre else out)
    return (lg, out[1]) if ret_pre else lg


class _Base(unittest.TestCase):
    def setUp(self):
        Ernie55Model._mtp_hidden_requested = False
        cu = T.backends.cuda.matmul
        self._tf32 = (cu.allow_tf32, T.backends.cudnn.allow_tf32)
        cu.allow_tf32 = T.backends.cudnn.allow_tf32 = False

    def tearDown(self):
        Ernie55Model._mtp_hidden_requested = False
        T.backends.cuda.matmul.allow_tf32, T.backends.cudnn.allow_tf32 = self._tf32


class Ernie55MtpFusionOracleTest(unittest.TestCase):
    def test_mtp_fusion_and_bf16_stream_contract(self):
        dev = T.device("cuda" if T.cuda.is_available() else "cpu")
        _, _, ma, mmw = sf.build_synth_pair(dev)
        mtp, gw = Ernie55MtpTransformer(ma, mmw), mmw.global_weights
        L, n, d = 11, ma.hc_mult, ma.dim
        g = T.Generator().manual_seed(42)
        ids = T.randint(0, ma.vocab_size, (L,), generator=g).to(dev)
        phc = T.randn(L, n * d, generator=g).to(dev)

        def rms(x, w):
            xd = x.to(w.dtype).float()
            y = xd * T.rsqrt(xd.square().mean(-1, keepdim=True) + ma.norm_eps)
            return (y * w.float()).to(w.dtype)

        hs = rms(phc.view(L, n, d), gw[ErnieW.ernie_mtp_hnorm])
        ph = F.linear(hs.reshape(L * n, d), mtp.h_proj.weight).view(L, n, d)
        e0 = rms(F.embedding(ids, gw[W.embedding]), gw[ErnieW.ernie_mtp_enorm])
        emb = F.linear(e0, mtp.e_proj.weight).unsqueeze(1).expand(L, n, d)
        sref = (emb + ph).reshape(L, n * d).contiguous()
        assert sref.dtype == _BF
        with T.inference_mode():
            sgot = mtp.fuse_streams(ids, phc)
            assert sgot.dtype == _BF and T.equal(sgot, sref)
            pos = T.arange(L, device=dev)
            cu = T.tensor([0, L], dtype=T.int64, device=dev)
            ly0 = mtp.layers[0]
            bo = ly0.forward_with_attn(sref, lambda u: ly0.attn(u, pos, cu))
            assert bo.dtype == _BF
            hh = mtp.hc_head.head(bo.view(L, n, d))
            href = rms(hh, gw[ErnieW.ernie_mtp_shared_head_norm])
            rw = F.linear(href, gw[W.lm_head]).float()
            lref = multimax(
                rw, gw[ErnieW.ernie_multimax_ranges], gw[ErnieW.ernie_multimax_ts]
            )
            hgot, phco = mtp.head_hidden_forward(bo, return_pre_hc=True)
            lgot = fk._logits(mtp, hgot)
        assert T.equal(hgot, href) and T.equal(phco, bo) and T.equal(lgot, lref)


class Ernie55TargetVerifyPagedTest(_Base):
    @classmethod
    def setUpClass(cls):
        cls.device = T.device("cuda" if T.cuda.is_available() else "cpu")
        ta, tmw, _, _ = sf.build_synth_pair(cls.device)
        cls.model_bf16 = Ernie55Transformer(ta, tmw)
        cls.model_fp32 = Ernie55Transformer(ta, _promote_fp32(tmw))

    def _ids(self, n, sd):
        g, v = T.Generator().manual_seed(sd), self.model_bf16.args.vocab_size
        return T.randint(0, v, (n,), generator=g).to(self.device)

    def _sc(self, m, nb=48, gen=4):
        tags = [fk.H_TAGS if ly.is_h else fk.D_TAGS for ly in m.layers]
        return _cache(tags, m.embed.element_size(), nb, self.device, m.args, gen)

    def _step(self, m, c, rs, ids, ls, st, pf=False, ver=False):
        kw = {"is_prefill": pf, "is_target_verify": ver, "device": self.device}
        return fk._engine_forward(m, c, sf.build_model_inputs(rs, ids, ls, st, **kw))

    def _ver(self, m, c, rs, ids, ls, st, cms, chks):
        for r, p, q in zip(rs, st, ls):
            sf.ensure_spec_verify(r, p, q)
        h = self._step(m, c, rs, ids, ls, st, ver=True)
        for r, cm in zip(rs, cms):
            sf.commit_spec_verify(r, cm)
        lv = fk._logits(m, h)
        for sl, ref, lbl in chks:
            self._close_rows(lv[sl], ref, lbl)
        return lv

    def _close_rows(self, got, ref, lbl):
        sc, df = ref.abs().max().item(), (got - ref).abs().max(-1).values
        w = int(df.argmax())
        assert T.isfinite(got).all().item(), f"{lbl}: non-finite"
        self.assertLess(df[w].item(), 1e-4 * sc, f"{lbl}: r={w} d={df[w].item():.3g}")
        assert T.equal(got.argmax(-1), ref.argmax(-1)), f"{lbl}: argmax"

    def test_qlen1_target_verify_bitwise_vs_decode(self):
        m, N = self.model_bf16, 266
        ids = self._ids(N, 101)
        with T.inference_mode():
            cv, cd = self._sc(m, gen=1), self._sc(m, gen=1)
            rv, rd = fk.FakeRequest(cv), fk.FakeRequest(cd)
            rv.ensure(1)
            rd.ensure(1)
            hv0 = self._step(m, cv, [rv], ids[:1], [1], [0], True)
            hd0 = self._step(m, cd, [rd], ids[:1], [1], [0], True)
            assert T.equal(fk._logits(m, hv0), fk._logits(m, hd0))
            for p in range(1, N):
                sf.ensure_spec_verify(rv, p, 1)
                hv = self._step(m, cv, [rv], ids[p : p + 1], [1], [p], ver=True)
                sf.commit_spec_verify(rv, p + 1)
                rd.ensure(p + 1)
                hd = self._step(m, cd, [rd], ids[p : p + 1], [1], [p])
                assert T.equal(fk._logits(m, hv), fk._logits(m, hd)), f"q1 pos {p}"

    def test_qlen4_target_verify_crosses_block_and_page_boundaries_fp32(self):
        m, N = self.model_fp32, 388
        ids = self._ids(N, 202)
        with T.inference_mode():
            orc, c = _unpaged(m, ids, lm=True), self._sc(m, 24, 4)
            r = fk.FakeRequest(c)
            r.ensure(10)
            rows = [fk._logits(m, self._step(m, c, [r], ids[:10], [10], [0], True))]
            p, pts = 10, {10, 126, 254, 382}
            while p < N:
                q = 4 if (p in pts and p + 4 <= N) else 1
                if q > 1:
                    sf.ensure_spec_verify(r, p, q)
                    h = self._step(m, c, [r], ids[p : p + q], [q], [p], ver=True)
                    sf.commit_spec_verify(r, p + q)
                else:
                    r.ensure(p + 1)
                    h = self._step(m, c, [r], ids[p : p + 1], [1], [p])
                rows.append(fk._logits(m, h))
                p += q
        self._close_rows(T.cat(rows, 0), orc, "q_len=4 boundaries")

    def test_batched_target_verify_isolation_fp32(self):
        m = self.model_fp32
        i0, i1 = self._ids(134, 303), self._ids(262, 304)
        with T.inference_mode():
            r0r, r1r = _unpaged(m, i0, lm=True), _unpaged(m, i1, lm=True)
            c = self._sc(m, 32, 4)
            r0, r1 = fk.FakeRequest(c), fk.FakeRequest(c)
            r0.ensure(126)
            r1.ensure(254)
            cat0 = T.cat([i0[:126], i1[:254]])
            self._step(m, c, [r0, r1], cat0, [126, 254], [0, 0], True)
            for s0, s1 in ((126, 254), (130, 258)):
                c1 = T.cat([i0[s0 : s0 + 4], i1[s1 : s1 + 4]])
                a0 = (slice(0, 4), r0r[s0 : s0 + 4], f"r0 {s0}")
                a1 = (slice(4, 8), r1r[s1 : s1 + 4], f"r1 {s1}")
                self._ver(
                    m, c, [r0, r1], c1, [4, 4], [s0, s1], [s0 + 4, s1 + 4], [a0, a1]
                )

    def test_speculative_partial_acceptance_rollback_fp32(self):
        m = self.model_fp32
        ti, bad = self._ids(390, 405), self._ids(16, 999)
        with T.inference_mode():
            orc, c = _unpaged(m, ti, lm=True), self._sc(m, 24, 4)
            r = fk.FakeRequest(c)
            r.ensure(126)
            self._step(m, c, [r], ti[:126], [126], [0], True)
            for p, bsl in ((126, slice(0, 3)), (254, slice(4, 7))):
                cd = T.cat([ti[p : p + 1], bad[bsl]])
                k0 = [(slice(0, 1), orc[p : p + 1], f"rb {p}")]
                self._ver(m, c, [r], cd, [4], [p], [p + 1], k0)
                n = p + 1
                k1 = [(slice(None), orc[n : n + 4], f"prb {n}")]
                self._ver(m, c, [r], ti[n : n + 4], [4], [n], [n + 4], k1)
                if p == 126:
                    for q in range(131, 254):
                        r.ensure(q + 1)
                        self._step(m, c, [r], ti[q : q + 1], [1], [q])
            tail = []
            for p in range(259, 386):
                r.ensure(p + 1)
                h = self._step(m, c, [r], ti[p : p + 1], [1], [p])
                tail.append(fk._logits(m, h))
            self._close_rows(T.cat(tail, 0), orc[259:386], "post-rb tail")


class Ernie55MtpEndToEndPagedTest(_Base):
    def setUp(self):
        super().setUp()
        self.device = T.device("cuda" if T.cuda.is_available() else "cpu")

    def _fwd(self, m, r, ids, pos=0, pf=False, ver=False, h=None, combo=None):
        kw = {"is_prefill": pf, "is_target_verify": ver, "input_hiddens": h}
        kw["combo_position_ids"], kw["device"] = combo, self.device
        inp = sf.build_model_inputs([r], ids, [int(ids.numel())], [pos], **kw)
        return m.forward(inp)

    def _init(self, fp32=False):
        ta, tmw, ma, mmw = sf.build_synth_pair(self.device)
        if fp32:
            tmw, mmw = _promote_fp32(tmw), _promote_fp32(mmw)
        tc_, mc_ = sf.model_config_from_args(ta), sf.model_config_from_args(ma)
        tgt = Ernie55Model(tc_, None, tmw, None, max_generate_batch_size=8)
        drf = Ernie55MtpModel(mc_, None, mmw, None, max_generate_batch_size=8)
        isz = 4 if fp32 else 2
        tc = _cache([fk.H_TAGS, fk.D_TAGS], isz, 32, self.device, ta)
        dc = _cache([fk.D_TAGS], isz, 32, self.device, ma)
        tgt.initialize(_NS(kv_cache=tc, is_speculative=True))
        drf.initialize(_NS(kv_cache=dc, is_speculative=True))
        return tgt, tc, drf, dc

    def test_warmup_and_error_guards(self):
        from rtp_llm.config import cuda_graph as cg
        from rtp_llm.models.ernie55 import Ernie55Mtp

        ta, tmw, ma, mmw = sf.build_synth_pair(self.device)
        tc, mc = sf.model_config_from_args(ta), sf.model_config_from_args(ma)
        hd = Ernie55Mtp.__new__(Ernie55Mtp)
        hd.model_config, hd.weight, hd.max_generate_batch_size = mc, mmw, 4
        hd.parallelism_config = hd.moe_config = None
        hd.fmha_config = hd.hw_kernel_config = None
        hd._create_python_model()
        self.assertIsInstance(hd.py_model, Ernie55MtpModel)
        assert hd.py_model.prepare_fmha_impl(None) is None
        mode = cg.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH
        with self.assertRaises(cg.GenerationPrefillCudaGraphUnsupportedBackend):
            hd.py_model.prepare_fmha_impl(None, cuda_graph_selection_mode=mode)
        with self.assertRaisesRegex(NotImplementedError, "ERNIE55_CUDA_GRAPH_PENDING"):
            hd.py_model.prepare_fmha_impl(None, is_cuda_graph=True)
        tgt = Ernie55Model(tc, None, tmw, None, max_generate_batch_size=4)
        drf = Ernie55MtpModel(mc, None, mmw, None, max_generate_batch_size=4)
        res = _NS(kv_cache=None, is_speculative=True)
        tgt.initialize(res)
        drf.initialize(res)
        ft, fd = tgt.transformer, drf.transformer
        tgt.initialize(res)
        drf.initialize(res)
        assert tgt.transformer is ft and drf.transformer is fd
        ids = T.zeros(5, dtype=_I32, device=self.device)
        wt = tgt.forward(PyModelInputs(input_ids=ids))
        wd = drf.forward(PyModelInputs(input_ids=ids))
        assert tuple(wt.hidden_states.shape) == (5, ta.dim)
        assert tuple(wt.mtp_target_hidden_states.shape) == (5, ta.hc_mult * ta.dim)
        assert tuple(wd.hidden_states.shape) == (5, ma.dim)
        assert tgt.has_mtp_hidden_buffer() and drf.has_mtp_hidden_buffer()
        _, _, ld, dc = self._init(False)
        dr = fk.FakeRequest(dc)
        dr.ensure(4)
        with self.assertRaisesRegex(RuntimeError, "input_hiddens"):
            self._fwd(ld, dr, ids[:4], pf=True)
        badh = T.zeros(4, ma.dim, dtype=_BF, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "width"):
            self._fwd(ld, dr, ids[:4], pf=True, h=badh)

    def test_bf16_bitwise_prefill_and_propose_chain(self):
        tgt, tc, drf, dc = self._init(False)
        g, L, dev = T.Generator().manual_seed(55), 140, self.device
        toks = T.randint(0, tgt.args.vocab_size, (L + 4,), generator=g).to(dev)
        with T.inference_mode():
            tr, dr = fk.FakeRequest(tc), fk.FakeRequest(dc)
            tr.ensure(L)
            phc = self._fwd(tgt, tr, toks[:L], pf=True).mtp_target_hidden_states
            assert tuple(phc.shape) == (L, tgt.args.hc_mult * tgt.args.dim)
            assert T.equal(tgt.get_mtp_target_hidden_states(L), phc)
            dids, sh = toks[1 : L + 1], T.arange(1, L + 1, dtype=_I32, device=dev)
            dr.ensure(L)
            dp = self._fwd(drf, dr, dids, pf=True, h=phc, combo=sh)
            oh, ophc = _unpaged(drf.transformer, dids, phc, ret_pre=True)
            assert T.equal(dp.hidden_states, oh)
            assert T.equal(dp.mtp_target_hidden_states, ophc)
            raw = F.linear(dp.hidden_states, drf.transformer.lm_head).float()
            olg = _unpaged(drf.transformer, dids, phc, lm=True)
            assert T.equal(drf._apply_multimax(raw), olg)
            plg = drf.forward_post_layers(dp.hidden_states)
            eref = fk.engine_logits(drf.transformer, dp.hidden_states)
            err = (plg - eref).abs().max().item()
            self.assertLess(err, 1e-4 * eref.abs().max().item())
            assert T.equal(plg.argmax(-1), eref.argmax(-1))
            dt = drf.transformer
            oc = _cache([fk.D_TAGS], dt.embed.element_size(), 32, dev, dt.args, 4)
            oreq = fk.FakeRequest(oc)
            try:
                drf.kv_cache = oc
                for p in range(L):
                    oreq.ensure(p + 1)
                    self._fwd(drf, oreq, dids[p : p + 1], p, p == 0, h=phc[p : p + 1])
                cur = dp.mtp_target_hidden_states[-1:]
                for s in range(3):
                    p, tk = L + s, toks[L + 1 + s : L + 2 + s]
                    dr.ensure(p + 1)
                    drf.kv_cache = dc
                    ds = self._fwd(drf, dr, tk, p, h=cur)
                    oreq.ensure(p + 1)
                    drf.kv_cache = oc
                    os_ = self._fwd(drf, oreq, tk, p, h=cur)
                    assert T.equal(ds.hidden_states, os_.hidden_states), f"s{s} h"
                    dh, oh_ = ds.mtp_target_hidden_states, os_.mtp_target_hidden_states
                    assert T.equal(dh, oh_), f"s{s} p"
                    cur = dh
            finally:
                drf.kv_cache = dc

    def test_fp32_target_verify_to_multi_token_draft_prefill_lifecycle(self):
        tgt, tc, drf, dc = self._init(True)
        g, dev = T.Generator().manual_seed(88), self.device
        tt = T.randint(0, tgt.args.vocab_size, (140,), generator=g).to(dev)
        bt = T.randint(0, tgt.args.vocab_size, (8,), generator=g).to(dev)
        with T.inference_mode():
            _, tphc = _unpaged(tgt.transformer, tt[:132], ret_pre=True)
            dorc = _unpaged(drf.transformer, tt[1:133], tphc, lm=True)
            tr, dr = fk.FakeRequest(tc), fk.FakeRequest(dc)
            tr.ensure(126)
            tp = self._fwd(tgt, tr, tt[:126], pf=True)
            dr.ensure(126)
            dp0 = self._fwd(drf, dr, tt[1:127], pf=True, h=tp.mtp_target_hidden_states)
            outs = [dp0.hidden_states]
            cases = ((126, T.cat([tt[126:128], bt[:2]]), 2), (128, tt[128:132], 4))
            for p, cd, acc in cases:
                sf.ensure_spec_verify(tr, p, 4)
                tv = self._fwd(tgt, tr, cd, p, ver=True)
                sf.commit_spec_verify(tr, p + acc)
                dr.ensure(p + acc)
                tk, hi = tt[p + 1 : p + 1 + acc], tv.mtp_target_hidden_states[:acc]
                outs.append(self._fwd(drf, dr, tk, p, pf=True, h=hi).hidden_states)
            lg = drf.forward_post_layers(T.cat(outs, 0))
        self.assertLess((lg - dorc).abs().max().item(), 1e-4 * dorc.abs().max().item())
        assert T.equal(lg.argmax(-1), dorc.argmax(-1))


if __name__ == "__main__":
    unittest.main()
