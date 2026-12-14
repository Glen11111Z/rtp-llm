"""SM100/SM103 correctness, EP, DP+EP dispatcher, and CUDA-Graph tests for ERNIE-5.5 Fused MoE."""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import math
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch as T
import torch.distributed as dist
import torch.nn.functional as F

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper as dgw
from rtp_llm.models_py.modules.ernie55 import fused_moe as fmm
from rtp_llm.models_py.modules.ernie55 import moe as emoe
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.fused_moe import dp_ep_dispatcher as dmod
from rtp_llm.models_py.modules.ernie55.fused_moe import latent_moe_fp8 as lmod
from rtp_llm.models_py.modules.ernie55.fused_moe import situ_quant_triton as sqt
from rtp_llm.ops.compute_ops import rtp_llm_ops
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.model_weight import W

_BF, _F32, _I32 = T.bfloat16, T.float32, T.int32
_I64, _FP8, _U8 = T.int64, T.float8_e4m3fn, T.uint8
_WV, _close, _cs, _NS = (
    {**vars(W), **vars(ErnieW)},
    T.testing.assert_close,
    sf.cosine_sim,
    SimpleNamespace,
)
_RKS = "w1_w w1_s w2_w w2_s w3_w w3_s".split()
_RKEYS = tuple(_WV["ernie_routed_" + k] for k in _RKS)
_MD1 = '{"dim":4096,"moe_latent_size":2048,"moe_inter_dim":2048,"n_routed_experts":512,"n_activated_experts":10,'
_MD2 = '"n_shared_experts":1,"norm_topk_prob":true,"activation_situ_beta":4.0,"activation_situ_linear_beta":25.0,"norm_eps":1e-6}'
_mk_args = lambda **ov: Ernie55Args(**{**json.loads(_MD1 + _MD2), **ov})
_u8eq = lambda a, b: T.equal(a.view(_U8), b.view(_U8))
_em = lambda dev, sh, dt=_FP8: T.empty(sh, device=dev, dtype=dt)
_alc = lambda dev, m, n, e8=True: sqt.allocate_contiguous_fp8_scale(m, n, dev, 128, e8)
_alm = lambda dev, e, m, n: sqt.allocate_masked_fp8_scale(e, m, n, dev, 128, True)
_kmap = lambda mod, s: {k: vars(mod)[k] for k in s.split()}
_mdiff = lambda a, b: float((a.float() - b.float()).abs().max())
_ok_close = lambda c, r, ma, mc: _mdiff(c, r) < ma and _cs(c, r) > mc
_dg = dmod._STAGE_GLOO_GROUPS


def _clr_gloo():
    _dg.clear()
    dmod._STAGE_GLOO_WORLD_REF = None


def _mk_m(a, lw, ep=1, r=0, dp=None):
    return fmm.ErnieFusedLatentMoe(a, lw, ep_size=ep, ep_rank=r, dp_ep_dispatcher=dp)


def _mk_dp(ep, r, a, dev, **kw):
    lat, tk = a.moe_latent_size, a.n_activated_experts
    return fmm.ErnieDpEpDispatcher(ep, r, lat, tk, **kw, device=dev)


def _ref_situ(gu, pr, beta=4.0, blin=25.0, *, up_off=0, sn=None):
    if sn is None and up_off <= 0:
        g, u = gu.chunk(2, -1)
    else:
        n = int(sn) if sn is not None else int(gu.shape[-1]) - int(up_off)
        uo = int(up_off) if up_off > 0 else n
        g, u = gu[..., :n], gu[..., uo : uo + n]
    gf, uf = g.float(), u.float()
    a = (beta * T.tanh(gf / beta)) * T.sigmoid(gf)
    a = a * (blin * T.tanh(uf / blin) if blin is not None else uf)
    return a * pr.float().unsqueeze(-1) if pr is not None else a


def _ref_q128(act, eps=1e-10, *, e8m0=None):
    e8m0 = dgw.is_deep_gemm_e8m0_used() if e8m0 is None else e8m0
    sh, n = act.shape, act.shape[-1]
    nb, np_ = math.ceil(n / 128), math.ceil(n / 128) * 128
    gv = (act if np_ == n else F.pad(act, (0, np_ - n))).reshape(*sh[:-1], nb, 128)
    rs = gv.abs().amax(-1).clamp_min(eps) / 448.0
    s = T.exp2(T.ceil(T.log2(rs))) if e8m0 else rs
    q = (gv / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(_FP8).reshape(*sh[:-1], np_)
    return q[..., :n].contiguous(), s


def _deq128(q, ps):
    sh, n, ng = q.shape, q.shape[-1], math.ceil(q.shape[-1] / 128)
    if ps.dtype == _I32:
        eu = ps.contiguous().view(_U8).reshape(*sh[:-1], -1)[..., :ng]
        s = (eu.to(_I32) << 23).view(_F32)
    else:
        s = ps.float()[..., :ng]
    return q.float() * s.repeat_interleave(128, -1)[..., :n]


_qdq128 = lambda x: _deq128(*_ref_q128(x.float()))


def _fp32_oracle(em, deq, x, pr, ti):
    fl = lambda u, w: F.linear(u, w.float()).bfloat16()
    a, (w1, w2, w3), xq = em.args, deq, _qdq128(x)
    z = fl(xq, em.fc1_latent.weight)
    zq, rt, fi = _qdq128(z), T.zeros_like(z, dtype=_F32), ti.to(_I64).reshape(-1)
    tr = T.arange(z.shape[0], device=z.device).repeat_interleave(a.n_activated_experts)
    od = fi.argsort()
    se, st, sp = fi[od], tr[od], pr.reshape(-1)[od].float()
    bds = T.searchsorted(se, T.arange(a.n_routed_experts + 1, device=z.device))
    bt, bl = a.activation_situ_beta, a.activation_situ_linear_beta
    for e in range(a.n_routed_experts):
        lo, hi = int(bds[e]), int(bds[e + 1])
        if lo < hi:
            tks, ze = st[lo:hi], zq[st[lo:hi]]
            gu = T.cat([fl(ze, w1[e]), fl(ze, w3[e])], -1)
            aq = _qdq128(_ref_situ(gu, sp[lo:hi], bt, bl))
            rt.index_add_(0, tks, fl(aq, w2[e]).float())
    nm = em.latent_norm(rt.bfloat16()) if em.latent_norm is not None else rt.bfloat16()
    y = F.linear(_qdq128(nm), em.fc2_latent.weight.float())
    if em.has_shared:
        gu_s = T.cat([fl(xq, em.shared_w1.weight), fl(xq, em.shared_w3.weight)], -1)
        sa_ = _qdq128(_ref_situ(gu_s, None, bt, bl))
        y = y + F.linear(sa_, em.shared_w2.weight.float())
    return y.bfloat16()


def _build_ernie55_moe_weights(a, dev, seed=1234, num_local_experts=None):
    g = T.Generator(device=dev).manual_seed(seed)
    h, lat, it, eg = a.dim, a.moe_latent_size, a.moe_inter_dim, a.n_routed_experts
    es = eg if num_local_experts is None else num_local_experts
    rn = lambda sh: T.randn(sh, generator=g, device=dev)
    rb = lambda sh, fi: (rn(sh) / math.sqrt(fi)).bfloat16()
    sp = [("moe_fc1_latent", (lat, h), h), ("moe_fc2_latent", (h, lat), lat)]
    sp += [("routed_w1", (es, it, lat), lat), ("routed_w2", (es, lat, it), it)]
    sp += [("routed_w3", (es, it, lat), lat)]
    if a.n_shared_experts > 0:
        si = it * a.n_shared_experts
        sp += [("shared_w1", (si, h), h), ("shared_w2", (h, si), si)]
        sp += [("shared_w3", (si, h), h)]
    lw = {}
    for nm, sh, fi in sp[:5]:
        lw[_WV[f"ernie_{nm}_w"]], lw[_WV[f"ernie_{nm}_s"]] = sf.quant_fp8(rb(sh, fi))
    lw[ErnieW.ernie_router_w] = rb((eg, h), h).float()
    lw[ErnieW.ernie_router_w1] = rb((eg, h), h).float()
    lw[ErnieW.ernie_router_bias] = rn((eg,)) * 0.05
    lw[ErnieW.ernie_router_rho] = T.rand((eg,), generator=g, device=dev) + 2.5
    ln_ = T.rand((lat,), generator=g, device=dev) * 0.4 + 0.8
    lw[ErnieW.ernie_moe_latent_norm] = ln_.bfloat16()
    for nm, sh, fi in sp[5:]:
        lw[_WV[f"ernie_{nm}_w"]], lw[_WV[f"ernie_{nm}_s"]] = sf.quant_fp8(rb(sh, fi))
    return lw


def _slice_ep(a, flw, ep, only0=False):
    el, out = a.n_routed_experts // ep, []
    for r in (0,) if only0 else range(ep):
        sl = {k: flw[k][r * el : (r + 1) * el].contiguous() for k in _RKEYS}
        out.append(_mk_m(a, {**flw, **sl}, ep, r).eval())
    return out


def _run_ep_rep(ms, x, dec):
    ps, sh0 = [], None
    for r, m in enumerate(ms):
        zf, zs, sh, pr, ti = m.project_input_and_route(x)
        ps.append(m.forward_routed_experts(zf, zs, pr, ti, is_decode=dec))
        sh0 = sh if r == 0 else sh0
    return ms[0].forward_post_routed(sum(ps), sh0), ps


def _run_threads(n, fn, timeout=60.0):
    errs = []

    def wrap(r):
        try:
            fn(r)
        except BaseException as exc:
            errs.append(exc)

    ths = [threading.Thread(target=wrap, args=(r,)) for r in range(n)]
    [th.start() for th in ths]
    [th.join(timeout=timeout) for th in ths]
    if errs:
        raise errs[0]


@contextlib.contextmanager
def _forbid_cuda_item(msg="Unexpected CUDA .item() host sync!"):
    o = T.Tensor.item
    g = lambda s: (_ for _ in ()).throw(AssertionError(msg)) if s.is_cuda else o(s)
    with mock.patch.object(T.Tensor, "item", g):
        yield


@contextlib.contextmanager
def _override_psum(fp8=None, fp4=None):
    sv = dict(lmod._DG_PSUM_CACHE)
    try:
        ov = {k: v for k, v in ((False, fp8), (True, fp4)) if v is not None}
        lmod._DG_PSUM_CACHE.update(ov)
        yield
    finally:
        lmod._DG_PSUM_CACHE.clear()
        lmod._DG_PSUM_CACHE.update(sv)


class _EpHub:
    def __init__(self, ep):
        self.ep_size, self.lock, self.i64_ag = ep, threading.Lock(), 0
        self._b1, self._b2 = threading.Barrier(ep), threading.Barrier(ep)
        self._sl, self._ag, self._rs = [None] * ep, None, None

    def col(self, rk, t, is_ag):
        assert t.is_contiguous(), f"non-contig {t.stride()}"
        self._sl[rk] = t
        T.cuda.synchronize()
        self.lock.release()
        try:
            if self._b1.wait() == 0:
                ts = [x for x in self._sl if x is not None]
                if is_ag:
                    self.i64_ag += int(t.dtype == _I64 and t.numel() == 1)
                    self._ag = T.cat(ts, 0).contiguous()
                else:
                    self._rs = T.stack(ts, 0).sum(0).contiguous()
                T.cuda.synchronize()
            self._b2.wait()
            if is_ag:
                return self._ag.clone()
            ch = self._rs.shape[0] // self.ep_size
            return self._rs[rk * ch : (rk + 1) * ch].contiguous()
        finally:
            self.lock.acquire()

    def rank_comm(self, rk):
        ag, rs = (lambda t: self.col(rk, t, True)), (lambda t: self.col(rk, t, False))
        return _NS(all_gather=ag, reduce_scatter=rs)


def _peer_comm(ep, rk, maps, pro):
    os_ = sum((p for r, p in enumerate(pro) if r != rk), T.zeros_like(pro[0]))
    ch = os_.shape[0] // ep
    och, st = os_[rk * ch : (rk + 1) * ch].contiguous(), [0]
    ag_ = lambda t, pm: T.cat([t if r == rk else pm[r] for r in range(ep)], 0)
    ag = lambda t: (st.__setitem__(0, st[0] + 1), ag_(t, maps[(st[0] - 1) % 4]))[1]
    rs = lambda t: t[rk * (t.shape[0] // ep) : (rk + 1) * (t.shape[0] // ep)] + och
    return _NS(all_gather=ag, reduce_scatter=rs)


class _MockNvl:
    def __init__(self, ws):
        self.world_size, self.group = ws, None
        self.ag_max_bytes = self.ar_max_bytes = 8 << 20
        self.ag_packed_calls = self.ar_calls = 0
        self.can_all_gather = lambda n: 0 < n <= self.ag_max_bytes
        dts = (_BF, T.float16, _F32)
        ok_a = lambda t: t.is_cuda and t.is_contiguous() and t.dtype in dts
        ok_b = lambda t: t.nbytes <= self.ar_max_bytes and (t.nbytes % 16) == 0
        self.can_all_reduce = lambda t: ok_a(t) and ok_b(t)

    def all_gather_packed(self, ts, outs=None):
        self.ag_packed_calls += 1
        if outs is None:
            return [t.repeat(self.world_size, *([1] * (t.ndim - 1))) for t in ts]
        for o, t in zip(outs, ts):
            n = t.shape[0]
            [o[r * n : (r + 1) * n].copy_(t) for r in range(self.world_size)]
        return list(outs)

    def all_reduce(self, t, out=None):
        self.ar_calls += 1
        v = t * float(self.world_size)
        return out.copy_(v) if out is not None else v


def _ref_comm(ws, rk):
    c = _NS(ag=0)
    rp = lambda t: t.repeat(ws, *([1] * (t.ndim - 1)))

    def ag(t):
        c.ag += 1
        return rp(t)

    f = lambda t, ch: t[rk * ch : (rk + 1) * ch] * float(ws)
    c.all_gather, c.reduce_scatter = ag, lambda t: f(t, t.shape[0] // ws)
    return c


def _ref_gs(down, slot, nc):
    ref = T.zeros((nc, down.shape[1]), device=down.device, dtype=_F32)
    for s in slot[:nc].t():
        m = (s >= 0) & (s < down.shape[0])
        ref[m] += down[s[m]].float()
    return ref


class Ernie55FusedMoeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not T.cuda.is_available() or not dgw.has_deep_gemm():
            raise unittest.SkipTest("CUDA + DeepGEMM required")
        cls.device = T.device("cuda:0")

    def tearDown(self):
        gc.collect(), T.cuda.empty_cache()

    @classmethod
    def tearDownClass(cls):
        _clr_gloo(), lmod._SHARED_DECODE_WORKSPACES.clear()
        lmod._RETAINED_CAPTURED_DECODE_WORKSPACES.clear(), gc.collect()
        T.cuda.is_available() and (T.cuda.synchronize(cls.device), T.cuda.empty_cache())

    def _rn(self, *sh, dt=_BF, g=None):
        return T.randn(sh, device=self.device, dtype=dt, generator=g)

    def _rws(self, E, H, w_sc, r_off):
        w01 = (self._rn(2 * E, H) * w_sc).float()
        lw = {ErnieW.ernie_router_w: w01[:E], ErnieW.ernie_router_w1: w01[E:]}
        lw[ErnieW.ernie_router_bias] = self._rn(E, dt=_F32) * 0.1
        lw[ErnieW.ernie_router_rho] = T.rand(E, device=self.device) + r_off
        return lw

    def _fp8_ord1(self, qc, qr, ign_sz=False):
        qu, ru = qc.view(_U8).to(_I32), qr.view(_U8).to(_I32)
        o_ = lambda u: T.where((u & 0x7F) == 0, 0, T.where(u >= 0x80, -(u & 0x7F), u))
        assert int((o_(qu) - o_(ru)).abs().max()) <= 1
        df = qu != ru
        df = df & ~(((qu & 0x7F) == 0) & ((ru & 0x7F) == 0)) if ign_sz else df
        assert int(df.sum()) <= 8

    def _cg(self, w, cap_fn, mut_fn, ver_fn):
        sync = lambda: T.cuda.synchronize(self.device)
        [cap_fn() for _ in range(w)]
        sync()
        g = T.cuda.CUDAGraph()
        with T.cuda.graph(g):
            cap = cap_fn()
        mut_fn()
        g.replay(), sync()
        ver_fn(cap, g), sync(), g.reset()

    def _disp_eq(self, g, r):
        assert _u8eq(g[0], r[0]) and T.equal(g[1], r[1]) and T.equal(g[2], r[2])
        assert g[1].stride() == r[1].stride() and T.equal(g[3], r[3])

    def _chk_q(self, qo, so, ra, e8, pk, chk_sh=True):
        rq, rsf = _ref_q128(ra, e8m0=e8)
        rp = pk(rsf)
        assert (not chk_sh) or (so.shape, so.stride()) == (rp.shape, rp.stride())
        if e8:
            assert T.equal(so, rp) and _u8eq(qo, rq)
        else:
            _close(so, rp, rtol=1e-6, atol=1e-7)
        dq = _deq128(qo, so)
        assert not T.isnan(dq).any()
        assert ra.norm().item() == 0 or _cs(dq, ra) > 0.999

    def test_a_router_parity_e512_k10(self):
        T.manual_seed(2026)
        E, H, tk = 512, 4096, 10
        lw = self._rws(E, H, 1.0 / math.sqrt(H), 2.5)
        rr = emoe.ErnieSplitFeatureRouter(lw)
        fr = fmm.ErnieFusedSplitFeatureRouter(lw, topk=tk, topk_norm=True)
        lg = self._rn(257, 2 * E, dt=_F32)
        pre, ire = rr.routing(T.sigmoid(lg[:, :E]) + T.sigmoid(lg[:, E:]), tk, True)
        rfn = fmm.fused_split_feature_route_from_logits
        b_, r_ = lw[ErnieW.ernie_router_bias], lw[ErnieW.ernie_router_rho]
        for ts in (False, True):
            pc, ic = rfn(lg, b_, r_, topk=tk, topk_norm=True, use_two_stage=ts)
            assert ic.dtype == _I32 and T.equal(ic.to(_I64), ire)
            _close(pc, pre, rtol=1e-6, atol=1e-6)
        for L in (1, 16, 300, 1024):
            x = self._rn(L, H)
            pr, ir = rr.routing(rr.gating(x), topk=tk, topk_norm=True)
            pf, if_ = fr(x)
            assert (pf.shape, if_.shape) == ((L, tk), (L, tk))
            assert (pf.dtype, if_.dtype) == (_F32, _I32)
            assert (if_.to(_I64) == ir).float().mean().item() > 0.999
            m = (if_.to(_I64) == ir).all(-1)
            m.any() and _close(pf[m], pr[m], rtol=1e-5, atol=1e-5)

    def test_b_situ_quant_parity_and_no_m_specialization(self):
        from deep_gemm.utils import layout as dgl

        dev, e8 = self.device, dgw.is_deep_gemm_e8m0_used()
        pk_u = dgl.get_mn_major_tma_aligned_packed_ue8m0_tensor
        pk = pk_u if e8 else dgl.get_mn_major_tma_aligned_tensor
        T.manual_seed(42)
        c0, k2d = None, sqt._situ_glu_prob_fp8_quant_2d_kernel
        f2d = fmm.fused_situ_glu_prob_fp8_quant_contiguous
        for mr in (1, 5, 7, 16, 33, 64, 128, 300):
            gu, pr = self._rn(mr, 4096), T.rand(mr, device=dev) * 0.5
            if mr >= 16:
                pr[-4:], gu[-4:] = 0.0, float("nan")
            qo, so = f2d(gu, pr, beta=4.0, beta_lin=25.0)
            c0 = sf.triton_cache_size(k2d) if c0 is None else c0
            ra = _ref_situ(T.where(T.isnan(gu), T.zeros_like(gu), gu), pr, 4.0, 25.0)
            self._chk_q(qo, so, ra, e8, pk)
        assert sf.triton_cache_size(k2d) == c0
        gu3, pr3 = self._rn(16, 128, 4096), T.rand((16, 128), device=dev)
        mv = [0, 1, 0, 5, 16, 33, 64, 128, 0, 2, 7, 19, 0, 48, 99, 12]
        mm_ = T.tensor(mv, device=dev, dtype=_I32)
        fmk = fmm.fused_situ_glu_prob_fp8_quant_masked
        for bl in (25.0, None):
            q3, s3 = fmk(gu3, pr3, mm_, beta=4.0, beta_lin=bl)
            ra3 = _ref_situ(gu3, pr3, 4.0, bl)
            rq3, rsf3 = _ref_q128(ra3, e8m0=e8)
            rp3 = pk(rsf3)
            assert (s3.shape, s3.stride()) == (rp3.shape, rp3.stride())
            for e in range(16):
                vm = int(mm_[e].item())
                if vm > 0:
                    if e8:
                        assert T.equal(s3[e, :vm], rp3[e, :vm])
                        self._fp8_ord1(q3[e, :vm], rq3[e, :vm])
                    else:
                        _close(s3[e, :vm], rp3[e, :vm], rtol=1e-6, atol=1e-7)
                        assert _cs(_deq128(q3[e, :vm], s3[e, :vm]), ra3[e, :vm]) > 0.999
        dgu = self._rn(64, 2 * 14336)
        qd, sd_ = fmm.fused_situ_glu_fp8_quant(dgu, beta=4.0, beta_lin=25.0)
        self._chk_q(qd, sd_, _ref_situ(dgu, None, 4.0, 25.0), e8, pk, False)

    @T.inference_mode()
    def test_c_h_latent_moe_aligned_and_inter960_parity_and_consume(self):
        dev, sm90 = self.device, T.cuda.get_device_capability(self.device)[0] == 9
        esc = _I32 if dgw.is_deep_gemm_e8m0_used() else _F32

        def run_par(a_, eg_, fs_, cases, seed, full):
            ws = (eg_.experts_w1, eg_.experts_w2, eg_.experts_w3)
            ss = (eg_.experts_w1_s, eg_.experts_w2_s, eg_.experts_w3_s)
            dqe = tuple(sf.dequant_experts(w, s, _BF) for w, s in zip(ws, ss))
            bt, bl = a_.activation_situ_beta, a_.activation_situ_linear_beta
            T.manual_seed(seed)
            for L, dec in cases:
                x, tk = self._rn(L, a_.dim), a_.n_activated_experts
                pr, ir = eg_.router.routing(eg_.router.gating(x), tk, topk_norm=True)
                ref, orc = eg_(x), _fp32_oracle(eg_, dqe, x, pr, ir)
                rep = fs_(x, dec, (pr, ir))
                assert not T.isnan(rep).any()
                co_, cb = _cs(rep, orc), _cs(rep, ref)
                if full:
                    zf, zs, shg, _, _ = fs_.project_input_and_route(x, (pr, ir))
                    assert _cs(_deq128(zf, zs), eg_.fc1_latent(x)) > 0.999
                    pb = self._rn(L, a_.moe_latent_size)
                    sgu = T.cat([eg_.shared_w1(x), eg_.shared_w3(x)], -1)
                    shr = _ref_situ(sgu, None, bt, bl).to(_BF)
                    pref = eg_.fc2_latent(eg_.latent_norm(pb)) + eg_.shared_w2(shr)
                    assert _cs(fs_.forward_post_routed(pb, shg), pref) > 0.999
                    ro, rb = sf.rel_l2(rep, orc), sf.rel_l2(rep, ref)
                    assert co_ > (0.9995 if sm90 else 0.9999)
                    assert ro < (0.032 if sm90 else 0.015)
                    assert abs(cb - _cs(orc, ref)) < 3e-4 and cb > 0.9978 and rb < 0.068
                    e2 = fs_(x, dec)
                    assert _cs(e2, orc) > 0.9995 and _cs(e2, ref) > 0.9975
                else:
                    assert co_ > (0.9990 if sm90 else 0.9998) and cb > 0.9975

        a = _mk_args()
        lw = _build_ernie55_moe_weights(a, dev, 77)
        eg, fs = emoe.ErnieLatentMoe(a, lw), fmm.ErnieFusedLatentMoe(a, lw)
        assert (fs.w13_weight.dtype, fs.w2_weight.dtype) == (_FP8, _FP8)
        assert (fs.w13_scale.dtype, fs.w2_scale.dtype) == (esc, esc)
        assert fs.fc1_shared_w13_w.shape == (6144, 4096)
        assert fs.fc2_shared_w2_w.shape == (4096, 4096)
        run_par(a, eg, fs, ((300, False), (1, True), (16, True)), 99, True)
        x16 = self._rn(16, a.dim)
        assert _cs(fs(x16, False), fs(x16, True)) > 0.99999
        del eg, fs, lw
        kw9 = {"dim": 2048, "moe_latent_size": 1024, "moe_inter_dim": 960}
        a9 = _mk_args(**kw9, n_routed_experts=32, n_activated_experts=6)
        lw9 = _build_ernie55_moe_weights(a9, dev, 960)
        e9 = emoe.ErnieLatentMoe(a9, lw9).eval()
        flw_ = fmm.ErnieFusedLatentMoe.from_layer_weights
        f9 = flw_(dict(lw9), a9, consume_weights=False).eval()
        assert (f9.moe_inter_dim, f9.moe_inter_dim_padded) == (960, 1024)
        assert f9.w13_weight.shape == (32, 2048, 1024)
        assert f9.w2_weight.shape == (32, 1024, 960)
        assert f9.fc1_shared_w13_w.shape == (3072, 2048)
        run_par(a9, e9, f9, ((96, False), (1, True), (12, True)), 9601, False)
        lwc = {k: v.clone() for k, v in lw9.items()}
        mc = flw_(lwc, a9, consume_weights=True).eval()
        x12 = self._rn(12, a9.dim)
        assert len(lwc) == 0 and T.equal(mc(x12, True), f9(x12, True))
        sx, xm, eq = self._rn(8, a9.dim), self._rn(8, a9.dim), self.assertTrue
        ver = lambda y, _: eq(T.equal(y.clone(), mc(xm, True)))
        self._cg(2, lambda: mc(sx, True), lambda: sx.copy_(xm), ver)

    @T.inference_mode()
    def test_d_e_g_ep_partition_cudagraph_and_ws_guards(self):
        dev, a = self.device, _mk_args()
        flw = _build_ernie55_moe_weights(a, dev, 314)
        ep1, rks = _mk_m(a, flw), _slice_ep(a, flw, 4)
        T.manual_seed(2718)
        for L, dec in ((128, False), (16, True)):
            x = self._rn(L, a.dim)
            ref, (o4, ps) = ep1(x, dec), _run_ep_rep(rks, x, dec)
            oh = rks[0](x, dec, routed_reduce_fn=lambda r0, ps=ps: r0 + sum(ps[1:]))
            assert T.equal(o4, oh) and _cs(o4, ref) > 0.99999
            assert sf.rel_l2(o4, ref) < 1e-3
        xdp = self._rn(128, a.dim)
        xsh = list(xdp.chunk(4, 0))
        for dec in (False, True):
            pj = [m.project_input_and_route(xs) for m, xs in zip(rks, xsh)]
            az = T.cat([p[0] for p in pj], 0)
            as_ = _alc(dev, az.shape[0], az.shape[1], rks[0].scale_ue8m0)
            [as_[i * 32 : (i + 1) * 32].copy_(p[1]) for i, p in enumerate(pj)]
            ap, ai = T.cat([p[3] for p in pj], 0), T.cat([p[4] for p in pj], 0)
            rt = sum(m.forward_routed_experts(az, as_, ap, ai, dec) for m in rks)
            fp_ = lambda i, m, p: m.forward_post_routed(rt[i * 32 : (i + 1) * 32], p[2])
            outs = [fp_(i, m, p) for i, (m, p) in enumerate(zip(rks, pj))]
            assert _cs(T.cat(outs, 0), ep1(xdp, dec)) > 0.99999
        for m in (ep1, rks[1]):
            for B in (1, 16):
                sx, x1 = self._rn(B, a.dim), self._rn(B, a.dim)
                x2 = self._rn(B, a.dim) * 1.7

                def ver(so, g, _m=m, _sx=sx, _x1=x1, _x2=x2):
                    r1 = so.clone()
                    assert T.equal(r1, _m(_x1, True))
                    _sx.copy_(_x2)
                    g.replay()
                    assert T.equal(so, _m(_x2, True)) and not T.equal(r1, so)

                cap_f = lambda _m=m, _sx=sx: _m(_sx, True)
                self._cg(3, cap_f, lambda _sx=sx, _x1=x1: _sx.copy_(_x1), ver)
        del ep1, rks, flw
        a64 = _mk_args(n_routed_experts=64, n_activated_experts=8)
        lw64 = _build_ernie55_moe_weights(a64, dev, 2026)
        ep164, r8 = _mk_m(a64, lw64).eval(), _slice_ep(a64, lw64, 8)
        assert not r8[0]._should_use_decode(65536, True)
        assert r8[0]._should_use_decode(16, True)
        w0 = r8[0]._get_decode_workspace(dev, 128)
        assert w0 is r8[1]._get_decode_workspace(dev, 128)
        r8[0]._decode_workspaces.clear(), T.cuda.synchronize(dev)
        with T.profiler.profile(activities=[T.profiler.ProfilerActivity.CUDA]) as prof:
            ws = r8[0]._get_decode_workspace(dev, 128)
            T.cuda.synchronize(dev)
        dtg = T.autograd.DeviceType.CUDA
        is_b = lambda n: "at::native" in n.lower() or "elementwise" in n.lower()
        assert not [e for e in prof.events() if e.device_type == dtg and is_b(e.name)]
        assert int(ws.masked_m.abs().max()) == 0
        assert float(ws.probs_masked.abs().max()) == 0.0
        xb = self._rn(2560, a64.dim)
        assert _cs(_run_ep_rep(r8, xb, True)[0], ep164(xb, False)) > 0.99999

    @T.inference_mode()
    def test_i_dp_ep_dispatcher_multirank_eager_and_cudagraph(self):
        dev, ep, a = self.device, 4, _mk_args(n_routed_experts=32)
        lw1 = _build_ernie55_moe_weights(a, dev, 540)
        lw2 = _build_ernie55_moe_weights(a, dev, 550)
        ref1, ref2 = _mk_m(a, lw1), _mk_m(a, lw2)
        [ref1(self._rn(n, a.dim), d) for n, d in ((4, True), (128, False))]
        T.cuda.synchronize(dev)
        hub, rds, rm1, rm2 = _EpHub(ep), [], [], []
        dkw = {"max_generate_batch_size": 16, "max_q_len": 2}
        for r in range(ep):
            ra = copy.copy(a)
            ra.ep_size, ra.ep_rank = ep, r
            dp = _mk_dp(ep, r, a, dev, **dkw, comm_override=hub.rank_comm(r))
            m1, m2 = _mk_m(ra, lw1, ep, r, dp), _mk_m(ra, lw2, ep, r, dp)
            [m.ensure_decode_workspace(dev, 128) for m in (m1, m2)]
            dp._get_fixed_workspace(dev, 16)
            [lst.append(v) for lst, v in ((rds, dp), (rm1, m1), (rm2, m2))]

        def run4(cts, cg, fpad, dec, sd):
            g = T.Generator(dev).manual_seed(sd)
            xa = self._rn(sum(cts), a.dim, dt=_F32, g=g).bfloat16()
            sps, o1, o2 = list(T.split(xa, cts, 0)), [None] * ep, [None] * ep

            def w(r):
                assert hub.lock.acquire(timeout=60.0)
                try:
                    rds[r].begin_step(cts[r], is_cuda_graph=cg, fixed_pad_tokens=fpad)
                    y1 = rds[r].forward_moe(rm1[r], sps[r], is_decode=dec)
                    o1[r], o2[r] = y1, rds[r].forward_moe(rm2[r], y1, is_decode=dec)
                except BaseException:
                    hub._b1.abort(), hub._b2.abort()
                    raise
                finally:
                    rds[r]._in_step and rds[r].end_step()
                    hub.lock.release()

            _run_threads(ep, w)
            return o1, o2, xa

        bw = T.cuda.get_device_capability(dev)[0] >= 10
        ctol, t1 = (0.9995 if bw else 0.9999), (4e-3 if bw else 1e-3)
        hub.i64_ag = 0
        o1e, o2e, xae = run4([3, 1, 7, 0], False, None, False, 5501)
        assert (hub.i64_ag, o1e[3].shape, o2e[3].shape) == (1, (0, a.dim), (0, a.dim))
        d0 = rds[0]._dynamic_workspaces[dev]
        assert d0.cap_pad_m >= 7 and rds[0]._get_dynamic_workspace(dev, 5) is d0
        c1e, c2e = T.cat(o1e, 0), T.cat(o2e, 0)
        sp0 = lambda x: [s for s in T.split(x, [3, 1, 7, 0]) if s.shape[0]]
        rsp = lambda m, x: T.cat([m(s, False) for s in sp0(x)], 0)
        r1p, r1e = rsp(ref1, xae), ref1(xae, False)
        assert _mdiff(c1e, r1p) < 1e-3 and _mdiff(c2e, rsp(ref2, r1p)) < 1e-3
        assert _ok_close(c1e, r1e, t1, ctol)
        assert _ok_close(c2e, ref2(r1e, False), 2e-2 if bw else 1e-3, ctol)
        zf, zs, shv, pr, ti = ref1.project_input_and_route(xae)
        wrp = [m.forward_routed_experts(zf, zs, pr, ti, False) for m in rm1]
        z0_ = T.zeros_like(shv)
        fpr = lambda r: rm1[r].forward_post_routed(wrp[r], shv if r == 0 else z0_)
        wrg = sum(fpr(r) for r in range(ep))
        assert _mdiff(wrg, r1e) > 5e-2 and _cs(wrg, r1e) < 0.98
        hub.i64_ag = 0
        o1f, o2f, xaf = run4([4, 1, 8, 1], True, 16, True, 5502)
        r1f = ref1(xaf, True)
        assert hub.i64_ag == 0 and _ok_close(T.cat(o1f, 0), r1f, t1, ctol)
        assert _ok_close(T.cat(o2f, 0), ref2(r1f, True), 8e-3 if bw else 1e-3, ctol)
        ws0 = rds[0]._get_fixed_workspace(dev, 16)
        assert ws0.recv_z_scale.shape == (64, rds[0].scale_cols)
        assert ws0.recv_z_scale.stride() == (1, 64)
        kp, ku = dmod._dp_ep_pack_dispatch_kernel, dmod._dp_ep_unpack_coalesced_kernel
        assert sf.triton_cache_size(kp) == 1 == sf.triton_cache_size(ku)

        def pack(r, xr):
            zfr, zsr, _, prr, tir = rm1[r].project_input_and_route(xr)
            w = rds[r]._get_fixed_workspace(dev, 16)
            pb = (w.send_z_fp8, w.send_z_scale, w.send_probs, w.send_indices)
            rds[r]._pack_send_buffers(zfr, zsr, prr, tir, *pb, xr.shape[0], 16)
            return tuple(t.clone() for t in (pb[0].view(_U8), *pb[1:]))

        spf = list(T.split(xaf, [4, 1, 8, 1], 0))
        g9 = T.Generator(dev).manual_seed(5599)
        x0m = self._rn(4, a.dim, dt=_F32, g=g9).bfloat16()
        pk = {0: pack(0, x0m), **{r: pack(r, spf[r]) for r in (1, 2, 3)}}
        pz, ps, pp, pi = ({r: pk[r][i] for r in (1, 2, 3)} for i in range(4))
        cat_k = lambda i: T.cat([pk[r][i] for r in range(ep)], 0)
        fz, fp, fi, rs0 = cat_k(0).view(_FP8), cat_k(2), cat_k(3), ws0.recv_z_scale
        rds[0]._unpack_dispatch(cat_k(1), rs0)
        pro = [m.forward_routed_experts(fz, rs0, fp, fi, True) for m in rm1]
        gpc = _peer_comm(ep, 0, (pz, ps, pp, pi), pro)
        gd = _mk_dp(ep, 0, a, dev, comm_override=gpc)
        gd._get_fixed_workspace(dev, 16)
        gm = _mk_m(rm1[0].args, lw1, ep, 0, gd)
        gm.ensure_decode_workspace(dev, 128)
        sx0 = spf[0].clone()
        bs_g = lambda: gd.begin_step(4, is_cuda_graph=True, fixed_pad_tokens=16)
        fg_ = lambda: gd.forward_moe(gm, sx0, is_decode=True)
        gstep = lambda: (bs_g(), fg_(), gd.end_step())[1]

        def chk(gy, _g):
            ry = gy.clone()
            assert _mdiff(ry, gstep()) == 0.0
            assert _ok_close(ry, ref1(T.cat([x0m, *spf[1:]], 0), True)[:4], t1, ctol)

        self._cg(2, gstep, lambda: sx0.copy_(x0m), chk)

    @T.inference_mode()
    def test_j_dp_ep_cpu_process_group_and_pg_resolution(self):
        dev, wi = self.device, dist.is_initialized()
        if not wi:
            u = f"tcp://127.0.0.1:{sf.find_free_port()}"
            dist.init_process_group("gloo", init_method=u, rank=0, world_size=1)
        gpg, dp_cls, po = None, fmm.ErnieDpEpDispatcher, mock.patch.object
        try:
            gpg = dist.new_group(ranks=[0], backend="gloo")
            dp = dp_cls(4, 0, 2048, 10, cpu_process_group=gpg, device=dev)
            ok = dp._cpu_group is gpg and dp._cpu_n_buf.device.type == "cpu"
            assert ok and dp._cpu_n_buf.dtype == _I64 and dp._symm_ag is None
            bs = lambda n: dp.begin_step(n, is_cuda_graph=False)
            st_ = lambda n: (bs(n), dp._step_pad_tokens, dp.end_step())[1]
            st_(5)
            T.cuda.synchronize(dev)
            pa = T.profiler.ProfilerActivity
            with T.profiler.profile(activities=[pa.CPU, pa.CUDA]) as prof:
                p19, p0 = st_(19), st_(0)
                T.cuda.synchronize(dev)
            evs, dtg = list(prof.events()), T.autograd.DeviceType.CUDA
            cns = [e.name for e in evs]
            assert (p19, p0, [e for e in evs if e.device_type == dtg]) == (19, 1, [])
            assert any("allreduce" in n.lower() for n in cns)
            forb = ("cudamemcpy", "cudamemset", "cudalaunchkernel")
            assert not [n for n in cns if any(t in n.lower() for t in forb)]
        finally:
            _clr_gloo(), gc.collect(), T.cuda.synchronize(dev)
            if not wi and dist.is_initialized():
                gpg is not None and dist.destroy_process_group(gpg)
                dist.destroy_process_group()
        spg = mock.MagicMock(spec=dist.ProcessGroup)
        stg = mock.MagicMock(spec=dist.ProcessGroup)
        dmod._STAGE_GLOO_GROUPS.clear()
        ct_ = dmod.collective_torch
        try:
            with po(dist, "is_initialized", return_value=True):
                with (
                    po(dist, "get_world_size", return_value=4),
                    po(dist, "new_group", return_value=spg) as mng,
                    po(ct_, "_get_group", return_value=stg),
                ):
                    dm, dt = [dp_cls(4, 0, 2048, 10, device=dev) for _ in range(2)]
                    mng.assert_called_once_with(ranks=[0, 1, 2, 3], backend="gloo")
                    assert dm._cpu_group is spg and dt._cpu_group is spg
                    assert dm.process_group is stg and dm._symm_ag is None
                with po(dist, "get_world_size", return_value=8):
                    assert dmod._get_or_create_stage_gloo_group(4) is None
            bi, bo, cv, rm = threading.Barrier(4), threading.Barrier(4), [0] * 4, [0]

            def mar(t, op=None, group=None):
                assert (t.device.type, t.dtype, op) == ("cpu", _I64, dist.ReduceOp.MAX)
                assert group is spg
                cv[threading.current_thread()._ep_rank] = int(t[0].item())
                bi.wait() == 0 and rm.__setitem__(0, max(cv))
                bo.wait()
                t[0] = rm[0]

            mk_ = lambda r: dp_cls(4, r, 2048, 10, cpu_process_group=spg, device=dev)
            ds4 = [mk_(r) for r in range(4)]
            with po(dist, "all_reduce", side_effect=mar):
                for cts, ep_ in (([3, 1, 9, 0], 9), ([0, 0, 0, 0], 1)):
                    obs = [0] * 4

                    def rfn(r, _c=cts):
                        threading.current_thread()._ep_rank = r
                        try:
                            ds4[r].begin_step(_c[r], is_cuda_graph=False)
                            obs[r] = ds4[r]._step_pad_tokens
                            ds4[r].end_step()
                        except BaseException:
                            bi.abort(), bo.abort()
                            raise

                    _run_threads(4, rfn, 15.0)
                    assert obs == [ep_] * 4
        finally:
            _clr_gloo()

    @T.inference_mode()
    def test_k_nvlink_packed_ag_ar_combine_and_psum_prefill(self):
        dev, ep, lat, tk, pm, ln = self.device, 4, 2048, 10, 8, 5
        mnvl, rcm = _MockNvl(ep), _ref_comm(ep, 1)
        dn = fmm.ErnieDpEpDispatcher(ep, 1, lat, tk, device=dev)
        dr = fmm.ErnieDpEpDispatcher(ep, 1, lat, tk, comm_override=rcm, device=dev)
        g, q128 = T.Generator(device=dev).manual_seed(7711), sqt.fp8_group_quant_1x128
        zf, zs = q128(self._rn(ln, lat, g=g), scale_ue8m0=dn.scale_ue8m0)
        pr = T.rand((ln, tk), device=dev, generator=g)
        ti = T.randint(0, 512, (ln, tk), device=dev, dtype=_I32, generator=g)
        rr = self._rn(ep * pm, lat, dt=_F32, g=g)
        bs = lambda d: d.begin_step(ln, is_cuda_graph=True, fixed_pad_tokens=pm)
        ct_ = dmod.collective_torch
        with mock.patch.object(ct_, "get_nvlink_comm", return_value=mnvl):
            [bs(d) for d in (dn, dr)]
            no, ro = dn.dispatch(zf, zs, pr, ti), dr.dispatch(zf, zs, pr, ti)
            assert (mnvl.ag_packed_calls, rcm.ag) == (1, 4)
            self._disp_eq(no, ro)
            rc = dr.combine(rr, ro[4])
            assert mnvl.ar_calls == 0 and T.equal(dn.combine(rr, no[4]), rc)
            assert mnvl.ar_calls == 1
            [d.end_step() for d in (dn, dr)]
            dn._step_is_fixed, dn._step_local_tokens = False, ln
            dn._step_pad_tokens, dn._step_valid_tokens, dn._in_step = pm, ep * ln, True
            do = dn.dispatch(zf, zs, pr, ti)
            assert mnvl.ag_packed_calls == 2 and T.equal(dn.combine(rr, do[4]), rc)
            self._disp_eq(do, ro)
            dn.end_step()
            bs(dn)
            d_ = lambda r: (*r[:4], dn.combine(rr, r[4]))
            nstep = lambda: d_(dn.dispatch(zf, zs, pr, ti))

            def nmut():
                z2, s2 = q128(self._rn(ln, lat, g=g), scale_ue8m0=dn.scale_ue8m0)
                zf.view(_U8).copy_(z2.view(_U8)), zs.copy_(s2)
                pr.uniform_(0.1, 0.9), ti.random_(0, 512), rr.normal_()

            def nchk(cap, _g):
                bs(dr)
                eo = dr.dispatch(zf, zs, pr, ti)
                self._disp_eq(cap, eo)
                assert T.equal(cap[4], dr.combine(rr, eo[4]))
                dr.end_step()

            try:
                self._cg(1, nstep, nmut, nchk)
            finally:
                dn.end_step()
        a = _mk_args(n_routed_experts=64, n_activated_experts=8)
        m0 = _slice_ep(a, _build_ernie55_moe_weights(a, dev, 2029), 8, True)[0]
        zf, zs, _, pr, _ = m0.project_input_and_route(self._rn(2560, a.dim))
        r16 = T.full((2560, 8), 16, device=dev, dtype=_I32)
        er_ = m0.forward_routed_experts(zf, zs, pr, r16, False)
        assert float(er_.abs().max()) == 0.0
        if T.cuda.get_device_capability(dev)[0] in (9, 10):
            with _forbid_cuda_item("Unexpected CUDA .item() in EP prefill!"):
                ri = T.randint(0, 64, (2560, 8), device=dev, dtype=_I32)
                m0.forward_routed_experts(zf, zs, pr, ri, False)

    @T.inference_mode()
    def test_l_mxfp4_sm100_fail_fast_guard(self):
        from rtp_llm.models_py.kernels.cuda import quant_layouts as ql

        dev = self.device
        kw = {"dim": 512, "moe_latent_size": 256, "moe_inter_dim": 256}
        kw.update({"n_routed_experts": 8, "n_activated_experts": 2})
        a = _mk_args(**kw, expert_weight_dtype="mxfp4")
        lwb = _build_ernie55_moe_weights(a, dev, 7001)
        E, lat, it = a.n_routed_experts, a.moe_latent_size, a.moe_inter_dim
        sp = (("w1", it, lat), ("w3", it, lat), ("w2", lat, it))

        def synth(d):
            lw = {k: v.to(d) for k, v in lwb.items()}
            for nm, o, k in sp:
                wk, sk = _WV[f"ernie_routed_{nm}_w"], _WV[f"ernie_routed_{nm}_s"]
                lw[wk] = T.zeros((E, o, k // 2), device=d, dtype=T.int8)
                lw[sk] = T.ones((E, o, k // ql.FP4_BLOCK), device=d)
            return lw

        lwc, po = synth(dev), mock.patch.object
        g1 = ((12, 0), True, r"SM100/SM103.*arch_major == 10.*sm_120")
        g2 = ((9, 0), False, r"SM100/SM103.*arch_major == 10.*sm_90")
        for cap, e8, pat in (g1, g2):
            with (
                po(T.cuda, "get_device_capability", return_value=cap),
                po(lmod, "is_deep_gemm_e8m0_used", return_value=e8),
                self.assertRaisesRegex(RuntimeError, pat),
            ):
                fmm.ErnieFusedLatentMoe(a, lwc)
        with self.assertRaisesRegex(RuntimeError, r"CUDA SM100/SM103"):
            fmm.ErnieFusedLatentMoe(a, synth(T.device("cpu")))
        if T.cuda.get_device_capability(dev)[0] == 10:
            g, lwr = T.Generator(device=dev).manual_seed(7002), dict(lwb)
            q4 = ql.quantize_moe_weight_to_fp4_ue8m0
            for nm, o, k in sp:
                wk, sk = _WV[f"ernie_routed_{nm}_w"], _WV[f"ernie_routed_{nm}_s"]
                w = (self._rn(E, o, k, dt=_F32, g=g) / math.sqrt(k)).bfloat16()
                lwr[wk], lwr[sk] = q4(w, ql.FP4_BLOCK)
            mf = fmm.ErnieFusedLatentMoe(a, lwr).eval()
            yp = mf(self._rn(300, a.dim), False)
            assert mf.is_mxfp4_routed and not T.isnan(yp).any()
            assert float(yp.abs().max()) > 0.0
            xd = self._rn(16, a.dim)
            yd = mf(xd, True)
            mf.decode_threshold = 0
            assert (not T.isnan(yd).any()) and _cs(yd, mf(xd, False)) > 0.9999

    @T.inference_mode()
    def test_m_n_psum_probe_zero_sync_and_triton_no_recompile(self):
        dev = self.device

        def sw(a, b, d, gl, use_psum_layout=False, expected_m_for_psum_layout=None):
            pass

        def swo(a, b, d, gl):
            """Mentions use_psum_layout and expected_m_for_psum_layout only in doc."""

        sw.__doc__, ps_ = "", lmod._callable_supports_psum_layout
        assert ps_(sw, dev) and not ps_(swo, dev)
        maj = T.cuda.get_device_capability(dev)[0]
        with _override_psum((False, None), (False, None)):
            if maj in (9, 10):
                assert lmod._get_deepgemm_psum_grouped_fn(dev) is not None
            if maj == 10:
                assert lmod._get_deepgemm_fp8_fp4_psum_grouped_fn(dev) is not None
        a64 = _mk_args(n_routed_experts=64, n_activated_experts=8)
        lw64 = _build_ernie55_moe_weights(a64, dev, 8001)
        ep1, r8 = _mk_m(a64, lw64).eval(), _slice_ep(a64, lw64, 8)
        xb = self._rn(2560, a64.dim)
        ref = ep1(xb, False)
        with _override_psum(fp8=(True, None)), _forbid_cuda_item("non-PSUM .item()"):
            o8, ps = _run_ep_rep(r8, xb, False)
            z0, s0, _, p0, i0 = r8[0].project_input_and_route(xb)
            ri = T.full((2560, 8), 16, device=dev, dtype=_I32)
            em_ = r8[0].forward_routed_experts(z0, s0, p0, ri, False)
            ch0 = r8[0]._execute_routed_prefill_chunked(z0, s0, p0, i0, 700)
        assert float(em_.abs().max()) == 0.0
        assert _cs(ch0, ps[0]) > 0.99999 and _cs(o8, ref) > 0.99999
        a512 = _mk_args()
        m8 = _mk_m(a512, _build_ernie55_moe_weights(a512, dev, 8801, 64), 8, 1).eval()

        def no_rc(ks, fn, lbl):
            b = {k: sf.triton_cache_size(v) for k, v in ks.items()}
            fn(), T.cuda.synchronize(dev)
            assert all(sf.triton_cache_size(v) == b[k] for k, v in ks.items()), lbl

        p0 = "_prefill_count_and_offset_kernel _prefill_expert_layout_kernel "
        p1 = "_prefill_init_m_indices_and_pad_kernel _prefill_scatter_tokens_kernel "
        s0 = "_situ_glu_prob_fp8_quant_2d_kernel _fp8_group_quant_2d_kernel "
        pk = _kmap(lmod, p0 + p1 + "_gather_sum_routed_kernel")
        pk.update(_kmap(sqt, s0 + "_rmsnorm_fp8_quant_2d_kernel"))
        [m8(self._rn(tw, 4096), False) for tw in (260, 600)]
        T.cuda.synchronize(dev)
        pf_ts = (257, 260, 272, 289, 300, 320, 512, 600)
        no_rc(pk, lambda: [m8(self._rn(t, 4096), False) for t in pf_ts], "pf")
        m8(self._rn(105, 4096), True), T.cuda.synchronize(dev)
        d0 = "_decode_deterministic_layout_kernel _decode_scatter_tokens_kernel "
        smk = sqt._situ_glu_prob_fp8_quant_masked_kernel
        dk = {**_kmap(lmod, d0 + "_gather_sum_routed_kernel"), "sm": smk}
        dec_bs = (105, 112, 113, 128, 129, 144, 150, 160)
        no_rc(dk, lambda: [m8(self._rn(b, 4096), True) for b in dec_bs], "dec")
        mms = T.ones(16, device=dev, dtype=_I32)
        fmk = fmm.fused_situ_glu_prob_fp8_quant_masked
        rm = lambda m: fmk(self._rn(16, m, 4096), T.rand((16, m), device=dev), mms)
        rm(16), T.cuda.synchronize(dev)
        ms_ = (1, 5, 7, 16, 33, 64, 128, 256)
        no_rc({"sm": smk}, lambda: [rm(m) for m in ms_], "sm")
        zf, zs, _, pr, ti = m8.project_input_and_route(self._rn(2560, 4096))
        with _override_psum(fp8=(True, None)):
            [m8.forward_routed_experts(zf, zs, pr, ti, False) for _ in range(3)]
            T.cuda.synchronize(dev)
            with _forbid_cuda_item("E=512 non-PSUM .item()"):
                m8.forward_routed_experts(zf, zs, pr, ti, False)
                T.cuda.synchronize(dev)

    @T.inference_mode()
    def test_o_router_aot_cuda_parity(self):
        dev, rfn = self.device, fmm.fused_split_feature_route_from_logits
        assert rtp_llm_ops is not None
        T.manual_seed(202611)
        for dt in (_F32, _BF):
            for E, tk in ((64, 8), (128, 10), (256, 10), (512, 10), (37, 5)):
                for tn in (True, False):
                    for L in (0, 1, 8, 65, 256):
                        lg = self._rn(L, 2 * E, dt=dt)
                        b, r = self._rn(E, dt=_F32) * 0.25, T.rand(E, device=dev) + 0.5
                        kw = {"topk": tk, "topk_norm": tn}
                        pt, it = rfn(lg, b, r, **kw, use_cuda_kernel=False)
                        pc, ic = rfn(lg, b, r, **kw, use_cuda_kernel=True)
                        assert (ic.dtype, pc.dtype) == (_I32, _F32) and T.equal(ic, it)
                        _close(pc, pt, rtol=1e-5, atol=1e-6)
        for E, tk in ((128, 10), (512, 10)):
            lt = T.zeros((16, 2 * E), device=dev)
            bt, rt = T.zeros(E, device=dev), T.ones(E, device=dev)
            pt, it = rfn(lt, bt, rt, topk=tk, use_cuda_kernel=False)
            pc, ic = rfn(lt, bt, rt, topk=tk, use_cuda_kernel=True)
            assert T.equal(ic, it)
            _close(pc, pt, rtol=1e-6, atol=1e-6)
        ws = self._rws(128, 4096, 0.02, 0.2)
        rr = emoe.ErnieSplitFeatureRouter(ws).to(dev)
        fr = fmm.ErnieFusedSplitFeatureRouter(ws, topk=10, topk_norm=True)
        x = self._rn(512, 4096)
        pr, ir = rr.routing(rr.gating(x), topk=10, topk_norm=True)
        pf, if_ = fr(x)
        _close(if_, ir.to(_I32), rtol=0, atol=0)
        _close(pf, pr.float(), rtol=1e-4, atol=1e-5)

    @T.inference_mode()
    def test_p_r_gather_sum_and_prefill_scatter_aot_parity(self):
        dev = self.device
        assert rtp_llm_ops is not None
        gs = rtp_llm_ops.ernie55_moe_gather_sum_routed
        sc = rtp_llm_ops.ernie55_moe_prefill_scatter_tokens
        T.manual_seed(202611)
        s0 = ((0, 2048, 10, 16), (17, 2048, 10, 64))
        s1 = ((512, 2048, 10, 1024), (1024, 1536, 12, 2048))
        for od in (_F32, _BF):
            for L, hd, tk, rs in s0 + s1:
                dn = self._rn(rs, hd)
                sl = T.randint(-3, rs + 2, (L, tk), device=dev, dtype=_I32)
                o = _em(dev, (L, hd), od)
                assert gs(dn, sl, o)
                _close(o, _ref_gs(dn, sl, L).to(od), rtol=1e-2, atol=1e-2)
        for rs, md in ((81920, "unif"), (220000, "skew")):
            dn = self._rn(rs, 2048)
            lo = -rs * 7 if md == "unif" else 0
            sl = T.randint(lo, rs, (65536, 10), device=dev, dtype=_I32)
            sl = T.where(sl < 0, -1, sl)
            if md == "skew":
                sl[:, 4:] = -1
            rt = _em(dev, (65536, 2048), _BF)
            assert gs(dn, sl, rt)
            _close(rt[:256], _ref_gs(dn, sl, 256).bfloat16(), rtol=0, atol=0)
        L, tk, K, el, mb = 65536, 10, 2048, 64, 220000
        zf = T.randint(-120, 120, (L, K), device=dev, dtype=T.int8).view(_FP8)
        zs, pr = _alc(dev, L, K), T.rand((L, tk), device=dev)
        vs = T.arange(L * tk, device=dev, dtype=_I32).view(L, tk)
        gid = (vs * 17) % (8 * el)
        lids, si = T.where(gid < el, gid, -1), vs // (8 * el)
        es = T.arange(el, device=dev, dtype=_I32) * 3200
        pz, ps = _em(dev, (mb, K)), _alc(dev, mb, K)
        pp, sr = _em(dev, (mb,), _F32), _em(dev, (L, tk), _I32)
        assert sc(zf, zs, pr, lids, si, es, pz, ps, pp, sr)
        l1, s1_, sr1 = lids[:128], si[:128], sr[:128]
        m_ = (l1 >= 0) & (l1 < el)
        dst = es[l1[m_]] + s1_[m_]
        assert (sr1[~m_] == -1).all() and T.equal(sr1[m_], dst)
        assert _u8eq(pz[dst], zf[m_.nonzero(as_tuple=True)[0]])
        _close(pp[dst], pr[:128][m_], rtol=0, atol=1e-6)

    @T.inference_mode()
    def test_q_situ_2d_and_masked_aot_cuda_parity(self):
        dev = self.device
        assert rtp_llm_ops is not None and rtp_llm_ops.ernie55_ensure_situ_lut_g(4.0)
        o2d = rtp_llm_ops.ernie55_situ_glu_prob_fp8_quant_2d
        omsk = rtp_llm_ops.ernie55_situ_glu_prob_fp8_quant_masked
        fq, t2 = fmm.fused_situ_glu_fp8_quant, (1e-10, True, 2048, 2048, False)
        r2d = lambda x, p, q, s, bl=25.0: o2d(x, p, None, q, s, 4.0, bl, *t2)
        T.manual_seed(202611)
        for L in (0, 1, 17, 512, 2048, 4096, 8192):
            for bl in (None, 8.0, 25.0):
                pj = self._rn(L, 6144)
                (bl is not None and L >= 1024) and pj[17, 2048:].fill_(20.0)
                sv = pj[:, 2048:]
                cr, sr = _em(dev, (L, 4096)), _alc(dev, L, 4096)
                cc, sc = T.empty_like(cr), _alc(dev, L, 4096)
                kw = {"beta": 4.0, "beta_lin": bl, "out_fp8": cr[:, 2048:]}
                kw.update({"out_scale": sr[:, 4:], "scale_ue8m0": True})
                fq(sv, **kw, up_col_offset=2048, size_n=2048)
                assert r2d(sv, None, cc[:, 2048:], sc[:, 4:], bl)
                assert L == 0 or _u8eq(cc[:, 2048:], cr[:, 2048:])
                assert L == 0 or T.equal(sc[:, 4:], sr[:, 4:])
        for L in (0, 1, 64, 3552, 8192, 40960):
            gu, pr = self._rn(L, 4096), T.rand(L, device=dev) * 0.5
            L > 0 and pr[:1].zero_()
            qr, sr = _em(dev, (L, 2048)), _alc(dev, L, 2048)
            qe, se = T.empty_like(qr), T.empty_like(sr)
            assert r2d(gu, pr, qr, sr) and r2d(gu, pr, qe, se)
            assert L == 0 or (_u8eq(qe, qr) and T.equal(se, sr))
        sh = (T.arange(4, device=dev, dtype=_I32) * 8).view(1, 1, 4)
        m1 = [0 if i % 3 == 0 else (i % 9) for i in range(64)]
        c_ = ((8, 16, 512, 512, [0, 3, 0, 7, 16, 1, 0, 20], 4.0, 25.0, 1),)
        c_ += ((64, 32, 2048, 2048, m1, 4.0, 25.0, 2),)
        c_ += ((64, 32, 2048, 2048, [0] * 64, 4.0, None, 1),)
        c_ += ((16, 8, 768, 1024, [1, 0, 5, 2] * 4, 4.0, 25.0, 2),)
        for el, mm, sn, uo, mv, bt, bl, em_ in c_:
            gu, pr = self._rn(el, mm, uo + sn) * 2.0, T.rand((el, mm), device=dev)
            pr[0, 0] = 0.0
            mmt = T.tensor(mv, device=dev, dtype=_I32)
            oq, os_ = _em(dev, (el, mm, sn)), _alm(dev, el, mm, sn)
            assert omsk(gu, pr, mmt, oq, os_, bt, bl, 1e-10, True, uo, sn, em_, False)
            ng, npk = sn // 128, (sn // 128 + 3) // 4
            for e in range(el):
                vm = min(max(int(mmt[e].item()), 0), mm)
                if vm > 0:
                    act = _ref_situ(gu[e, :vm], pr[e, :vm], bt, bl, up_off=uo, sn=sn)
                    rq, rsf = _ref_q128(act, eps=1e-10, e8m0=True)
                    ue = ((rsf.view(_I32) >> 23) & 0xFF).clamp(1, 254)
                    uep = F.pad(ue, (0, npk * 4 - ng)) if npk * 4 > ng else ue
                    es_ = (uep.view(vm, npk, 4) << sh).sum(-1).to(_I32)
                    assert T.equal(os_[e, :vm], es_)
                    self._fp8_ord1(oq[e, :vm], rq, True)
        guc, prc = self._rn(16, 32, 4096), T.rand((16, 32), device=dev)
        mmc = T.tensor([4, 0] * 8, device=dev, dtype=_I32)
        oqc, osc = _em(dev, (16, 32, 2048)), _alm(dev, 16, 32, 2048)
        oqe, ose = T.empty_like(oqc), _alm(dev, 16, 32, 2048)
        tm = (4.0, 25.0, 1e-10, True, 2048, 2048, 2, False)
        call_m = lambda q, s: omsk(guc, prc, mmc, q, s, *tm)

        def vcg(_c, _g):
            call_m(oqe, ose), T.cuda.synchronize(dev)
            assert T.equal(oqc.view(_U8)[::2, :4], oqe.view(_U8)[::2, :4])
            assert T.equal(osc[::2, :4], ose[::2, :4])

        mut = lambda: (guc.normal_(), prc.uniform_())
        self._cg(1, lambda: call_m(oqc, osc), mut, vcg)


if __name__ == "__main__":
    unittest.main()
