"""Unit tests and CUDA Graph verification for Inkling-2 Static & Dynamic Paged Short Convolution."""

from __future__ import annotations

import unittest

import torch
from rtp_llm.models_py.modules.inkling2 import sconv as sm
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    BF16,
    I32,
    assert_cudagraph_replay,
    bf16,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import bf16_max_ulp as ulp
from rtp_llm.test.community.inkling2.inkling2_test_helpers import cu_lens
from rtp_llm.test.community.inkling2.inkling2_test_helpers import error_metrics as em
from rtp_llm.test.community.inkling2.inkling2_test_helpers import f32, i32
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    ref_dynamic_sconv as r_dyn,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    ref_static_sconv as r_stat,
)


def _mk_s(dim, dev):
    m, w = sm.Inkling2ShortConvolution(dim).to(dev), f32((dim, 1, 4), dev, 0.4)
    m.load_checkpoint_weight(w)
    return m, w


def _mk_d(dkv, h, hkv, dev):
    m = sm.Inkling2DynamicShortConvolution(dkv, h, hkv).to(dev)
    sw, wp = f32((4, dkv), dev, 0.4), bf16((hkv * 4, h), dev, 0.05)
    m.load_checkpoint_weights(sw, wp)
    return m, sw, wp


def _chk_rag(gb, gf, rb, rf, tag):
    assert em(gf, rf)[0] < 1e-5 and ulp(gb, rb) <= 1 and em(gb, rb)[1] > 0.999999, tag


def _pkw(sc, bt, pref, bs):
    return {"state_cache": sc, "block_table": bt, "prefix_lens": pref, "block_size": bs}


def _dkw(bt, past, bs):
    return {"block_table": bt, "past_lens": past, "block_size": bs}


def _run_a(dev):
    for D in (1024, 2304, 4608):
        m, w = _mk_s(D, dev)
        for ls in ([1], [3], [128], [1, 2, 0, 3, 17, 64, 5]):
            cu, x = cu_lens(ls, dev), bf16((sum(ls), D), dev)
            rb, rf, off = [], [], 0
            for sl in ls:
                if sl > 0:
                    s = x[off : off + sl]
                    rb.append(r_stat(s, w)[0]), rf.append(r_stat(s.float(), w)[0])
                off += sl
            gb, gf = m.forward_prefill(x, cu), m.forward_prefill(x.float(), cu)
            _chk_rag(gb, gf, torch.cat(rb), torch.cat(rf), f"S{D}")
    for H, dk, hk in ((2304, 1024, 8), (4608, 1024, 8), (4608, 256, 2)):
        m, sw, wp = _mk_d(dk, H, hk, dev)
        for ls in ([1], [3], [128], [1, 2, 0, 3, 19, 73, 4]):
            cu, x = cu_lens(ls, dev), bf16((sum(ls), dk), dev)
            di, rb, rf, off = bf16((sum(ls), H), dev), [], [], 0
            for sl in ls:
                if sl > 0:
                    s, d_ = x[off : off + sl], di[off : off + sl]
                    rb.append(r_dyn(s, d_, sw, wp, hk)[0])
                    rf.append(r_dyn(s.float(), d_, sw, wp, hk)[0])
                off += sl
            gb = m.forward_prefill(x, di, cu)
            gf = m.forward_prefill(x.float(), di, cu)
            _chk_rag(gb, gf, torch.cat(rb), torch.cat(rf), f"D{H}")


def _run_b(dev):
    dk, H, hk = 1024, 2304, 8
    smod, cw = _mk_s(H, dev)
    dmod, sw, wp = _mk_d(dk, H, hk, dev)
    c0s, c1s = [5, 1, 2, 13, 19, 3, 21], [1, 1, 1, 9, 14, 7, 15]
    L0, L1 = sum(c0s), sum(c1s)
    for bs in (2, 8, 16):
        x0s, x1s = bf16((L0, H), dev), bf16((L1, H), dev)
        x0d, x1d = bf16((L0, dk), dev), bf16((L1, dk), dev)
        cu0, cu1 = i32([0, L0], dev), i32([0, L1], dev)
        f0s, f1s = smod.forward_prefill(x0s, cu0), smod.forward_prefill(x1s, cu1)
        f0d, f1d = dmod.forward_prefill(x0d, x0s, cu0), dmod.forward_prefill(
            x1d, x1s, cu1
        )
        r0s, rst0s = r_stat(x0s, cw)
        r1s, rst1s = r_stat(x1s, cw)
        r0d, rst0d = r_dyn(x0d, x0s, sw, wp, hk)
        r1d, rst1d = r_dyn(x1d, x1s, sw, wp, hk)
        mb = (max(L0, L1) + bs - 1) // bs
        buf = torch.full((2 * mb + 4, 3, 2 * dk + 2 * H), 99.0, device=dev, dtype=BF16)
        st = sm.slice_layer_sconv_states(buf, dk, H)
        bt = torch.full((2, mb), sm.PAD_SLOT_ID, dtype=I32, device=dev)
        for r_, L_ in ((0, L0), (1, L1)):
            for k in range((L_ + bs - 1) // bs):
                bt[r_, k] = 2 * k + 1 + r_
        g0s, g1s, g0d, g1d, p0, p1 = [], [], [], [], 0, 0
        for c0, c1 in zip(c0s, c1s):
            cu, pref = cu_lens([c0, c1], dev), i32([p0, p1], dev)
            xs = torch.cat([x0s[p0 : p0 + c0], x1s[p1 : p1 + c1]])
            xd = torch.cat([x0d[p0 : p0 + c0], x1d[p1 : p1 + c1]])
            ys = smod.forward_prefill(xs, cu, **_pkw(st.attn, bt, pref, bs))
            yd = dmod.forward_prefill(xd, xs, cu, **_pkw(st.k, bt, pref, bs))
            g0s.append(ys[:c0]), g1s.append(ys[c0:])
            g0d.append(yd[:c0]), g1d.append(yd[c0:])
            p0, p1 = p0 + c0, p1 + c1
        cat0s, cat1s = torch.cat(g0s), torch.cat(g1s)
        cat0d, cat1d = torch.cat(g0d), torch.cat(g1d)
        assert torch.equal(cat0s, f0s) and torch.equal(cat1s, f1s)
        assert ulp(cat0d, f0d) <= 1 and ulp(cat1d, f1d) <= 1
        for gt, rt in ((cat0s, r0s), (cat1s, r1s), (cat0d, r0d), (cat1d, r1d)):
            assert ulp(gt, rt) <= 1 and em(gt, rt)[1] > 0.999999
        e0, e1 = int(bt[0, (L0 - 1) // bs].item()), int(bt[1, (L1 - 1) // bs].item())
        assert torch.equal(st.attn[e0], rst0s) and torch.equal(st.attn[e1], rst1s)
        assert torch.equal(st.k[e0], rst0d) and torch.equal(st.k[e1], rst1d)


def _run_c(dev):
    dk, H, hk, bs, plen, sa, sb = 1024, 2304, 8, 16, 32, 15, 23
    kmod, vmod = _mk_d(dk, H, hk, dev)[0], _mk_d(dk, H, hk, dev)[0]
    amod, mmod = _mk_s(H, dev)[0], _mk_s(H, dev)[0]
    st = sm.slice_layer_sconv_states(
        torch.zeros((16, 3, 2 * dk + 2 * H), device=dev, dtype=BF16), dk, H
    )
    ph, pk = bf16((plen, H), dev), bf16((plen, dk), dev)
    sah, sak = bf16((sa, H), dev), bf16((sa, dk), dev)
    sbh, sbk = bf16((sb, H), dev), bf16((sb, dk), dev)
    seq_ah, seq_ak = torch.cat([ph, sah]), torch.cat([pk, sak])
    seq_bh, seq_bk = torch.cat([ph, sbh]), torch.cat([pk, sbk])
    bta, cua, pz = i32([[3, 7, 11, -1]], dev), i32([0, plen + sa], dev), i32([0], dev)
    kmod.forward_prefill(seq_ak, seq_ah, cua, **_pkw(st.k, bta, pz, bs))
    vmod.forward_prefill(seq_ak, seq_ah, cua, **_pkw(st.v, bta, pz, bs))
    amod.forward_prefill(seq_ah, cua, **_pkw(st.attn, bta, pz, bs))
    mmod.forward_prefill(seq_ah, cua, **_pkw(st.mlp, bta, pz, bs))
    btb, cub, pb = i32([[3, 7, 12, 13]], dev), i32([0, sb], dev), i32([plen], dev)
    gbk = kmod.forward_prefill(sbk, sbh, cub, **_pkw(st.k, btb, pb, bs))
    gba = amod.forward_prefill(sbh, cub, **_pkw(st.attn, btb, pb, bs))
    gbm = mmod.forward_prefill(
        sbh, cub, state_cache=st.mlp, init_state_blocks=i32([7], dev)
    )
    cbf = i32([0, plen + sb], dev)
    assert torch.equal(gba, amod.forward_prefill(seq_bh, cbf)[plen:])
    assert torch.equal(gbm, mmod.forward_prefill(seq_bh, cbf)[plen:])
    rk = r_dyn(seq_bk, seq_bh, kmod.static_weight, kmod.weight_proj, hk)[0]
    ra, rm = r_stat(seq_bh, amod.weight)[0], r_stat(seq_bh, mmod.weight)[0]
    assert all(ulp(g, r[plen:]) <= 1 for g, r in ((gbk, rk), (gba, ra), (gbm, rm)))
    assert torch.equal(st.attn[7], ph[-3:]) and torch.equal(st.k[7], pk[-3:])


def _run_d(dev):
    dk, H, hk, bs, ds = 1024, 2304, 8, 8, 12
    plens, Br, Bp, mb = [10, 5, 16], 3, 5, 8
    smod, dmod = _mk_s(H, dev)[0], _mk_d(dk, H, hk, dev)[0]
    fh = [bf16((L + ds, H), dev) for L in plens]
    fk = [bf16((L + ds, dk), dev) for L in plens]
    tsf = [smod.forward_prefill(h, i32([0, h.shape[0]], dev)) for h in fh]
    tdf = [
        dmod.forward_prefill(k, h, i32([0, h.shape[0]], dev)) for k, h in zip(fk, fh)
    ]
    rsf = [r_stat(h, smod.weight)[0] for h in fh]
    rdf = [
        r_dyn(k, h, dmod.static_weight, dmod.weight_proj, hk)[0] for k, h in zip(fk, fh)
    ]
    lst = torch.zeros((48, 3, 2 * dk + 2 * H), device=dev, dtype=BF16)
    st = sm.slice_layer_sconv_states(lst, dk, H)
    bt = torch.full((Bp, mb), sm.PAD_SLOT_ID, dtype=I32, device=dev)
    for b in range(Br):
        bt[b] = torch.arange(b * mb + 1, (b + 1) * mb + 1, dtype=I32, device=dev)
    cu, pz = cu_lens(plens, dev), torch.zeros(Br, dtype=I32, device=dev)
    xh = torch.cat([fh[b][: plens[b]] for b in range(Br)])
    xk = torch.cat([fk[b][: plens[b]] for b in range(Br)])
    smod.forward_prefill(xh, cu, **_pkw(st.mlp, bt[:Br], pz, bs))
    dmod.forward_prefill(xk, xh, cu, **_pkw(st.k, bt[:Br], pz, bs))
    st_v = sm.slice_layer_sconv_states(lst.clone(), dk, H)
    st_e = sm.slice_layer_sconv_states(lst.clone(), dk, H)
    snaps = []
    for step in range(ds):
        past = i32([plens[b] + step for b in range(Br)] + [-1, 0], dev)
        sh, sk = torch.zeros((Bp, H), device=dev, dtype=BF16), torch.zeros(
            (Bp, dk), device=dev, dtype=BF16
        )
        for b in range(Br):
            sh[b], sk[b] = fh[b][plens[b] + step], fk[b][plens[b] + step]
        kw = _dkw(bt, past, bs)
        ys, yd = smod.forward_decode(sh, st.mlp, **kw), dmod.forward_decode(
            sk, sh, st.k, **kw
        )
        ri, aa = f32((Bp, H), dev), bf16((Bp, H), dev)
        rg = torch.empty_like(ri)
        smod.forward_decode_residual_update(
            sh, st_e.mlp, rg, residual_src=ri, attn_out=aa, **kw
        )
        snap = []
        for b in range(Br):
            pos = plens[b] + step
            assert torch.equal(ys[b], tsf[b][pos]) and ulp(ys[b], rsf[b][pos]) <= 1
            assert ulp(yd[b], rdf[b][pos]) <= 1 and em(yd[b], tdf[b][pos])[0] < 1e-3
            assert em(rg[b], ri[b] + aa[b].float() + rsf[b][pos].float())[0] < 2e-2
            snap.append(st.mlp[int(bt[b, pos // bs].item())].clone())
        snaps.append(snap)
    ql = 4
    for ci in range(ds // ql):
        off = ci * ql
        past = i32([plens[b] + off for b in range(Br)] + [-1, 0], dev)
        vh = torch.zeros((Bp, ql, H), device=dev, dtype=BF16)
        vk = torch.zeros((Bp, ql, dk), device=dev, dtype=BF16)
        for b in range(Br):
            p0 = plens[b] + off
            vh[b], vk[b] = fh[b][p0 : p0 + ql], fk[b][p0 : p0 + ql]
        inter = torch.empty((Bp, ql, 3, H), device=dev, dtype=BF16)
        kw = _dkw(bt, past, bs)
        vys = smod.forward_decode(vh, st_v.mlp, intermediate_states_out=inter, **kw)
        vyd = dmod.forward_decode(vk, vh, st_v.k, **kw)
        for b in range(Br):
            p0 = plens[b] + off
            sl = slice(p0, p0 + ql)
            assert torch.equal(vys[b], tsf[b][sl]) and ulp(vys[b], rsf[b][sl]) <= 1
            assert ulp(vyd[b], rdf[b][sl]) <= 1
            assert all(torch.equal(inter[b, q], snaps[off + q][b]) for q in range(ql))
    assert torch.equal(st_v.mlp, st.mlp) and torch.equal(st_v.k, st.k)


def _run_e(dev):
    B, H, dk, hk, bs, mb = 8, 2304, 1024, 8, 16, 8
    smod, dmod = _mk_s(H, dev)[0], _mk_d(dk, H, hk, dev)[0]
    lst = bf16((64, 3, 2 * dk + 2 * H), dev)
    st = sm.slice_layer_sconv_states(lst, dk, H)
    bt = torch.full((B, mb), sm.PAD_SLOT_ID, dtype=I32, device=dev)
    for b in range(B - 2):
        bt[b] = torch.arange(b * mb + 1, (b + 1) * mb + 1, dtype=I32, device=dev)
    past = i32([15, 16, 17, 31, 32, 7, -1, 0], dev)
    xh, xk, res = bf16((B, H), dev), bf16((B, dk), dev), f32((B, H), dev)
    os_, od, ist, ires = (
        torch.empty_like(xh),
        torch.empty_like(xk),
        lst.clone(),
        res.clone(),
    )
    live = [ist, ires]

    def step():
        kw = _dkw(bt, past, bs)
        dmod.forward_decode(xk, xh, st.k, out=od, **kw)
        smod.forward_decode(xh, st.attn, out=os_, **kw)
        smod.forward_decode_residual_update(os_, st.mlp, res, **kw)

    def mut(r):
        g = torch.Generator(device=dev).manual_seed(500 + r)
        live[0], live[1] = bf16(lst.shape, dev, 1.0, g), f32(res.shape, dev, 1.0, g)
        lst.copy_(live[0]), res.copy_(live[1])
        xh.copy_(bf16(xh.shape, dev, 1.0, g)), xk.copy_(bf16(xk.shape, dev, 1.0, g))
        past.copy_(i32([14 + r, 15 + r, 16 + r, 30 + r, 31 + r, 5 + r, -1, 0], dev))

    outs = lambda: (os_[: B - 2], od[: B - 2], res[: B - 2], lst)

    def eager(_r):
        lst.copy_(live[0]), res.copy_(live[1]), step(), torch.cuda.synchronize()
        return outs()

    rst = lambda: (lst.copy_(ist), res.copy_(ires))
    assert_cudagraph_replay(
        step, mut, outs, reset_before_step_fn=rst, eager_fn=eager, label="SConv"
    )


def _run_f(dev):
    D, hk, bs = 512, 4, 16
    smod, dmod = _mk_s(D, dev)[0], _mk_d(D, D, hk, dev)[0]
    cu, pref, bt = cu_lens([5, 11], dev), i32([4, 7], dev), i32([[1, 2], [3, 4]], dev)
    si = bf16((8, 3, D), dev)
    sr, sf1, sf2, x = si.clone(), si.clone(), si.clone(), bf16((16, D), dev)
    yr = smod.forward_prefill(x, cu, **_pkw(sr, bt, pref, bs))
    row = torch.full((16, D), 123.0, device=dev)
    smod.forward_prefill(x, cu, out=row, **_pkw(sf1, bt, pref, bs))
    assert torch.equal(sf1, sr) and (row - yr.float()).abs().max().item() < 2e-2
    rsrc = f32((16, D), dev)
    racc = rsrc.clone()
    smod.forward_prefill_residual_update(
        x, cu, racc, residual_src=racc, **_pkw(sf2, bt, pref, bs)
    )
    assert (
        torch.equal(sf2, sr) and (racc - (rsrc + yr.float())).abs().max().item() < 2e-2
    )
    xv, past, sv1, sv2 = bf16((2, 3, D), dev), i32([6, 9], dev), si.clone(), si.clone()
    dkw = _dkw(bt, past, bs)
    yvr = smod.forward_decode(xv, sv1, **dkw)
    vsrc = f32((2, 3, D), dev)
    vacc = vsrc.clone()
    smod.forward_decode_residual_update(xv, sv2, vacc, residual_src=vacc, **dkw)
    assert (
        torch.equal(sv1, sv2)
        and (vacc - (vsrc + yvr.float())).abs().max().item() < 2e-2
    )
    din, sd1, sd2 = bf16((2, 3, D), dev), si.clone(), si.clone()
    ydf = dmod.forward_decode(xv, din, sd1, **dkw)
    dw = dmod.project_dynamic_weights(din)
    yd32 = sm.sconv_decode_triton(
        xv, dmod.w_lag, sd2, dyn_w=dw, inv_scale=dmod.inv_scale, **dkw
    )
    assert torch.equal(ydf, yd32) and torch.equal(sd1, sd2)


class TestInkling2Sconv(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_a_single_and_ragged_prefill_static_and_dynamic(self):
        _run_a(self.device)

    def test_b_chunked_prefill_crossing_block_boundaries(self):
        _run_b(self.device)

    def test_c_prefix_cache_resume_and_shared_opaque_buffer(self):
        _run_c(self.device)

    def test_d_step_by_step_decode_verify_and_residual_epilogue(self):
        _run_d(self.device)

    def test_e_cuda_graph_capture_and_10_replays(self):
        _run_e(self.device)

    def test_f_prefill_and_verify_residual_epilogue(self):
        _run_f(self.device)


class LaunchTritonFastCacheTest(unittest.TestCase):
    def test_none_sentinel_takes_fallback_without_unpack_error(self) -> None:
        calls = []

        class _FK:
            def __getitem__(self, g):
                return lambda *a, **kw: calls.append((g, a, kw)) or object()

        fk = _FK()
        key = (fk, 0, (4,), (), 4, None, False)
        had = key in sm._TRITON_FAST_CACHE
        orig = sm._TRITON_FAST_CACHE[key] if had else None
        sm._TRITON_FAST_CACHE[key] = None
        lk = dict(num_warps=4, stream_ptr=0, dev_idx=0, capturing=False)
        try:
            sm.launch_triton_fast(fk, (1,), (42,), {"BLOCK": 4}, **lk)
        finally:
            if had:
                sm._TRITON_FAST_CACHE[key] = orig
            else:
                sm._TRITON_FAST_CACHE.pop(key, None)
        assert (len(calls), calls[0][0], calls[0][1]) == (1, (1,), (42,))


if __name__ == "__main__":
    unittest.main()
