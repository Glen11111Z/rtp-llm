"""Comprehensive correctness and CUDA-Graph suite for Inkling-2 Attention."""

from __future__ import annotations

import torch
from rtp_llm.models_py.modules.inkling2 import attention as att
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.test.community.inkling2 import inkling2_test_helpers as H_

BF16, F32, I32 = H_.BF16, H_.F32, H_.I32
_bf, _i32, _cu, _chk = H_.bf16, H_.i32, H_.cu_lens, H_.assert_close_metrics
_pool, _bt, _dz = H_.make_paged_kv_pool, H_.make_scrambled_block_table, H_._dz
_ar = lambda d, *a: torch.arange(*a, dtype=I32, device=d)
_gen = lambda d, sd: torch.Generator(device=d).manual_seed(sd)
_dev = lambda d: d if d is not None else torch.device("cuda:0")
_kv = lambda t, k=0, v=0: _dz("k_hidden_states v_hidden_states", [k, v]) if t else {}
_pb = lambda n, h, b, d, s, e=16: (_pool(n + e, h, b, 128, d), _bt(1, n, n + e, d, s))


def _fw(m, q, p, l, b, k, cu=None, **w):
    return m(q, p, l, b, k, is_prefill=cu is not None, cu_seqlens_q=cu, **w)


def _ref0(q, k, v, p, w, hq, hk, loc, **kw):
    rk = _dz("num_heads num_kv_heads is_local", [hq, hk, loc])
    return H_.ref_inkling2_attention(q, k, v, p, w, **rk, **kw)[0]


def _qkv(S, H, t, d, g):
    q = _bf((S, H), d, 0.5, g)
    return (q, _bf((S, H), d, 0.5, g), _bf((S, H), d, 0.5, g)) if t else (q, q, q)


def make_random_weights(H, H_q, H_kv, *, device, seed=42, **kw):
    g, sw, kv = _gen(device, seed), H**-0.5, lambda k, d: H_._kv(kw, k, d)
    hd, dr = kv("hd", att.DEFAULT_HEAD_DIM), kv("d_rel", att.DEFAULT_D_REL)
    re_ = kv("rel_ext", att.DEFAULT_REL_EXTENT)
    b = lambda sh, s=sw: _bf(sh, device, s, g)
    u = lambda sh: (0.8 + 0.4 * torch.rand(sh, generator=g, device=device)).to(BF16)
    ks = "wq_du wk_dv wv_dv wr_du gate_attn attn_sink_proj wo_ud"
    ks += " q_l2_clip_scale rel_l2_clip_scale rel_logits_proj"
    qd, kd = H_q * hd, H_kv * hd
    vs = [b((qd, H)), b((kd, H)), b((kd, H)), b((H_q * dr, H)), b((qd, H))]
    vs += [b((H_q, H), sw * 2.0), b((H, qd), qd**-0.5), u((H_q, hd)), u((H_q, dr))]
    return _dz(ks, vs + [b((dr, re_), 0.25)])


def _mod(H, H_q, H_kv, is_loc, dev, seed, **kw):
    w = make_random_weights(H, H_q, H_kv, device=dev, seed=seed)
    m = att.Inkling2Attention(H, H_q, H_kv, is_local=is_loc, device=dev, **kw)
    m.load_weights(**w)
    return m, w


def _cap_s(dev, fn):
    s, g = torch.cuda.Stream(device=dev), torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s), torch.cuda.graph(g):
        ob = fn()
    torch.cuda.current_stream(dev).wait_stream(s)
    return g, ob


def test_prologue_and_epilogue_unit(device=None) -> None:
    dev, vn = _dev(device), torch.linalg.vector_norm
    torch.manual_seed(0)
    qth, rth = att.DEFAULT_QK_L2_CLIP_THRESHOLD, att.DEFAULT_REL_L2_CLIP_THRESHOLD
    eps, nf = att.DEFAULT_RMS_NORM_EPS, att.DEFAULT_LOG_SCALING_N_FLOOR
    al, pk = att.DEFAULT_LOG_SCALING_ALPHA, "num_heads num_kv_heads is_local"
    pk += " kv_cache slot_mapping return_kv"
    for loc in (True, False):
        T, hq, hkv, D, dr, bs = 129, 48, 8, 128, 16, 64
        pos = torch.cat([_ar(dev, 65), _ar(dev, 8180, 8244)])
        qr, kr = _bf((T, hq, D), dev, 4.0), _bf((T, hkv, D), dev, 4.0)
        vr, rr = _bf((T, hkv, D), dev, 3.0), _bf((T, hq, dr), dev, 4.0)
        qsc = (0.5 + torch.rand(hq, D, device=dev)).to(BF16)
        rsc = (0.5 + torch.rand(hq, dr, device=dev)).to(BF16)
        pl, slots = _pool(1024, hkv, bs, D, dev), torch.randperm(1024 * bs, device=dev)
        slots = slots[:T].to(I32)
        pkw = _dz(pk, [hq, hkv, loc, pl, slots, True])
        fn = att.fused_qkrv_prep_and_kv_write
        qo, ko, vo, ro = fn(qr, kr, vr, rr, qsc, rsc, pos, **pkw)
        r_fl = ((pos + 1).float() / float(nf)).clamp(min=1.0)
        tau = torch.ones_like(pos, dtype=F32) if loc else 1.0 + al * torch.log(r_fl)
        sc = lambda s_, th: (th / (vn(s_, dim=-1, keepdim=True) + eps)).clamp(max=1.0)
        ex = lambda s_, th: (s_ * sc(s_, th) * tau[:, None, None]).to(BF16)
        qs, rs = qr.float() * qsc.float(), rr.float() * rsc.float()
        q_hf, r_hf = H_.ref_l2_clip(qs, qth).to(BF16), H_.ref_l2_clip(rs, rth).to(BF16)
        if not loc:
            q_hf, r_hf = H_.ref_log_scale(q_hf, pos), H_.ref_log_scale(r_hf, pos)
        cs = [("qe", qo, ex(qs, qth), 2e-2, 0.999999)]
        cs += [("re", ro, ex(rs, rth), 2e-2, 0.999999)]
        cs += [("qh", qo, q_hf, 7e-2, 0.99999), ("rh", ro, r_hf, 4e-2, 0.99999)]
        cs += [("k", ko, H_.ref_l2_clip(kr, qth), 1.5e-2, 0.99999)]
        cs += [("v", vo, H_.ref_unweighted_rmsnorm(vr), 1.5e-2, 0.99999)]
        [_chk(f"{nm}({loc})", a, b, mt, ct) for nm, a, b, mt, ct in cs]
        bi, bo = (slots // bs).long(), (slots % bs).long()
        assert torch.equal(pl[bi, :, :, bo, :], torch.stack([ko, vo], 1))
    T, hq, D = 32, 48, 128
    oraw, gate = _bf((T, hq, D), dev), _bf((T, hq * D), dev, 2.0)
    lse, sinks = torch.randn(T, hq, device=dev) * 5.0, _bf((T, hq), dev, 10.0)
    lse[0] = float("-inf")
    sinks[1, :16], sinks[1, 16:32], sinks[1, 32:] = -30.0, 0.0, 30.0
    ss = torch.where(lse == float("-inf"), 0.0, torch.sigmoid(lse - sinks.float()))
    rg = oraw.float() * ss.unsqueeze(-1) * torch.sigmoid(gate.float().view(T, hq, D))
    rg = rg.to(BF16).reshape(T, hq * D)
    _chk("epi", att.fused_sink_gate_epilogue(oraw, lse, gate, sinks), rg, 1e-2, 0.99999)


def test_prefill_parity_matrix(device=None) -> None:
    dev = _dev(device)
    cfgs = [("SL", 4608, 48, 8, 1, 0), ("SG", 4608, 48, 8, 0, 1)]
    cfgs += [("ML1", 2304, 24, 8, 1, 0), ("ML3", 2304, 24, 8, 1, 1)]
    cfgs += [("MG3", 2304, 24, 8, 0, 1)]
    for nm, H, hq, hkv, loc, three in cfgs:
        mod, w = _mod(H, hq, hkv, bool(loc), dev, 101 + H + loc)
        for S in (1, 17, 64, 1024, 1500, 10000):
            if S == 10000 and nm in ("ML1", "ML3"):
                continue
            qh, kh, vh = _qkv(S, H, bool(three), dev, _gen(dev, 1000 + S))
            pos, bs = _ar(dev, S), (64 if S >= 64 else 16)
            pl, bt = _pb((S + bs - 1) // bs, hkv, bs, dev, S)
            kvl, cu, ex = _i32([S], dev), _i32([0, S], dev), _kv(bool(three), kh, vh)
            of = _fw(mod, qh, pos, pl, bt, kvl, cu, fuse_epilogue=True, **ex)
            _chk(f"{nm} S={S}", of, _ref0(qh, kh, vh, pos, w, hq, hkv, bool(loc)))
            if S in (1, 17, 1500):
                ou = _fw(mod, qh, pos, pl, bt, kvl, cu, fuse_epilogue=False, **ex)
                _chk(f"{nm} S={S} u", ou, of, 5e-3, 0.99999)


def test_tp8_slice_equivalence(device=None) -> None:
    dev = _dev(device)
    cfgs = [("SL", 4608, 48, 8, 1), ("SG", 4608, 48, 8, 0)]
    cfgs += [("ML", 2304, 24, 8, 1), ("MG", 2304, 24, 8, 0)]
    rk_s = "is_local tp_size tp_rank reduce_results device"
    for nm, H, hq, hkv, loc in cfgs:
        m1, w = _mod(H, hq, hkv, bool(loc), dev, 77 + H + loc, tp_size=1, tp_rank=0)
        S, bs = 1200, 64
        qh, kh, vh = _qkv(S, H, not loc, dev, _gen(dev, 999))
        pos, nb = _ar(dev, S), (S + bs - 1) // bs
        p1, bt = _pb(nb, hkv, bs, dev, 55)
        kvl, cu = _i32([S], dev), _i32([0, S], dev)
        ex, exl = _kv(not loc, kh, vh), _kv(not loc, kh[-1:], vh[-1:])
        o1 = _fw(m1, qh, pos, p1, bt, kvl, cu, **ex)
        o8, d8 = torch.zeros_like(o1, dtype=F32), torch.zeros((1, H), device=dev)
        for r in range(8):
            rk = _dz(rk_s, [bool(loc), 8, r, False, dev])
            mr = att.Inkling2Attention(H, hq, hkv, **rk)
            mr.load_weights(**w)
            pr = _pool(nb + 16, hkv // 8, bs, 128, dev)
            o8 += _fw(mr, qh, pos, pr, bt, kvl, cu, **ex).float()
            d8 += _fw(mr, qh[-1:], pos[-1:], pr, bt, kvl, **exl).float()
        _chk(f"{nm} tp8 p", o8.to(BF16), o1, 1e-2, 0.99995)
        _chk(f"{nm} tp8 d", d8.to(BF16), o1[-1:], 1e-2, 0.99995)


def test_chunked_prefill_prefix_cache_and_step_decode(device=None) -> None:
    dev = _dev(device)
    for loc in (True, False):
        H, hq, hkv, S, bs = 2304, 24, 8, 1150, 64
        mod, _ = _mod(H, hq, hkv, loc, dev, 202 + int(loc))
        qh, kh, vh = _qkv(S, H, not loc, dev, _gen(dev, 303))
        pos, nb = _ar(dev, S), (S + bs - 1) // bs
        kw = lambda sl: _kv(not loc, kh[sl], vh[sl])
        pf, btf = _pb(nb, hkv, bs, dev, 11, 8)
        ex_all = kw(slice(None))
        of = _fw(mod, qh, pos, pf, btf, _i32([S], dev), _i32([0, S], dev), **ex_all)
        pi, bti = _pb(nb, hkv, bs, dev, 22, 8)
        outs = []
        for a, b in ((0, 400), (400, 1100)):
            sl, kl, cu = slice(a, b), _i32([b], dev), _i32([0, b - a], dev)
            outs.append(_fw(mod, qh[sl], pos[sl], pi, bti, kl, cu, **kw(sl)))
        for p in range(1100, 1130):
            sl, kl = slice(p, p + 1), _i32([p + 1], dev)
            outs.append(_fw(mod, qh[sl], pos[sl], pi, bti, kl, **kw(sl)))
        bi4 = torch.zeros(4, dtype=I32, device=dev)
        for p0 in range(1130, 1150, 4):
            sl, kl = slice(p0, p0 + 4), _i32([p0 + 4], dev)
            o_ = _fw(mod, qh[sl], pos[sl], pi, bti, kl, batch_indices=bi4, **kw(sl))
            outs.append(o_)
        oi = torch.cat(outs)
        for nm, a, b in (("c", 0, 1100), ("d", 1100, 1130), ("v", 1130, 1150)):
            _chk(f"{loc} {nm}", oi[a:b], of[a:b], 1e-2, 0.99995)


def test_ragged_multirequest_and_layouts(device=None) -> None:
    dev, H, hq, hkv = _dev(device), 2304, 24, 8
    m_stat = lambda x: (x.float() * 0.9 + 0.05).to(x.dtype)

    def m_dyn(x, dynamic_input=None):
        if dynamic_input is None:
            return x
        g = 0.5 + torch.sigmoid(dynamic_input.float().mean(-1, keepdim=True))
        return (x.float() * g).to(x.dtype)

    cc = lambda xs, sl: torch.cat([s[sl] for s in xs])
    sp, sd = slice(None, -1), slice(-1, None)
    for loc, lay, bs in ((True, "HND", 64), (False, "HND", 16), (True, "NHD", 32)):
        sc = m_stat if loc else m_dyn
        mod, w = _mod(H, hq, hkv, loc, dev, 404 + bs, k_sconv=sc, v_sconv=sc)
        lens = [17, 73, 1030, 1400]
        B, plens, mb = len(lens), [L - 1 for L in lens], (max(lens) + bs - 1) // bs
        pl = _pool(B * mb + 32, hkv, bs, 128, dev, lay)
        bt, g = _bt(B, mb, pl.shape[0], dev, seed=505 + bs), _gen(dev, 606)
        sq, sk, sv = zip(*(_qkv(L, H, not loc, dev, g) for L in lens))
        pk = _kv(not loc, cc(sk, sp), cc(sv, sp))
        dk = _kv(not loc, cc(sk, sd), cc(sv, sd))
        pos_p = torch.cat([_ar(dev, L - 1) for L in lens])
        klp, cup = _i32(plens, dev), _cu(plens, dev)
        op = _fw(mod, cc(sq, sp), pos_p, pl, bt, klp, cup, kv_layout=lay, **pk)
        od = _fw(mod, cc(sq, sd), klp, pl, bt, _i32(lens, dev), kv_layout=lay, **dk)
        off = 0
        for b, L in enumerate(lens):
            rk = sc if loc else (lambda x, kh=sk[b]: sc(x, dynamic_input=kh))
            rv = sc if loc else (lambda x, vh=sv[b]: sc(x, dynamic_input=vh))
            rkw = {"k_sconv": rk, "v_sconv": rv}
            rb = _ref0(sq[b], sk[b], sv[b], _ar(dev, L), w, hq, hkv, loc, **rkw)
            _chk(f"{lay} b={bs} r{b} p", op[off : off + L - 1], rb[:-1])
            _chk(f"{lay} b={bs} r{b} d", od[b : b + 1], rb[-1:])
            off += L - 1
    mod, w = _mod(H, hq, hkv, True, dev, 707)
    x, pos = _bf((192, H), dev, 0.5), _ar(dev, 192)
    buf2 = torch.empty((8, 2 * hkv * 64 * 128 + 512), dtype=BF16, device=dev)
    lc, bt2 = LayerKVCache(buf2, 64), _bt(1, 3, 8, dev, seed=708)
    o2d = _fw(mod, x, pos, lc, bt2, _i32([192], dev), _i32([0, 192], dev))
    _chk("2D", o2d, _ref0(x, x, x, pos, w, hq, hkv, True))
    qd, rd, proj = _bf((4, hq, 128), dev), _bf((4, hq, 16), dev), w["rel_logits_proj"]
    pd = _pool(128, hkv, 64, 128, dev).normal_(0, 0.3)
    btd, kvld = _bt(4, 20, 128, dev, seed=709), _i32([35, 1024, 1200, 1279], dev)
    da, pa = att.inkling2_paged_decode_attn, att.inkling2_paged_prefill_attn
    o1, l1 = da(qd, pd, kvld, btd, is_local=False, r=rd, rel_logits_proj=proj)
    o2, l2 = da(qd, pd, kvld, btd, is_local=False, rel_logits=torch.matmul(rd, proj))
    _chk("dec O", o1, o2, 1e-2, 0.99999), _chk("dec L", l1, l2, 2e-2, 0.99999)
    qlr, plr = [19, 130, 513], [0, 300, 1100]
    kvlr, Tr = [p + q for p, q in zip(plr, qlr)], sum(qlr)
    mbr = (max(kvlr) + 63) // 64
    pr = _pool(3 * mbr + 16, hkv, 64, 128, dev).normal_(0, 0.25)
    btr = _bt(3, mbr, pr.shape[0], dev, seed=710)
    ps_ = [_ar(dev, p, p + q) for p, q in zip(plr, qlr)]
    qr, rel_s = _bf((Tr, hq, 128), dev, 0.4), _bf((Tr, hq, 1024), dev, 0.2)
    rel_sh = att.shear_rel_logits(rel_s.permute(1, 0, 2).contiguous(), torch.cat(ps_))
    cur, kvt = _cu(qlr, dev), _i32(kvlr, dev)
    for loc in (True, False):
        os_, ls_ = pa(qr, pr, rel_s, cur, kvt, btr, is_local=loc, rel_sheared=False)
        oh, lh = pa(qr, pr, rel_sh, cur, kvt, btr, is_local=loc, rel_sheared=True)
        _chk(f"sh O {loc}", oh, os_, 1e-4, 0.999999)
        _chk(f"sh L {loc}", lh, ls_, 1e-4, 0.999999)
    Tn, nbn = 1500, (1500 + 63) // 64
    p_nan = torch.full((nbn + 4, 2, hkv, 64, 128), float("nan"), dtype=BF16, device=dev)
    p_z, btn = torch.zeros_like(p_nan), _bt(1, nbn, nbn + 4, dev, seed=711)
    for bi in range(nbn):
        ph, v = int(btn[0, bi].item()), (64 if bi < nbn - 1 else Tn % 64)
        p_nan[ph, :, :, :v, :] = p_z[ph, :, :, :v, :] = _bf((2, hkv, v, 128), dev, 0.3)
    qn = _bf((Tn, hq, 128), dev, 0.4)
    r_pad = att.shear_rel_logits(_bf((hq, Tn, 1024), dev, 0.2), _ar(dev, Tn))
    r_unp, cun, kvln = r_pad.contiguous(), _i32([0, Tn], dev), _i32([Tn], dev)
    for loc in (True, False):
        on, ln = pa(qn, p_nan, r_pad, cun, kvln, btn, is_local=loc, rel_sheared=True)
        oz, _ = pa(qn, p_z, r_pad, cun, kvln, btn, is_local=loc, rel_sheared=True)
        ou, _ = pa(qn, p_z, r_unp, cun, kvln, btn, is_local=loc, rel_sheared=True)
        assert not torch.isnan(on).any().item() and not torch.isnan(ln).any().item()
        _chk(f"NaN {loc}", on, oz, 0.0, 0.999999)
        _chk(f"unp {loc}", oz, ou, 1e-4, 0.999999)


def test_cuda_graph_decode_capture_and_replays(device=None) -> None:
    dev = _dev(device)
    lb = (1, 64, 500, 1020, 1024, 1100, 1250, 1450)
    gb = (1, 512, 1023, 1025, 4096, 8188, 8195, 8900)
    lm, gm = (1, 1, 3, 1, 5, 1, 1, 1), (1, 1, 1, 1, 1, 1, 7, 1)
    for loc in (True, False):
        H, hq, hkv, B, bs = 4608, 48, 8, 8, 64
        mb = ((1500 if loc else 9000) + bs - 1) // bs
        tb = B * mb + 64
        mod, _ = _mod(H, hq, hkv, loc, dev, 808 + int(loc))
        pg = _pool(tb, hkv, bs, 128, dev).normal_(0, 0.25)
        pe, btb = pg.clone(), _bt(B, mb, tb, dev, seed=809)
        qb, kb, vb = [_bf((B, H), dev, 0.5) for _ in range(3)]
        posb = _i32([63, 127, 511, 1023, 1024, 1200, 1300, 1400], dev)
        kvlb = posb + 1
        c_ = lambda *a: _fw(mod, *a[:5], **_kv(not loc, *a[5:]))
        [c_(qb, posb, pg, btb, kvlb, kb, vb) for _ in range(3)]
        torch.cuda.synchronize(), pg.copy_(pe)
        g, ob = _cap_s(dev, lambda: c_(qb, posb, pg, btb, kvlb, kb, vb))
        torch.cuda.synchronize(), pg.copy_(pe)
        base, mult = (lb, lm) if loc else (gb, gm)
        for step in range(10):
            nq, nk, nv = _qkv(B, H, True, dev, _gen(dev, 9000 + step))
            np = _i32([b + step * m for b, m in zip(base, mult)], dev)
            nbt = _bt(B, mb, tb, dev, seed=9100 + step)
            bs_ = (qb, kb, vb, posb, kvlb, btb)
            [d_.copy_(s_) for d_, s_ in zip(bs_, (nq, nk, nv, np, np + 1, nbt))]
            g.replay(), torch.cuda.synchronize()
            oe = c_(nq, np, pe, nbt, np + 1, nk, nv)
            torch.cuda.synchronize()
            assert torch.equal(ob, oe) and torch.equal(pg, pe)


def test_d2_optimizations_and_edge_cases(device=None) -> None:
    from rtp_llm.models_py.modules.inkling2 import sconv as sc_m

    dev = _dev(device)
    torch.manual_seed(2026)
    cfgs = [("ML", 2304, 16, 4, 1), ("MG", 2304, 16, 4, 0)]
    cfgs += [("SL", 4608, 32, 8, 1), ("SG", 4608, 32, 8, 0)]
    for nm, H, hq, hkv, loc in cfgs:
        mod, w = _mod(H, hq, hkv, bool(loc), dev, 901 + hq + loc)
        for T in (128, 1024):
            qkv, pos = _bf((3, T, H), dev, 0.5), _ar(dev, T)
            pl, bt = _pb((T + 63) // 64, hkv, 64, dev, 902 + T, 8)
            kvl, cu = _i32([T], dev), _i32([0, T], dev)
            ex = _kv(not loc, qkv[1], qkv[2])
            op = _fw(mod, qkv[0], pos, pl, bt, kvl, cu, **ex)
            kh, vh = (qkv[0], qkv[0]) if loc else (qkv[1], qkv[2])
            rf = _ref0(qkv[0], kh, vh, pos, w, hq, hkv, bool(loc))
            _chk(f"{nm} T={T} p", op, rf, 1.5e-2, 0.99999)
            dkw = _kv(not loc, qkv[1, -1:], qkv[2, -1:])
            od = _fw(mod, qkv[0, -1:], pos[-1:], pl, bt, kvl, **dkw)
            _chk(f"{nm} T={T} d", od, op[-1:], 1e-2, 0.99999)
    psm, sm = torch.full((4, 2, 4, 64, 128), 7.0, dtype=BF16, device=dev), _ar(dev, 35)
    sm[10:20] = -1
    o16 = torch.ones(16, 128, dtype=BF16, device=dev)
    r16 = torch.ones(16, 16, dtype=BF16, device=dev)
    pk = "num_heads num_kv_heads is_local kv_cache block_size slot_mapping"
    pkw = _dz(pk, [16, 4, False, psm, 64, sm])
    qs_ = [_bf((35, h, d), dev) for h, d in ((16, 128), (4, 128), (4, 128), (16, 16))]
    att.fused_qkrv_prep_and_kv_write(*qs_, o16, r16, _ar(dev, 35), **pkw)
    e7 = torch.full((2, 4, 10, 128), 7.0, dtype=BF16, device=dev)
    assert torch.equal(psm[0, :, :, 10:20, :], e7)
    mod_s, _ = _mod(2304, 16, 4, False, dev, 910)
    plg = _pool(48, 4, 64, 128, dev).normal_(0, 0.25)
    plg_r, bt_lg = plg.clone(), torch.zeros((8, 512), dtype=I32, device=dev)
    bt_lg[:, :4] = _bt(8, 4, 48, dev, seed=911)
    qlg = _bf((3, 8, 2304), dev, 0.4)
    klg = _i32([1, 17, 64, 65, 96, 127, 128, 200], dev)
    dkw = _kv(True, qlg[1], qlg[2])
    o_e = _fw(mod_s, qlg[0], klg - 1, plg_r, bt_lg, klg, **dkw)
    g_lg, o_g = _cap_s(dev, lambda: _fw(mod_s, qlg[0], klg - 1, plg, bt_lg, klg, **dkw))
    g_lg.replay(), torch.cuda.synchronize()
    assert torch.equal(o_g, o_e)
    kc, vc = [sc_m.Inkling2ShortConvolution(512, 4).to(dev) for _ in range(2)]
    for c in (kc, vc):
        c.load_checkpoint_weight(torch.randn(512, 1, 4, device=dev) * 0.2)
    saw = {"pre": False, "dec": False}

    def _mk_sc(conv, key):
        def _c(x, **kw):
            bt_, st = kw["block_table"], kw[key]
            if kw["is_prefill"]:
                saw["pre"] |= not x.is_contiguous()
                kv = [st, bt_, kw["prefix_lens"], 64, kw["seq_idx"]]
                sk = _dz("state_cache block_table prefix_lens block_size seq_idx", kv)
                return conv.forward_prefill(x, kw["cu_seqlens"], **sk)
            ql = int(kw["q_len_per_req"])
            dk = _dz("block_table past_lens block_size", [bt_, kw["past_lens"], 64])
            if ql == 1:
                saw["dec"] |= not x.is_contiguous()
                return conv.forward_decode(x, st, **dk)
            y = conv.forward_decode(x.view(-1, ql, x.shape[-1]), st, **dk)
            return y.view(-1, x.shape[-1])

        return _c

    scw = {"k_sconv": _mk_sc(kc, "k_st"), "v_sconv": _mk_sc(vc, "v_st")}
    mod_sc, _ = _mod(2304, 16, 4, True, dev, 920, **scw)
    cu_sc, kvl_sc = _ar(dev, 0, 5 * 68, 68), torch.full((4,), 68, dtype=I32, device=dev)
    bt_sc, p_sc = _bt(4, 3, 16, dev, seed=921), _pool(16, 4, 64, 128, dev)
    z16 = lambda: torch.zeros((16, 3, 512), dtype=BF16, device=dev)
    base, z4 = {"k_st": z16(), "v_st": z16(), "block_table": bt_sc}, _i32([0] * 4, dev)
    si = sc_m.prepare_sconv_prefill_seq_idx(cu_sc, 272)
    spk = _dz("is_prefill cu_seqlens prefix_lens seq_idx", [True, cu_sc, z4, si])
    sk_p = {**base, **spk}
    x272, r68 = _bf((272, 2304), dev, 0.4), _ar(dev, 68).repeat(4)
    _fw(mod_sc, x272, r68, p_sc, bt_sc, kvl_sc, cu_sc, sconv_kwargs=sk_p)
    sk1 = {**base, "is_prefill": False, "past_lens": kvl_sc, "q_len_per_req": 1}
    x4 = _bf((4, 2304), dev, 0.4)
    _fw(mod_sc, x4, kvl_sc, p_sc, bt_sc, kvl_sc + 1, sconv_kwargs=sk1)
    pos4 = (kvl_sc[:, None] + 1 + _ar(dev, 4)[None, :]).reshape(-1)
    bi_v = _ar(dev, 4).repeat_interleave(4)
    sk4 = {**base, "is_prefill": False, "past_lens": kvl_sc + 1, "q_len_per_req": 4}
    x16, dk4 = _bf((16, 2304), dev, 0.4), {"batch_indices": bi_v, "sconv_kwargs": sk4}
    _fw(mod_sc, x16, pos4, p_sc, bt_sc, kvl_sc + 5, **dk4)
    assert saw["pre"] and saw["dec"], f"Expected strided sconv, got {saw}"


def test_swa_sparse_null_block_table_prefill_and_canary(device=None) -> None:
    dev, H, hq, hkv, D, bs, tail = _dev(device), 2304, 24, 8, 128, 64, 17
    mod, w = _mod(H, hq, hkv, True, dev, 707)
    cval = torch.tensor(3.25, dtype=BF16, device=dev)
    can = lambda bk: torch.equal(bk[0], torch.full_like(bk[0], cval))

    def _sp(np_b, nb_c):
        bk = _pool(np_b, hkv, bs, D, dev).fill_(cval)
        bt, kp = torch.full((1, nb_c), -1, dtype=I32, device=dev), min(nb_c, tail)
        bt[0, nb_c - kp :] = _ar(dev, 1, kp + 1)
        return bk, bk[1:], bt, kp

    g, T = _gen(dev, 4035), 4035
    x, pos = _bf((T, H), dev, 0.5, g), _ar(dev, T)
    oref = _ref0(x, x, x, pos, w, hq, hkv, True)
    bk, pool, bt, _ = _sp(tail + 6, (T + bs - 1) // bs)
    kl, cu = _i32([T], dev), _i32([0, T], dev)
    o1, o2 = [_fw(mod, x, pos, pool, bt, kl, cu) for _ in range(2)]
    assert can(bk) and torch.equal(o1, o2)
    _chk("SWA T=4035", o1, oref)
    xd = _bf((1, H), dev, 0.5, g)
    xa = torch.cat([x, xd])
    oa_r = _ref0(xa, xa, xa, _ar(dev, T + 1), w, hq, hkv, True)
    od = _fw(mod, xd, _i32([T], dev), pool, bt, _i32([T + 1], dev))
    _chk("SWA dec", od, oa_r[-1:])
    for plen in (1024, 1056):
        ql, tot = 1600, plen + 1600
        xf, pf = _bf((tot, H), dev, 0.5, g), _ar(dev, tot)
        rf = _ref0(xf, xf, xf, pf, w, hq, hkv, True)
        tblks, pblks = (tot + bs - 1) // bs, (plen + bs - 1) // bs
        pbk, pp, btp, kp = _sp(tblks + 8, pblks)
        _fw(mod, xf[:plen], pf[:plen], pp, btp, _i32([plen], dev), _i32([0, plen], dev))
        bt2 = torch.full((1, tblks), -1, dtype=I32, device=dev)
        bt2[0, :pblks], nxt = btp[0], kp + 1
        for bi in range(tblks - tail, tblks):
            if int(bt2[0, bi].item()) < 0:
                bt2[0, bi], nxt = nxt, nxt + 1
        kl, cu = _i32([tot], dev), _i32([0, ql], dev)
        oc2 = _fw(mod, xf[plen:], pf[plen:], pp, bt2, kl, cu)
        assert can(pbk)
        _chk(f"SWA pref={plen}", oc2, rf[plen:])
    Tcp = 2048
    xcp, pcp = _bf((Tcp, H), dev, 0.5, g), _ar(dev, Tcp)
    rcp = _ref0(xcp, xcp, xcp, pcp, w, hq, hkv, True)
    cbk, cpool, btcp, _ = _sp(tail + 6, (Tcp + bs - 1) // bs)
    _, kf, vf, _, _, _ = mod._project_inputs(xcp, None, None)
    packed, qsl = torch.cat([kf, vf], dim=-1), slice(512, 1024)
    ck = "cp_gather_fn q_positions cu_seqlens_q_local max_q_len_local"
    ck += " kv_positions_global kv_batch_idx_global kv_cache block_table"
    ck += " kv_lens_global cu_seqlens_kv_global sconv_kwargs_global"
    cv = [lambda _: packed, pcp[qsl], _i32([0, 512], dev), 512, pcp, None, cpool, btcp]
    cv += [_i32([Tcp], dev), _i32([0, Tcp], dev), None]
    ocp = mod.forward_cp_prefill(xcp[qsl], **_dz(ck, cv))
    assert can(cbk)
    _chk("SWA CP", ocp, rcp[qsl])


def main() -> None:
    d = _dev(None)
    [v(d) for k, v in list(globals().items()) if k.startswith("test_")]


if __name__ == "__main__":
    main()
