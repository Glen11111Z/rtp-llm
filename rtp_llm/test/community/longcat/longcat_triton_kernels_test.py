"""Unit, parity, CUDA Graph, UVA, /dev/shm, and FP8 indexer tests for LongCat-2.5."""

import base64
import io
import json
import os
import tempfile
import types
import unittest
from contextlib import contextmanager
from itertools import product
from unittest import mock

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from torch.utils._python_dispatch import TorchDispatchMode

import rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl as fm_sp
import rtp_llm.models_py.triton_kernels.moe.fused_moe_kernel as moe_k
import rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla as smla_c
import rtp_llm.models_py.triton_kernels.sparse_mla.triton_sparse_mla_fwd as smla_f
import rtp_llm.ops as ops
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models.longcat.weight_keys import LongCatW
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules import longcat as lc
from rtp_llm.models_py.modules.factory import FusedMoeFactory
from rtp_llm.models_py.modules.factory.fused_moe.defs import type as moe_t
from rtp_llm.models_py.utils.arch import is_sm10x
from rtp_llm.multimodal.multimodal_mixins.longcat_vl import longcat_vl_vit as vl
from rtp_llm.ops.compute_ops import LayerKVCache, concat_and_cache_mla
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.model_weight import W

idx_c, idx_f = lc._indexer_common_triton, lc._indexer_fp8_triton
mla_p, mtp_t = lc._mla_prep_triton, lc._mtp_eh_norm_triton
oe_t, rz_t = lc._over_embedding_triton, lc._router_zero_expert_triton
vb_t, idx_b = lc._vision_bridge_triton, lc.indexer_bf16
oe_m, sc_m = lc.over_embedding, lc.scmoe_layer
_BF16, _FP16, _F32 = torch.bfloat16, torch.float16, torch.float32
_I32, _I64, _U8, _I8 = torch.int32, torch.int64, torch.uint8, torch.int8
_NS, _EQ, _CAT, _CS = types.SimpleNamespace, torch.equal, torch.cat, F.cosine_similarity
_rn = lambda sh, dt=_BF16, s=1.0, d="cuda": (torch.randn(sh, device=d) * s).to(dt)
_ri = lambda a, b, sh, dt=_I64, d="cuda": torch.randint(a, b, sh, device=d, dtype=dt)
_i32 = lambda v, d="cuda": torch.tensor(v, device=d, dtype=_I32)
_i64 = lambda v, d="cuda": torch.tensor(v, device=d, dtype=_I64)
_ar = lambda n, dt=_I32, d="cuda": torch.arange(n, device=d, dtype=dt)
_z = lambda sh, dt=_U8, d="cuda": torch.zeros(sh, device=d, dtype=dt)
_on = lambda sh, dt=_BF16, d="cuda": torch.ones(sh, device=d, dtype=dt)
_fl = lambda sh, v, dt=_I32, d="cuda": torch.full(sh, v, device=d, dtype=dt)
_rd = lambda sh, dt=_F32, d="cuda": torch.rand(sh, device=d, dtype=dt)
_em = lambda sh, dt=_F32, d="cuda": torch.empty(sh, device=d, dtype=dt)
_cos = lambda a, b: float(_CS(a.float().reshape(-1), b.float().reshape(-1), 0))
_mx = lambda a, b: float((a.float() - b.float()).abs().max())
_eq8 = lambda a, b: bool(_EQ(a.view(_U8), b.view(_U8)))
_eqp = lambda a, b: _eq8(a[0], b[0]) and _EQ(a[1], b[1])
_cl = lambda a, b, r=1e-2, at=2e-2: torch.testing.assert_close(a, b, rtol=r, atol=at)
_rtr = lambda lg, b=None, **kw: lc.fused_longcat_router(lg, b, 12, 768, 128, 9.0, **kw)
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_pset = lambda r: {x for x in r if x >= 0}
_pos_eq = lambda a, b: all(_pset(x) == _pset(y) for x, y in zip(a.tolist(), b.tolist()))
_all_fin = lambda t: not torch.isnan(t).any().item()
_FP8_OK = "float8_e4m3fn" in dir(torch)


def _has_dg():
    try:
        import deep_gemm

        return bool(deep_gemm.fp8_paged_mqa_logits and deep_gemm.fp8_mqa_logits)
    except (ImportError, AttributeError):
        return False


def _pc(tp=1, dp=1, ep=1, ws=1):
    p = ops.ParallelismConfig()
    p.tp_size = p.ffn_tp_size = tp
    p.dp_size, p.ep_size, p.world_size, p.local_world_size = dp, ep, ws, ws
    return p


def _cg(step, mut=None, wu=1):
    for _ in range(wu):
        step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = step()
    if mut is not None:
        mut()
    g.replay()
    torch.cuda.synchronize()
    return out


@contextmanager
def _no_sync(host=False):
    if host:
        f = mock.Mock(side_effect=AssertionError("CG host sync"))
        with mock.patch.multiple(torch.Tensor, cpu=f, item=f, tolist=f):
            yield
        return
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _chk_lin(fn, shapes, ms_fn, cg_sh, cg_ms, atol):
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for (h, od), dt in product(shapes, (_BF16, _FP16)):
            w = _rn((od, h), _F32, 0.02 if od < 100 else 0.05)
            for m in ms_fn(h, dt):
                x = _rn((m, h), dt)
                o = fn(x, w)
                assert (o.dtype, o.shape) == (_F32, (m, od))
                if m > 0:
                    r = F.linear(x.float(), w)
                    assert _cos(o, r) > 0.99999
                    _cl(o, r, 1e-4, atol)
        wg = _rn(cg_sh, _F32, 0.02 if cg_sh[0] < 100 else 0.05)
        for m in cg_ms:
            xg = _rn((m, cg_sh[1]))
            og = _cg(lambda: fn(xg, wg), lambda: xg.normal_())
            _cl(og, F.linear(xg.float(), wg), 1e-4, atol)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _write_oe_ckpt(td, tbls, pfx="oe"):
    wm = {}
    for j, t in enumerate(tbls):
        fn, k = f"{pfx}{j}.safetensors", f"model.oe_embed_tokens{j}.weight"
        save_file({k: t.cpu()}, os.path.join(td, fn))
        wm[k] = fn
    with open(os.path.join(td, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": wm}, f)


def _oe_bundle(vocab=2048, h=64, oe_d=48, ng=16, ratio=3.125, mrg=False, cuda=False):
    dev, cfg = ("cuda" if cuda else "cpu"), ModelConfig()
    cfg.ckpt_path, cfg.vocab_size, cfg.hidden_size = "", vocab, h
    ok = "oe_neighbor_num oe_split_num oe_vocab_size_ratio eos_token_id"
    ok += " oe_ignore_tokens enable_over_embedding"
    cfg.longcat_extra_config = _dz(ok, [5, 4, ratio, 2, (199, 224), True])
    mods, _, _ = lc.build_oe_hash_tables(vocab, ratio, 5, 4, mrg, device=dev)
    tbls = [_rn((int(mods[j]), oe_d), _BF16, 0.05, dev).clone() for j in range(ng)]
    w_e = _rn((vocab, h), _BF16, 0.05)
    w_p = _rn((ng, oe_d, h), _BF16, 0.05).contiguous()
    ws = {W.embedding: w_e, LongCatW.lc_oe_proj_stacked: w_p}
    return cfg, ops.ParallelismConfig(), ws, tbls


def _run_router():
    er = rz_t._eager_longcat_router
    er0 = lambda l, b: er(l, b, 12, 768, 128, 9.0, -1, "identity")

    def chk(w, i, z, wr, ir, zr, r=1e-4, a=1e-5):
        _cl(w.float(), wr.float(), r, a)
        assert _EQ(i.to(_I64), ir.to(_I64))
        _cl(z.float(), zr.float())

    g0 = ((0, 1, 17, 256, 2300), (_F32, _BF16), (1, 0), ("identity", "drop"), (-1, 0))
    for t, dt, hb, zt, sent in product(*g0):
        lg, b = _rn((t, 896), dt), (_rn((896,), _F32, 0.1) if hb else None)
        wt, it, zto = _rtr(lg, b, zero_id_sentinel=sent, zero_expert_type=zt)
        wr, ir, zr = er(lg, b, 12, 768, 128, 9.0, sent, zt)
        assert (wt.dtype, it.dtype, zto.dtype) == (_F32, _I32, _BF16)
        if t == 0:
            assert wt.shape == (0, 12)
            continue
        sc = torch.softmax(lg.float(), dim=-1)
        sb = sc + b.unsqueeze(0) if b is not None else sc
        tv = torch.topk(sb, k=13, dim=-1, sorted=True).values
        tf = (tv[:, :12] - tv[:, 1:13]).abs().min(dim=-1).values > 1e-6
        if tf.any():
            chk(wt[tf], it[tf], zto[tf], wr[tf], ir[tf], zr[tf], 1e-4, 1e-4)
        st, sr = wt.sum(-1) + zto.float()[:, 0], wr.sum(-1) + zr.float()[:, 0]
        _cl(st, sr, 1e-2, 5e-2)
    torch.manual_seed(23)
    lg, b = _rn((33, 896), _BF16, 3.0), _rn((896,), _F32, 0.01)
    sc = torch.softmax(lg.float(), dim=-1)
    _, ti = torch.topk(sc + b.unsqueeze(0), k=12, dim=-1, sorted=True)
    wr, zm = sc.gather(1, ti) * 9.0, ti >= 768
    zr = torch.where(zm, wr.bfloat16().float(), 0.0).sum(-1, keepdim=True).bfloat16()
    ir, we = torch.where(zm, -1, ti).to(_I32), torch.where(zm, torch.zeros_like(wr), wr)
    for res in (lc.fused_longcat_router(lg, e_score_correction_bias=b), er0(lg, b)):
        chk(*res, we, ir, zr, 1e-3, 1e-4)
    lg, b = _rn((65, 896), _F32), _rn((896,), _F32, 0.1)
    kw = {"zero_id_sentinel": -1, "zero_expert_type": "identity"}
    w32, i32_, z32 = _rtr(lg, b, out_ids_dtype=_I32, use_routing_flash=False, **kw)
    w64, i64_, z64 = _rtr(lg, b, out_ids_dtype=_I64, **kw)
    wp, ip, zp = _rtr(lg, b, out_ids_dtype=_I32, pad_topk_to=16, **kw)
    assert i32_.dtype == _I32 and i64_.dtype == _I64 and _EQ(i64_, i32_.to(_I64))
    assert _EQ(ip, F.pad(i32_, (0, 4), value=-1)) and _EQ(zp, z32)
    assert _EQ(wp, F.pad(w32, (0, 4), value=0.0))
    _cl(w64, w32, 1e-4, 1e-4), _cl(z64, z32)
    torch.manual_seed(137)
    ms = (0, 1, 2, 4, 8, 12, 16, 17, 32, 64, 128, 256, 512, 1024)
    sh, fn_l = ((512, 896), (4096, 896)), lc.fused_router_linear_fp32
    _chk_lin(fn_l, sh, lambda _h, _d: ms, (896, 4096), (4, 32, 640), 2e-3)
    try:
        from rtp_llm.ops import rtp_llm_ops

        op = rtp_llm_ops.longcat_routing_flash
    except (ImportError, AttributeError):
        return
    bufs = lambda n: (_em((n, 12)), _em((n, 12), _I32), _em((n, 1), _BF16))
    torch.manual_seed(31)
    lg, b = _rn((997, 896), _F32, 3.0), _rn((896,), _F32, 0.01)
    wc, ic, zc = bufs(997)
    assert op(lg, b, ic, wc, zc, 768, 9.0)
    wt, it, _ = _rtr(lg, b)
    chk(wc, ic, zc, *er0(lg, b), 1e-5, 1e-6)
    assert _EQ(it, ic) and _EQ(wt, wc)
    lg, b = _rn((17, 896), _F32), _rn((896,), _F32, 0.01)
    wo, io_, zo = bufs(17)
    ul = _CAT([_z((1,), _F32), lg.reshape(-1)])[1:].view(17, 896)
    ub, base = _CAT([_z((1,), _F32), b])[1:], [lg, b, io_, wo, zo]
    swaps = [(0, ul), (1, ub), (0, lg.bfloat16()), (1, b.bfloat16()), (1, b[:64])]
    swaps += [(2, io_[:, :8]), (4, zo.cpu())]
    if torch.cuda.device_count() > 1:
        swaps.append((4, zo.to("cuda:1")))
    for pos, val in swaps:
        assert not op(*base[:pos], val, *base[pos + 1 :], 768, 9.0)
    for cl, cb in ((lg.bfloat16(), b), (ul, ub)):
        chk(*_rtr(cl, cb), *er0(cl, cb), 1e-2, 2e-3)
    torch.manual_seed(41)
    lg, ninf = _rn((16, 896), _F32), float("-inf")
    b1, b2 = _fl((896,), -2e5, _F32), _fl((896,), ninf, _F32)
    b3 = _fl((896,), ninf, _F32)
    b1[:64], b1[64:128], b3[:4] = _rn((64,), _F32, 0.01), ninf, 0.05
    b2[:6], b2[6:24] = 0.05, torch.linspace(-1.5e5, -4e5, 18, device="cuda")
    for idx, bi in enumerate((b1, b2, b3)):
        wc, ic, zc = bufs(16)
        assert op(lg, bi, ic, wc, zc, 768, 9.0) and _all_fin(wc) and _all_fin(zc)
        if idx < 2:
            chk(wc, ic, zc, *er0(lg, bi), 1e-4, 1e-5)
        for r in ic.tolist():
            a = [e for e in r if e >= 0]
            assert len(a) == len(set(a))
        assert ((ic >= -1) & (ic < 768)).all().item()


def _run_scmoe():
    torch.manual_seed(113)
    f3, e3 = lc.fused_scmoe_3way_add, rz_t._eager_scmoe_3way_add
    f3n = lc.fused_scmoe_3way_add_rmsnorm
    fz, ez = lc.fused_zero_expert_residual, rz_t._eager_zero_expert_residual
    th_c = ((0, 512), (1, 512), (17, 4096), (256, 4096))
    for dt, (t, h) in product((_BF16, _FP16, _F32), th_c):
        rt, at = (1e-5, 1e-5) if dt == _F32 else (1e-2, 2e-2)
        a, b, c, u = [_rn((t, h), dt) for _ in range(4)]
        zs = _rd((t, 1), _BF16 if dt != _F32 else dt)
        o2 = f3(a, b, c, zero_x=u, zero_scale=zs)
        o1 = f3(a, b, c, zero_x=u, zero_scale=zs.squeeze(-1))
        assert (o2.shape, o2.dtype) == ((t, h), dt)
        if t == 0:
            continue
        _cl(o2, e3(a, b, c, zero_x=u, zero_scale=zs), rt, at)
        assert _EQ(o2, o1)
        if dt in (_BF16, _F32) and h == 512:
            wr, a0, b0 = _rn((h,), dt) + 1.0, a.clone(), b.clone()
            nt, rt_ = lc.fused_add_rmsnorm(a, b, wr, eps=1e-5)
            nr, rr = rz_t._eager_add_rmsnorm(a, b, wr, eps=1e-5)
            assert _EQ(a, a0) and _EQ(b, b0)
            _cl(rt_, rr, rt, at), _cl(nt, nr, rt, at)
            zi = _rd((t, 1), dt)
            zr = ez(a, b, zi)
            _cl(fz(a, b, zi), zr, rt, at), _cl(fz(a, b, zi[:, 0]), zr, rt, at)
            _cl(f3(a, b, c), e3(a, b, c), rt, at)
        if dt == _BF16:
            assert _cos(o2, f3(a, b, fz(c, u, zs))) > 0.99995
    bk, zn = _rn((32, 1024)), _rd((16, 1), _BF16)
    s0, s1, s2, s3 = bk[::2, ::2], bk[1::2, ::2], bk[::2, 1::2], bk[1::2, 1::2]
    assert not s0.is_contiguous()
    kw_s = {"zero_x": s3, "zero_scale": zn}
    _cl(f3(s0, s1, s2, **kw_s), e3(s0, s1, s2, **kw_s))
    for h, t in product((256, 6144), (0, 1, 16, 137)):
        nw = _rn((h,), _BF16, 0.1) + 1.0
        rms = RMSNorm(nw, eps=1e-5)
        a, b, c, u = [_rn((t, h)) for _ in range(4)]
        zs = _rd((t, 1), _BF16)
        for kw in ({}, {"zero_x": u, "zero_scale": zs}):
            so, no = f3n(a, b, c, nw, eps=1e-5, **kw)
            rs = f3(a, b, c, **kw)
            assert _EQ(so, rs)
            if t > 0:
                _cl(no.float(), rms(rs).float())
    nw, zg = _rn((6144,), _BF16, 0.1) + 1.0, _rd((16, 1), _BF16)
    ag, bg, cg, ug = [_rn((16, 6144)) for _ in range(4)]
    kw_g = {"zero_x": ug, "zero_scale": zg}
    mut = lambda: ([t.normal_() for t in (ag, bg, cg, ug)], zg.uniform_(0.0, 2.0))
    step = lambda: (f3(ag, bg, cg, **kw_g), *f3n(ag, bg, cg, nw, eps=1e-5, **kw_g))
    o3g, sg, ng = _cg(step, mut)
    _cl(o3g, e3(ag, bg, cg, **kw_g))
    rs, rn_ = f3n(ag, bg, cg, nw, eps=1e-5, **kw_g)
    assert _EQ(sg, rs) and _EQ(ng, rn_)
    vals = [m.value for m in moe_t.ExecutorType]
    assert len(vals) == len(set(vals))
    for t in (1, 5, 33):
        ids = _ri(0, 32, (t, 12), _I64, "cpu")
        ids[:, :8] = -1
        st, ei, np_ = moe_k.moe_align_block_size_torch(ids.to("cuda", _I32), 16, 32)
        assert ((st >= 0) & (st <= t * 12)).all() and int(np_.item()) % 16 == 0
        assert ((ei >= 0) & (ei <= 32)).all()
    cfg = ModelConfig()
    cfg.expert_num, cfg.moe_k, cfg.moe_topk_group, cfg.hidden_size = 64, 12, 1, 128
    cfg.moe_inter_size = cfg.inter_size = 256
    cfg.moe_style, cfg.routed_scaling_factor, cfg.quant_config = 1, 9.0, None
    cfg.longcat_extra_config = {"zero_expert_num": 16, "zero_expert_type": "identity"}
    g_w, b_w = _rn((128, 80), _F32, 0.2), _rn((80,), _F32, 0.1)
    ws = {W.moe_gate: g_w, W.e_score_correction_b: b_w}
    rk = "tp_collective_size MAX_SUPPORTED_TOPK"
    rk += " max_dispatch_tokens_per_rank router_type"
    mk_rt = lambda k_, d_, r_: _NS(**_dz(rk, [1, k_, d_, lambda: r_]))
    rt0 = mk_rt(0, 0, moe_t.RouterType.PURE_TP)
    ex_ns = lambda e: _NS(executor_type=lambda: e)
    mk = lambda et: _NS(fused_experts=ex_ns(et), router=rt0, topk_ids_dtype=_I32)
    p1, p8 = _pc(1, 1, 1, 1), _pc(1, 8, 8, 8)
    FM, DM = moe_t.ExecutorType.FUSED_MOE, moe_t.ExecutorType.DEEPGEMM_MASKED
    for par, et, exp in ((p1, FM, 0), (p1, DM, -1), (p8, FM, -1)):
        with mock.patch.object(
            FusedMoeFactory, "create_fused_moe", return_value=mk(et)
        ):
            sc0 = sc_m.LongCatScMoE(cfg, par, ws, moe_config=ops.MoeConfig())
            assert sc0.zero_id_sentinel == exp
    esc, rec = torch.arange(1, 65, device="cuda", dtype=_F32) * 0.01, []

    def fsum(h, tw, ti):
        if h.shape[0] == 0:
            return h.clone()
        s = torch.where(ti >= 0, tw.float() * esc[ti.clamp(0, 63)], 0.0)
        return (h.float() * s.sum(-1, keepdim=True)).to(h.dtype)

    class _FM:
        router = mk_rt(11, 8, moe_t.RouterType.DEEPEP_LOW_LATENCY)
        fused_experts, topk_ids_dtype = _NS(executor_type=lambda: DM), _I64

        def __call__(
            self, *, hidden_states, topk_weights, topk_ids, activation="SiGLU"
        ):
            nt_, nk_ = int(hidden_states.shape[0]), int(topk_ids.shape[1])
            rec.append((nt_, nk_))
            assert activation == "SiGLU" and nt_ <= 8 and 0 < nk_ <= 11
            return fsum(hidden_states, topk_weights, topk_ids)

    with mock.patch.object(FusedMoeFactory, "create_fused_moe", return_value=_FM()):
        mc = ops.MoeConfig()
        sc = sc_m.LongCatScMoE(cfg, p8, ws, moe_config=mc, enable_cuda_graph=True)
    assert (sc._topk_slices, sc.ll_max_tokens) == (((0, 6), (6, 12)), 8)
    h = _rn((19, 128), _F32)
    och = sc(h, moe_token_chunks=3)
    assert rec == [(8, 6), (8, 6), (8, 6), (8, 6), (3, 6), (3, 6)]
    ra = (lc.fused_router_linear_fp32(h, sc.gate_weight_t), sc.e_score_correction_bias)
    tw, ti, zs = lc.fused_longcat_router(*ra, 12, 64, 16, 9.0, -1, "identity", _I64)
    _cl(och, fz(fsum(h, tw, ti), h, zs), 1e-5, 1e-5)
    rec.clear()
    assert (sc(h[:0], moe_token_chunks=3).shape, rec) == ((0, 128), [(0, 6)] * 6)
    mul = lambda y, sk: y * 2 if not sk else y
    lin = lambda w: (lambda x, skip_allreduce=False: mul(x @ w, skip_allreduce))
    att = lambda w: (
        lambda x, *a, skip_allreduce=False, **k: (mul(x @ w, skip_allreduce), None)
    )
    rms = lambda: RMSNorm(_rn((256,), _BF16, 0.1) + 1.0, eps=1e-5)
    mw = lambda: _rn((256, 256), _BF16, 0.05)
    x, nw, calls = _rn((8, 256)), _rn((256,), _BF16, 0.1) + 1.0, []
    nv = lambda cap: _NS(ar_slot_bytes=cap, can_all_reduce=lambda t: t.numel() > 0)

    def ff(p, r, w, eps, _g):
        calls.append(tuple(p.shape))
        add, nm = lc.fused_add_rmsnorm(r, p * 2, w, eps=eps)
        return nm, add

    k0 = "layer_idx parallelism_config layernorm_eps is_moe use_scmoe is_cp"
    k0 += " _can_overlap_mlp _can_overlap_attn can_overlap_alt_stream alt_stream"
    for use_sc, exp_c, fbc in ((True, 3, nv(16)), (False, 2, None)):
        ly = object.__new__(sc_m.LongCatDecoderLayer)
        torch.nn.Module.__init__(ly)
        v0 = [0, _pc(2, 1, 1, 2), 1e-5, use_sc, use_sc] + [False] * 4 + [None]
        ly.__dict__.update(_dz(k0, v0))
        ly.input_layernorm_0, ly.post_attention_layernorm_0 = rms(), rms()
        ly.self_attn_0, ly.mlp_0, ly.moe = att(mw()), lin(mw()), None
        if use_sc:
            ly.input_layernorm_1, ly.post_attention_layernorm_1 = rms(), rms()
            ly.self_attn_1, ly.mlp_1, wm = att(mw()), lin(mw()), mw()
            z25 = lambda u: _fl((u.shape[0], 1), 0.25, u.dtype)
            ly.moe = lambda u, _c=1, *, return_zero_scale=False, **_kw: (
                (u @ wm, z25(u)) if return_zero_scale else (u @ wm)
            )
        p = mock.patch.object

        def run_ly(comm, nxt):
            kw = {"next_norm_weight": nw, "next_norm_eps": 1e-5} if nxt else {}
            with p(sc_m, "get_nvlink_comm", return_value=comm), p(
                sc_m, "all_reduce_residual_rmsnorm", side_effect=ff
            ), p(sc_m, "all_reduce", side_effect=lambda t, group=None: t * 2):
                return ly(x, fmha_impl=None, **kw)

        calls.clear()
        of, nf = run_ly(nv(1 << 20), True)
        assert len(calls) == exp_c
        calls.clear()
        ob = run_ly(fbc, False)
        assert len(calls) == 0
        _cl(of, ob, 0, 0) if use_sc else _cl(of.float(), ob.float())
        _cl(nf.float(), RMSNorm(nw, eps=1e-5)(ob).float())


def _run_oe_core():
    rag, erag = lc.compute_oe_ngram_ids_ragged, oe_t._eager_compute_oe_ngram_ids_ragged
    pag = lc.write_and_compute_oe_ngram_ids_paged
    mods, _, offs = lc.build_oe_hash_tables(163968, 0.5, device="cuda")
    w1, seq = _on((16, 5), _I64), [5, 199, 200, 7, 221, 223, 8, 9, 224, 10, 11, 12]
    ids = _i64(seq)
    out = rag(ids, None, mods, w1, offs, eos_token_id=2, ignore_min=199, ignore_max=224)
    torch.testing.assert_close(out, erag(ids, None, mods, w1, offs, 2, 199, 224))
    for pos in (3, 6, 7, 9, 11):
        toks, alive = [seq[pos]], True
        for step in range(1, 5):
            p = pos - step
            t = seq[p] if (alive and p >= 0) else 0
            alive = alive and p >= 0 and t != 2 and not (199 <= t < 224)
            toks.append(t if alive else 0)
        exp = (w1 * _i64(toks)[None]).sum(1) % mods + offs
        torch.testing.assert_close(out[:, pos], exp)
    mods, w, offs = lc.build_oe_hash_tables(163968, 100.567, 5, 4, True, device="cuda")
    s1, s2 = [10, 200, 2, 300, 400, 500, 2, 600, 210], [15, 25, 35, 45, 55, 65]
    pk, cu = _i64(s1 + s2), _i32([0, len(s1), len(s1), len(s1) + len(s2)])
    assert rag(pk[:0], None, mods, w, offs, eos_token_id=2).shape == (16, 0)
    ref = erag(pk, cu, mods, w, offs, 2)
    assert _EQ(rag(pk, cu, mods, w, offs, eos_token_id=2), ref)
    pa = (_fl((16, 4), -1), _i32([[0, 2, 5, 7], [1, 3, 6, 8]]), mods, w, offs, 2)
    ia = pag(_i64(s1[:6] + s2[:3]), _i32([0, 6, 9]), _i32([0, 0]), *pa)
    ib = pag(_i64(s1[6:] + s2[3:]), _i32([0, 3, 6]), _i32([6, 3]), *pa)
    assert _EQ(ia[:, :6], ref[:, :6]) and _EQ(ia[:, 6:], ref[:, 9:12])
    assert _EQ(ib[:, :3], ref[:, 6:9]) and _EQ(ib[:, 3:], ref[:, 12:])
    mc, wc, oc = lc.build_oe_hash_tables(1024, 0.5, 5, 4, True, device="cuda")
    tc = int((oc[-1] + mc[-1]).item())
    nids, ncu = _i32([-1, 10, -42, 7, 15, -3]), _i32([0, 3, 6])
    orag = rag(nids, ncu, mc, wc, oc)
    opag = pag(nids, ncu, _i32([0, 0]), _z((2, 8), _I32), _i32([[0], [1]]), mc, wc, oc)
    for oo in (orag, opag):
        assert (oo >= oc[:, None]).all().item() and (
            oo < (oc + mc)[:, None]
        ).all().item()
    qt_c = _ri(-127, 127, (tc, 16), _I8)
    emb = oe_t.lookup_quantized_oe(orag[0], qt_c, _on((tc,), _F32), _BF16)
    assert tuple(emb.shape) == (6, 16) and _all_fin(emb)
    pm, epm = lc.fused_oe_partial_mean, oe_t._eager_fused_oe_partial_mean
    for t in (0, 1, 17, 256):
        we, po = _rn((t, 256)), _rn((16, t, 256))
        osum, ids = _rn((t, 256), _F32), _ri(180, 260, (t,))
        tm = lc.fused_oe_17way_mean(we, po, ids, 199, 224)
        _cl(tm, oe_t._eager_fused_oe_17way_mean(we, po, ids, 199, 224, None))
        ign = (ids >= 199) & (ids < 224)
        if ign.any():
            assert _EQ(tm[ign], we[ign])
        _cl(pm(we, osum, ids, 16, 199, 224), epm(we, osum, ids, 16, 199, 224, None))
        m = (ids == 180) | ign
        _cl(pm(we, osum, ids, 16, 199, 224, m), epm(we, osum, ids, 16, 199, 224, m))
    g = 1024**3
    for ws, mem, exp in ((8, 275 * g, (False, True)), (8, 96 * g, (True, False))):
        res_p = lc.resolve_oe_placement(ws, 16, 270 * g, device_total_mem_bytes=mem)
        assert res_p == exp
    got_p = lc.resolve_oe_placement(1, 16, 270 * g, device_total_mem_bytes=275 * g)
    assert got_p == (True, False)
    cb, cf = ModelConfig(), ModelConfig()
    cb.quant_config, cf.quant_config = None, Fp8BlockWiseQuantConfig(is_quanted=True)
    q0, q1 = ((cb, 16 << 20), "none"), ((cb, 8 * g), "int8")
    q2, q3 = ((cb, 8 * g, "none"), "none"), ((cf, 16 << 20), "int8")
    assert all(lc.resolve_oe_quant_mode(*a_) == e_ for a_, e_ in (q0, q1, q2, q3))
    tbl, qids = _rn((1024, 64), _BF16, 0.05), _ri(0, 1024, (257,))
    re_ = F.embedding(qids, tbl).float()
    rms = torch.sqrt(torch.mean(re_.pow(2))).item()
    for mode, tol in (("int8", 0.02), ("fp8", 0.08)):
        if mode == "fp8" and not _FP8_OK:
            continue
        out = oe_t.lookup_quantized_oe(qids, *oe_t.quantize_oe_table(tbl, mode), _BF16)
        assert out.shape == (257, 64) and _cos(out, re_) > 0.999
        assert torch.sqrt(F.mse_loss(out.float(), re_)).item() / rms < tol
    fc, up = mock.MagicMock(), _ri(-127, 127, (16, 32), _I8, "cpu").contiguous()
    dev_c = torch.device("cuda")
    with mock.patch.object(oe_m, "_device_pageable_memory_access", return_value=True):
        got = oe_m._register_host_table_uva(fc, up, False, dev_c, True)
    assert got == (int(up.data_ptr()), False)
    fc.cudaHostGetDevicePointer.assert_not_called()
    cudart = oe_m._get_cudart()
    if cudart is None:
        return
    cpu_t = [_rn((256, 128), _BF16, 1.0, "cpu").pin_memory() for _ in range(16)]
    dps = [oe_m._get_uva_dev_ptr(cudart, int(t.data_ptr())) for t in cpu_t]
    if all(d is not None for d in dps):
        ptrs, uids, buf = _i64(dps), _ri(0, 256, (16, 16)), _em((16, 16, 128), _BF16)
        g_fn = lambda: lc.gather_oe_host_uva(uids, ptrs, 128, _BF16, out=buf)
        _cg(g_fn, lambda: uids.random_(0, 256), wu=2)
        u_c = uids.cpu()
        assert _EQ(buf, torch.stack([cpu_t[j][u_c[j]] for j in range(16)]).cuda())
    bf_t = [_rn((512, 128), _BF16, 0.05, "cpu").contiguous() for _ in range(4)]
    uids = _ri(0, 512, (4, 97))
    for mode in ("int8", "fp8"):
        if mode == "fp8" and not _FP8_OK:
            continue
        qt, scs = zip(*(oe_t.quantize_oe_table(t.cuda(), mode) for t in bf_t))
        qc = [t.cpu().contiguous() for t in qt]
        sc_cat, soffs = _CAT(scs).contiguous(), _i64([i * 512 for i in range(4)])
        dps, regs = [], []
        for t in qc:
            dp, wr = oe_m._register_host_table_uva(cudart, t, True, dev_c)
            if dp == 0:
                oe_m._unregister_uva_addrs(cudart, regs)
                return
            if wr:
                regs.append(int(t.data_ptr()))
            dps.append(dp)
        ptrs, dt0 = _i64(dps), qc[0].dtype
        try:
            r1 = lambda j, c: (qc[j][c[j]].cuda().float() * scs[j][c[j]][:, None])
            ref_deq = lambda c: torch.stack(
                [r1(j, c.cpu()).to(_BF16) for j in range(4)]
            )
            gkw = {"scales": sc_cat, "scale_offsets": soffs, "out_dtype": _BF16}
            out = lc.gather_oe_host_uva(uids, ptrs, 128, dt0, **gkw)
            bref = torch.stack([bf_t[j][uids.cpu()[j]] for j in range(4)]).cuda()
            assert out.dtype == _BF16 and _EQ(out, ref_deq(uids))
            csm = _CS(out.float().reshape(-1, 128), bref.float().reshape(-1, 128), -1)
            assert csm.mean().item() > 0.999
            ob = torch.empty_like(out)
            g_fn = lambda: lc.gather_oe_host_uva(uids, ptrs, 128, dt0, out=ob, **gkw)
            _cg(g_fn, lambda: uids.random_(0, 512))
            assert _EQ(ob, ref_deq(uids))
            big = _rn((70000, 64), _BF16, 0.05, "cpu")
            qh, sch = oe_t.quantize_oe_table_host(big, mode, dev_c)
            qg, scg = oe_t.quantize_oe_table(big.cuda(), mode)
            assert _EQ(qh, qg.cpu()) and _EQ(sch, scg.cpu())
        finally:
            oe_m._unregister_uva_addrs(cudart, regs)


def _run_oe_lifecycle():
    torch.manual_seed(4242)
    FOE = oe_m.FusedOverEmbedding
    cfg, pc, ws, tbls = _oe_bundle()
    cl_t = lambda: [t.clone() for t in tbls]
    mk_f = lambda **k: FOE(cfg, pc, ws, **k)
    ob = mk_f(cpu_oe_tables=cl_t())
    oq = mk_f(cpu_oe_tables=cl_t(), oe_quant_mode="int8")
    toks = _ri(0, 2048, (37,))
    assert oq._cpu_oe_scales is not None and oq._cpu_oe_scales.is_cuda
    assert oq._cpu_oe_tables[0].dtype == _I8
    bq = sum(t.numel() * t.element_size() for t in oq._cpu_oe_tables) * 2
    assert abs(bq - sum(t.numel() * t.element_size() for t in tbls)) < 1e-6
    out_q = oq(toks)
    assert _cos(out_q, ob(toks)) > 0.999
    onu = mk_f(cpu_oe_tables=cl_t(), oe_quant_mode="int8", uva_mode="off")
    assert not onu.uva_enabled and _EQ(out_q, onu(toks))
    t1k, o1k = _ri(0, 2048, (1024,)), _ri(0, 2048, (1024,))
    r_t, r_o = oq(t1k), oq(o1k)
    st = oq.start_oe_prefetch(t1k)
    assert st is not None and st["oe_emb"].is_cuda
    assert _EQ(oq(t1k, oe_prefetch=st), r_t) and oq._prefetch_state is None
    assert oq.start_oe_prefetch(t1k) is not None and _EQ(oq(t1k), r_t)
    assert _EQ(oq(o1k, oe_prefetch=oq.start_oe_prefetch(t1k)), r_o)
    assert oq._prefetch_state is None and oq.start_oe_prefetch(t1k[:64]) is None
    assert _EQ(ob(t1k, oe_prefetch=ob.start_oe_prefetch(t1k)), ob(t1k))
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as ckpt, tempfile.TemporaryDirectory() as sd:
        _write_oe_ckpt(ckpt, tbls)
        cfg.ckpt_path = ckpt
        mk_shm = lambda: mk_f(oe_quant_mode="int8", shm_dir=sd)
        orph = os.path.join(sd, "longcat_oe_deadbeef00000000")
        os.makedirs(orph, exist_ok=True)
        open(os.path.join(orph, "live.lock"), "w").close()
        wr = mk_shm()
        assert wr._cpu_oe_tables is None
        ow = wr(toks)
        root = wr._oe_shm_root()
        assert root is not None and wr._cpu_oe_tables[0].dtype == _I8
        assert _EQ(out_q, ow) and not os.path.exists(orph) and wr._shm_written
        fns = "READY meta.json live.lock table0.bin scales0.bin table15.bin".split()
        assert all(os.path.exists(os.path.join(root, fn)) for fn in fns)
        rd = mk_shm()
        with mock.patch.object(
            rd, "_load_cpu_oe_tables", side_effect=AssertionError("s")
        ):
            or_ = rd(toks)
        assert rd._tables_from_shm and _EQ(or_, ow)
        if oe_m._device_pageable_memory_access():
            assert rd.uva_enabled
        wr.close()
        assert os.path.isdir(root) and oe_m._sweep_orphan_shm_dirs(sd) == 0
        rd.close()
        assert not os.path.exists(root)
        p1 = mk_shm()
        rb = p1._oe_shm_root()
        p0 = os.path.join(ckpt, "oe0.safetensors")
        save_file({"model.oe_embed_tokens0.weight": tbls[0] * 2.0}, p0)
        p2 = mk_shm()
        assert rb != p2._oe_shm_root()
        p1.close(), p2.close()
    torch.manual_seed(131)
    owned, rcs = [0, 4, 8, 12], [512, 600, 700, 800]
    raws = [_rn((rc, 64), _BF16, 0.05) for rc in rcs]
    proj = _rn((4, 64, 256), _BF16, 0.05)
    p2d = proj.reshape(256, 256).contiguous()
    offs, own_t = _i64([sum(rcs[:i]) for i in range(4)]), _i64(owned)
    lkp, lq = oe_t.lookup_merged_sharded_oe, oe_t.lookup_quantized_oe

    def mk_ids(t):
        a = _z((16, t), _I64)
        for i, g in enumerate(owned):
            a[g] = _ri(0, rcs[i], (t,))
        return a

    for mode in ("int8", "fp8", "none"):
        if mode == "fp8" and not _FP8_OK:
            continue
        if mode == "none":
            qts, scs, mt, ms = raws, None, _CAT(raws).contiguous(), None
        else:
            qts, scs = zip(*(oe_t.quantize_oe_table(t, mode) for t in raws))
            mt, ms = _CAT(qts).contiguous(), _CAT(scs).contiguous()
        for t in (0, 1, 17, 256):
            aids = mk_ids(t)
            for iv in (aids, aids.transpose(0, 1).contiguous().transpose(0, 1)):
                e2 = lkp(iv, offs, mt, _BF16, scales=ms, owned_indices=own_t)
                assert e2.shape == (t, 256)
                if t > 0:
                    f_e = lambda i, g: lq(aids[g], qts[i], scs[i], _BF16)
                    rows = [
                        f_e(i, g) if scs else F.embedding(aids[g], qts[i])
                        for i, g in enumerate(owned)
                    ]
                    ref_m = torch.bmm(torch.stack(rows), proj).float().sum(0)
                    assert _cos(torch.mm(e2, p2d), ref_m) > 0.99995
        if mode == "int8":
            ig = mk_ids(32)
            l_ig = lambda: lkp(ig, offs, mt, _BF16, scales=ms, owned_indices=own_t)
            run_oe = lambda: l_ig() @ p2d
            mut_oe = lambda: [ig[g].random_(0, rcs[i]) for i, g in enumerate(owned)]
            assert _EQ(_cg(run_oe, mut_oe), run_oe())
    cfg, pc1, ws, ftbls = _oe_bundle(1024, 256, 64, 16, 1.0, True, True)
    bw = {
        W.embedding: ws[W.embedding],
        LongCatW.lc_oe_proj_stacked: ws[LongCatW.lc_oe_proj_stacked],
    }
    fw = {**bw, LongCatW.lc_oe_embed_merged: _CAT(ftbls).contiguous().clone()}
    oe_full = FOE(cfg, pc1, fw, oe_quant_mode="int8", oe_gpu_shard=False)
    stoks = _ri(0, 1024, (97,))
    ref_out = oe_full(stoks)

    def ver2(c_, disk=False):
        dts, parts, pc2 = [], [], ops.ParallelismConfig()
        ar = lambda t: (dts.append(t.dtype), parts.append(t.clone()), t)[2]
        for r in range(2):
            sh = {j: ftbls[j].clone() for j in range(16) if j % 2 == r}
            kw = {"oe_gpu_shard": True} if disk else {"sharded_oe_tables": sh}
            kw |= {"shard_rank": r, "shard_world_size": 2, "all_reduce_fn": ar}
            rm = FOE(c_, pc2, bw, oe_quant_mode="int8", **kw)
            assert rm._sharded_merged_table is not None
            assert rm._sharded_merged_scales is not None
            if disk:
                assert rm._cpu_oe_tables is None
            else:
                ptr = rm._sharded_merged_table.untyped_storage().data_ptr()
                for tv in rm.sharded_oe_tables.values():
                    assert tv.untyped_storage().data_ptr() == ptr
            rm(stoks)
        ps = (parts[0].float() + parts[1].float()).to(_BF16)
        we0 = oe_full.embed_tokens(stoks.to(_I32))
        so = lc.fused_oe_partial_mean(we0, ps, stoks, 16, 199, 224)
        assert _cos(so, ref_out) > 0.9999
        return dts

    assert ver2(cfg) == [_BF16, _BF16]
    with tempfile.TemporaryDirectory() as td:
        _write_oe_ckpt(td, ftbls, "oe_shard_")
        cc = ModelConfig()
        cc.vocab_size, cc.hidden_size, cc.ckpt_path = 1024, 256, td
        cc.longcat_extra_config = dict(cfg.longcat_extra_config)
        ver2(cc, disk=True)


def _run_indexer(tc):
    def mk_fp8c(nb, eb, sb, d):
        tot = nb * eb
        ka = _rn((tot, d), _BF16, 0.5)
        pk = _z((nb * (eb // sb), sb, idx_f.INDEXER_ENTRY_BYTES))
        idx_f.quantize_k_into_cache(ka, _ar(tot, _I64), pk)
        return ka, pk

    def ovl(a, b):
        ps = [(_pset(x), _pset(y)) for x, y in zip(a.tolist(), b.tolist())]
        return sum(len(x & y) for x, y in ps) / max(sum(len(x) for x, _ in ps), 1)

    def mk_bidx(h, ql, nh, hd, topk, neox, cs_len):
        ac, rc = ops.AttentionConfigs(), ops.RopeConfig()
        rc.indexer_is_neox_style = neox
        ac.rope_config, ac.indexer_head_num = rc, nh
        ac.indexer_head_dim, ac.indexer_topk = hd, topk
        w = {W.mla_indexer_qb_w: _rn((ql, nh * hd), _BF16, 0.05)}
        w[W.mla_indexer_k_w] = _rn((h, hd), _BF16, 0.05)
        w[W.mla_indexer_k_norm_w] = _on((hd,))
        w[W.mla_indexer_weights_proj_w] = _rn((h, nh), _BF16, 0.1)
        cs_ = {W.rope_cos_sin_cache: _rn((cs_len, hd // 2), _F32, 0.4)}
        return idx_b.LongCatBf16Indexer(ac, w, cs_, 0, 1e-5, None, ops.HWKernelConfig())

    inv_f = 1.0 / (1e4 ** (torch.arange(0, 64, 2, device="cuda").float() / 64.0))
    fr = torch.outer(_ar(4096, _F32), inv_f)
    cs, knw = _CAT([fr.cos(), fr.sin()], dim=-1).contiguous(), _rn((128,)) + 1.0
    qknr = lc.fused_indexer_q_k_norm_rope
    for t in (0, 1, 17, 256):
        q, k, pos = _rn((t, 32, 128)), _rn((t, 128)), _ar(t, _I64) % 4096
        qt, kt = qknr(q, k, knw, cs, pos, 1e-5)
        qr, kr = idx_c._eager_indexer_q_k_norm_rope(q, k, knw, cs, pos, 1e-5)
        _cl(qt, qr, 1e-2, 3e-2), _cl(kt, kr, 1e-2, 3e-2)
        if t > 0:
            assert _EQ(qt[:, :, 64:], q[:, :, 64:])
    b7 = (0, 1, 4, 8, 16, 64, 140)
    ms_w = lambda h, d: (*b7, 4100 if (h == 4096 and d == _BF16) else 32)
    sh = ((256, 8), (512, 32), (640, 2), (4096, 32))
    _chk_lin(lc.fused_indexer_weights_proj, sh, ms_w, (32, 4096), (4, 32, 200), 2e-4)
    bs_c = ((0, 8, 512, 128), (17, 8, 512, 128), (35, 4, 192, 96), (9, 4, 48, 24))
    for t, h, k, d in bs_c:
        a, w = _rn((t, h, k)), _rn((h, k, d), _BF16, 0.1)
        ot = lc.fused_bmm_reshape(a, w)
        assert ot.shape == (t, h * d) and ot.is_contiguous()
        if t > 0:
            ref_b = torch.bmm(a.transpose(0, 1), w).transpose(0, 1).reshape(t, h * d)
            _cl(ot, ref_b, 2e-2, 3e-2)
    fqkv = _rn((38, 2240), _BF16, 0.5)[::2, :2112]
    assert not fqkv.is_contiguous()
    qw, kvw = _rd(1536, _BF16) + 0.5, _rd(512, _BF16) + 0.5
    sa = (fqkv, qw, kvw, 1536, 512, 64, 1e-5, 1.35, 0.75)
    qr, qur, kvr, kpr = mla_p._eager_split_qk_rmsnorm(*sa, True)
    for ru in (False, True):
        qo, quo, kvo, kpo = mla_p.fused_split_qk_rmsnorm(*sa, ru)
        assert _mx(qo, qr) <= 2e-2 and _mx(kvo, kvr) <= 2e-2 and _mx(kpo, kpr) == 0.0
        assert (_mx(quo, qur) <= 2e-2) if ru else (quo is None)
    torch.manual_seed(109)
    qkr, eqkr = idx_f.quantize_k_rows, idx_f._eager_quantize_k_rows
    gfk, egfk = idx_f.gather_full_k_fp8, idx_f._eager_gather_full_k_fp8
    for tr in (0, 1, 7, 16, 17, 256, 4096):
        k = _rn((tr, 128), _BF16, 3.0)
        if tr >= 4:
            k[:3] = torch.tensor([[0.0], [1e4], [-1e4]], device="cuda", dtype=_BF16)
        ft, st = qkr(k)
        assert (ft.dtype, st.dtype) == (torch.float8_e4m3fn, _F32)
        assert (ft.shape, st.shape) == ((tr, 128), (tr,))
        if tr > 0:
            assert _eqp((ft, st), eqkr(k))
    kws = _rn((32, 192))[:, :128]
    assert _eqp(qkr(kws), eqkr(kws))
    cug, btg = _i32([0, 0, 50, 50, 310, 620]), _fl((5, 4), -1)
    btg[1, :1], btg[3, :3], btg[4, :3] = _i32([3]), _i32([7, 2, 13]), _i32([11, 5, 19])
    for sb, eb in ((128, 128), (128, 256), (64, 256)):
        _, pk = mk_fp8c(40, eb, sb, 128)
        assert _eqp(gfk(pk, btg, cug, 620, eb), egfk(pk, btg, cug, 620, eb))
        ek, es = gfk(pk, btg, cug, 0, eb)
        assert (ek.shape, es.shape) == ((0, 128), (0,))
    kg = _rn((128, 128))
    mg = lambda: (kg.normal_(), btg.__setitem__((1, 0), 9), btg.__setitem__((4, 1), 25))
    qp_, gp_ = _cg(lambda: (qkr(kg), gfk(pk, btg, cug, 620, 256)), mg)
    assert _eqp(qp_, eqkr(kg)) and _eqp(gp_, egfk(pk, btg, cug, 620, 256))
    knw, cs2 = _rn((128,), _BF16, 0.2) + 1.0, _rn((2048, 64), _F32, 0.5)
    fqc, qqf = lc.fused_indexer_qk_norm_rope_fp8_quant_cache, idx_f.quantize_q_fold
    for t, nh, wc in ((0, 32, 0), (1, 32, 0), (16, 32, 0), (97, 32, 1), (13, 2, 1)):
        q, k, w = _rn((t, nh, 128)), _rn((t, 128)), _rn((t, nh), _F32)
        pos, sl = _ri(-3, 2057, (t,), _I32), _ar(t)
        if t >= 3:
            sl[1] = -1
        nb = max(2, (t + 127) // 128 + 1)
        cr, cn = _z((nb, 128, 132)), _z((nb, 128, 132))
        qo, ko = qknr(q, k, knw, cs2, pos.clamp(0, 2047), 1e-5)
        if t > 0:
            idx_f.quantize_k_into_cache(ko, sl, cr)
            qfr, wfr = qqf(qo, w)
        else:
            qfr, wfr = _em((0, nh, 128), torch.float8_e4m3fn), _em((0, nh))
        a_ = (q, k, knw, cs2, pos, w, cn, sl)
        qfn, wfn, kfn, ksn = fqc(*a_, eps=1e-5, return_contig_k=bool(wc))
        assert qfn is not None and wfn is not None and _eq8(qfn, qfr) and _EQ(cn, cr)
        _cl(wfn, wfr, 0.0, 0.0)
        if wc:
            kfr, ksr = qkr(ko)
            assert kfn is not None and ksn is not None and _eq8(kfn, kfr)
            _cl(ksn, ksr, 0.0, 0.0)
    kf, pf, sf = _rn((19, 128)), _ri(-2, 2052, (19,), _I32), _ar(19)
    sf[4] = -1
    cfr, cfn, qe0 = _z((2, 128, 132)), _z((2, 128, 132)), _em((0, 32, 128), _BF16)
    _, kof = qknr(qe0, kf, knw, cs2, _i32([]), 1e-5, k_positions=pf.clamp(0, 2047))
    idx_f.quantize_k_into_cache(kof, sf, cfr)
    ret = fqc(None, kf, knw, cs2, None, None, cfn, sf, eps=1e-5, k_positions=pf)
    assert ret == (None, None, None, None) and _EQ(cfn, cfr)
    l128, pfx_c = _i32([128, 512, 256], "cpu"), _i32([0, 64, 32], "cpu")
    cpi = _NS(prefill_actual_input_lengths_cpu=l128, prefill_prefix_lengths_cpu=pfx_c)
    ai_k = "prefix_lengths input_lengths context_parallel_info"
    ai = _NS(**_dz(ai_k, [_i32([0, 0, 0], "cpu"), l128, cpi]))
    cp_m, sc_d = _NS(cu_kv_seqlens_global=_i32([0, 128, 704, 992])), {}
    with _no_sync():
        for _ in range(38):
            assert idx_c.resolve_prefill_length_meta(ai, 999, sc_d) == (False, 512)
            assert idx_c.resolve_cp_max_kv_len(ai, cp_m, sc_d) == 576
    pg_fn = idx_f.fp8_indexer_paged_score_topk
    rg_fn = idx_f.fp8_indexer_ragged_score_topk
    epg, erg = idx_b._eager_bf16_paged_score_topk, idx_b._eager_bf16_ragged_score_topk
    spos = lambda row: sorted(x for x in row.tolist() if x >= 0)
    if _has_dg():
        uf = lc.use_fp8_indexer
        ui = lambda d, h: uf(_NS(indexer_head_dim=d, indexer_head_num=h))
        assert ui(128, 32) == (torch.cuda.get_device_capability()[0] >= 9)
        assert not ui(64, 32) and not ui(128, 12)
        torch.manual_seed(101)
        H, D, tk, ni, nl, B, cbs = 16, 128, 320, 16, 256, 4, 256
        ka, pk = mk_fp8c(64, cbs, 128, D)
        bfc, kvl = ka.view(64, cbs, D), _i32([400, 900, 1500, 2100])
        mb = (int(kvl.max()) + cbs - 1) // cbs
        bt = _z((B, mb), _I32)
        for b in range(B):
            nb = (int(kvl[b]) + cbs - 1) // cbs
            bt[b, :nb] = torch.arange(b * 12, b * 12 + nb, device="cuda", dtype=_I32)
        pga = (pk, kvl, bt, tk)
        pg = lambda qf, wf, cu=None, cg=False: pg_fn(qf, wf, *pga, cu, ni, nl, cg, cbs)
        qb, w = _rn((B, H, D)), _rd((B, H))
        qf, wf = qqf(qb, w)
        got = pg(qf, wf)
        for b in range(B):
            kl, gs = int(kvl[b]), _pset(got[b].tolist())
            req = [x for x in range(kl) if x < ni or x > kl - 1 - nl][:tk]
            assert all(x in gs for x in req)
        assert ovl(epg(qb, bfc, w, tk, kvl, bt, None, mb * cbs, ni, nl), got) > 0.70
        cuq, qv, wv = _i32([0, 3, 6, 9, 12]), _rn((12, H, D)), _rd((12, H))
        ref_v = epg(qv, bfc, wv, tk, kvl, bt, cuq, mb * cbs, ni, nl)
        assert ovl(ref_v, pg(*qqf(qv, wv), cuq)) > 0.70
        mut_l = lambda: kvl.copy_(_i32([500, 850, 1400, 1900]))
        assert _EQ(_cg(lambda: pg(qf, wf, cg=True), mut_l), pg(qf, wf))
        curk, kr = _i32([0, 50, 130]), ka[:130].contiguous()
        kf_, ks_ = qkr(kr)
        qrf, wrf = qqf(_rn((130, H, D)), _rd((130, H)))
        gr = rg_fn(qrf, wrf, kf_, ks_, curk, curk, tk, ni, nl, None, 80)
        for base, rl in ((0, 50), (50, 80)):
            assert all(spos(gr[base + p]) == list(range(p + 1)) for p in range(rl))
        cpr, cpp = _i64([0, 0, 1, 1]), _i64([10, 45, 5, 70])
        qcp, wcp = _rn((4, H, D)), _rd((4, H))
        cpkw = {"q_req_ids": cpr, "q_positions": cpp, "valid_lengths": cpp + 1}
        gcp = rg_fn(*qqf(qcp, wcp), kf_, ks_, curk, None, tk, ni, nl, **cpkw)
        rcp = erg(qcp, kr, wcp, tk, None, curk, None, ni, nl, **cpkw)
        for ri, p in enumerate(cpp.tolist()):
            assert spos(gcp[ri]) == list(range(p + 1)) == spos(rcp[ri])
        pks = [mk_fp8c(32, 256, 128, 128)[1] for _ in range(4)]
        kvl2, bt2 = _i32([300, 600, 900, 1200]), _ar(24).view(4, 6)
        qs2 = [qqf(_rn((4, 16, 128)), _rd((4, 16))) for _ in range(4)]

        p2 = (kvl2, bt2, 128, None, 0, 0)
        pg2 = lambda i, sc=None, cg=False: pg_fn(
            *qs2[i], pks[i], *p2, cg, 256, kvl2, None, sc
        )
        lcd, po = {}, mock.patch.object
        with po(idx_f, "_remap_block_table", wraps=idx_f._remap_block_table) as mr, po(
            idx_f, "_paged_schedule", wraps=idx_f._paged_schedule
        ) as ms:
            cached = [pg2(i, lcd) for i in range(4)]
            assert (mr.call_count, ms.call_count) == (1, 1)
        assert all(_EQ(cached[i], pg2(i)) for i in range(4))
        bt_n = torch.arange(4, 28, device="cuda", dtype=_I32).view(4, 6)
        mut2 = lambda: (kvl2.copy_(_i32([450, 750, 1050, 1400])), bt2.copy_(bt_n))
        gouts = _cg(lambda: [pg2(i, {}, True) for i in range(4)], mut2, wu=0)
        assert all(_EQ(gouts[i], pg2(i)) for i in range(4))
        cur, rcd = _i32([0, 64, 160]), {}
        qrf, wrf = qqf(_rn((160, 16, 128)), _rd((160, 16)))
        krs = [qkr(_rn((160, 128), _BF16, 0.5)) for _ in range(4)]
        for i in range(4):
            ra = (qrf, wrf, *krs[i], cur, cur, 128, 0, 0, None, 96)
            assert _EQ(rg_fn(*ra, shared_cache=rcd), rg_fn(*ra))
    if idx_f.indexer_fp8_available(torch.device("cuda")):
        pk = _z((84, 128, 132))
        pk[:, :, :128] = _ri(0, 120, (84, 128, 128), _U8)
        pk[:, :, 128:] = _fl((84, 128), 0.1, _F32).view(_U8).view(84, 128, 4)
        qg, kg, wg = _rn((4, 32, 128)), _rn((4, 128)), _rn((4, 32), _F32)
        btg, kvg = _ar(80).view(4, 20), _i32([2200, 2400, 1500, 2560])
        posg, slg = (kvg - 1).clone(), (btg[:, -1] * 128 + (kvg - 1) % 128).to(_I32)

        def fbody():
            qf_, wf_, _, _ = fqc(qg, kg, knw, cs2, posg, wg, pk, slg, eps=1e-5)
            assert qf_ is not None and wf_ is not None
            a_ = (qf_, wf_, pk, kvg, btg, 2048, None, 16, 512, True, 128, kvg, None, {})
            return pg_fn(*a_)

        def fmut():
            [x.normal_() for x in (qg, kg, wg)]
            kvg.copy_(_i32([2500, 1200, 2300, 2100]))
            posg.copy_(kvg - 1)
            slg.copy_((btg[:, -1] * 128 + (kvg - 1) % 128).to(_I32))

        assert _pos_eq(_cg(fbody, fmut), fbody())
    torch.manual_seed(173)
    bidx = mk_bidx(256, 128, 32, 128, 128, False, 1024)
    kvp = _rn((20, 64 * 128), _BF16, 0.25)
    kvv, lck = kvp.view(20, 64, 128), LayerKVCache(kvp, 64, 0, "indexer_kv")
    btb = torch.randperm(20, device="cuda", dtype=_I32)[:16].view(4, 4).contiguous()
    dpg = idx_b._device_bf16_paged_score_topk
    for qp in (1, 3):
        tq, kvl = 4 * qp, _i32([19, 96, 150, 240])
        qi, wi = _rn((tq, 32, 128), _BF16, 0.3), _rn((tq, 32), _F32, 0.4)
        cu = torch.arange(0, tq + 1, qp, device="cuda", dtype=_I32) if qp > 1 else None
        vl_ = torch.repeat_interleave(kvl, qp)
        g = dpg(qi, kvv, wi, 128, kvl, btb, 16, 64, vl_)
        assert tuple(g.shape) == (tq, 128)
        assert _pos_eq(g, epg(qi, kvv, wi, 128, kvl, btb, cu, None, 16, 64, vl_))
    mk_fm = lambda p, s, e=None: _NS(positions_d=p, slot_mapping=s, expanded_seq_lens=e)
    ai_k = "is_prefill is_target_verify kv_cache_kernel_block_id_device"
    mk_ai = lambda b, pr, tv, **k: _NS(**(_dz(ai_k, [pr, tv, b]) | k))
    cu_d = lambda k, q: {"cu_kv_seqlens_device": k, "cu_seqlens_device": q}
    hd_, qld = _rn((4, 256), _BF16, 0.25), _rn((4, 128), _BF16, 0.25)
    kvd = _i32([40, 110, 175, 220])
    pd = (kvd - 1).clone()
    sd = (btb[_ar(4), pd // 64] * 64 + pd % 64).to(_I32)
    fmd = mk_fm(pd, sd, kvd)
    ad = mk_ai(btb, False, False, sequence_lengths_plus_1_device=kvd)
    with _no_sync(host=True):
        bidx.forward(hd_, qld, lck, fmd, ad, is_cuda_graph=True)
        fmv = mk_fm(_i32([38, 39, 108, 109, 173, 174, 218, 219]), _fl((8,), -1))
        cu_q8 = torch.arange(0, 9, 2, device="cuda", dtype=_I32)
        av = mk_ai(btb, True, True, **cu_d(_i32([0, 40, 150, 325, 545]), cu_q8))
        h8, q8 = _rn((8, 256), _BF16, 0.25), _rn((8, 128), _BF16, 0.25)
        ov = bidx.forward(h8, q8, lck, fmv, av, is_cuda_graph=True)
        assert tuple(ov.shape) == (8, 128)

    def mut_b():
        hd_.normal_(), qld.normal_(), kvd.copy_(_i32([95, 130, 64, 240]))
        pd.copy_(kvd - 1)
        sd.copy_((btb[_ar(4), pd // 64] * 64 + pd % 64).to(_I32))

    fwd_d = lambda cg: bidx.forward(hd_, qld, lck, fmd, ad, is_cuda_graph=cg)
    assert _pos_eq(_cg(lambda: fwd_d(True), mut_b, wu=0), fwd_d(False))
    ar_ = mk_ai(btb, True, False, **cu_d(_i32([0, 40]), _i32([0, 40])))
    with tc.assertRaisesRegex(RuntimeError, "CUDA graph"):
        bidx.forward(hd_, qld, lck, fmd, ar_, is_cuda_graph=True)
    kv2, bt2 = _rn((12, 32, 64)), _ar(12).view(3, 4)
    qcu, kvl2 = _i32([0, 3, 3, 7]), _i32([25, 10, 48])
    q2, w2 = _rn((10, 8, 64)), _rn((10, 8), _F32)
    with _no_sync(host=True):
        g2 = dpg(q2, kv2, w2, 8, kvl2, bt2, 2, 8, None, qcu)
    r2 = epg(q2[:7], kv2, w2[:7], 8, kvl2, bt2, qcu, None, 2, 8)
    assert tuple(g2.shape) == (10, 8) and _EQ(g2[:7], r2)
    assert (g2[7:] == -1).all().item()
    idx2 = mk_bidx(32, 16, 8, 64, 8, True, 256)
    lc2 = LayerKVCache(kv2.reshape(12, 32 * 64), 32, 0, "indexer_kv")
    fm2 = mk_fm(_i32([22, 23, 24, 0, 0, 0, 0, 0, 0, 0]), _fl((10,), -1))
    cuk2 = _CAT([_z((1,), _I32), kvl2.cumsum(0).to(_I32)])
    ad2 = mk_ai(bt2, True, False, is_draft_extend=True, **cu_d(cuk2, qcu))
    od2 = idx2.forward(_rn((10, 32)), _rn((10, 16)), lc2, fm2, ad2, is_cuda_graph=True)
    assert tuple(od2.shape) == (10, 8) and (od2[7:] == -1).all().item()

    def deq_mla(fl, n, sp=None):
        sc = fl[:, 512:528].contiguous().view(_F32) if sp is None else sp
        f8 = fl[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        kn = (f8.reshape(n, 4, 128) * sc.unsqueeze(-1)).reshape(n, 512)
        return kn, _CAT([kn, fl[:, 528:656].contiguous().view(_BF16).float()], dim=-1)

    def sdpa_vl(q, k, v, cq, ck, causal=False, sc=None, f32=False):
        out = torch.empty_like(q)
        tr = lambda x, a, b: x[a:b].transpose(0, 1).unsqueeze(0)
        for i in range(len(cq) - 1):
            a, b, c, d = cq[i], cq[i + 1], ck[i], ck[i + 1]
            qi, ki, vi = tr(q, a, b), tr(k, c, d), tr(v, c, d)
            if f32:
                qi, ki, vi = qi.float(), ki.float(), vi.float()
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=sc)
            out[a:b] = oi.squeeze(0).transpose(0, 1).to(q.dtype)
        return out

    def mk_vl(h=128, vx=None, vc_vid=None, cb=32, qconv=False, bi=128, std=0.02):
        vk = "hidden_size intermediate_size out_hidden_size depth num_heads patch_size"
        vk += " temporal_patch_size spatial_merge_size min_pixels max_pixels"
        vk += " fullatt_block_indexes window_size"
        vc = _dz(vk, [128, 256, 256, 2, 4, 14, 2, 2, 784, 3136, [1], 56]) | (vx or {})
        qc = _dz("depth codebook_size codebook_dim in_channels", [4, cb, 256, 256])
        if qconv:
            qc["quant_conv"] = True
        bc = {"intermediate_size": bi} | ({"hidden_size": h} if h != 128 else {})
        ck = "hidden_size rms_norm_eps vision_config quantizer_config bridge_config"
        cfg = _dz(ck, [h, 1e-5, vc, qc, bc])
        if vc_vid:
            cfg["video_config"] = vc_vid
        mm = vl.LongcatVLImageEmbedding(_NS(config=cfg))
        mm.vision_tower = mm.vision_tower.to("cuda", _BF16).eval()
        mm.visual_embedding_bridge = mm.visual_embedding_bridge.to("cuda", _BF16).eval()
        torch.nn.init.normal_(mm.vision_tower.quantizer.codebook.embed, std=std)
        return mm

    torch.manual_seed(167)
    fmtp, emtp = lc.fused_mtp_enorm_hnorm_cat, mtp_t._eager_mtp_enorm_hnorm_cat
    for h, t in product((256, 6144, 8192, 9216), (0, 1, 16, 67)):
        ew, hw = _rn((h,), _BF16, 0.1) + 1.0, _rn((h,), _BF16, 0.1) + 1.0
        e, th, rids = _rn((t, h)), _rn((t, h)), _ri(0, 1024, (t,), _I32)
        if t >= 1:
            rids[0] = -1
        if t >= 3:
            rids[2] = 1029
        for kw in ({}, {"raw_ids": rids, "vocab_limit": 1024}):
            o = fmtp(e, th, ew, hw, 1e-5, **kw)
            assert o.shape == (t, 2 * h)
            if t > 0:
                _cl(o.float(), emtp(e, th, ew, hw, 1e-5, **kw).float())
                if kw:
                    assert (o[0, :h] == 0).all() and (t < 3 or (o[2, :h] == 0).all())
    ew, hw = _rn((6144,), _BF16, 0.1) + 1.0, _rn((6144,), _BF16, 0.1) + 1.0
    eg, tg, ig = _rn((16, 6144)), _rn((16, 6144)), _ar(16)
    ig[0] = -1
    i2 = _i32([5, -1, 1024, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, -7, 999])
    kw_m = {"raw_ids": ig, "vocab_limit": 1024}
    mut_m = lambda: (eg.normal_(), tg.normal_(), ig.copy_(i2))
    og = _cg(lambda: fmtp(eg, tg, ew, hw, 1e-5, **kw_m), mut_m)
    _cl(og.float(), emtp(eg, tg, ew, hw, 1e-5, **kw_m).float())
    assert (og[1, :6144] == 0).all() and (og[2, :6144] == 0).all()
    assert (og[14, :6144] == 0).all() and not (og[0, :6144] == 0).all()
    st, lw, lb = _rn((8, 64, 8192)), _rn((8192,)) + 1.0, _rn((8192,), _BF16, 0.1)
    for n in (0, 1, 17, 256):
        ri_ = _ri(0, 64, (n, 8))
        nt, rt = lc.fused_rvq_embed_layernorm(ri_, st, lw, lb, eps=1e-5)
        assert nt.shape == (n, 8192)
        if n > 0:
            nr, rr = vb_t._eager_rvq_embed_layernorm(ri_, st, lw, lb, eps=1e-5)
            _cl(rt, rr), _cl(nt, nr)
    bs, H = 4, 512
    lg, b = _rn((bs, 896)), _rn((896,), _F32, 0.1)
    mods, w, offs = lc.build_oe_hash_tables(163968, 100.567, 5, 4, True, device="cuda")
    toks, cu, pref = _ri(10, 5000, (bs,)), _ar(bs + 1), _fl((bs,), 16)
    oekv, bt = _ri(10, 5000, (32, 64), _I32), _ar(12).view(4, 3)
    we, oep, qi, ki = _rn((bs, H)), _rn((16, bs, H)), _rn((bs, 32, 128)), _rn((bs, 128))
    knw, cs, ikv = _on((128,)), _rn((256, 64), _F32), _rn((32, 64, 128))
    pos, slots = _fl((bs,), 16, _I64), _i64([16, 208, 400, 592])
    emb, hid, ones, lb0 = _rn((bs, H)), _rn((bs, H)), _on((H,)), _z((H,), _BF16)
    ridx, remb = _ri(0, 16, (bs, 8)), _rn((8, 16, H))
    pag_fn = lc.write_and_compute_oe_ngram_ids_paged

    def step_all():
        r = _rtr(lg, b, zero_id_sentinel=0, zero_expert_type="identity")
        ng = pag_fn(toks, cu, pref, oekv, bt, mods, w, offs, 2)
        om = lc.fused_oe_17way_mean(we, oep, toks, 199, 224)
        qr, kr = lc.fused_indexer_q_k_norm_rope(qi, ki, knw, cs, pos, 1e-5, ikv, slots)
        eh = fmtp(emb, hid, ones, ones, 1e-5)
        vn, vr = lc.fused_rvq_embed_layernorm(ridx, remb, ones, lb0, eps=1e-5)
        return (*r, ng, om, qr, kr, eh, vn, vr)

    t4 = _i64([111, 205, 333, 444])
    mut_all = lambda: (lg.normal_(), toks.copy_(t4), emb.normal_(), ridx.fill_(3))
    for tt, rt in zip(_cg(step_all, mut_all, wu=3), step_all()):
        _cl(tt.float(), rt.float()) if tt.is_floating_point() else _cl(tt, rt, 0, 0)
    slens = [12, 37, 196, 65, 310]
    tot, cul = sum(slens), [0] + list(torch.cumsum(torch.tensor(slens), 0).tolist())
    cuv = _i32(cul)
    for dt in (_BF16, _FP16, _F32):
        q, k, v = _rn((tot, 16, 64), dt), _rn((tot, 16, 64), dt), _rn((tot, 16, 64), dt)
        with _no_sync():
            ot = vl._triton_varlen_bidirectional_attn(q, k, v, cuv)
        tol = (1e-4, 1e-4) if dt == _F32 else (1e-2, 2e-2)
        _cl(ot, sdpa_vl(q, k, v, cul, cul, f32=True), *tol)
    frames = [Image.new("RGB", (56, 56), color=(i * 40, 20, 80)) for i in range(3)]
    pix, thw, ntok = vl.LongcatImageProcessor(14, 2, 2, 784, 3136).process_video(frames)
    assert (tuple(thw[0].tolist()), ntok) == ((2, 4, 4), 8)
    mm = mk_vl()
    pc_, tc_ = pix.to("cuda", _BF16), thw.to("cuda")
    et, wt = mm.vision_tower.encoder(pc_, tc_, use_fused=True)
    er, wr = mm.vision_tower.encoder(pc_, tc_, use_fused=False)
    assert _EQ(wt, wr) and mm.video_processor is mm.image_processor
    _cl(et, er, 2e-2, 4e-2)
    embs = mm.video_embedding([frames])
    assert len(embs) == 1 and embs[0].shape == (ntok, 128)
    assert torch.isfinite(embs[0]).all()
    vx_v = {"min_pixels": 50176, "max_pixels": 3211264, "window_size": 112}
    vk = "min_pixels max_pixels patch_size temporal_patch_size spatial_merge_size"
    mmv = mk_vl(vx=vx_v, vc_vid=_dz(vk, [100352, 150528, 14, 2, 2]))
    vp, ip = mmv.video_processor, mmv.image_processor
    assert vp is not ip
    assert (ip.max_pixels, vp.min_pixels, vp.max_pixels) == (3211264, 100352, 150528)
    f16 = [Image.new("RGB", (1656, 1076), color=(30, 60, 90))] * 16
    _, vt, vn = vp.process_video(f16)
    _, it, in_ = ip.process_image(f16[0])
    assert (vt.tolist(), vn) == ([[8, 22, 34]], 1496)
    assert (it.tolist(), in_) == ([[1, 76, 118]], 38 * 59)
    bat = mmv.batched_embedding([f16, f16[0]], [MMUrlType.VIDEO, MMUrlType.IMAGE])
    assert [e.shape for e, _ in bat] == [(vn, 128), (in_, 128)]
    assert all(torch.isfinite(e).all() for e, _ in bat)
    try:
        f_op = torch.ops.aten._flash_attention_forward.default
    except AttributeError:
        f_op = None

    class _Mode(TorchDispatchMode):
        def __init__(self, emu):
            super().__init__()
            self.emu, self.calls = emu, 0

        def __torch_dispatch__(self, func, _t, args=(), kw=None):
            kw = kw or {}
            if f_op is None or func != f_op:
                return func(*args, **kw)
            self.calls += 1
            if not self.emu:
                return func(*args, **kw)
            q, k, v, cqt, ckt = args[:5]
            sc_, out = (kw["scale"] if "scale" in kw else None), torch.empty_like(q)
            if cqt is not None and ckt is not None:
                out = sdpa_vl(q, k, v, cqt.tolist(), ckt.tolist(), bool(args[8]), sc_)
            d0, r0 = _em((0,), _F32, q.device), _em((0,), _U8, q.device)
            return out, d0, r0, r0, d0

    vxk = "in_channels bridge_intermediate_size min_pixels max_pixels"
    vx = _dz(vxk, [3, 512, 3136, 25088])
    mmg = mk_vl(h=256, vx=vx, cb=64, qconv=True, bi=512, std=0.05)
    enc, gthw = mmg.vision_tower.encoder, _i32([[1, 4, 4], [2, 4, 4]])
    npix = int((gthw[:, 0] * gthw[:, 1] * gthw[:, 2]).sum().item())
    pix = _rn((npix, 1176), _BF16, 0.2)
    with torch.no_grad():
        with _Mode(False) as m1:
            o1, w1 = enc(pix, gthw)
        assert m1.calls > 0 and len(enc._grid_cache) == 1
        with _Mode(True):
            os_, ws_ = enc(pix, gthw)
        assert _EQ(w1, ws_) and _mx(o1, os_) <= 2e-2
    cols = [(40 * i + 20, 180 - 30 * i, 70 + 35 * i) for i in range(4)]
    gf, buf = [Image.new("RGB", (56, 56), c) for c in cols], io.BytesIO()
    gkw = {"format": "GIF", "save_all": True, "append_images": gf[1:], "duration": 100}
    gf[0].save(buf, loop=0, **gkw)
    url = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    mcfg = ops.MMPreprocessConfig(-1, -1, -1, -1, -1, -1, -1, [], 30000)
    mi = ops.MultimodalInput(url, MMUrlType.VIDEO, torch.empty(0), mcfg)
    fr = mmg.preprocess_input([mi], VitConfig())
    assert len(fr) == 4
    with torch.no_grad():
        res = mmg.embedding(fr)
    assert (res[0] if type(res) is tuple else res).shape == (8, 256)
    sm, one = 576**-0.5, torch.tensor(1.0, device="cuda")
    sbf, sfp = smla_f.triton_sparse_mla_bf16_fwd, smla_f.triton_sparse_mla_fp8_ds_fwd
    sref = smla_f._torch_sparse_mla_ref
    for topk in (128, 2048):
        nt, ns = (3 if topk == 128 else 2), 4096
        q, kc, kpe = _rn((nt, 64, 576)), _rn((ns, 512)), _rn((ns, 64))
        kvb, rows = _CAT([kc, kpe], dim=-1).view(ns, 1, 576), []
        for t in range(nt):
            row = _fl((topk,), -1)
            if not (t == nt - 1 and topk == 128):
                vc = 73 if topk == 128 else 1537
                row[:vc] = torch.randperm(ns, device="cuda", dtype=_I32)[:vc]
            rows.append(row)
        gi = torch.stack(rows).unsqueeze(1).contiguous()
        act = slice(0, nt - 1 if topk == 128 else nt)
        ob = sbf(q, kvb, gi, sm, d_v=512)
        rb = sref(q, kvb.view(-1, 576), gi[:, 0], sm, d_v=512)
        assert _all_fin(ob) and _cos(ob[act], rb[act]) > 0.9999
        if topk == 128:
            assert ob[-1].abs().max().item() == 0.0
        if fm_sp._FLASH_MLA_AVAILABLE and smla_f.is_flash_mla_gpu_supported():
            import rtp_llm.models_py.utils.flash_mla_legacy as fmla

            fm = fmla.flash_mla_sparse_fwd(q, kvb, gi, sm, d_v=512)[0]
            assert _cos(ob[act], fm[act]) > 0.9999
        kvf = _z((64, 64, 656))
        concat_and_cache_mla(kc, kpe, kvf, _ar(ns, _I64), "fp8_ds_mla", one)
        of = sfp(q, kvf.view(-1, 1, 656), gi, sm, d_v=512)
        _, kf = deq_mla(kvf.view(-1, 656), ns)
        rf = sref(q, kf, gi[:, 0], sm, d_v=512)
        assert _all_fin(of) and _cos(of[act], rf[act]) > 0.9999
    qg, kcg, kpg = _rn((2, 64, 576)), _rn((256, 512)), _rn((256, 64))
    kvgb, kvgf = _CAT([kcg, kpg], dim=-1).view(256, 1, 576), _z((4, 64, 656))
    concat_and_cache_mla(kcg, kpg, kvgf, _ar(256, _I64), "fp8_ds_mla", one)
    igm, kvfv = _ar(128).view(1, 1, 128).repeat(2, 1, 1), kvgf.view(-1, 1, 656)
    run_m = lambda: (sbf(qg, kvgb, igm, sm, d_v=512), sfp(qg, kvfv, igm, sm, d_v=512))
    eb, ef = run_m()
    cb_, cf_ = _cg(run_m)
    assert _EQ(cb_, eb) and _EQ(cf_, ef)
    torch.manual_seed(7)
    q, ckv = _rn((129, 64, 576), _BF16, 0.5), _rn((129, 512), _BF16, 0.7)
    kpe, pos = _rn((129, 64), _BF16, 0.5), _ar(129)
    ckv[0].zero_()
    cs, sl = _z((133, 64), _F32), _CAT([_ar(128, _I64), _i64([-1])])
    cs[:, :32] = 1.0

    def run_cache(pow2):
        kv, qc, kc_ = _z((4, 64, 656)), q.clone(), kpe.clone()
        a_ = (qc, ckv, kc_, kv, sl, pos, cs, 512, 64, True, "fp8_ds_mla", pow2)
        smla_c.fused_qk_rope_cat_cache_mla(*a_)
        return kv, qc, kc_

    kvp, qp, kpp = run_cache(True)
    kvu = _z((4, 64, 656))
    smla_c.cat_cache_mla_fp8_pow2(ckv, kpp, kvu, sl)
    assert _EQ(kvp, kvu)
    fl = kvp.reshape(-1, 656)[:128]
    sp2 = fl[:, 512:528].contiguous().view(_F32)
    assert ((sp2.view(_I32) & 0x7FFFFF) == 0).all().item() and (kvp[2:] == 0).all()
    assert torch.isfinite(sp2).all().item() and (sp2 >= 2.0**-40).all().item()
    amax = ckv[:128].float().abs().reshape(128, 4, 128).amax(-1)
    exp2 = torch.exp2(torch.ceil(torch.log2(torch.clamp_min(amax / 448.0, 2.0**-40))))
    _cl(sp2, exp2, 0.0, 0.0)
    slin = run_cache(False)[0].reshape(-1, 656)[:128, 512:528].contiguous().view(_F32)
    _cl(slin, torch.clamp_min(amax / 448.0, torch.finfo(_F32).tiny), 1e-6, 1e-7)
    if is_sm10x():
        import rtp_llm.models_py.utils.flash_mla_legacy as fmla

        qt = qp[:16].contiguous()
        inds = _ar(128).view(1, 1, 128).expand(1, 16, 128).contiguous()
        meta, _ = fmla.get_mla_metadata(None, 16 * 64, 128, 64, 1, is_fp8_kvcache=True)
        om, _ = fmla.flash_mla_with_kvcache(
            q=qt.unsqueeze(0),
            k_cache=kvp.unsqueeze(-2),
            block_table=_ar(4).unsqueeze(0),
            head_dim_v=512,
            cache_seqlens=None,
            tile_scheduler_metadata=meta,
            num_splits=None,
            is_fp8_kvcache=True,
            indices=inds,
            softmax_scale=sm,
        )
        om = om.squeeze(0).float()
        kn, kf = deq_mla(fl, 128, sp2)
        pr = torch.softmax(torch.einsum("qhd,kd->qhk", qt.float(), kf) * sm, dim=-1)
        or_ = torch.einsum("qhk,kd->qhd", pr, kn)
        assert _cos(om, or_) > 0.999 and (om - or_).abs().mean().item() < 0.02


class LongCatTritonKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device is required")
        torch.manual_seed(42)

    def test_router_and_scmoe(self) -> None:
        _run_router()
        _run_scmoe()

    def test_over_embedding(self) -> None:
        _run_oe_core()
        _run_oe_lifecycle()

    def test_indexer_mtp_vit_and_sparse_mla(self) -> None:
        _run_indexer(self)


if __name__ == "__main__":
    unittest.main()
