"""GPU accuracy, AOT parity, and CUDA-graph tests for ERNIE-5.5 sparse attention."""

from __future__ import annotations

import contextlib
import ctypes
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
from rtp_llm.models.ernie55.kv_cache import SWA_KV_TAG
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.attention import (
    _d_attend,
    _rope_tail,
    _same_doc_mask,
    _sink_softmax,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn import (
    D_SM_SCALE,
    H_SM_SCALE,
    ErnieFusedDAttention,
    ErnieFusedHAttention,
    build_vha_matrix,
    d_absorb_q,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn import d_fp8_sparse_decode as dfsd
from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_paged as dip
from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_scoring as dis
from rtp_llm.models_py.modules.ernie55.sparse_attn import (
    d_project_v,
    ernie_d_paged_fp8_indexer,
    ernie_d_sparse_attn,
    ernie_h_sparse_attn,
    ernie_sigmoid_gate_mul_fp8_quant,
    ernie_vha_inv_rope_fp8_quant,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_d_attn as fda
from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_h_attn as fha
from rtp_llm.models_py.modules.ernie55.sparse_attn import h_kv_kernels as hkv
from rtp_llm.models_py.modules.ernie55.sparse_attn import is_vha_identity
from rtp_llm.models_py.modules.ernie55.sparse_attn import sparse_mla_dispatch as smd
from rtp_llm.models_py.modules.ernie55.sparse_attn import step_meta as sm
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    ernie_vha_sigmoid_gate_mul_fp8_quant,
)
from rtp_llm.models_py.utils.arch import is_sm12x, is_sm90
from rtp_llm.ops.compute_ops import (
    PyAttentionInputs,
    ernie55_h_kv_gather,
    ernie55_h_kv_state_write,
    rtp_llm_ops,
)
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf

_BF, _F32, _F8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
_I32, _U8, _U16 = torch.int32, torch.uint8, torch.uint16
_FP8_MAX, _ROPE_ROWS = float(torch.finfo(_F8).max), 8192
_eq = torch.equal
_u8eq = lambda a, b: _eq(a.view(_U8), b.view(_U8))
_maxe = lambda a, b: float((a.float() - b.float()).abs().max())
_clos = lambda a, b, t=0.0: torch.testing.assert_close(a, b, rtol=t, atol=t)
_opt = lambda o, k, d: o[k] if k in o else d
_t32 = lambda v, d: torch.tensor(v, dtype=_I32, device=d)
_ar = lambda n, d, dt=_I32: torch.arange(n, dtype=dt, device=d)
_f = lambda d, sh, v, dt=_I32: torch.full(sh, v, dtype=dt, device=d)
_z = lambda d, sh, dt=_BF: torch.zeros(sh, dtype=dt, device=d)
_e = lambda d, sh, dt=_BF: torch.empty(sh, dtype=dt, device=d)
_rn = lambda d, sh, dt=_BF, g=None: torch.randn(sh, dtype=dt, device=d, generator=g)


def _pf_kw(tot, mx, cu, ks, ke, w=128, tk=2048):
    k = dict(is_prefill=True, window_size=w, topk=tk, total_d_kv=tot, max_seqlen_k=mx)
    k.update(cu_kv_i32=cu, ks_i32=ks, ke_i32=ke)
    return k


def _dc_kw(T, d, tk=64, mc=1024, w=128):
    k = dict(is_prefill=False, window_size=w, topk=tk, max_ctx_len=mc)
    k["zero_offsets_i32"] = _z(d, (T,), _I32)
    return k


def _fi_kw(gw, gb, hid, tk=8, wp=False, nq=True):
    k = dict(write_paged=wp, need_q_score=nq, flashindexer_gate_w=gw)
    k.update(flashindexer_bias=gb, hidden_2d=hid, flashindexer_topk_heads=tk)
    return k


def _dg_kw(B, ql, dpf=False, pre=None, bufs=None):
    k = dict(batch_size=B, q_len_per_req=ql, is_draft_prefill=dpf)
    if pre is not None:
        k["dg_bt_precomputed"], k["dg_schedule_precomputed"] = pre[0], pre[1]
        k["dg_next_n_precomputed"] = pre[2]
    if bufs is not None:
        k["top_remote_buf"], k["out_indices_buf"], k["topk_len_buf"] = bufs
    return k


def _ulp(a, b):
    return int((sf.bf16_ordered_int(a) - sf.bf16_ordered_int(b)).abs().max().item())


def _deq_vha(fp8, sc, ng=1):
    t, x = fp8.shape[0], fp8.reshape(fp8.shape[0], ng, -1)
    if sc.dtype == _I32:
        sh = _t32([0, 8, 16, 24], fp8.device)
        exp = (sc.contiguous().reshape(t, ng, -1).unsqueeze(-1) >> sh) & 0xFF
        s = (exp << 23).view(_F32).reshape(t, ng, -1)
    else:
        s = sc.reshape(t, ng, -1)
    nb = x.shape[-1] // 128
    return (x.float().reshape(t, ng, nb, 128) * s[:, :, :nb, None]).reshape(t, -1)


def _h_ref(q_rot, keys, allowed, sink, fr, nope=448):
    lg = torch.einsum("thd,sd->hts", q_rot.float(), keys.float()) * H_SM_SCALE
    if allowed is not None:
        lg = lg.masked_fill(~allowed.view(1, allowed.shape[0], -1), float("-inf"))
    out = torch.einsum("hts,sc->htc", _sink_softmax(lg, sink), keys.float())
    return _rope_tail(out.permute(1, 0, 2), nope, fr, inverse=True)


def _mk_freqs(rows, d):
    th, st = _ar(32, d, _F32) * 0.01 + 0.001, _ar(rows, d, _F32)
    fc = torch.polar(torch.ones((rows, 32), device=d), torch.outer(st, th))
    return fc, torch.view_as_real(fc).contiguous()


def _cg_replay(d, run_fn, mut_fn):
    _ = run_fn()
    torch.cuda.synchronize(d)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap = run_fn()
    mut_fn()
    g.replay()
    torch.cuda.synchronize(d)
    g.reset()
    return cap


def _build_h_idx(pos, cu_q, n_kv, *, win=128, blk=128, cu_kv=None, ks=None, cb=None):
    d, T, cql = pos.device, int(pos.numel()), cu_q.tolist()
    ckl = cql if cu_kv is None else cu_kv.tolist()
    if cb is None:
        cb = [0]
        for i in range(len(cql) - 1):
            cb.append(cb[-1] + (ckl[i + 1] - ckl[i]) // blk)
    mb = max(max((cb[i + 1] - cb[i] for i in range(len(cql) - 1)), default=0), 1)
    kp = smd._align_sparse_k(win + mb, d)
    idx, tl, pl = _f(d, (T, 1, kp), -1), _z(d, (T,), _I32), pos.tolist()
    for i in range(len(cql) - 1):
        k0 = 0 if ks is None else ks[i]
        for r in range(cql[i], cql[i + 1]):
            p = pl[r]
            c = [ckl[i] + k - k0 for k in range(max(k0, p - win + 1), p + 1)]
            c += [n_kv + cb[i] + j for j in range((p + 1) // blk)]
            idx[r, 0, : len(c)], tl[r] = _t32(c, d), len(c)
    return idx, tl


def _mk_idx_pool(nb, d, eb=256):
    u8 = _z(d, (nb, eb * 132), _U8)
    return u8, u8.view(_F8), u8.view(_F32)


class _IdxCtx:
    def __init__(self, nb, d, *, eb=256, fp8_dp=False, fr=None, bt=None, had=None):
        self.d, self.nb, self.eb, self.tpb = d, nb, eb, 256
        self.u8, self.ip8, self.ip32 = _mk_idx_pool(nb, d, eb)
        self.dstr = eb * (656 if fp8_dp else 576)
        self.dp = _z(d, (nb, self.dstr), _U8 if fp8_dp else _BF)
        self.bt = (_ar(nb - 1, d) + 1).unsqueeze(0) if bt is None else bt
        self.fr = fr
        self.had = dis.build_hadamard_128_bf16(d) if had is None else had
        self.lw, self.lb = torch.ones(128, device=d), _z(d, 128, _F32)

    def cache(self, q, kw, pos, doc, h=64, **ex):
        p8, p32 = ex.pop("pool", (self.ip8, self.ip32))
        ws = ex.pop("ws", None)
        kout = ex.pop("kout", None)
        if ws is not None:
            ex["w_total_scale"] = ws
        if kout is not None:
            ex["k_fp8_out"], ex["k_scale_out"] = kout
        a = [q, kw, self.lw, self.lb, pos, doc, self.fr, self.had, p8, p32, self.bt]
        a += [self.eb * 132, 132, self.tpb, self.eb]
        return dip.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            *a, num_idx_heads=h, **ex
        )

    def paged(self, q, w, pos, doc, se, rem, **ex):
        p8, p32 = ex.pop("pool", (self.ip8, self.ip32))
        dp, dbt = ex.pop("dp", self.dp), ex.pop("dbt", self.bt)
        dstr, pre = ex.pop("dstr", self.dstr), ex.pop("pre", None)
        if pre is not None:
            ex["pregathered_k_fp8"], ex["pregathered_k_scale"] = pre[0], pre[1]
            ex["pregathered_d_kv_mla"] = pre[2]
        a = [q, w, pos, doc, se, rem, p8, p32, self.bt, self.eb * 132, 132, self.tpb]
        a += [self.eb, dp, dbt, dstr, self.nb, self.tpb, self.eb]
        return ernie_d_paged_fp8_indexer(*a, **ex)


def _d_cp_env(T, g, d, *, fr_rows=1024, rand_fr=True):
    fr = _rn(d, (fr_rows, 64), _F32, g) if rand_fr else _z(d, (fr_rows, 64), _F32)
    if not rand_fr:
        fr[:, 0::2] = 1.0
    kw = dict(q_raw=_rn(d, (T, 64 * 256), _BF, g), kv_a=_rn(d, (T, 576), _BF, g))
    kw.update(kv_n=torch.ones((512,), dtype=_BF, device=d), fr=fr)
    kw.update(q_idx=_rn(d, (T, 64 * 128), _BF, g), kw_idx=_rn(d, (T, 192), _BF, g))
    kw.update(had=dis.build_hadamard_128_bf16(d), pos=_ar(T, d), doc=_z(d, (T,), _I32))
    kw.update(dum_i32=_z(d, (2, 2), _I32), dum_u8=_z(d, (1, 256 * 656), _U8))
    return NS(**kw)


def _d_q_kv(g2, e, qn, qa, oc, cs, **o):
    ps, dc = _opt(o, "pos", e.pos), _opt(o, "doc", e.doc)
    T, do_kv = int(ps.numel()), _opt(o, "do_kv", True)
    dp, dbt = _opt(o, "dp", e.dum_u8), _opt(o, "dbt", e.dum_i32)
    ka = e.kv_a if do_kv else e.q_raw
    a = [e.q_raw, ka, e.kv_n, ps, dc, e.fr, qn, qa, dp, dbt, oc, T]
    a += [e.q_raw.stride(0), qn.stride(0), ka.stride(0) if do_kv else 1, cs]
    a += [int(e.fr.shape[0]), _opt(o, "dbts", 0), _opt(o, "dmb", 0), 256, 256]
    a += [_opt(o, "dbs", 576), 1e-6, _opt(o, "deq", qa)]
    kw = dict(HEADS_PER_CTA=8, DO_KV=do_kv, WRITE_PAGED=_opt(o, "wp", False))
    kw.update(WRITE_CONTIG=_opt(o, "wc", True), FP8_PAGED=_opt(o, "fp8_p", False))
    kw.update(EMIT_DEQUANT_CONTIG=_opt(o, "edq", False), DO_Q=_opt(o, "do_q", True))
    fda._ernie_d_attn_q_kv_rope_write_kernel[(T, g2)](*a, num_warps=4, **kw)


def _d_cp_w(pk, e, dp, bt, iu8, **o):
    ps, dc = _opt(o, "pos", e.pos), _opt(o, "doc", e.doc)
    T, dmb, ip8, ip32 = int(ps.numel()), int(bt.shape[1]), iu8.view(_F8), iu8.view(_F32)
    a = [pk, ps, dc, dp, bt, ip8, ip32, bt, T, pk.stride(0), bt.stride(0), dmb]
    a += [256, 256, 256 * 656, bt.stride(0), dmb, 256, 256, 256 * 132, 132]
    a += [_opt(o, "kf", ip8), _opt(o, "ks", ip32), _opt(o, "dkv", pk)]
    kw = dict(FP8_PAGED=True, FP8_PACKED=_opt(o, "fp8_p", False), num_warps=4)
    kw.update(EMIT_K_OUT=_opt(o, "ek", False), EMIT_D_KV_OUT=_opt(o, "ed", False))
    fda._ernie_d_cp_write_paged_pools_kernel[(T,)](*a, **kw)


def _h_sw(inp, out, aot=False, **o):
    kr, kw, cr, ape, pos, doc, rse, fr = inp
    kro, so, swp, swbt, stp, stbt = out
    T, rl = int(pos.numel()), int(fr.shape[0])
    sw_eb, st_eb = _opt(o, "sw_eb", 136), _opt(o, "st_eb", 130)
    sws, sts = _opt(o, "sw_s", sw_eb * 512), _opt(o, "st_s", st_eb * 1024)
    hc, es, wd = _opt(o, "hc", True), _opt(o, "es", False), _opt(o, "wd", True)
    c_r, c_a = (cr, ape) if hc else (kr, kw)
    s_o, s_p = (so if es else kro), (stp if hc else kro)
    hd = [kr, kw, c_r, c_a, pos, doc, rse, fr, kro, s_o, swp, swbt, s_p, stbt]
    if aot:
        tl = [rl, 256, sw_eb, sws, 256, st_eb, sts, 1e-6, hc, es, wd]
        return ernie55_h_kv_state_write(*(hd + tl))
    tl = [T, kr.stride(0), cr.stride(0), kro.stride(0), so.stride(0), rl]
    tl += [swbt.stride(0), int(swbt.shape[1]), 256, sw_eb, sws]
    tl += [stbt.stride(0), int(stbt.shape[1]), 256, st_eb, sts, 1e-6]
    kk = dict(WRITE_POOLS_DIRECT=wd, EMIT_STATE_OUT=es, HAS_COMP=hc, num_warps=4)
    hkv._ernie_h_attn_kv_state_write_kernel[(T,)](*(hd + tl), **kk)
    return True


def _h_gath(meta, buf, dims, aot=False, **o):
    rsq, rlq, rp, rse, tb, bb = meta
    kvs, swp, swbt, hcp, hcbt, tbl = buf
    B, mr, hw, hs = dims
    sw_eb, hc_eb = _opt(o, "sw_eb", 136), _opt(o, "hc_eb", 2)
    sws, hcs = _opt(o, "sw_s", sw_eb * 512), _opt(o, "hc_s", hc_eb * 512)
    fx, hc, rpc = _opt(o, "fx", True), _opt(o, "hc", True), _opt(o, "rpc", 1)
    if aot:
        a = [swp, swbt, hcp, hcbt, kvs, rsq, rlq, rp, rse, tb, bb, tbl, B, mr]
        a += [256, sw_eb, sws, 256, hc_eb, hcs, hw, hs, hc, fx]
        return ernie55_h_kv_gather(*a)
    a = [rsq, rlq, rp, rse, rp if fx else tb, rp if fx else bb, kvs, swp, swbt, hcp]
    a += [hcbt, tbl, B, mr, hw, hs, kvs.stride(0), swbt.stride(0), int(swbt.shape[1])]
    a += [256, sw_eb, sws, hcbt.stride(0), int(hcbt.shape[1]), 256, hc_eb, hcs]
    kk = dict(IS_FIXED_STRIDE=fx, ROWS_PER_CTA=rpc, HAS_COMP=hc)
    kk["num_warps"] = 2 if rpc > 1 else 4
    hkv._ernie_h_attn_kv_gather_kernel[(triton.cdiv(mr, rpc), B)](*a, **kk)
    return True


def _h_cw(rp, re, cw, fr, s2d, sbt, h2d, hbt, B, aot=False):
    hd = [rp, re, cw, fr, s2d, sbt, h2d, hbt, B]
    if aot:
        t = [128, 128, 128 * 1024, 16384, 128, 128 * 512, 1e-6]
        return fha._CPP_H_COMP_POOL_WRITE(*(hd + t))
    t = [int(fr.shape[0]), sbt.stride(0), int(sbt.shape[1]), 128, 128, 128 * 1024]
    t += [hbt.stride(0), int(hbt.shape[1]), 16384, 128, 128 * 512, 1e-6]
    hkv._ernie_h_attn_comp_pool_write_kernel[(B,)](*(hd + t), num_warps=8)
    return True


def _h_cc(rsq, rp, rse, stw, cw, fr, stp, sbt, hcp, hbt, B, jb, aot=False):
    hd = [rsq, rp, rse, stw, cw, fr, stp, sbt, hcp, hbt, B, jb]
    if aot:
        t = [256, 130, 130 * 1024, 256, 2, 2 * 512, 1e-6]
        return fha._CPP_H_COMP_POOL_CHUNK(*(hd + t))
    t = [stw.stride(0), int(fr.shape[0]), sbt.stride(0), int(sbt.shape[1]), 256, 130]
    t += [130 * 1024, hbt.stride(0), int(hbt.shape[1]), 256, 2, 2 * 512, 1e-6]
    hkv._ernie_h_attn_comp_pool_chunk_kernel[(jb, B)](*(hd + t), num_warps=8)
    return True


def _mk_pf_bt(reqs, tags, il, pl, d, *, is_pf=True, is_tv=False):
    out = {}
    for tag in tags:
        mb = max(max(len(r.tables[tag]) for r in reqs), 1)
        rows = [r.tables[tag] + [0] * (mb - len(r.tables[tag])) for r in reqs]
        bt = torch.tensor(rows, dtype=_I32)
        ai = PyAttentionInputs()
        ai.is_prefill, ai.is_target_verify = is_pf, is_tv
        ai.input_lengths = torch.tensor(il, dtype=_I32)
        ai.prefix_lengths = torch.tensor(pl, dtype=_I32)
        if is_pf:
            ai.cu_seqlens = F.pad(torch.cumsum(ai.input_lengths, 0), (1, 0)).to(_I32)
        ai.kv_cache_kernel_block_id, ai.kv_cache_kernel_block_id_device = bt, bt.to(d)
        out[tag] = ai
    return out


def _q128(yf, ue8, eps=1e-4):
    sr = yf.abs().amax(-1).clamp(min=eps) * (1.0 / _FP8_MAX)
    if ue8:
        b = sr.view(_I32)
        e = (((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0).to(_I32)).clamp(1, 254)
        sc = (e << 23).view(_F32).unsqueeze(-1)
        return (yf / sc).clamp(-_FP8_MAX, _FP8_MAX).to(_F8), e
    return (yf / sr.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(_F8), sr


def _pack_tma(sc, m, ng, kpg, ue8, gmk=0):
    tm = gmk if gmk > 0 else ((m + 3) // 4) * 4
    if ue8:
        pk, sh = kpg // 512, _t32([0, 8, 16, 24], sc.device)
        st = _z(sc.device, (ng, pk, tm), _I32)
        v = (sc.reshape(m, ng, pk, 4) << sh).sum(-1).to(_I32)
        st[:, :, :m] = v.permute(1, 2, 0)
        return st.transpose(1, 2) if gmk > 0 else st.transpose(1, 2)[:, :m, :]
    st = _z(sc.device, (ng, kpg // 128, tm), _F32)
    st[:, :, :m] = sc.reshape(m, ng, kpg // 128).permute(1, 2, 0)
    return st.permute(2, 0, 1)[:m, :, :]


def _ref_vha_fp8(o, mix, fri, pos, *, nope, ng, is_id, ue8, gmk=0):
    T, H, D = o.shape
    dg = (H // ng) * D
    if T == 0:
        mo, dv = (gmk if gmk > 0 else 0), (512 if ue8 else 128)
        ks = dg // dv
        ss = (ng, mo, ks) if gmk > 0 else ((0, ks) if ng == 1 else (0, ng, ks))
        fs = (ng, mo, dg) if gmk > 0 else ((0, dg) if ng == 1 else (0, ng, dg))
        return _e(o.device, fs, _F8), _e(o.device, ss, _I32 if ue8 else _F32)
    fr = None
    if fri is not None:
        if pos is not None:
            ri = fri.index_select(0, pos.long().clamp(0, fri.shape[0] - 1))
        else:
            ri = fri.repeat_interleave(T // fri.shape[0], dim=0)
        fr = torch.view_as_complex(ri.contiguous())
    mx = None if is_id else mix.to(_BF)
    y = sf.ref_vha_inv_rope(o, mx, fr, nope_dim=nope).float()
    q, sc = _q128(y.reshape(T, H, D // 128, 128), ue8)
    fo, sv = q.reshape(T, ng, dg), _pack_tma(sc, T, ng, dg, ue8, gmk)
    if gmk > 0:
        fg = _e(o.device, (ng, gmk, dg), _F8)
        fg[:, :T, :] = fo.permute(1, 0, 2)
        return fg, sv
    if ue8:
        return (fo.squeeze(1), sv.squeeze(0)) if ng == 1 else (fo, sv.transpose(0, 1))
    return (fo.squeeze(1), sv.squeeze(1)) if ng == 1 else (fo, sv)


def _ref_sig_fp8(z, g, ue8):
    m, k = z.shape
    q, sc = _q128(sf.ref_sigmoid_gate_mul(z, g).float().reshape(m, k // 128, 128), ue8)
    sv = _pack_tma(sc, m, 1, k, ue8)
    return q.reshape(m, k), sv.squeeze(0) if ue8 else sv.squeeze(1)


def _ref_h_qnr(qr, pos, fri, eps=1e-6):
    T = int(qr.shape[0])
    if T == 0:
        return _e(qr.device, (0, 64, 512), _BF)
    q = qr.reshape(T, 64, 512).float()
    qn = q * torch.rsqrt((q * q).mean(-1, keepdim=True) + eps)
    fr = fri.index_select(0, pos.long().clamp(0, fri.shape[0] - 1))
    cv, sv = fr[:, None, :, 0], fr[:, None, :, 1]
    tl = qn[:, :, 448:].to(_BF).float().reshape(T, 64, 32, 2)
    r0 = (tl[..., 0] * cv - tl[..., 1] * sv).to(_BF)
    r1 = (tl[..., 1] * cv + tl[..., 0] * sv).to(_BF)
    rot = torch.stack([r0, r1], -1).reshape(T, 64, 64)
    return torch.cat([qn[:, :, :448].to(_BF), rot], -1)


@contextlib.contextmanager
def _no_sync():
    e1, e2 = AssertionError(".item() in fwd"), AssertionError("sync in fwd")
    p1 = patch.object(torch.Tensor, "item", side_effect=e1)
    p2 = patch.object(torch.cuda, "synchronize", side_effect=e2)
    with p1, p2:
        yield


class Ernie55SparseAttnTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA device required")
        self.dev = torch.device("cuda:0")
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)

    def test_01_h_sparse_attn_prefill_multidoc_and_decode(self) -> None:
        a, d = Ernie55Args(), self.dev
        fa = (a.h_rope_head_dim, 1024, a.original_seq_len, a.compress_rope_theta)
        ft = precompute_freqs_cis(*fa, a.rope_factor, a.beta_fast, a.beta_slow, d)
        sink = torch.linspace(-2.5, 2.5, 64, device=d)
        for lbl, dls in (("single", [300]), ("multi", [160, 300])):
            T, nb = sum(dls), sum(dl // 128 for dl in dls)
            cu = _t32([0] + [sum(dls[: i + 1]) for i in range(len(dls))], d)
            pos = torch.cat([torch.arange(dl, device=d) for dl in dls])
            fr = ft[pos]
            qr = (torch.randn(T, 64, 512, device=d) * 3.0).to(_BF)
            ks = (torch.randn(T + nb, 512, device=d) * 0.1).to(_BF)
            m0 = _same_doc_mask(cu, T, d) & (pos[:, None] - pos[None, :] < 128)
            tok_ok = m0 & (pos[None, :] <= pos[:, None])
            blk_ok, qo, bo = _z(d, (T, nb), torch.bool), 0, 0
            for dl in dls:
                ni = dl // 128
                ar = torch.arange(ni, device=d)[None, :]
                lim = ((pos[qo : qo + dl] + 1) // 128)[:, None]
                blk_ok[qo : qo + dl, bo : bo + ni] = ar < lim
                qo, bo = qo + dl, bo + ni
            alw = torch.cat([tok_ok, blk_ok], 1)
            ref = _h_ref(qr, ks, alw, sink, fr).to(_BF)
            idx, tl = _build_h_idx(pos, cu, T)
            self.assertEqual(int(tl.sum()), int(alw.sum()))
            for ul in (True, False) if lbl == "single" else (True,):
                tl_ = tl if ul else None
                out = ernie_h_sparse_attn(qr, ks.unsqueeze(1), idx, sink, tl_)
                mla = _rope_tail(out, 448, fr, inverse=True)
                self.assertLessEqual(_maxe(mla, ref), 2e-3)

        dec_all = [0, 17, 127, 128, 200, 255, 256, 340]
        for bsz in (1, 4, 8):
            pl = dec_all[:bsz]
            dp = torch.tensor(pl, device=d, dtype=torch.long)
            dfr, qd = ft[dp], (torch.randn(bsz, 64, 512, device=d) * 3.0).to(_BF)
            ws, bs, kst, ck, cb, refs = [], [], [], [0], [0], []
            for bi, p in enumerate(pl):
                lo, ni = max(0, p - 127), (p + 1) // 128
                wk = (torch.randn(p - lo + 1, 512, device=d) * 0.1).to(_BF)
                bk = (torch.randn(ni, 512, device=d) * 0.1).to(_BF)
                ws.append(wk)
                bs.append(bk)
                kst.append(lo)
                ck.append(ck[-1] + p - lo + 1)
                cb.append(cb[-1] + ni)
                ckt = torch.cat([wk, bk], 0) if ni > 0 else wk
                ri = _h_ref(qd[bi : bi + 1], ckt, None, sink, dfr[bi : bi + 1])
                refs.append(ri.to(_BF))
            aw = torch.cat(ws, 0)
            ktbl = torch.cat([aw, torch.cat(bs, 0) if cb[-1] > 0 else aw[:0]], 0)
            kw = dict(cu_kv=_t32(ck, d), ks=kst, cb=cb)
            id_, ld_ = _build_h_idx(dp, _ar(bsz + 1, d), int(aw.shape[0]), **kw)
            od = ernie_h_sparse_attn(qd, ktbl, id_, sink, ld_)
            md = _rope_tail(od, 448, dfr, inverse=True)
            self.assertLessEqual(_maxe(md, torch.cat(refs, 0)), 2e-3)

    def test_02_d_sparse_attn_and_mla_projections(self) -> None:
        d, ok = self.dev, self.assertTrue
        off = torch.linspace(-2.0, 2.0, 64, device=d)
        dum = NS(softmax_offset=off, c_kv=512, scale=D_SM_SCALE)
        wuk, wuv = _rn(d, (64, 512, 192)) * 0.1, _rn(d, (64, 256, 512)) * 0.04
        wukt, wuvt = wuk.transpose(1, 2).contiguous(), wuv.transpose(1, 2)
        for T in (1, 19, 129):
            qn, qp = _rn(d, (T, 64, 192)) * 0.2, _rn(d, (T, 64, 64)) * 0.2
            qa = d_absorb_q(qn, wuk, qp)
            bm = torch.bmm(qn.transpose(0, 1), wukt).transpose(0, 1)
            ref_a = torch.cat([bm, qp], -1)
            ok(_eq(qa, ref_a))
            op = _e(d, (T, 64, 576))
            op[:, :, 512:].copy_(qp)
            qnt = qn.transpose(0, 1).contiguous()
            kw = dict(q_nope_htd=qnt, w_uk_t=wukt, out=op, q_pe_written=True)
            ok(_eq(d_absorb_q(None, None, None, **kw), ref_a))
            if T == 129:
                e32 = torch.einsum("thd,hcd->thc", qn.float(), wuk.float()).to(_BF)
                self.assertLessEqual(_maxe(qa, torch.cat([e32, qp], -1)), 5e-3)
                lat = _rn(d, (T, 64, 512)) * 0.2
                vref = torch.bmm(lat.transpose(0, 1), wuvt).transpose(0, 1)
                ok(_eq(d_project_v(lat, wuv), vref))

        for T in (300, 2400):
            qd = (torch.randn(T, 64, 576, device=d) * 2.5).to(_BF)
            lkv = (torch.randn(T, 576, device=d) * 0.1).to(_BF)
            idx, tl = _f(d, (T, 1, 2176), -1), _e(d, (T,), _I32)
            alw = _z(d, (T, T), torch.bool)
            g = torch.Generator(device=d).manual_seed(1000 + T)
            for p in range(T):
                rem = max(0, p - 127)
                if rem <= 2048:
                    ri = _ar(rem, d)
                else:
                    ri = torch.randperm(rem, generator=g, device=d)[:2048].to(_I32)
                cb = torch.cat([ri, torch.arange(rem, p + 1, device=d, dtype=_I32)])
                idx[p, 0, : cb.numel()], tl[p], alw[p, cb.long()] = cb, cb.numel(), True
            rd = _d_attend(dum, qd.float(), lkv, alw).permute(1, 0, 2).to(_BF)
            for ul in (True, False):
                tl_ = tl if ul else None
                od = ernie_d_sparse_attn(qd, lkv.unsqueeze(1), idx, off, tl_)
                self.assertLessEqual(_maxe(od, rd), 2e-3)

    @torch.inference_mode()
    def test_03_vha_inv_rope_sig_gate_and_q_norm_rope_parity_and_cg(self) -> None:
        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(2026)
        v0 = _rn(d, (64, 16), _F32, g) * 0.1
        self.assertFalse(is_vha_identity(v0))
        ok(is_vha_identity(torch.zeros_like(v0)))
        ok(is_vha_identity(torch.zeros((64, 16))))
        mix = build_vha_matrix(_rn(d, (64, 16), _F32, g) * 0.1, v0, dtype=_BF)
        fc, fri = _mk_freqs(_ROPE_ROWS, d)

        vha_cases = (
            (512, 448, 1, 1, 8, 0, 1, 0, 1),
            (512, 448, 1, 1, 8, 1, 1, 0, 1),
            (512, 448, 1, 0, 8, 0, 1, 0, 1),
            (512, 448, 1, 0, 8, 0, 1, 0, 4),
            (512, 448, 0, 0, 8, 0, 1, 0, 1),
            (512, 448, 0, 0, 1, 1, 1, 0, 1),
            (512, 448, 1, 1, 8, 0, 0, 0, 1),
            (512, 448, 1, 1, 8, 0, 1, 128, 1),
            (256, 192, 1, 1, 1, 0, 1, 0, 1),
            (256, 192, 0, 0, 1, 0, 1, 0, 1),
            (256, 192, 0, 0, 4, 0, 0, 0, 1),
        )
        for ci, (D, nope, hr, up, ng, is_id, ue8, gmk, ql) in enumerate(vha_cases):
            ts = (0, 1, 7, 65, 513) if ci == 0 else (0, 1, 4, 7, 65)
            for T in ts:
                bad_gm = gmk > 0 and (T > gmk or T == 0)
                if bad_gm or (hr and not up and T > 0 and T % ql):
                    continue
                o = _rn(d, (T, 64, D), _BF, g)
                pos = ((_ar(T, d) * 7) % 1024) if (hr and up) else None
                frow = fc[: max(1, T // ql)].contiguous() if (hr and not up) else None
                ri = fri if up else (None if frow is None else torch.view_as_real(frow))
                rkw = dict(nope=nope, ng=ng, is_id=bool(is_id), ue8=bool(ue8), gmk=gmk)
                rf, rs = _ref_vha_fp8(o, mix, ri, pos, **rkw)
                kw = dict(nope_dim=nope, n_groups=ng, vha_mix=None if is_id else mix)
                kw.update(is_identity=bool(is_id), scale_ue8m0=bool(ue8))
                kw["group_major_m_buf"] = gmk
                if up:
                    kw.update(pos_i32=pos, freqs_table_ri=fri)
                else:
                    kw["freqs_row"] = frow
                with _no_sync():
                    cf, cs = ernie_vha_inv_rope_fp8_quant(o, **kw)
                self.assertEqual((cf.shape, cs.shape), (rf.shape, rs.shape))
                self.assertEqual(cs.dtype, rs.dtype)
                if T == 0:
                    continue
                self.assertEqual(cs.stride(), rs.stride())
                tm = gmk if gmk > 0 else ((T + 3) // 4) * 4
                if tm > T:
                    st = cs.untyped_storage()
                    if gmk > 0:
                        tail = cs[:, T:, :]
                    elif ng == 1:
                        sh_t, st_t = (cs.shape[1], tm), (tm, 1)
                        tail = _e(d, 0, cs.dtype).set_(st, 0, sh_t, st_t)[:, T:]
                    else:
                        sh_t, st_t = (ng, cs.shape[2], tm), (cs.shape[2] * tm, tm, 1)
                        tail = _e(d, 0, cs.dtype).set_(st, 0, sh_t, st_t)[:, :, T:]
                    ok(bool(torch.all(tail == 0)))
                if is_id and not hr:
                    cfv, rfv = (cf[:, :T], rf[:, :T]) if gmk > 0 else (cf, rf)
                    csv, rsv = (cs[:, :T], rs[:, :T]) if gmk > 0 else (cs, rs)
                    ok(_u8eq(cfv, rfv) and _eq(csv, rsv))
                else:
                    cf_ = cf[:, :T].transpose(0, 1) if gmk > 0 else cf
                    cs_ = cs[:, :T].transpose(0, 1) if gmk > 0 else cs
                    rf_ = rf[:, :T].transpose(0, 1) if gmk > 0 else rf
                    rs_ = rs[:, :T].transpose(0, 1) if gmk > 0 else rs
                    dqc, dqr = _deq_vha(cf_, cs_, ng), _deq_vha(rf_, rs_, ng)
                    ok(sf.cosine_sim(dqc, dqr) > 0.9999)
                    ok(sf.rel_l2(dqc, dqr) < 0.015)

        # VHA + sigmoid gate (CRITICAL: non-contig d_project_v + .reshape(T, 64 * 256))
        wuv_t = _rn(d, (64, 512, 256), _BF, g) * 0.05
        for T in (1, 4, 65):
            lat = _rn(d, (T, 64, 512), _BF, g)
            vp = d_project_v(lat, w_uv_t=wuv_t, contiguous=False)
            gd = _rn(d, (T, 64 * 256), _BF, g)
            for is_id in (False, True):
                mx_ = None if is_id else mix
                vm = sf.ref_vha_inv_rope(vp, mx_).reshape(T, 64 * 256)
                for ue8 in (True, False):
                    rf, rs = ernie_sigmoid_gate_mul_fp8_quant(vm, gd, scale_ue8m0=ue8)
                    kw = dict(vha_mix=mix, is_identity=is_id, scale_ue8m0=ue8)
                    cf, cs = ernie_vha_sigmoid_gate_mul_fp8_quant(vp, gd, **kw)
                    ok(sf.cosine_sim(_deq_vha(cf, cs), _deq_vha(rf, rs)) > 0.9999)
        for dd in (128, 512):
            od, gd = _rn(d, (7, 64, dd), _BF, g), _rn(d, (7, 64 * dd), _BF, g)
            kw = dict(vha_mix=mix, is_identity=False, scale_ue8m0=True)
            cf, cs = ernie_vha_sigmoid_gate_mul_fp8_quant(od, gd, **kw)
            vm = sf.ref_vha_inv_rope(od, mix).reshape(7, -1)
            rf, rs = ernie_sigmoid_gate_mul_fp8_quant(vm, gd, scale_ue8m0=True)
            ok(sf.cosine_sim(_deq_vha(cf, cs), _deq_vha(rf, rs)) > 0.9999)

        # Sigmoid gate + sgl exact parity + strided + TMA tail + GMR
        zq, gq = _rn(d, (37, 16384), _BF, g), _rn(d, (37, 16384), _BF, g)
        yf, ys = ernie_sigmoid_gate_mul_fp8_quant(zq, gq, scale_ue8m0=True)
        qkw = dict(group_size=128, eps=1e-4, column_major_scales=True)
        qkw.update(scale_tma_aligned=True, scale_ue8m0=True)
        ryf, rys = sgl_per_token_group_quant_fp8(sf.ref_sigmoid_gate_mul(zq, gq), **qkw)
        ok(_eq(ys, rys) and _u8eq(yf, ryf))
        for kd in (8192, 16384):
            for T in (0, 1, 7, 65):
                z = _rn(d, (T, kd), _BF, g)
                _, gs = _rn(d, (T, 32768 + kd), _BF, g).split((32768, kd), -1)
                for gi in (gs, gs.contiguous()):
                    for ue8 in (True, False):
                        with _no_sync():
                            cf, cs = ernie_sigmoid_gate_mul_fp8_quant(
                                z, gi, scale_ue8m0=ue8
                            )
                        if T == 0:
                            self.assertEqual((cf.shape, cs.shape[0]), ((0, kd), 0))
                            continue
                        rf, rs = _ref_sig_fp8(z, gi, ue8)
                        dqc, dqr = _deq_vha(cf, cs), _deq_vha(rf, rs)
                        ok(sf.cosine_sim(dqc, dqr) > 0.9999)
                        ok(sf.rel_l2(dqc, dqr) < 0.015)
                        tm = ((T + 3) // 4) * 4
                        if tm > T:
                            st_ = cs.untyped_storage()
                            sh_ = (cs.shape[1], tm)
                            sft = _e(d, 0, cs.dtype).set_(st_, 0, sh_, (tm, 1))
                            ok(bool(torch.all(sft[:, T:] == 0)))
        zg, gg = _rn(d, (8, 64, 1024), _BF, g), _rn(d, (53, 8192), _BF, g)
        kw_g = dict(scale_ue8m0=True, z_is_gmr=True)
        cf, cs = ernie_sigmoid_gate_mul_fp8_quant(zg, gg, **kw_g)
        zr = zg[:, :53, :].permute(1, 0, 2).reshape(53, 8192)
        rf, rs = _ref_sig_fp8(zr, gg, True)
        ok(sf.cosine_sim(_deq_vha(cf, cs), _deq_vha(rf, rs)) > 0.9999)

        # H q_norm_rope parity + combined CG replay
        for T in (0, 1, 7, 65):
            qs, _ = _rn(d, (T, 32768 + 8192), _BF, g).split((32768, 8192), -1)
            pos = (_ar(T, d) * 5) % _ROPE_ROWS
            for qi in (qs, qs.contiguous()):
                with _no_sync():
                    cq = hkv.ernie_h_q_norm_rope(qi, pos, fri, 1e-6)
                self.assertEqual(tuple(cq.shape), (T, 64, 512))
                if T > 0:
                    c1 = _ref_h_qnr(qi, pos, fri)
                    c2 = hkv.ernie_h_q_norm_rope_triton(qi, pos, fri, 1e-6)
                    for cmp in (c1, c2):
                        ok(sf.cosine_sim(cq, cmp) > 0.99999)
                        ok(sf.rel_l2(cq, cmp) < 0.005)
        oc, zc = _rn(d, (56, 64, 512), _BF, g), _rn(d, (56, 8192), _BF, g)
        gc, qc = _rn(d, (56, 8192), _BF, g), _rn(d, (56, 32768), _BF, g)
        pc = (_ar(56, d) * 3) % 1024
        kwc = dict(nope_dim=448, pos_i32=pc, freqs_table_ri=fri, n_groups=8)
        kwc.update(vha_mix=mix, is_identity=False, scale_ue8m0=True)
        run_cg = lambda: (
            ernie_vha_inv_rope_fp8_quant(oc, **kwc),
            ernie_sigmoid_gate_mul_fp8_quant(zc, gc, scale_ue8m0=True),
            hkv.ernie_h_q_norm_rope(qc, pc, fri, 1e-6),
        )
        mut_cg = lambda: [t.copy_(torch.randn_like(t)) for t in (oc, zc, gc, qc)]
        (vf, vs), (gf, gs), qrc = _cg_replay(d, run_cg, mut_cg)
        (vfe, vse), (gfe, gse), qre = run_cg()
        ok(_u8eq(vf, vfe) and _eq(vs, vse) and _u8eq(gf, gfe) and _eq(gs, gse))
        ok(_eq(qrc.view(_U16), qre.view(_U16)))

    @torch.inference_mode()
    def test_04_d_fp8_indexer_recall_sm90_pad128_and_subpage64_nextn_cg(self) -> None:
        from fast_hadamard_transform import hadamard_transform

        d, ok = self.dev, self.assertTrue
        if not is_sm12x(d):
            from deep_gemm import fp8_mqa_logits

            self.assertIsNotNone(fp8_mqa_logits)
        xt, yt = _rn(d, (16, 128)), _rn(d, (16, 128))
        hx, hy = sf.fwht_fp32(xt), sf.fwht_fp32(yt)
        d0 = ((xt.float() * yt.float()).sum(-1) - (hx * hy).sum(-1)).abs().max()
        ht = hadamard_transform(xt, scale=128**-0.5)
        ok(float(d0) <= 1e-4 and _maxe(hx.to(_BF), ht) <= 2e-2)

        a, T, eb = Ernie55Args(), 2500, 256
        fa = (a.index_head_dim // 2, 4096, 0, a.rope_theta, 1.0, 1, 32, d)
        ifr = precompute_freqs_cis(*fa)
        pos, doc, cu = _ar(T, d), _z(d, (T,), _I32), _t32([0, T], d)
        qi = _rn(d, (T, 64, 128))
        ki = F.layer_norm(torch.randn(T, 128, device=d), (128,)).to(_BF)
        hw = F.softplus(torch.randn(T, 64, device=d)) * (64**-0.5) * (128**-0.5)
        ctx = _IdxCtx(T // eb + 2, d, eb=eb, fr=torch.view_as_real(ifr).contiguous())
        kw_cat = torch.cat([ki, hw.to(_BF)], -1)
        qf8, wf = ctx.cache(qi, kw_cat, pos, doc, ws=1.0)
        rem = torch.clamp(pos - 127, min=0)
        pkw = _pf_kw(T, T, cu, _z(d, (T,), _I32), rem)
        _, iphys, lf8 = ctx.paged(qf8, wf, pos, doc, _t32([T], d), rem, **pkw)
        if8 = torch.where(iphys >= 0, iphys - eb, iphys)
        rkw = dict(q_freqs_cis=ifr[:T], k_freqs_cis=ifr[:T], window_size=128, topk=2048)
        iref, lref = sf.d_indexer_hadamard_fp32_ref(qi, ki, hw, pos, cu, **rkw)
        ok(tuple(if8.shape) == (T, 1, 2176) and _eq(lf8, lref))
        for ps in (0, 63, 127, 128, 1000, 2175):
            c = int(lf8[ps])
            self.assertEqual(
                set(if8[ps, 0, :c].tolist()), set(iref[ps, 0, :c].tolist())
            )
        fcl, rcl = if8[:, 0, :2048].cpu(), iref[:, 0, :2048].cpu()
        recs = [
            len(set(fcl[p].tolist()) & set(rcl[p].tolist())) / 2048.0
            for p in range(2176, T)
        ]
        ok(min(recs) > 0.97 and sum(recs) / len(recs) > 0.98)
        qabs, lkv = _rn(d, (T, 64, 576)) * 0.25, _rn(d, (T, 576)) * 0.25
        qabs[:, :, :128], lkv[:, :128] = qi * 1.5, ki * 1.5
        off = torch.linspace(-1.5, 1.5, 64, device=d)
        of8 = ernie_d_sparse_attn(qabs, lkv, if8, off, lf8)
        oref = ernie_d_sparse_attn(qabs, lkv, iref, off, lref)
        ok(sf.cosine_sim(of8[2176:], oref[2176:]) > 0.999)
        ok(sf.cosine_sim(of8, oref) > 0.999)

        # SM90 pad128 & FP8 MQA (H=32, 64)
        r64 = _ar(64, d).repeat(40, 1)
        with patch.object(smd, "is_sm90", return_value=True):
            p128 = smd._ensure_indices_3d_pad64(r64)
            ok(tuple(p128.shape) == (40, 1, 128) and _eq(p128[:, 0, :64], r64))
            ok(bool((p128[:, 0, 64:] == -1).all()))
        with patch.object(smd, "is_sm90", return_value=False):
            self.assertEqual(
                tuple(smd._ensure_indices_3d_pad64(r64).shape), (40, 1, 64)
            )
        ks10, ke220 = _f(d, (19,), 10), _f(d, (19,), 220)
        for h in (32, 64):
            qf = torch.randn(19, h, 128, device=d).clamp(-400, 400).to(_F8)
            kf = torch.randn(270, 128, device=d).clamp(-400, 400).to(_F8)
            ksf, wf_ = torch.rand(270, device=d) * 0.05, torch.rand(19, h, device=d)
            out = dis._score_mqa_logits_raw(
                qf, kf, ksf, wf_, ks10, ke220, clean_logits=True
            )
            dots = torch.relu(torch.einsum("mhd,nd->mhn", qf.float(), kf.float()))
            ref = torch.einsum("mh,mhn->mn", wf_, dots) * ksf[None, :]
            self.assertLessEqual(_maxe(out[:, 10:220], ref[:, 10:220]), 1e-3)

        # Blackwell subpage64 + next_n hoisted + CG replay
        if dip.can_use_dg_paged_indexer(64, 256, 132, 256 * 132, d):
            g = torch.Generator(device=d).manual_seed(4242)
            B, ql, sfl, T = 2, 4, 640, 8
            bt, fr = _t32([[2, 5, 8, 0], [3, 6, 9, 0]], d), _z(d, (sfl, 32, 2), _F32)
            fr[..., 0] = 1.0
            c2 = _IdxCtx(12, d, fr=fr, bt=bt, had=ctx.had)
            pf = torch.cat([_ar(sfl, d)] * B)
            df = torch.cat([_f(d, (sfl,), b) for b in range(B)])
            w1 = torch.ones((B * sfl, 64), dtype=_BF, device=d)
            k_pf = torch.cat([_rn(d, (B * sfl, 128), _BF, g), w1], -1)
            c2.cache(_rn(d, (B * sfl, 64, 128), _BF, g), k_pf, pf, df, ws=1.0)
            pq = _t32([636, 637, 638, 639, 500, 501, 502, 503], d)
            dq, se = _t32([0, 0, 0, 0, 1, 1, 1, 1], d), _t32([640, 504], d)
            rm = torch.clamp(pq - 127, min=0)
            wr_q = torch.rand((T, 64), device=d, generator=g).to(_BF)
            k_q = torch.cat([_rn(d, (T, 128), _BF, g), wr_q], -1)
            qf8, wf = c2.cache(_rn(d, (T, 64, 128), _BF, g), k_q, pq, dq, ws=1.0)
            dgb = _e(d, (B, bt.shape[1] * 4), _I32)
            sp_k = dict(batch_size=B, q_len_per_req=ql, is_draft_prefill=False)
            sp_k["dg_bt_buf"] = dgb
            pre = dip.prepare_d_indexer_dg_paged_step(bt, dq, rm, 256, **sp_k)
            self.assertEqual(pre[2], ql)
            ckw = _dc_kw(T, d)
            _, ib, lb_ = c2.paged(
                qf8, wf, pq, dq, se, rm, **ckw, **_dg_kw(B, ql, pre=pre)
            )
            _, in1, ln1 = c2.paged(qf8, wf, pq, dq, se, rm, **ckw, **_dg_kw(B, 1, True))
            with patch.object(dip, "can_use_dg_paged_indexer", return_value=False):
                _, itr, ltr = c2.paged(qf8, wf, pq, dq, se, rm, **ckw)
            ok(_eq(lb_, ln1) and _eq(lb_, ltr) and _eq(ib, in1))
            for r in range(T):
                ov = len(set(ib[r, 0, :64].tolist()) & set(itr[r, 0, :64].tolist()))
                self.assertGreaterEqual(ov, 62)
            rlv = _t32([200, 201, 202, 203, 180, 181, 182, 183], d)
            oi, ol = _e(d, (T, 1, 256), _I32), _e(d, (T,), _I32)
            trb = _e(d, (T, 64), _I32)

            def _cg():
                pc_ = dip.prepare_d_indexer_dg_paged_step(bt, dq, rlv, 256, **sp_k)
                bk = _dg_kw(B, ql, pre=pc_, bufs=(trb, oi, ol))
                return c2.paged(qf8, wf, pq, dq, se, rlv, **ckw, **bk)

            _cg_replay(d, _cg, lambda: rlv.copy_(rm))
            ok(_eq(oi[:, :, : len(ib[0, 0])], ib))

    @torch.inference_mode()
    def test_05_flashindexer_h8_prequant_wiring_rejection_and_skip_q(self) -> None:
        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(8808)
        qf8 = _rn(d, (20, 8, 128), _F32, g).clamp(-400, 400).to(_F8)
        kf8 = _rn(d, (1200, 128), _F32, g).clamp(-400, 400).to(_F8)
        ks8 = torch.rand((1200,), device=d, generator=g) * 0.05
        wf8 = torch.rand((20, 8), device=d, generator=g)
        ksr = torch.cat([_z(d, 10, _I32), _f(d, (10,), 600)])
        ker = ksr + 580
        dots = torch.relu(torch.einsum("mhd,nd->mhn", qf8.float(), kf8.float()))
        ref8 = torch.einsum("mh,mhn->mn", wf8, dots) * ks8[None, :]
        p1 = patch.object(dis, "is_sm12x", return_value=False)
        p2 = patch.object(dis, "get_sm", return_value=(9, 0))
        with p1, p2:
            out = dis._score_mqa_logits_raw(
                qf8, kf8, ks8, wf8, ksr, ker, clean_logits=True
            )
            for r in range(20):
                lo, hi = int(ksr[r]), int(ker[r])
                self.assertLessEqual(_maxe(out[r, lo:hi], ref8[r, lo:hi]), 1e-3)

        sfl = 640
        fr = _z(d, (sfl, 32, 2), _F32)
        fr[..., 0] = 1.0
        c8 = _IdxCtx(6, d, fr=fr, bt=_t32([[1, 2, 3, 0]], d))
        pos, doc = _ar(sfl, d), _z(d, (sfl,), _I32)
        w8 = torch.rand((sfl, 8), device=d, generator=g).to(_BF)
        kw8 = torch.cat([_rn(d, (sfl, 128), _BF, g), w8], -1)
        qf, wf = c8.cache(_rn(d, (sfl, 8, 128), _BF, g), kw8, pos, doc, 8, ws=1.0)
        pkw = _dc_kw(4, d, mc=640)
        rm4 = torch.clamp(pos[-4:] - 127, min=0)
        _, i8, l8 = c8.paged(
            qf[-4:], wf[-4:], pos[-4:], doc[-4:], _t32([sfl], d), rm4, **pkw
        )
        ok(_eq(l8, _f(d, (4,), 192)) and bool((i8[:, 0, :192] >= 0).all()))

        # Pre-quant exact parity (T=19, 2500) + select_indices
        fc = precompute_freqs_cis(64, 4096, 0, 8.0e6, 1.0, 1, 32, d)
        fri = torch.view_as_real(fc).contiguous()
        lw = _rn(d, (128,), _F32, g) * 0.1 + 1.0
        lb = _rn(d, (128,), _F32, g) * 0.05
        gw = (_rn(d, (64, 256), _BF, g) * 0.05).contiguous()
        gb = _rn(d, (64,), _F32, g) * 0.02
        for T in (19, 2500):
            nb = T // 256 + 4
            cp = _IdxCtx(nb, d, fr=fri, had=c8.had)
            cp.lw, cp.lb = lw, lb
            pb, pb8, pb32 = _mk_idx_pool(nb, d)
            pk, pk8, pk32 = _mk_idx_pool(nb, d)
            _, ph8, ph32 = _mk_idx_pool(nb, d)
            qr, kw_ = _rn(d, (T, 64 * 128), _BF, g), _rn(d, (T, 192), _BF, g)
            hid, pos, doc = _rn(d, (T, 256), _BF, g), _ar(T, d), _z(d, (T,), _I32)
            q64, w64 = cp.cache(qr, kw_, pos, doc)
            qr_, wr_ = dis.flashindexer_select_heads_ref(q64, w64, gw, gb, hid, 8)
            fik = _fi_kw(gw, gb, hid, wp=True)
            qp, wp = cp.cache(qr, kw_, pos, doc, pool=(pb8, pb32), **fik)
            cp.cache(qr, kw_, pos, doc, pool=(pk8, pk32), need_q_score=False)
            ok(tuple(qp.shape) == (T, 8, 128) and tuple(wp.shape) == (T, 8))
            ok(_eq(pb, pk) and _maxe(qp, qr_) <= 1e-4 and _maxe(wp, wr_) <= 1e-4)
            if T >= 1024:
                ok(_eq(cp.u8, pb))
            else:
                s_c = sf.cosine_sim(
                    cp.ip8[1, : T * 128].float(), pb8[1, : T * 128].float()
                )
                self.assertGreater(s_c, 0.99999)
            q8s = qr[:, : 8 * 128].contiguous()
            qh8, wh8 = cp.cache(q8s, kw_, pos, doc, 8, pool=(ph8, ph32))
            ok(_u8eq(qh8, q64[:, :8, :]) and _eq(wh8, w64[:, :8]))
        q19 = _rn(d, (19, 64, 128), _F32, g).clamp(-400, 400).to(_F8)
        w19 = torch.rand((19, 64), device=d, generator=g)
        h19 = _rn(d, (19, 256), _BF, g)
        ti, tg = dis.flashindexer_select_indices(gw, gb, h19, 8)
        rows = _ar(19, d, torch.long)[:, None]
        qr_, wr_ = dis.flashindexer_select_heads_ref(q19, w19, gw, gb, h19, 8)
        ok(_u8eq(q19[rows, ti.long()].contiguous(), qr_))
        self.assertLessEqual(_maxe(w19[rows, ti.long()] * tg, wr_), 1e-4)

        # ErnieFusedDAttention.forward_paged pre-quant FlashIndexer wiring
        dak = dict(n_layers=1, dim=256, d_q_lora_rank=256, compress_ratios=[-2])
        dak.update(
            has_compressor=False, has_flashindexer=True, flashindexer_topk_heads=8
        )
        da = Ernie55Args(use_plain_rope=True, max_position_embeddings=4096, **dak)
        dw = sf.build_d_attn_weights(da, 777, d, with_flashindexer=True)
        d_attn = ErnieFusedDAttention(da, dw)
        for Ld in (320, 2350):
            xd = (_rn(d, (Ld, da.dim), _F32, g) * 0.2).to(_BF)

            def _mkd():
                c = fk.FakeKVCache([fk.D_TAGS], 2, 16, d, da, stride_pad=0)
                r = fk.FakeRequest(c)
                r.ensure(Ld)
                bt_ = _mk_pf_bt([r], fk.D_TAGS, [Ld], [0], d)
                return c, sm.build_fused_prefill_meta(da, c, bt_, Ld, d)

            ca, ma = _mkd()
            wrp = dip.flashindexer_select_heads_ref
            with patch.object(dip, "flashindexer_select_heads_ref", wraps=wrp) as mp:
                opre = d_attn.forward_paged(xd, 0, ca, ma)
                self.assertEqual(mp.call_count, 0)
            ok(tuple(opre.shape) == (Ld, da.dim) and bool(torch.isfinite(opre).all()))
            cb, mb_ = _mkd()
            ofn = dip.ernie_d_indexer_fused_ln_rope_had_quant_cache
            kdrop = {"flashindexer_gate_w": None, "flashindexer_bias": None}
            no_fi = lambda *a, **k: ofn(*a, **{**k, **kdrop})
            nm = "ernie_d_indexer_fused_ln_rope_had_quant_cache"
            with patch.object(fda, nm, side_effect=no_fi):
                opost = d_attn.forward_paged(xd, 0, cb, mb_)
            self.assertGreater(sf.cosine_sim(opre, opost), 0.9999)

        # Bad topk rejection + need_q_score=False minimal storage + skip_q chaining
        T = 32
        e = _d_cp_env(T, g, d)
        c3 = _IdxCtx(3, d, fp8_dp=True, fr=e.fr, bt=_t32([[1]], d), had=e.had)
        gw8, gb8 = _rn(d, (64, 8), _BF, g), _z(d, 64, _F32)
        h8 = _rn(d, (T, 8), _BF, g)
        for bk in (4, 16):
            fk_ = _fi_kw(gw8, gb8, h8, bk, wp=True)
            with self.assertRaises(ValueError):
                c3.cache(e.q_idx, e.kw_idx, e.pos, e.doc, **fk_)
        kof, kos = _e(d, (T, 128), _F8), _e(d, (T,), _F32)
        ck = dict(kout=(kof, kos), write_paged=False, need_q_score=False)
        qs, ws = c3.cache(e.q_idx, e.kw_idx, e.pos, e.doc, **ck)
        nb_ = (qs.untyped_storage().nbytes(), ws.untyped_storage().nbytes())
        self.assertEqual(
            (tuple(qs.shape), tuple(ws.shape), nb_), ((T, 8, 128), (T, 8), (1, 4))
        )
        pk, qn, qa = _e(d, (T, 400)), _e(d, (64, T, 192)), _e(d, (T, 64, 576))
        pp, dpid = e.pos.clone(), e.doc.clone()
        pp[-1], dpid[-1] = -1, -1
        qkw = dict(pos=pp, doc=dpid, dp=c3.dp, dbt=c3.bt, dbts=1, dmb=1)
        qkw.update(dbs=256 * 656, fp8_p=True)
        _d_q_kv(9, e, qn, qa, pk, 400, **qkw)
        pk.view(_U8)[:, 656:784].copy_(kof.view(_U8))
        pk.view(_F32)[:, 196].copy_(kos)
        cp_kf = _z(d, (T, 128), _U8).view(_F8)
        cp_ks, cp_dk = _f(d, (T,), -999.0, _F32), _f(d, (T, 1, 576), -999.0, _BF)
        cw_k = dict(pos=pp, doc=dpid, kf=cp_kf, ks=cp_ks, dkv=cp_dk)
        cw_k.update(fp8_p=True, ek=True, ed=True)
        _d_cp_w(pk, e, c3.dp, c3.bt, c3.u8, **cw_k)
        ok(_u8eq(cp_kf, kof) and _eq(cp_ks, kos))
        ok(bool(torch.all(cp_dk[-1] != -999.0)))
        zT = _z(d, (T,), _I32)
        pk2 = _pf_kw(T, T, _t32([0, T], d), zT, zT, w=64, tk=64)
        dko, io, lo = c3.paged(
            qs, ws, e.pos, e.doc, _t32([T], d), zT, pre=(cp_kf, cp_ks, cp_dk), **pk2
        )
        ok(tuple(dko.shape) == (T, 1, 576) and tuple(io.shape) == (T, 1, 128))
        ok(_eq(lo, e.pos + 1))

    @torch.inference_mode()
    def test_06_multidoc_compressed_prefill_and_gather_k_subpage64(self) -> None:
        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(9090)
        dls = [600, 700, 800, 900]
        tot, md, nd = sum(dls), max(dls), len(dls)
        bpd = (md + 255) // 256
        bt, bc = _z(d, (nd, bpd), _I32), 1
        cul, pl, dlt, ksl, kel, rll = [0], [], [], [], [], []
        for i, dl in enumerate(dls):
            ni = (dl + 255) // 256
            bt[i, :ni] = _ar(ni, d) + bc
            bc += ni
            p = _ar(dl, d)
            rl, ks = torch.clamp(p - 127, min=0), _f(d, (dl,), cul[-1])
            pl.append(p)
            dlt.append(_f(d, (dl,), i))
            ksl.append(ks)
            rll.append(rl)
            kel.append(ks + rl)
            cul.append(cul[-1] + dl)
        pos, doc = torch.cat(pl), torch.cat(dlt)
        ks, ke, rem = torch.cat(ksl), torch.cat(kel), torch.cat(rll)
        ckv, se, fr = _t32(cul, d), _t32(dls, d), _z(d, (md, 32, 2), _F32)
        fr[..., 0] = 1.0
        ctx = _IdxCtx(nd * bpd + 4, d, fr=fr, bt=bt)
        kh, pkw = _rn(d, (tot, 128), _BF, g), _pf_kw(tot, md, ckv, ks, ke, tk=512)
        for h in (8, 64):
            qh = _rn(d, (tot, h, 128), _BF, g)
            wr = torch.rand((tot, h), device=d, generator=g).to(_BF)
            qf8, wf = ctx.cache(qh, torch.cat([kh, wr], -1), pos, doc, h, ws=1.0)
            _, pidx, tl = ctx.paged(qf8, wf, pos, doc, se, rem, **pkw)
            al = smd._align_up(tot, 4)
            kf, ksc = _e(d, (tot, 128), _F8), _e(d, (al,), _F32)
            ga = [ctx.ip8, ctx.ip32, bt, ckv, kf, ksc, tot, al, nd, bt.stride(0)]
            ga += [int(bt.shape[1]), 256, 256, 256 * 132, 132]
            dip._ernie_d_indexer_gather_k_kernel[((al + 31) // 32,)](
                *ga, BLOCK_R=32, num_warps=4
            )
            for i, dl in enumerate(dls):
                qr, ds, rld = cul[i + 1] - 1, cul[i], dl - 128
                ev = min(rld, 512) + 128
                self.assertEqual(int(tl[qr]), ev)
                qrf, ksf_ = qf8[qr].float(), kf[ds : ds + rld].float()
                dt = torch.relu(torch.einsum("hd,nd->hn", qrf, ksf_))
                scr = torch.einsum("h,hn->n", wf[qr], dt) * ksc[ds : ds + rld]
                ri = (
                    torch.topk(scr, k=512).indices.tolist()
                    if rld > 512
                    else list(range(rld))
                )
                btr = bt[i].tolist()
                rps = {btr[s // 256] * 256 + s % 256 for s in ri}
                hit = len(rps & set(pidx[qr, 0, : min(rld, 512)].tolist()))
                self.assertGreaterEqual(hit, int(len(rps) * 0.99))
                exp_w = [btr[s // 256] * 256 + s % 256 for s in range(dl - 128, dl)]
                self.assertEqual(pidx[qr, 0, min(rld, 512) : ev].tolist(), exp_w)

        # gather_k batched ragged multi-doc + subpage64 + unallocated block 0
        cases = (
            (128, 1, [300]),
            (128, 1, [37, 131, 64, 290, 5]),
            (32, 2, [19, 129, 77]),
        )
        for eb, rat, dlens in cases:
            tpb, nd, cl = eb * rat, len(dlens), [0]
            for li in dlens:
                cl.append(cl[-1] + li)
            tot, al = cl[-1], ((cl[-1] + 3) // 4) * 4
            mb = max((li + tpb - 1) // tpb for li in dlens)
            sp = 64 if (eb >= 64 and eb % 64 == 0) else eb
            bs = ((eb + sp - 1) // sp) * (64 * 132 if sp == 64 else sp * 132)
            nt = nd * mb + 2
            pu8 = _z(d, (nt * bs,), _U8)
            p8, p32, bt = pu8.view(_F8), pu8.view(_F32), _z(d, (nd, mb), _I32)
            perm = torch.randperm(nt - 1, device=d, generator=g) + 1
            rk, rs, cur = _z(d, (tot, 128), _F8), _z(d, (al,), _F32), 0
            for i, dl in enumerate(dlens):
                ni = (dl + tpb - 1) // tpb
                for c in range(ni):
                    pb = 0 if (i == 1 and c == 1 and ni > 1) else int(perm[cur])
                    cur += int(pb > 0)
                    bt[i, c] = pb
                    if pb > 0:
                        for e in range(eb):
                            base = pb * bs + (e // sp) * (64 * 132)
                            o0 = base + (e % sp) * 128
                            v = (_rn(d, (128,), _F32, g) * 0.5).to(_F8)
                            p8[o0 : o0 + 128].copy_(v)
                            sv = float(torch.rand((1,), device=d, generator=g) + 0.1)
                            p32[(base + sp * 128 + (e % sp) * 4) >> 2] = sv
                for sr in range(dl):
                    pb = int(bt[i, sr // tpb])
                    if pb > 0:
                        e = (sr % tpb) // rat
                        base = pb * bs + (e // sp) * (64 * 132)
                        o0 = base + (e % sp) * 128
                        rk[cl[i] + sr].copy_(p8[o0 : o0 + 128])
                        rs[cl[i] + sr] = p32[(base + sp * 128 + (e % sp) * 4) >> 2]
            gk, gs = _e(d, (tot, 128), _F8), _f(d, (al,), -1.0, _F32)
            ga = [p8, p32, bt, _t32(cl, d), gk, gs, tot, al, nd, bt.stride(0)]
            ga += [mb, tpb, eb, bs, 132]
            dip._ernie_d_indexer_gather_k_kernel[((al + 31) // 32,)](
                *ga, SINGLE_DOC=(nd == 1), num_warps=4
            )
            ok(_u8eq(gk, rk) and _eq(gs, rs))

    @torch.inference_mode()
    def test_07_fused_meta_no_compressor_and_b12_dev_lens(self) -> None:
        d, ok = self.dev, self.assertTrue
        ak = dict(n_layers=1, compress_ratios=[128], has_compressor=False)
        a = Ernie55Args(use_plain_rope=True, has_flashindexer=False, **ak)
        kw_c = dict(stride_pad=0, gen_num_per_cycle=7)
        c = fk.FakeKVCache([(SWA_KV_TAG,)], 2, 16, d, a, **kw_c)
        rs = [fk.FakeRequest(c), fk.FakeRequest(c)]
        rs[0].ensure(300)
        rs[1].ensure(140)
        bt = _mk_pf_bt(rs, (SWA_KV_TAG,), [300, 140], [0, 0], d)
        bfn = sm._build_fused_prefill_meta_from_lengths
        m, kh = bfn(a, c, bt, 440, d, [300, 140], [0, 0])
        torch.cuda.synchronize(d)
        self.assertEqual((kh, m.num_tokens), (int(a.window_size), 440))
        self.assertEqual(m.h_total_kv_rows, 440)
        ok(int(m.h_topk_len_i32.max()) <= int(a.window_size))
        ok(int(m.h_indices_i32.max()) < 440)
        ok(bool((m.h_indices_i32[299, :128] >= 0).all()))
        hw = sf.build_h_attn_weights(a, 700, d, with_compressor=False)
        attn = ErnieFusedHAttention(a, hw)
        x = (torch.randn(300, a.dim, device=d) * 0.2).to(_BF)

        def _run_nc(lens):
            cc = fk.FakeKVCache([(SWA_KV_TAG,)], 2, 16, d, a, stride_pad=0)
            rl = [fk.FakeRequest(cc) for _ in lens]
            for r, li in zip(rl, lens):
                r.ensure(li)
            bt_ = _mk_pf_bt(rl, (SWA_KV_TAG,), lens, [0] * len(lens), d)
            mt = sm.build_fused_prefill_meta(a, cc, bt_, 300, d)
            return attn.forward_paged(x, 0, cc, mt)

        os_, op = _run_nc([300]), _run_nc([150, 150])
        ok(bool(torch.isfinite(os_).all()))
        ok(sf.cosine_sim(os_[:150], op[:150]) > 0.9999)
        self.assertLess(_maxe(os_[:150], op[:150]), 2e-2)

        ak2 = dict(n_layers=1, compress_ratios=[128], has_compressor=True)
        ak2.update(has_flashindexer=False, max_position_embeddings=4096)
        a2 = Ernie55Args(use_plain_rope=True, **ak2)
        c2, B = fk.FakeKVCache([fk.H_TAGS], 2, 64, d, a2, stride_pad=0), 12
        il, pl = [30 + b for b in range(B)], [b * 4 for b in range(B)]
        reqs = [fk.FakeRequest(c2) for _ in range(B)]
        for r, lb, pb in zip(reqs, il, pl):
            r.ensure(pb + lb)
        bt2 = _mk_pf_bt(reqs, fk.H_TAGS, il, pl, d)
        m0, k0 = bfn(a2, c2, bt2, sum(il), d, il, pl)
        dkw = dict(il_dev_gpu=_t32(il, d), pl_dev_gpu=_t32(pl, d))
        m1, k1 = bfn(a2, c2, bt2, sum(il), d, il, pl, **dkw)
        ga = object.__getattribute__
        self.assertEqual(k0, k1)
        f1 = "positions_i32 doc_ids_i32 req_start_q_i32 req_len_q_i32 req_prefix_i32"
        for f in (f1 + " req_seq_end_i32 h_topk_len_i32 h_indices_i32").split():
            ok(_eq(ga(m0, f), ga(m1, f)), f)
        dil, dpl = [1 + b % 3 for b in range(B)], [10 + b * 5 for b in range(B)]
        dh = _mk_pf_bt(reqs, fk.H_TAGS, dil, dpl, d, is_pf=False, is_tv=True)
        pkw = dict(
            input_lengths_device=_t32(dil, d), prefix_lengths_device=_t32(dpl, d)
        )
        dd = {tag: sf.PyAttentionInputsDeviceProxy(ai, **pkw) for tag, ai in dh.items()}
        dm0 = sm.build_fused_decode_meta(a2, c2, dh, sum(dil), d)
        dm1 = sm.build_fused_decode_meta(a2, c2, dd, sum(dil), d)
        for f in ("positions_i32", "doc_ids_i32", "req_seq_end_i32", "h_indices_i32"):
            ok(_eq(ga(dm0, f), ga(dm1, f)), f)

    @torch.inference_mode()
    def test_08_d_fp8_sparse_decode_cg_sched_cache_upconvert_and_chunk(self) -> None:
        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(2026)
        dec = dfsd.ernie_d_fp8_sparse_decode
        if dfsd._FLASH_MLA_FP8_AVAILABLE and not is_sm12x(d):
            saved = dict(dfsd._SCHED_META_CACHE)
            dfsd._SCHED_META_CACHE.clear()
            try:
                B, H, tp = 4, 64, 2176
                kvp = dfsd.pack_d_kv_fp8((_rn(d, (2304, 576), _F32, g) * 0.2).to(_BF))
                q = (_rn(d, (B, 1, H, 576), _F32, g) * 0.2).to(_BF)
                sink = _rn(d, (H,), _F32, g) * 0.1
                tls, tll = _t32([1, 2, 5, 6], d), _t32([2049, 2050, 2055, 2056], d)

                def _mki(tl):
                    ix = _f(d, (B, 1, tp), -1)
                    for b in range(B):
                        nv = int(tl[b])
                        ix[b, 0, :nv] = _ar(nv, d)
                    return ix

                ixs, ixl = _mki(tls), _mki(tll)
                os_ = dec(q, kvp, ixs, 64, sink, tls, D_SM_SCALE)
                ol_ = dec(q, kvp, ixl, 64, sink, tll, D_SM_SCALE)
                self.assertNotIn(((B, 1, H), tp), dfsd._SCHED_META_CACHE)
                try:
                    from rtp_llm.models_py.utils.flash_mla_legacy import (
                        flash_mla_sparse_fwd as fmsf,
                    )

                    kvu = dfsd.unpack_d_kv_fp8(kvp).unsqueeze(1).contiguous()
                    qs_ = q.squeeze(1)
                    mk = dict(sm_scale=D_SM_SCALE, d_v=512, attn_sink=sink)
                    rs = fmsf(q=qs_, kv=kvu, indices=ixs, topk_length=tls, **mk)[0]
                    rl = fmsf(q=qs_, kv=kvu, indices=ixl, topk_length=tll, **mk)[0]
                    ok(sf.cosine_sim(os_, rs) > 0.9999)
                    ok(sf.cosine_sim(ol_, rl) > 0.9999)
                    dfsd.prewarm_sched_meta(B, 1, H, tp, d)
                    self.assertIn(((B, 1, H), tp), dfsd._SCHED_META_CACHE)
                    ib, tb, ob = ixs.clone(), tls.clone(), _e(d, (B, H, 512))
                    cg_fn = lambda: dec(q, kvp, ib, 64, sink, tb, D_SM_SCALE, ob)
                    _cg_replay(d, cg_fn, lambda: (ib.copy_(ixl), tb.copy_(tll)))
                    self.assertGreater(sf.cosine_sim(ob, rl), 0.9999)
                except ImportError:
                    pass

                dfsd._SCHED_META_CACHE.clear()
                cmax = dfsd._SCHED_META_CACHE_MAX
                for b in range(1, cmax + 25):
                    dfsd.prewarm_sched_meta(b, 1, 64, tp, d, page_size=64)
                self.assertEqual(len(dfsd._SCHED_META_CACHE), cmax)
                ov = dfsd._SCHED_META_MAX_CACHE_ROWS + 32
                dfsd.prewarm_sched_meta(ov, 1, 64, tp, d)
                self.assertEqual(len(dfsd._SCHED_META_CACHE), cmax)
                dfsd._SCHED_META_CACHE.clear()
                dfsd.prewarm_sched_meta(B, 1, H, tp, d, page_size=64)
                bi = _ar(2048, d).view(1, 1, 2048).expand(B, 1, -1).contiguous()
                ip = F.pad(bi, (0, tp - 2048), value=-1)
                o256 = dec(q, kvp, ip, 256, None, _f(d, (B,), 2048), D_SM_SCALE)
                ok(bool(torch.isfinite(o256).all()))
                dfsd._SCHED_META_CACHE.clear()
                ob = _e(d, (B, H, 512))
                for s in range(5):
                    vl = [512 + s * 100, 600 + s * 100, 700 + s * 100, 800 + s * 100]
                    dec(q, kvp, ip, 64, None, _t32(vl, d), D_SM_SCALE, ob)
                torch.cuda.synchronize(d)
                mem0 = torch.cuda.memory_allocated(d)
                for s in range(50):
                    bv, vl = 1 + s % 4, 500 + (s * 31) % 1500
                    t_ = _f(d, (bv,), vl)
                    dec(q[:bv], kvp, ip[:bv], 64, None, t_, D_SM_SCALE, ob[:bv])
                torch.cuda.synchronize(d)
                ok(len(dfsd._SCHED_META_CACHE) == 0)
                self.assertLessEqual(torch.cuda.memory_allocated(d) - mem0, 4096)
            finally:
                dfsd._SCHED_META_CACHE.clear()
                dfsd._SCHED_META_CACHE.update(saved)

        # FP8 KV prefill upconvert (contig vs strided bt) + 4200 chunk + step_sched_cache
        sl = 640
        fr = _z(d, (sl, 32, 2), _F32)
        fr[..., 0] = 1.0
        cu = _IdxCtx(6, d, fp8_dp=True, fr=fr, bt=_t32([[1, 2, 3, 0]], d))
        pos, doc = _ar(sl, d), _z(d, (sl,), _I32)
        ws_ = torch.rand((sl, 64), device=d, generator=g).to(_BF)
        kw_s = torch.cat([_rn(d, (sl, 128), _BF, g), ws_], -1)
        qf8, wf = cu.cache(_rn(d, (sl, 64, 128), _BF, g), kw_s, pos, doc, ws=1.0)
        pk = dfsd.pack_d_kv_fp8(_rn(d, (sl, 576), _BF, g))
        exp_bf = dfsd.unpack_d_kv_fp8(pk)
        for p in range(sl):
            o0 = (p % 256) * 656
            cu.dp[int(cu.bt[0, p // 256]), o0 : o0 + 656].copy_(pk[p])
        rem, se = torch.clamp(pos - 127, min=0), _t32([sl], d)
        ckw = _pf_kw(sl, sl, _t32([0, sl], d), _z(d, (sl,), _I32), rem, tk=256)
        bts = cu.bt.repeat_interleave(2, 1)[:, ::2]
        self.assertEqual(bts.stride(1), 2)
        dkc, ic, tlc = cu.paged(qf8, wf, pos, doc, se, rem, **ckw)
        dkt, it, tlt = cu.paged(qf8, wf, pos, doc, se, rem, dbt=bts, **ckw)
        self.assertEqual((dkc.dtype, tuple(dkc.shape)), (_BF, (sl, 1, 576)))
        self.assertEqual(int(tlc[-1]), 384)
        self.assertLess(_maxe(dkc[:, 0, :], exp_bf), 1e-6)
        ok(ic[-1, 0, 256:384].tolist() == list(range(sl - 128, sl)))
        ok(_eq(dkt, dkc) and _eq(tlt, tlc) and _eq(it, ic))

        seen_b, sc_map, gm_n = [], {}, [0]

        def _fake_mla(**kw):
            qb = kw["q"]
            seen_b.append(int(qb.shape[0]))
            sh = (qb.shape[0], qb.shape[1], qb.shape[2], 512)
            return torch.ones(sh, dtype=qb.dtype, device=qb.device), None

        def _fake_gm(*_a, **_k):
            gm_n[0] += 1
            return _t32([gm_n[0]], d), None

        # CRITICAL: hoist q_dec, kv_dec, idx_dec, tlen_dec OUTSIDE for _ in range(6):!
        q_dec, kv_dec = _z(d, (8, 64, 576)), _z(d, (4, 64, 656), _U8)
        idx_dec, tlen_dec = _z(d, (8, 1, 64), _I32), _f(d, (8,), 64)
        p1 = patch.object(dfsd, "_FLASH_MLA_FP8_AVAILABLE", True)
        p2 = patch.object(dfsd, "is_sm12x", return_value=False)
        fm = "flash_mla_with_kvcache"
        p3 = patch.object(dfsd, fm, side_effect=_fake_mla, create=True)
        p4 = patch.object(dfsd, "get_mla_metadata", side_effect=_fake_gm, create=True)
        with p1, p2, p3, p4:
            q4, i4 = _z(d, (4200, 64, 576)), _z(d, (4200, 1, 64), _I32)
            co = dec(q4, kv_dec, i4, 64, None, _f(d, (4200,), 64))
            self.assertEqual((seen_b, tuple(co.shape)), ([4096, 104], (4200, 64, 512)))
            gm_n[0] = 0
            skw = dict(step_sched_cache=sc_map, step_sched_tag=(128, 2048))
            for _ in range(6):
                dec(q_dec, kv_dec, idx_dec, 64, None, tlen_dec, **skw)
        self.assertEqual(gm_n[0], 1)
        ei = _e(d, (0,), _I32)
        ma = [False] * 3 + [0, 0, 0, 1] + [ei] * 6 + [{}]
        dm = sm.ErnieAttnStepMeta(*ma, d_mla_sched_cache=sc_map)
        sm.clear_d_indexer_step_meta(dm)
        self.assertIsNone(dm.d_mla_sched_cache)

    @torch.inference_mode()
    def test_09_sm103_cu_diff_pack_logits_topk_v3_l2_and_splitkv(self) -> None:
        from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd

        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(9101)
        od = _e(d, (4,), _I32)
        cu5 = _t32([0, 13, 47, 128, 300], d)
        dip._indexer_cu_diff_i32_kernel[(1,)](cu5, od, 4, BLOCK=128, num_warps=2)
        self.assertEqual(od.tolist(), [13, 34, 81, 172])
        pt, rlt = _f(d, (4, 16), -9.0, _F32), _ar(128, d, _F32).view(4, 32)
        pa = [rlt, _t32([2, 0, 10, 5], d), _t32([10, 0, 30, 8], d), pt, 4, 32]
        pa += [rlt.stride(0), pt.stride(0), 16]
        pkr = dis._indexer_pack_ragged_logits_kernel
        pkr[(4, 1)](*pa, USE_KE_DIFF=True, BLOCK_N=256, num_warps=4)
        got_p = (pt[0, :8].tolist(), pt[2, :16].tolist(), pt[3, :3].tolist())
        exp_p = (list(range(2, 10)), list(range(74, 90)), list(range(101, 104)))
        self.assertEqual(got_p, exp_p)

        if smd._can_use_sm10x_topk_v3(d):
            ws = smd._get_sm10x_topk_v3_workspace(d)
            tcases = (
                (8, 65537, 1, "ties"),
                (8, 65536, 0, "randn"),
                (48, 131072, 0, "randn"),
                (8, 65536, 0, "eq"),
            )
            for bsz, sl, off, mode in tcases:
                if mode == "eq":
                    buf = _f(d, (bsz, sl + off), 1.5, _F32)
                else:
                    buf = _rn(d, (bsz, sl + off), _BF, g).float()
                if mode == "ties":
                    buf[0, off : off + min(sl, 51000) : 17] = 2.5
                sc, lens = buf[:, off:], _f(d, (bsz,), sl)
                lens[1], oi = 1024, _e(d, (bsz, 2048), _I32)
                rtp_llm_ops.topk_v3(sc, lens, oi, ws, 2048, sl)
                for b in range(bsz):
                    vl, got = int(lens[b]), oi[b]
                    if vl <= 2048:
                        ok(got[:vl].tolist() == list(range(vl)))
                        ok(bool((got[vl:] == -1).all()))
                    else:
                        ok(bool(((got >= 0) & (got < vl)).all()))
                        self.assertEqual(int(torch.unique(got).numel()), 2048)
                        s1 = torch.sort(sc[b, :vl].index_select(0, got.long()))[0]
                        s2 = torch.sort(torch.topk(sc[b, :vl], 2048).values)[0]
                        ok(_eq(s1, s2))

        if not (is_sm12x(d) or is_sm90(d)):
            from rtp_llm.models_py.modules.dsv41.fp8.attention import (
                _configure_flash_mla_l2_persist as cfg_l2,
            )

            cudart, lid, lim0 = ctypes.CDLL("libcudart.so"), 6, ctypes.c_size_t(0)
            self.assertEqual(cudart.cudaDeviceGetLimit(ctypes.byref(lim0), lid), 0)
            cfg_l2.cache_clear()
            self.addCleanup(cfg_l2.cache_clear)
            self.addCleanup(lambda: cudart.cudaDeviceSetLimit(lid, lim0.value))
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FLASH_MLA_NO_L2_PERSIST", None)
                ix32 = (_ar(2048, d) * 31).view(1, 1, 2048).expand(32, 1, 2048)
                q32, k32 = _rn(d, (32, 64, 576)), _rn(d, (65536, 1, 576))
                sk64, tl32 = _f(d, (64,), -10.0, _F32), _f(d, (32,), 2048)
                ernie_d_sparse_attn(q32, k32, ix32.contiguous(), sk64, tl32)
                torch.cuda.synchronize(d)
                lim1 = ctypes.c_size_t(0)
                rc = cudart.cudaDeviceGetLimit(ctypes.byref(lim1), lid)
                self.assertEqual((os.environ["FLASH_MLA_NO_L2_PERSIST"], rc), ("1", 0))
                self.assertLessEqual(lim1.value, lim0.value)

        # SplitKV generalized parity + inf/-inf sink + CG
        nkv, kvp = 4096, (_rn(d, (4096, 1, 576), _F32, g) * 0.1).to(_BF)
        sv = torch.linspace(-2.0, 2.0, 64, device=d)
        run_sp = smd._run_flash_mla_sparse_fwd_maybe_splitkv

        def _fms(q, ix, sk, tl):
            kw = dict(d_v=512, attn_sink=sk, topk_length=tl)
            return flash_mla_sparse_fwd(q, kvp, ix, D_SM_SCALE, **kw)[0]

        sp_c = (
            (1, 2176, [2176], True),
            (3, 2176, [0, 129, 2176], True),
            (7, 704, [1, 130, 384, 512, 640, 700, 704], False),
            (16, 2176, [128 + (i * 131) % 2049 for i in range(16)], True),
        )
        for T, kp, ll, us in sp_c:
            qb = (_rn(d, (T, 64, 576), _F32, g) * 0.5).to(_BF)
            ix = _f(d, (T, 1, kp), -1)
            for r, vk in enumerate(ll):
                if vk > 0:
                    ri = torch.randint(0, nkv, (vk,), dtype=_I32, device=d, generator=g)
                    ix[r, 0, :vk] = ri
            tl, sk = _t32(ll, d), sv if us else None
            cand = run_sp(qb, kvp, ix, D_SM_SCALE, sk, tl)
            self.assertLessEqual(_maxe(cand, _fms(qb, ix, sk, tl)), 2e-3)
        qi = (_rn(d, (3, 64, 576), _F32, g) * 0.5).to(_BF)
        ii = torch.randint(0, nkv, (3, 1, 640), dtype=_I32, device=d, generator=g)
        tli = _t32([640, 257, 0], d)
        sp, sn = _f(d, (32,), float("inf"), _F32), _f(d, (32,), float("-inf"), _F32)
        si = torch.cat([sp, sn])
        ci = run_sp(qi, kvp, ii, D_SM_SCALE, si, tli)
        ok(bool((ci[:, :32, :] == 0).all()))
        self.assertLessEqual(_maxe(ci, _fms(qi, ii, si, tli)), 2e-3)
        qcg, tcg = _rn(d, (8, 64, 576)), _f(d, (8,), 2176)
        icg = torch.randint(0, nkv, (8, 1, 2176), dtype=_I32, device=d)
        run_c = lambda: run_sp(qcg, kvp, icg, D_SM_SCALE, sv, tcg)
        co = _cg_replay(d, run_c, lambda: qcg.copy_(torch.randn_like(qcg)))
        self.assertLessEqual(_maxe(co, _fms(qcg, icg, sv, tcg)), 2e-3)

    @torch.inference_mode()
    def test_10_d_cp_strided_zero_copy_fp8_allgather_zero_prefix_and_kq_split(
        self,
    ) -> None:
        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(4242)
        T = 260
        e = _d_cp_env(T, g, d, fr_rows=512, rand_fr=False)
        gw = _rn(d, (64, 256), _BF, g) * 0.05
        gb, hid = _z(d, 64, _F32), _rn(d, (T, 256), _BF, g)
        c1 = _IdxCtx(3, d, fp8_dp=True, fr=e.fr, bt=_t32([[1, 2]], d), had=e.had)
        fik = _fi_kw(gw, gb, hid)

        # 1. Strided zero-copy view vs contiguous + cp_write
        lat_c, qnr, qar = _e(d, (T, 576)), _e(d, (64, T, 192)), _e(d, (T, 64, 576))
        kfc, ksc = _e(d, (T, 128), _F8), _e(d, (T,), _F32)
        _d_q_kv(9, e, qnr, qar, lat_c, 576)
        qc, wc = c1.cache(e.q_idx, e.kw_idx, e.pos, e.doc, kout=(kfc, ksc), **fik)
        pref = _e(d, (T, 648))
        pref[:, :576].copy_(lat_c)
        pref[:, 576:640].copy_(kfc.view(_BF))
        pref[:, 640:642].copy_(ksc.unsqueeze(1).view(_BF))
        pzc, qnz = torch.empty_like(pref), torch.empty_like(qnr)
        qaz = torch.empty_like(qar)
        _d_q_kv(9, e, qnz, qaz, pzc[:, :576], 648)
        kf_v, ks_v = pzc.view(_U8)[:, 1152:1280].view(_F8), pzc.view(_F32)[:, 320]
        qz, wz = c1.cache(e.q_idx, e.kw_idx, e.pos, e.doc, kout=(kf_v, ks_v), **fik)
        ok(_eq(qnz, qnr) and _eq(qaz[:, :, 512:], qar[:, :, 512:]))
        ok(_u8eq(pzc[:, :642], pref[:, :642]) and _u8eq(qz, qc) and _eq(wz, wc))
        dpa, dpb = _z(d, (3, 256 * 656), _U8), _z(d, (3, 256 * 656), _U8)
        ipa, ipb = _z(d, (3, 256 * 132), _U8), _z(d, (3, 256 * 132), _U8)
        for ps, dp_, ip_ in ((pref, dpa, ipa), (pzc, dpb, ipb)):
            _d_cp_w(ps, e, dp_, c1.bt, ip_)
        ok(_eq(dpa, dpb) and _eq(ipa, ipb))

        # 2. FP8 packed allgather (cols=400 vs 648)
        T2 = 23
        e2 = _d_cp_env(T2, g, d)
        gw2, h2 = _rn(d, (64, 8), _BF, g), _rn(d, (T2, 8), _BF, g)
        c2 = _IdxCtx(1, d, fr=e2.fr, bt=c1.bt, had=e2.had)
        fi2, outs = _fi_kw(gw2, gb, h2), []
        for fp8p, cols, ko, sc in ((False, 648, 1152, 320), (True, 400, 656, 196)):
            pk, qn = _e(d, (T2, cols)), _e(d, (64, T2, 192))
            qa = _e(d, (T2, 64, 576))
            oc = pk if fp8p else pk[:, :576]
            qk2 = dict(dbts=2, dmb=2, dbs=256 * 656, fp8_p=fp8p)
            _d_q_kv(9, e2, qn, qa, oc, cols, **qk2)
            kv_ = (pk.view(_U8)[:, ko : ko + 128].view(_F8), pk.view(_F32)[:, sc])
            qo, wo = c2.cache(e2.q_idx, e2.kw_idx, e2.pos, e2.doc, kout=kv_, **fi2)
            dp_, ip_ = _z(d, (3, 256 * 656), _U8), _z(d, (3, 256 * 132), _U8)
            _d_cp_w(pk, e2, dp_, c1.bt, ip_, fp8_p=fp8p)
            outs.append((dp_, ip_, qo, wo, qn, qa))
        as_u8 = lambda t: t.view(_U8) if t.dtype in (_F8, _BF) else t
        for a_, b_ in zip(outs[0][:5], outs[1][:5]):
            ok(_eq(as_u8(a_), as_u8(b_)))
        ok(_u8eq(outs[0][5][:, :, 512:], outs[1][5][:, :, 512:]))

        # 3. Zero-prefix bypass (standard + CP + BF16 zero-copy data_ptr)
        ill = [3100, 2500]
        Tz, bpd = sum(ill), 16
        ez = _d_cp_env(Tz, g, d, fr_rows=4096)
        posz = torch.cat([_ar(lb, d) for lb in ill])
        docz = torch.cat([_f(d, (lb,), b) for b, lb in enumerate(ill)])
        rsez, ckvz = _t32(ill, d), _t32([0, ill[0], Tz], d)
        ksz = torch.cat([_z(d, ill[0], _I32), _f(d, (ill[1],), ill[0])])
        remz = torch.clamp(posz - 127, min=0)
        dbtz = (_ar(2 * bpd, d) + 1).view(2, bpd)
        cz = _IdxCtx(2 * bpd + 2, d, fp8_dp=True, fr=ez.fr, bt=dbtz, had=ez.had)
        qnz, qaz = _e(d, (64, Tz, 192)), _e(d, (Tz, 64, 576))
        pred = _e(d, (Tz, 1, 576))
        qk = dict(pos=posz, doc=docz, dp=cz.dp, dbt=dbtz, dbts=dbtz.stride(0))
        qk.update(dmb=bpd, dbs=256 * 656, fp8_p=True)
        qkw = {**qk, "deq": pred, "wp": True, "wc": False, "edq": True}
        _d_q_kv(9, ez, qnz, qaz, cz.dp, 576, **qkw)
        pkf, pks = _e(d, (Tz, 128), _F8), _e(d, (Tz,), _F32)
        ck1 = dict(kout=(pkf, pks), write_paged=True, need_q_score=True)
        qf8z, wfz = cz.cache(ez.q_idx, ez.kw_idx, posz, docz, **ck1)
        pkw = _pf_kw(Tz, max(ill), ckvz, ksz, ksz + remz)
        iz = lambda **ex: cz.paged(qf8z, wfz, posz, docz, rsez, remz, **pkw, **ex)
        dkr, ir, lr = iz()
        dkb, ib, lb_ = iz(pre=(pkf, pks, pred))
        ok(_u8eq(dkb, dkr) and _eq(ib, ir) and _eq(lb_, lr))
        pkz = _e(d, (Tz, 400))
        _d_q_kv(9, ez, qnz, qaz, pkz, 400, **qk)
        kzo = (pkz.view(_U8)[:, 656:784].view(_F8), pkz.view(_F32)[:, 196])
        ck2 = dict(kout=kzo, write_paged=False, need_q_score=False)
        cz.cache(ez.q_idx, ez.kw_idx, posz, docz, **ck2)
        cdp, ciu = torch.zeros_like(cz.dp), torch.zeros_like(cz.u8)
        ckf, cks = torch.empty_like(pkf), torch.empty_like(pks)
        cdk = torch.empty_like(pred)
        cwz = dict(pos=posz, doc=docz, kf=ckf, ks=cks, dkv=cdk, fp8_p=True)
        _d_cp_w(pkz, ez, cdp, dbtz, ciu, ek=True, ed=True, **cwz)
        pl_ = (ciu.view(_F8), ciu.view(_F32))
        dkc, ic_, lc_ = iz(dp=cdp, pool=pl_, pre=(ckf, cks, cdk))
        ok(_u8eq(ckf, pkf) and _eq(cks, pks) and _u8eq(dkc, dkr))
        ok(_eq(ic_, ir) and _eq(lc_, lr))
        dbf = _rn(d, (cz.nb, 256 * 576), _BF, g)
        _, izr, lzr = iz(dp=dbf, dstr=256 * 576)
        dkz, izb, lzb = iz(dp=dbf, dstr=256 * 576, pre=(pkf, pks, None))
        ok(dkz.data_ptr() == dbf.data_ptr() and _eq(izb, izr) and _eq(lzb, lzr))

        # 4. D-layer CP K/Q split parity
        if not (is_sm12x(d) or is_sm90(d)):
            Ts = 1024
            es = _d_cp_env(Ts, g, d, fr_rows=2048, rand_fr=False)
            cs = _IdxCtx(6, d, fr=es.fr.view(2048, 32, 2), had=es.had)
            pr, qnr = _e(d, (Ts, 400)), _e(d, (64, Ts, 192))
            qar = _e(d, (Ts, 64, 576))
            _d_q_kv(9, es, qnr, qar, pr, 400, dbs=656, fp8_p=True)
            ko1 = (pr.view(_U8)[:, 656:784].view(_F8), pr.view(_F32)[:, 196])
            cargs = (es.q_idx, es.kw_idx, es.pos, es.doc)
            qr_, wr_ = cs.cache(*cargs, kout=ko1, write_paged=False)
            ps, qns = torch.empty_like(pr), torch.empty_like(qnr)
            qas = torch.empty_like(qar)
            _d_q_kv(1, es, qns, qas, ps, 400, dbs=656, fp8_p=True, do_q=False)
            ko2 = (ps.view(_U8)[:, 656:784].view(_F8), ps.view(_F32)[:, 196])
            cs.cache(*cargs, kout=ko2, write_paged=False, need_q_score=False)
            qk8 = dict(dbs=656, do_kv=False, wc=False, fp8_p=True, do_q=True)
            _d_q_kv(8, es, qns, qas, qas, 1, **qk8)
            qs_, ws_ = cs.cache(*cargs, write_paged=False, skip_k=True)
            ok(_eq(ps.view(_U8)[:, :788], pr.view(_U8)[:, :788]) and _eq(qns, qnr))
            ok(_eq(qas[:, :, 512:], qar[:, :, 512:]))
            ok(_u8eq(qs_, qr_) and _eq(ws_, wr_))

    def _check_h_sw(self, inp, swbt, stbt, *, strided=False, nb=None, **o):
        d, T = self.dev, int(inp[4].numel())
        nb = (int(inp[6].numel()) * 3 + 2) if nb is None else nb
        if strided:
            pr, pa = _e(d, (T, 2560)), _e(d, (T, 2560))
            krr, sor = pr[:, :512], pr.view(_F32)[:, 256:]
            kra, soa = pa[:, :512], pa.view(_F32)[:, 256:]
        else:
            krr, kra = _e(d, (T, 512)), _e(d, (T, 512))
            sor, soa = _e(d, (T, 1024), _F32), _e(d, (T, 1024), _F32)
        sw_s, st_s = _opt(o, "sw_s", None), _opt(o, "st_s", None)
        sw_sh = (nb, sw_s) if sw_s is not None else (nb * 136, 512)
        st_sh = (nb, st_s) if st_s is not None else (nb * 130, 1024)
        swr, swa = _z(d, sw_sh), _z(d, sw_sh)
        str_p, sta_p = _z(d, st_sh, _F32), _z(d, st_sh, _F32)
        _h_sw(inp, (krr, sor, swr, swbt, str_p, stbt), False, **o)
        self.assertTrue(_h_sw(inp, (kra, soa, swa, swbt, sta_p, stbt), True, **o))
        _clos(kra, krr, 1e-2)
        if _opt(o, "es", False):
            _clos(soa, sor)
        if _opt(o, "wd", True):
            _clos(swa, swr, 1e-2)
            if _opt(o, "hc", True):
                _clos(sta_p, str_p)
        return krr, swr

    @torch.inference_mode()
    def test_11_h_kv_aot_state_write_gather_comp_pool_strided_neg_and_cg(self) -> None:
        d, ok = self.dev, self.assertTrue
        g = torch.Generator(device=d).manual_seed(20261127)
        _, fr = _mk_freqs(2048, d)
        ape = _rn(d, (128, 512), _F32, g)

        # 1. comp_pool_chunk AOT vs Triton
        for jb in (1, 4):
            B, rl = 8, jb * 128
            stw = _rn(d, (B * rl, 1024), _F32, g)
            cw = _rn(d, (512,), _BF, g) * 0.5 + 1.0
            rsq, rp, rse = _ar(B, d) * rl, _z(d, (B,), _I32), _f(d, (B,), rl)
            sbt, hbt = (_ar(B * 2, d) + 1).view(B, 2), (_ar(B * 3, d) + 1).view(B, 3)
            st1 = _rn(d, (B * 2 + 2, 130 * 1024), _F32, g)
            hc1 = _z(d, (B * 3 + 2, 2 * 512))
            st2, hc2 = st1.clone(), torch.zeros_like(hc1)
            _h_cc(rsq, rp, rse, stw, cw, fr, st1, sbt, hc1, hbt, B, jb, False)
            if fha._CPP_H_COMP_POOL_CHUNK is not None:
                ok(_h_cc(rsq, rp, rse, stw, cw, fr, st2, sbt, hc2, hbt, B, jb, True))
                _clos(hc2.float(), hc1.float(), 8e-3)
                ok(_eq(st1, st2))

        # 2. comp_pool_write AOT vs Triton + CG
        self.assertIsNotNone(fha._CPP_H_COMP_POOL_WRITE)
        cw = (_rn(d, (512,), _F32, g) * 0.2 + 1.0).to(_BF)
        fr8 = _rn(d, (8192, 32, 2), _F32, g)
        for B in (1, 7, 64):
            stp = _rn(d, (B + 2, 128, 1024), _F32, g)
            stp[:, :, 512:] *= 2.0
            s2d, ar_b = stp.view(-1, 1024), (_ar(B, d) + 1)[:, None]
            sbt, hbt = ar_b.expand(B, 4).contiguous(), ar_b.expand(B, 8).contiguous()
            rpl, rel = [], []
            for b in range(B):
                m3 = b % 3
                p0 = b * 128 + 127 if m3 == 0 else (256 + b * 7 if m3 == 1 else 0)
                rpl.append(p0)
                rel.append(p0 + (2 if m3 == 0 else int(m3 == 1)))
            rp, re = _t32(rpl, d), _t32(rel, d)
            ht, hc = _z(d, (B + 2, 128, 512)), _z(d, (B + 2, 128, 512))
            _h_cw(rp, re, cw, fr8, s2d, sbt, ht.view(-1, 512), hbt, B, False)
            ok(_h_cw(rp, re, cw, fr8, s2d, sbt, hc.view(-1, 512), hbt, B, True))
            self.assertLessEqual(_ulp(hc, ht), 2)
        s2c = _rn(d, (10 * 128, 1024), _F32, g)
        btc = (_ar(8, d) + 1)[:, None].expand(8, 4).contiguous()
        hcg, htr = _z(d, (10, 128, 512)), _z(d, (10, 128, 512))
        rpc, rec, h2c = _f(d, (8,), 127), _f(d, (8,), 129), hcg.view(-1, 512)
        run_cw = lambda: ok(_h_cw(rpc, rec, cw, fr8, s2c, btc, h2c, btc, 8, True))
        _cg_replay(d, run_cw, lambda: (s2c.copy_(torch.randn_like(s2c)), hcg.zero_()))
        _h_cw(rpc, rec, cw, fr8, s2c, btc, htr.view(-1, 512), btc, 8, False)
        self.assertLessEqual(_ulp(hcg, htr), 2)

        # 3. kv_state_write odd shapes + CG
        sw_c = (
            (1, 1, 1, 1, 1, 0, 0),
            (3, 3, 1, 1, 0, 1, 0),
            (7, 5, 1, 0, 1, 0, 0),
            (13, 4, 0, 1, 1, 0, 1),
            (33, 7, 0, 0, 0, 0, 0),
        )
        for T, B, wd, hc, wf32, cf32, strd in sw_c:
            kr = _rn(d, (T, 512), _BF, g)
            kw = _rn(d, (512,), _F32 if wf32 else _BF, g)
            cr = _rn(d, (T, 1024), _F32 if cf32 else _BF, g)
            pos = _t32([-1 if i % 7 == 6 else (i * 19 + 5) % 2047 for i in range(T)], d)
            doc, rse = _ar(T, d) % B, _t32([(i + 1) * 40 for i in range(B)], d)
            sbt = (_ar(B * 2, d) + 1).view(B, 2)
            stbt = sbt.clone()
            sbt[0, 0] = 0
            inp = (kr, kw, cr, ape, pos, doc, rse, fr)
            es_ = bool((not wd) and hc)
            ko = dict(strided=bool(strd), wd=bool(wd), es=es_, hc=bool(hc))
            self._check_h_sw(inp, sbt, stbt, **ko)
        for Tc, Bc in ((8, 8), (17, 7)):
            kr, kw = _rn(d, (Tc, 512), _BF, g), _rn(d, (512,), _BF, g)
            cr = _rn(d, (Tc, 1024), _BF, g)
            pos, doc, rse = _ar(Tc, d) + 3, _ar(Tc, d) % Bc, _f(d, (Bc,), 100)
            bt = (_ar(Bc, d) + 1).view(Bc, 1)
            swt, kvt = _z(d, ((Bc + 2) * 136, 512)), _e(d, (Tc, 512))
            stt = _z(d, ((Bc + 2) * 130, 1024), _F32)
            swc, stc = torch.zeros_like(swt), torch.zeros_like(stt)
            kvc = torch.empty_like(kvt)
            inp = (kr, kw, cr, ape, pos, doc, rse, fr)
            run_sw = lambda: ok(_h_sw(inp, (kvc, stc, swc, bt, stc, bt), True))
            mut_sw = lambda: [t.copy_(torch.randn_like(t)) for t in (kr, cr)]
            _cg_replay(d, run_sw, mut_sw)
            _h_sw(inp, (kvt, stt, swt, bt, stt, bt), False)
            _clos(kvc, kvt, 1e-2)
            _clos(swc, swt, 1e-2)
            _clos(stc, stt)

        # 4. kv_gather ragged/odd + CG + 2D padded-stride/3D production shapes
        p7 = [127, 128, 300, 1025, 0, 2049, 4097]
        p13 = [i * 256 + 64 for i in range(13)]
        q7, q13 = [1, 3, 2, 1, 5, 0, 4], [1 + i % 5 for i in range(13)]
        g_cases = (
            (1, [0], [1], True, True),
            (3, [0, 50, 513], [1, 0, 7], True, True),
            (7, p7, q7, True, False),
            (13, p13, q13, False, True),
        )
        for B, pf, ql, hc, fx in g_cases:
            rp, rlq = _t32(pf, d), _t32(ql, d)
            rse = rp + rlq
            rse[rlq == 0] = 0
            rsq = torch.cumsum(F.pad(rlq[:-1], (1, 0)), 0, dtype=_I32)
            T = max(int(rlq.sum()), 1)
            hs = 140 + max(int(rse.max()) // 128, 1) + 2
            mr = max(hs, 8)
            if fx:
                tb, bb, tr = _e(d, (0,), _I32), _e(d, (0,), _I32), B * hs
            else:
                tbl_l, bbl_l, cur = [], [], 0
                for p, lq, se_ in zip(pf, ql, rse.tolist()):
                    tbl_l.append(cur)
                    cur += min(p, 127) + lq
                    bbl_l.append(cur)
                    cur += (se_ // 128) if hc else 0
                tb, bb, tr = _t32(tbl_l, d), _t32(bbl_l, d), max(cur, 1)
            mb = max(int(rse.max()), 1) // 256 + 2
            sw2 = _rn(d, ((B * mb + 2) * 136, 512), _BF, g)
            hc2 = _rn(d, ((B * mb + 2) * 2, 512), _BF, g)
            sbt = (_ar(B * mb, d) + 1).view(B, mb)
            hbt = sbt.clone()
            sbt[-1, 0], hbt[0, -1] = 0, 0
            kvs, t_r = _rn(d, (T, 640), _BF, g)[:, :512], _f(d, (tr, 512), 7.0, _BF)
            t_a, rpc = t_r.clone(), 4 if B * mr > 8192 else 1
            mt, dm = (rsq, rlq, rp, rse, tb, bb), (B, mr, 140, hs)
            gk = dict(fx=fx, hc=hc, rpc=rpc)
            _h_gath(mt, (kvs, sw2, sbt, hc2, hbt, t_r), dm, False, **gk)
            ok(_h_gath(mt, (kvs, sw2, sbt, hc2, hbt, t_a), dm, True, **gk))
            _clos(t_a, t_r)
        Bc, mr, mb = 13, 640, 260
        sw2 = _rn(d, ((Bc * 4 + 4) * 136, 512), _BF, g)
        hc2 = _rn(d, ((Bc * 4 + 4) * 2, 512), _BF, g)
        bt = (_ar(Bc * mb, d) % (Bc * 4) + 1).view(Bc, mb)
        rp, rlq, rsq = _f(d, (Bc,), 65535), _f(d, (Bc,), 1), _ar(Bc, d)
        kvs, dum = _rn(d, (Bc, 512), _BF, g), _e(d, (0,), _I32)
        tc, tt = _z(d, (Bc * mr, 512)), _z(d, (Bc * mr, 512))
        mt, dm = (rsq, rlq, rp, rp + 1, dum, dum), (Bc, mr, 140, mr)
        bc_ = (kvs, sw2, bt, hc2, bt, tc)
        run_g = lambda: ok(_h_gath(mt, bc_, dm, True, fx=True, rpc=4))
        _cg_replay(d, run_g, lambda: kvs.copy_(torch.randn_like(kvs)))
        _h_gath(mt, (kvs, sw2, bt, hc2, bt, tt), dm, False, fx=True, rpc=4)
        _clos(tc, tt)

        # 5. Production 2D padded-stride + 3D output + H strided packed view
        Tp, Bp, sws, sts, hcs = 17, 3, 136 * 512 + 32, 130 * 1024 + 16, 2 * 512 + 32
        p1 = [0, 127, 128, 255, 256, 511, 512, 1, 2]
        p2 = [130, 260, 400, 500, 600, 700, 800, 900]
        pos = _t32(p1 + p2, d)
        doc, rse = _t32([0] * 7 + [1] * 4 + [2] * 6, d), _t32([513, 300, 901], d)
        bt = (_ar(Bp * 4, d) + 1).view(Bp, 4)
        k1, k2 = _rn(d, (Tp, 512), _BF, g), _rn(d, (512,), _BF, g)
        inp = (k1, k2, _rn(d, (Tp, 1024), _BF, g), ape, pos, doc, rse, fr)
        po = dict(nb=Bp * 4 + 2, sw_s=sws, st_s=sts, wd=True, es=True, hc=True)
        krr, swar = self._check_h_sw(inp, bt, bt, **po)
        hcap = _rn(d, (Bp * 4 + 2, hcs), _BF, g)
        rp, rlq, rsq = _t32([130, 0, 512], d), _t32([7, 4, 6], d), _t32([0, 7, 11], d)
        tr3 = _f(d, (Bp * 160, 1, 512), 3.0, _BF)
        ta3 = tr3.clone()
        mt3, dm3 = (rsq, rlq, rp, rp + rlq, dum, dum), (Bp, 160, 140, 160)
        go3 = dict(sw_s=sws, hc_s=hcs, fx=True)
        _h_gath(mt3, (krr, swar, bt, hcap, bt, tr3), dm3, False, **go3)
        ok(_h_gath(mt3, (krr, swar, bt, hcap, bt, ta3), dm3, True, **go3))
        ok(_eq(ta3, tr3))

        Th = 260
        kvh, cmph = _rn(d, (Th, 512), _BF, g), _rn(d, (Th, 1024), _BF, g)
        ones = torch.ones((512,), dtype=_BF, device=d)
        hck, hcs_t = _e(d, (Th, 512)), _e(d, (Th, 1024), _F32)
        hpk, bth = _e(d, (Th, 2560)), _t32([[1, 2]], d)
        posh, doch = _ar(Th, d), _z(d, (Th,), _I32)
        inph = (kvh, ones, cmph, ape, posh, doch, _z(d, (2, 2), _I32), fr)
        sw0, st0 = _z(d, (3, 130 * 512)), _z(d, (3, 130 * 1024), _F32)
        pairs = ((hck, hcs_t), (hpk[:, :512], hpk.view(_F32)[:, 256:]))
        so_k = dict(sw_eb=130, wd=False, es=True, hc=True)
        for ko, so in pairs:
            _h_sw(inph, (ko, so, sw0, bth, st0, bth), False, **so_k)
        z1, l1, ho = _z(d, (1,), _I32), _t32([Th], d), []
        for ksh, ssh in pairs:
            hp_, spw = _z(d, (3, 2 * 512)), _z(d, (3, 130 * 512))
            stp, tbl = _z(d, (3, 130 * 1024), _F32), _z(d, (Th + 2, 1, 512))
            _h_cc(z1, z1, l1, ssh, ones, fr, stp, bth, hp_, bth, 1, 2)
            gm = (z1, l1, z1, l1, z1, l1)
            gb_ = (ksh, spw, bth, hp_, bth, tbl)
            _h_gath(gm, gb_, (1, Th + 2, 128, 0), False, sw_eb=130, fx=False)
            ra = [posh, doch, l1, ksh, ssh, spw, bth, stp, bth, Th]
            ra += [ksh.stride(0), ssh.stride(0), 2, 2, 256, 130, 130 * 512]
            ra += [2, 2, 256, 130, 130 * 1024]
            rk = dict(PERSIST_STATE_RING_SURVIVORS=False, HAS_COMP=True, num_warps=4)
            hkv._ernie_h_attn_ring_persist_kernel[(Th,)](*ra, **rk)
            ho.append((hp_, spw, stp, tbl))
        for ta_, tb_ in zip(ho[0], ho[1]):
            ok(_eq(ta_, tb_))

        # 6. Negative validation + wrapper dispatch
        Tn, Bn = 8, 2
        kr, cr = _z(d, (Tn, 512)), _z(d, (Tn, 1024))
        frn = torch.ones((128, 64), device=d)
        pn, dn, rsen = _ar(Tn, d), _ar(Tn, d) % Bn, _f(d, (Bn,), 64)
        sbt, stbt = _f(d, (Bn, 2), 1), _f(d, (Bn, 2), 1)
        ko, so = _e(d, (Tn, 512)), _e(d, (Tn, 1024), _F32)
        swf, stf = _z(d, (4 * 136, 512)), _z(d, (4 * 130, 1024), _F32)
        sw3, sw4 = _z(d, (4, 135, 512)), _z(d, (2, 2, 136, 512))
        inpn = (kr, ones, cr, ape, pn, dn, rsen, frn)
        neg_sw = (
            (swf, sbt, stbt, 138 * 512),
            (sw3, sbt, stbt, 135 * 512),
            (sw4, sbt, stbt, 136 * 512),
            (swf, sbt[:1], stbt, 136 * 512),
            (swf, sbt, stbt[:1], 136 * 512),
        )
        nk = dict(wd=True, es=True, hc=True)
        for sp, sb, stb, st_ in neg_sw:
            bf_ = (ko, so, sp, sb, stf, stb)
            self.assertFalse(_h_sw(inpn, bf_, True, sw_s=st_, **nk))
        hcf, rp, rlq = _z(d, (8, 512)), _z(d, (Bn,), _I32), _f(d, (Bn,), 1)
        rsq, tbl = _ar(Bn, d), _z(d, (Bn * 160, 512))
        mtn, dmn = (rsq, rlq, rp, rsen, dum, dum), (Bn, 160, 140, 160)
        for sp, st_ in ((swf, 138 * 512), (sw3, 135 * 512), (sw4, 136 * 512)):
            bf_ = (ko[:Bn], sp, sbt, hcf, sbt, tbl)
            self.assertFalse(_h_gath(mtn, bf_, dmn, True, sw_s=st_, fx=True))
        cpp_c, tri_c = [], []

        class _FG:
            def __getitem__(self, gr):
                return lambda *a, **k: tri_c.append((gr, k))

        cb_ = lambda *a: (cpp_c.append(a), True)[1]
        p_cpp = patch.object(hkv, "_CPP_H_KV_STATE_WRITE", side_effect=cb_)
        p_tri = patch.object(hkv, "_ernie_h_attn_kv_state_write_kernel", _FG())
        with p_cpp, p_tri:
            base = [kr, ones, cr, ape, pn, dn, rsen, frn, ko, so, swf, sbt, stf, stbt]
            base += [Tn, 128, 2, 256, 136, 136 * 512, 2, 256, 130, 130 * 1024, 1e-6]
            kw1 = dict(write_pools_direct=False, emit_state_out=True, has_comp=True)
            kw2 = dict(write_pools_direct=True, emit_state_out=False, has_comp=True)
            hkv._ernie_h_kv_state_write(*base, **kw1)
            self.assertEqual((len(cpp_c), len(tri_c)), (1, 0))
            hkv._ernie_h_kv_state_write(*base, **kw2)
            self.assertEqual((len(cpp_c), len(tri_c)), (1, 1))


if __name__ == "__main__":
    unittest.main()
