"""Hy4-flash FlashMLA decode/prefill, Split-KV, Head128 folding, FP8/NVFP4, and CP tests."""

import contextlib
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import rtp_llm.models_py.modules.hy4flash.flash_mla_decode as fmd
import rtp_llm.models_py.modules.hy4flash.indexer as hy4_idx_mod
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash import nvfp4_kv_kernels, paged_kernels
from rtp_llm.models_py.modules.hy4flash import swa_folded_mla as sfm
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.paged import (
    CpPrefillPlan,
    PagedHy4Cache,
    _CpSeg,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as H

_CUDA = torch.cuda.is_available()
_BF, _I32, _I64, _U8 = torch.bfloat16, torch.int32, torch.long, torch.uint8
_ac, _eq, _cg = torch.testing.assert_close, torch.equal, H.capture_cuda_graph
_bpc, _bpa = H.build_paged_test_cache, H.build_paged_test_attention_inputs
_ka, _mls = H.make_kernel_args, H.make_mla_layer_setup
Hy4CompressedIndexer = hy4_idx_mod.Hy4CompressedIndexer
Hy4TokenIndexer = hy4_idx_mod.Hy4TokenIndexer
TOL, _RTOL, _SC = dict(rtol=1e-2, atol=1e-2), dict(rtol=2e-2, atol=2e-2), 256.0**-0.5
_i32 = lambda x, d="cuda": torch.tensor(x, dtype=_I32, device=d)
_i64 = lambda x, d="cuda": torch.tensor(x, dtype=_I64, device=d)
_rbf = lambda shp, sc=0.15, d="cuda": (torch.randn(shp, device=d) * sc).to(_BF)
_grp = lambda kv, l, t: [g for g in kv.get_layer_cache_groups(l) if g.tag == t][0]


def _cs0(s, d="cuda"):
    return torch.ones(1, s, 64, device=d), torch.zeros(1, s, 64, device=d)


def _cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), 0))


def _t3(st, s, d="cuda"):
    return (st[:, None] + torch.arange(s, device=d))[None].expand(3, -1, -1)


def _epos(e, s, d="cuda"):
    return (e[:, None] - s + torch.arange(s, device=d)).clamp_min(0).contiguous()


def _rp(hi, n, srt=False):
    x = torch.randperm(hi, device="cuda", dtype=_I32)[:n]
    return torch.sort(x).values if srt else x


def _deq8(q8, s32):
    su = s32.contiguous().view(_U8)[:, : (q8.shape[-1] // 128)]
    sf = (su.to(_I32) << 23).view(torch.float32)
    return (q8.float().view(q8.shape[0], -1, 128) * sf.unsqueeze(-1)).view_as(q8)


def _pos3(st, ln, b, dev="cuda"):
    ar = torch.arange(st, st + ln, dtype=_I64, device=dev)
    return ar.view(1, 1, ln).expand(3, b, ln).clone()


def _sh(h, w=0.04, sk=0.25, d="cuda"):
    return (
        _rbf((h, 192, 512), w, d),
        _rbf((h, 256, 512), w, d),
        torch.randn(h, device=d) * sk,
    )


def _tkar(n, b, s, d="cuda"):
    return (
        torch.arange(n, dtype=_I32, device=d).view(1, 1, n).expand(b, s, n).contiguous()
    )


def _pctx(kv, nb, seq, b=1):
    return (
        kv,
        torch.arange(nb, dtype=_I32, device="cuda").view(b, nb // b).contiguous(),
        seq,
        nb,
    )


def _fcp(m, h, p, c, cs, sc=None, sh=None):
    kw = dict(cos=cs[0], sin=cs[1], shared_topk_indices=sh, step_index_cache=sc)
    return m._forward_cp_impl(h, p, c, **kw)


def _spy_al(fn, seen, dft=0):
    def _w(*a, **kw):
        k = "consecutive_group_align"
        seen.append(int(kw[k] if k in kw else dft))
        return fn(*a, **kw)

    return _w


def _ops(
    b, s, h, d="cuda", *, nope=192, v=256, q=0.15, w=0.05, g=0.25, sk=0.25, sh=None
):
    if sh is None:
        kc, vc = _rbf((h, nope, 512), w, d), _rbf((h, v, 512), w, d)
        snk = torch.randn(h, device=d) * sk
    else:
        kc, vc, snk = sh
    o = SimpleNamespace(
        q_nope=_rbf((b, s, h, nope), q, d), q_pe=_rbf((b, s, h, 64), q, d)
    )
    o.kc, o.vc, o.gate, o.sink = kc, vc, _rbf((b, s, h, v), g, d), snk
    return o


def _sl(o, sb=None, ss=None):
    b, s = (slice(None) if sb is None else sb), (slice(None) if ss is None else ss)
    r = SimpleNamespace(q_nope=o.q_nope[b, s], q_pe=o.q_pe[b, s], kc=o.kc, vc=o.vc)
    r.gate, r.sink = o.gate[b, s], o.sink
    return r


def _okw(o, ctx=None):
    d = dict(q_nope=o.q_nope, q_pe=o.q_pe, kc=o.kc, vc=o.vc, gate=o.gate, sink=o.sink)
    if ctx is not None:
        kv, tbl, seq, nb = ctx
        d.update(kv_3d=kv, table=tbl, seq=seq, stride_slots=seq, n_blocks=nb)
    return d


def _dw(o, ctx, ends, ql, win=None, mw=None, cs=None, al=None, qp=None, sic=None, **kw):
    d = _okw(o, ctx)
    mw = ctx[1].shape[1] * ctx[2] if mw is None else mw
    sc = kw.pop("sc", _SC)
    rf8 = kw.pop("rf8", False)
    d.update(ends=ends, q_len=ql, window=win, max_width=mw, scale=sc)
    d["step_index_cache"] = sic
    for k, v in (
        ("q_pe_cos_sin", cs),
        ("q_positions", qp),
        ("consecutive_group_align", al),
    ):
        if v is not None:
            d[k] = v
    if rf8:
        d["return_fp8_ue8m0"] = True
    return fmd.direct_paged_window_flash_mla(**d)


def _g2(o, ctx, ends, ql, win, mw, cs, al=2, qp=None, sic=None, fp8=False):
    d = _okw(o, ctx)
    d.update(ends=ends, q_len=ql, window=win, max_width=mw, scale=_SC)
    d.update(step_index_cache=sic, q_pe_cos_sin=cs, q_positions=qp)
    return sfm.dispatch_direct_paged_window(
        **d, consecutive_group_align=al, force_fp8_prefill=fp8
    )


def _dk(o, ctx, kvl, tk, wl, cs=None, tl=None, sic=None, **kw):
    d = _okw(o, ctx)
    d.update(kv_lens=kvl, topk_indices=tk, scale=_SC, width_limit=wl)
    d["step_index_cache"] = sic
    for k, v in (
        ("q_pe_cos_sin", cs),
        ("topk_length", tl),
        ("pre_phys_indices", kw.pop("pre", None)),
        ("tok_is_real", kw.pop("tr", None)),
    ):
        if v is not None:
            d[k] = v
    if kw.pop("rf8", False):
        d["return_fp8_ue8m0"] = True
    return fmd.direct_paged_topk_flash_mla(**d)


def _df(o, ctx, ends, ql, hist, mv=None, cs=None, sc=_SC, sic=None):
    d = _okw(o, ctx)
    mv = ctx[1].shape[1] * ctx[2] if mv is None else mv
    d.update(ends=ends, q_len=ql, history_indices=hist, dfly_window=0, max_visible=mv)
    d.update(scale=sc, step_index_cache=sic)
    if cs is not None:
        d["q_pe_cos_sin"] = cs
    return fmd.direct_dfly_reuse_paged_flash_mla(**d)


def _fmd_ov(o, kv, kvl, ql, idx, tl, cs, rf8=False):
    b, d = o.q_nope.shape[0], _okw(o)
    d["latent_full"] = kv[:1, 0, :512].expand(b, 1, 512)
    d["rope_full"] = kv[:1, 0, 512:].expand(b, 1, 64)
    d.update(kv_lens=kvl, q_len=ql, window=None, scale=_SC, indices_override=(idx, tl))
    d.update(kv_override=kv, q_pe_cos_sin=cs, return_fp8_ue8m0=rf8)
    return fmd._flash_mla_decode(**d)


def _fill_kv(kv, sc=0.2, nl=1):
    for l in range(nl):
        for g in kv.get_layer_cache_groups(l):
            x = (torch.randn_like(g.kv_cache_base.float()) * sc).to(_BF)
            g.kv_cache_base.copy_(x)


def _cg_eq(fn, mut, wm=1):
    g, out = _cg(fn, warmup_fn=lambda: [fn() for _ in range(wm)])
    mut()
    g.replay()
    torch.cuda.synchronize()
    exp = fn()
    if type(out) is tuple:
        for a, b in zip(out, exp):
            assert _eq(a, b)
    else:
        _ac(out, exp, rtol=0, atol=0)
    g.reset()
    return out


def _mk_mod(idx, args=None, dev="cpu", fl=True, ssc=1.0, seed=0, idxr=False):
    args, lid = args or _ka(), 1 if idx else 0
    lw = H.make_attn_weights(args, lid, device=dev, seed=seed, sink_scale=ssc)
    ix = None
    if idx and idxr:
        lw.update(H.make_indexer_weights(args, device=dev, seed=seed))
        ix = Hy4CompressedIndexer(args, lw, Hy4Rope(args))
    mod = Hy4GatedMla(args, lw, lid, Hy4Rope(args), indexer=ix)
    mod.use_flash_mla_decode = fl
    return mod


def _hist(args, lens, dev, seed=3):
    torch.manual_seed(seed)
    shp = (len(lens), max(int(n) for n in lens), args.kv_lora_rank + args.qk_rope)
    return _rbf(shp, 0.5, dev)


def _exact_w(args, lid=0, dev="cuda"):
    base = H.make_attn_weights(args, lid, device=dev)
    h, qk = args.heads_for(lid), args.qk_nope + args.qk_rope
    qb = base[args.q_b_key(lid)].clone()
    qb.view(h, qk, -1)[:, args.qk_nope :, :] = 0
    base[args.q_b_key(lid)] = qb
    kva = base[Hy4W.hy4_kv_a_w].clone()
    kva[args.kv_lora_rank :, :] = 0
    base[Hy4W.hy4_kv_a_w] = kva
    kc = torch.zeros(h, args.qk_nope, args.kv_lora_rank, dtype=_BF, device=dev)
    vc = torch.zeros(h, args.v_head, args.kv_lora_rank, dtype=_BF, device=dev)
    kc[:, 0, 0] = 1
    for vi in range(args.v_head):
        vc[:, vi, vi] = 1
    base[Hy4W.hy4_kv_kc], base[Hy4W.hy4_kv_vc] = kc, vc
    base[Hy4W.hy4_attn_sink] = torch.full((h,), float("-inf"), device=dev)
    return base


class _FakeCache:
    cp_plan = K_max = None
    supports_direct_paged = supports_split_kv = supports_paged_indexer = False

    def __init__(self, args, hist, starts, ql=1, idx=False, sv=False, hide_k=False):
        self.args, self.q_len, self.idx, self.sv = args, int(ql), idx, sv
        self.write_starts, self.read = _i64(starts, hist.device), None
        tail = _rbf((hist.shape[0], self.q_len, hist.shape[2]), 0.5, hist.device)
        self.total = torch.cat([hist, tail], 1)
        if idx:
            g = torch.Generator().manual_seed(2026)
            shp = (hist.shape[0], self.total.shape[1], args.indexer_head_dim)
            tk = torch.randn(shp, generator=g) * 0.5
            self.token_total = tk.to(device=hist.device, dtype=hist.dtype)
            self.ends = self.write_starts + self.q_len
            self.k_max = int(self.ends.max())
            self.K_max = None if hide_k else self.k_max
        else:
            self.window, self.widths = int(args.sliding_window), None

    def update(self, lid, kl, kr):
        rows = torch.cat([kl, kr], -1)
        for bi in range(self.write_starts.shape[0]):
            st = int(self.write_starts[bi])
            self.total[bi, st : st + rows.shape[1]] = rows[bi]
        r = self.args.kv_lora_rank
        if self.idx:
            self.read = self.total[:, : self.k_max]
            return self.read[..., :r], self.read[..., r:]
        r_st = (self.write_starts - max(self.window - 1, 0)).clamp_min(0)
        self.widths = self.write_starts + rows.shape[1] - r_st
        w = int(self.widths.max())
        sl = r_st[:, None] + torch.arange(w, device=self.total.device)[None]
        ex = sl.unsqueeze(-1).expand(-1, -1, self.total.shape[-1])
        self.read = self.total.gather(1, ex)
        lat, rp = self.read[..., :r], self.read[..., r:]
        return (lat.contiguous(), rp.contiguous()) if self.sv else (lat, rp)

    def update_indexer(self, lid, tks):
        for bi in range(self.write_starts.shape[0]):
            st = int(self.write_starts[bi])
            self.token_total[bi, st : st + tks.shape[1]] = tks[bi]
        return self.token_total[:, : self.k_max]

    def kv_lens(self, lid):
        return self.ends if self.idx else self.widths

    @property
    def indexer_position_ids(self):
        ar = torch.arange(self.k_max, device=self.total.device)
        return ar[None].expand(self.total.shape[0], -1)


def _proj_ref(mod, hid):
    b, s, _ = hid.shape
    qr = hy4_rmsnorm(F.linear(hid, mod.q_a), mod.q_a_ln, mod.eps)
    q = F.linear(qr, mod.q_b).view(b, s, mod.heads, -1)
    gt = F.linear(hid, mod.gate_w).view(b, s, mod.heads, mod.v)
    lat, rp = F.linear(hid, mod.kv_a).split([mod.kv_lora, mod.rope_dim], -1)
    return q, gt, hy4_rmsnorm(lat, mod.kv_a_ln, mod.eps), rp, qr


def _ref_native(calls):
    def native(q, kv, idx, sc, d_v=512, attn_sink=None, topk_length=None):
        assert idx.dtype == _I32 and idx.shape[-1] % 64 == 0
        assert ((idx == -1) | ((idx >= 0) & (idx < kv.shape[0]))).all()
        if topk_length is not None:
            assert ((topk_length >= 1) & (topk_length <= idx.shape[-1])).all()
            fl = idx[:, 0, :]
            ar = torch.arange(fl.shape[-1], device=fl.device)[None]
            assert (fl[ar >= topk_length[:, None]] == -1).all()
        ns = SimpleNamespace(q=q, kv=kv, indices=idx, sm_scale=sc, d_v=d_v)
        ns.attn_sink, ns.topk_length = attn_sink, topk_length
        calls.append(ns)
        sq, hq, dqk = q.shape
        assert dqk == 576 and d_v == 512
        out = torch.zeros(sq, hq, d_v, dtype=_BF, device=q.device)
        for i in range(sq):
            lv = idx.shape[-1] if topk_length is None else int(topk_length[i])
            ks = kv[idx[i, 0, :lv].long(), 0].float()
            for h in range(hq):
                s_ = (q[i, h].float() @ ks.T) * sc
                dn = torch.logaddexp(torch.logsumexp(s_, -1), attn_sink[h])
                out[i, h] = (torch.exp(s_ - dn) @ ks[:, :d_v]).to(_BF)
        return out, torch.zeros(sq, hq), torch.zeros(sq, hq)

    return native


@contextlib.contextmanager
def _patch_sys(mp):
    sent = object()
    sv = {k: (sys.modules[k] if k in sys.modules else sent) for k in mp}
    sys.modules.update(mp)
    try:
        yield
    finally:
        for k, orig in sv.items():
            if orig is sent:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


@contextlib.contextmanager
def _mock_native(calls):
    mm = SimpleNamespace(flash_mla_sparse_fwd=_ref_native(calls))
    p = _patch_sys({"flash_mla_legacy": mm, "flash_mla": mm})
    with p, patch.dict(fmd._NATIVE_CACHE, clear=True):
        yield


def _unsplit_ref(nsp, o, kv, idx, tlen, cs, sn, sc, *, fp8_fn=None):
    b, s, h, _ = o.q_nope.shape
    t, qh = b * s, ((h + 63) // 64) * 64
    qr = torch.zeros((t, qh, 576), dtype=_BF, device=o.q_nope.device)
    qn = o.q_nope.view(t, h, 192).transpose(0, 1)
    qr[:, :h, :512] = torch.bmm(qn, o.kc).transpose(0, 1)
    qp = apply_hy4_rope(o.q_pe, o.q_pe, cs, sn)[0] if cs is not None else o.q_pe
    qr[:, :h, 512:] = qp.view(t, h, 64)
    sk = F.pad(o.sink, (0, qh - h), value=float("inf")) if qh != h else o.sink
    op, _, _ = nsp(qr, kv, idx, sc, d_v=512, attn_sink=sk, topk_length=tlen)
    ahv = torch.bmm(op[:, :h, :].transpose(0, 1), o.vc.transpose(1, 2))
    vd = int(o.vc.shape[1])
    sig = torch.sigmoid(o.gate.float()).to(_BF).reshape(t, h, vd)
    bf = (ahv.transpose(0, 1).reshape(t, h, vd) * sig).reshape(b, s, h * vd)
    if fp8_fn is None:
        return bf
    return bf, fp8_fn(ahv, o.gate.reshape(b, s, h * vd), b, s, allow_large_t=True)


def _need_real(tc):
    if torch.cuda.get_device_capability()[0] != 10:
        tc.skipTest("FlashMLA sparse fwd: SM100-family CI lane")
    try:
        from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

        get_legacy_flash_mla()
    except ImportError:
        tc.skipTest("flash-mla wheel not importable")


_D = json.loads(
    '{"tok":{"n_layers":2,"dim":256,"q_lora_rank":128,"kv_lora_rank":512,"qk_nope":192,'
    '"qk_rope":64,"v_head":256,"heads":4,"swa_heads":4,"layer_types":'
    '["indexed_attention","indexed_attention"],"indexer_types":["full","shared"],'
    '"mlp_layer_types":["dense","dense"],"indexer_heads":32,"indexer_head_dim":128,'
    '"index_topk":2048,"use_compressed_indexer":false,"sandwich_norm":false,'
    '"sliding_window":0,"engram_layer_ids":[]},"cpb":{"dim":128,"n_layers":3,'
    '"q_lora_rank":128,"kv_lora_rank":512,"qk_nope":192,"qk_rope":64,"v_head":256,'
    '"heads":32,"swa_heads":64,"sliding_window":256,"indexer_heads":16,'
    '"indexer_head_dim":128,"indexer_compress_ratio":4,"indexer_group_topk":512,'
    '"index_topk":2048,"use_compressed_indexer":true,"layer_types":["sliding_attention",'
    '"indexed_attention","indexed_attention"],"indexer_types":["full","full","shared"],'
    '"mlp_layer_types":["dense","dense","dense"]},"ikw":{"heads":32,"swa_heads":64,'
    '"layer_type":"indexed_attention","with_indexer":true,"indexer_heads":16,'
    '"indexer_group_topk":64,"index_topk":256,"num_blocks":24,"tpb":64},"skw":{'
    '"heads":32,"swa_heads":64,"layer_type":"sliding_attention","num_blocks":1,"tpb":64},'
    '"ekw":{"heads":32,"swa_heads":64,"dim":64,"q_lora_rank":96,"sliding_window":128,'
    '"layer_type":"sliding_attention","num_blocks":16,"tpb":64},"ag":{"dim":64,'
    '"swa_heads":64,"q_lora_rank":96,"v_head":256,"sliding_window":512,'
    '"layer_types":["sliding_attention","indexed_attention"]},"sa":{"n_layers":1,'
    '"dim":64,"swa_heads":64,"q_lora_rank":96,"v_head":256,"sliding_window":512,'
    '"layer_types":["sliding_attention"]},"bu":{"q_resid":null,"pre_idx_q":null,'
    '"pre_idx_hw":null,"q_pe_deferred":false,"direct_paged":true,"is_tok_idx":false,'
    '"can_flash_indexed":false,"kv_stride_slots":64,"sink_pad":null,'
    '"use_o_fp8_ue8m0":false,"idx_ratio":4,"shared_topk_indices":null,'
    '"next_shared":null},"rc":[[[700,64,5],false,1,1.0,0,null,false],[[512,511],false,'
    "1,1.0,0,null,false],[[3],false,1,1.0,1,null,false],[[700,64,5],false,1,8.0,0,null,"
    "false],[[700,64,5],false,2,1.0,0,null,false],[[2000,130,7],true,1,1.0,0,null,"
    "false],[[3],true,1,1.0,1,null,false],[[2000,130,7],true,1,8.0,0,null,false],"
    '[[2000,130,7],true,2,1.0,0,null,false],[[60,40],true,1,1.0,0,16,true]],"sp":['
    "[6,65600,true,24],[24,65600,true,6],[48,65600,true,3],[192,65600,true,3],"
    "[1,2048,false,8],[12,2048,false,8],[24,2048,false,4],[48,2048,false,2],"
    "[96,2048,false,1],[192,2048,false,2],[6,512,false,4],[24,512,false,1],"
    "[6,128,false,1],[24,2048,true,6],[48,2048,true,3],[96,2048,true,1],"
    '[192,2048,true,2]],"spc":[[5,2048,[2048,300,17,1],4],[32,2112,[2112,512,17,1],3],'
    "[32,2048,[2048,300,17,1],8],[64,512,[512,130,5,1],4],[32,4608,[4500,700,17,1],24]],"
    '"fsp":[[6,512,4,512],[24,512,3,576],[48,512,1,512],[6,2048,8,2048],[24,2048,6,2304],'
    "[48,2048,3,2112],[96,2048,1,2048],[192,2048,2,2048],[6,2054,12,2304],"
    '[24,2054,6,2304],[48,2054,3,2112],[96,2054,1,2112],[192,2054,3,2112]],"fsc":['
    "[2,65530,32],[6,65530,12],[10,65530,7],[16,65530,4],[20,65530,3],[32,65530,2],"
    '[48,65530,1],[2,1024,4],[2,250,1]],"segs":{"uni":[[[0,96,2048,96,2144]],'
    '[[96,192,2200,96,2296]],[[192,288,2500,96,2596]]],"het":[[[0,48,2100,48,2148],'
    '[64,96,2148,32,2180]],[[96,160,0,64,64]],[],[[170,266,2400,96,2496]]],"skw":['
    "[[0,256,2100,256,2356]],[[256,264,2200,8,2208]],[[264,272,16,8,24]],"
    '[[272,280,2300,8,2308]]],"un":[[[0,65,0,65,65],[65,95,2100,30,2130]],'
    '[[95,225,128,130,258]],[[225,242,0,17,17]],[[242,245,512,3,515]]],"zc":['
    '[[0,68,0,68,68]],[[68,132,2048,64,2112]],[[132,260,2300,128,2428]]],"zz":['
    '[[0,64,2176,64,2240],[64,128,2240,64,2304]]]},"regs":[["idx",[2176],"zz",128,'
    '0.03,[],[]],["swa",[2048,2200,2500],"uni",288,0.02,[],[["any",["phys_win_ragged",'
    '"swa_fold_g2"]]]],["swa",[2100,0,128,2400],"het",280,0.02,[[48,64],[160,170]],[]],'
    '["idx",[2100,0,128,2400],"het",280,0.03,[[266,280]],[]],["idx",[2100,2200,16,2300],'
    '"skw",280,0.03,[],[]],["s32",[2100,128,0,512],"un",248,0.02,[[245,248]],'
    '[["has","phys_swa_fold"],["has","phys_win_ragged"]]],["s32",[0,2048,2300],"zc",'
    '260,0.02,[],[["has","phys_swa_fold"],["not","phys_win_ragged"]]],["swa",'
    '[0,2048,2300],"zc",260,0.02,[],[["not","phys_swa_fold"]]]]}'
)


@unittest.skipUnless(_CUDA, "requires CUDA")
class FlashContractTest(unittest.TestCase):
    def _arm(self, *, idx=False, ql=1, lens=None, sv=False, swa_h=64, ssc=1.0):
        lens = (2000, 130, 7) if (idx and lens is None) else (lens or (700, 64, 5))
        args = _ka(swa_heads=swa_h)
        mod, st = _mk_mod(idx, args, "cuda", True, ssc), [n - (ql - 1) for n in lens]
        hid = H._hidden(args, len(lens), ql, "cuda", seed=7)
        pos = _i64(st).view(-1, 1) + torch.arange(ql, device="cuda")
        hist = _hist(args, st, "cuda")
        c = _FakeCache(args, hist, st, ql, idx, sv)
        calls, kw = [], {"indexer_position_ids": c.indexer_position_ids} if idx else {}
        with _mock_native(calls), torch.no_grad():
            got = mod(hid, pos, c, **kw)
        self.assertEqual(len(calls), 1)
        return mod, args, hid, pos, hist, st, c, calls[0], got

    def _chk_kv(self, call, w, read, rlens):
        b = len(rlens)
        self.assertEqual((tuple(call.kv.shape), call.kv.dtype), ((b * w, 1, 576), _BF))
        _ac(call.kv.view(b, w, 576), read, rtol=0, atol=0)
        tk = call.indices.shape[-1]
        self.assertTrue(tk % 64 == 0 and tk >= w and call.indices.dtype == _I32)
        exp = torch.full((b, tk), -1, dtype=_I32, device="cuda")
        for bi, lv in enumerate(rlens):
            exp[bi, :lv] = torch.arange(lv, device="cuda", dtype=_I32) + bi * w
        _ac(call.indices, exp.view(b, 1, tk), rtol=0, atol=0)
        return tk

    def test_kernel_call_verify_split_and_bit_exact(self):
        for idx in (False, True):
            mod, args, hid, pos, hist, st, c, call, _ = self._arm(idx=idx)
            b, h, w = hid.shape[0], mod.heads, c.read.shape[1]
            lt = c.ends if idx else c.widths
            self.assertEqual((tuple(call.q.shape), call.q.dtype), ((b, 64, 576), _BF))
            if h < 64:
                self.assertEqual(call.q[:, h:].abs().max().item(), 0.0)
                self.assertTrue(torch.isposinf(call.attn_sink[h:]).all())
            q, _, _, _, _ = _proj_ref(mod, hid)
            lt_s = "indexed_attention" if idx else "sliding_attention"
            cs, sn = mod.rope.cos_sin(pos, lt_s)
            qp, qr = q.split([mod.nope, mod.rope_dim], -1)
            qrr, _ = apply_hy4_rope(qr, q.new_zeros(b, 1, 1, mod.rope_dim), cs, sn)
            qref = torch.einsum("bhn,hnl->bhl", qp.squeeze(1), mod.kc)
            _ac(call.q[:, :h, :512], qref, **TOL)
            _ac(call.q[:, :h, 512:], qrr.squeeze(1), rtol=0, atol=0)
            tk = self._chk_kv(call, w, c.read, lt.tolist())
            if idx:
                self.assertEqual(tk, ((w + 63) // 64) * 64)
            _ac(call.topk_length, lt.to(_I32), rtol=0, atol=0)
            _ac(call.attn_sink[:h], mod.sink, rtol=0, atol=0)
            self.assertEqual((call.sm_scale, call.d_v), (_SC, 512))
            self.assertNotEqual(call.sm_scale, 576**-0.5)

            m2, a2, h2, p2, hi2, s2, c2, cl2, g2 = self._arm(idx=idx, ql=2)
            w2, tk2 = c2.read.shape[1], cl2.indices.shape[-1]
            sh2 = (tuple(cl2.q.shape), tuple(cl2.indices.shape))
            self.assertEqual(sh2, ((b * 2, 64, 576), (b * 2, 1, tk2)))
            exp, el = torch.full((b * 2, tk2), -1, dtype=_I32, device="cuda"), []
            for bi, wb in enumerate((c2.ends if idx else c2.widths).tolist()):
                for s in range(2):
                    p = wb - 2 + s
                    lo = 0 if idx else max(0, p - (m2.window - 1))
                    cnt = p - lo + 1
                    ar = torch.arange(cnt, device="cuda", dtype=_I32)
                    exp[bi * 2 + s, :cnt] = ar + bi * w2 + lo
                    el.append(cnt)
            _ac(cl2.indices, exp.view(b * 2, 1, tk2), rtol=0, atol=0)
            _ac(cl2.topk_length, _i32(el), rtol=0, atol=0)
            m2.use_flash_mla_decode = False
            with torch.no_grad():
                _ac(g2, m2(h2, p2, _FakeCache(a2, hi2, s2, 2, idx)), **_RTOL)

            for ssc in (1.0, 8.0):
                ms, as_, hs, ps, his, sts, _, _, gs = self._arm(idx=idx, ssc=ssc)
                ms.use_flash_mla_decode = False
                crs = _FakeCache(as_, his.clone(), sts, 1, idx)
                kw = {"indexer_position_ids": crs.indexer_position_ids} if idx else {}
                with torch.no_grad():
                    _ac(gs, ms(hs, ps, crs, **kw), **TOL)
            ax, lid = _ka(), 1 if idx else 0
            mx = Hy4GatedMla(ax, _exact_w(ax, lid), lid, Hy4Rope(ax))
            hx = H._hidden(ax, 2, 1, "cuda", seed=7)
            px = torch.zeros(2, 1, dtype=_I64, device="cuda")
            hix = _hist(ax, [0, 0], "cuda")
            mx.use_flash_mla_decode = False
            with torch.no_grad():
                rx = mx(hx, px, _FakeCache(ax, hix, [0, 0], 1, idx))
            cx, mx.use_flash_mla_decode = [], True
            with _mock_native(cx), torch.no_grad():
                gx = mx(hx, px, _FakeCache(ax, hix, [0, 0], 1, idx))
            self.assertEqual((len(cx), int(cx[0].topk_length.max())), (1, 1))
            _ac(gx, rx, rtol=0, atol=0)

        _, _, _, _, _, _, cs_, cl_, _ = self._arm(sv=True)
        _ac(cl_.kv.view(3, cs_.read.shape[1], 576), cs_.read, rtol=0, atol=0)
        _, ap, _, _, _, _, _, cp_, gp_ = self._arm(swa_h=32)
        sh_p = (tuple(cp_.q.shape), tuple(gp_.shape))
        self.assertEqual(sh_p, ((3, 64, 576), (3, 1, ap.dim)))
        self.assertTrue(torch.isposinf(cp_.attn_sink[32:]).all())
        self.assertEqual(cp_.q[:, 32:].abs().max().item(), 0.0)


@unittest.skipUnless(_CUDA, "requires CUDA")
class DispatchGateTest(unittest.TestCase):
    def _tens(self, args, dev, ql=1, lens=(700, 64, 5)):
        st = [max(0, n - (ql - 1)) for n in lens]
        hid = H._hidden(args, len(lens), ql, dev, seed=7)
        pos = _i64(st, dev).view(-1, 1) + torch.arange(ql, device=dev)
        return hid, pos, st, _hist(args, st, dev)

    def test_prefill_bounds_common_gates_and_indexer_recall(self):
        for idx in (False, True):
            lens = (2000, 130, 7) if idx else (700, 64, 5)
            args, mod = _ka(), _mk_mod(idx, _ka(), "cuda", True)
            qs = ((fmd.DECODE_MAX_Q_LEN + 1, 1), (fmd.PREFILL_MAX_Q_LEN + 1, 0))
            for ql, exp in qs:
                hid, pos, st, hi = self._tens(args, "cuda", ql, (50,) if idx else lens)
                calls, mod.use_flash_mla_decode = [], True
                with _mock_native(calls), torch.no_grad():
                    got = mod(hid, pos, _FakeCache(args, hi.clone(), st, ql, idx))
                self.assertEqual(len(calls), exp)
                if exp == 0:
                    mod.use_flash_mla_decode = False
                    with torch.no_grad():
                        ref = mod(hid, pos, _FakeCache(args, hi, st, ql, idx))
                    _ac(got, ref, rtol=0, atol=0)
            hid, pos, st, hi = self._tens(args, "cuda", lens=lens)
            mod.use_flash_mla_decode = False
            with torch.no_grad():
                ref = mod(hid, pos, _FakeCache(args, hi, st, 1, idx))
            calls = []
            with _mock_native(calls), torch.no_grad():
                goff = mod(hid, pos, _FakeCache(args, hi.clone(), st, 1, idx))
            self.assertEqual((calls, tuple(goff.shape)), ([], (3, 1, args.dim)))
            mod.use_flash_mla_decode = True
            z11 = torch.zeros(1, 1, dtype=_I64, device="cuda")
            with _mock_native(calls), torch.no_grad():
                h1 = H._hidden(args, 1, 1, "cuda", seed=7)
                gora = mod(h1, z11, H.OracleKVCache())
            self.assertEqual((calls, tuple(gora.shape)), ([], (1, 1, args.dim)))
            with _mock_native(calls):
                gg = mod(hid, pos, _FakeCache(args, hi.clone(), st, 1, idx))
            self.assertEqual(calls, [])
            _ac(gg, ref, rtol=0, atol=0)
            p0 = _patch_sys({"flash_mla_legacy": None, "flash_mla": None})
            with p0, patch.dict(fmd._NATIVE_CACHE, clear=True), torch.no_grad():
                gm = mod(hid, pos, _FakeCache(args, hi.clone(), st, 1, idx))
            _ac(gm, ref, rtol=0, atol=0)
            ac, mc = _ka(), _mk_mod(idx, _ka(), "cpu", True)
            qc, gc, _, _, _ = _proj_ref(mc, H._hidden(ac, 1, 1, "cpu", seed=7))
            qpc, qrc = qc.split([mc.nope, mc.rope_dim], -1)
            fc = _rbf((1, 5, 576), 0.5, "cpu")
            fn = fmd.dense_causal_flash_mla if idx else fmd.sliding_window_flash_mla
            kw = dict(q_nope=qpc, q_pe=qrc, kc=mc.kc, vc=mc.vc, gate=gc, sink=mc.sink)
            kw.update(latent_full=fc[..., :512], rope_full=fc[..., 512:])
            kw.update(kv_lens=_i64([5], "cpu"), q_len=1, scale=mc.scale)
            if not idx:
                kw["window"] = mc.window
            with _mock_native(calls), torch.no_grad():
                self.assertIsNone(fn(**kw))
            self.assertEqual(calls, [])

        ai = _ka(indexer_group_topk=16)
        mi = _mk_mod(True, ai, "cuda", True, idxr=True)
        for lens, hk, tol in (
            ((63,), False, TOL),
            ((64,), False, _RTOL),
            ((50,), True, _RTOL),
        ):
            hid, pos, st, hi = self._tens(ai, "cuda", lens=lens)
            mi.use_flash_mla_decode = False
            cr = _FakeCache(ai, hi, st, 1, True, hide_k=hk)
            with torch.no_grad():
                ref = mi(hid, pos, cr, indexer_position_ids=cr.indexer_position_ids)
            calls, mi.use_flash_mla_decode = [], True
            cf = _FakeCache(ai, hi.clone(), st, 1, True, hide_k=hk)
            with _mock_native(calls), torch.no_grad():
                got = mi(hid, pos, cf, indexer_position_ids=cf.indexer_position_ids)
            self.assertEqual(len(calls), 1)
            _ac(got, ref, **tol)


@unittest.skipUnless(_CUDA, "requires CUDA")
class RealKernelPagedAndCoreTests(unittest.TestCase):
    @torch.inference_mode()
    def test_real_kernel_paged_parity_cg_prefill_and_topk_indices(self):
        self.assertEqual((fmd.DECODE_MAX_Q_LEN, fmd.PREFILL_MAX_Q_LEN), (8, 512))
        _need_real(self)
        from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

        dev, fm = torch.device("cuda"), get_legacy_flash_mla()
        t3 = dict(rtol=3e-2, atol=3e-2)
        for lens, idx, ql, ssc, t3f, gtop, uix in _D["rc"]:
            args = _ka(**({"indexer_group_topk": gtop} if gtop is not None else {}))
            mod = _mk_mod(idx, args, dev, False, ssc, idxr=uix)
            tots = [n + ql for n in lens]
            pool, nxt = _bpc(args, 3, max(64, sum(tots)), "cuda"), 0
            for n in lens:
                pm = _bpa([n + ql], 3, "cuda", nxt)
                nxt += -(-(n + ql) // 3)
                pre = PagedHy4Cache(args, pool, pm, 0, n, dev)
                ip = pre.indexer_position_ids if idx else None
                xh, xp = _rbf((1, n, args.dim), 0.5), torch.arange(n, device=dev)[None]
                mod(xh, xp, pre, indexer_position_ids=ip)
            sts = _i64(lens)
            dec = PagedHy4Cache(args, pool, _bpa(tots, 3, "cuda"), sts, ql, dev)
            hid = H._hidden(args, len(lens), ql, dev, seed=7)
            pos = sts.view(-1, 1).clone() + torch.arange(ql, device=dev)
            ixp = dec.indexer_position_ids if idx else None
            ref = mod(hid, pos, dec, indexer_position_ids=ixp)
            calls, real = [], fm.flash_mla_sparse_fwd
            cnt_f = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
            cnt_f.__module__ = fm.__name__
            mod.use_flash_mla_decode = True
            with patch.object(fm, "flash_mla_sparse_fwd", cnt_f):
                got = mod(hid, pos, dec, indexer_position_ids=ixp)
            self.assertEqual(len(calls), 1)
            _ac(got, ref, **(t3 if t3f else _RTOL))

        args = _ka()
        for idx, wv in ((False, 40), (True, 130)):
            torch.manual_seed(5)
            mod = _mk_mod(idx, args, dev, False)
            qn = _rbf((2, 1, mod.heads, mod.nope), 0.5)
            qp = _rbf((2, 1, mod.heads, mod.rope_dim), 0.5)
            gt = _rbf((2, 1, mod.heads, mod.v), 0.5)
            lat = _rbf((2, wv, mod.kv_lora), 0.5)
            rp, kvl = _rbf((2, wv, mod.rope_dim), 0.5), _i32([wv, 17])
            fn = fmd.dense_causal_flash_mla if idx else fmd.sliding_window_flash_mla
            kw = dict(q_nope=qn, q_pe=qp, kc=mod.kc, vc=mod.vc, gate=gt, sink=mod.sink)
            kw.update(
                latent_full=lat, rope_full=rp, kv_lens=kvl, q_len=1, scale=mod.scale
            )
            if not idx:
                kw["window"] = mod.window

            def _m(ts=(qn, qp, gt, lat, rp), kl=kvl, w=wv):
                for t in ts:
                    t.copy_(_rbf(t.shape, 0.5))
                kl.copy_(_i32([17, w]))

            _cg_eq(lambda: fn(**kw), _m, wm=3)

        ap = _ka(swa_heads=64)
        for ql, lens in ((9, (900, 620, 130)), (512, (900, 620, 700))):
            mp, st = _mk_mod(False, ap, "cuda", True), [n - (ql - 1) for n in lens]
            hid = H._hidden(ap, len(lens), ql, "cuda", seed=7)
            pos = _i64(st).view(-1, 1) + torch.arange(ql, device="cuda")
            c = _FakeCache(ap, _hist(ap, st, "cuda"), st, ql)
            got = mp(hid, pos, c)
            mp.use_flash_mla_decode = False
            _ac(got, mp(hid, pos, c), **_RTOL)

        tcs = ((1, 1, [256]), (1, 4, [256]), (2, 1, [40, 220]))
        for seed, (b, s, kvl) in enumerate(tcs):
            k, tk = 256, 128
            torch.manual_seed(100 + seed)
            o = _ops(b, s, 4, q=0.3, g=0.3, sk=0.5)
            lat, rp = _rbf((b, k, 512), 0.4), _rbf((b, k, 64), 0.3)
            ti = torch.full((b, s, tk), -1, dtype=_I32, device=dev)
            tl = torch.empty((b, s), dtype=_I32, device=dev)
            kp = torch.zeros(b, s, k, dtype=torch.bool, device=dev)
            for bi in range(b):
                for si in range(s):
                    rl = kvl[bi] - s + si + 1
                    cnt = min(rl, tk)
                    tl[bi, si] = cnt
                    ar = torch.arange(cnt, dtype=_I32, device=dev)
                    sel = ar if rl <= tk else _rp(rl, tk)
                    ti[bi, si, :cnt] = sel
                    kp[bi, si, sel.long()] = True
            kw = _okw(o)
            kw.update(latent_full=lat, rope_full=rp, kv_lens=_i64(kvl), topk_indices=ti)
            got = fmd.topk_indices_flash_mla(**kw, scale=_SC, topk_length=tl)
            kn = torch.einsum("bkl,hol->bhko", lat.float(), o.kc.float())
            vl = torch.einsum("bkl,hvl->bhkv", lat.float(), o.vc.float())
            ky = torch.cat([kn, rp.unsqueeze(1).expand(b, 4, k, 64).float()], -1)
            q_ = torch.cat([o.q_nope, o.q_pe], -1).transpose(1, 2).float()
            sc = torch.matmul(q_, ky.transpose(-1, -2)) * _SC
            sk_ = o.sink.view(1, 4, 1, 1).expand(b, 4, s, 1)
            cmb = torch.cat([sc.masked_fill(~kp.unsqueeze(1), float("-inf")), sk_], -1)
            pr = torch.softmax(cmb - cmb.max(-1, keepdim=True).values, -1)[..., :-1]
            av = torch.matmul(pr, vl).to(_BF) * torch.sigmoid(o.gate.float()).transpose(
                1, 2
            )
            _ac(got, av.transpose(1, 2).reshape(b, s, 1024).to(_BF), **_RTOL)


@unittest.skipUnless(_CUDA, "requires CUDA")
class SparseGatherDsaAndStepIndexCacheTest(unittest.TestCase):
    @torch.inference_mode()
    def test_compressed_and_token_dsa_sparse_paged_zero_full_read_and_graph_replay(
        self,
    ):
        _need_real(self)
        torch.manual_seed(23)
        dev, B = torch.device("cuda"), 2
        kw = dict(heads=4, dim=256, q_lora_rank=128, layer_type="indexed_attention")
        kw.update(
            with_indexer=True, indexer_heads=16, indexer_group_topk=512, num_blocks=1
        )
        a_fl, _, _, _, m_fl, _ = _mls(dev, **kw, tpb=64)
        for S in (1, 4):
            stl, kvc = [1200, 2300], _bpc(a_fl, 64, 120, str(dev))
            _fill_kv(kvc)
            ai, st = _bpa([s + S for s in stl], 64, str(dev)), _i64(stl)
            hid, pos = _rbf((B, S, 256), 0.3), _t3(st, S)
            csp = PagedHy4Cache(a_fl, kvc, ai, st, S, dev)
            rds, orf = [], csp.read_full
            csp.read_full = lambda *a, **k: (rds.append(1), orf(*a, **k))[1]
            m_fl.use_flash_mla_decode = True
            got, _ = m_fl._forward_impl(hid, pos, csp, csp.indexer_position_ids)
            if S == 1:
                self.assertEqual(len(rds), 0)
            cea = PagedHy4Cache(a_fl, kvc, ai, st, S, dev)
            m_fl.use_flash_mla_decode = False
            ref, _ = m_fl._forward_impl(hid, pos, cea, cea.indexer_position_ids)
            m_fl.use_flash_mla_decode = True
            _ac(got, ref, rtol=3e-2, atol=3e-2)

        at = Hy4Args(**_D["tok"])
        rt = Hy4Rope(at)
        lw0 = H.make_attn_weights(
            at, 0, device=dev, seed=None, sink_scale=0.3, kv_scale=0.04, norm_dtype=_BF
        )
        lw0.pop(Hy4W.hy4_post_proj_norm, None)
        lw0[Hy4W.hy4_indexer_wq] = _rbf((4096, 128), 0.04)
        lw0[Hy4W.hy4_indexer_wk] = _rbf((128, 256), 0.04)
        lw0[Hy4W.hy4_indexer_key_norm] = torch.ones(128, device=dev, dtype=_BF)
        lw0[Hy4W.hy4_indexer_key_norm_b] = torch.zeros(128, device=dev, dtype=_BF)
        lw0[Hy4W.hy4_indexer_head_w] = _rbf((32, 256), 0.04)
        lw1 = dict(lw0)
        for fn in (at.q_b_key, at.gate_key, at.o_key):
            lw1[fn(1)] = lw0[fn(0)]
        a0 = Hy4GatedMla(at, lw0, 0, rt, indexer=Hy4TokenIndexer(at, lw0, rt))
        a1 = Hy4GatedMla(at, lw1, 1, rt)
        kv2 = _bpc(at, 64, 120, str(dev))
        _fill_kv(kv2, 0.2, 2)
        st2, ai2 = _i64([1200, 2300]), _bpa([1201, 2301], 64, str(dev))
        h2, p2 = _rbf((B, 1, 256), 0.3), st2.view(1, B, 1).expand(3, B, 1).contiguous()
        cgc = PagedHy4Cache(at, kv2, ai2, st2, 1, dev, graph_mode=True)
        rds2, o2f = [], cgc.read_full
        cgc.read_full = lambda *a, **k: (rds2.append(1), o2f(*a, **k))[1]
        o0, sh0 = a0._forward_impl(h2, p2, cgc)
        o1, _ = a1._forward_impl(o0, p2, cgc, shared_topk_indices=sh0)
        self.assertEqual(len(rds2), 0)
        ob = torch.empty_like(o1)

        def _cap():
            t0, sh = a0._forward_impl(h2, p2, cgc)
            ob.copy_(a1._forward_impl(t0, p2, cgc, shared_topk_indices=sh)[0])

        cg, _ = _cg(_cap)
        h2.copy_((torch.randn_like(h2.float()) * 0.4).to(_BF))
        cgc.write_starts_t.copy_(_i64([1100, 2250]))
        cgc.ends.copy_(cgc.write_starts_t + 1)
        p2.copy_(cgc.write_starts_t.view(1, B, 1).expand(3, B, 1))
        cg.replay()
        torch.cuda.synchronize()
        r0, sr = a0._forward_impl(h2, p2, cgc)
        _ac(ob, a1._forward_impl(r0, p2, cgc, shared_topk_indices=sr)[0], **TOL)

    @torch.inference_mode()
    def test_step_index_cache_phys_slot_guards_and_16k_qpos_chunking(self):
        dev, kvl = torch.device("cuda"), _i64([128, 512, 300, 512])
        calls, orig = [], fmd._query_indices
        se = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        qim = fmd._query_indices_memo
        with patch.object(fmd, "_query_indices", side_effect=se):
            scw = {}
            for _ in range(4):
                iw, lw = qim(kvl, 1, 512, 512, dev, step_index_cache=scw)
            self.assertEqual(len(calls), 1)
            calls.clear()
            ib, lb = torch.empty_like(iw), torch.empty_like(lw)

            def _cap():
                scc = {}
                for _ in range(4):
                    gi, gl = qim(kvl, 1, 512, 512, dev, step_index_cache=scc)
                ib.copy_(gi)
                lb.copy_(gl)

            cg, _ = _cg(_cap)
            self.assertEqual(len(calls), 1)
            kvl.copy_(_i64([64, 250, 512, 17]))
            cg.replay()
            torch.cuda.synchronize()
            ri, rl = orig(kvl, 1, 512, 512, dev)
            self.assertTrue(_eq(ib, ri) and _eq(lb, rl))

        tbl, sc, e0, bw = _i32([[0, 1]]), {}, _i64([10]), fmd._build_window_phys_slots
        i0, l0 = bw(e0, tbl, 5, None, 10, 128, 128, 4, sc)
        del e0
        i1, l1 = bw(_i64([15]), tbl, 5, None, 15, 128, 128, 4, sc)
        _ac(l0.cpu(), _i32([6, 7, 8, 9, 10], "cpu"))
        _ac(l1.cpu(), _i32([11, 12, 13, 14, 15], "cpu"))
        self.assertEqual((int(i0[4, 0, 9]), int(i0[4, 0, 10])), (9, -1))
        self.assertEqual((int(i1[4, 0, 14]), int(i1[4, 0, 15])), (14, -1))
        sc2, e16, tk0 = {}, _i64([16]), _tkar(8, 1, 4)
        wr = bw(e16, tbl, 4, 8, 8, 128, 128, 4, sc2)
        tr = lambda: fmd._translate_topk_to_phys_slots(
            tk0, e16, tbl, 128, 128, 4, 16, step_index_cache=sc2
        )
        self.assertIs(tr(), tr())
        self.assertIn("_phys_topk", sc2)
        sc2.pop("_phys_topk", None)
        self.assertIs(wr, bw(e16, tbl, 4, 8, 8, 128, 128, 4, sc2))

        torch.manual_seed(109)
        ops, en = _ops(1, 32, 32, q=0.1, g=0.1, sk=0.1), _i64([160])
        ctx = _pctx(_rbf((512, 1, 576), 0.1), 4, 128)
        ref, scc = _dw(ops, ctx, en, 32, None, 160), {}
        with patch.object(fmd, "_DIRECT_PAGED_WINDOW_MAX_ELEMS", 8 * 192):
            for _ in range(5):
                got = _dw(ops, ctx, en, 32, None, 160, sic=scc)
        self.assertEqual(scc, {})
        _ac(got, ref, rtol=0, atol=0)

        _need_real(self)
        S16 = 16384
        o16 = _ops(1, S16, 32, q=1.0, w=1.0, g=1.0, sk=0.0)
        kv16 = torch.randn((1040 * 64, 1, 576), dtype=_BF, device=dev)
        c16 = (kv16, torch.arange(1024, dtype=_I32, device=dev)[None], 64, 1040)
        tk16, tl16 = _tkar(2048, 1, S16), torch.full(
            (1, S16), 2048, dtype=_I32, device=dev
        )
        o_ = _dk(o16, c16, _i64([65536]), tk16, 65536, _cs0(S16), tl16, rf8=True)
        torch.cuda.synchronize()
        self.assertIsNotNone(o_)
        del o16, kv16, c16, tk16, tl16, o_

        torch.manual_seed(77)
        o = _ops(1, 32, 64, q=0.1, g=0.2, sk=0.1)
        ctx = (_rbf((1024, 1, 576), 0.1), _i32([[3, 1, 5, 0, 7, 2, 6, 4]]), 64, 16)
        a0, a1 = torch.arange(16, device=dev), torch.arange(200, 216, device=dev)
        qp, ef = torch.cat([a0, a1])[None], _i64([256])
        o0, o1 = _sl(o, ss=slice(0, 16)), _sl(o, ss=slice(16, 32))
        for win, mw in ((64, 64), (None, 256)):
            r0 = _dw(o0, ctx, _i64([16]), 16, win, min(16, mw))
            r1 = _dw(o1, ctx, _i64([216]), 16, win, min(216, mw))
            g = _dw(o, ctx, ef, 32, win, mw, qp=qp, sic={})
            with patch.object(fmd, "_DIRECT_PAGED_WINDOW_MAX_ELEMS", 8 * 256):
                gc = _dw(o, ctx, ef, 32, win, mw, qp=qp)
            _ac(g, torch.cat([r0, r1], 1), rtol=1e-2, atol=2e-2)
            _ac(gc, g, rtol=1e-2, atol=2e-2)
        phys = bw(ef, ctx[1], 32, None, 256, 64, 64, 16, q_positions=qp)
        of = _dk(o, ctx, ef, None, 256, pre=phys)
        with patch.object(fmd, "_DIRECT_PAGED_WINDOW_MAX_ELEMS", 8 * 256):
            oc = _dk(o, ctx, ef, None, 256, pre=phys)
        _ac(oc, of, rtol=1e-2, atol=2e-2)


@unittest.skipUnless(_CUDA, "requires CUDA")
class SplitKvAndFusedAttentionCoreTest(unittest.TestCase):
    @torch.inference_mode()
    def test_choose_split_kv_and_folded_schedule_parity(self):
        for t, tk, pad, exp in _D["sp"]:
            self.assertEqual(fmd._choose_split_kv(t, tk, allow_pad=pad), exp)
        with patch.object(fmd, "_get_sm_count", return_value=148):
            for te, mp, exp in _D["fsc"]:
                self.assertEqual(fmd._choose_folded_split_kv(te, mp), exp)

        _need_real(self)
        dev, seq, rope = torch.device("cuda"), 128, Hy4Rope(_ka())
        torch.manual_seed(71)
        for b, s, el in (
            (3, 6, [4096, 2055, 650]),
            (5, 6, [8192, 5131, 3001, 1025, 257]),
        ):
            kc_ = max(el)
            nb = b * ((kc_ + seq - 1) // seq)
            ctx, ends = _pctx(_rbf((nb * seq, 1, 576), 0.1), nb, seq, b), _i64(el)
            o = _ops(b, s, 32, q=0.2, g=0.4, sk=0.3)
            cs = rope.cos_sin(_epos(ends, s), "indexed_attention")
            run = lambda: _dw(o, ctx, ends, s, None, kc_, cs, sic={}, rf8=True)
            with patch.object(fmd, "_choose_folded_split_kv", return_value=1):
                rq, rs = run()
            gq, gs = run()
            self.assertLessEqual(
                (_deq8(gq, gs) - _deq8(rq, rs)).abs().max().item(), 0.05
            )
            cg, (cq, csg) = _cg(run)
            cg.replay()
            torch.cuda.synchronize()
            self.assertEqual((_deq8(cq, csg) - _deq8(gq, gs)).abs().max().item(), 0.0)
            cg.reset()

    @torch.inference_mode()
    def test_splitkv_and_fused_core_parity_fp8_edge_sinks_and_graph(self):
        _need_real(self)
        from rtp_llm.models_py.modules.hy4flash.ihc_epilogue_kernels import (
            sigmoid_gate_mul_flash_fp8_ue8m0 as fp8_gm,
        )
        from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd as nsp

        dev, rope = torch.device("cuda"), Hy4Rope(_ka())
        torch.manual_seed(42)
        for h, tk, kvl, ns in _D["spc"]:
            b, qh, ch = len(kvl), ((h + 63) // 64) * 64, tk // ns
            o = _ops(b, 1, h, q=0.25, g=0.5, sk=0.8)
            cs, sn = rope.cos_sin(_i64(kvl).view(b, 1), "indexed_attention")
            kv, tl = _rbf((tk * b, 1, 576), 0.3), _i32(kvl)
            idx = torch.full((b, 1, tk), -1, dtype=_I32, device=dev)
            for bi, ln in enumerate(kvl):
                idx[bi, 0, :ln] = torch.arange(ln, dtype=_I32, device=dev) + bi * tk
            fh = lambda v: torch.full((h,), v, device=dev)
            for sm, sk in (
                ("n", torch.randn(h, device=dev) * 0.8),
                ("h", torch.randn(h, device=dev) * 8.0),
                ("ni", fh(float("-inf"))),
                ("pi", fh(float("inf"))),
            ):
                o.sink = sk
                bfr, fp8r = _unsplit_ref(
                    nsp, o, kv, idx, tl, cs, sn, _SC, fp8_fn=fp8_gm
                )
                qa = torch.empty((b, h, 512), dtype=_BF, device=dev)
                qn = o.q_nope.view(b, h, 192).transpose(0, 1)
                torch.bmm(qn, o.kc, out=qa.transpose(0, 1))
                pkw = dict(
                    q_pe_cos_sin=(cs, sn), q_heads=qh, ns=ns, chunk=ch, topk_length=tl
                )
                qsp, slsp = fmd._q_rope_split_pack(qa, o.q_pe, **pkw)
                osp, _, lsp = nsp(
                    qsp, kv, idx.view(b * ns, 1, ch), _SC, 512, None, slsp
                )
                cb = fmd._splitkv_lse_sink_combine(osp, lsp, sk, tl, b, h, ns, ch)
                ahv = torch.bmm(cb, o.vc.transpose(1, 2))
                sig = torch.sigmoid(o.gate.float()).to(_BF).reshape(b, h, 256)
                bfg = (ahv.transpose(0, 1).reshape(b, h, 256) * sig).reshape(
                    b, 1, h * 256
                )
                fp8g = fp8_gm(
                    ahv, o.gate.reshape(b, 1, h * 256), b, 1, allow_large_t=True
                )
                self.assertFalse(torch.isnan(bfg).any())
                fgd = _deq8(*fp8g) if fp8g else None
                frd = _deq8(*fp8r) if fp8r else None
                if sm == "pi":
                    self.assertEqual(bfg.abs().max().item(), 0.0)
                    if fgd is not None:
                        self.assertEqual(fgd.abs().max().item(), 0.0)
                else:
                    _ac(bfg, bfr, rtol=1.5e-2, atol=1.5e-2)
                    if fgd is not None and frd is not None:
                        _ac(fgd, frd, rtol=8e-2, atol=2e-2)

        og, kvg = _ops(2, 6, 32, q=0.25, g=0.5, sk=0.5), _rbf((4096, 1, 576), 0.3)
        ig = torch.full((12, 1, 2048), -1, dtype=_I32, device=dev)
        tlg, lg = _i32([2048] * 6 + [200] * 6), _i64([2048, 200])

        def _fi():
            ig.fill_(-1)
            for ti in range(12):
                ln = int(tlg[ti])
                ar = torch.arange(ln, dtype=_I32, device=dev)
                ig[ti, 0, :ln] = ar + (ti // 6) * 2048

        _fi()
        csg = rope.cos_sin(_epos(lg, 6), "indexed_attention")

        def _mg():
            for t, s_ in ((og.q_nope, 0.25), (og.q_pe, 0.25), (og.gate, 0.5)):
                t.normal_(0, s_)
            tlg.copy_(_i32([15] * 6 + [1900] * 6))
            _fi()

        _cg_eq(lambda: _fmd_ov(og, kvg, lg, 6, ig, tlg, csg, True), _mg, wm=3)

        npw = (4126 + 127) // 128
        tw_ = torch.arange(npw, dtype=_I32, device=dev)[None]
        cw = (_rbf(((npw + 2) * 128, 1, 576), 0.25), tw_, 128, npw + 2)
        ew, ow = _i64([4126]), _ops(1, 6, 32, q=0.2, g=0.4, sk=0.5)
        csw, snw = rope.cos_sin(_epos(ew, 6), "indexed_attention")
        iw, lw_ = fmd._build_window_phys_slots(
            ew, tw_, 6, None, 4126, 128, 128, npw + 2
        )
        self.assertGreater(fmd._choose_split_kv(6, int(iw.shape[-1])), 1)
        got_w = _dw(ow, cw, ew, 6, None, 4126, (csw, snw))
        ref_w = _unsplit_ref(nsp, ow, cw[0], iw, lw_, csw, snw, _SC)
        _ac(got_w, ref_w, rtol=1.5e-2, atol=1.5e-2)

    @torch.inference_mode()
    def test_head128_folded_dense_dfly_and_swa_prefill(self):
        _need_real(self)
        from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd as nsp

        dev, seq, rope = torch.device("cuda"), 128, Hy4Rope(_ka())
        torch.manual_seed(7)
        bw = fmd._build_window_phys_slots

        def _rh64(o, ctx, ends, s, win, mw, cs, qp=None):
            ix, tl = bw(ends, ctx[1], s, win, mw, seq, seq, ctx[3], q_positions=qp)
            return _unsplit_ref(nsp, o, ctx[0], ix, tl, cs[0], cs[1], _SC)

        dc = ((32, [6, 7, 130, 4126], 4126, "n"), (32, [6, 1024], 1024, "ni"))
        for h, el, mw, sm in dc + (
            (32, [1200, 6], 1200, "pi"),
            (64, [6, 1500], 1500, "n"),
        ):
            b, np_ = len(el), (mw + seq - 1) // seq
            nb = b * np_ + 4
            tbl = torch.arange(b * np_, dtype=_I32, device=dev).view(b, np_)
            ctx, ends = (_rbf((nb * seq, 1, 576), 0.2), tbl, seq, nb), _i64(el)
            o = _ops(b, 6, h, q=0.2, g=0.4, sk=0.8)
            if sm != "n":
                o.sink = torch.full(
                    (h,), float("-inf" if sm == "ni" else "inf"), device=dev
                )
            cs, sc = rope.cos_sin(_epos(ends, 6), "indexed_attention"), {}
            g1 = _dw(o, ctx, ends, 6, None, mw, cs, sic=sc)
            g2 = _dw(o, ctx, ends, 6, None, mw, cs, sic=sc)
            has_f = any(k[0] == "phys_dense_fold" for k in sc if k != "_keepalive")
            self.assertTrue(not torch.isnan(g1).any() and _eq(g1, g2) and has_f)
            if sm == "pi":
                self.assertEqual(g1.abs().max().item(), 0.0)
            else:
                _ac(g1, _rh64(o, ctx, ends, 6, None, mw, cs), rtol=1.5e-2, atol=1.5e-2)

        npg = 2048 // seq
        tblg = torch.arange(2 * npg, dtype=_I32, device=dev).view(2, npg)
        ctxg = (_rbf(((2 * npg + 2) * seq, 1, 576), 0.2), tblg, seq, 2 * npg + 2)
        eg, og = _i64([2048, 300]), _ops(2, 6, 32, q=0.2, g=0.4, sk=0.5)
        csg = rope.cos_sin(_epos(eg, 6), "indexed_attention")

        def _md():
            for t, s_ in ((og.q_nope, 0.2), (og.q_pe, 0.2), (og.gate, 0.4)):
                t.normal_(0, s_)
            eg.copy_(_i64([6, 1800]))

        fn_d = lambda: _dw(og, ctxg, eg, 6, None, 2048, csg, sic={}, rf8=True)
        _cg_eq(fn_d, _md, wm=3)

        for ss, tkv, zz in ((652, 652, False), (1024, 4096, True)):
            nps = (tkv + seq - 1) // seq
            ts = torch.arange(nps, dtype=_I32, device=dev)[None]
            ctx_s = (_rbf(((nps + 2) * seq, 1, 576), 0.2), ts, seq, nps + 2)
            es, os_ = _i64([tkv]), _ops(1, ss, 32, q=0.2, g=0.4, sk=0.6)
            qp = None
            if zz:
                a0, a1 = torch.arange(ss // 2, device=dev), torch.arange(
                    tkv - ss // 2, tkv, device=dev
                )
                qp = torch.cat([a0, a1])[None]
            p_ = qp if qp is not None else torch.arange(ss, device=dev)[None]
            css, scs = rope.cos_sin(p_, "sliding_attention"), {}
            gs = _dw(os_, ctx_s, es, ss, 512, 512, css, 4 if zz else 0, qp, scs)
            has_s = any(k[0] == "phys_swa_fold" for k in scs if k != "_keepalive")
            self.assertTrue(not torch.isnan(gs).any() and has_s)
            rs = _rh64(os_, ctx_s, es, ss, 512, 512, css, qp)
            _ac(gs, rs, rtol=1.5e-2, atol=1.5e-2)

    def test_get_sink_pad_and_choose_sparse_padded_topk_replay(self):
        dev, gsp = torch.device("cuda"), fmd._get_sink_pad
        with torch.inference_mode():
            s = torch.zeros(32, device=dev)
            p1 = gsp(s, 32, 64)
            ok = s.is_inference() and tuple(p1.shape) == (64,) and _eq(p1[:32], s)
            self.assertTrue(ok and torch.isposinf(p1[32:]).all())
            s.fill_(1.5)
            p2 = gsp(s, 32, 64)
            self.assertTrue(_eq(p2[:32], s) and torch.isposinf(p2[32:]).all())
        ns = torch.zeros(32, device=dev)
        pn1 = gsp(ns, 32, 64)
        self.assertIs(pn1, gsp(ns, 32, 64))
        ns.fill_(2.5)
        pn3 = gsp(ns, 32, 64)
        self.assertTrue(pn1 is not pn3 and _eq(pn3[:32], ns))

        _need_real(self)
        for tv in range(1, 200):
            w = fmd.choose_sparse_padded_topk(tv, 2048)
            nsp = fmd._choose_split_kv(tv, 2048, allow_pad=True)
            self.assertTrue(2048 <= w <= 2560 and w % 64 == 0)
            self.assertTrue(
                fmd._choose_split_kv(tv, w) == nsp and (nsp != 1 or w == 2048)
            )
        torch.manual_seed(404)
        kw = dict(heads=32, dim=256, q_lora_rank=128, layer_type="indexed_attention")
        kw.update(
            with_indexer=True, indexer_heads=16, indexer_group_topk=512, num_blocks=1
        )
        args, _, rope, idxr, _, _ = _mls(dev, **kw, tpb=64)
        sh = _sh(32, 0.04, 0.3)
        b8 = [2500, 2300, 2400, 2200, 2600, 2100, 2700, 2350]
        with torch.inference_mode():
            for b, s, stl in ((3, 1, [2500, 1200, 2300]), (8, 6, b8)):
                kvc = _bpc(args, 64, b * 52, str(dev))
                _fill_kv(kvc)
                ai, st = _bpa([x + s for x in stl], 64, str(dev)), _i64(stl)
                c = PagedHy4Cache(args, kvc, ai, st, s, dev)
                kvp, kv3, kvst = c.kv_pool_meta(0)
                idxp, km = c.indexer_pool_meta(0), int((st + s).max())
                hid, qr = _rbf((b, s, 256), 0.2), _rbf((b, s, 128), 0.2)
                o, pos = _ops(b, s, 32, q=0.2, g=0.3, sh=sh), _t3(st, s)
                lens, cs = st + s, rope.cos_sin(pos, "indexed_attention")
                kvm = (kvp.table, kvp.seq, kvst, kvp.n_blocks)
                ctx = (kv3, kvp.table, kvp.seq, kvp.n_blocks)
                ik = dict(kv_phys_meta=kvm, cos_sin=cs, indexer_pool=idxp)
                ik.update(k_max=km, write_starts=c.write_starts_t)

                def _run(pf):
                    ip_ = c.indexer_position_ids
                    pi, pl, ip = idxr.topk_phys_indices(
                        hid, qr, None, pos, ip_, lens, **ik, allow_pad_split_kv=pf
                    )
                    ew = fmd.choose_sparse_padded_topk(b * s, 2048) if pf else 2048
                    self.assertTrue(ip and tuple(pi.shape) == (b * s, 1, ew))
                    return pi, pl, _dk(o, ctx, lens, None, km, pre=(pi, pl))

                ir, lr, or_ = _run(False)
                ip, lp, op = _run(True)
                self.assertTrue(_eq(lp, lr) and _eq(ip[..., :2048], ir))
                self.assertTrue((ip[..., 2048:] == -1).all())
                _ac(op, or_, **TOL)
                if (b, s) == (8, 6):
                    fn_r = lambda: _run(True)
                    cg, (_, _, cgo) = _cg(fn_r, warmup_fn=lambda: [fn_r(), fn_r()])
                    for t, sc_ in (
                        (hid, 0.2),
                        (o.q_nope, 0.2),
                        (o.q_pe, 0.2),
                        (o.gate, 0.3),
                    ):
                        t.copy_((torch.randn_like(t.float()) * sc_).to(_BF))
                    cg.replay()
                    _ac(cgo, fn_r()[2], **TOL)


class UnifiedRaggedCpAttentionParityTest(unittest.TestCase):
    @staticmethod
    def _cp_plan(pfxs, segs):
        nl = [sum(int(rq) for _, _, _, rq, _ in sb) for sb in segs]
        rt = tuple(p + ln for p, ln in zip(pfxs, nl))
        rr, off = [], 0
        for p, ln in zip(pfxs, nl):
            rr.append((off, ln, p, p + ln))
            off += ln
        rs = tuple(tuple(_CpSeg(b, *g) for g in sb) for b, sb in enumerate(segs))
        return CpPrefillPlan(None, len(pfxs), tuple(rr), rt, rs)

    @classmethod
    def _cp_pair(
        cls, args, mla, pfxs, segs, sloc, dev, *, tpb=64, scf=None, scr=None, mla2=None
    ):
        pl = cls._cp_plan(pfxs, segs)
        bpr = (max(max(pl.req_totals, default=1), 1) + tpb - 1) // tpb
        nb = max(len(pfxs) * bpr + 8, 16)
        kvf, kvr = _bpc(args, tpb, nb, "cuda"), _bpc(args, tpb, nb, "cuda")
        ai = _bpa([max(t, 1) for t in pl.req_totals], tpb, "cuda")
        torch.manual_seed(4242)
        for lid in range(args.n_layers):
            gf = {g.tag: g for g in kvf.get_layer_cache_groups(lid)}
            gr = {g.tag: g for g in kvr.get_layer_cache_groups(lid)}
            for tag, grp in gf.items():
                ent = 128 if tag == "indexer_kv" else 576
                tbl = ai[tag].kv_cache_kernel_block_id
                for b, pfx in enumerate(pfxs):
                    for p in range((pfx + tpb - 1) // tpb):
                        grp.kv_cache_base[int(tbl[b, p])].copy_(
                            _rbf((tpb * ent,), 0.15, dev)
                        )
                gr[tag].kv_cache_base.copy_(grp.kv_cache_base)
        st = _i64(pfxs)
        cf = PagedHy4Cache(args, kvf, ai, st, 1, dev, cp_plan=pl)
        cr = PagedHy4Cache(args, kvr, ai, st, 1, dev, cp_plan=pl)
        hid = _rbf((1, sloc, args.dim), 0.25)
        p1 = torch.zeros(sloc, dtype=_I64, device=dev)
        for sb in pl.req_segs:
            for sg in sb:
                p1[sg.s0 : sg.s1] = torch.arange(
                    sg.q_start, sg.q_start + sg.real_q, device=dev
                )
        pos = p1.view(1, 1, sloc).expand(3, 1, sloc).contiguous()
        lt = "indexed_attention" if mla.layer_type[0] == "i" else "sliding_attention"
        cs_ = Hy4Rope(args).cos_sin(pos, lt)

        def _go(c, fl, sc):
            mla.use_flash_mla_decode = fl
            o, sh = _fcp(mla, hid, pos, c, cs_, sc)
            if mla2 is not None:
                mla2.use_flash_mla_decode = fl
                o, _ = _fcp(mla2, hid, pos, c, cs_, sc, sh)
            return o, sh

        with torch.inference_mode():
            of, sf = _go(cf, True, scf)
            or_, sr = _go(cr, False, scr)
            mla.use_flash_mla_decode = True
            if mla2 is not None:
                mla2.use_flash_mla_decode = True
        return of, or_, sf, sr, kvf, kvr

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    def test_unified_ragged_cp_parity_all_regimes(self):
        dev = torch.device("cuda")
        torch.manual_seed(2027)
        bkw = _D["cpb"]
        args = _ka(**bkw)
        mswa = _mk_mod(False, args, dev, True, seed=1)
        lwi = H.make_attn_weights(args, 1, device=dev, seed=2)
        lwi.update(H.make_indexer_weights(args, device=dev, seed=3))
        ix_ = Hy4CompressedIndexer(args, lwi, Hy4Rope(args))
        midx = Hy4GatedMla(args, lwi, 1, Hy4Rope(args), indexer=ix_)
        w2 = H.make_attn_weights(args, 2, device=dev, seed=4)
        msh = Hy4GatedMla(args, w2, 2, Hy4Rope(args))
        a32 = _ka(**{**bkw, "swa_heads": 32})
        ms32 = _mk_mod(False, a32, dev, True, seed=5)
        mm = {"idx": (args, midx), "swa": (args, mswa), "s32": (a32, ms32)}
        for mk, pfxs, sk, sloc, tol, pads, kcs in _D["regs"]:
            ac_, mod = mm[mk]
            scf, scr, segs = {}, {}, _D["segs"][sk]
            of, or_, _, _, _, _ = self._cp_pair(
                ac_, mod, pfxs, segs, sloc, dev, scf=scf, scr=scr
            )
            _ac(of, or_, rtol=tol, atol=tol)
            for p0, p1 in pads:
                self.assertTrue(_eq(of[:, p0:p1], torch.zeros_like(of[:, p0:p1])))
            k0s = {k[0] for k in scf if k != "_keepalive"}
            for knd, tgt in kcs:
                if knd == "any":
                    self.assertTrue(any(t in k0s for t in tgt))
                elif knd == "has":
                    self.assertIn(tgt, k0s)
                else:
                    self.assertNotIn(tgt, k0s)

        s_uni, pu = _D["segs"]["uni"], [2048, 2200, 2500]
        cp_ = self._cp_pair
        ofi, ori, shf, _, kvf, kvr = cp_(
            args, midx, pu, s_uni, 288, dev, scf={}, scr={}
        )
        self.assertIn("__ragged__", shf)
        _ac(ofi, ori, rtol=3e-2, atol=3e-2)
        for tag in ("hy_kv", "indexer_kv"):
            g1, g2 = _grp(kvf, 1, tag).kv_cache_base, _grp(kvr, 1, tag).kv_cache_base
            self.assertTrue(_eq(g1, g2))
        osf, osr = cp_(args, midx, pu, s_uni, 288, dev, scf={}, scr={}, mla2=msh)[:2]
        _ac(osf, osr, rtol=3e-2, atol=3e-2)
        p5 = [2100 + 50 * i for i in range(5)]
        sb5 = [[(40 * i, 40 * i + 40, p5[i], 40, p5[i] + 40)] for i in range(5)]
        for me in (55_000, 10_000):
            with patch.object(hy4_idx_mod, "_INDEXER_LOGITS_MAX_ELEMS", me):
                off, orf = cp_(args, midx, p5, sb5, 200, dev)[:2]
            _ac(off, orf, rtol=3e-2, atol=3e-2)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_direct_paged_swa_cuda_graph_evicted_prefix_blocks(self):
        dev, seq, B = torch.device("cuda"), 128, 2
        torch.manual_seed(29)
        kw = dict(heads=4, dim=256, q_lora_rank=512, sliding_window=512, num_blocks=12)
        args, lw, _, _, mod, kvc = _mls(
            dev, layer_type="sliding_attention", **kw, tpb=seq
        )
        lw[Hy4W.hy4_attn_sink].zero_()
        mod.sink.zero_()
        for grp in kvc.get_layer_cache_groups(0):
            grp.kv_cache_base.normal_(0, 0.05)
        tbl = torch.full((B, 512), -1, dtype=_I32, device=dev)
        r15 = torch.arange(1, 6, dtype=_I32, device=dev)
        r610 = torch.arange(6, 11, dtype=_I32, device=dev)
        tbl[0, 1:6], tbl[1, 11:16] = r15, r610
        ai = {"swa_kv": H._FakeAttn(tbl, tbl.cpu())}
        stt, hid = _i64([760, 2040]), _rbf((B, 1, 256), 0.3)
        pos, ob = stt.view(1, B, 1).expand(3, B, 1).clone(), torch.empty_like(hid)
        mkc = lambda a, gm=False: PagedHy4Cache(
            args, kvc, a, stt, 1, dev, graph_mode=gm
        )
        run = lambda: mod._forward_impl(hid, pos, mkc(ai, True), step_index_cache={})[0]
        cg, _ = _cg(lambda: ob.copy_(run()), warmup_fn=run)
        for nst, ((c0s, c0e), (c1s, c1e)) in (
            ([768, 2048], ((2, 7), (12, 17))),
            ([2048, 65535], ((12, 17), (507, 512))),
        ):
            hid.normal_(0, 0.3)
            tbl.fill_(-1)
            tbl[0, c0s:c0e], tbl[1, c1s:c1e] = r15, r610
            stt.copy_(_i64(nst))
            pos.copy_(stt.view(1, B, 1).expand(3, B, 1))
            cg.replay()
            torch.cuda.synchronize()
            ut = tbl.clamp_min(0)
            ar = {"swa_kv": H._FakeAttn(ut, ut.cpu())}
            rf_ = mod._forward_impl(hid, pos, mkc(ar), step_index_cache={})[0]
            _ac(ob, rf_, rtol=0, atol=0)
            mod.use_flash_mla_decode = False
            re_ = mod._forward_impl(hid, pos, mkc(ar))[0]
            mod.use_flash_mla_decode = True
            _ac(ob, re_, rtol=3e-2, atol=3e-2)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_fp8_kvcache_direct_paged_decode_prefill_and_graph(self):
        _need_real(self)
        dev, seq = torch.device("cuda"), 64
        z2 = torch.zeros(2, dtype=_I64, device=dev)
        torch.manual_seed(73)

        def _pair(lt, h, nb=24, tpb=64):
            wi = lt == "indexed_attention"
            kw = dict(heads=h, layer_type=lt, with_indexer=wi, num_blocks=nb, tpb=tpb)
            a8, lw, _, _, m8, k8 = _mls(dev, fp8_kv_cache=True, **kw)
            ab, _, _, _, mb, kb = _mls(dev, fp8_kv_cache=False, lw=lw, **kw)
            kd = _bpc(ab, tpb, nb, str(dev))
            p = SimpleNamespace(a8=a8, ab=ab, m8=m8, mb=mb, k8=k8, kb=kb, kd=kd)
            p.nb, p.tpb = nb, tpb
            return p

        def _deq(p, tag):
            sp, dp = _grp(p.k8, 0, tag).kv_cache_base, _grp(p.kd, 0, tag).kv_cache_base
            up = paged_kernels.unpack_mla_kv_fp8(sp.view(p.nb * p.tpb, 656))
            dp.copy_(up.view(p.nb, p.tpb * 576))
            if tag == "hy_kv":
                src = _grp(p.k8, 0, "indexer_kv").kv_cache_base
                _grp(p.kd, 0, "indexer_kv").kv_cache_base.copy_(src)

        def _roc(p, ai, st, ql):
            c = PagedHy4Cache(p.ab, p.kd, ai, st, ql, dev)
            c.write_only = c.write_indexer_only = lambda *a, **k: None
            return c

        def _pf(p, ai, n, pix=False):
            hp, pp = _rbf((2, n, 128), 0.25), _pos3(0, n, 2, dev)
            for m, a, k in ((p.m8, p.a8, p.k8), (p.mb, p.ab, p.kb)):
                c = PagedHy4Cache(a, k, ai, z2, n, dev)
                ip = c.indexer_position_ids if pix else None
                m.forward(hp, pp, cache=c, indexer_position_ids=ip)

        def _chk(o8, p, ai, st, ql, tag, h, pos, pix=False):
            _deq(p, tag)
            cr, cb = _roc(p, ai, st, ql), PagedHy4Cache(p.ab, p.kb, ai, st, ql, dev)
            ipr = cr.indexer_position_ids if pix else None
            ipb = cb.indexer_position_ids if pix else None
            p.mb.use_flash_mla_decode = p.mb.use_fused_kv_write = False
            od, _ = p.mb._forward_impl(h, pos, cr, ipr)
            p.mb.use_fused_kv_write = True
            ob, _ = p.mb._forward_impl(h, pos, cb, ipb)
            p.mb.use_flash_mla_decode = True
            _ac(o8, od, **_RTOL)
            self.assertGreater(_cos(o8, ob), 0.998)

        up_fn = fmd._upconvert_fp8_kv_to_bf16
        up_p = patch.object(fmd, "_upconvert_fp8_kv_to_bf16", wraps=up_fn)
        for h in (64, 4):
            p, ai = _pair("sliding_attention", h), _bpa([760, 760], seq, str(dev))
            _pf(p, ai, 600)
            for ss, off in ((1, 600), (10, 601)):
                hs, ps = _rbf((2, ss, 128), 0.25), _pos3(off, ss, 2, dev)
                st = _i64([off, off])
                c8 = PagedHy4Cache(p.a8, p.k8, ai, st, ss, dev)
                ok = fmd.can_use_fp8_kvcache_direct_paged(c8.kv_pool_meta(0)[1], 2, ss)
                self.assertTrue(ok)
                with up_p as spy:
                    o8, _ = p.m8._forward_impl(hs, ps, c8, step_index_cache={})
                    self.assertEqual(spy.call_count, 0)
                _chk(o8, p, ai, st, ss, "swa_kv", hs, ps)
            sp = _i64([615, 615])
            hpf, ppf = _rbf((2, 64, 128), 0.25), _pos3(615, 64, 2, dev)
            c8p = PagedHy4Cache(p.a8, p.k8, ai, sp, 64, dev)
            with up_p as spy:
                o8p, _ = p.m8._forward_impl(hpf, ppf, c8p, step_index_cache={})
                self.assertEqual(spy.call_count == 0, h >= 32)
            _deq(p, "swa_kv")
            p.mb.use_fused_kv_write, p.mb.use_flash_mla_decode = False, True
            odf, _ = p.mb._forward_impl(hpf, ppf, _roc(p, ai, sp, 64))
            p.mb.use_flash_mla_decode = False
            ode, _ = p.mb._forward_impl(hpf, ppf, _roc(p, ai, sp, 64))
            p.mb.use_fused_kv_write = True
            cbp = PagedHy4Cache(p.ab, p.kb, ai, sp, 64, dev)
            oep, _ = p.mb._forward_impl(hpf, ppf, cbp)
            p.mb.use_flash_mla_decode = True
            pt = 2e-2 if h >= 32 else 1e-3
            _ac(o8p, odf, rtol=pt, atol=pt)
            self.assertTrue(_cos(o8p, ode) > 0.999 and _cos(o8p, oep) > 0.998)

        pi, aii = _pair("indexed_attention", 32), _bpa([316, 316], seq, str(dev))
        _pf(pi, aii, 300, True)
        hd, pd = _rbf((2, 4, 128), 0.25), _pos3(300, 4, 2, dev)
        std = _i64([300, 300])
        c8 = PagedHy4Cache(pi.a8, pi.k8, aii, std, 4, dev)
        ip8 = c8.indexer_position_ids
        with up_p as spy:
            o8, _ = pi.m8._forward_impl(hd, pd, c8, ip8, step_index_cache={})
            self.assertEqual(spy.call_count, 0)
        _chk(o8, pi, aii, std, 4, "hy_kv", hd, pd, True)

        pm, aim = _pair("sliding_attention", 64, 14, 5), _bpa([25, 25], 5, str(dev))
        _pf(pm, aim, 20)
        stm, hm1 = _i64([20, 20]), _rbf((2, 1, 128), 0.25)
        pm1 = torch.full((3, 2, 1), 20, dtype=_I64, device=dev)
        cm8 = PagedHy4Cache(pm.a8, pm.k8, aim, stm, 1, dev)
        _chk(pm.m8._forward_impl(hm1, pm1, cm8)[0], pm, aim, stm, 1, "swa_kv", hm1, pm1)

        pg_, p8_ = _pair("sliding_attention", 64, 16), paged_kernels.pack_mla_kv_fp8
        pk8 = p8_(_rbf((16 * seq, 512), 0.2), _rbf((16 * seq, 64), 0.2))
        for grp in pg_.k8.get_layer_cache_groups(0):
            grp.kv_cache_base.copy_(pk8.view(16, seq * 656))
        aig, stg = _bpa([128, 128], seq, str(dev)), _i64([40, 80])
        pg, hg = stg.view(1, 2, 1).expand(3, 2, 1).clone(), _rbf((2, 1, 128), 0.25)
        ob = torch.empty_like(hg)
        mk_g = lambda: PagedHy4Cache(pg_.a8, pg_.k8, aig, stg, 1, dev, graph_mode=True)
        rung = lambda: pg_.m8._forward_impl(hg, pg, mk_g(), step_index_cache={})[0]
        cg, _ = _cg(lambda: ob.copy_(rung()), warmup_fn=rung)
        for ns_ in ([25, 95], [105, 52]):
            stg.copy_(_i64(ns_))
            pg.copy_(stg.view(1, 2, 1).expand(3, 2, 1))
            hg.normal_(0, 0.25)
            cg.replay()
            torch.cuda.synchronize()
            _ac(ob, rung(), rtol=0, atol=0)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_swa_h64_g2_folded_cp_compact_cache_and_fp8_prefill(self):
        _need_real(self)
        dev, seq = torch.device("cuda"), 64
        torch.manual_seed(109)

        def _seed(af, mf, pfxs, lens, nb):
            tot = sum(lens)
            ai = _bpa([p + ln for p, ln in zip(pfxs, lens)], seq, str(dev))
            kvf, kvr = _bpc(af, seq, nb, str(dev)), _bpc(af, seq, nb, str(dev))
            z1 = torch.zeros(1, dtype=_I64, device=dev)
            for bi, pl in enumerate(pfxs):
                ab = _bpa([pl], seq, str(dev))
                t0 = ab["swa_kv"].kv_cache_kernel_block_id_device
                src = ai["swa_kv"].kv_cache_kernel_block_id_device
                t0.copy_(src[bi : bi + 1, : t0.shape[1]])
                c0 = PagedHy4Cache(af, kvf, ab, z1, pl, dev)
                mf.forward(_rbf((1, pl, 128), 0.2), _pos3(0, pl, 1, dev), cache=c0)
            g0 = kvf.get_layer_cache_groups(0)[0].kv_cache_base
            kvr.get_layer_cache_groups(0)[0].kv_cache_base.copy_(g0)
            segs, off = [], 0
            for p, ln in zip(pfxs, lens):
                segs.append([(off, off + ln, p, ln, p + ln)])
                off += ln
            ar = [torch.arange(p, p + ln, device=dev) for p, ln in zip(pfxs, lens)]
            pq = torch.cat(ar).view(1, 1, tot).expand(3, 1, tot).clone()
            cp, hq = self._cp_plan(pfxs, segs), _rbf((1, tot, 128), 0.25)
            return ai, kvf, kvr, cp, hq, pq, _i64(pfxs), tot

        g2_fn = sfm.direct_paged_swa_folded_g2_flash_mla
        g2_p = patch.object(sfm, "direct_paged_swa_folded_g2_flash_mla", wraps=g2_fn)
        c0 = ("zero_copy", [520, 400], [32, 32], 32)
        c1 = ("split", [60, 10, 520], [35, 19, 25], 40)
        for fp8 in (False, True):
            af, _, _, _, mf, _ = _mls(dev, fp8_kv_cache=fp8, **_D["skw"])
            for mode, pfxs, lens, nb in (c0, c1):
                ai, kvf, kvr, cp, hq, pq, ws, tot = _seed(af, mf, pfxs, lens, nb)
                cf = PagedHy4Cache(af, kvf, ai, ws, tot, dev, cp_plan=cp)
                cr = PagedHy4Cache(af, kvr, ai, ws, tot, dev, cp_plan=cp)
                md = cf.get_cp_swa_fold_meta(tot, ratio=4, fold_g=2)["mode"]
                self.assertEqual(md, mode)
                cs = mf.rope.cos_sin(pq, "sliding_attention")
                with g2_p as spy:
                    of, _ = _fcp(mf, hq, pq, cf, cs, {})
                    if mode == "zero_copy":
                        self.assertEqual(spy.call_count > 0, fp8)
                mf.use_flash_mla_decode = False
                or_, _ = _fcp(mf, hq, pq, cr, cs, {})
                mf.use_flash_mla_decode = True
                _ac(of, or_, rtol=3e-2, atol=3e-2)

        a8, lwi, _, _, m8, k8 = _mls(dev, fp8_kv_cache=True, **_D["ikw"])
        ab, _, _, _, mb, kb = _mls(dev, fp8_kv_cache=False, lw=lwi, **_D["ikw"])
        aii = _bpa([400, 350], seq, str(dev))
        hp0, pp0 = _rbf((2, 300, 128), 0.2), _pos3(0, 300, 2, dev)
        z2 = torch.zeros(2, dtype=_I64, device=dev)
        for m, a, k in ((m8, a8, k8), (mb, ab, kb)):
            m.forward(hp0, pp0, cache=PagedHy4Cache(a, k, aii, z2, 300, dev))
        hq4, pq4 = _rbf((2, 40, 128), 0.2), _pos3(300, 40, 2, dev)
        ws4 = _i64([300, 300])
        c8 = PagedHy4Cache(a8, k8, aii, ws4, 40, dev)
        cb = PagedHy4Cache(ab, kb, aii, ws4, 40, dev)
        uf = fmd._upconvert_fp8_kv_to_bf16
        ip8, ipb = c8.indexer_position_ids, cb.indexer_position_ids
        with patch.object(fmd, "_upconvert_fp8_kv_to_bf16", wraps=uf) as spy:
            o8, _ = m8._forward_impl(hq4, pq4, c8, ip8, step_index_cache={})
            self.assertEqual(spy.call_count, 0)
        ob, _ = mb._forward_impl(hq4, pq4, cb, ipb, step_index_cache={})
        self.assertGreater(_cos(o8, ob), 0.997)

        src = torch.randn((4100, 64, 512), dtype=_BF, device=dev)
        oht = torch.empty((32, 4100, 512), dtype=_BF, device=dev)
        sfm._copy_th_to_ht(src[:2048], oht, 0, 32)
        sfm._copy_th_to_ht(src[2048:], oht, 2048, 32)
        self.assertTrue(_eq(oht, src[:, :32, :].transpose(0, 1)))
        mfn = sfm._get_flash_mla_meta_factory()
        if mfn is not None:
            tl = torch.full((4100,), 128, dtype=_I32, device=dev)
            scm, fm_ = {}, sfm._fp8_prefill_sched_meta
            gm = lambda: fm_(mfn, scm, 0, 4096, 4096, 64, 256, 64, tl)
            self.assertIs(gm(), gm())

        ac, _, _, _, mc, _ = _mls(dev, fp8_kv_cache=True, **_D["skw"])
        aic, kvc, _, cpc, hqc, pqc, wsc, _ = _seed(ac, mc, [520], [32], 32)
        cc = PagedHy4Cache(ac, kvc, aic, wsc, 32, dev, cp_plan=cpc)
        cs_, sc = mc.rope.cos_sin(pqc, "sliding_attention"), {}
        o1, _ = _fcp(mc, hqc, pqc, cc, cs_, sc)
        ck = [k for k in sc if type(k) is tuple and k[0] == "swa_fold_g2_compact"]
        self.assertEqual((len(ck), sc[ck[0]][0]), (1, "ok"))
        mk = "_hy4_swa_mark_active_blocks_g2_kernel"
        with patch.object(sfm, mk, side_effect=AssertionError("hit")):
            o2, _ = _fcp(mc, hqc, pqc, cc, cs_, sc)
        self.assertTrue(_eq(o1, o2))

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_fp8_direct_paged_folded_splitkv_dfly_reuse_and_cg(self):
        p8 = fmd._probe_unpatched_native_fp8_with_kvcache()
        if p8 is None or fmd._probe_unpatched_native_sparse() is None:
            self.skipTest("native flash_mla kernels not available")
        dev = torch.device("cuda")
        torch.manual_seed(2026)
        B, S, seq, nb, tw = 2, 6, 64, 140, 64
        kv8, kvd, _ = H.make_fp8_kv_pool_and_deq(dev, nb * seq)
        pm = _rp(nb, 2 * tw)
        tbl = torch.stack([pm[:tw], pm[tw:]]).contiguous()
        c8, cd = (kv8, tbl, seq, nb), (kvd, tbl, seq, nb)
        ends = _i64([3100, 1450])
        o = _ops(B, S, 32, nope=128, v=128, w=0.08, sk=0.1)
        cs_sn, sca = _cs0(S), 192.0**-0.5
        od8 = _dw(o, c8, ends, S, None, None, cs_sn, sic={}, sc=sca)
        odb = _dw(o, cd, ends, S, None, None, cs_sn, sic={}, sc=sca)
        self.assertGreater(_cos(od8, odb), 0.9999)

        hist = torch.full((B, 512), -1, dtype=_I32, device=dev)
        hd = torch.full((B, 512), -1, dtype=_I32, device=dev)
        hist[0, :384], hist[1, :300], hd[:, 0] = _rp(3000, 384), _rp(1400, 300), -2
        esm, o1, or_ = _i64([500, 400]), _sl(o, ss=slice(0, 1)), []
        cs1 = (cs_sn[0][:, :1], cs_sn[1][:, :1])
        for cx in (cd, c8):
            or_.append(_df(o, cx, ends, S, hist, None, cs_sn, sca, {}))
            osd = _df(o, cx, esm, S, hd, None, cs_sn, sca, {})
            ord_ = _dw(o, cx, esm, S, None, 512, cs_sn, sic={}, sc=sca)
            _ac(osd, ord_, rtol=1e-3, atol=1e-3)
            os1 = _df(o1, cx, ends, 1, hist, None, cs1, sca, {})
            self.assertTrue(os1 is not None and torch.isfinite(os1.float()).all())
        self.assertGreater(_cos(or_[1], or_[0]), 0.999)

        def _m1():
            ends.copy_(_i64([2600, 1200]))
            hist[0, :256], hist[1, :200] = _rp(2500, 256), _rp(1100, 200)

        _cg_eq(lambda: _df(o, c8, ends, S, hist, None, cs_sn, sca, {}), _m1)

        torch.manual_seed(2027)
        Bm, s2, nb2, tw2 = 4, 128, 160, 32
        kv82, kvd2, _ = H.make_fp8_kv_pool_and_deq(dev, nb2 * s2)
        tb2 = _rp(nb2, Bm * tw2).view(Bm, tw2).contiguous()
        c82, cd2 = (kv82, tb2, s2, nb2), (kvd2, tb2, s2, nb2)
        os_ = _ops(Bm, S, 64, v=128, w=0.08, sk=0.1)
        oi_ = _ops(Bm, S, 32, v=128, w=0.08, sk=0.1)
        es_, ei_ = _i64([3500, 100, 515, 2200]), _i64([3900, 120, 2100, 3100])
        tkl = torch.randint(0, 4096, (Bm, S, 2048), dtype=_I32, device=dev)
        r_ = [[1, 32, 128, 384, 512, 2048], [10, 20, 30, 40, 50, 60]]
        tkln = _i32(r_ + [[200, 400, 800, 1200, 1600, 2000], [2048] * 6])
        os8 = _dw(os_, c82, es_, S, 512, 512, cs_sn, sic={})
        osb = _dw(os_, cd2, es_, S, 512, 512, cs_sn, sic={})
        self.assertGreater(_cos(os8, osb), 0.999)
        oi8 = _dk(oi_, c82, ei_, tkl, 4096, cs_sn, tkln, {})
        oib = _dk(oi_, cd2, ei_, tkl, 4096, cs_sn, tkln, {})
        self.assertGreater(_cos(oi8, oib), 0.999)
        ri8 = lambda: _dk(oi_, c82, ei_, tkl, 4096, cs_sn, tkln)
        cgib = torch.empty_like(oi8)
        cgi, _ = _cg(lambda: cgib.copy_(ri8()), warmup_fn=ri8)
        for ne, nv in (([120, 3900, 64, 512], 16), ([3800] * Bm, 2048)):
            ei_.copy_(_i64(ne))
            tkln.fill_(nv)
            cgi.replay()
            torch.cuda.synchronize()
            _ac(cgib, ri8(), rtol=0, atol=0)
        hu = torch.full((Bm, 2048), -1, dtype=_I32, device=dev)
        hu[0, :1500], hu[2, :1900] = _rp(3500, 1500, True), _rp(2000, 1900, True)
        ou8 = _df(oi_, c82, ei_, S, hu, 4096, cs_sn, sic={})
        oub = _df(oi_, cd2, ei_, S, hu, 4096, cs_sn, sic={})
        self.assertTrue(torch.isfinite(ou8).all() and _cos(ou8, oub) > 0.999)
        hf = torch.full((2, 4160), -1, dtype=_I32, device=dev)
        hf[0, :3600] = _rp(3700, 3600, True)
        hf[1, :50] = torch.arange(50, device=dev, dtype=_I32)
        ef, oi2 = _i64([3750, 200]), _sl(oi_, sb=slice(0, 2))
        of8 = _df(oi2, (kv82, tb2[:2], s2, nb2), ef, S, hf, 4160, cs_sn, sic={})
        ofb = _df(oi2, (kvd2, tb2[:2], s2, nb2), ef, S, hf, 4160, cs_sn, sic={})
        self.assertTrue(torch.isfinite(of8).all() and _cos(of8, ofb) > 0.999)

    def test_fp8_contracts_padding_and_sched_meta_isolation(self):
        mxq, c8 = fmd._FP8_DECODE_MAX_Q_TOKENS, fmd._choose_fp8_split_kv
        for t, tk, ens, ep in _D["fsp"]:
            pw = fmd.choose_sparse_padded_topk(t, tk, is_fp8_kv=True)
            ns = c8(t, pw)
            self.assertEqual((pw, ns), (ep, ens))
            self.assertTrue(t * ns <= mxq and (pw // ns) % 64 == 0 and pw // ns >= 128)
        for t in (6, 24, 48):
            self.assertLessEqual(t * c8(t, 65536, allow_pad=True), mxq)
        c_p = fmd.choose_sparse_padded_topk
        self.assertEqual(
            (c8(5000, 4096, allow_pad=True), c_p(5000, 2048, is_fp8_kv=True)), (1, 2048)
        )
        if not _CUDA:
            return
        dev = torch.device("cuda")
        bw, br = fmd._build_window_phys_slots, fmd._build_ragged_window_phys_slots
        if fmd._HAS_TRITON:
            t8 = torch.arange(8, dtype=_I32, device=dev)[None]
            for ql in (1, 6):
                en, zq = _i64([419]), torch.zeros(ql, dtype=_I32, device=dev)
                qp = torch.arange(419 - ql, 419, dtype=_I64, device=dev)
                iw, lw_ = bw(en, t8, ql, 512, 419, 128, 128, 8, None, is_fp8_kv=False)
                ir, lr_ = br(
                    en, zq, qp, t8, ql, 512, 419, 128, 128, 8, None, None, False
                )
                exp_s = ((ql, 1, 512), (ql,))
                self.assertEqual((tuple(iw.shape), tuple(lw_.shape)), exp_s)
                self.assertEqual((tuple(ir.shape), tuple(lr_.shape)), exp_s)

        B, S, T, tr = 4, 6, 24, fmd._translate_topk_to_phys_slots
        tbl = torch.arange(B * 16, dtype=_I32, device=dev).view(B, 16)
        tk5, expl = _tkar(512, B, S), _i32([[1, 17, 64, 255, 256, 300]] * B)
        for kvl, tli in (
            (_i64([2000, 1500, 1000, 1200]), expl),
            (_i64([10, 260, 400, 600]), None),
        ):
            ix, lx = tr(tk5, kvl, tbl, 128, 128, 128, 2048, tli, is_fp8_kv=True)
            for t in range(T):
                tl_t = int(lx[t])
                ok = (ix[t, 0, :tl_t] >= 0).all() and (ix[t, 0, tl_t:] == -1).all()
                self.assertTrue(ok)
        tb32 = torch.arange(B * 32, dtype=_I32, device=dev).view(B, 32)
        f4k, tk2 = torch.full((B,), 4096, dtype=_I64, device=dev), _tkar(2048, B, S)
        ixb, lxb = tr(tk2, f4k, tb32, 128, 128, B * 32, 4096, expl, is_fp8_kv=False)
        self.assertEqual((tuple(ixb.shape), tuple(lxb.shape)), ((T, 1, 2048), (T,)))
        self.assertTrue((ixb[0, 0, :2048] >= 0).all())

        calls, sv, sm = [], dict(fmd._FP8_SCHED_META_CACHE), fmd._fp8_sched_meta

        def _fgm(**kw):
            calls.append(kw)
            return SimpleNamespace(have_initialized=True, cfg=len(calls)), None

        cp = lambda v: patch("torch.cuda.is_current_stream_capturing", return_value=v)
        mc_ = fmd._FP8_SCHED_META_CACHE
        try:
            mc_.clear()
            with patch.object(fmd, "_is_sm90", return_value=False):
                with cp(False):
                    me = sm(_fgm, 24, 64, 512, dev, None, None)
                    self.assertIs(me, sm(_fgm, 24, 64, 512, dev, None, None))
                    self.assertEqual(len(calls), 1)
                with cp(True):
                    self.assertIs(me, sm(_fgm, 24, 64, 512, dev, None, None))
                    sm(_fgm, 30, 64, 512, dev, None, None)
                    self.assertNotIn((id(_fgm), 30, 64, 512, dev.index), mc_)
                tlm, scm = torch.ones((24,), dtype=_I32, device=dev), {}
                bk = set(mc_.keys())
                with cp(False):
                    m0 = sm(_fgm, 24, 64, 512, dev, tlm, scm)
                    self.assertIs(m0, sm(_fgm, 24, 64, 512, dev, tlm, scm))
                    self.assertEqual(set(mc_.keys()), bk)
                with cp(True):
                    self.assertIsNot(m0, sm(_fgm, 24, 64, 512, dev, tlm, scm))
        finally:
            mc_.clear()
            mc_.update(sv)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_h64_swa_g2_inplace_chunked_gating_evicted_and_decode_cg(self):
        _need_real(self)
        dev, seq, H_, W_, nb = torch.device("cuda"), 64, 64, 512, 24
        torch.manual_seed(777)
        kvb = torch.cat([_rbf((nb * seq, 512)), _rbf((nb * seq, 64))], -1)
        kvb = kvb.view(nb * seq, 1, 576).contiguous()
        ctxb, sh = _pctx(kvb, nb, seq), _sh(H_)
        kc, _, sink = sh
        dpw = sfm.dispatch_direct_paged_window
        nsp = fmd._probe_unpatched_native_sparse()
        kern, wh = sfm._hy4_swa_folded_inplace_combine_g2_kernel, torch.where

        for T, p0 in ((128, 0), (512, 512)):
            ev, sc = p0 + T, {}
            o, cs = _ops(1, T, H_, sh=sh), _cs0(T)
            qp, ends = torch.arange(p0, ev, dtype=_I64, device=dev)[None], _i64([ev])
            og2 = _g2(o, ctxb, ends, T, W_, min(ev, W_), cs, 2, qp, sc, True)
            oun = _dw(o, ctxb, ends, T, W_, min(ev, W_), cs, 0, qp, {})
            _ac(og2, oun, **_RTOL)
            qa = sfm._prepare_q_abs(o.q_nope, o.q_pe, kc, cs, H_, H_)
            fk = next(k for k in sc if type(k) is tuple and k[0] == "swa_fold_g2")
            slots, tlg, es = sc[fk]
            oc, _, lc = nsp(
                qa.view(T // 2, 128, 576), kvb, slots[:, None], _SC, 512, None, tlg
            )
            lt, kvf = lc.contiguous(), kvb.reshape(-1, 576)
            lth, esf = lt.reshape(T, H_).float(), es.reshape(T).long()
            he, ke = esf >= 0, kvf[esf.clamp_min(0)].float()
            dot = (qa.float() * ke[:, None, :]).sum(-1) * _SC
            se = wh(he[:, None], dot, float("-inf"))
            cv = (lth == lth) & (lth > -1e30) & (lth < 1e20)
            ls, shk = wh(cv, lth, float("-inf")), sink.float().view(1, H_).expand(T, H_)
            m = torch.maximum(torch.maximum(ls, shk), se)
            mok = (m > -1e30) & (m < 1e30)
            ms = wh(mok, m, 0.0)
            ec = wh(cv & mok, torch.exp(ls - ms), 0.0)
            ee = wh(he[:, None] & mok, torch.exp(se - ms), 0.0)
            ek = wh(mok, torch.exp(shk - ms), 0.0)
            id_ = wh(ec + ee + ek > 0.0, 1.0 / (ec + ee + ek), 0.0)
            ocf = wh(cv[:, :, None], oc.view(T, H_, 512).float(), 0.0)
            we = wh(he[:, None], ee * id_, 0.0)[:, :, None]
            rc = ocf * (ec * id_)[:, :, None] + we * ke[:, None, :512]
            refc = rc.to(_BF).transpose(0, 1).contiguous()
            st0, st1 = int(lt.stride(0)), int(lt.stride(1))
            for hs, hi, g2d in ((32, 2, False), (64, 1, False), (32, 1, True)):
                buf = oc.clone().view(T, H_, 512)
                grd = (T, H_ // hs) if g2d else (T,)
                ka = (qa, buf, lt, kvf, kvf, kvf, es, sink, _SC, T // 2, st0, st1)
                kkw = dict(H_TOK=H_, KV_ROW_BF16=576, IS_FP8_KV=False)
                kkw.update(H_SUB=hs, H_ITERS=hi, GRID_2D=g2d, num_warps=4)
                kern[grd](*ka, **kkw)
                _ac(buf.transpose(0, 1), refc, **TOL)

        for tf_, nbf, chk in ((512, 12, False), (8200, (8200 + seq - 1) // seq, True)):
            if chk and sfm._get_native_fp8_with_kvcache() is None:
                continue
            p_k = paged_kernels.pack_mla_kv_fp8
            kv8 = p_k(_rbf((nbf * seq, 512)), _rbf((nbf * seq, 64)))
            ctxf = _pctx(kv8.view(nbf * seq, 1, 656), nbf, seq)
            opf = _ops(1, tf_, H_, sh=sh)
            qpf = torch.arange(tf_, dtype=_I64, device=dev)[None]
            ef, csf = _i64([tf_]), _cs0(tf_)
            runf = lambda al: _g2(opf, ctxf, ef, tf_, W_, W_, csf, al, qpf, {}, True)
            if not chk:
                _ac(runf(2), runf(0), **_RTOL)
            else:
                rf8 = sfm._get_native_fp8_with_kvcache()
                with patch.object(
                    fmd, "_probe_unpatched_native_sparse", return_value=None
                ):
                    oul = runf(0)
                    for l2d in (False, True):
                        cgs = []

                        def _wf(*a, _2d=l2d, **kw):
                            cgs.append(int(a[0].shape[0]))
                            oc_, lc_ = rf8(*a, **kw)
                            if _2d and lc_.dim() == 3:
                                lc_ = lc_[:, :, 0]
                            elif not _2d and lc_.dim() == 2:
                                lc_ = lc_.unsqueeze(-1)
                            return oc_, lc_

                        with patch.object(
                            sfm, "_get_native_fp8_with_kvcache", return_value=_wf
                        ):
                            ogl = runf(2)
                        self.assertEqual(cgs, [4096, 4])
                        _ac(ogl, oul, **_RTOL)

        ag, sa = _ka(**_D["ag"]), []
        mg = Hy4GatedMla(ag, H.make_attn_weights(ag, 0, device=dev), 0, Hy4Rope(ag))
        zbf = lambda shp: torch.zeros(shp, dtype=_BF, device=dev)
        ar = lambda s: torch.arange(s, dtype=_I64, device=dev)

        def _rm(s, ratio=4):
            z = torch.zeros(s, dtype=_I32, device=dev)
            m = torch.ones(s, dtype=torch.bool, device=dev)
            return z, ar(s), ar(s) // ratio, m, True

        gc_ = ((_BF, 512, 0, 0), (_BF, 512, 512, 0), (_BF, 16384, 0, 0))
        gc_ += ((_U8, 512, 0, 2), (_U8, 512, 512, 2))
        with patch.object(
            sfm, "dispatch_direct_paged_window", side_effect=_spy_al(dpw, sa)
        ):
            for dt, sl, pfx, ea in gc_:
                tot, ed = pfx + sl, 576 if dt == _BF else 656
                nbg, h_ = (tot + seq - 1) // seq, sl // 2
                sgs = [[(0, h_, pfx, h_, pfx + h_), (h_, sl, pfx + h_, h_, tot)]]
                pl = self._cp_plan([pfx], sgs)
                fc = SimpleNamespace(ends=_i64([tot]), K_max=tot)
                fc.get_cp_ragged_attn_meta = _rm
                fc.get_cp_swa_fold_meta = lambda s, ratio=4, fold_g=2: {
                    "mode": "zero_copy"
                }
                kp = SimpleNamespace(dtype=dt, seq=seq, row=seq * ed, n_blocks=nbg)
                u = dict(_D["bu"], hidden=zbf((1, sl, 64)))
                u["position_ids"] = _pos3(pfx, sl, 1, dev)
                u["q_pass"], u["q_rot"] = zbf((1, sl, 64, 192)), zbf((1, sl, 64, 64))
                u["gate"], u["cache"], u["cp_plan"] = zbf((1, sl, 64, 256)), fc, pl
                u["cos"], u["sin"] = _cs0(sl)
                u["kv_pool"] = kp
                u["kv_3d"] = torch.zeros((nbg * seq, 1, ed), dtype=dt, device=dev)
                u["hy_table"] = torch.arange(nbg, dtype=_I32, device=dev)[None]
                u["rope_cache"], u["step_index_cache"] = {}, {}
                sa.clear()
                self.assertTrue(mg._try_forward_cp_unified(**u)[2] and sa == [ea])

        torch.manual_seed(808)
        for fp8 in (False, True):
            ae, _, _, _, me, kve = _mls(dev, fp8_kv_cache=fp8, **_D["ekw"])
            kvr, att = _bpc(ae, seq, 16, str(dev)), _bpa([256], seq, str(dev))
            sw = att["swa_kv"]
            sw.kv_cache_kernel_block_id_device[:, :1] = -1
            sw.kv_cache_kernel_block_id = sw.kv_cache_kernel_block_id_device.cpu()
            sg2 = [[(0, 128, 0, 128, 128), (128, 256, 128, 128, 256)]]
            cpe = self._cp_plan([0], sg2)
            he, pe = _rbf((1, 256, 64), 0.25), _pos3(0, 256, 1, dev)
            wse = torch.zeros(1, dtype=_I64, device=dev)
            cfe = PagedHy4Cache(ae, kve, att, wse, 256, dev, cp_plan=cpe)
            self.assertTrue(cfe.swa_needs_cur_kv(0))
            cs_ = me.rope.cos_sin(pe, "sliding_attention")
            uf = me._try_forward_cp_unified
            with patch.object(me, "_try_forward_cp_unified", wraps=uf) as spy:
                ofe, _ = _fcp(me, he, pe, cfe, cs_, {})
                self.assertEqual(spy.call_count, 1)
            me.use_flash_mla_decode = False
            cre = PagedHy4Cache(ae, kvr, att, wse, 256, dev, cp_plan=cpe)
            ore, _ = _fcp(me, he, pe, cre, cs_, {})
            me.use_flash_mla_decode = True
            _ac(ofe, ore, rtol=3e-2, atol=3e-2)

        torch.manual_seed(919)
        Bd, Sd, twd = 4, 6, 32
        nbd = Bd * twd + 16
        td = _rp(nbd, Bd * twd).view(Bd, twd).contiguous()
        opd, csd, ed_ = _ops(Bd, Sd, H_, w=0.04), _cs0(Sd), _i64([128, 512, 1024, 2048])
        kv8d, _, kvbd = H.make_fp8_kv_pool_and_deq(dev, nbd * seq)
        g2f = sfm.direct_paged_swa_folded_g2_flash_mla
        g2p = patch.object(sfm, "direct_paged_swa_folded_g2_flash_mla", wraps=g2f)
        for kvx in (kvbd, kv8d):
            cx = (kvx, td, seq, nbd)
            with g2p as spy:
                og = _g2(opd, cx, ed_, Sd, W_, W_, csd, 2, None, {})
                self.assertEqual(spy.call_count, 1)
            _ac(og, _dw(opd, cx, ed_, Sd, W_, W_, csd, 0, None, {}), **_RTOL)
        c8d = (kv8d, td, seq, nbd)
        rg2 = lambda: _g2(opd, c8d, ed_, Sd, W_, W_, csd, 2)

        def _mg2():
            ed_.copy_(_i64([2000, 64, 514, 1500]))
            td.copy_(td.index_select(0, _i64([3, 1, 0, 2])))

        cgb = _cg_eq(rg2, _mg2)
        _ac(cgb, _dw(opd, c8d, ed_, Sd, W_, W_, csd, 0), **_RTOL)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_direct_paged_topk_nvfp4_upconvert_and_chunked_s_b_parity(self):
        _need_real(self)
        dev, B, H_, seq, tw = torch.device("cuda"), 4, 64, 64, 8
        torch.manual_seed(977)
        nb = B * tw + 4
        tbl = _rp(nb, B * tw).view(B, tw).contiguous()
        p4 = nvfp4_kv_kernels.pack_mla_kv_nvfp4
        u4_ = nvfp4_kv_kernels.unpack_mla_kv_nvfp4
        pk4 = p4(_rbf((nb * seq, 512), 0.2), _rbf((nb * seq, 64), 0.2))
        kv4 = pk4.view(nb * seq, 1, 432).contiguous()
        kvb = u4_(pk4).view(nb * seq, 1, 576).contiguous()
        c4, cb, sh = (kv4, tbl, seq, nb), (kvb, tbl, seq, nb), _sh(H_, 0.04, 0.2)
        tku, opu = _tkar(64, B, 4), _ops(B, 4, H_, g=0.2, sh=sh)
        kvlu, u4 = _i64([120, 90, 110, 80]), fmd._upconvert_nvfp4_kv_to_bf16
        with patch.object(fmd, "_upconvert_nvfp4_kv_to_bf16", wraps=u4) as spy:
            o4 = _dk(opu, c4, kvlu, tku, 120)
            self.assertEqual(spy.call_count, 1)
        _ac(o4, _dk(opu, cb, kvlu, tku, 120), **_RTOL)
        kvlc = _i64([480, 420, 460, 400])
        for sc_ in (4, 1):
            tkc, opc = _tkar(64, B, sc_), _ops(B, sc_, H_, g=0.2, sh=sh)
            cs_sn, tr = _cs0(sc_), torch.ones(B * sc_, dtype=torch.bool, device=dev)
            tr[0] = False
            with patch.object(fmd, "_DIRECT_PAGED_WINDOW_MAX_ELEMS", 288 * 128):
                oc = _dk(opc, c4, kvlc, tkc, 480, cs_sn, tr=tr)
            or_ = _dk(opc, cb, kvlc, tkc, 480, cs_sn, tr=tr)
            self.assertEqual(float(oc.view(B * sc_, -1)[0].abs().max()), 0.0)
            _ac(oc, or_, **_RTOL)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    @torch.inference_mode()
    def test_p2a_t96_t192_dfly_b32_and_swa_s6_decode(self):
        _need_real(self)
        dev, rope, H_ = torch.device("cuda"), Hy4Rope(_ka()), 32
        torch.manual_seed(2028)
        sh, kvi = _sh(H_, 0.04, 0.3), _rbf((4096, 1, 576), 0.15)
        for bi, si, ens in ((16, 6, 1), (32, 6, 2)):
            ti = bi * si
            self.assertEqual(fmd._choose_split_kv(ti, 2048), ens)
            o = _ops(bi, si, H_, g=0.3, sh=sh)
            p_ = torch.arange(100, 100 + si, device=dev)[None].expand(bi, si)
            cs = rope.cos_sin(p_.contiguous(), "indexed_attention")
            idx = torch.randint(0, 4096, (ti, 1, 2048), dtype=_I32, device=dev)
            tl = torch.full((ti,), 2048, dtype=_I32, device=dev)
            kvl = torch.full((bi,), 2048, dtype=_I64, device=dev)
            tl[:si], idx[:si, 0, 1200:] = 1200, -1
            rf = lambda: _fmd_ov(o, kvi, kvl, si, idx, tl, cs)
            og = rf()
            with patch.object(fmd, "_choose_split_kv", return_value=1):
                _ac(og, rf(), rtol=1.5e-2, atol=1.5e-2)
            _cg_eq(rf, lambda: o.q_nope.normal_(0, 0.15))

        Bd, Sd, seqd, tkd = 32, 6, 128, 2048
        nbd = Bd * 32
        ctxd = _pctx(_rbf((nbd * seqd, 1, 576), 0.15), nbd, seqd, Bd)
        endsd = torch.full((Bd,), 3600, dtype=_I64, device=dev)
        histd = torch.full((Bd, tkd), -1, dtype=_I32, device=dev)
        endsd[0], endsd[1], endsd[2] = 500, 6, 1200
        histd[0, 0], histd[2, 0] = -2, -3
        histd[1, :10] = torch.arange(10, dtype=_I32, device=dev)
        for bi in range(3, Bd):
            histd[bi, :1800] = _rp(3500, 1800, True)
        opd = _ops(Bd, Sd, H_, g=0.3, sh=sh)
        csd = rope.cos_sin(_epos(endsd, Sd), "indexed_attention")
        rd = lambda sc: _df(opd, ctxd, endsd, Sd, histd, tkd, csd, sic=sc)
        od = rd({})
        with patch.object(fmd, "_probe_unpatched_native_sparse", return_value=None):
            _ac(od, rd({}), rtol=1.5e-2, atol=1.5e-2)
        _cg_eq(lambda: rd(None), lambda: opd.q_nope.normal_(0, 0.15))

        sa = _ka(**_D["sa"])
        smod = Hy4GatedMla(sa, H.make_attn_weights(sa, 0, device=dev), 0, Hy4Rope(sa))
        skv, st6, seen = _bpc(sa, 64, 20, str(dev)), _i64([200, 300]), []
        c6 = PagedHy4Cache(sa, skv, _bpa([206, 306], 64, str(dev)), st6, 6, dev)
        sp = _spy_al(smod._dispatch_window, seen, -1)
        with patch.object(smod, "_dispatch_window", side_effect=sp):
            smod(_rbf((2, 6, 64), 0.1), _t3(st6, 6), c6)
        self.assertEqual(seen, [0])


if __name__ == "__main__":
    unittest.main()
