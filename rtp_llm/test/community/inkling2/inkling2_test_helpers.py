"""Shared reference math, cache/input builders, and CG helpers for Inkling-2 tests."""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.inkling2 import attention as _att

BF16, F32, I32, FP8 = torch.bfloat16, torch.float32, torch.int32, torch.float8_e4m3fn
_EPS = _att.DEFAULT_RMS_NORM_EPS
_FP4_TH = ((0.25, 1), (0.75, 0), (1.25, 1), (1.75, 0), (2.5, 1), (3.5, 0), (5.0, 1))
i32 = lambda vals, dev="cuda": torch.tensor(vals, dtype=I32, device=dev)
cu_lens = lambda lens, dev="cuda": i32([0, *itertools.accumulate(map(int, lens))], dev)
_f32_ = lambda sh, d, s, g: torch.randn(sh, device=d, dtype=F32, generator=g) * s
f32 = lambda sh, dev="cuda", s=1.0, gen=None: _f32_(sh, dev, s, gen)
bf16 = lambda sh, dev="cuda", s=1.0, gen=None: _f32_(sh, dev, s, gen).to(BF16)
cos_sim = lambda a, b: error_metrics(a, b)[1]
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_kv = lambda kw, k, d: kw[k] if k in kw else d
ref_unweighted_rmsnorm = lambda x, eps=_EPS: ref_t5_rmsnorm(x, None, eps, x.dtype)
_pad_bt = lambda b, d: i32([r + [0] * (max(map(len, b)) - len(r)) for r in b], d)
_rn = lambda s, sd: torch.randn(s, generator=torch.Generator().manual_seed(sd))
_rw = lambda e, o, i, d, s, sd: (_rn((e, o, i), sd) * s).to(d)
_p4 = lambda *a: pack_synthetic_nvfp4(_rw(*a))
_p8 = lambda *a: pack_synthetic_mxfp8(_rw(*a))
make_synthetic_nvfp4_weights = lambda e, o, i, d, std=0.02, seed=0: _p4(
    e, o, i, d, std, seed
)
make_synthetic_mxfp8_weights = lambda e, o, i, d, std=0.02, seed=0: _p8(
    e, o, i, d, std, seed
)
_eb = lambda s, d: torch.empty(s, dtype=BF16, device=d)
_ksh = lambda n, k, b, d, l: (n, 2, k, b, d) if l == "HND" else (n, 2, b, k, d)
_urms = lambda x: (x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)).to(BF16)
unit_rms_input = lambda t, h, dev, seed: _urms(_rn((t, h), seed).to(dev))
make_paged_kv_pool = lambda n, k, b, d, v, layout="HND": _eb(
    _ksh(n, k, b, d, layout), v
)
_rp = lambda n, s: torch.randperm(n, generator=torch.Generator().manual_seed(s)) + 1
_sbt = (
    lambda b, m, t, d, s: _rp(t - 1, s)[: b * m].reshape(b, m).to(dtype=I32, device=d)
)
make_scrambled_block_table = lambda b, m, tot, dv, seed=123: _sbt(b, m, tot, dv, seed)
_NF, _AL = _att.DEFAULT_LOG_SCALING_N_FLOOR, _att.DEFAULT_LOG_SCALING_ALPHA
_AD_K = "head_dim d_rel sliding_window_size rel_extent qk_l2_clip_threshold"
_AD_K += " rel_l2_clip_threshold log_scaling_n_floor log_scaling_alpha"
_AD_V = [_att.DEFAULT_HEAD_DIM, _att.DEFAULT_D_REL, _att.DEFAULT_SLIDING_WINDOW_SIZE]
_AD_V += [_att.DEFAULT_REL_EXTENT, _att.DEFAULT_QK_L2_CLIP_THRESHOLD]
_AD_V += [_att.DEFAULT_REL_L2_CLIP_THRESHOLD, _NF, _AL]
_ATT_DEF = _dz(_AD_K, _AD_V)


def error_metrics(actual, expected):
    a, e = actual.detach().float().reshape(-1), expected.detach().float().reshape(-1)
    if a.numel() == 0:
        return 0.0, 1.0, 0.0
    diff, den = (a - e).abs(), float(a.norm().item() * e.norm().item())
    cos = float(torch.dot(a, e).item() / den) if den > 0.0 else 1.0
    return float(diff.max().item()), cos, float(diff.mean().item())


def bf16_max_ulp(actual, expected):
    if actual.dtype != BF16 or expected.dtype != BF16 or actual.numel() == 0:
        return 0
    a, e = actual.float().reshape(-1), expected.float().reshape(-1)
    f = lambda x: torch.where(x < 0, -0x8000 - x, x)
    to_o = lambda t: f(t.reshape(-1).view(torch.int16).to(I32))
    sig = (a.abs() >= 1e-4) | (e.abs() >= 1e-4)
    return (
        int((to_o(actual) - to_o(expected)).abs()[sig].max().item()) if sig.any() else 0
    )


def assert_close_metrics(name, actual, expected, max_abs_tol=1.5e-2, cos_tol=0.9999):
    assert not torch.isnan(actual).any() and not torch.isinf(actual).any(), f"[{name}]"
    ma, cos, _ = error_metrics(actual, expected)
    msg = f"[{name}] max={ma:.5f}>{max_abs_tol} cos={cos:.7f}<{cos_tol}"
    assert ma <= max_abs_tol and cos >= cos_tol, msg
    return ma, cos


def ref_t5_rmsnorm(x, weight=None, eps=_EPS, out_dtype=None):
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    y = y * weight.float() if weight is not None else y
    return y.to(out_dtype or (x.dtype if weight is None else weight.dtype))


def ref_l2_clip(x, th, eps=_EPS):
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (th / (n + eps)).clamp(max=1.0)).to(x.dtype)


def ref_log_scale(x, pos, n_floor=_NF, alpha=_AL):
    r = ((pos + 1).float() / float(n_floor)).clamp(min=1.0)
    return (x.float() * (1.0 + alpha * torch.log(r))[..., None, None]).to(x.dtype)


def ref_block_attn_res(states_mth, queries, norm_weights=None, **kw):
    eps, nv = _kv(kw, "eps", _EPS), _kv(kw, "normalize_values", True)
    odt = _kv(kw, "out_dtype", None)
    st = states_mth.transpose(0, 1).unsqueeze(0).float()
    sn = ref_unweighted_rmsnorm(st, eps=eps)
    vals, H = (sn if nv else st), st.shape[-1]
    q = queries.float().unsqueeze(0) if queries.ndim == 1 else queries.float()
    Q = q.shape[0]
    qe = q.view(1, 1, Q, H).expand(1, st.shape[1], Q, H)
    sc = torch.matmul(qe, sn.transpose(2, 3)) * (H**-0.5)
    out = torch.matmul(F.softmax(sc, dim=-1, dtype=F32), vals)
    out = out.squeeze(0).transpose(0, 1).contiguous()
    if norm_weights is None:
        return out.to(odt or F32)
    nw = norm_weights.unsqueeze(0) if norm_weights.ndim == 1 else norm_weights
    dt = odt or nw.dtype
    return torch.stack([ref_t5_rmsnorm(out[i], nw[i], eps, dt) for i in range(Q)])


def ref_message_gate(h, m, down_w, forget_w, gain_w, norm_weight=None, **kw):
    eps, odt = _kv(kw, "eps", _EPS), _kv(kw, "out_dtype", None)
    hf, mf = h.float(), m.float()
    hn, mn = ref_unweighted_rmsnorm(hf, eps), ref_unweighted_rmsnorm(mf, eps)
    z = F.linear(torch.cat([hn, mn], dim=-1).to(down_w.dtype), down_w).float()
    fg = torch.tanh(F.linear(z, forget_w.float()))
    gn = torch.tanh(F.linear(z, gain_w.float()))
    out = (1.0 - fg) * hf + gn * mf
    if norm_weight is None:
        return out.to(odt or F32)
    return ref_t5_rmsnorm(out, norm_weight, eps, odt or norm_weight.dtype)


def ref_static_sconv(x, w, init_state=None):
    S, D, xf = x.shape[0], x.shape[1], x.float()
    x_cd = xf.transpose(0, 1).unsqueeze(0)
    if init_state is not None:
        ctx = torch.cat([init_state.float().transpose(0, 1).unsqueeze(0), x_cd], -1)
        conv = F.conv1d(ctx, w.float(), bias=None, padding=0, groups=D)
        st = ctx[0, :, -3:].transpose(0, 1).to(x.dtype)
    else:
        conv = F.conv1d(x_cd, w.float(), bias=None, padding=3, groups=D)[..., :S]
        st = F.pad(x_cd, (3, 0))[0, :, -3:].transpose(0, 1).to(x.dtype)
    return ((conv.squeeze(0).transpose(0, 1) + xf) / math.sqrt(5.0)).to(x.dtype), st


def ref_dynamic_sconv(x, dyn_in, static_w, weight_proj, num_kv_heads, init_state=None):
    S, D_kv = x.shape
    hd = D_kv // num_kv_heads
    dw = F.linear(dyn_in.to(weight_proj.dtype), weight_proj).float()
    w = static_w.float().T.view(num_kv_heads, hd, 4) + dw.view(1, S, num_kv_heads, 1, 4)
    xf = x.float()
    ctx = xf.transpose(0, 1).unsqueeze(0)
    if init_state is not None:
        ctx = torch.cat([init_state.float().transpose(0, 1).unsqueeze(0), ctx], -1)
    padded = F.pad(ctx, (3, 0))[..., -(S + 3) :]
    st = padded[0, :, -3:].transpose(0, 1).to(x.dtype)
    win = padded.unfold(-1, 4, 1).flip(-1).transpose(1, 2)
    win = win.reshape(1, S, num_kv_heads, hd, 4)
    y = ((win * w).sum(-1).reshape(1, S, D_kv) + xf.unsqueeze(0)) / 3.0
    return y.squeeze(0).to(x.dtype), st


def ref_inkling2_attention(
    q_h, k_h, v_h, positions, weights, *, num_heads, num_kv_heads, is_local, **kw
):
    hd, d_rel, swa, re_, qth, rth, nf, al = [_kv(kw, k, v) for k, v in _ATT_DEF.items()]
    eps, cq = _kv(kw, "rms_norm_eps", _EPS), _kv(kw, "chunk_q", 512)
    k_sc, v_sc = _kv(kw, "k_sconv", None), _kv(kw, "v_sconv", None)
    S, gqa, sc0 = q_h.shape[0], num_heads // num_kv_heads, hd**-0.5
    ln = lambda x, k: F.linear(x, weights[k])
    q, k, v = ln(q_h, "wq_du"), ln(k_h, "wk_dv"), ln(v_h, "wv_dv")
    r, gate, sinks = ln(q_h, "wr_du"), ln(q_h, "gate_attn"), ln(q_h, "attn_sink_proj")
    k, v = (k_sc(k) if k_sc is not None else k), (v_sc(v) if v_sc is not None else v)
    q, r = q.view(S, num_heads, hd), r.view(S, num_heads, d_rel)
    k, v = k.view(S, num_kv_heads, hd), v.view(S, num_kv_heads, hd)
    q = ref_l2_clip(q.float() * weights["q_l2_clip_scale"].float(), qth, eps)
    r = ref_l2_clip(r.float() * weights["rel_l2_clip_scale"].float(), rth, eps)
    q, r = q.to(q_h.dtype), r.to(q_h.dtype)
    if not is_local:
        q, r = ref_log_scale(q, positions, nf, al), ref_log_scale(r, positions, nf, al)
    k, v = ref_l2_clip(k, qth, eps), ref_unweighted_rmsnorm(v, eps)
    rel_t = torch.matmul(r, weights["rel_logits_proj"]).transpose(0, 1)
    k_rep = k.transpose(0, 1).repeat_interleave(gqa, dim=0)
    v_rep = v.transpose(0, 1).repeat_interleave(gqa, dim=0)
    q_t, sinks_t = q.transpose(0, 1), sinks.transpose(0, 1).unsqueeze(-1)
    o_raw_c, lse_c, o_sink_c, kt = [], [], [], k_rep.float().transpose(-1, -2)
    for q0 in range(0, S, cq):
        q1 = min(q0 + cq, S)
        dist = positions[q0:q1, None] - positions[None, :]
        sc = torch.matmul(q_t[:, q0:q1].float(), kt) * sc0
        gidx = dist.clamp(0, re_ - 1).unsqueeze(0).expand(num_heads, -1, -1)
        rb = rel_t[:, q0:q1].float().gather(-1, gidx)
        bias = rb.masked_fill((dist < 0) | (dist >= re_), 0.0)
        mask = (dist < 0) | (dist >= swa) if is_local else (dist < 0)
        sc = (sc + bias).masked_fill(mask.unsqueeze(0), float("-inf"))
        lse_c.append(torch.logsumexp(sc, dim=-1).transpose(0, 1))
        pr = torch.softmax(sc, dim=-1)
        o_raw_c.append(torch.matmul(pr, v_rep.float()).transpose(0, 1))
        cat_sc = torch.cat([sc, sinks_t[:, q0:q1].float()], dim=-1)
        ps = torch.softmax(cat_sc, dim=-1)[..., :-1].to(q_h.dtype)
        o_sink_c.append(torch.matmul(ps, v_rep).transpose(0, 1))
    os_ = torch.cat(o_sink_c, 0).reshape(S, num_heads * hd).float()
    og = (os_ * torch.sigmoid(gate.float())).to(q_h.dtype)
    return ln(og, "wo_ud"), torch.cat(o_raw_c), torch.cat(lse_c)


def pack_synthetic_nvfp4(w_f32):
    e, n, k = w_f32.shape
    amax = w_f32.abs().amax(dim=(1, 2)).clamp(min=1e-4)
    denom = torch.tensor([2688.0], dtype=F32, device=w_f32.device)
    vb = (w_f32 * (2688.0 / amax.view(-1, 1, 1))).view(e, n, k // 16, 16)
    scale = (vb.abs().amax(dim=-1) / 6.0).clamp(max=448.0).to(FP8)
    sf = scale.to(F32).unsqueeze(-1)
    u = torch.where(sf > 0, vb / sf.clamp(min=1e-30), 0.0)
    ax = u.abs()
    mag = sum(((ax > th) if st else (ax >= th)).to(torch.uint8) for th, st in _FP4_TH)
    code = torch.where((u < 0) & (mag != 0), mag | 8, mag).view(e, n, k // 2, 2)
    packed = (code[..., 0] & 0x0F) | ((code[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale.contiguous(), amax.contiguous(), denom


def pack_synthetic_mxfp8(w_f32):
    e, n, k = w_f32.shape
    wb = w_f32.view(e, n, k // 32, 32)
    bmax = wb.abs().amax(dim=-1)
    bits = (bmax / 448.0).clamp(min=1e-30).view(I32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(I32)
    exp = torch.where(bmax > 0, exp.clamp(1, 253), torch.full_like(exp, 127))
    w_fp8 = (wb / (exp << 23).view(F32).unsqueeze(-1)).to(FP8).view(e, n, k)
    return w_fp8.contiguous(), exp.to(torch.uint8).contiguous()


class MockTaggedKVCache:
    def __init__(self, **kw):
        from rtp_llm.models.inkling2 import kv_cache as ikv
        from rtp_llm.ops.compute_ops import LayerKVCache

        nl, bs = int(kw["num_layers"]), int(kw["block_size"])
        hkv, hd, H = kw["local_kv_heads"], kw["head_dim"], kw["hidden_size"]
        nb, dev, mtp = kw["num_blocks"], kw["device"], _kv(kw, "mtp_mode", False)
        self.layer_count, self._block_size, self._mtp_mode = nl, bs, mtp
        full, swa, sct = ikv.FULL_KV_TAG, ikv.SWA_KV_TAG, ikv.SCONV_STATE_TAG
        self._sconv_tag, self._layers = sct, {}
        self.group_tags = [full, sct] if mtp else [swa, full, sct]
        ee = ikv.sconv_state_entry_elems(hkv, hd, H)
        sc_w = 0 if mtp else 3 * ee + _kv(kw, "state_tail_pad", 0)
        loc = _kv(kw, "local_layer_ids", None) or set()
        pmap = _kv(kw, "physical_idx_by_logical", None) or list(range(nl))
        z = lambda sh: torch.zeros(sh, dtype=BF16, device=dev)
        for lid in range(nl):
            kt = full if (mtp or pmap[lid] not in loc) else swa
            ksh, ssh = (nb, 2, hkv, bs, hd), ((nb, bs, H) if mtp else (nb, sc_w))
            self._layers[(lid, kt)] = LayerKVCache(z(ksh), bs, lid, kt)
            self._layers[(lid, sct)] = LayerKVCache(z(ssh), bs, lid, sct)

    def get_entries_per_block(self, tag):
        return self._block_size if (self._mtp_mode and tag == self._sconv_tag) else 0

    getEntriesPerBlock = get_entries_per_block
    getKernelSeqSizePerBlock = lambda self, _tag: self._block_size
    get_layer_cache = lambda self, lid, tag="": self._layers[(lid, tag)]

    def get_layer_cache_groups(self, lid):
        return [v for (l_, _), v in self._layers.items() if l_ == lid]

    def clone_buffers(self):
        return {k: v.kv_cache_base.clone() for k, v in self._layers.items()}

    def restore_buffers(self, snap):
        for k, b in snap.items():
            self._layers[k].kv_cache_base.copy_(b)


def make_target_cache(mc, cfg, dev, num_blocks=32, state_tail_pad=0):
    from rtp_llm.models.inkling2.desc import get_inkling2_logical_schedule

    sched, ac = get_inkling2_logical_schedule(mc), mc.attn_config
    ks = "num_layers local_kv_heads head_dim hidden_size num_blocks block_size device"
    ks += " local_layer_ids physical_idx_by_logical state_tail_pad"
    vs = [int(cfg["num_logical_layers"]), int(ac.kv_head_num), int(ac.size_per_head)]
    vs += [int(mc.hidden_size), num_blocks, int(ac.tokens_per_block), dev]
    vs += [{int(i) for i in cfg["local_layer_ids"]}, [s.physical_idx for s in sched]]
    return MockTaggedKVCache(**_dz(ks, vs + [state_tail_pad]))


def build_py_attn_inputs(tags, *, is_prefill, block_table, **kw):
    from rtp_llm.ops.compute_ops import PyAttentionInputs

    out, tv = {}, _kv(kw, "is_target_verify", False)
    cg, sb = _kv(kw, "is_cuda_graph", False), _kv(kw, "set_block_id", True)
    for tag in tags:
        ai = PyAttentionInputs()
        ai.is_prefill, ai.is_target_verify = is_prefill, tv
        if cg:
            ai.is_cuda_graph = True
        v = _kv(kw, "total_tokens", None)
        if v is not None:
            ai.total_tokens = int(v)
        v = _kv(kw, "cu_seqlens", None)
        if v is not None:
            ai.cu_seqlens_device = v
        v = _kv(kw, "input_lengths", None)
        if v is not None:
            ai.input_lengths = v
        v = _kv(kw, "prefix_lengths", None)
        if v is not None:
            ai.prefix_lengths = v
        v = _kv(kw, "seq_lens_plus_1", None)
        if v is not None:
            ai.sequence_lengths_plus_1_device = v
        v = _kv(kw, "cp_info", None)
        if v is not None:
            ai.context_parallel_info = v
        if sb:
            ai.kv_cache_block_id_device = block_table
        ai.kv_cache_kernel_block_id_device = block_table
        out[tag] = ai
    return out


def build_py_model_inputs(attn_inputs, **kw):
    from rtp_llm.ops.compute_ops import PyModelInputs, PyMultimodalInputs

    mi = PyModelInputs()
    mi.attention_inputs = attn_inputs
    v = _kv(kw, "input_ids", None)
    if v is not None:
        mi.input_ids = v
    v = _kv(kw, "input_hiddens", None)
    if v is not None:
        mi.input_hiddens = v
    mf, ml = _kv(kw, "mm_features", None), _kv(kw, "mm_locs", None)
    if mf is not None and ml is not None:
        mm = PyMultimodalInputs()
        mm.multimodal_features, mm.mm_features_locs = mf, ml
        mi.multimodal_inputs = mm
    return mi


def build_prefill_inputs(token_seqs, block_tables, prefix_lens, tags, device, **kw):
    flat_ids = torch.cat(token_seqs, dim=0).to(device=device, dtype=I32)
    lens = [int(s.numel()) for s in token_seqs]
    ak = "is_prefill block_table total_tokens cu_seqlens input_lengths prefix_lengths"
    av = [True, _pad_bt(block_tables, device), int(flat_ids.numel())]
    av += [cu_lens(lens, device), i32(lens, "cpu")]
    av += [i32(prefix_lens or [0] * len(lens), "cpu")]
    ai = build_py_attn_inputs(tags, **_dz(ak, av))
    return build_py_model_inputs(ai, input_ids=flat_ids, **kw)


def build_decode_inputs(token_ids, kv_lens_plus1, block_tables, tags, device, **kw):
    flat_ids, tv = i32(token_ids, device), _kv(kw, "is_target_verify", False)
    vpl, vql = _kv(kw, "verify_prefix_lens", None), _kv(kw, "verify_q_lens", None)
    ak = "is_prefill is_target_verify block_table total_tokens"
    ak += " prefix_lengths input_lengths seq_lens_plus_1"
    av = [False, tv, _pad_bt(block_tables, device), int(flat_ids.numel())]
    av += [i32(vpl, "cpu") if tv and vpl else None]
    av += [i32(vql, "cpu") if tv and vql else None]
    av += [None if tv else i32(kv_lens_plus1, device)]
    ai = build_py_attn_inputs(tags, **_dz(ak, av))
    return build_py_model_inputs(ai, input_ids=flat_ids)


def assert_cudagraph_replay(step_fn, mutate_fn, read_outputs_fn, **kw):
    nr, wu = _kv(kw, "num_replays", 10), _kv(kw, "warmup", 3)
    rf, ef = _kv(kw, "reset_before_step_fn", None), _kv(kw, "eager_fn", None)
    lbl, sync = _kv(kw, "label", "CG"), torch.cuda.synchronize
    rst = lambda: rf() if rf is not None else None
    [rst() or step_fn() for _ in range(wu)]
    sync(), rst()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step_fn()
    sync(), rst()
    for r in range(nr):
        mutate_fn(r), g.replay(), sync()
        go = [t.clone() for t in read_outputs_fn()]
        if ef is not None:
            eo = list(ef(r))
        else:
            step_fn(), sync()
            eo = list(read_outputs_fn())
        assert all(torch.equal(a, b) for a, b in zip(go, eo)), f"{lbl} replay {r}"
    g.reset()
