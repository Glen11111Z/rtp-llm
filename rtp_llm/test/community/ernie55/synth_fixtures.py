"""Shared synthetic model fixtures, weight builders, and reference oracles for ERNIE-5.5."""

from __future__ import annotations

import math
import socket
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.utils.model_weight import W

_BF, _F32, _F64 = torch.bfloat16, torch.float32, torch.float64
_I32, _I64, _F8 = torch.int32, torch.long, torch.float8_e4m3fn
_ga, _sa = object.__getattribute__, object.__setattr__
_g = lambda seed, dev="cpu": torch.Generator(device=dev).manual_seed(seed)
_wp = lambda k: (_ga(ErnieW, f"ernie_{k}_w"), _ga(ErnieW, f"ernie_{k}_s"))


def _rbf(sh, sc, g, dev):
    return (torch.randn(tuple(sh), generator=g) * sc).to(dtype=_BF, device=dev)


def _pick(src, pairs):
    out = {}
    for p in pairs.split():
        k, s = p.split(":") if ":" in p else (p, p)
        out[k] = _ga(src, s)
    return out


def cosine_sim(a, b):
    af, bf = a.detach().reshape(-1).to(_F64), b.detach().reshape(-1).to(_F64)
    den = af.norm() * bf.norm()
    return 1.0 if den.item() == 0.0 else float((torch.dot(af, bf) / den).item())


def rel_l2(a, b):
    af, bf = a.detach().reshape(-1).to(_F64), b.detach().reshape(-1).to(_F64)
    return float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def bf16_ordered_int(t):
    bits = t.contiguous().view(torch.uint16).to(_I32)
    return torch.where(bits >= 0x8000, 0x8000 - bits, bits)


def triton_cache_size(kernel_fn):
    return sum(len(cache) for cache, *_ in kernel_fn.device_caches.values())


def ref_sigmoid_gate_mul(z, gate):
    return (z * torch.sigmoid(gate.float()).to(_BF)).to(_BF)


def ref_vha_inv_rope(o, vha_mix=None, freqs_row=None, nope_dim=448):
    y = o.float()
    if vha_mix is not None:
        y = torch.einsum("gh,thd->tgd", vha_mix.float(), y)
    if freqs_row is not None:
        tl = y[..., nope_dim:].reshape(*y.shape[:-1], -1, 2).contiguous()
        c = torch.view_as_complex(tl) * freqs_row.unsqueeze(1).conj()
        y = torch.cat([y[..., :nope_dim], torch.view_as_real(c).flatten(-2)], dim=-1)
    return y.to(_BF)


def quant_fp8(w_f32, device=None):
    dev, sh = w_f32.device if device is None else device, w_f32.shape
    n, k = int(sh[-2]), int(sh[-1])
    nb, kb = math.ceil(n / 128), math.ceil(k / 128)
    b = int(math.prod(sh[:-2])) if len(sh) > 2 else 1
    w = w_f32.to(device=dev, dtype=_F32).reshape(b, n, k)
    if nb * 128 != n or kb * 128 != k:
        w = F.pad(w, (0, kb * 128 - k, 0, nb * 128 - n))
    wv = w.reshape(b, nb, 128, kb, 128)
    sf = torch.exp2(torch.ceil(torch.log2(wv.abs().amax((2, 4)).clamp_min(1e-4) / 448)))
    wq = (wv / sf[:, :, None, :, None]).clamp(-448.0, 448.0).to(_F8)
    wq = wq.reshape(b, nb * 128, kb * 128)[:, :n, :k].reshape(sh).contiguous()
    return wq, sf.float().reshape((*sh[:-2], nb, kb)).contiguous()


def mk_fp8(out_dim, in_dim, seed, device, std=None, *, low_rank=True):
    g, s = _g(seed), (1.0 / math.sqrt(in_dim)) if std is None else std
    if low_rank:
        rk = min(64, out_dim, in_dim)
        u = torch.randn(out_dim, rk, generator=g)
        v = torch.randn(rk, in_dim, generator=g)
        w = 0.5 * torch.randn(out_dim, in_dim, generator=g)
        w = (w + (0.866 / math.sqrt(rk)) * (u @ v)) * s
    else:
        w = torch.randn(out_dim, in_dim, generator=g) * s
    return quant_fp8(w, device)


def mk_fp8_ue8m0(shape, seed, device="cuda", scale_std=0.04):
    g, b = _g(seed, device), int(math.prod(shape[:-2])) if len(shape) > 2 else 1
    sh3 = (b, int(shape[-2]), int(shape[-1]))
    wq, sf = quant_fp8(torch.randn(sh3, device=device, generator=g) * scale_std)
    s_sh = (*shape[:-2], sf.shape[-2], sf.shape[-1])
    return wq.reshape(shape).contiguous(), sf.reshape(s_sh).contiguous()


def mk_fp8_pair(out_dim, in_dim, seed, device):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(out_dim, in_dim, generator=g) * 0.06).to(_F8)
    sh = (math.ceil(out_dim / 128), math.ceil(in_dim / 128))
    sc = 2.0 ** torch.randint(-3, 1, sh, generator=g).float()
    return w.to(device), sc.to(device)


def mk_expert_stack(e_num, out_dim, in_dim, seed, device):
    ps = [mk_fp8_pair(out_dim, in_dim, seed + e * 7, device) for e in range(e_num)]
    return torch.stack([p[0] for p in ps], 0), torch.stack([p[1] for p in ps], 0)


def mk_mxfp4_expert_stack(e_num, out_dim, in_dim, seed, device):
    from rtp_llm.models_py.kernels.cuda import quant_layouts as ql

    w = torch.randn(e_num, out_dim, in_dim, generator=_g(seed)) / math.sqrt(in_dim)
    pk, sf = ql.quantize_moe_weight_to_fp4_ue8m0(w.to(dtype=_BF, device=device), 32)
    return pk.contiguous(), sf.to(torch.float8_e8m0fnu).contiguous()


def dequant_experts(w, s, dtype):
    if w.dtype == torch.int8 and s is not None:
        from rtp_llm.models_py.kernels.cuda.quant_layouts import dequantize_fp4_weight

        es = [dequantize_fp4_weight(w[e], s[e]).to(dtype) for e in range(w.shape[0])]
        return torch.stack(es, 0)
    if w.dtype in (_F8, torch.float8_e5m2) and s is not None:
        _e, n, k = w.shape
        sc = s.repeat_interleave(128, 1)[:, :n, :].repeat_interleave(128, 2)[:, :, :k]
        return (w.to(_F32) * sc).to(dtype)
    return w.to(dtype)


def fwht_fp32(x):
    dim = int(x.shape[-1])
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
    nb, sh = int(math.log2(dim)), x.shape
    y = x.to(_F32).reshape(-1, *([2] * nb))
    for bit in range(nb):
        ax = bit + 1
        a, b = y.select(ax, 0), y.select(ax, 1)
        y = torch.stack((a + b, a - b), dim=ax)
    return (y.reshape(sh) * (dim**-0.5)).contiguous()


def d_indexer_hadamard_fp32_ref(
    q_idx,
    k_idx,
    head_weights,
    positions,
    cu_seqlens_q,
    q_freqs_cis=None,
    k_freqs_cis=None,
    *,
    cu_seqlens_kv=None,
    window_size=128,
    topk=2048,
    score_scale=128.0**-0.5,
    return_scores=False,
):
    from rtp_llm.models_py.modules.ernie55.sparse_attn import sparse_mla_dispatch as smd

    nq, nk = int(q_idx.shape[0]), int(k_idx.shape[0])
    nd, dev = int(cu_seqlens_q.numel()) - 1, q_idx.device
    kp = smd._align_sparse_k(int(topk) + int(window_size), dev)
    oi = torch.full((nq, 1, kp), -1, dtype=_I32, device=dev)
    tl = torch.zeros((nq,), dtype=_I32, device=dev)
    if nq == 0 or nd == 0 or nk == 0:
        es = torch.empty((nq, nk), dtype=_F32, device=dev)
        return (oi, tl, es) if return_scores else (oi, tl)

    def _rp(x, fc):
        if fc is None:
            return x.float()
        xf, fr = x.to(_F32), torch.view_as_real(fc)
        c, s = fr[..., 0], fr[..., 1]
        if xf.ndim == 3:
            c, s = c.unsqueeze(1), s.unsqueeze(1)
        f0, f1, r = xf[..., :32], xf[..., 32:64], xf[..., 64:]
        o = torch.cat([f0 * c - f1 * s, f1 * c + f0 * s, r], dim=-1)
        return o.to(x.dtype).to(_F32) if x.dtype in (_BF, torch.float16) else o

    qf, kf = fwht_fp32(_rp(q_idx, q_freqs_cis)), fwht_fp32(_rp(k_idx, k_freqs_cis))
    dots = torch.einsum("thd,sd->ths", qf, kf)
    raw = torch.einsum("th,ths->ts", head_weights.float(), torch.relu(dots))
    raw = raw * float(score_scale)
    cq = cu_seqlens_q.long()
    ck = cq if cu_seqlens_kv is None else cu_seqlens_kv.long()
    pos, win, kt = positions.long(), int(window_size), int(topk)
    ar = lambda n: torch.arange(n, dtype=_I64, device=dev)
    qv = ar(nq)
    did = torch.searchsorted(cq[1:], qv, right=True).clamp(0, nd - 1)
    act = (qv >= cq[0]) & (qv < cq[-1])
    klo, dkv = ck[did], (ck[did + 1] - ck[did]).clamp_min(0)
    rcut, z = (pos - win + 1).clamp_min(0), torch.zeros_like(dkv)
    rlen, kv_v = torch.where(act, torch.minimum(rcut, dkv), z), ar(nk)[None, :]
    rm = act[:, None] & (kv_v >= klo[:, None]) & (kv_v < (klo + rlen)[:, None])
    masked = torch.where(rm, raw, torch.full_like(raw, float("-inf")))
    wlen = torch.where(act, (torch.minimum(pos, dkv - 1) - rcut + 1).clamp_min(0), z)
    rkp = rlen.clamp(min=0, max=max(kt, 0))
    vcnt, j = (rkp + wlen).clamp_max(kp), ar(kp)[None, :]
    ir = j < rkp[:, None]
    w_idx = ((klo + rcut)[:, None] + (j - rkp[:, None])).to(_I32)
    pk = torch.where((~ir) & (j < vcnt[:, None]), w_idx, oi[:, 0, :])
    if kt > 0:
        sr = (klo[:, None] + ar(kt)[None, :]).to(_I32)
        if nk > kt:
            tg = torch.topk(masked, k=kt, dim=-1).indices.to(_I32)
            rb = torch.where((rlen > kt)[:, None], tg, sr)
        else:
            rb = sr
        pk = torch.where(ir, rb.gather(1, j.clamp_max(kt - 1).expand(nq, kp)), pk)
    oi[:, 0, :] = pk
    tl.copy_(vcnt.to(_I32))
    return (oi, tl, masked) if return_scores else (oi, tl)


_FB = dict(vocab_size=2048, n_mtp_layers=1, max_position_embeddings=131072)
_FB.update(n_routed_experts=16, n_activated_experts=4, inter_dim=4096)


def full_args(is_mtp=False, max_seq_len=4096, vocab_size=2048):
    from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

    kw = dict(_FB, vocab_size=vocab_size, max_seq_len=max_seq_len, is_mtp=is_mtp)
    kw.update(n_layers=1 if is_mtp else 2, first_k_dense=0 if is_mtp else 1)
    kw["compress_ratios"] = [-2] if is_mtp else [128, -2]
    return Ernie55Args(**kw)


def synth_args(is_mtp=False):
    from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

    kw = dict(vocab_size=256, dim=64, n_layers=1 if is_mtp else 2, n_mtp_layers=1)
    kw.update(h_heads=4, h_head_dim=16, h_q_lora_rank=32, h_rope_head_dim=8)
    kw.update(o_groups=2, o_lora_rank=16, d_heads=4, d_q_lora_rank=32)
    kw.update(d_kv_lora_rank=16, d_qk_nope_head_dim=8, d_qk_rope_head_dim=8)
    kw.update(d_v_head_dim=8, vha_rank=4, index_n_heads=4, index_head_dim=16)
    kw.update(index_topk=8, rope_theta=10000.0, original_seq_len=0, moe_inter_dim=32)
    kw.update(max_position_embeddings=4096, moe_latent_size=32, inter_dim=64)
    kw.update(n_routed_experts=8, n_activated_experts=2, is_mtp=is_mtp)
    kw.update(first_k_dense=0 if is_mtp else 1)
    kw["compress_ratios"] = [-2] if is_mtp else [128, -2]
    return Ernie55Args(**kw)


def preview_args(
    *,
    n_layers=2,
    compress_ratios=None,
    has_compressor=True,
    has_flashindexer=False,
    use_plain_rope=False,
    expert_weight_dtype="mxfp4",
    is_mtp=False,
    n_routed_experts=8,
    n_activated_experts=2,
):
    from rtp_llm.models_py.modules.ernie55.args import Ernie55Args

    cr = [128 if i % 2 == 0 else -2 for i in range(n_layers)]
    if compress_ratios is not None:
        cr = list(compress_ratios)
    kw = dict(_FB, n_layers=n_layers, n_mtp_layers=0, is_mtp=is_mtp, compress_ratios=cr)
    kw.update(compress_rope_theta=8.0e6 if use_plain_rope else 160000.0)
    kw.update(
        rope_factor=1.0 if use_plain_rope else 16.0, has_compressor=has_compressor
    )
    kw.update(use_plain_rope=use_plain_rope, has_flashindexer=has_flashindexer)
    kw.update(
        n_routed_experts=n_routed_experts, n_activated_experts=n_activated_experts
    )
    kw.update(first_k_dense=0 if is_mtp else 1, expert_weight_dtype=expert_weight_dtype)
    kw["flashindexer_topk_heads"] = 8
    return Ernie55Args(**kw)


def _base_cfg(a, mtp_cr):
    from rtp_llm.config.model_config import ModelConfig
    from rtp_llm.ops import HybridAttentionType as HT
    from rtp_llm.test.community.ernie55.fake_kv_cache import TPB

    c = ModelConfig()
    c.vocab_size = a.vocab_size
    c.hidden_size = a.dim
    c.num_layers = a.n_layers
    c.max_seq_len = a.max_seq_len
    c.layernorm_eps = a.norm_eps
    c.hc_mult = a.hc_mult
    c.hc_sinkhorn_iters = a.hc_sinkhorn_iters
    c.hc_eps = a.hc_eps
    c.expert_num = a.n_routed_experts
    c.moe_k = a.n_activated_experts
    c.moe_inter_size = a.moe_inter_dim
    c.n_shared_experts = a.n_shared_experts
    c.routed_scaling_factor = a.route_scale
    c.has_moe_norm = a.norm_topk_prob
    c.is_mtp = a.is_mtp
    c.moe_layer_index = list(range(a.first_k_dense, a.n_layers))
    at = c.attn_config
    at.head_num = a.h_heads
    at.size_per_head = a.h_head_dim
    at.rope_head_dim = a.h_rope_head_dim
    at.v_head_dim = a.h_head_dim
    at.q_lora_rank = a.h_q_lora_rank
    at.o_groups = a.o_groups
    at.o_lora_rank = a.o_lora_rank
    at.sliding_window = a.window_size
    at.indexer_head_num = a.index_n_heads
    at.indexer_head_dim = a.index_head_dim
    at.indexer_topk = a.index_topk
    at.compress_rope_theta = a.compress_rope_theta
    at.kv_head_num, at.nope_head_dim = 1, a.h_head_dim - a.h_rope_head_dim
    at.layer_compress_ratios = list(a.compress_ratios)
    at.tokens_per_block, at.kernel_tokens_per_block = TPB, TPB
    rc = at.rope_config
    rc.base, rc.dim, rc.scale = int(a.rope_theta), a.h_rope_head_dim, a.rope_factor
    rc.factor1, rc.factor2, rc.max_pos = a.beta_slow, a.beta_fast, a.original_seq_len
    ep = (
        "num_nextn_predict_layers:n_mtp_layers hybrid_mla_num_attention_heads:d_heads"
        " hybrid_mla_q_lora_rank:d_q_lora_rank hybrid_mla_kv_lora_rank:d_kv_lora_rank"
        " hybrid_mla_qk_nope_head_dim:d_qk_nope_head_dim"
        " hybrid_mla_qk_rope_head_dim:d_qk_rope_head_dim"
        " hybrid_mla_v_head_dim:d_v_head_dim moe_latent_size intermediate_size:inter_dim"
        " first_k_dense_replace:first_k_dense activation_situ_beta"
        " activation_situ_linear_beta vha_rank sigmoid_gate_fusion:sigmoid_gate_fp32"
    )
    c.ernie55_config = _pick(a, ep)
    c.ernie55_config.update(use_dense_mtp=False, mtp_compress_ratios=mtp_cr)
    c.hybrid_attention_config.hybrid_attention_types = [HT.NONE] * a.n_layers
    return c


def model_config_from_args(args):
    from rtp_llm.models.ernie55 import kv_cache as kvc

    cfg = _base_cfg(args, [-2])
    kw = dict(layer_num=args.n_layers, fp8_kv=False, h_head_dim=args.h_head_dim)
    kw["layer_compress_ratios"] = list(args.compress_ratios)
    cfg.kv_cache_spec_descs = kvc.build_ernie55_kv_cache_spec_descs(**kw)
    return cfg


def preview_model_config_from_args(
    args,
    *,
    capture_aux_hidden_layer_ids=None,
    dspark_target_layer_ids=None,
    dspark_gamma=0,
    dspark_noise_token_id=5,
    dspark_markov_rank=64,
):
    cfg = _base_cfg(args, [])
    cfg.expert_weight_dtype = args.expert_weight_dtype
    if capture_aux_hidden_layer_ids is not None:
        cfg.capture_aux_hidden_layer_ids = list(capture_aux_hidden_layer_ids)
    if dspark_target_layer_ids is not None:
        cfg.dspark_target_layer_ids = list(dspark_target_layer_ids)
    cfg.dspark_noise_token_id = dspark_noise_token_id
    cfg.dspark_markov_rank = dspark_markov_rank
    if dspark_gamma > 0:
        cfg.gen_num_per_cycle = dspark_gamma
    k = "expert_weight_dtype has_compressor has_flashindexer flashindexer_topk_heads use_plain_rope"
    cfg.ernie55_config.update(_pick(args, k))
    return cfg


_SFX = ("mapping", "alpha_pre", "alpha_post", "alpha_res", "bias")
HC_KEYS = {
    t: tuple(_ga(ErnieW, f"ernie_hc_{t}_{s}") for s in _SFX) for t in ("attn", "ffn")
}


def _specs(a, kind, gs=None):
    c = a.dim
    if kind == "h":
        H, D, ql = a.h_heads, a.h_head_dim, a.h_q_lora_rank
        go = a.o_groups * a.o_lora_rank
        r = [("attn_q_down", ql, c, None), ("attn_q_up", H * D, ql, None)]
        r += [("attn_kv", D, c, None), ("attn_gate", go, ql, 0.12 / math.sqrt(ql))]
        r += [("attn_ogroup", go, (H // a.o_groups) * D, None)]
        return r + [("attn_o", c, go, None)]
    if kind == "d":
        H, kl, ql = a.d_heads, a.d_kv_lora_rank, a.d_q_lora_rank
        np, rp, v = a.d_qk_nope_head_dim, a.d_qk_rope_head_dim, a.d_v_head_dim
        r = [("attn_q_a", ql, c, None), ("attn_q_b", H * (np + rp), ql, None)]
        r += [("attn_kv_a", kl + rp, c, None), ("attn_kv_b", H * (np + v), kl, None)]
        r += [("attn_gate", H * v, ql, gs), ("attn_o", c, H * v, None)]
        return r + [("indexer_wq_b", a.index_n_heads * a.index_head_dim, ql, None)]
    if kind == "ffn":
        d = a.inter_dim
        return [("ffn_w1", d, c, None), ("ffn_w3", d, c, None), ("ffn_w2", c, d, None)]
    l, d = a.moe_latent_size, a.moe_inter_dim
    if kind == "moe":
        s = [("moe_fc1_latent", l, c, None), ("moe_fc2_latent", c, l, None)]
        s += [("shared_w1", d, c, None), ("shared_w3", d, c, None)]
        return s + [("shared_w2", c, d, None)]
    return (("routed_w1", d, l), ("routed_w3", d, l), ("routed_w2", l, d))


def _fill_fp8(lw, specs, sbase, dev, *, lr, pm=False):
    for i, (k, o, inp, st) in enumerate(specs):
        wk, sk = _wp(k)
        sd = sbase + i
        if pm:
            lw[wk], lw[sk] = mk_fp8_pair(o, inp, sd, dev)
        else:
            lw[wk], lw[sk] = mk_fp8(o, inp, sd, dev, std=st, low_rank=lr)


def _build_hc(a, seed, dev, *, synth=False):
    g, n, c = _g(seed), a.hc_mult, a.dim
    w, od, lw = n * c, n * n + 2 * n, {}
    for idx, tag in enumerate(("attn", "ffn")):
        km, kap, kao, kar, kb = HC_KEYS[tag]
        gt = g if synth else _g(seed + 1 + idx * 13)
        lw[km] = (torch.randn(w, od, generator=gt) * (0.05 if synth else 0.02)).to(dev)
        lw[kap] = torch.tensor([0.2], device=dev)
        lw[kar] = torch.tensor([0.2], device=dev)
        lw[kao] = torch.tensor([0.2 if synth else 0.1], device=dev)
        bias = torch.randn(od, generator=g) * (0.1 if synth else 0.05)
        if not synth:
            bias[n : 2 * n] -= 2.2
        lw[kb] = bias.to(dev)
    return lw


def build_hc_weights(args, seed, device):
    return _build_hc(args, seed, device, synth=False)


def _fill_h_misc(
    lw, a, g, d, *, qn=1.0, kvn=0.55, cs=None, vs=0.04, comp=True, jit=False
):
    c, H, D, ql = a.dim, a.h_heads, a.h_head_dim, a.h_q_lora_rank
    qt, kt = torch.full((ql,), qn, dtype=_BF), torch.full((D,), kvn, dtype=_BF)
    if jit:
        qt = qt + 0.05 * torch.randn(ql, generator=g).to(_BF)
        kt = kt + 0.02 * torch.randn(D, generator=g).to(_BF)
    lw[ErnieW.ernie_attn_q_norm], lw[ErnieW.ernie_attn_kv_norm] = qt.to(d), kt.to(d)
    lw[ErnieW.ernie_attn_sink] = (torch.randn(H, generator=g) * 0.2).to(d)
    lw[ErnieW.ernie_vha_u] = _rbf((H, a.vha_rank), vs, g, d)
    lw[ErnieW.ernie_vha_v] = _rbf((H, a.vha_rank), vs, g, d)
    if comp:
        s = (1.0 / math.sqrt(c)) if cs is None else cs
        lw[ErnieW.ernie_compressor_wkv] = _rbf((D, c), s, g, d)
        lw[ErnieW.ernie_compressor_wgate] = _rbf((D, c), s, g, d)
        lw[ErnieW.ernie_compressor_norm] = torch.full((D,), kvn, dtype=_BF, device=d)
        lw[ErnieW.ernie_compressor_ape] = (torch.randn(128, D, generator=g) * 0.05).to(
            d
        )


def _fill_d_misc(
    lw, a, g, d, *, qa=1.0, kva=1.0, ist=None, vs=0.04, bwp=False, fi=False
):
    c, H, kl, ql = a.dim, a.d_heads, a.d_kv_lora_rank, a.d_q_lora_rank
    ih, idm = a.index_n_heads, a.index_head_dim
    isc = (1.0 / math.sqrt(c)) if ist is None else ist
    lw[ErnieW.ernie_attn_qa_norm] = torch.full((ql,), qa, dtype=_BF, device=d)
    lw[ErnieW.ernie_attn_kva_norm] = torch.full((kl,), kva, dtype=_BF, device=d)
    lw[ErnieW.ernie_attn_softmax_offset] = (torch.randn(H, generator=g) * 0.2).to(d)
    lw[ErnieW.ernie_vha_u] = _rbf((H, a.vha_rank), vs, g, d)
    lw[ErnieW.ernie_vha_v] = _rbf((H, a.vha_rank), vs, g, d)
    lw[ErnieW.ernie_indexer_wk] = _rbf((idm, c), isc, g, d)
    lw[ErnieW.ernie_indexer_k_norm_w] = torch.ones(idm, dtype=_BF, device=d)
    lw[ErnieW.ernie_indexer_k_norm_b] = torch.zeros(idm, dtype=_BF, device=d)
    if bwp:
        wp = ((torch.randn(ih, c, generator=g) + 1.0) * (0.5 / math.sqrt(c))).to(_BF)
        lw[ErnieW.ernie_indexer_weights_proj_w] = wp.to(d)
    else:
        lw[ErnieW.ernie_indexer_weights_proj_w] = _rbf((ih, c), isc, g, d)
    if fi:
        lw[ErnieW.ernie_indexer_gate_w] = _rbf((ih, c), isc, g, d)
        lw[ErnieW.ernie_indexer_gate_bias] = _rbf((ih,), 0.1, g, d)


def build_h_attn_weights(args, seed, device, *, with_compressor):
    lw = {}
    _fill_fp8(lw, _specs(args, "h"), seed + 10, device, lr=False)
    _fill_h_misc(lw, args, _g(seed), device, comp=with_compressor)
    return lw


def build_d_attn_weights(args, seed, device, *, with_flashindexer):
    lw = {}
    _fill_fp8(lw, _specs(args, "d"), seed + 100, device, lr=False)
    _fill_d_misc(lw, args, _g(seed), device, fi=with_flashindexer)
    return lw


def build_mxfp4_moe_weights(args, seed, device):
    g, E, d, inv = _g(seed), args.n_routed_experts, args.dim, 1.0 / math.sqrt(args.dim)
    lw = {ErnieW.ernie_router_w: _rbf((E, d), inv, g, device)}
    lw[ErnieW.ernie_router_w1] = _rbf((E, d), inv, g, device)
    lw[ErnieW.ernie_router_bias] = torch.linspace(-0.3, 0.3, E, device=device)
    lw[ErnieW.ernie_router_rho] = torch.full((E,), 2.5, dtype=_F32, device=device)
    lat = args.moe_latent_size
    lw[ErnieW.ernie_moe_latent_norm] = torch.ones(lat, dtype=_BF, device=device)
    ms = _specs(args, "moe")
    _fill_fp8(lw, ms[:2], seed + 30, device, lr=False)
    _fill_fp8(lw, ms[2:], seed + 400, device, lr=False)
    for i, (k, o, inp) in enumerate(_specs(args, "routed")):
        wk, sk = _wp(k)
        lw[wk], lw[sk] = mk_mxfp4_expert_stack(E, o, inp, seed + 100 * (i + 1), device)
    return lw


def build_preview_layer_weights(args, *, is_h, is_dense, seed, device):
    lw = build_hc_weights(args, seed + 1, device)
    lw[W.pre_ln_gamma] = torch.ones(args.dim, dtype=_BF, device=device)
    lw[W.post_ln_gamma] = torch.ones(args.dim, dtype=_BF, device=device)
    if is_h:
        c = args.has_compressor
        lw.update(build_h_attn_weights(args, seed + 10, device, with_compressor=c))
    else:
        f = args.has_flashindexer
        lw.update(build_d_attn_weights(args, seed + 10, device, with_flashindexer=f))
    if is_dense:
        _fill_fp8(lw, _specs(args, "ffn"), seed + 50, device, lr=False)
    else:
        lw.update(build_mxfp4_moe_weights(args, seed + 60, device))
    return lw


def _build_layer(a, is_h, seed, dev, *, synth, jit=True):
    g, n, c, E = _g(seed), a.hc_mult, a.dim, a.n_routed_experts
    lw = _build_hc(a, seed + (1 if synth else 0), dev, synth=synth)
    if not synth:
        for _ in (0, 1):
            _ = torch.randn(n * n + 2 * n, generator=g)
    lb, lj = (1.0, 0.1) if synth else (1.18, 0.05)
    for k in (W.pre_ln_gamma, W.post_ln_gamma):
        v = torch.full((c,), lb, dtype=_BF) + lj * torch.randn(c, generator=g).to(_BF)
        lw[k] = v.to(dev)
    if is_h:
        sp = _specs(a, "h") + _specs(a, "ffn")
        _fill_fp8(lw, sp, seed + 10, dev, lr=not synth, pm=synth)
        if synth:
            _fill_h_misc(lw, a, g, dev, qn=1.0, kvn=1.0, cs=0.08, vs=0.05)
        else:
            _fill_h_misc(lw, a, g, dev, qn=1.18, kvn=0.55, jit=jit)
        return lw

    ms = _specs(a, "moe")
    if synth:
        _fill_fp8(lw, _specs(a, "d"), seed + 20, dev, lr=False, pm=True)
        _fill_fp8(lw, ms[:2], seed + 30, dev, lr=False, pm=True)
        _fill_fp8(lw, ms[2:], seed + 400, dev, lr=False, pm=True)
    else:
        gs = 0.12 / math.sqrt(a.d_q_lora_rank)
        _fill_fp8(lw, _specs(a, "d", gs) + ms, seed + 20, dev, lr=True)
    for i, (k, o, inp) in enumerate(_specs(a, "routed")):
        wk, sk, sd = *_wp(k), seed + 100 * (i + 1)
        if synth:
            lw[wk], lw[sk] = mk_expert_stack(E, o, inp, sd, dev)
        else:
            w3 = torch.randn(E, o, inp, generator=_g(sd)) / math.sqrt(inp)
            lw[wk], lw[sk] = quant_fp8(w3, dev)
    if synth:
        _fill_d_misc(lw, a, g, dev, qa=1.0, kva=1.0, ist=0.08, vs=0.05)
    else:
        _fill_d_misc(lw, a, g, dev, qa=1.18, kva=0.55, bwp=True)
    rstd, bs = (1.0, 0.4) if synth else (0.05 / math.sqrt(c), 3.0)
    lw[ErnieW.ernie_router_w] = (
        torch.randn(E, c, generator=g).to(_BF).float().to(dev) * rstd
    )
    rw1 = torch.randn(E, c, generator=g).to(_BF).float().to(dev) * rstd
    lw[ErnieW.ernie_router_w1] = rw1
    lw[ErnieW.ernie_router_bias] = torch.linspace(-bs, bs, E, device=dev)
    lw[ErnieW.ernie_router_rho] = torch.full((E,), 2.5, device=dev)
    lw[ErnieW.ernie_moe_latent_norm] = torch.ones(
        a.moe_latent_size, dtype=_BF, device=dev
    )
    return lw


def build_layer_weights(args, is_h_dense, seed, device, *, jitter_attn_norm=True):
    j = jitter_attn_norm
    return _build_layer(args, is_h_dense, seed, device, synth=False, jit=j)


def _build_pair(ta, ma, dev, seed, e_s, l_s, h_s, nj, mj, synth):
    g, n, c = _g(seed), ta.hc_mult, ta.dim

    def _nm(j):
        v = torch.ones(c, dtype=_BF)
        return (v + j * torch.randn(c, generator=g).to(_BF) if j > 0 else v).to(dev)

    mr = [14.875, 15.8125, 8.75, 0.3046875]
    mt = [-0.095703125, 0.470703125, -0.15625, -0.01531982421875]
    gt = {W.embedding: _rbf((ta.vocab_size, c), e_s, g, dev)}
    gt[W.lm_head], gt[W.final_ln_gamma] = _rbf((ta.vocab_size, c), l_s, g, dev), _nm(nj)
    gt[ErnieW.ernie_hc_head_fn] = (torch.randn(n * c, n, generator=g) * h_s).to(dev)
    gt[ErnieW.ernie_hc_head_base] = torch.zeros(n, device=dev)
    gt[ErnieW.ernie_hc_head_scale] = torch.tensor([0.5], device=dev)
    gt[ErnieW.ernie_multimax_ranges] = torch.tensor(mr, dtype=_BF, device=dev)
    gt[ErnieW.ernie_multimax_ts] = torch.tensor(mt, dtype=_BF, device=dev)
    mk = mk_fp8_pair if synth else mk_fp8
    ew, es = mk(c, c, 1300, dev)
    hw, hs = mk(c, c, 1301, dev)
    gm = dict(gt)
    gm[ErnieW.ernie_mtp_enorm], gm[ErnieW.ernie_mtp_hnorm] = _nm(mj), _nm(mj)
    gm[ErnieW.ernie_mtp_shared_head_norm] = _nm(mj)
    gm[ErnieW.ernie_mtp_e_proj_w], gm[ErnieW.ernie_mtp_e_proj_s] = ew, es
    gm[ErnieW.ernie_mtp_h_proj_w], gm[ErnieW.ernie_mtp_h_proj_s] = hw, hs
    gm[ErnieW.ernie_mtp_hc_head_fn] = (torch.randn(n * c, n, generator=g) * h_s).to(dev)
    gm[ErnieW.ernie_mtp_hc_head_base] = torch.zeros(n, device=dev)
    gm[ErnieW.ernie_mtp_hc_head_scale] = torch.tensor([0.5], device=dev)
    t0 = _build_layer(ta, True, 500, dev, synth=synth)
    t1 = _build_layer(ta, False, 900, dev, synth=synth)
    m0 = _build_layer(ma, False, 1500, dev, synth=synth)
    t_ns, m_ns = NS(global_weights=gt, weights=[t0, t1]), NS(
        global_weights=gm, weights=[m0]
    )
    return ta, t_ns, ma, m_ns


def build_full_model_weights(device, max_seq_len=4096):
    ta, ma = full_args(False, max_seq_len), full_args(True, max_seq_len)
    return _build_pair(ta, ma, device, 2026, 1.15, 0.15, 0.02, 0.0, 0.0, False)


def build_synth_pair(device):
    ta, ma = synth_args(False), synth_args(True)
    return _build_pair(ta, ma, device, 77, 0.2, 0.25, 0.05, 0.05, 0.08, True)


def dequant_fp8_2d_to_fp32(w, s):
    n, k = w.shape
    sc = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return (w.to(_F32) * sc).to(_BF).to(_F32)


_P2D = (
    "mtp_e_proj mtp_h_proj attn_q_down attn_q_up attn_kv attn_gate attn_ogroup"
    " attn_o ffn_w1 ffn_w3 ffn_w2 attn_q_a attn_q_b attn_kv_a attn_kv_b"
    " indexer_wq_b moe_fc1_latent moe_fc2_latent shared_w1 shared_w3 shared_w2"
)
FP8_2D_PAIRS = tuple(_wp(k) for k in _P2D.split())


def ensure_spec_verify(req, seq_len, q_len):
    from rtp_llm.test.community.ernie55.fake_kv_cache import ACTIVE_TAIL_BLOCKS, TPB

    ss, ts = (max(seq_len, 1) + TPB - 1) // TPB, (seq_len + q_len + TPB - 1) // TPB
    for tag, row in req.tables.items():
        while len(row) < ts:
            row.append(req.cache.alloc(tag))
        if tag in ACTIVE_TAIL_BLOCKS:
            kf = max(0, ss - ACTIVE_TAIL_BLOCKS[tag])
            for k in range(kf):
                row[k] = 0
            for k in range(kf, ts):
                if row[k] == 0:
                    row[k] = req.cache.alloc(tag)


def commit_spec_verify(req, accepted_seq_len):
    from rtp_llm.test.community.ernie55.fake_kv_cache import ACTIVE_TAIL_BLOCKS, TPB

    acc = (max(accepted_seq_len, 1) + TPB - 1) // TPB
    for tag, row in req.tables.items():
        if tag in ACTIVE_TAIL_BLOCKS:
            for k in range(max(0, acc - ACTIVE_TAIL_BLOCKS[tag])):
                row[k] = 0


_UNSET = object()


class PyAttentionInputsDeviceProxy:
    _LS = "_base _il_dev _pl_dev _cache_store_inputs cu_kv_seqlens decode_cu_seqlens_d"
    _LOCAL = frozenset(_LS.split())

    @staticmethod
    def _opt(base, attr):
        try:
            return type(base).__getattribute__(base, attr)
        except AttributeError:
            return None

    def __init__(self, base, *, input_lengths_device=None, prefix_lengths_device=None):
        _sa(self, "_base", base)
        _sa(self, "_il_dev", input_lengths_device)
        _sa(self, "_pl_dev", prefix_lengths_device)
        _sa(self, "_cache_store_inputs", _UNSET)
        for opt in ("cu_kv_seqlens", "decode_cu_seqlens_d"):
            _sa(self, opt, self._opt(base, opt))

    @property
    def input_lengths_device(self):
        return self._base.input_lengths_device if self._il_dev is None else self._il_dev

    @property
    def prefix_lengths_device(self):
        b = self._base
        return b.prefix_lengths_device if self._pl_dev is None else self._pl_dev

    @property
    def cache_store_inputs(self):
        v = self._cache_store_inputs
        return self._opt(self._base, "cache_store_inputs") if v is _UNSET else v

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        base = _ga(self, "_base")
        if name == "context_parallel_info":
            return self._opt(base, name)
        return type(base).__getattribute__(base, name)

    def __setattr__(self, name, value):
        if name in self._LOCAL:
            _sa(self, name, value)
        elif name == "cache_store_inputs":
            _sa(self, "_cache_store_inputs", value)
        else:
            base = _ga(self, "_base")
            type(base).__setattr__(base, name, value)


def build_model_inputs(
    reqs,
    input_ids,
    input_lengths,
    start_positions,
    *,
    is_prefill,
    is_target_verify=False,
    is_s_padded=False,
    use_device_length_proxy=False,
    auto_proxy_large_batch=False,
    always_proxy_prefix_dev=False,
    input_hiddens=None,
    combo_position_ids=None,
    device,
):
    from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

    B, tags = len(reqs), reqs[0].cache.group_tags
    mb = max(max((len(r.tables[t]) for r in reqs for t in tags), default=1), 1)
    il = torch.tensor(list(input_lengths), dtype=_I32)
    sp = torch.tensor(list(start_positions), dtype=_I32)
    cu = F.pad(torch.cumsum(il, 0), (1, 0)).to(_I32)
    il_d, sp_d, sp1 = il.to(device), sp.to(device), (sp + 1).to(device)
    need_p = bool(use_device_length_proxy or (auto_proxy_large_batch and B > 8))
    is_pre, empty = bool(is_prefill or is_target_verify), torch.zeros(0, dtype=_I32)
    cdev = torch.empty(0, dtype=_I32)
    if combo_position_ids is not None:
        cdev = combo_position_ids.to(device=device, dtype=_I32).clone()
    by_tag = {}
    for tag in tags:
        tbl = torch.zeros(B, mb, dtype=_I32)
        for b, r in enumerate(reqs):
            if r.tables[tag]:
                tbl[b, : len(r.tables[tag])] = torch.tensor(r.tables[tag], dtype=_I32)
        a = PyAttentionInputs()
        a.is_prefill, a.is_target_verify = is_pre, bool(is_target_verify)
        a.is_s_padded, a.input_lengths, a.cu_seqlens = bool(is_s_padded), il, cu
        p, s = (sp, empty) if is_pre else (empty, sp.clone())
        a.prefix_lengths, a.sequence_lengths = p, s
        a.kv_cache_kernel_block_id = tbl
        a.kv_cache_kernel_block_id_device = tbl.to(device)
        if not is_pre:
            a.sequence_lengths_plus_1_device = sp1
        if combo_position_ids is not None:
            a.combo_position_ids = cdev.clone()
        pl_d = sp_d if (is_pre or always_proxy_prefix_dev) else empty
        if need_p:
            pkw = dict(input_lengths_device=il_d, prefix_lengths_device=pl_d)
            a = PyAttentionInputsDeviceProxy(a, **pkw)
        by_tag[tag] = a

    ids_d = input_ids.to(device=device, dtype=_I32)
    if need_p:
        kw = dict(input_ids=ids_d, input_hiddens=input_hiddens, combo_position_ids=cdev)
        return NS(attention_inputs=by_tag, **kw)
    kw = {"input_ids": ids_d, "attention_inputs": by_tag}
    if input_hiddens is not None:
        kw["input_hiddens"] = input_hiddens
    out = PyModelInputs(**kw)
    if combo_position_ids is not None:
        out.combo_position_ids = cdev
    return out
