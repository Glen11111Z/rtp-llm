"""Unit, parity, CUDA-Graph, and 2-GPU tests for Inkling-2 MTP, DP+EP, and CP+EP."""

from __future__ import annotations

import contextlib
import datetime
import faulthandler
import itertools
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace as _NS
from unittest import mock

import rtp_llm.ops as ops
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from rtp_llm.frontend.tokenizer_factory import tokenizer_factory_register as tfr
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models import inkling2 as ink
from rtp_llm.models.inkling2 import kv_cache as ikv
from rtp_llm.models.inkling2 import mtp as imtp
from rtp_llm.models.inkling2.weight import INKLING2_W as IW
from rtp_llm.models_py.model_desc import inkling2 as imd
from rtp_llm.models_py.modules.inkling2 import mtp_kernels as mk
from rtp_llm.ops import compute_ops as cops
from rtp_llm.test.community.inkling2 import inkling2_test_helpers as H_
from rtp_llm.test.community.inkling2 import test_inkling2_model as tm
from rtp_llm.utils.model_weight import W

MW, BF16, F32, I32, I64 = ink.INKLING2_MTP_W, H_.BF16, H_.F32, H_.I32, torch.int64
_DEV, _c = torch.device("cuda:0"), lambda t: t.detach().cpu()
_HAS_2GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2
_i32, _cu, _bf, _cos, _dz = H_.i32, H_.cu_lens, H_.bf16, H_.cos_sim, H_._dz
_chk, _rms = H_.assert_close_metrics, H_.ref_t5_rmsnorm
_pre, _dec, _im = H_.build_prefill_inputs, H_.build_decode_inputs, tm._init_m
_ba, _bmi = H_.build_py_attn_inputs, H_.build_py_model_inputs
_MTAGS = (ikv.FULL_KV_TAG, ikv.SCONV_STATE_TAG)
_TTAGS = (ikv.SWA_KV_TAG, *_MTAGS)
_E, _HF = os.environ, "/mnt/fuse/smoke-test/hf/thinkingmachines--Inkling-2-"
_ck = lambda n, s: _E[k] if (k := f"INKLING2_{n}_CKPT_PATH") in _E else f"{_HF}{s}"
_wjson = lambda td, d: open(f"{td}/config.json", "w").write(json.dumps(d))
_spawn = lambda fn, a: mp.spawn(fn, args=a, nprocs=2, join=True)
_load = lambda td, n: torch.load(f"{td}/{n}", weights_only=False)
_gcpu = lambda s: torch.Generator(device="cpu").manual_seed(s)
_mx = lambda a, b: (a - b).abs().max().item()
_dc = lambda o: (_c(o.hidden_states), _c(o.mtp_target_hidden_states))
_rmx = lambda t, a, w, e=1e-6: _rms((t.float() * a.float()[:, None]).sum(1), w, e, BF16)
_sy, _b = torch.cuda.synchronize, lambda g: dist.barrier(group=g)
_save = lambda g, td, n, o: (_sy(), _b(g), torch.save(o, f"{td}/{n}"), _b(g))
_padq = lambda a, w, d: F.pad(_i32(a, d)[:, None], (0, w - 1)).reshape(-1)
_DK = "hidden_size num_layers num_attention_heads num_key_value_heads head_dim".split()
_dims = lambda m: [int(m[k]) for k in _DK]
_GW_K = [W.embedding, IW.embed_norm_weight, W.final_ln_gamma, MW.fuse_weight]
_GW_K += [MW.mask_embed, MW.markov_dflare_norm, W.dspark_markov_w1]
_GW_K += [W.dspark_rnn_proj_w, W.dspark_rnn_proj_b, W.dspark_hidden_out_w]
_GW_K += [W.dspark_hidden_out_b, W.lm_head]
_GC_K = "model.llm.embed.weight model.llm.embed_norm.weight norm.weight fuse_weight"
_GC_K += " mask_embed markov_head.dflare_norm.weight markov_head.markov_w1.weight"
_GC_K += " markov_head.rnn_proj.weight markov_head.rnn_proj.bias"
_GC_K += " markov_head.hidden_out.weight markov_head.hidden_out.bias"
_GC_K += " model.llm.unembed.weight"
_SA = "q_proj k_proj v_proj o_proj q_norm k_norm k_proj_ctx v_proj_ctx k_norm_ctx"
_MD_ = MW.__dict__
_L_MAP = [(W.pre_ln_gamma, "input_layernorm.weight")]
_L_MAP += [(W.post_ln_gamma, "post_attention_layernorm.weight")]
_L_MAP += [(MW.dflare_norm, "dflare_norm.weight")]
_L_MAP += [(_MD_[k], f"self_attn.{k}.weight") for k in _SA.split()]
_L_MAP += [(_MD_[f"{k}_proj"], f"mlp.{k}_proj.weight") for k in ("gate", "up", "down")]
_DAK = "is_prefill block_table total_tokens seq_lens_plus_1"
_CMK = "is_prefill is_target_verify block_table prefix_lengths"
_CMK += " cu_seqlens input_lengths cp_info"
_mba = lambda vs, **kw: _ba(_MTAGS, set_block_id=False, **_dz(_CMK, vs), **kw)
_da = lambda bt, sq, n: _ba(_TTAGS, **_dz(_DAK, [False, bt, n, sq]))


def _commit(h, bt, pr, pre, cu=None, il=None, cp=None):
    return _bmi(_mba([pre, not pre, bt, _i32(pr, "cpu"), cu, il, cp]), input_hiddens=h)


def _propose(an, pr, bt, w_, dev):
    return _bmi(_mba([False, True, bt, _i32(pr, "cpu")]), input_ids=_padq(an, w_, dev))


def _mtp_cfg(*, is_loop=True, swa=16):
    np_, mx = (18, [16, 17]) if is_loop else (12, [10, 11])
    kw = {"num_physical_layers": np_, "sliding_window_size": swa, "mxfp8_layers": mx}
    raw, _, _ = tm._target_raw_cfg(is_loop, **kw)
    tc = {**raw["text_config"], "torch_dtype": "bfloat16", "moe_intermediate_size": 128}
    arch = "Inkling2LoopForCausalLM" if is_loop else "Inkling2ForCausalLM"
    mk_ = "hidden_size num_hidden_layers num_attention_heads num_key_value_heads"
    mk_ += " head_dim intermediate_size local_layer_ids sliding_window_size block_size"
    mk_ += " rope_theta rms_norm_eps markov_rank markov_head_type target_layer_ids"
    mv = [256, 3, 4, 2, 128, 512, [0, 2], swa, 8, 1e6, 1e-6, 64, "rnn_hidden"]
    md = _dz(mk_, mv + [[2, 11, 23, 30]])
    return {"architectures": [arch], "text_config": tc, "mtp_config": md}


def _build_mtp_w(mc, pc, dev, seed=123):
    m, g = ink.get_inkling2_mtp_config(mc), _gcpu(seed)
    rb = lambda sh, s=0.05: (torch.randn(sh, generator=g) * s).to(BF16)
    nw = lambda d: (0.9 + 0.2 * torch.rand((d,), generator=g)).to(BF16)
    H, nl, hq, hkv, hd = _dims(m)
    it, nctx = int(m["intermediate_size"]), int(m["num_context_features"])
    rk, voc, tp = int(m["markov_rank"]), int(mc.vocab_size), int(pc.get_attn_tp_size())
    tr, qd, kd = (int(pc.tp_rank) if tp > 1 else 0), hq * hd, hkv * hd
    gvs = [rb((voc, H), 0.2), nw(H), nw(H), rb((nl + 1, nctx), 0.5), rb((H,), 0.2)]
    gvs += [nw(H), rb((voc, rk)), rb((3 * rk, 2 * rk + 2 * H)), rb((3 * rk,), 0.02)]
    gvs += [rb((H, rk)), rb((H,), 0.02), rb((voc, H))]
    raw, mw = dict(zip(_GW_K, gvs)), ModelWeights(nl, str(dev), BF16)
    gw = mw.global_weights
    gw[W.embedding] = raw[W.embedding].chunk(tp, -1)[tr].contiguous().to(dev)
    gw.update({k: raw[k].to(dev) for k in _GW_K[1:6]})
    rk_s = "q_proj k_proj v_proj k_proj_ctx v_proj_ctx gate_proj up_proj"
    row_k, col_k = {_MD_[k] for k in rk_s.split()}, {MW.o_proj, MW.down_proj}
    for i in range(nl):
        lvs = [nw(H), nw(H), nw(H), rb((qd, H)), rb((kd, H)), rb((kd, H)), rb((H, qd))]
        lvs += [nw(hd), nw(hd), rb((kd, H)), rb((kd, H)), nw(hd)]
        lvs += [rb((it, H)), rb((it, H)), rb((H, it))]
        wi = mw.weights[i] = {}
        for (k, _), v in zip(_L_MAP, lvs):
            raw[f"layer.{i}.{k}"] = v
            d = 0 if k in row_k else (-1 if k in col_k else None)
            wi[k] = (v if d is None else v.chunk(tp, d)[tr].contiguous()).to(dev)
    return mw, raw


def _mk_mtp_m(td, pc, dev, seed=123):
    mc = ink.Inkling2LoopMtp._create_config(td)
    mc.attn_config.tokens_per_block = 16
    mw, raw = _build_mtp_w(mc, pc, dev, seed=seed)
    m = imd.Inkling2MtpModel(mc, pc, mw, max_generate_batch_size=8)
    ck = "num_layers local_kv_heads head_dim hidden_size num_blocks block_size"
    cv = [m.num_layers, m.num_kv_heads, m.head_dim, m.hidden_size, 64, 16, dev, True]
    c = H_.MockTaggedKVCache(**_dz(f"{ck} device mtp_mode", cv))
    return mc, m, (m.initialize(_NS(kv_cache=c)), c)[1], raw


def _ref_rope(x, w, inv_f, pos, eps):
    n, h = _rms(x, w, eps, BF16).float(), x.shape[-1] // 2
    ang = pos.float()[:, None] * inv_f.float()[None, :]
    c, s, a, b = ang.cos()[:, None, :], ang.sin()[:, None, :], n[..., :h], n[..., h:]
    return torch.cat([a * c - b * s, b * c + a * s], -1).to(BF16)


def _df_attn(qb, ka, va, gqa, hd):
    kr, vr = ka.repeat_interleave(gqa, 1), va.repeat_interleave(gqa, 1)
    sc = torch.einsum("whd,khd->hwk", qb.float(), kr.float()) / math.sqrt(float(hd))
    return torch.einsum("hwk,khd->whd", torch.softmax(sc, -1), vr.float()).to(BF16)


def _ref_dflash(raw, cfg, ctx_list, anchors, dev):
    H, nl, hq, hkv, hd = _dims(cfg)
    w_, swa = int(cfg["block_size"]), int(cfg["sliding_window_size"])
    eps, lk = float(cfg["rms_norm_eps"]), "local_layer_ids"
    loc = {int(i) for i in cfg[lk]} if lk in cfg else set()
    ar = torch.arange(0, hd, 2, dtype=F32, device=dev) / float(hd)
    inv_f = 1.0 / (float(cfg["rope_theta"]) ** ar)
    alpha = torch.softmax(raw[MW.fuse_weight].to(dev, F32), dim=-1).to(BF16)
    B, prefs, gqa = len(ctx_list), [int(t.shape[0]) for t in ctx_list], hq // hkv
    rw, lw = lambda k: raw[k].to(dev), lambda i, k: raw[f"layer.{i}.{k}"].to(dev)
    fl = lambda x, i, k: F.linear(x, lw(i, k))
    l_ = lambda x, i, k, h: fl(x, i, k).view(-1, h, hd)
    r_ = lambda x, i, k, p: _ref_rope(x, lw(i, k), inv_f, p, eps)
    ckv, frl, mn = [], [], rw(MW.markov_dflare_norm)
    for tgt in ctx_list:
        P = int(tgt.shape[0])
        if P == 0:
            e = torch.empty((0, hkv, hd), dtype=BF16, device=dev)
            ckv.append([(e, e)] * nl)
            frl.append(torch.zeros((H,), dtype=BF16, device=dev))
            continue
        pos, row = torch.arange(P, dtype=I64, device=dev), []
        for i in range(nl):
            ch = _rmx(tgt, alpha[i], lw(i, MW.dflare_norm), eps)
            kc = r_(l_(ch, i, MW.k_proj_ctx, hkv), i, MW.k_norm_ctx, pos)
            row.append((kc, l_(ch, i, MW.v_proj_ctx, hkv)))
        ckv.append(row), frl.append(_rmx(tgt[-1:], alpha[nl], mn, eps)[0])
    x = rw(MW.mask_embed).view(1, 1, H).expand(B, w_, H).clone()
    e0_ = F.embedding(torch.tensor(anchors, device=dev), rw(W.embedding))
    x[:, 0] = _rms(e0_, rw(IW.embed_norm_weight), eps, BF16)
    q_pos = (_i32(prefs, dev)[:, None] + torch.arange(w_, device=dev)).reshape(-1)
    for i in range(nl):
        hi = _rms(x, lw(i, W.pre_ln_gamma), eps, BF16)
        q = r_(l_(hi, i, MW.q_proj, hq), i, MW.q_norm, q_pos).view(B, w_, hq, hd)
        kq = r_(l_(hi, i, MW.k_proj, hkv), i, MW.k_norm, q_pos).view(B, w_, hkv, hd)
        vq, outs = l_(hi, i, MW.v_proj, hkv).view(B, w_, hkv, hd), []
        for b, P in enumerate(prefs):
            st = max(0, P - (swa + 1)) if i in loc else 0
            ka = torch.cat([ckv[b][i][0][st:P], kq[b]])
            va = torch.cat([ckv[b][i][1][st:P], vq[b]])
            outs.append(_df_attn(q[b], ka, va, gqa, hd).reshape(w_, hq * hd))
        hm = x + fl(torch.stack(outs), i, MW.o_proj)
        mi = _rms(hm, lw(i, W.post_ln_gamma), eps, BF16)
        gu = F.silu(fl(mi, i, MW.gate_proj).float()) * fl(mi, i, MW.up_proj).float()
        x = hm + fl(gu.to(BF16), i, MW.down_proj)
    return _rms(x, rw(W.final_ln_gamma), eps, BF16).reshape(-1, H), torch.stack(frl)


def _slice_zz(ts, cp, r):
    cs, cls = [], []
    for tb in ts:
        L = int(tb.shape[0])
        pr = (L + 2 * cp - 1) // (2 * cp)
        pt = F.pad(tb, (0, 0) * (tb.ndim - 1) + (0, 2 * pr * cp - L))
        f0, b0 = r * pr, (2 * cp - r - 1) * pr
        cs.append(torch.cat([pt[f0 : f0 + pr], pt[b0 : b0 + pr]])), cls.append(2 * pr)
    return torch.cat(cs), cls


def _mk_cp_info(alens, plens, cp, r, dev):
    pr_c, pr_s = [[] for _ in range(cp)], [[] for _ in range(cp)]
    mks, shs, off = [], [], 0
    for L in alens:
        pr = (L + 2 * cp - 1) // (2 * cp)
        mks.append((torch.arange(2 * pr * cp, dtype=I32) < L).to(I32))
        for rr in range(cp):
            f0, b0 = rr * pr, (2 * cp - rr - 1) * pr
            ix = (*range(f0, f0 + pr), *range(b0, b0 + pr))
            pr_c[rr].append(2 * pr), pr_s[rr].extend(off + i for i in ix)
            shs.append(_i32(ix, "cpu")) if rr == r else None
        off += 2 * pr * cp
    mask, flat = torch.cat(mks), [s for rr in range(cp) for s in pr_s[rr]]
    rest = torch.zeros(int(mask.numel()), dtype=I32)
    rest[flat] = torch.arange(len(flat), dtype=I32)
    inf = cops.PyContextParallelParams()
    inf.prefill_cp_chunk_lengths = _i32(pr_c[r], "cpu")
    inf.prefill_qkv_padding_mask_cpu = mask
    inf.prefill_qkv_restore_indice_cpu = rest
    inf.prefill_qkv_padding_mask = mask.to(dev)
    inf.prefill_qkv_restore_indice = rest.to(dev)
    inf.prefill_shuffle_indices = torch.cat(shs).to(dev)
    inf.prefill_actual_input_lengths_cpu = _i32(alens, "cpu")
    inf.prefill_prefix_lengths_cpu = _i32(plens, "cpu")
    return inf


@contextlib.contextmanager
def _dist_ctx(rank, ws, rdv, *, is_dp):
    from rtp_llm.models_py.distributed import collective_torch as col

    faulthandler.dump_traceback_later(90, repeat=False)
    try:
        to = (torch.cuda.set_device(rank), datetime.timedelta(seconds=90))[1]
        dist.init_process_group("nccl", f"file://{rdv}", to, ws, rank)
        gloo = dist.new_group(backend="gloo", timeout=to)
        gm, w_ = col._group_map, dist.group.WORLD
        gm.clear()
        col._stage_gloo_group = gloo
        gm[col.Group.WORLD] = gm[col.Group.STAGE] = w_
        pk = "tp_size tp_rank dp_size dp_rank pp_size world_size"
        if is_dp:
            gm[col.Group.DP] = w_
            gm[col.Group.TP] = [dist.new_group(ranks=[rr]) for rr in range(ws)][rank]
        else:
            gm[col.Group.TP] = w_
        pv = [1, 0, ws, rank, 1, ws] if is_dp else [ws, rank, 1, 0, 1, ws]
        col._parallelism_config, col._initialized = _NS(**_dz(pk, pv)), True
        yield gloo, torch.device(f"cuda:{rank}")
    finally:
        col._group_map.clear(), faulthandler.cancel_dump_traceback_later()
        col._stage_gloo_group, col._initialized = None, False
        dist.destroy_process_group() if dist.is_initialized() else None


def _dist_pc(rank, ws, *, is_dp):
    pc = ops.ParallelismConfig()
    pc.world_rank = pc.local_rank = pc.ep_rank = rank
    pc.world_size = pc.local_world_size = pc.ep_size = ws
    pc.tp_size, pc.tp_rank = (1, 0) if is_dp else (ws, rank)
    pc.dp_size, pc.dp_rank = (ws, rank) if is_dp else (1, 0)
    if not is_dp:
        pc.prefill_cp_config.method = ops.CPRotateMethod.ALL_GATHER
        pc.prefill_cp_config.kv_cache_sharded = False
    return pc


def _init_dt(rank, ws, dev, td, w_cpu, *, is_dp, hw_cfg=None):
    mc = ink.Inkling2Loop._create_config(td)
    mc.attn_config.tokens_per_block, mc.capture_aux_hidden_layer_ids = 16, [2, 11, 12]
    pc, cfg = _dist_pc(rank, ws, is_dp=is_dp), ink.get_inkling2_config(mc)
    nl, el = int(cfg["num_logical_layers"]), int(mc.expert_num) // ws
    mw = ModelWeights(nl, str(dev), BF16)
    mw.global_weights = {k: v.to(dev) for k, v in w_cpu["global"].items()}
    sh_k, s0, s1 = set(tm._K13[:3] + tm._K2[:3]), rank * el, (rank + 1) * el
    sd = lambda k, v: (v[s0:s1].contiguous() if k in sh_k else v).to(dev)
    for i, lw in enumerate(w_cpu["layers"]):
        mw.weights[i] = {k: sd(k, v) for k, v in lw.items()}
    m = imd.Inkling2Model(mc, pc, mw, 8, py_hw_kernel_config=hw_cfg)
    c = H_.make_target_cache(mc, cfg, dev)
    return mc, m, (m.initialize(_NS(kv_cache=c)), c)[1]


def _cap_g(m, mi, c, gloo, wu=1):
    own, snap = m.prepare_fmha_impl(mi, is_cuda_graph=True), c.clone_buffers()
    [m(mi, fmha_impl=own) and c.restore_buffers(snap) for _ in range(wu)]
    g, _ = torch.cuda.CUDAGraph(), (_sy(), _b(gloo))
    with torch.cuda.graph(g):
        go = m(mi, fmha_impl=own)
    return (_sy(), c.restore_buffers(snap), _b(gloo)) and (g, own, go)


def _cp2_mtp_worker(rank, ws, rdv, td, tgts, prefs, anchors, seed):
    with _dist_ctx(rank, ws, rdv, is_dp=False) as (gloo, dev):
        _, m, _, _ = _mk_mtp_m(td, _dist_pc(rank, ws, is_dp=False), dev, seed=seed)
        tl = [int(t.shape[0]) for t in tgts]
        acc = [0, *itertools.accumulate((L + 23) // 16 + 1 for L in tl)]
        bts = [[*range(1 + a, 1 + b)] for a, b in zip(acc, acc[1:])]
        pr = [(t[:p], bt) for t, p, bt in zip(tgts, prefs, bts) if p > 0]
        if pr:
            pl = [int(x.shape[0]) for x, _ in pr]
            pbt = H_._pad_bt([bt for _, bt in pr], dev)
            ph = torch.cat([x.reshape(x.shape[0], -1).to(dev) for x, _ in pr])
            cup, ilp = _cu(pl, dev), _i32(pl, "cpu")
            m.forward_commit(_commit(ph, pbt, [0] * len(pr), True, cup, ilp))
        alens = [L - p for L, p in zip(tl, prefs)]
        rem = [t[p:].reshape(L - p, -1) for t, p, L in zip(tgts, prefs, tl)]
        loct, cl = _slice_zz(rem, ws, rank)
        cpi = _mk_cp_info(alens, prefs, ws, rank, dev)
        btt, cu_c, cl_c = H_._pad_bt(bts, dev), _cu(cl, dev), _i32(cl, "cpu")
        m.forward_commit(_commit(loct.to(dev, BF16), btt, prefs, True, cu_c, cl_c, cpi))
        out = m.forward_propose(_propose(anchors, tl, btt, m.block_size, dev))
        _save(gloo, td, f"res_cp2_mtp_{rank}.pt", _dc(out))


def _dp2_ep2_worker(rank, ws, rdv, td, w_cpu):
    with _dist_ctx(rank, ws, rdv, is_dp=True) as (gloo, dev):
        mc, m, c = _init_dt(rank, ws, dev, td, w_cpu, is_dp=True)
        if rank == 0:
            m(_pre([_i32([11, 22, 33, 44], "cpu")], [[1]], [0], _TTAGS, dev))
            snap = c.clone_buffers()
            eh, ea = _dc(m(_dec([55], [5], [[1]], _TTAGS, dev)))
            c.restore_buffers(snap)
            si, sq, sb = _i32([66], dev), _i32([6], dev), _i32([[1]], dev)
        else:
            em = lambda *sh: torch.empty(sh, dtype=I32, device=dev)
            si, sq, sb = em(0), em(0), em(0, 1)
            mie, s0 = _bmi(_da(sb, sq, 0), input_ids=si), (0, mc.hidden_size)
            assert all(m(mie).hidden_states.shape == s0 for _ in (0, 1))
        sa = _da(sb, sq, int(si.numel()))
        g, own, go = _cap_g(m, _bmi(sa, input_ids=si), c, gloo, wu=2)
        if rank == 0:
            c.restore_buffers(snap), si.copy_(_i32([55], dev)), sq.copy_(_i32([5], dev))
        own.prepare_cuda_graph(sa), g.replay()
        gh, ga = _dc(go) if rank == 0 else (None, None)
        p0 = (eh, ea, _mx(gh, eh), _mx(ga, ea)) if rank == 0 else (None, None, 0.0, 0.0)
        g.reset()
        del m, c
        hw = _NS(decode_capture_batch_sizes=[1, 4])
        _, m2, c2 = _init_dt(rank, ws, dev, td, w_cpu, is_dp=True, hw_cfg=hw)
        ls = [[11 + i, 21 + i] for i in range(4)] if rank == 0 else [[31, 41]]
        seqs, bts = [_i32(x, "cpu") for x in ls], [[1 + i] for i in range(len(ls))]
        m2(_pre(seqs, bts, [0] * len(ls), _TTAGS, dev))
        snap2, gs = c2.clone_buffers(), {}
        for bs in (4, 1):
            si2, sq2 = _i32([7 + rank] * bs, dev), _i32([3] * bs, dev)
            sb2 = _i32([[(i % len(ls)) + 1] for i in range(bs)], dev)
            sa2 = _da(sb2, sq2, bs)
            cg2 = _cap_g(m2, _bmi(sa2, input_ids=si2), c2, gloo)
            gs[bs] = (*cg2, sa2, (si2, sq2, sb2))
        lbs = 4 if rank == 0 else 1
        idsl, seql = ([*range(50, 54)] if rank == 0 else [77]), [3] * lbs
        eh2 = m2(_dec(idsl, seql, bts, _TTAGS, dev)).hidden_states.clone()
        g2, own2, go2, sa2, bfs = gs[lbs]
        [dst.copy_(_i32(v, dev)) for dst, v in zip(bfs, (idsl, seql, bts))]
        c2.restore_buffers(snap2), own2.prepare_cuda_graph(sa2), _b(gloo), g2.replay()
        _save(gloo, td, f"res_dp2_{rank}.pt", (*p0, _mx(go2.hidden_states, eh2)))
        [x[0].reset() for x in gs.values()]


def _cp2_ep2_target_worker(rank, ws, rdv, td, w_cpu, toks):
    with _dist_ctx(rank, ws, rdv, is_dp=False) as (gloo, dev):
        _, m, c = _init_dt(rank, ws, dev, td, w_cpu, is_dp=False)
        snap, L = c.clone_buffers(), int(toks.numel())
        tl, _ = _slice_zz([toks], ws, rank)
        cpi = _mk_cp_info([L], [0], ws, rank, dev)
        mi = _pre([tl], [[1, 2, 3, 4]], [0], _TTAGS, dev)
        for a in mi.attention_inputs.values():
            a.context_parallel_info = cpi
        cpo, saved = m(mi), [l.mlp._backend for l in m.layers]
        c.restore_buffers(snap), tm._set_ref(m)
        cpr = m(mi)
        for l, b in zip(m.layers, saved):
            l.mlp._backend = b
        assert m.requires_speculative_target_commit()
        ptx = c.clone_buffers()
        vkw = _dz("is_target_verify verify_prefix_lens verify_q_lens", [True, [L], [4]])
        m(_dec([101, 102, 103, 104], [L + 4], [[1, 2, 3, 4]], _TTAGS, dev, **vkw))
        assert m.prepare_speculative_target_commit(_i32([2], dev)) == ""
        assert all(m.finish_speculative_target_commit(f) == "" for f in (True, False))
        sn = c.clone_buffers()
        rbe = max(_mx(v, ptx[k]) for k, v in sn.items() if k[1] == _TTAGS[2])
        m._speculative_commit_enabled = False
        sh_i = cpi.prefill_shuffle_indices.cpu()
        _save(gloo, td, f"res_cp2_tgt_{rank}.pt", (*_dc(cpo), *_dc(cpr), sh_i, rbe))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2MtpRegistrationAndConfig(unittest.TestCase):
    def test_registration_and_cuda_graph_support(self) -> None:
        for cls in (ink.Inkling2, ink.Inkling2Mtp, ink.Inkling2LoopMtp):
            assert cls.support_cuda_graph(cls.__new__(cls))
        assert ModelFactory.get_model_cls("inkling2_mtp") is ink.Inkling2Mtp
        assert ModelFactory.get_model_cls("inkling2_loop_mtp") is ink.Inkling2LoopMtp

    def test_clamp_target_ids_and_kv_spec_descs(self) -> None:
        cl = imtp._clamp_target_layer_ids_for_validation([5, 23, 41, 48], 48)
        assert cl == [5, 23, 41, 47]
        with self.assertRaises(ValueError):
            imtp._clamp_target_layer_ids_for_validation([5, 47, 48], 48)
        descs = ink.build_inkling2_mtp_kv_cache_spec_descs(
            num_layers=3, hidden_size=2304, tokens_per_block=64
        )
        assert len(descs) == 3
        es = (ikv.SCONV_STATE_TAG, ops.KVCacheSpecType.OPAQUE_STATE, 64)
        for kvd, scd in descs:
            assert kvd.tag == ikv.FULL_KV_TAG and kvd.reuse.enable_prefix_reuse
            assert (scd.tag, scd.cache_type, scd.explicit_entry_count) == es
            assert scd.entry_elems == 2304 and scd.reuse.enable_prefix_reuse

    def test_weight_info_and_real_mini_checkpoint_loading(self) -> None:
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as td:
            _wjson(td, _mtp_cfg())
            mc = ink.Inkling2LoopMtp._create_config(td)
            m = ink.get_inkling2_mtp_config(mc)
            assert m["num_layers"] == 3 and m["raw_target_layer_ids"] == [2, 11, 23, 30]
            assert mc.dspark_target_layer_ids == [2, 11, 23, 29]
            assert (mc.dspark_markov_rank, mc.dspark_sample_from_anchor) == (64, False)
            pc = ops.ParallelismConfig()
            mw, raw = _build_mtp_w(mc, pc, _DEV)
            st = {ck: raw[wk] for ck, wk in zip(_GC_K.split(), _GW_K)}
            for i, (wk, s) in itertools.product(range(3), _L_MAP):
                st[f"layers.{i}.{s}"] = raw[f"layer.{i}.{wk}"]
            save_file(st, f"{td}/mtp.safetensors")
            wi = ink.Inkling2MtpWeightInfo(mc, pc, ops.HWKernelConfig(), None)
            gn = {w.name for w in wi.get_weight_info().weights}
            assert {W.dspark_rnn_proj_w, W.dspark_hidden_out_w, MW.fuse_weight} <= gn
            dw = wi.create_dynamic_weights()
            dyns = [d for d in dw if d.name == W.dspark_logit_softcap]
            assert dyns[0].process_fun({}).tolist() == [30.0, 500.0]
            mod = imd.Inkling2MtpModel(mc, pc, mw, max_generate_batch_size=8)
            assert mod.cuda_graph_input_hidden_size() == 1024
            assert (mod.fuse_alpha.float().sum(-1) - 1.0).abs().max().item() <= 1e-2
        mini = _ck("MINI", "Mini--1040c7393f82a68d2b0ae53d241c71e440ac7e17")
        small = _ck("SMALL", "Small--e5c86730e192c7bb39811cabdad82cdbbd66894e")
        if os.path.isdir(mini):
            mcr = ink.Inkling2LoopMtp._create_config(mini)
            assert (mcr.num_layers, mcr.hidden_size) == (3, 2304)
            assert mcr.dspark_target_layer_ids == [5, 23, 41, 47]
            md_ = ink.get_inkling2_mtp_config(mcr)
            assert md_["raw_target_layer_ids"] == [5, 23, 41, 48]
            str_ = load_file(f"{mini}/mtp.safetensors", device="cpu")
            assert "markov_head.rnn_proj.weight" in str_
            assert tuple(str_["fuse_weight"].shape) == (4, 4)
        if os.path.isdir(small):
            mcs = ink.Inkling2Mtp._create_config(small)
            assert (mcs.num_layers, mcs.hidden_size) == (5, 4608)
            assert mcs.dspark_target_layer_ids == [*range(5, 48, 6)]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2MtpKernels(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_mix_rmsnorm_and_neox_rope_parity(self) -> None:
        tgts, x = _bf((257, 4, 2304), _DEV), _bf((131, 24, 128), _DEV)
        al = torch.softmax(torch.randn((4,), device=_DEV), dim=0).to(BF16)
        rnw = lambda n: (0.5 + torch.rand((n,), dtype=BF16, device=_DEV)).contiguous()
        w, rw = rnw(2304), rnw(128)
        mo, mr = mk.mix_rmsnorm(tgts, al, w, eps=1e-6), _rmx(tgts, al, w)
        _chk("mix", mo, mr, 3.2e-2, 0.99999)
        inv_f = 1e6 ** -(torch.arange(0, 128, 2, dtype=F32, device=_DEV) / 128.0)
        pos = torch.arange(1020, 1151, dtype=I32, device=_DEV)
        ro = mk.rmsnorm_neox_rope(x, rw, inv_f, pos, eps=1e-6, inplace=False)
        _chk("rope", ro, _ref_rope(x, rw, inv_f, pos, 1e-6), 3.2e-2, 0.99999)

    def test_dflash_block_paged_attn_global_and_local_swa_parity(self) -> None:
        B, w_, hq, hkv, D, tb, swa = 4, 8, 24, 8, 128, 64, 1024
        prefs, kv = [0, 17, 1025, 1536], _bf((120, 2, hkv, tb, D), _DEV, 0.25)
        bt, ptr = torch.full((B, 28), -1, dtype=I32, device=_DEV), 0
        for b, p in enumerate(prefs):
            nb = max(1, (p + tb - 1) // tb)
            bt[b, :nb] = torch.arange(ptr, ptr + nb, dtype=I32, device=_DEV)
            ptr += nb
        q, kq, vq = [_bf((B, w_, h, D), _DEV, 0.5) for h in (hq, hkv, hkv)]
        for loc in (False, True):
            dk = {"sliding_window_size": swa, "is_local": loc}
            out = mk.dflash_block_paged_attn(q, kq, vq, kv, bt, _i32(prefs, _DEV), **dk)
            refs = []
            for b, p in enumerate(prefs):
                xs = torch.arange(max(0, p - swa - 1) if loc else 0, p, device=_DEV)
                bi, bo = bt[b, xs // tb].long(), (xs % tb).long()
                ka = torch.cat([kv[bi, 0, :, bo, :], kq[b]])
                va = torch.cat([kv[bi, 1, :, bo, :], vq[b]])
                refs.append(_df_attn(q[b], ka, va, hq // hkv, D))
            _chk(f"dflash_{loc}", out, torch.stack(refs), 2e-2, 0.9999)

    def test_scatter_gather_f_rnn_zero_and_multiblock(self) -> None:
        base = torch.zeros((8, 64, 256), dtype=BF16, device=_DEV)
        bt, src = _i32([[2, 5, 7], [1, 4, -1]], _DEV), _bf((200, 256), _DEV)
        r_ = _i32([0] * 130 + [1] * 70, _DEV).to(I64)
        p_ = _i32([*range(130), *range(70)], _DEV).to(I64)
        mk.scatter_f_rnn(src, base, bt, r_, p_, 64)
        g = mk.gather_f_rnn(base, bt, _i32([130, 0], _DEV), 256, 64)
        assert _mx(g[0], src[129]) == 0.0 and g[1].abs().max().item() == 0.0


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2MtpModelE2EAndCudaGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        _wjson(self.tmpdir.name, _mtp_cfg())
        res = _mk_mtp_m(self.tmpdir.name, ops.ParallelismConfig(), _DEV)
        self.mc, self.model, self.cache, self.raw = res

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_prefill_verify_overwrite_and_prefix_reuse_parity(self) -> None:
        m, cfg, r_ = self.model, ink.get_inkling2_mtp_config(self.mc), self.raw
        H, K, g = m.hidden_size, m.num_context_features, _gcpu(99)
        gen = lambda n: _bf((n, K, H), "cpu", 0.2, g)
        ctx0, ctx1 = gen(19), gen(37)
        bt = _i32([[1, 2, 3, 4, 0], [5, 6, 7, 8, 9]], _DEV)
        fc = lambda *a: m.forward_commit(_commit(*a))
        fp = lambda an, pr, b: m.forward_propose(_propose(an, pr, b, 8, _DEV))
        ref = lambda cs, an: _ref_dflash(r_, cfg, [t.to(_DEV) for t in cs], an, _DEV)
        cat = lambda *xs: torch.cat(xs).reshape(-1, K * H).to(_DEV)
        chk = lambda nm, a, b: _chk(nm, a, b, 5.5e-2, 0.9999)
        cu0, il0 = _i32([0, 19, 56], _DEV), _i32([19, 37], "cpu")
        fc(cat(ctx0, ctx1), bt, [0, 0], True, cu0, il0)
        out0, (rh0, rf0) = fp([17, 42], [19, 37], bt), ref([ctx0, ctx1], [17, 42])
        chk("mtp0", out0.hidden_states, rh0)
        fr0 = out0.mtp_target_hidden_states.view(2, 8, H)
        assert all(_mx(fr0[:, s], rf0) <= 3.2e-2 for s in range(8))
        v0, v1, v0b, v1b = [gen(8) for _ in range(4)]
        fc(cat(v0, v1), bt, [19, 37], False), fc(cat(v0b, v1b), bt, [22, 42], False)
        out1 = fp([101, 202], [25, 46], bt)
        c0, c1 = torch.cat([ctx0, v0[:3], v0b[:3]]), torch.cat([ctx1, v1[:5], v1b[:4]])
        chk("mtp1", out1.hidden_states, ref([c0, c1], [101, 202])[0])
        cold, btr = gen(44), _i32([[10, 11, 12, 13]], _DEV)
        fc(cat(cold[:32]), btr, [0], True), fc(cat(cold[32:]), btr, [32], True)
        chk("mtp_reuse", fp([77], [44], btr).hidden_states, ref([cold], [77])[0])

    def test_cuda_graph_capture_and_10_replays_commit_and_propose(self) -> None:
        m, c, B, w = self.model, self.cache, 2, 8
        H, K = m.hidden_size, m.num_context_features
        sh, sids = _bf((B * w, K * H), _DEV), _i32([0] * (B * w), _DEV)
        spref, sbt = _i32([16, 20], _DEV), _i32([[1, 2, 3, 4], [5, 6, 7, 8]], _DEV)
        sa = _mba([False, True, sbt, spref], is_cuda_graph=True)
        mic, mip = _bmi(sa, input_hiddens=sh), _bmi(sa, input_ids=sids)
        own = m.prepare_fmha_impl(mip, is_cuda_graph=True)
        assert type(own) is imd.Inkling2GraphOwner
        own.prepare_cuda_graph(sa)
        with self.assertRaises(RuntimeError):
            own.prepare_cuda_graph({ikv.FULL_KV_TAG: sa[ikv.FULL_KV_TAG]})
        snap0 = c.clone_buffers()
        [(m.forward_commit(mic, own), m.forward_propose(mip, own)) for _ in (0, 1)]
        c.restore_buffers(snap0)
        gc, gp = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gc):
            m.forward_commit(mic, own)
        with torch.cuda.graph(gp):
            cap = m.forward_propose(mip, own)
        _sy(), c.restore_buffers(snap0)
        es, gs, gcpu = c.clone_buffers(), snap0, _gcpu(777)
        bts = ([[1, 2, 3, 4], [5, 6, 7, 8]], [[21, 22, 23, 24], [25, 26, 27, 28]])
        for r in range(10):
            sh.copy_(_bf((B * w, K * H), "cpu", 0.2, gcpu).to(_DEV))
            spref.copy_(_i32([16 + r, 20 + r], _DEV))
            sids.copy_(_padq([30 + r, 50 + r], w, _DEV))
            sbt.copy_(_i32(bts[r % 2], _DEV))
            c.restore_buffers(es), m.forward_commit(mic)
            eh, ef = _dc(m.forward_propose(mip))
            es = c.clone_buffers()
            c.restore_buffers(gs), own.prepare_cuda_graph(sa)
            gc.replay(), gp.replay(), _sy()
            gs = c.clone_buffers()
            assert all(_mx(a, b) == 0.0 for a, b in zip(_dc(cap), (eh, ef)))
        gc.reset(), gp.reset()

    def test_rnn_markov_fold_softcap_and_vocab_mask_math(self) -> None:
        w1, rpw, rpb, how, hob, lm = [self.raw[k].to(_DEV) for k in _GW_K[6:12]]
        w2f, b2f = [(lm.double() @ x.double()).to(BF16) for x in (how, hob)]
        B, gam, H, R = 2, 7, self.model.hidden_size, w1.shape[1]
        bl = torch.randn((B, gam, lm.shape[0]), device=_DEV)
        sh, fr = _bf((B, gam, H), _DEV), _bf((B, H), _DEV)
        prev = torch.tensor([11, 22], device=_DEV)
        st = torch.zeros((B, R), dtype=BF16, device=_DEV)
        sc = lambda z: 30.0 * torch.tanh(z / 30.0)
        for s in range(gam):
            inp = torch.cat([st, w1[prev], sh[:, s], fr], -1)
            c0, c1, c2 = F.linear(inp, rpw, rpb).chunk(3, -1)
            gt, lat = torch.sigmoid(c0), torch.tanh(c2)
            st = (gt * st + (1.0 - gt).to(BF16) * torch.tanh(c1)).to(BF16)
            lf = sc(bl[:, s] + F.linear(lat, w2f, b2f).float())
            lu = sc(bl[:, s] + F.linear(F.linear(lat, how, hob), lm).float())
            lf[:, 500:] = lu[:, 500:] = float("-inf")
            assert _cos(lf[:, :500], lu[:, :500]) > 0.99999
            assert torch.isneginf(lf[:, 500:]).all()
            prev = lf.argmax(dim=-1)


@unittest.skipUnless(_HAS_2GPU, "Requires >= 2 GPUs")
class TestInkling2Distributed2GPU(unittest.TestCase):
    def test_2gpu_cp2_mtp_prefill_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _wjson(td, _mtp_cfg())
            _, m1, _, _ = _mk_mtp_m(td, ops.ParallelismConfig(), _DEV, seed=55)
            H, K, g = m1.hidden_size, m1.num_context_features, _gcpu(321)
            ft = [_bf((L, K, H), "cpu", 0.2, g) for L in (67, 53)]
            bt1 = _i32([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0]], _DEV)
            h1 = torch.cat(ft).reshape(-1, K * H).to(_DEV)
            cu1, il1 = _i32([0, 67, 120], _DEV), _i32([67, 53], "cpu")
            m1.forward_commit(_commit(h1, bt1, [0, 0], True, cu1, il1))
            rh, rf = _dc(m1.forward_propose(_propose([19, 31], [67, 53], bt1, 8, _DEV)))
            _spawn(_cp2_mtp_worker, (2, f"{td}/r0", td, ft, [0, 16], [19, 31], 55))
            for r in (0, 1):
                h, fr = _load(td, f"res_cp2_mtp_{r}.pt")
                assert _mx(h, rh) == 0.0 and _mx(fr, rf) == 0.0

    def test_2gpu_dp2_ep2_with_idle_rank_and_cp2_ep2_target_tx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m1, _, _, mw1, c1 = _im(_DEV, True, 18, [16, 17], [2, 11, 12], seed=88)
            ckw = {"is_loop": True, "num_physical_layers": 18, "mxfp8_layers": [16, 17]}
            tm._write_synthetic_target_cfg(td, **ckw)
            g_c = {k: _c(v) for k, v in mw1.global_weights.items()}
            l_c = [{k: _c(v) for k, v in lw.items()} for lw in mw1.weights]
            w_cpu, snap = {"global": g_c, "layers": l_c}, c1.clone_buffers()
            m1(_pre([_i32([11, 22, 33, 44], "cpu")], [[1]], [0], _TTAGS, _DEV))
            rdh, rda = _dc(m1(_dec([55], [5], [[1]], _TTAGS, _DEV)))
            tcp = (c1.restore_buffers(snap), torch.arange(10, 49, dtype=I32))[1]
            cpmi = _pre([tcp], [[1, 2, 3, 4]], [0], _TTAGS, _DEV)
            rch, rca = _dc(m1(cpmi))
            c1.restore_buffers(snap), tm._set_ref(m1)
            rceh, rcea = _dc(m1(cpmi))
            _spawn(_dp2_ep2_worker, (2, f"{td}/rdv_dp2", td, w_cpu))
            r0, r1 = _load(td, "res_dp2_0.pt"), _load(td, "res_dp2_1.pt")
            assert (r0[2], r0[3], r0[4], r1[4]) == (0.0, 0.0, 0.0, 0.0)
            assert _cos(r0[0], rdh) > 0.999 and _cos(r0[1], rda) > 0.999
            _spawn(_cp2_ep2_target_worker, (2, f"{td}/rdv_cp2", td, w_cpu, tcp))
            for r in (0, 1):
                hl, al, hrl, arl, shuf, rbe = _load(td, f"res_cp2_tgt_{r}.pt")
                rm = shuf < int(tcp.numel())
                ri = shuf[rm].long()
                c_ = lambda a, b, th: _cos(a[rm], b.index_select(0, ri)) > th
                assert rbe == 0.0 and c_(hl, rch, 0.95) and c_(al, rca, 0.97)
                assert c_(hrl, rceh, 0.999) and c_(arl, rcea, 0.999)

    def test_inkling2_tokenizer_dp_ep_graph_consensus_and_aux_replay(self) -> None:
        assert tfr.ensure_tokenizer_registered("inkling2")
        assert tfr.ensure_tokenizer_registered("inkling2_loop")
        with tempfile.TemporaryDirectory() as td:
            _wjson(td, _mtp_cfg(is_loop=False))
            cfg = ink.Inkling2._create_config(td)
        pc_b = _dist_pc(0, 2, is_dp=False)
        pc_b.prefill_cp_config.kv_cache_sharded = True
        with self.assertRaisesRegex(ValueError, "INKLING2_CP_SHARDED_KV_UNSUPPORTED"):
            imd.Inkling2Model(cfg, pc_b, ModelWeights(0, "cpu", BF16), 4)
        f_ = imd.Inkling2Model.__new__(imd.Inkling2Model)
        fk = "_has_hw_capture_cfg _dp_ep_capture_max_bs _dp_ep_capture_max_tokens"
        fk += " _dp_ep_capture_pad_by_qlen _synced_stage_max_tokens dp_size ep_size"
        fk += " _sconv_graph_transactions _sconv_transaction _mtp_graph_aux_buffers"
        fk += " _mtp_target_hidden_states _mtp_target_hidden_valid_tokens"
        fv = [True, 4, 0, {}, None, 2, 2, {}, None, {}, None, 0]
        f_.__dict__.update(_dz(fk, fv))
        po, kw = mock.patch.object, {"device": _DEV, "capturing": True}
        p1 = po(dist, "is_initialized", return_value=True)
        p2 = po(dist, "get_backend", return_value="gloo")
        cs_ = (([4, 0, 0, 3, -1], False, 4), ([4, 0, 0, 1, -1], True, None))
        with p1, p2:
            fn = f_._resolve_dp_ep_stage_max_tokens
            assert [fn(4, q_len=1, **kw), fn(12, q_len=3, **kw)] == [4, 12]
            assert f_._dp_ep_capture_pad_by_qlen == {1: 4, 3: 12}
            for vec, ecg, esync in cs_:
                vt = torch.tensor(vec, dtype=I64)
                se = lambda t, *_, **__: t.copy_(vt.to(t.device))
                with po(dist, "all_reduce", side_effect=se):
                    cg = f_.prepare_moe_forward(2, False, True, q_len=1)
                    assert (cg, f_._synced_stage_max_tokens) == (ecg, esync)
        o_ = lambda n, v: torch.full((n, 16), float(v), device=_DEV)
        ad, av = o_(4, 1), o_(12, 2)
        a_d, a_v = cops.PyAttentionInputs(), cops.PyAttentionInputs()
        a_d.is_target_verify, a_v.is_target_verify = False, True
        id_ = cops.PyModelInputs(input_ids=_i32([0] * 3, _DEV), attention_inputs=a_d)
        iv = cops.PyModelInputs(input_ids=_i32([0] * 9, _DEV), attention_inputs=a_v)
        for buf, inp in ((ad, id_), (av, iv)):
            f_._mtp_target_hidden_states = buf
            f_.on_cuda_graph_capture(4, inp)
        f_._mtp_target_hidden_states, f_._mtp_target_hidden_valid_tokens = o_(20, 0), 20
        for inp, eb, en in ((id_, ad, 3), (iv, av, 9)):
            f_.on_cuda_graph_replay(4, inp)
            assert f_._mtp_target_hidden_states is eb
            no = f_.get_mtp_target_hidden_states(-1).shape[0]
            assert (f_._mtp_target_hidden_valid_tokens, no) == (en, en)


if __name__ == "__main__":
    unittest.main(verbosity=2)
