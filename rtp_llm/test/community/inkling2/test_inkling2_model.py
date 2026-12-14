"""Synthetic unit & integration tests for unified Inkling2Model (Small & Mini)."""

from __future__ import annotations

import json
import tempfile
import unittest
from types import SimpleNamespace as _NS

import torch
import torch.nn.functional as F
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2 import desc as dsc
from rtp_llm.models.inkling2 import kv_cache as ikv
from rtp_llm.models.inkling2.weight import INKLING2_W as IW
from rtp_llm.models_py.model_desc import inkling2 as imd
from rtp_llm.models_py.modules.inkling2 import moe as imoe
from rtp_llm.ops import ParallelismConfig
from rtp_llm.test.community.inkling2 import inkling2_test_helpers as H_
from rtp_llm.utils.model_weight import W

BF16, F32, I32 = H_.BF16, H_.F32, H_.I32
_i32, _cos, _rms, _dz = H_.i32, H_.cos_sim, H_.ref_t5_rmsnorm, H_._dz
_pre, _dec, _mkc = H_.build_prefill_inputs, H_.build_decode_inputs, H_.make_target_cache
_ba, _bmi = H_.build_py_attn_inputs, H_.build_py_model_inputs
_W = lambda s: [IW.__dict__[k] for k in s.split()]
_AM_K = "wq_du wk_dv wv_dv wr_du gate_attn wo_ud q_l2_clip_scale"
_AM_K += " rel_l2_clip_scale rel_logits_proj"
_ATTN_W_MAP = [(k, IW.__dict__[f"attn_{k}"]) for k in _AM_K.split()]
_ATTN_W_MAP.append(("attn_sink_proj", IW.attn_sink_proj))
_K13 = _W("moe_w13_weight moe_w13_scale moe_w13_amax moe_w13_denom")
_K2 = _W("moe_w2_weight moe_w2_scale moe_w2_amax moe_w2_denom")
_NKS3 = _W("q_input_norm_weight k_input_norm_weight v_input_norm_weight")
_BK = "hidden_size intermediate_size num_hidden_layers num_attention_heads"
_BK += " num_key_value_heads head_dim d_rel rel_extent sliding_window_size"
_BK += " sconv_kernel_size log_scaling_n_floor log_scaling_alpha"
_BK += " qk_l2_clip_threshold rel_l2_clip_threshold rms_norm_eps"
_BK += " use_value_norm_no_gamma n_layers_per_attn_res_block"
_BK += " attn_res_normalize_values n_routed_experts num_experts_per_tok"
_BK += " mlp_gate_softcap mlp_up_softcap route_scale use_gate_bias vocab_size"
_BK += " unpadded_vocab_size final_logit_softcapping q_bias o_bias"
_BV = [256, 128, 12, 4, 2, 128, 16, 128, 64, 4, 8192, 0.1, 22.627416997969522]
_BV += [8.0, 1e-6, True, 6, True, 8, 2, 4.0, 25.0, 8.0, True, 512, 500, 30.0]
_BASE_TXT = _dz(_BK, _BV + [False, False])
_LD = _dz("core_start core_end num_passes gate_rank is_varloop", [6, 12, 3, 16, False])
_ALK = "attn_res_mlp_query mlp_norm_weight attn_wq_du attn_wk_dv attn_wv_dv"
_ALK += " attn_wr_du attn_gate_attn attn_sink_proj attn_wo_ud attn_q_l2_clip_scale"
_ALK += " attn_rel_l2_clip_scale attn_rel_logits_proj attn_sconv_weight"
_ALK += " mlp_sconv_weight moe_gate_weight moe_gate_bias"
_ALK_W, _LOC_K = _W(_ALK), _W("attn_norm_weight k_sconv_weight v_sconv_weight")
_GLB_K = _W("k_sconv_static_w v_sconv_static_w k_sconv_weight_proj v_sconv_weight_proj")
_ATT_AK = "num_heads num_kv_heads head_dim d_rel is_local sliding_window_size"
_ATT_AK += " rel_extent qk_l2_clip_threshold rel_l2_clip_threshold"
_ATT_AK += " log_scaling_n_floor log_scaling_alpha k_sconv v_sconv"
_RM_K = "num_physical_layers:num_hidden_layers num_heads:num_attention_heads"
_RM_K += " num_kv_heads:num_key_value_heads top_k:num_experts_per_tok"
_RM = dict(p.split(":") for p in _RM_K.split())
_fw = lambda m, x: m(x).hidden_states
_pf = lambda m, s, b, p, d, **k: _fw(m, _pre(s, b, p, m._expected_cache_tags, d, **k))
_df = lambda m, t, l, b, d, **k: _fw(m, _dec(t, l, b, m._expected_cache_tags, d, **k))
_DEV = torch.device("cuda:0")


def _set_ref(m):
    for l in m.layers:
        l.mlp._backend = "reference"


def _target_raw_cfg(is_loop, **kw):
    t = {**_BASE_TXT}
    for k, v in kw.items():
        if v is not None:
            t[_RM[k] if k in _RM else k] = v
    np_ = t["num_hidden_layers"]
    dl = [i for i in range(np_) if i % 6 != 5]
    loc = t["local_layer_ids"] if "local_layer_ids" in t else dl
    mx = t["mxfp8_layers"] if "mxfp8_layers" in t else []
    nv = [i for i in range(np_) if i not in set(mx)]
    uk = "model_type swa_num_attention_heads swa_num_key_value_heads swa_head_dim"
    uk += " local_layer_ids mxfp8_layers nvfp4_layers loop_config"
    uv = ["inkling2_loop_text" if is_loop else "inkling2_text"]
    uv += [t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]]
    uv += [loc, mx, nv, dict(_LD) if is_loop else None]
    t.update(_dz(uk, uv))
    mt = "inkling2_loop" if is_loop else "inkling2"
    return {"model_type": mt, "text_config": t}, nv, mx


def _write_synthetic_target_cfg(tmpdir, *, is_loop, **kw):
    raw, nv, mx = _target_raw_cfg(is_loop, **kw)
    ts = lambda ls: [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in ls]
    pk, ms = "compute_dtype weight_transform tensors", (("nvfp4", nv), ("mxfp8", mx))
    pgs = [_dz(pk, [m, f"{m}_nearest", ts(l)]) for m, l in ms]
    hfq = {"quant_method": "inkling2", "model": {"parameter_groups": pgs}}
    for fn, obj in (("config.json", raw), ("hf_quant_config.json", hfq)):
        open(f"{tmpdir}/{fn}", "w").write(json.dumps(obj))


def _make_inkling2_test_config(*, is_loop, **kw):
    pop = lambda k, d: kw.pop(k) if k in kw else d
    aux, tp = pop("capture_aux_layer_ids", None), pop("tp_size", 1)
    tr, ep, er = pop("tp_rank", 0), pop("ep_size", 1), pop("ep_rank", 0)
    with tempfile.TemporaryDirectory() as td:
        _write_synthetic_target_cfg(td, is_loop=is_loop, **kw)
        mc = (dsc.Inkling2Loop if is_loop else dsc.Inkling2)._create_config(td)
    mc.attn_config.tokens_per_block = 16
    if aux:
        mc.capture_aux_hidden_layer_ids = list(aux)
    pc = ParallelismConfig()
    pc.tp_size, pc.tp_rank, pc.ep_size, pc.ep_rank = tp, tr, ep, er
    return mc, pc, dsc.get_inkling2_config(mc)


def _build_synthetic_weights(mc, pc, cfg, dev, *, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    rn = lambda sh, s=0.05, dt=BF16: (torch.randn(sh, generator=g) * s).to(dev, dt)
    o1 = lambda sh: torch.ones(sh, dtype=BF16, device=dev)
    H, E, I = int(mc.hidden_size), int(mc.expert_num), int(mc.moe_inter_size)
    tp, ep = int(pc.get_attn_tp_size()), int(pc.ep_size)
    el, np_ = E // ep, int(cfg["num_physical_layers"])
    nl, loc_s = int(cfg["num_logical_layers"]), {int(i) for i in cfg["local_layer_ids"]}
    mx_s = {int(i) for i in cfg["mxfp8_layers"]} if "mxfp8_layers" in cfg else set()
    lc, mw = cfg["loop_config"], ModelWeights(nl, str(dev), BF16)
    gks = [W.embedding, IW.embed_norm_weight, W.final_ln_gamma, W.lm_head]
    gvs = [rn((mc.vocab_size, H // tp), 0.2), o1((H,)), o1((H,))]
    gvs += [rn((mc.vocab_size // tp, H), 0.1), rn((H,), 0.1, F32)]
    mw.global_weights = dict(zip(gks + [IW.attn_res_output_query], gvs))
    if lc:
        cs, ce, gr = int(lc["core_start"]), int(lc["core_end"]), int(lc["gate_rank"])
        mw.global_weights[IW.loop_cross_pass_queries] = rn((ce - cs, 4, H), 0.1, F32)
    ac, dr = mc.attn_config, int(cfg["d_rel"])
    rer, swa = int(cfg["rel_extent"]), int(cfg["sliding_window_size"])
    for p in range(np_):
        is_loc, is_mx = p in loc_s, p in mx_s
        hq = int(cfg["swa_num_attention_heads"] if is_loc else ac.head_num) // tp
        kvt = int(cfg["swa_num_key_value_heads"] if is_loc else ac.kv_head_num)
        hkv = ikv.resolve_local_kv_heads(kvt, tp)
        hd = int(cfg["swa_head_dim"] if is_loc else ac.size_per_head)
        re_, qd, kvd = (min(rer, swa) if is_loc else rer), hq * hd, hkv * hd
        lv = [rn((H,), 0.1, F32), o1((H,)), rn((qd, H)), rn((kvd, H)), rn((kvd, H))]
        lv += [rn((hq * dr, H)), rn((qd, H)), rn((hq, H)), rn((H, qd)), o1((hq, hd))]
        lv += [o1((hq, dr)), rn((dr, re_)), rn((H, 1, 4), 0.25), rn((H, 1, 4), 0.25)]
        lv += [rn((E, H), 0.1), torch.linspace(-4.0, 4.0, E, dtype=F32, device=dev)]
        lw = dict(zip(_ALK_W, lv))
        if p >= 1:
            lw[IW.attn_res_attn_query] = rn((H,) if is_loc else (3, H), 0.1, F32)
        if is_loc:
            sc = lambda: rn((kvd, 1, 4), 0.25)
            lw.update(zip(_LOC_K, [o1((H,)), sc(), sc()]))
        else:
            lw.update({k: o1((H,)) for k in _NKS3})
            gv = [rn((4, kvd), 0.25), rn((4, kvd), 0.25), rn((hkv * 4, H), 0.1)]
            lw.update(zip(_GLB_K, gv + [rn((hkv * 4, H), 0.1)]))
        if lc and cs <= p < ce:
            for cn in IW.CONTROLLER_NAMES:
                ck = lambda s: IW.controller_key(cn, f"{s}_weight")
                lw[ck("down")] = rn((gr, 2 * H), 0.08)
                lw[ck("forget")], lw[ck("gain")] = rn((H, gr), 0.08), rn((H, gr), 0.08)
        w13, w2 = rn((el, 2 * I, H), 0.03, F32), rn((el, H, I), 0.03, F32)
        pk_f = H_.pack_synthetic_mxfp8 if is_mx else H_.pack_synthetic_nvfp4
        k13, k2 = (_K13[:2], _K2[:2]) if is_mx else (_K13, _K2)
        lw.update(zip(k13, pk_f(w13))), lw.update(zip(k2, pk_f(w2)))
        mw.weights[p] = lw
    return mw


def _ref_moe(x, lw, is_mx, k, rs, gcap, ucap):
    sc = torch.sigmoid(F.linear(x.float(), lw[IW.moe_gate_weight].float()))
    gb = lw[IW.moe_gate_bias].float()[None]
    _, idx = torch.topk(sc + gb, k=k, dim=-1, sorted=False)
    rw = torch.gather(sc, 1, idx)
    tw = (rw / rw.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * rs
    dq = imoe.dequantize_inkling2_mxfp8 if is_mx else imoe.dequantize_inkling2_nvfp4
    k13, k2 = (_K13[:2], _K2[:2]) if is_mx else (_K13, _K2)
    w13, w2 = dq(*(lw[kk] for kk in k13)).float(), dq(*(lw[kk] for kk in k2)).float()
    out, xf = torch.zeros_like(x, dtype=F32), x.float()
    situ = imoe.inkling2_situ_reference
    for t in range(x.shape[0]):
        for ki in range(k):
            e = int(idx[t, ki].item())
            act = situ(F.linear(xf[t : t + 1], w13[e]), gcap, ucap)
            out[t : t + 1] += tw[t, ki] * F.linear(act, w2[e])
    return out.to(x.dtype)


def _gn(h, msg, lw, ctrl, nk):
    if msg is None:
        return _rms(h, lw[nk], out_dtype=BF16)
    ck = IW.controller_key
    ws = [lw[ck(ctrl, f"{s}_weight")] for s in "down forget gain".split()]
    return H_.ref_message_gate(h, msg, *ws, norm_weight=lw[nk], out_dtype=BF16)


def _ref_seq(ids, mc, cfg, mw, *, mm_override=None):
    g, lc = mw.global_weights, cfg["loop_config"]
    qcp = g[IW.loop_cross_pass_queries] if lc else None
    cs = int(lc["core_start"]) if lc else -1
    loc_s = {int(i) for i in cfg["local_layer_ids"]}
    mx_s = {int(i) for i in cfg["mxfp8_layers"]} if "mxfp8_layers" in cfg else set()
    pos = torch.arange(int(ids.shape[0]), dtype=I32, device=ids.device)
    emb = F.embedding(ids.long(), g[W.embedding].to(ids.device))
    hidden = _rms(emb, g[IW.embed_norm_weight])
    if mm_override is not None:
        for feat, loc in zip(*mm_override):
            hidden[loc : loc + feat.shape[0]] = feat.to(hidden.dtype)
    blks, part, slen, sp, pb, pbef = [], hidden.float(), 0, None, [], {}
    ac, ar_f = mc.attn_config, H_.ref_block_attn_res
    sc_f, dc_f = H_.ref_static_sconv, H_.ref_dynamic_sconv
    ck = "qk_l2_clip_threshold rel_l2_clip_threshold log_scaling_n_floor"
    ck += " log_scaling_alpha route_scale mlp_gate_softcap mlp_up_softcap"
    ck += " d_rel sliding_window_size rel_extent"
    qth, rth, nf, al, rs, gc_, uc, dr, swa, rer = [cfg[k] for k in ck.split()]
    an, c3 = IW.attn_norm_weight, "attn k v".split()
    for st in dsc.get_inkling2_logical_schedule(mc):
        if lc:
            if st.physical_idx == cs and st.pass_idx == 0:
                slen, sp = len(blks), part.clone()
            elif st.pass_idx > 0 and st.loop_layer_idx == 0:
                pb = [b.clone() for b in blks[slen + 1 :]] + [part.clone()]
                blks, part = blks[:slen], sp.clone()
        pbef[st.logical_idx] = part.to(BF16).clone()
        p, lw = st.physical_idx, mw.weights[st.physical_idx]
        is_loc = p in loc_s
        hq = int(cfg["swa_num_attention_heads"] if is_loc else ac.head_num)
        hkv = int(cfg["swa_num_key_value_heads"] if is_loc else ac.kv_head_num)
        hd = int(cfg["swa_head_dim"] if is_loc else ac.size_per_head)
        msgs = None
        if lc and st.pass_idx:
            msgs = ar_f(torch.stack(pb), qcp[st.loop_layer_idx])
        cst = torch.stack(blks + [part])
        mg = lambda i: None if msgs is None else msgs[i]
        if p == 0:
            qh = kh = vh = _rms(part.to(BF16), lw[an])
        else:
            hs = ar_f(cst, lw[IW.attn_res_attn_query])
            h3, nk3 = ([hs[0]] * 3, [an] * 3) if is_loc else (hs, _NKS3)
            qh, kh, vh = [_gn(h3[i], mg(i), lw, c, nk3[i]) for i, c in enumerate(c3)]
        if is_loc:
            ksc, vsc = [lambda x, w=lw[k]: sc_f(x, w)[0] for k in _LOC_K[1:]]
        else:
            a1, a2, b1, b2 = [lw[k] for k in _GLB_K]
            ksc = lambda x, a=a1, b=b1: dc_f(x, kh, a, b, hkv)[0]
            vsc = lambda x, a=a2, b=b2: dc_f(x, vh, a, b, hkv)[0]
        re_ = min(rer, swa) if is_loc else rer
        av = [hq, hkv, hd, dr, is_loc, swa, re_, qth, rth, nf, al, ksc, vsc]
        amap = {k: lw[w] for k, w in _ATTN_W_MAP}
        ar = H_.ref_inkling2_attention(qh, kh, vh, pos, amap, **_dz(_ATT_AK, av))[0]
        ao = sc_f(ar, lw[IW.attn_sconv_weight])[0]
        blks.append(part) if st.is_block_boundary else None
        part = ao.float() if st.is_block_boundary else part + ao.float()
        hm = ar_f(torch.stack(blks + [part]), lw[IW.attn_res_mlp_query])[0]
        mi = _gn(hm, mg(3), lw, "mlp", IW.mlp_norm_weight)
        mr = _ref_moe(mi, lw, p in mx_s, int(mc.moe_k), rs, gc_, uc)
        part = part + sc_f(mr, lw[IW.mlp_sconv_weight])[0].float()
    oa = ar_f(torch.stack(blks + [part]), g[IW.attn_res_output_query])[0]
    fh = _rms(oa, g[W.final_ln_gamma], out_dtype=BF16)
    cap = float(cfg["final_logit_softcapping"])
    lg = cap * torch.tanh(F.linear(fh.float(), g[W.lm_head].float()) / cap)
    lg[:, int(cfg["unpadded_vocab_size"]) :] = float("-inf")
    return fh, lg, pbef


def _init_m(dev, is_loop, n, mx=None, aux=None, nb=32, seed=42, pad=0):
    ck = _dz("num_physical_layers mxfp8_layers capture_aux_layer_ids", [n, mx, aux])
    mc, pc, cfg = _make_inkling2_test_config(is_loop=is_loop, **ck)
    mw = _build_synthetic_weights(mc, pc, cfg, dev, seed=seed)
    m = imd.Inkling2Model(mc, pc, mw, max_generate_batch_size=16)
    c = _mkc(mc, cfg, dev, nb, pad)
    assert m.initialize(_NS(kv_cache=c))
    return m, mc, cfg, mw, c


class TestInkling2DeviceMetadataFlags(unittest.TestCase):
    def test_models_and_graph_owner_advertise_device_only_flags(self) -> None:
        for cls in (imd.Inkling2Model, imd.Inkling2MtpModel):
            assert cls.__new__(cls).supports_device_only_attention_metadata
        own = imd.Inkling2GraphOwner(("full_kv", "sconv_state"))
        for o in (imd.Inkling2GraphOwner, own):
            assert o.cuda_graph_uses_device_metadata
            assert o.skip_host_block_table_mirror_d2h


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2Model(unittest.TestCase):
    def setUp(self) -> None:
        torch.cuda.set_device(0)

    def test_linear_small_style_prefill_and_decode_parity(self) -> None:
        m, mc, cfg, mw, _ = _init_m(_DEV, False, 12, [*range(6, 12)], pad=16)
        unp, am = cfg["unpadded_vocab_size"], lambda t: int(torch.argmax(t).item())
        s0, s1 = _i32([11, 22, 33, 44, 55], _DEV), _i32([*range(101, 108)], _DEV)
        sc, m.kv_cache = m.kv_cache, None
        assert tuple(_pf(m, [s0], [[1]], [0], _DEV).shape) == (5, mc.hidden_size)
        m.kv_cache = sc
        po = _pf(m, [s0, s1], [[1, 2], [3, 4]], [0, 0], _DEV)
        m.forward_post_layers(po)
        ref = lambda s: _ref_seq(s, mc, cfg, mw)[:2]
        (rh0, rl0), (rh1, rl1) = ref(s0), ref(s1)
        assert _cos(po[:5], rh0) > 0.95 and _cos(po[5:], rh1) > 0.95
        sb = [l.mlp._backend for l in m.layers]
        _set_ref(m)
        pro = _pf(m, [s0, s1], [[1, 2], [3, 4]], [0, 0], _DEV)
        prl = m.forward_post_layers(pro)
        assert _cos(pro[:5], rh0) > 0.999 and _cos(pro[5:], rh1) > 0.999
        c9 = lambda a, b: _cos(a, b) > 0.999
        assert c9(prl[4, :unp], rl0[4, :unp]) and c9(prl[11, :unp], rl1[6, :unp])
        c0, c1, dl = s0, s1, prl
        for si in range(3):
            t0, t1 = am(prl[4] if si == 0 else dl[0]), am(prl[11] if si == 0 else dl[1])
            dh = _df(m, [t0, t1], [len(c0) + 1, len(c1) + 1], [[1, 2], [3, 4]], _DEV)
            dl = m.forward_post_layers(dh)
            c0, c1 = [torch.cat([c, _i32([t], _DEV)]) for c, t in ((c0, t0), (c1, t1))]
            for idx, cur in enumerate((c0, c1)):
                rh, rl = ref(cur)
                assert _cos(dh[idx], rh[-1]) > 0.999 and am(dl[idx]) == am(rl[-1])
        for l, b in zip(m.layers, sb):
            l.mlp._backend = b

    def test_loop_prefill_chunked_prefix_verify_decode_parity(self) -> None:
        m, mc, cfg, mw, _ = _init_m(_DEV, True, 18, nb=48, seed=7)
        unp = cfg["unpadded_vocab_size"]
        re = lambda c=None: m.initialize(_NS(kv_cache=c or _mkc(mc, cfg, _DEV, 48)))
        full = torch.arange(10, 30, dtype=I32, device=_DEV)
        rh, rl, _ = _ref_seq(full, mc, cfg, mw)
        hf = _pf(m, [full], [[1, 2]], [0], _DEV)
        lf = m.forward_post_layers(hf)
        assert _cos(hf, rh) > 0.85 and _cos(lf[:, :unp], rl[:, :unp]) > 0.85
        re()
        h0 = _pf(m, [full[:12]], [[5, 6]], [0], _DEV)
        hc = torch.cat([h0, _pf(m, [full[12:]], [[5, 6]], [12], _DEV)])
        assert _cos(hc, hf) > 0.9999 and (hc - hf).abs().max().item() < 0.25
        hh = _pf(m, [full[16:]], [[5, 7]], [16], _DEV)
        assert _cos(hh, hf[16:]) > 0.9999 and (hh - hf[16:]).abs().max().item() < 0.25
        vt, vk = [41, 42, 43], "is_target_verify verify_prefix_lens verify_q_lens"
        vkw = _dz(vk, [True, [20], [3]])
        dvh = _df(m, vt, [], [[5, 7]], _DEV, **vkw)
        vseq, cvf = torch.cat([full, _i32(vt, _DEV)]), _mkc(mc, cfg, _DEV, 48)
        re(cvf)
        assert _cos(dvh, _pf(m, [vseq], [[8, 9]], [0], _DEV)[-3:]) > 0.97
        _set_ref(m), re(), _pf(m, [full], [[1, 2]], [0], _DEV)
        hrv = _df(m, vt, [], [[1, 2]], _DEV, **vkw)
        hr23 = (re(cvf), _pf(m, [vseq], [[3, 4]], [0], _DEV))[1]
        lr20 = m.forward_post_layers(hr23[:20])
        assert _cos(hrv, hr23[-3:]) > 0.999 and _cos(hr23[:20], rh) > 0.999
        assert _cos(lr20[:, :unp], rl[:, :unp]) > 0.999
        t2 = torch.topk(rl[:, :unp], 2, dim=-1).values
        cf = (t2[:, 0] - t2[:, 1]) > 0.1
        assert (not cf.any()) or torch.equal(lr20.argmax(-1)[cf], rl.argmax(-1)[cf])

    def test_multimodal_scatter_strictly_post_embed_norm(self) -> None:
        m, mc, cfg, mw, _ = _init_m(_DEV, True, 18, nb=16, seed=11)
        m.embed_norm.weight.data.fill_(2.5)
        mw.global_weights[IW.embed_norm_weight].fill_(2.5)
        iid = 200054 % mc.vocab_size
        ids = _i32([5, iid, iid, 7], _DEV)
        mmf = H_.bf16((2, mc.hidden_size), _DEV, 4.0) + 3.0
        cap, mkw = {}, {"mm_features": [mmf], "mm_locs": _i32([1], _DEV)}
        m._checkpoint_hook = lambda n, t: cap.setdefault(n, t.clone())
        oh = _pf(m, [ids], [[1]], [0], _DEV, **mkw)
        assert torch.equal(cap["post_embed_norm"][1:3], mmf)
        rh, _, _ = _ref_seq(ids, mc, cfg, mw, mm_override=([mmf], [1]))
        assert _cos(oh, rh) > 0.85
        _set_ref(m)
        assert _cos(_pf(m, [ids], [[1]], [0], _DEV, **mkw), rh) > 0.999

    def test_aux_hidden_capture_and_forward_post_layers_tp1_tp8(self) -> None:
        aids = [2, 5, 11, 30]
        m, mc, cfg, mw, _ = _init_m(_DEV, True, 18, aux=aids, nb=16, seed=19)
        _set_ref(m)
        seq = _i32([3, 8, 12, 25], _DEV)
        out = m(_pre([seq], [[1]], [0], m._expected_cache_tags, _DEV))
        H, aux = mc.hidden_size, out.mtp_target_hidden_states
        assert aux is not None and tuple(aux.shape) == (4, len(aids) * H)
        rf, _, pb = _ref_seq(seq, mc, cfg, mw)
        for i, lid in enumerate(aids):
            exp = rf if lid == cfg["num_logical_layers"] else pb[lid]
            assert _cos(aux[:, i * H : (i + 1) * H], exp) > 0.999
        fv, uv = 201024, 200058
        rl = torch.linspace(-60.0, 60.0, 2 * fv, device=_DEV).view(2, fv)
        m.unpadded_vocab_size, m.parallelism_config.tp_rank = uv, 0
        fn = m._apply_logit_softcap_and_vocab_mask
        p1 = fn(rl)
        assert torch.isfinite(p1[:, :uv]).all() and torch.isneginf(p1[:, uv:]).all()
        rs = 30.0 * torch.tanh(rl[:, :uv] / 30.0)
        assert (p1[:, :uv] - rs).abs().max().item() < 1e-5
        lv, pc_ = fv // 8, m.parallelism_config
        sl = lambda r: rl[:, r * lv : (r + 1) * lv]
        gath = []
        for r in range(8):
            pc_.tp_rank = r
            gath.append(fn(sl(r)))
        assert all(o.dtype == F32 and o.is_contiguous() for o in gath)
        assert torch.equal(torch.cat(gath, dim=-1), p1)

    def test_cuda_graph_capture_and_10_replays_linear_and_loop(self) -> None:
        for is_loop in (False, True):
            np_, sd = (18, 23) if is_loop else (12, 29)
            m, _, _, _, c = _init_m(_DEV, is_loop, np_, nb=64, seed=sd)
            tags = m._expected_cache_tags
            d1 = _dec([1], [1], [[1]], tags, _DEV)
            assert m.prepare_fmha_impl(d1, is_cuda_graph=False) is None
            own = m.prepare_fmha_impl(d1, is_cuda_graph=True)
            assert type(own) is imd.Inkling2GraphOwner
            assert m.supports_device_only_attention_metadata
            assert own.cuda_graph_uses_device_metadata
            assert own.skip_host_block_table_mirror_d2h
            s0 = [_i32([*range(a, b)], _DEV) for a, b in ((2, 7), (10, 13), (20, 24))]
            _pf(m, s0, [[1], [2], [3]], [0, 0, 0], _DEV)
            si, sq = _i32([7, 13, 0, 0], _DEV), _i32([6, 4, 1, 1], _DEV)
            sb = _i32([[1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], _DEV)
            ak = "is_prefill is_cuda_graph block_table total_tokens seq_lens_plus_1"
            sa = _ba(tags, **_dz(ak, [False, True, sb, 4, sq]))
            smi, snap = _bmi(sa, input_ids=si), c.clone_buffers()
            own.prepare_cuda_graph(sa), m(smi, fmha_impl=own), c.restore_buffers(snap)
            g, _ = torch.cuda.CUDAGraph(), torch.cuda.synchronize()
            with torch.cuda.graph(g):
                go = m(smi, fmha_impl=own)
            torch.cuda.synchronize(), c.restore_buffers(snap)
            es, gs = c.clone_buffers(), c.clone_buffers()
            z4, b1, b2, b3 = [0, 0, 0, 0], [1, 4, 0, 0], [2, 5, 0, 0], [3, 6, 0, 0]
            for r in range(10):
                k = r // 3
                p0 = (2, [30 + r, 40 + r, 0, 0], [6 + k, 4 + k, 1, 1], [b1, b2, z4, z4])
                l1 = [7 + k, 5 + k, 5 + k, 1]
                p1 = (3, [50 + r, 60 + r, 70 + r, 0], l1, [b1, b2, b3, z4])
                p2 = (1, [80 + r, 0, 0, 0], [8 + k, 1, 1, 1], [b1, z4, z4, z4])
                lbs, toks, lens, bts = (p0, p1, p2)[r % 3]
                si.copy_(_i32(toks, _DEV)), sq.copy_(_i32(lens, _DEV))
                sb.copy_(_i32(bts, _DEV))
                c.restore_buffers(es)
                eh = _df(m, toks, lens, bts, _DEV)[:lbs].clone()
                es = c.clone_buffers()
                c.restore_buffers(gs), own.prepare_cuda_graph(sa)
                g.replay(), torch.cuda.synchronize()
                gh, gs = go.hidden_states[:lbs].clone(), c.clone_buffers()
                assert (eh - gh).abs().max().item() == 0.0, f"CG {r} loop={is_loop}"
            with self.assertRaises(RuntimeError):
                own.prepare_cuda_graph({"wrong_tag": sa[tags[0]]})

    def test_small_sharding_structure_tp8_ep8(self) -> None:
        loc = [i for i in range(48) if (i % 6) != 5]
        ks = "hidden_size intermediate_size num_heads num_kv_heads head_dim"
        ks += " n_routed_experts vocab_size unpadded_vocab_size num_physical_layers"
        ks += " local_layer_ids mxfp8_layers"
        vs = [512, 128, 32, 8, 128, 128, 201024, 200058, 48, loc, [*range(40, 48)]]
        ckw, et = _dz(ks, vs), (ikv.SWA_KV_TAG, ikv.FULL_KV_TAG, ikv.SCONV_STATE_TAG)
        for rank in (0, 7):
            pkw = {"tp_size": 8, "tp_rank": rank, "ep_size": 8, "ep_rank": rank}
            mc, pc, cfg = _make_inkling2_test_config(is_loop=False, **pkw, **ckw)
            mw = _build_synthetic_weights(mc, pc, cfg, _DEV, seed=100 + rank)
            m = imd.Inkling2Model(mc, pc, mw, max_generate_batch_size=32)
            l0 = m.layers[0]
            assert len(m.layers) == 48 and not m.layers[5].self_attn.is_local
            assert (l0.self_attn.num_heads, l0.self_attn.num_kv_heads) == (4, 1)
            assert (l0.mlp.num_local_experts, l0.mlp.scheme) == (16, "nvfp4")
            assert m.layers[40].mlp.scheme == "mxfp8" and m._expected_cache_tags == et
            o1 = torch.ones((1, 25128), device=_DEV)
            mk = m._apply_logit_softcap_and_vocab_mask(o1)
            cut = 25128 if rank == 0 else 200058 - 7 * 25128
            a, b = mk[:, :cut], mk[:, cut:]
            assert torch.isfinite(a).all() and torch.isneginf(b).all()


if __name__ == "__main__":
    unittest.main()
