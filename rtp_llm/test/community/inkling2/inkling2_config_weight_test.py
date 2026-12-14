"""Unit tests for Inkling-2 & Inkling-2-Loop config, KV+sconv cache, and weights."""

import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as _NS
from unittest import mock

import torch
from safetensors.torch import save_file

import rtp_llm.ops as ops
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import ModelDict
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.tensor_source import TensorCollector
from rtp_llm.models import inkling2 as ink
from rtp_llm.models.inkling2.quant_config import Inkling2QuantConfig
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W

IW = ink.INKLING2_W
BF16, F32, U8, FP8 = torch.bfloat16, torch.float32, torch.uint8, torch.float8_e4m3fn
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_LC_K = "core_start core_end num_passes gate_rank is_varloop"
_MINI_LC = _dz(_LC_K, [6, 18, 3, 64, False])


def _wj(d, n, p):
    open(os.path.join(d, n), "w", encoding="utf-8").write(json.dumps(p))


def _small_cfg():
    tk = "model_max_length torch_dtype hidden_size num_hidden_layers vocab_size"
    tk += " num_attention_heads num_key_value_heads head_dim d_rel rel_extent q_bias"
    tk += " o_bias log_scaling_n_floor log_scaling_alpha rms_norm_eps"
    tk += " use_value_norm_no_gamma qk_l2_clip_threshold rel_l2_clip_threshold"
    tk += " local_layer_ids sconv_kernel_size unpadded_vocab_size"
    tk += " final_logit_softcapping swa_head_dim swa_num_attention_heads"
    tk += " swa_num_key_value_heads sliding_window_size n_layers_per_attn_res_block"
    tk += " attn_res_normalize_values n_routed_experts num_experts_per_tok"
    tk += " n_shared_experts intermediate_size mlp_gate_softcap mlp_up_softcap"
    tk += " route_scale use_gate_bias"
    loc = [i for i in range(48) if (i + 1) % 6 != 0]
    tv = [1048576, "bfloat16", 4608, 48, 201024, 48, 8, 128, 16, 1024, False, False]
    tv += [8192, 0.1, 1e-6, True, 22.627416997969522, 8.0, loc, 4, 200058, 30.0, 128]
    tv += [48, 8, 1024, 6, True, 384, 8, 0, 2304, 4.0, 25.0, 8.0, True]
    vc = _dz("hidden_size num_hidden_layers num_attention_heads", [1024, 23, 16])
    mc = {"num_hidden_layers": 5, "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48]}
    rk = "architectures model_type eos_token_id text_config vision_config mtp_config"
    rv = [["Inkling2ForConditionalGeneration"], "inkling2", 200006, _dz(tk, tv), vc, mc]
    return _dz(rk, rv)


def _mini_cfg():
    c = copy.deepcopy(_small_cfg())
    uk = "dtype architectures model_type"
    c.update(
        _dz(uk, ["bfloat16", ["Inkling2LoopForConditionalGeneration"], "inkling2_loop"])
    )
    tk = "model_type hidden_size num_hidden_layers num_attention_heads"
    tk += " swa_num_attention_heads local_layer_ids n_routed_experts"
    tk += " intermediate_size loop_config"
    loc = [i for i in range(24) if (i + 1) % 6 != 0]
    tv = ["inkling2_loop_text", 2304, 24, 24, 24, loc, 128, 1152, dict(_MINI_LC)]
    c["text_config"].update(_dz(tk, tv))
    c["vision_config"].update(model_type="inkling2_vision", text_hidden_size=2304)
    c["mtp_config"] = {"num_hidden_layers": 3, "target_layer_ids": [5, 23, 41, 48]}
    return c


def _hf_q(nv, mx):
    mk = lambda ls: [
        f"model.llm.layers.{i}.mlp.experts.{w}"
        for w in ("w13_weight", "w2_weight")
        for i in ls
    ]
    pgs = [
        {"compute_dtype": dt, "tensors": mk(ls)}
        for dt, ls in (("nvfp4", nv), ("mxfp8", mx))
        if ls
    ]
    return {"quant_method": "inkling2", "model": {"parameter_groups": pgs}}


def _mk_ckpt(d, is_loop, np_, loc, nv, mx, lcfg=None, npb=2):
    H, hq, hkv, hd, dr, re_, sck, voc, E, it = 64, 4, 2, 16, 4, 16, 4, 32, 4, 32
    tc = copy.deepcopy(_small_cfg()["text_config"])
    uk = "model_max_length hidden_size num_hidden_layers vocab_size unpadded_vocab_size"
    uk += " num_attention_heads num_key_value_heads head_dim swa_head_dim"
    uk += " swa_num_attention_heads swa_num_key_value_heads d_rel rel_extent"
    uk += " local_layer_ids sconv_kernel_size n_layers_per_attn_res_block"
    uk += " n_routed_experts num_experts_per_tok intermediate_size"
    uv = [4096, H, np_, voc, voc, hq, hkv, hd, hd, hq, hkv, dr, re_, loc, sck]
    tc.update(_dz(uk, uv + [npb, E, 2, it]))
    if lcfg is not None:
        tc["loop_config"] = lcfg
    arch = f"Inkling2{'Loop' if is_loop else ''}ForConditionalGeneration"
    mt = "inkling2_loop" if is_loop else "inkling2"
    rk = "architectures model_type eos_token_id text_config"
    _wj(d, "config.json", _dz(rk, [[arch], mt, 200006, tc]))
    _wj(d, "hf_quant_config.json", _hf_q(nv, mx))
    g = torch.Generator().manual_seed(42)
    bf = lambda *s: torch.randn(s, generator=g).to(BF16)
    f32 = lambda *s: torch.randn(s, generator=g, dtype=F32)
    u8 = lambda *s: torch.randint(0, 255, s, generator=g, dtype=U8)
    fp8 = lambda *s: torch.randn(s, generator=g).to(FP8)
    gk = "model.llm.embed.weight model.llm.embed_norm.weight model.llm.norm.weight"
    gk += " model.llm.unembed.weight model.llm.attn_res.output_query"
    ts = _dz(gk, [bf(voc, H), bf(H), bf(H), bf(voc, H), f32(H)])
    cs = ce = gr = 0
    if lcfg is not None:
        cs, ce = int(lcfg["core_start"]), int(lcfg["core_end"])
        gr = int(lcfg["gate_rank"])
        ts["model.llm.middle_cycle_cross_pass_queries"] = f32(2 * (ce - cs), H)
        ts["model.llm.middle_cycle_cross_pass_kv_queries"] = f32(2 * (ce - cs), H)
    loc_s, mx_s, qd, kvd = set(loc), set(mx), hq * hd, hkv * hd
    bs_k = "mlp_norm.weight attn.wq_du.weight attn.wk_dv.weight attn.wv_dv.weight"
    bs_k += " attn.wr_du.weight attn.gate_attn.weight attn.attn_sink_proj.weight"
    bs_k += " attn.wo_ud.weight attn.q_l2_clip.scale attn.rel_l2_clip.scale"
    bs_k += " attn.rel_logits_proj.proj attn_sconv.weight mlp_sconv.weight"
    bs_k += " mlp.gate.weight"
    bs_s = [(H,), (qd, H), (kvd, H), (kvd, H), (hq * dr, H), (qd, H), (hq, H), (H, qd)]
    bs_s += [(hq, hd), (hq, dr), (dr, re_), (H, 1, sck), (H, 1, sck), (E, H)]
    bf_sp = list(zip(bs_k.split(), bs_s))
    nks_g = ("q_input_norm", "k_input_norm", "v_input_norm")
    for lid in range(np_):
        p, is_loc, is_mx = f"model.llm.layers.{lid}", lid in loc_s, lid in mx_s
        if lid >= 1:
            q_t = f32(H) if is_loc else f32(3, H)
            ts[f"model.llm.attn_res.attn_queries.{lid - 1}"] = q_t
        ts[f"model.llm.attn_res.mlp_queries.{lid}"] = f32(H)
        for nk in ("attn_norm",) if is_loc else nks_g:
            ts[f"{p}.{nk}.weight"] = bf(H)
        for suf, sh in bf_sp:
            ts[f"{p}.{suf}"] = bf(*sh)
        ts[f"{p}.mlp.gate.bias"] = f32(E)
        for ch in ("k_sconv", "v_sconv"):
            if is_loc:
                ts[f"{p}.attn.{ch}.weight"] = bf(kvd, 1, sck)
            else:
                ts[f"{p}.attn.{ch}.static_w"] = bf(sck, kvd)
                ts[f"{p}.attn.{ch}.weight_proj"] = bf(hkv * sck, H)
        if lcfg is not None and cs <= lid < ce:
            for c in IW.CONTROLLER_NAMES:
                ts[f"{p}.controllers.{c}.down_weight"] = bf(gr, 2 * H)
                ts[f"{p}.controllers.{c}.forget_weight"] = bf(H, gr)
                ts[f"{p}.controllers.{c}.gain_weight"] = bf(H, gr)
        for wn, od, id_ in (("w13", 2 * it, H), ("w2", H, it)):
            ep = f"{p}.mlp.experts.{wn}_weight"
            if is_mx:
                ts[ep], ts[f"{ep}_scale"] = fp8(E, od, id_), u8(E, od, id_ // 32)
            else:
                ts[ep], ts[f"{ep}_scale"] = u8(E, od, id_ // 2), fp8(E, od, id_ // 16)
                ts[f"{ep}_amax"] = f32(E)
                ts[f"{ep}_outer_scale_denominator"] = torch.tensor([2688.0], dtype=F32)
    save_file(ts, os.path.join(d, "model-00001-of-00001.safetensors"))
    return ts


def _pc(tp=1, tr=0, ep=1, er=0):
    pc = ops.ParallelismConfig()
    pc.tp_size, pc.tp_rank, pc.ep_size, pc.ep_rank = tp, tr, ep, er
    pc.dp_size, pc.dp_rank = 1, 0
    pc.world_size = pc.local_world_size = max(tp, ep)
    pc.world_rank = pc.local_rank = max(tr, er)
    return pc


def _ckpt_keys(wi):
    g = {k for w in wi.weights for k in w.get_ckpt_tensor_names()}
    l = {k for lw in wi.layer_weights for w in lw for k in w.get_ckpt_tensor_names()}
    return g | l


class _FakeCpuDevice:
    support_dio_load = False
    maybe_rewrite_weight_by_key = lambda self, k, t, use_swizzle_a=None: t
    get_mem_info = lambda self: _NS(free=16 * 1024**3, used=0)


def _load(d, cls, tp=1, tr=0, ep=1, er=0):
    cfg = cls.create_config(d)
    cfg.phy2log_path = ""
    cfg.init_precision_config(kv_cache_config=None, act_type="bf16")
    pc = _pc(tp, tr, ep, er)
    wi = ink.Inkling2WeightInfo(cfg, pc, ops.HWKernelConfig(), ops.KVCacheConfig())
    db = CkptDatabase(d)
    lk = {"load_method": LoadMethod.SCRATCH, "force_cpu_load_weights": True}
    with mock.patch("rtp_llm.device.get_current_device", return_value=_FakeCpuDevice()):
        ld = ModelLoader(cfg, wi, None, db, **lk)
        return cfg, wi, db, ld, ld.load_weights(device="cpu")


def _t_small_cfg(tc):
    with tempfile.TemporaryDirectory() as d:
        _wj(d, "config.json", _small_cfg())
        _wj(d, "hf_quant_config.json", _hf_q([*range(40)], [*range(40, 48)]))
        cfg = ink.Inkling2.create_config(d)
        ac = cfg.attn_config
        assert (cfg.num_layers, cfg.hidden_size, cfg.vocab_size) == (48, 4608, 201024)
        assert cfg.special_tokens.eos_token_id == 200006
        assert (ac.head_num, ac.kv_head_num, ac.size_per_head) == (48, 8, 128)
        assert (ac.sliding_window, ac.rope_config.style) == (1024, ops.RopeStyle.No)
        assert (cfg.expert_num, cfg.moe_k, cfg.moe_inter_size) == (384, 8, 2304)
        assert not cfg.enable_fp32_lm_head and len(cfg.kv_cache_spec_descs) == 48
        assert cfg.mm_model_config.mm_sep_tokens == [[200054]]
        assert cfg.moe_layer_index == [*range(48)]
        assert type(cfg.quant_config) is Inkling2QuantConfig
        ic = ink.get_inkling2_config(cfg)
        ek = "num_physical_layers num_logical_layers global_layer_ids"
        ek += " log_scaling_n_floor d_rel rel_extent sconv_kernel_size"
        ek += " n_layers_per_attn_res_block attn_res_normalize_values"
        ek += " unpadded_vocab_size nvfp4_layers mxfp8_layers"
        ev = [48, 48, [5, 11, 17, 23, 29, 35, 41, 47], 8192, 16, 1024, 4, 6, True]
        ev += [200058, [*range(40)], [*range(40, 48)]]
        assert all(ic[k] == v for k, v in _dz(ek, ev).items())
        fk = "log_scaling_alpha qk_l2_clip_threshold rel_l2_clip_threshold"
        fk += " mlp_gate_softcap mlp_up_softcap route_scale final_logit_softcapping"
        fv = [0.1, 22.627416997969522, 8.0, 4.0, 25.0, 8.0, 30.0]
        for k, v in _dz(fk, fv).items():
            tc.assertAlmostEqual(ic[k], v)
        assert ic["vision_config"] is not None and ic["mtp_config"] is not None


def _t_mini_cfg(_self):
    with tempfile.TemporaryDirectory() as d:
        _wj(d, "config.json", _mini_cfg())
        _wj(d, "hf_quant_config.json", _hf_q([*range(20)], [*range(20, 24)]))
        cfg = ink.Inkling2Loop.create_config(d)
        ac = cfg.attn_config
        assert (cfg.num_layers, cfg.hidden_size, cfg.vocab_size) == (48, 2304, 201024)
        assert cfg.special_tokens.eos_token_id == 200006
        assert (ac.head_num, ac.kv_head_num, ac.size_per_head) == (24, 8, 128)
        assert (cfg.expert_num, cfg.moe_k, cfg.moe_inter_size) == (128, 8, 1152)
        assert not cfg.enable_fp32_lm_head and len(cfg.kv_cache_spec_descs) == 48
        assert cfg.moe_layer_index == [*range(24)]
        ic = ink.get_inkling2_config(cfg)
        ek = "num_physical_layers num_logical_layers global_layer_ids"
        ek += " log_scaling_n_floor nvfp4_layers mxfp8_layers loop_config"
        ev = [24, 48, [5, 11, 17, 23], 8192, [*range(20)], [*range(20, 24)], _MINI_LC]
        assert all(ic[k] == v for k, v in _dz(ek, ev).items())


def _t_kv_descs(_self):
    sched = ink.build_inkling2_logical_schedule(
        24, [i for i in range(24) if (i + 1) % 6 != 0], _MINI_LC
    )
    assert ink.sconv_state_entry_elems(8, 128, 2304, tp_size=1) == 6656
    assert ink.sconv_state_entry_elems(8, 128, 4608, tp_size=8) == 9472
    assert ink.compute_swa_active_tail_blocks(1024, 64) == 17
    dk = "schedule head_num_kv head_dim hidden_size kv_dtype sliding_window_size"
    dk += " sconv_kernel_size tokens_per_block tp_size"
    dv = [sched, 8, 128, 2304, ops.DataType.TYPE_FP8_E4M3, 1024, 4, 64, 2]
    descs = ink.build_inkling2_kv_cache_spec_descs(**_dz(dk, dv))
    assert len(descs) == 48
    swa_n = full_n = 0
    dt_f8, dt_bf = ops.DataType.TYPE_FP8_E4M3, ops.DataType.TYPE_BF16
    ek_t = (ops.KVCacheSpecType.MHA, dt_f8, ops.TpCacheTransferMode.MHA_HEADS, True)
    es1 = (ink.SCONV_STATE_TAG, ops.KVCacheSpecType.OPAQUE_STATE, True, dt_bf, dt_bf)
    es2 = (ops.OpaqueBlockEntryCountMode.EXPLICIT, 3, 5632, ops.CacheGroupType.FULL)
    for idx, (kd, sd) in enumerate(descs):
        assert (kd.cache_type, kd.dtype, kd.tp_transfer_mode) == ek_t[:3]
        assert kd.reuse.enable_prefix_reuse
        if sched[idx].is_local:
            swa_n += 1
            assert (kd.tag, kd.group_type) == (ink.SWA_KV_TAG, ops.CacheGroupType.SWA)
            assert kd.tail.active_tail_blocks == 17
        else:
            full_n += 1
            assert (kd.tag, kd.group_type) == (ink.FULL_KV_TAG, ops.CacheGroupType.FULL)
        s1 = (sd.tag, sd.cache_type, sd.is_state_cache)
        assert (*s1, sd.dtype, sd.entry_dtype) == es1
        assert (sd.entry_count_mode, sd.explicit_entry_count) == es2[:2]
        assert (sd.entry_elems, sd.group_type) == es2[2:]
        assert (sd.reuse.enable_prefix_reuse, sd.tail.active_tail_blocks) == (True, 0)
    assert (swa_n, full_n) == (40, 8)


def _t_small_wload(_self):
    with tempfile.TemporaryDirectory() as d:
        raw = _mk_ckpt(d, False, 6, [0, 1, 2, 3, 4], [0, 1, 2, 3], [4, 5], None, 6)
        cfg, wi, db, loader, mw1 = _load(d, ink.Inkling2)
        assert len(mw1.weights) == 6
        assert _ckpt_keys(wi.create_model_weight_info(db)) == set(raw.keys())
        gw = mw1.global_weights
        assert (gw[W.embedding].dtype, gw[W.lm_head].dtype) == (BF16, BF16)
        oq = gw[IW.attn_res_output_query]
        assert oq.dtype == F32
        assert torch.equal(oq, raw["model.llm.attn_res.output_query"])
        assert IW.loop_cross_pass_queries not in gw
        l0, l5 = mw1.weights[0], mw1.weights[5]
        assert IW.attn_res_attn_query not in l0
        assert IW.attn_norm_weight in l0 and IW.k_sconv_weight in l0
        dk0 = "moe_gate_weight moe_gate_bias moe_w13_weight moe_w13_scale"
        dk0 += " moe_w2_weight moe_w2_scale moe_w13_amax moe_w13_denom"
        dv0 = [BF16, F32, U8, FP8, U8, FP8, F32, F32]
        assert all(l0[IW.__dict__[k]].dtype == dt for k, dt in zip(dk0.split(), dv0))
        assert (l0[IW.moe_w13_denom].shape, l0[IW.moe_w2_denom].shape) == ((1,), (1,))
        ck0 = "model.llm.layers.0.mlp.experts.w13_weight"
        assert torch.equal(l0[IW.moe_w13_weight], raw[ck0])
        q5 = l5[IW.attn_res_attn_query]
        assert (q5.shape, q5.dtype) == ((3, 64), F32)
        req5 = {IW.q_input_norm_weight, IW.k_sconv_static_w, IW.k_sconv_weight_proj}
        assert req5 <= set(l5)
        mxk = "moe_w13_weight moe_w13_scale moe_w2_weight moe_w2_scale"
        mxd = [FP8, U8, FP8, U8]
        assert all(l5[IW.__dict__[k]].dtype == dt for k, dt in zip(mxk.split(), mxd))
        ab5 = (IW.moe_w13_amax, IW.moe_w13_denom, IW.moe_w2_amax, IW.moe_w2_denom)
        assert all(k not in l5 for k in ab5)
        _, _, _, _, mwr = _load(d, ink.Inkling2, 2, 1, 2, 1)
        gwr = mwr.global_weights
        assert (gwr[W.embedding].shape, gwr[W.lm_head].shape) == ((32, 32), (16, 64))
        r0, r5 = mwr.weights[0], mwr.weights[5]
        sk0 = "attn_wq_du attn_wk_dv attn_wo_ud attn_q_l2_clip_scale"
        sk0 += " attn_rel_l2_clip_scale attn_rel_logits_proj k_sconv_weight"
        sk0 += " attn_sconv_weight moe_w13_weight moe_w13_amax moe_w13_denom"
        sv0 = [(32, 64), (16, 64), (64, 32), (2, 16), (2, 4), (4, 16), (16, 1, 4)]
        sv0 += [(64, 1, 4), (2, 64, 32), (2,), (1,)]
        sk5 = "k_sconv_static_w k_sconv_weight_proj moe_w13_weight moe_w13_scale"
        sv5 = [(4, 16), (4, 64), (2, 64, 64), (2, 64, 2)]
        for dl, ks, vs in ((r0, sk0, sv0), (r5, sk5, sv5)):
            assert all(dl[IW.__dict__[k]].shape == sh for k, sh in zip(ks.split(), vs))
        assert torch.equal(r0[IW.moe_w13_weight], raw[ck0][2:4])
        ck5s = "model.llm.layers.5.mlp.experts.w13_weight_scale"
        assert torch.equal(r5[IW.moe_w13_scale], raw[ck5s][2:4])
        hw, kv = ops.HWKernelConfig(), ops.KVCacheConfig()
        wi_r1 = ink.Inkling2WeightInfo(cfg, _pc(2, 1, 2, 1), hw, kv)
        exp_dev = loader._load_config.exported_device
        lcfg = wi_r1.create_load_config(
            compute_dtype=BF16,
            database=db,
            exported_device=exp_dev,
            force_cpu_load_weights=True,
        )
        mwi = wi_r1.create_model_weight_info(db)
        desc = mwi.get_layer_weight_info(0, IW.moe_w13_weight)
        col = TensorCollector({ck0}, db)
        col.store_tensor(ck0, raw[ck0])
        out = desc.load(col, layer_id=0, device="cpu", load_config=lcfg)
        assert torch.equal(out[IW.moe_w13_weight], raw[ck0][2:4])


def _t_mini_wload(_self):
    with tempfile.TemporaryDirectory() as d:
        lc = _dz(_LC_K, [2, 6, 3, 8, False])
        raw = _mk_ckpt(d, True, 8, [0, 2, 4, 6], [0, 1, 2, 3, 4, 5], [6, 7], lc, 2)
        cfg, wi, db, _, mw = _load(d, ink.Inkling2Loop, 2, 0, 2, 0)
        assert (cfg.num_layers, len(mw.weights)) == (16, 16)
        assert _ckpt_keys(wi.create_model_weight_info(db)) == set(raw.keys())
        merged = mw.global_weights[IW.loop_cross_pass_queries]
        q1 = raw["model.llm.middle_cycle_cross_pass_queries"]
        q2 = raw["model.llm.middle_cycle_cross_pass_kv_queries"]
        exp = ink.merge_inkling2_loop_message_queries([q1, q2])
        assert (merged.shape, merged.dtype) == ((4, 4, 64), F32)
        assert torch.equal(merged, exp)
        for p in range(8):
            assert len(mw.weights[p]) > 0
            assert (IW.controller_attn_down_weight in mw.weights[p]) == (2 <= p < 6)
            if 2 <= p < 6:
                s0 = mw.weights[p][IW.controller_attn_down_weight].shape
                s1 = mw.weights[p][IW.controller_mlp_gain_weight].shape
                assert (s0, s1) == ((8, 128), (64, 8))
        assert all(mw.weights[p] == {} for p in range(8, 16))


class Inkling2RegistrationAndConfigTest(unittest.TestCase):
    def test_factory_registration_and_architecture_resolution(self):
        s1 = ("inkling2", ink.Inkling2, "Inkling2ForConditionalGeneration")
        s2 = ("inkling2_loop", ink.Inkling2Loop, "Inkling2LoopForConditionalGeneration")
        fn = ModelDict.get_ft_model_type_by_config
        for mt, cls, arch in (s1, s2):
            assert ModelFactory.get_model_cls(mt) is cls
            assert fn({"architectures": [arch]}) == mt

    test_small_config_parsing = _t_small_cfg
    test_mini_loop_config_parsing = _t_mini_cfg

    def test_flat_config_and_default_log_scaling_n_floor(self):
        with tempfile.TemporaryDirectory() as d:
            flat = dict(_small_cfg()["text_config"])
            flat.pop("log_scaling_n_floor")
            flat.update(model_type="inkling2", eos_token_id=200006)
            _wj(d, "config.json", flat)
            ic = ink.get_inkling2_config(ink.Inkling2.create_config(d))
            assert ic["log_scaling_n_floor"] == 8192

    def test_invalid_loop_configs_rejected(self):
        bad = _mini_cfg()
        bad["text_config"]["loop_config"]["is_varloop"] = True
        for payload, pat in ((bad, "is_varloop"), (_small_cfg(), "loop_config")):
            with tempfile.TemporaryDirectory() as d:
                _wj(d, "config.json", payload)
                with self.assertRaisesRegex(ValueError, pat):
                    ink.Inkling2Loop.create_config(d)

    def test_mini_loop_vision_checkpoint_multimodal_with_text_model_type(self):
        with tempfile.TemporaryDirectory() as d:
            raw = _mini_cfg()
            raw["vision_config"] = {"hidden_size": 1152, "patch_size": 14}
            _wj(d, "config.json", raw)
            assert ink.Inkling2Loop.create_config(d).mm_model_config.is_multimodal


class Inkling2ScheduleAndKVCacheTest(unittest.TestCase):
    def test_small_and_mini_48_logical_schedules(self):
        l48 = [i for i in range(48) if (i + 1) % 6 != 0]
        l24 = [i for i in range(24) if (i + 1) % 6 != 0]
        s_s = ink.build_inkling2_logical_schedule(48, l48, None)
        s_m = ink.build_inkling2_logical_schedule(24, l24, _MINI_LC)
        mp = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
        mpa = [0] * 18 + [1] * 12 + [2] * 12 + [0] * 6
        mlo = [None] * 6 + list(range(12)) * 3 + [None] * 6
        eg, eb = [5, 11, 17, 23, 29, 35, 41, 47], [0, 6, 12, 18, 24, 30, 36, 42]
        c0 = (s_s, [*range(48)], [0] * 48, [None] * 48)
        for sched, ep, epass, eloop in (c0, (s_m, mp, mpa, mlo)):
            assert [s.logical_idx for s in sched] == [*range(48)]
            assert [s.physical_idx for s in sched] == ep
            assert [s.pass_idx for s in sched] == epass
            assert [s.loop_layer_idx for s in sched] == eloop
            assert [s.logical_idx for s in sched if not s.is_local] == eg
            assert [s.logical_idx for s in sched if s.is_block_boundary] == eb

    test_kv_and_sconv_cache_spec_descs = _t_kv_descs

    def test_configure_inkling2_kv_cache_on_model_config(self):
        with tempfile.TemporaryDirectory() as d:
            _wj(d, "config.json", _mini_cfg())
            cfg = ink.Inkling2Loop.create_config(d)
            cfg.attn_config.kv_cache_dtype = ops.KvCacheDataType.FP8
            kv_cfg = ops.KVCacheConfig()
            kv_cfg.seq_size_per_block = 64
            ds = ink.configure_inkling2_kv_cache(cfg, kv_cfg, tp_size=8)
            assert len(ds) == 48
            assert cfg.cache_key_hash_seed == ink.INKLING2_CACHE_KEY_HASH_SEED
            ht = cfg.hybrid_attention_config.hybrid_attention_types
            assert ht == [ops.HybridAttentionType.NONE] * 48
            assert ds[0][0].dtype == ops.DataType.TYPE_FP8_E4M3
            ee = ink.sconv_state_entry_elems(8, 128, 2304, tp_size=8)
            assert ds[0][1].entry_elems == ee
            assert len(ink.get_inkling2_logical_schedule(cfg)) == 48


class Inkling2WeightLoadingTest(unittest.TestCase):
    def test_merge_loop_message_queries_order(self):
        q = torch.arange(24, dtype=F32).reshape(6, 4)
        kvq = (torch.arange(24, dtype=F32) + 100.0).reshape(6, 4)
        m = ink.merge_inkling2_loop_message_queries([q, kvq])
        assert (m.shape, m.dtype) == ((3, 4, 4), F32)
        for c in range(3):
            exps = (q[2 * c], kvq[2 * c], kvq[2 * c + 1], q[2 * c + 1])
            assert all(torch.equal(m[c, i], e) for i, e in enumerate(exps))

    test_small_weight_loading_exact_dtypes_and_tp_ep_sharding = _t_small_wload
    test_mini_loop_weight_loading_48_logical_slot_alignment = _t_mini_wload

    def test_oversized_expert_tensor_disables_fastsafetensors_iteration(self):
        pc, hw, kv = _pc(ep=2), ops.HWKernelConfig(), ops.KVCacheConfig()
        for h, inter, e, exp in ((2304, 768, 128, True), (4608, 2304, 384, False)):
            cfg = ModelConfig()
            cfg.num_layers, cfg.hidden_size, cfg.expert_num = 48, h, e
            ik = "moe_intermediate_size num_physical_layers local_layer_ids"
            cfg.mm_related_params.config["inkling2_config"] = _dz(ik, [inter, 48, []])
            wi = ink.Inkling2WeightInfo(cfg, pc, hw, kv)
            sf, ea = wi._expert_tensor_supports_fastsafetensors, wi._expert_atomic
            fnv, fmx = sf(IW.moe_w13_weight, False, U8), sf(
                IW.moe_w13_weight, True, FP8
            )
            k0 = "model.llm.layers.0.mlp.experts.w13_weight"
            k40 = "model.llm.layers.40.mlp.experts.w13_weight"
            wnv = ea(IW.moe_w13_weight, k0, U8, supports_fastsafetensors_iteration=fnv)
            wmx = ea(
                IW.moe_w13_weight, k40, FP8, supports_fastsafetensors_iteration=fmx
            )
            assert wnv.supports_fastsafetensors_iteration
            assert wmx.supports_fastsafetensors_iteration == exp


if __name__ == "__main__":
    unittest.main()
