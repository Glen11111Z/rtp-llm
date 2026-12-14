"""Synthetic unit tests for LongCat-2.5 FP8 quantization and dual-lane KV/weight wiring."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.distributed as dist
from safetensors.torch import save_file

import rtp_llm.model_loader.per_block_fp8_quant_weight as pb_m
import rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op as kv_w
import rtp_llm.ops as ops
from rtp_llm.config import quant_config as q_m
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader import attn_weight as aw_m
from rtp_llm.model_loader import ffn_weight as fw_m
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import ModelDeployWeightInfo, ModelWeights
from rtp_llm.model_loader.tensor_source import DatabaseTensorSource
from rtp_llm.models.longcat import longcat as lc_m
from rtp_llm.models.longcat import longcat_weight as lcw
from rtp_llm.models.longcat.weight_keys import LongCatW
from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper
from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import _build_lane1_weights_view
from rtp_llm.models_py.modules import longcat as lc_mod
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils import model_weight as mw_m
from rtp_llm.utils.database import BaseDatabase, CkptDatabase

idx_f, mla_m = lc_mod._indexer_fp8_triton, lc_mod.mla_attention
oe_m, W, _NS = lc_mod.over_embedding, mw_m.W, types.SimpleNamespace
_BF16, _FP8, _F32, _U8 = torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.uint8
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_WD = {**W.__dict__, **LongCatW.__dict__}
_W = lambda s: [_WD[k] for k in s.split()]
_WP = lambda s: [tuple(_WD[x] for x in p.split(":")) for p in s.split()]
_KC_VC = _W("mla_kc mla_vc lc_attn1_kc lc_attn1_vc")
_MP_S = "mla_fusedqkrope_w:mla_fusedqkrope_s mla_q_b_w:mla_q_b_s mla_kv_b_w:mla_kv_b_s"
_MP_S += " attn_o_w:attn_o_s mla_indexer_qb_w:mla_indexer_qb_s"
_MP_S += " mla_indexer_k_w:mla_indexer_k_s ffn_w13:ffn_s13 ffn_w2:ffn_s2"
_LP_S = "lc_attn1_fusedqkrope_w:lc_attn1_fusedqkrope_s lc_attn1_q_b_w:lc_attn1_q_b_s"
_LP_S += " lc_attn1_kv_b_w:lc_attn1_kv_b_s lc_attn1_o_w:lc_attn1_o_s"
_LP_S += " lc_ffn1_w13:lc_ffn1_s13 lc_ffn1_w2:lc_ffn1_s2 moe_w1:moe_s1 moe_w2:moe_s2"
_MTP_P, _LAY_P = _WP(_MP_S), _WP(f"{_MP_S} {_LP_S}")
_idk = "maybe_rewrite_weight_by_key shuffle_moe_weight"
_ID_DEV = _NS(**_dz(_idk, [lambda _k, t, use_swizzle_a=None: t, lambda t, _d, _n: t]))


def _mk_src(ts, db):
    def ld(name, data_type=_BF16):
        t = ts[name]
        ok = data_type is not None and t.dtype not in (_FP8, _F32, torch.int32)
        return [t.to(data_type) if ok else t]

    sk = "supports_prequantized_scale load_tensor has_tensor get_database"
    return _NS(**_dz(sk, [False, ld, lambda n: n in ts, lambda: db]))


def _mk_cfg(nl=1, h=256, hn=4, it=256, mi=256, ih=2, sc=1, oe=0, kv=None, qc=None):
    c = ModelConfig()
    c.num_layers, c.hidden_size, c.vocab_size = nl, h, 1024
    c.inter_size = c.dense_inter_size = it
    c.moe_inter_size, c.expert_num, c.moe_k, c.moe_style = mi, 2, 1, 2
    c.moe_n_group = c.moe_topk_group = c.n_shared_experts = 1
    c.moe_layer_index, c.activation_type, c.norm_type = [*range(nl)], "SiGLU", "rmsnorm"
    c.layernorm_eps, c.has_post_decoder_layernorm = 1e-5, True
    c.data_type, c.quant_config = "bf16", qc
    if qc is not None:
        c.quant_algo.setQuantAlgo(qc.get_algo().lower(), qc.bits, qc.group_size())
    ac = c.attn_config
    ac.use_mla = ac.is_sparse = True
    ac.head_num, ac.kv_head_num, ac.nope_head_dim, ac.v_head_dim = hn, hn, 128, 128
    ac.rope_head_dim, ac.size_per_head = 64, 192
    ac.q_lora_rank, ac.kv_lora_rank = 256, 512
    ac.indexer_head_num, ac.indexer_head_dim, ac.indexer_topk = ih, 128, 64
    ac.kv_cache_dtype = ops.KvCacheDataType.BASE if kv is None else kv
    ac.tokens_per_block = ac.kernel_tokens_per_block = 64
    ek = "use_scmoe enable_over_embedding mla_scale_q_lora"
    ek += " mla_scale_kv_lora zero_expert_num"
    c.longcat_extra_config = _dz(ek, [bool(sc), bool(oe), False, False, 0])
    return c


def _mk_pc(tp=1, tr=0):
    p = ops.ParallelismConfig()
    p.tp_size = p.ffn_tp_size = p.world_size = p.local_world_size = tp
    p.tp_rank, p.ffn_tp_rank = tr, tr
    p.dp_size, p.ep_size, p.dp_rank, p.ep_rank = 1, 1, 0, 0
    return p


def _mk_lcfg(db, cfg, tp=1, tr=0, al=0, ma=0, **kw):
    ov = lambda k, d: kw[k] if k in kw else d
    ac = cfg.attn_config
    h_, hn_ = ov("h", cfg.hidden_size), ov("hn", ac.head_num)
    s_, en_ = ov("sph", ac.size_per_head), ov("en", cfg.expert_num)
    m_ = ov("mli", cfg.moe_layer_index)
    k = "database num_layers layer_range hidden_size head_num head_num_kv size_per_head"
    k += " moe_pure_tp_mode align_size moe_align_size moe_layer_index moe_n_group"
    k += " expert_num enable_eplb phy_exp_num tp_size tp_rank ep_size ep_rank dp_size"
    k += " dp_rank lm_head_tp_size lm_head_tp_rank ffn_tp_size ffn_tp_rank num_nodes"
    k += " compute_dtype quant_algo exported_device"
    v = [db, cfg.num_layers, range(cfg.num_layers), h_, hn_, hn_, s_]
    v += [False, al, ma, m_, 1, en_, False, en_, tp, tr, 1, 0, 1, 0]
    v += [tp, tr, tp, tr, 1, _BF16, cfg.quant_algo, _ID_DEV]
    return LoadConfig(**_dz(k, v))


def _mk_tensors(cfg, preq=False, mtp=False):
    h, ac, ts = cfg.hidden_size, cfg.attn_config, {}
    hn, ql, kvl = ac.head_num, ac.q_lora_rank, ac.kv_lora_rank
    inter, mi = cfg.inter_size, cfg.moe_inter_size
    ih, id_ = ac.indexer_head_num, ac.indexer_head_dim

    def lin(k, od, idim):
        if preq:
            ts[k] = torch.randn(od, idim, dtype=_BF16).to(_FP8)
            sc = torch.ones((od + 127) // 128, (idim + 127) // 128)
            ts[k[:-7] + ".weight_scale_inv"] = sc
        else:
            ts[k] = torch.randn(od, idim, dtype=_BF16) * 0.02

    def mla(p, with_idx=False):
        sp1 = (("q_a_proj", ql, h), ("kv_a_proj_with_mqa", kvl + 64, h))
        sp2 = (("q_b_proj", hn * 192, ql), ("kv_b_proj", hn * 256, kvl))
        for s, o, i in (*sp1, *sp2, ("o_proj", h, hn * 128)):
            lin(f"{p}.{s}.weight", o, i)
        ts[f"{p}.q_a_layernorm.weight"] = torch.ones(ql, dtype=_BF16)
        ts[f"{p}.kv_a_layernorm.weight"] = torch.ones(kvl, dtype=_BF16)
        if with_idx:
            lin(f"{p}.indexer.wq_b.weight", ih * id_, ql)
            lin(f"{p}.indexer.wk.weight", id_, h)
            ts[f"{p}.indexer.k_norm.weight"] = torch.ones(id_, dtype=_BF16)
            ts[f"{p}.indexer.weights_proj.weight"] = torch.randn(ih, h)

    def ffn(p, d):
        for s, o, i in (("gate_proj", d, h), ("up_proj", d, h), ("down_proj", h, d)):
            lin(f"{p}.{s}.weight", o, i)

    if mtp:
        p0 = "model.mtp.layers.0"
        mla(f"{p0}.self_attn", True)
        for k in ("input_layernorm", "post_attention_layernorm", "enorm.m", "hnorm.m"):
            ts[f"{p0}.{k}.weight"] = torch.ones(h, dtype=_BF16)
        ffn(f"{p0}.transformer_layer.mlp", inter)
        ts[f"{p0}.eh_proj.weight"] = torch.randn(h, 2 * h, dtype=_BF16)
        return ts
    p0 = "model.layers.0"
    for ln in (0, 1):
        mla(f"{p0}.self_attn.{ln}", ln == 0)
        for n in ("input_layernorm", "post_attention_layernorm"):
            ts[f"{p0}.{n}.{ln}.weight"] = torch.ones(h, dtype=_BF16)
        ffn(f"{p0}.mlps.{ln}", inter)
    ts[f"{p0}.mlp.router.classifier.weight"] = torch.randn(cfg.expert_num, h)
    ts[f"{p0}.mlp.router.e_score_correction_bias"] = torch.zeros(cfg.expert_num)
    [ffn(f"{p0}.mlp.experts.{e}", mi) for e in range(cfg.expert_num)]
    return ts


def _load0(wcls, cfg, *, preq, mtp=False, tp=1, tr=0, dev="cpu"):
    wb = wcls(cfg, _mk_pc(tp, tr), ops.HWKernelConfig(), ops.KVCacheConfig())
    ts = _mk_tensors(cfg, preq, mtp)
    wb._process_meta({}, set(ts))
    db = BaseDatabase()
    src = _mk_src(ts, db)
    lc = _mk_lcfg(db, cfg, tp, tr, wb._align_size, wb._moe_align_size_for_padding)
    out = {}
    for wm in wb.get_weight_info().layer_weights[0]:
        out.update(wm.load(src, 0, dev, lc))
    return out


class LongCatFp8QuantTest(unittest.TestCase):
    def _chk_fp8(self, loaded, pairs) -> None:
        assert all(sk in loaded and loaded[wk].dtype == _FP8 for wk, sk in pairs)

    def test_kv_specs_support_loads_and_sm90_padding(self) -> None:
        c0 = _mk_cfg(nl=2, ih=2, oe=True)
        lc_m.LongCat25._post_build_model_config(c0)
        assert not idx_f.use_fp8_indexer(c0.attn_config)
        t0 = {d.tag: d for d in c0.kv_cache_spec_descs[0]}
        e0 = [t0[k].entry_elems for k in ("indexer_kv", "attn1_kv", "oe_token_kv")]
        assert t0["default"].cache_type == ops.KVCacheSpecType.MLA
        assert e0 == [256, 1152, 4]
        c1 = _mk_cfg(nl=2, ih=32, oe=True, kv=ops.KvCacheDataType.FP8)
        lc_m.LongCat25._post_build_model_config(c1)
        ei = idx_f.INDEXER_ENTRY_BYTES if idx_f.indexer_fp8_available() else 256
        t1 = {d.tag: d for d in c1.kv_cache_spec_descs[0]}
        assert t1["default"].cache_type == ops.KVCacheSpecType.MLA
        assert (t1["indexer_kv"].entry_elems, t1["attn1_kv"].entry_elems) == (ei, 656)
        cm = _mk_cfg(ih=32, sc=False, kv=ops.KvCacheDataType.FP8)
        lc_m.LongCat25Mtp._post_build_model_config(cm)
        d0 = cm.kv_cache_spec_descs[0]
        assert [d.tag for d in d0] == ["default", "indexer_kv"]
        assert d0[1].entry_elems == ei

        mk = "head_num nope_head_dim rope_head_dim kv_lora_rank"
        mk += " v_head_dim use_mla q_use_lora"
        ac = aw_m.MlaConfig(**_dz(mk, [4, 128, 64, 512, 128, True, True]))
        fc = fw_m.FfnConfig(align_size=256, is_gated_activation=True, is_moe=False)
        pq = q_m.Fp8BlockWiseQuantConfig(is_quanted=True)
        oq = q_m.Fp8BlockWiseQuantConfig(is_quanted=False)
        ci = [mw_m.CkptWeightInfo("dummy.weight", mw_m.identity)]
        sp_p = pb_m.PerBlockFp8Weight.support
        sp_o = pb_m.LoadQuantPerBlockFp8Weight.support
        aks = "lc_attn1_o_w lc_attn1_fusedqkrope_w lc_attn1_q_b_w"
        aks += " lc_attn1_kv_b_w mla_indexer_qb_w mla_indexer_k_w"
        fks = _W("lc_ffn1_w1 lc_ffn1_w2 lc_ffn1_w3 lc_ffn1_w13")
        aw, fw = aw_m.MlaAttnAtomicWeight, fw_m.FfnAtomicWeight
        sp_c = ((aw, ac, _KC_VC, 0), (aw, ac, _W(aks), 1), (fw, fc, fks, 1))
        for cls, cfg_, ks, eo in sp_c:
            for k in ks:
                wm = cls(k, ci, config=cfg_)
                assert sp_p(pq, wm) and (sp_o(oq, wm) == bool(eo))
        e8 = deepgemm_wrapper.is_deep_gemm_e8m0_used
        dev = "cuda" if (torch.cuda.is_available() and e8()) else "cpu"
        ps_s = "lc_ffn1_w13:ffn_w13 lc_ffn1_s13:ffn_s13"
        ps = _WP(ps_s + " lc_attn1_o_w:attn_o_w lc_attn1_o_s:attn_o_s")
        W25, WM, po = lcw.LongCat25Weight, lcw.LongCat25MtpWeight, mock.patch.object
        for pq_ in (True, False):
            cfg = _mk_cfg(qc=q_m.Fp8BlockWiseQuantConfig(is_quanted=pq_))
            for tp in (1, 2):
                ld = _load0(W25, cfg, preq=pq_, tp=tp, tr=tp - 1, dev=dev)
                self._chk_fp8(ld, _LAY_P)
                assert all(ld[k].dtype == _BF16 for k in _KC_VC)
                assert all(ld[k].shape[0] == 4 // tp for k in _KC_VC)
                assert all(ld[a].shape == ld[b].shape for a, b in ps)
        mc_ = _mk_cfg(qc=pq)
        self._chk_fp8(_load0(WM, mc_, preq=True, mtp=True, dev=dev), _MTP_P)
        dcfg = _mk_cfg(qc=q_m.Fp8DynamicPerTensorQuantConfig())
        for tp in (1, 2):
            ld = _load0(W25, dcfg, preq=False, tp=tp, tr=tp - 1)
            self._chk_fp8(ld, _LAY_P)
            assert all(ld[k].dtype == _BF16 for k in _KC_VC)
        mld = _load0(WM, dcfg, preq=False, mtp=True)
        assert (mld[W.mla_q_b_w].dtype, mld[W.ffn_w13].dtype) == (_FP8, _FP8)
        for pq_ in (True, False):
            cfg = _mk_cfg(
                it=128, mi=128, qc=q_m.Fp8BlockWiseQuantConfig(is_quanted=pq_)
            )
            with po(deepgemm_wrapper, "is_deep_gemm_e8m0_used", return_value=False):
                ld = _load0(W25, cfg, preq=pq_, tp=2, tr=1)
            ks = _W("lc_ffn1_w13 lc_ffn1_s13 lc_ffn1_w2 lc_ffn1_s2")
            assert [ld[k].shape for k in ks] == [(256, 256), (2, 2), (128, 256), (1, 2)]
        wb = W25(mc_, _mk_pc(), ops.HWKernelConfig(), ops.KVCacheConfig())
        wb._process_meta({}, {"model.layers.0.self_attn.1.q_a_proj.weight"})
        col = ModelDeployWeightInfo._collect_ckpt_tensor_name_regexes
        pats = col(wb.get_weight_info())
        for nm in ("mlps.1.gate_proj", "self_attn.1.o_proj"):
            t_ = f"model.layers.0.{nm}.weight_scale_inv"
            assert any(p.fullmatch(t_) for p in pats)

    def test_lane1_view_opaque_cache_no_cuda_ctx_and_inline_moe_quant(self) -> None:
        mw = ModelWeights(1, torch.device("cpu"), _BF16)
        l1s = "lc_attn1_kc lc_attn1_kc_s lc_attn1_vc lc_attn1_vc_s lc_attn1_kv_b_w"
        l1s += " lc_attn1_kv_b_s lc_attn1_q_b_w lc_attn1_q_b_s lc_attn1_fusedqkrope_w"
        l1s += " lc_attn1_fusedqkrope_s lc_attn1_q_a_ln_gamma lc_attn1_kv_a_ln_gamma"
        l1s += " lc_attn1_o_w lc_attn1_o_s"
        mw.weights[0] = {k: torch.empty(1, dtype=_BF16) for k in _W(l1s)}
        v0 = _build_lane1_weights_view(mw).weights[0]
        vms = "mla_kc_s:lc_attn1_kc_s mla_vc_s:lc_attn1_vc_s mla_kv_b_s:lc_attn1_kv_b_s"
        vms += " mla_q_b_s:lc_attn1_q_b_s mla_fusedqkrope_s:lc_attn1_fusedqkrope_s"
        vms += " attn_o_s:lc_attn1_o_s"
        assert all(v0[d] is mw.weights[0][s] for d, s in _WP(vms))

        def mk_attn(kv_dt):
            ac = ops.AttentionConfigs()
            ac.head_num = ac.kv_head_num = 4
            ac.nope_head_dim = ac.v_head_dim = 128
            ac.rope_head_dim, ac.size_per_head = 64, 192
            ac.q_lora_rank, ac.kv_lora_rank = 256, 512
            ac.is_sparse, ac.kv_cache_dtype = True, kv_dt
            rn = lambda *s: torch.randn(*s, dtype=_BF16)
            on = lambda s: torch.ones(s, dtype=_BF16)
            ws = {LongCatW.lc_attn1_fusedqkrope_w: rn(256, 832)}
            ws[LongCatW.lc_attn1_q_a_ln_gamma] = on(256)
            ws[LongCatW.lc_attn1_q_b_w], ws[LongCatW.lc_attn1_kv_a_ln_gamma] = rn(
                256, 768
            ), on(512)
            ws[LongCatW.lc_attn1_o_w] = rn(512, 256)
            pc0 = _mk_pc()
            return mla_m.LongCatMlaAttention(ac, pc0, ws, 0, 256, 1e-5, None, lane=1)

        def wrap(a, sh, d="cpu"):
            z = torch.zeros(*sh, dtype=_U8, device=d)
            return a._wrap_opaque_attn1_cache(LayerKVCache(z, 64, 0, "attn1_kv", None))

        wb = wrap(mk_attn(ops.KvCacheDataType.BASE), (2, 64, 1152)).kv_cache_base
        assert (wb.dtype, wb.shape) == (_BF16, (2, 64, 576))
        af = mk_attn(ops.KvCacheDataType.FP8)
        for sh in ((2, 64, 656), (2, 64 * 656)):
            wf = wrap(af, sh).kv_cache_base
            assert (wf.dtype, wf.shape) == (_U8, (2, 64, 656))
        if torch.cuda.is_available():
            wc = wrap(af, (2, 64, 656), "cuda")
            ckv = torch.randn(4, 512, dtype=_BF16, device="cuda")
            kpe = torch.randn(4, 64, dtype=_BF16, device="cuda")
            sm = _NS(slot_mapping=torch.tensor([0, 1, 64, 65], device="cuda"))
            op_w = kv_w.MlaKVCacheWriteOp(kv_cache_dtype=ops.KvCacheDataType.FP8)
            op_w.forward(ckv, kpe, wc, sm)
            assert int(wc.kv_cache_base.abs().sum().item()) > 0

        ck = "num_attention_heads num_key_value_heads num_hidden_layers vocab_size hidden_size"
        ck += " qk_nope_head_dim qk_rope_head_dim v_head_dim routed_scaling_factor moe_topk"
        ck += " n_routed_experts expert_ffn_hidden_size index_topk index_head_dim index_n_heads"
        ck += " use_scmoe enable_over_embedding oe_vocab_size_ratio"
        cv1 = [64, 64, 2, 163840, 4096, 128, 64, 128, 6.0, 12]
        cj = json.dumps(_dz(ck, cv1 + [512, 1536, 2048, 128, 64, True, True, 1.0]))
        sc = (
            "import os,shutil,subprocess,sys,tempfile,torch;from rtp_llm.models.longcat.longcat import LongCat25\n"
            f"with tempfile.TemporaryDirectory() as d:\n open(os.path.join(d,'config.json'),'w').write({cj!r});m=LongCat25._create_config(d);LongCat25._post_build_model_config(m)\n"
            " assert [x.tag for x in m.kv_cache_spec_descs[0]]==['default','indexer_kv','attn1_kv','oe_token_kv'] and 'rtp_llm.models_py.modules' not in sys.modules and 'rtp_llm.multimodal.multimodal_mixins.longcat_vl' not in sys.modules and not torch.cuda.is_initialized()\n"
            " if shutil.which('nvidia-smi'): assert str(os.getpid()) not in {l.strip() for l in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).splitlines() if l.strip()}\n"
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        kw_r = {"env": env, "capture_output": True, "text": True, "timeout": 60}
        p = subprocess.run([sys.executable, "-c", sc], **kw_r)
        assert p.returncode == 0, f"rc={p.returncode}\n{p.stdout}\n{p.stderr}"
        e8 = deepgemm_wrapper.is_deep_gemm_e8m0_used
        if not (torch.cuda.is_available() and e8()):
            return
        torch.manual_seed(42)
        qc = q_m.Fp8BlockWiseQuantConfig(is_quanted=False)
        cfg, mc = _mk_cfg(qc=qc), fw_m.MoeConfig(expert_num=4, align_size=0)
        p_e = "model.layers.0.mlp.experts"
        ts = {f"{p_e}.gate_up_proj": torch.randn(4, 512, 256, dtype=_BF16) * 0.02}
        ts[f"{p_e}.down_proj"] = torch.randn(4, 256, 256, dtype=_BF16) * 0.02
        db = BaseDatabase()
        src, lc = _mk_src(ts, db), _mk_lcfg(db, cfg, 2, 1, hn=4, sph=64, en=4, mli=[0])
        kw_m = _dz("config stacked_ckpt_keys enable_pure_tp_preshard", [mc, True, True])
        lq = pb_m.LoadQuantPerBlockFp8Weight

        def mk_w(nm, ck_, fn):
            aw = fw_m.MoeAtomicWeight(nm, [mw_m.CkptWeightInfo(ck_)], fn, **kw_m)
            return lq(aw, qc, name=nm)

        p_i = "model.layers.{i}.mlp.experts"
        s1 = (W.moe_w1, f"{p_i}.gate_up_proj", mw_m.transpose_stack_moe_w1)
        s2 = (W.moe_w2, f"{p_i}.down_proj", mw_m.stack_)
        in_r, leg_r = {}, {}
        for nm, ck_, fn in (s1, s2):
            in_r.update(mk_w(nm, ck_, fn).load(src, 0, "cuda", lc))
        with mock.patch.object(lq, "_load_moe_inline_quant", return_value=None) as mi:
            for nm, ck_, fn in (s1, s2):
                leg_r.update(mk_w(nm, ck_, fn).load(src, 0, "cuda", lc))
        assert mi.call_count > 0
        for wk, sk in ((W.moe_w1, W.moe_s1), (W.moe_w2, W.moe_s2)):
            assert in_r[sk].dtype == torch.int32
            assert torch.equal(in_r[wk], leg_r[wk]) and torch.equal(in_r[sk], leg_r[sk])

    def test_rank0_broadcast_and_stream_sharded_parity(self):
        torch.manual_seed(73)
        raw = (torch.randn((128, 64)) * 0.25).to(_BF16)
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "model.safetensors")
            save_file({"model.embed_tokens.weight": raw}, fp)
            db = CkptDatabase(tmp)
            src = DatabaseTensorSource(db)
            lc = _mk_lcfg(db, ModelConfig(), h=64, hn=4, sph=64, en=0, mli=[])
            ci = [mw_m.CkptWeightInfo("model.embed_tokens.weight", mw_m.identity)]
            fn = lambda ts: lcw.slice_vocab(ts, 96)
            w0 = lcw._OversizedSafeAtomicWeight(W.embedding, ci, fn, _BF16, 96, True)
            w = w0.create_from(W.embedding, ci, fn, data_type=_BF16)
            assert w._allow_rank0_broadcast
            ref = w.load(src, None, "cuda", lc)[W.embedding]
            assert torch.equal(ref.cpu(), raw[:96])
            cap = {}

            def fb(t, src=0):
                assert src == 0
                cap["p"] = t.clone() if "p" not in cap else t.copy_(cap["p"])

            p, er, pm = mock.patch.object, AssertionError("r1"), mock.patch.multiple
            dm_k = "is_initialized get_world_size get_backend broadcast"
            dm = _dz(dm_k, [lambda: True, lambda: 2, lambda: "nccl", fb])
            with pm(dist, **dm):
                p_r0 = p(dist, "get_rank", return_value=0)
                p_nt = p(db, "load_tensor_slice", wraps=db.load_tensor_slice)
                with p_r0, p_nt as mn:
                    r0 = w.load(src, None, "cuda", lc)[W.embedding]
                    assert mn.call_count >= 1
                p_r1 = p(dist, "get_rank", return_value=1)
                p_ls = p(db, "load_tensor_slice", side_effect=er)
                with p_r1, p_ls:
                    r1 = w.load(src, None, "cuda", lc)[W.embedding]
            assert torch.equal(r0, ref) and torch.equal(r1, ref)
        torch.manual_seed(83)
        cfg = ModelConfig()
        cfg.vocab_size, cfg.hidden_size = 2048, 64
        ok = "oe_neighbor_num oe_split_num oe_vocab_size_ratio eos_token_id"
        ok += " oe_ignore_tokens enable_over_embedding"
        cfg.longcat_extra_config = _dz(ok, [5, 4, 3.125, 2, (199, 224), True])
        mods, _, _ = oe_m.build_oe_hash_tables(2048, 3.125, 5, 4, False, device="cpu")
        tbls = [(torch.randn((int(mods[j]), 48)) * 0.05).to(_BF16) for j in range(16)]
        we = (torch.randn((2048, 64)) * 0.05).to(_BF16).cuda()
        wp = (torch.randn((16, 48, 64)) * 0.05).to(_BF16).cuda().contiguous()
        ws = {W.embedding: we, LongCatW.lc_oe_proj_stacked: wp}
        toks = torch.randint(0, 2048, (256,), device="cuda")
        with tempfile.TemporaryDirectory() as ckpt, tempfile.TemporaryDirectory() as sd:
            wm = {}
            for s in range(4):
                fn_s, rng = f"oe_group_{s}.safetensors", range(s * 4, (s + 1) * 4)
                sh = {f"model.oe_embed_tokens{j}.weight": tbls[j] for j in rng}
                save_file(sh, os.path.join(ckpt, fn_s))
                wm.update({k: fn_s for k in sh})
            ip = os.path.join(ckpt, "model.safetensors.index.json")
            open(ip, "w").write(json.dumps({"weight_map": wm}))
            cfg.ckpt_path = ckpt
            FOE, s_err = oe_m.FusedOverEmbedding, AssertionError("stream")
            k_oe = "oe_quant_mode oe_gpu_shard shard_rank shard_world_size all_reduce_fn shm_dir"
            kw_oe = _dz(k_oe, ["int8", True, 1, 2, lambda x: x, sd])
            p1 = p(FOE, "_build_sharded_tables_from_source", side_effect=s_err)
            with p1:
                oe = FOE(cfg, ops.ParallelismConfig(), ws, **kw_oe)
            try:
                exp = list(range(1, 16, 2))
                assert sorted(oe.sharded_oe_tables.keys()) == exp
                for j in exp:
                    rq, rs = oe_m.quantize_oe_table(tbls[j].cuda(), "int8")
                    assert torch.equal(oe.sharded_oe_tables[j], rq)
                    assert torch.equal(oe.sharded_oe_scales[j], rs)
                assert tuple(oe(toks).shape) == (256, 64)
            finally:
                oe.close()


if __name__ == "__main__":
    unittest.main()
