"""Unit tests for Hy4-Flash mixed-precision NVFP4 + FP8 + NVFP4-KV."""

import json
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import rtp_llm.config.quant_config as qc_mod
import rtp_llm.model_loader.online_modelopt_fp4_quant_weight as om_fp4
import rtp_llm.models.hy4flash.desc as hy4_d
import rtp_llm.models.hy4flash.kv_cache as hy4_kv
import rtp_llm.models.hy4flash.nvfp4_weight as nv4_w
import rtp_llm.models.hy4flash.weight as hy4_w
import rtp_llm.models_py.modules.hy4flash.dfly as hy4_dfly
import rtp_llm.models_py.modules.hy4flash.flash_mla_decode as fmd
import rtp_llm.models_py.modules.hy4flash.moe as moe_mod
import rtp_llm.models_py.modules.hy4flash.nvfp4_kv_kernels as nv4_kv
import rtp_llm.models_py.modules.hy4flash.paged as hy4_paged
import rtp_llm.models_py.modules.hy4flash.paged_kernels as pk
import rtp_llm.ops as ops
import rtp_llm.test.community.hy4flash.hy4flash_test_helpers as th
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.device import get_current_device
from rtp_llm.device.device_impl import CudaImpl
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import W

_WD = {**W.__dict__, **Hy4W.__dict__}
_F8A = ("q_a", "kv_a", "q_b", "gate", "o", "routed_expert_down", "routed_expert_up")
_F8P = tuple((_WD[f"hy4_{k}_w"], _WD[f"hy4_{k}_s"]) for k in _F8A[:5])
_F8P += tuple((_WD[f"hy4_dense_w{i}"], _WD[f"hy4_dense_s{i}"]) for i in (1, 2, 3))
_F8P += tuple((_WD[f"hy4_shared_w{i}"], _WD[f"hy4_shared_s{i}"]) for i in (1, 2, 3))
_F8P += tuple((_WD[f"hy4_{k}_w"], _WD[f"hy4_{k}_s"]) for k in _F8A[5:])
_A8 = tuple(p[0] for p in _F8P[:5])
_D8, _M8 = tuple(p[0] for p in _F8P[5:8]), tuple(p[0] for p in _F8P[8:])
_AP = "q_a_proj q_b_proj kv_a_proj_with_mqa kv_b_proj linear_gate o_proj".split()
_M1 = (W.moe_w1, W.moe_s1, W.moe_w1_s2, W.moe_w1_i_s)
_M2 = (W.moe_w2, W.moe_s2, W.moe_w2_s2, W.moe_w2_i_s)
_H1 = tuple(_WD[f"hy4_moe_gate_up_{s}"] for s in ("w", "s", "s2", "i_s"))
_H2 = tuple(_WD[f"hy4_moe_down_{s}"] for s in ("w", "s", "s2", "i_s"))
_MSP, _SHK = (_M1, _M2, _H1, _H2), (*_M1, *_M2)
_U8, _BF, _F8 = torch.uint8, torch.bfloat16, torch.float8_e4m3fn


def _cos(a, b):
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), 0))


def _l2(a, b):
    af, bf = a.float().flatten(), b.float().flatten()
    return float((af - bf).norm() / bf.norm().clamp(min=1e-12))


def _r(*sh, sc=0.3, dev="cuda"):
    return (torch.randn(*sh, device=dev) * sc).to(_BF)


def _deq(d, i=0):
    gw, gs, g2 = Hy4W.hy4_moe_gate_up_w, Hy4W.hy4_moe_gate_up_s, Hy4W.hy4_moe_gate_up_s2
    return nv4_w.dequantize_nvfp4_weight(d[gw][i], d[gs][i], d[g2][i])


class _DictSrc(TensorSource):
    def __init__(self, t):
        self._t = t

    def has_tensor(self, name):
        return name in self._t

    def load_tensor(self, name, data_type=torch.float16):
        v = self._t[name]
        return [v if data_type is None else v.to(data_type)]

    def get_database(self):
        return None


def _lc(mc, tp=1, tr=0, ep=1, er=0):
    at = mc.attn_config
    kw = dict(database=BaseDatabase(), num_layers=mc.num_layers, bit=4)
    kw.update(hidden_size=mc.hidden_size, head_num=at.head_num, phy2log=None)
    kw.update(head_num_kv=at.kv_head_num, size_per_head=at.size_per_head)
    kw.update(moe_pure_tp_mode=False, ep_size=ep, ep_rank=er, dp_size=ep, dp_rank=er)
    kw.update(expert_num=mc.expert_num, phy_exp_num=mc.expert_num, use_swizzleA=False)
    kw.update(enable_cuda_graph=False, exported_device=get_current_device())
    kw["compute_dtype"] = _BF
    for p in ("tp", "ffn_tp", "lm_head_tp"):
        kw[f"{p}_size"], kw[f"{p}_rank"] = tp, tr
    return LoadConfig.model_construct(**kw)


def _margs(*, idx=False, **kw):
    b = dict(dim=256, q_lora_rank=512, v_head=128, dense_inter_dim=256)
    b.update(moe_inter_dim=128, routed_expert_hidden=128, n_routed_experts=4)
    b.update(n_activated_experts=2, mlp_layer_types=["dense", "sparse"])
    b["layer_types"] = ["indexed_attention", "sliding_attention"]
    if idx:
        b.update(sliding_window=8, indexer_heads=16, indexer_head_dim=128)
        b.update(indexer_compress_ratio=4, indexer_group_topk=32, index_topk=128)
    return th.make_kernel_args(**{**b, **kw})


def _init_cfg(tmp, cls=hy4_d.Hy4Flash, quant="HY4_NVFP4_FP8"):
    mc, kc = cls._create_config(tmp), KVCacheConfig()
    mc.quantization = quant
    mc.init_precision_config(kc, None)
    cls._apply_kv_cache_config(mc, kc)
    return mc, kc


def _build_kv(a, tpb=8, nb=16):
    tags = (hy4_paged.HY_KV_TAG, hy4_paged.SWA_KV_TAG, hy4_paged.INDEXER_KV_TAG)
    q = bool(a.nvfp4_kv_cache) or bool(a.fp8_kv_cache)

    def _lg(lid, tag):
        dt = _U8 if (q and tag in tags) else _BF
        z = torch.zeros((nb, tpb * hy4_paged._entry_elems(a, tag)), dtype=dt)
        return LayerKVCache(z.cuda(), tpb, lid, tag)

    gs = [[_lg(i, t) for t in hy4_paged._layer_tags(a, i)] for i in range(a.n_layers)]
    return th.TestLayeredKVCache(gs)


def _qlw(raw, iscale=0.0):
    out = dict(raw)
    for wk, sk in _F8P:
        if wk in raw:
            out[wk], out[sk] = nv4_w.quantize_linear_to_fp8_ue8m0(raw[wk])
    for wk, sk, s2k, ik in _MSP:
        if wk in raw:
            stk = raw[wk]
            ps = [om_fp4.quantize_expert_to_nvfp4(stk[e]) for e in range(stk.shape[0])]
            out[wk] = torch.stack([p[0] for p in ps]).contiguous()
            out[sk] = torch.stack([p[1] for p in ps]).contiguous()
            out[s2k] = torch.stack([p[2].reshape(()) for p in ps]).contiguous()
            out[ik] = torch.full((stk.shape[0],), iscale, device=stk.device)
    return out


def _specs(cls, mc, kc, keys):
    sp = cls(mc, ops.ParallelismConfig(), ops.HWKernelConfig(), kc)
    sp._process_meta({}, keys)
    qw = sp.get_weight_info().to_quant_weight_info(mc.quant_config)
    return [{w.name: w for w in lw} for lw in qw.layer_weights]


class Hy4Nvfp4ConfigWeightAndLoaderTest(unittest.TestCase):
    def _tmp(self, nl, da, **up):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        n, ls, topk, mid = da
        cd = th.make_mini_hy4_config_dict(num_layers=nl)
        cd["text_config"].update(**up)
        cd.update(dfly_num_hidden_layers=n, dfly_target_kv_layers=list(ls))
        cd.update(dfly_target_index_layer=list(ls), dfly_target_index_topk=topk)
        cd.update(dfly_mask_token_id=mid, dfly_mtp_fusion="slot0")
        cd["dfly_enable_hidden_correction"] = True
        cd["speculative_config"] = {"method": "dfly", "num_speculative_tokens": 3}
        th.write_config_json(tmp.name, cd)
        return tmp.name

    def _chk_cls(self, m, ks, cls, want=True):
        fn = self.assertIsInstance if want else self.assertNotIsInstance
        for k in ks:
            fn(m[k], cls)

    def _chk_kv(self, mc, hy_e, ix_e=None):
        d0 = {d.tag: d for d in mc.kv_cache_spec_descs[0]}
        self.assertEqual(d0[hy4_paged.HY_KV_TAG].entry_elems, hy_e)
        if ix_e is not None:
            self.assertEqual(d0[hy4_paged.INDEXER_KV_TAG].entry_elems, ix_e)

    def test_presets_modelopt_json_and_kv_cache_spec(self):
        eq, tmp = self.assertEqual, self._tmp(6, (2, [3, 5], 2048, 120009))
        rec = qc_mod.HY4_NVFP4_FP8_RECIPE

        def _chk_q(qc, qd):
            self.assertIsInstance(qc, qc_mod.ModelOptFp4Config)
            eq((qc.model_recipe, qc.is_quanted()), (rec, qd))
            eq(qc.hybrid_attn_quant_method, "FP8_PER_BLOCK")
            eq(qc.kv_cache_quant_algo, "NVFP4")

        for nm in ("HY4_NVFP4_FP8", "HY4_NVFP4"):
            _chk_q(qc_mod.init_quant_config(nm), False)
        q_in = dict(model_recipe=rec, group_size=16, quant_algo="NVFP4")
        q_in.update(with_input_scale=True, hybrid_attn_quant_method="FP8_PER_BLOCK")
        q_in["kv_cache_quant_algo"] = "NVFP4"
        with tempfile.TemporaryDirectory() as d:
            th.write_config_json(d, {"quantization": q_in})
            _chk_q(qc_mod.QuantizationConfig.load_from_ckpt(d), True)
        hn, ixn = hy4_kv.HY_KV_ENTRY_BYTES_NVFP4, hy4_kv.HY_INDEXER_KV_ENTRY_BYTES_NVFP4
        mc, kc = _init_cfg(tmp)
        eq(hy4_kv.resolve_hy4_kv_cache_mode(mc, kc), "nvfp4")
        eq(len(mc.kv_cache_spec_descs), 6)
        self._chk_kv(mc, hn, ixn)
        d1 = {d.tag: d for d in mc.kv_cache_spec_descs[1]}
        eq(d1[hy4_paged.SWA_KV_TAG].entry_elems, hn)
        a_nv = Hy4Args.from_model_config(mc)
        self.assertTrue(a_nv.nvfp4_kv_cache and not a_nv.fp8_kv_cache)
        dmc, dkc = _init_cfg(tmp, hy4_d.Hy4FlashDfly)
        eq(hy4_kv.resolve_hy4_kv_cache_mode(dmc, dkc), "nvfp4")
        self._chk_kv(dmc, hn)
        self.assertTrue(hy4_dfly.Hy4DflyArgs.from_model_config(dmc).nvfp4_kv_cache)
        f8k, f8i = hy4_kv.HY_KV_ENTRY_BYTES_FP8, hy4_kv.HY_INDEXER_KV_ENTRY_BYTES_FP8
        bfk, bfi = hy4_kv.HY_KV_ENTRY_ELEMS, hy4_kv.HY_INDEXER_KV_ENTRY_ELEMS
        c1 = (None, None, "bf16", "bf16", bfk, bfi)
        c2 = ("fp8_e4m3", ops.KvCacheDataType.FP8, None, "fp8", f8k, f8i)
        for ds, en, ex, md, he, ie in (c1, c2):
            m, c = hy4_d.Hy4Flash._create_config(tmp), KVCacheConfig()
            if ds is not None:
                c.kv_cache_dtype, m.attn_config.kv_cache_dtype = ds, en
            if ex is not None:
                m.hy4_config = {**dict(m.hy4_config or {}), "kv_cache_dtype": ex}
            hy4_kv.configure_hy4_kv_cache(m, c)
            eq(hy4_kv.resolve_hy4_kv_cache_mode(m, c), md)
            self._chk_kv(m, he, ie)

    def test_qad_bf16_prequant_fp8_to_nvfp4_and_dfly_loaders(self):
        eq = self.assertEqual
        up = dict(hidden_size=256, intermediate_size=256, moe_intermediate_size=128)
        up.update(routed_expert_hidden_size=128, q_lora_rank=512, v_head_dim=128)
        up.update(swa_v_head_dim=128, n_routed_experts=4, num_experts_per_tok=2)
        up.update(engram_layer_ids=[], engram_layer_head_vocab_sizes={})
        tmp = self._tmp(2, (1, [0], 64, 12), **up)
        mc, kc = _init_cfg(tmp)
        base = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
        m0s = ("gate_proj", "up_proj", "down_proj", "post_fc2_norm")
        a0s = (*_AP, "post_proj_norm")
        ks = base + [f"model.layers.0.self_attn.{s}.weight" for s in a0s]
        ks += [f"model.layers.0.mlp.{s}.weight" for s in m0s]
        l1_s = "self_attn.q_a_proj.weight mlp.gate.weight "
        l1_s += "mlp.gate.e_score_correction_bias mlp.experts.gate_up_proj "
        l1_s += "mlp.experts.down_proj mlp.shared_experts.gate_proj.weight "
        l1_s += "mlp.routed_expert_down_proj.weight"
        ks += [f"model.layers.1.{s}" for s in l1_s.split()]
        l0, l1 = _specs(hy4_w.Hy4FlashWeight, mc, kc, ks)
        f8c, n4c = nv4_w.Hy4OnlineFp8BlockWeight, nv4_w.Hy4Nvfp4MoeWeight
        self._chk_cls(l0, _A8 + _D8, f8c)
        unq = (Hy4W.hy4_kv_kc, Hy4W.hy4_kv_vc, Hy4W.hy4_indexer_wq, Hy4W.hy4_indexer_wk)
        self._chk_cls(l0, unq, (f8c, n4c), False)
        self._chk_cls(l1, (Hy4W.hy4_moe_gate_up_w, Hy4W.hy4_moe_down_w), n4c)
        self._chk_cls(l1, _M8, f8c)
        self._chk_cls(l1, (W.moe_gate,), n4c, False)

        torch.manual_seed(3)
        rk_r = _r(576, 256, sc=0.25, dev="cpu")
        gu_r = _r(4, 256, 128, sc=0.25, dev="cpu")
        d0 = {"model.layers.0.self_attn.kv_a_proj_with_mqa.weight": rk_r}
        d0["model.layers.1.mlp.experts.gate_up_proj"] = gu_r
        lc = _lc(mc)
        rk = l0[Hy4W.hy4_kv_a_w].load(_DictSrc(d0), 0, "cpu", lc)
        kw, ks_ = rk[Hy4W.hy4_kv_a_w], rk[Hy4W.hy4_kv_a_s]
        eq((kw.dtype, tuple(kw.shape)), (_F8, (576, 256)))
        self.assertLess(_l2(nv4_w._dequantize_block_fp8(kw, ks_), rk_r), 0.05)

        gm = l1[Hy4W.hy4_moe_gate_up_w]
        pat, rr = gm.kernel._expert_key_pattern(0), gm.load(_DictSrc(d0), 1, "cpu", lc)
        d_log = {pat.format(i="1", expert_id=str(e)): gu_r[e] for e in range(4)}
        rs = gm.load(_DictSrc(d_log), 1, "cpu", lc)
        self.assertTrue(all(torch.equal(rr[k], rs[k]) for k in rr))
        self.assertLess(_l2(_deq(rr), gu_r[0]), 0.14)
        dmc, dkc = _init_cfg(tmp, hy4_d.Hy4FlashDfly)
        dks = [f"model.dfly_layers.0.self_attn.{p}.weight" for p in _AP]
        dks += [f"model.dfly_layers.0.mlp.{p}.weight" for p in m0s[:3]]
        dl0 = _specs(hy4_w.Hy4FlashDflyWeight, dmc, dkc, dks)[0]
        self._chk_cls(dl0, _A8 + _D8, f8c)
        self._chk_cls(dl0, (Hy4W.hy4_kv_kc, Hy4W.hy4_kv_vc), f8c, False)
        preq = dict(quant_algo="modelopt_fp4", bits=4, group_size=16, is_quanted=True)
        preq["model_recipe"] = qc_mod.HY4_NVFP4_FP8_RECIPE
        preq["kv_cache_quant_algo"] = "NVFP4"
        preq["hybrid_attn_quant_method"] = "FP8_PER_BLOCK"
        mc_p, kc_p = _init_cfg(tmp, hy4_d.Hy4Flash, json.dumps(preq))
        gw, gs2 = Hy4W.hy4_moe_gate_up_w, Hy4W.hy4_moe_gate_up_s2
        ep_p, p1 = "model.layers.1.mlp.experts", "model.layers.1.self_attn"
        lc_ep, lc_tp = _lc(mc_p, ep=2, er=1), _lc(mc_p, tp=2, tr=1)
        f8s = ("weight", "weight_scale_inv")
        nvs = ("weight", "weight_scale", "weight_scale_2")
        aks = [f"{p1}.{p}.{s}" for p in ("q_b_proj", "o_proj") for s in f8s]
        mks = [f"{ep_p}.0.{p}.{s}" for p in m0s[:3] for s in nvs]
        _, pl1 = _specs(hy4_w.Hy4FlashWeight, mc_p, kc_p, base + aks + mks)
        torch.manual_seed(9)
        raw_e, ref_gu = {}, []
        for e in range(4):
            gr, ur = _r(128, 128, sc=0.2, dev="cpu"), _r(128, 128, sc=0.4, dev="cpu")
            ref_gu.append(torch.cat([gr, ur], 0))
            for pr, m in (("gate_proj", gr), ("up_proj", ur)):
                p, s, s2 = om_fp4.quantize_expert_to_nvfp4(m)
                st = f"{ep_p}.{e}.{pr}"
                raw_e[f"{st}.weight"], raw_e[f"{st}.weight_scale"] = p, s
                raw_e[f"{st}.weight_scale_2"] = s2
                raw_e[f"{st}.input_scale"] = torch.tensor(0.05)
        lg = pl1[gw].load(_DictSrc(raw_e), 1, "cpu", lc_ep)
        eq((tuple(lg[gw].shape), tuple(lg[gs2].shape)), ((2, 256, 64), (2,)))
        self.assertLess(_l2(_deq(lg), ref_gu[2]), 0.14)
        qb_in = _r(8192, 512, sc=0.1, dev="cpu")
        qb_q, qb_s = nv4_w.quantize_linear_to_fp8_ue8m0(qb_in)
        onw = (torch.randn(256, 4096) * 3.0).to(_F8)
        d_tp = {f"{p1}.q_b_proj.weight": qb_q, f"{p1}.q_b_proj.weight_scale_inv": qb_s}
        d_tp[f"{p1}.o_proj.weight"] = onw
        d_tp[f"{p1}.o_proj.weight_scale_inv"] = torch.full((2, 32), 0.37)
        rq2 = pl1[Hy4W.hy4_q_b_w].load(_DictSrc(d_tp), 1, "cpu", lc_tp)
        ro2 = pl1[Hy4W.hy4_o_w].load(_DictSrc(d_tp), 1, "cpu", lc_tp)
        self.assertTrue(
            torch.equal(rq2[Hy4W.hy4_q_b_w].view(_U8), qb_q[4096:].view(_U8))
        )
        torch.testing.assert_close(rq2[Hy4W.hy4_q_b_s], qb_s[32:], rtol=0.0, atol=0.0)
        osx = ro2[Hy4W.hy4_o_s].repeat_interleave(128, 0).repeat_interleave(128, 1)
        dq_o = ro2[Hy4W.hy4_o_w].float() * osx
        self.assertLess(_l2(dq_o, onw[:, 2048:].float() * 0.37), 0.08)
        gp = ("gate_up_proj", "down_proj")
        sk = [f"{ep_p}.{p}{s}" for p in gp for s in ("", "_scale_inv")]
        _, l1_stk = _specs(hy4_w.Hy4FlashWeight, mc_p, kc_p, base + sk)
        raw_s = (torch.randn(4, 256, 128) * 3.0).to(_F8)
        ds = {f"{ep_p}.gate_up_proj": raw_s}
        ds[f"{ep_p}.gate_up_proj_scale_inv"] = torch.full((4, 2, 1), 0.23)
        got_s = l1_stk[gw].load(_DictSrc(ds), 1, "cpu", lc_ep)
        self.assertLess(_l2(_deq(got_s), raw_s[2].float() * 0.23), 0.14)


class Hy4Nvfp4Sm103RuntimeTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            self.fail("HY4 NVFP4 SM103 test requires SM100/SM103 CUDA GPU")

    @torch.no_grad()
    def test_cutlass_trtllm_swap_and_stage_ep_parity(self):
        torch.manual_seed(17)
        a = _margs(n_routed_experts=8, n_shared_experts=1, swiglu_limit=10.0)
        h, lat = a.dim, a.routed_expert_hidden
        bf_lw = dict(th.make_bf16_model_weights(a, device="cuda").weights[1])
        bf_lw[W.moe_w1] = bf_lw.pop(Hy4W.hy4_moe_gate_up_w)
        bf_lw[W.moe_w2] = bf_lw.pop(Hy4W.hy4_moe_down_w)
        nv_lw = _qlw(bf_lw, 0.0)

        def _mk(lw, cut=True, ar=a):
            return moe_mod.Hy4LatentMoe(
                ar, lw, use_fused_moe=False, use_nvfp4_cutlass=cut
            )

        bf_m, cut_m = _mk(bf_lw, False), _mk(nv_lw, True)
        self.assertTrue(cut_m._nvfp4_moe and (cut_m._nvfp4_aot or cut_m._nvfp4_trtllm))
        for b, s in ((1, 1), (1, 32)):
            x = _r(b, s, h, sc=0.4)
            yb, yc = bf_m.forward(x), cut_m.forward(x)
            self.assertEqual((yc.dtype, tuple(yc.shape)), (_BF, (b, s, h)))
            self.assertTrue(torch.isfinite(yc).all() and _cos(yc, yb) > 0.96)
        xs = _r(2, 4, h, sc=0.4)
        self.assertGreater(
            _cos(_mk(_qlw(bf_lw, 0.01)).forward(xs), bf_m.forward(xs)), 0.96
        )
        seen = []

        def _cap(w, s, *_):
            seen.append((w.clone(), s.clone()))
            return w, s

        def _trt(*_, trtllm=False):
            return bool(trtllm)

        tgt = "flashinfer.fused_moe.core.get_trtllm_moe_sm100_module"
        p1 = patch.object(moe_mod, "_can_use_nvfp4_sm10x", side_effect=_trt)
        fn = "prepare_static_weights_for_trtllm_fp4_moe"
        with p1, patch.object(CudaImpl, fn, side_effect=_cap), patch(
            tgt, return_value=None
        ):
            self.assertTrue(_mk(nv_lw)._nvfp4_trtllm)
        wg, wu = nv_lw[W.moe_w1].chunk(2, 1)
        sg, su = nv_lw[W.moe_s1].chunk(2, 1)
        sw = torch.cat([su, sg], 1).view(_U8)
        self.assertTrue(torch.equal(seen[0][0], torch.cat([wu, wg], 1)))
        self.assertTrue(torch.equal(seen[0][1].view(_U8), sw))
        nvs = _qlw(bf_lw, 0.05)
        ref_m, ranks = _mk(nvs), []
        for er in range(2):
            sl = slice(er * 4, (er + 1) * 4)
            rlw = {**nvs, **{k: nvs[k][sl].clone() for k in _SHK}}
            ar = replace(a, ep_size=2, ep_rank=er, dp_size=2, dp_rank=er)
            mr = _mk(rlw, True, ar)
            self.assertTrue(mr._nvfp4_moe and mr.stage_ep)
            ranks.append(mr)
        ac = torch.testing.assert_close
        for t0, t1 in ((0, 3), (2, 5)):
            x0, x1 = _r(t0, h, sc=0.4), _r(t1, h, sc=0.4)
            pm, ka = max(t0, t1), a.n_activated_experts
            pa = torch.zeros((2 * pm, lat), dtype=_BF, device="cuda")
            pw = torch.zeros((2 * pm, ka), device="cuda")
            pi = torch.full((2 * pm, ka), -1, dtype=torch.int32, device="cuda")
            for ri, (mr, xr) in enumerate(zip(ranks, (x0, x1))):
                if xr.shape[0] > 0:
                    tw, ti, _, li, _, _ = mr._nvfp4_prepare_local(xr)
                    sl = slice(ri * pm, ri * pm + xr.shape[0])
                    pa[sl], pw[sl], pi[sl] = li, tw.float(), ti.to(torch.int32)
            rsum = sum(r._run_local_nvfp4(pa, pw, pi) for r in ranks)
            bdt = {_BF: pa, torch.float32: pw, torch.int32: pi}
            for ri, (mr, xr) in enumerate(zip(ranks, (x0, x1))):
                mr.stage_all_reduce_max = lambda _: pm
                mr.stage_all_gather = lambda t: bdt[t.dtype]
                mr.stage_reduce_scatter = lambda _, _r=ri: rsum[_r * pm : (_r + 1) * pm]
                yr = mr.forward(xr)
                self.assertEqual(tuple(yr.shape), (xr.shape[0], h))
                if xr.shape[0] > 0:
                    ac(yr, ref_m.forward(xr), rtol=2e-2, atol=2e-2)

    @torch.no_grad()
    def test_nvfp4_kv_pack_paged_direct_dfly_and_e2e_model_parity(self):
        torch.manual_seed(41)

        def _t(v, dt=torch.int32):
            return torch.tensor(v, dtype=dt, device="cuda")

        lat, rk = _r(3, 17, 512, sc=0.4), _r(3, 17, 64, sc=0.4)
        ik = _r(3, 17, 128, sc=0.4)
        p, pi = nv4_kv.pack_mla_kv_nvfp4(lat, rk), nv4_kv.pack_indexer_kv_nvfp4(ik)
        u = nv4_kv.unpack_mla_kv_nvfp4(p)
        self.assertEqual((p.dtype, tuple(p.shape)), (_U8, (3, 17, 432)))
        self.assertEqual(tuple(pi.shape), (3, 17, 80))
        self.assertTrue(torch.equal(u[..., 512:], rk))
        self.assertGreater(_cos(u[..., :512], lat), 0.99)
        self.assertGreater(_cos(nv4_kv.unpack_indexer_kv_nvfp4(pi), ik), 0.99)
        pool = torch.zeros((8, 4320), dtype=_U8, device="cuda")
        tbl, sz = _t([[1, 3, 5], [2, 4, 6]]), torch.zeros(2, dtype=torch.long).cuda()
        ed, fl = _t([11, 11], torch.long), torch.zeros(2, dtype=torch.int32).cuda()
        pa = (8, 4320, 3, 8, 432, fl)
        l2, r2 = lat[:2, :11].contiguous(), rk[:2, :11].contiguous()
        pk.paged_write(l2, r2, sz, tbl, pool, *pa, validate=True)
        rd = pk.paged_read(pool, sz, ed, tbl, 11, *pa, validate=True)
        self.assertTrue(not bool(fl.any()) and torch.equal(rd[..., 512:], r2))
        self.assertGreater(_cos(rd[..., :512], l2), 0.99)
        dk = dict(n_layers=1, dim=256, heads=32, swa_heads=32, q_lora_rank=512)
        dk.update(kv_lora_rank=512, qk_nope=192, qk_rope=64, v_head=128)
        dk.update(dense_inter_dim=256, mrope_section=[12, 10, 10])
        da = th.make_dfly_args(context_local_window=4, **dk)
        dlw = th.make_dfly_layer_weights(da, 0, device="cuda")
        for k in (*_A8, Hy4W.hy4_kv_kc, Hy4W.hy4_kv_vc):
            dlw[k] = dlw[k].to(_BF)
        a_dn = replace(da, nvfp4_kv_cache=True)
        sc = hy4_dfly.Hy4DflyAttention(a_dn, dlw, 0, Hy4Rope(da)).scale
        lh, rh = _r(1, 16, 512, sc=0.3), _r(1, 16, 64, sc=0.3)
        dkw = dict(q_nope=_r(1, 3, 32, 192, sc=0.2), q_pe=_r(1, 3, 32, 64, sc=0.2))
        dkw["kc"] = dlw[Hy4W.hy4_kv_kc].view(32, 192, 512)
        dkw["vc"] = dlw[Hy4W.hy4_kv_vc].view(32, 128, 512)
        dkw.update(gate=_r(1, 3, 32, 128, sc=0.2), sink=dlw[Hy4W.hy4_attn_sink].float())
        dkw.update(table=_t([[0, 1]]), seq=8, stride_slots=8, n_blocks=2, q_len=3)
        dkw.update(ends=_t([16], torch.long), history_indices=_t([[0, 2, 5, 8]]))
        dkw.update(dfly_window=4, max_visible=12, scale=sc)
        kb = torch.cat([lh, rh], -1).view(16, 1, 576).contiguous()
        kn = nv4_kv.pack_mla_kv_nvfp4(lh[0], rh[0]).view(16, 1, 432).contiguous()
        ob = fmd.direct_dfly_reuse_paged_flash_mla(kv_3d=kb, **dkw)
        on = fmd.direct_dfly_reuse_paged_flash_mla(kv_3d=kn, **dkw)
        self.assertTrue(ob is not None and on is not None and _cos(on, ob) > 0.99)
        torch.manual_seed(77)
        ae = _margs(idx=True, hc_mult=2, n_routed_experts=8, n_shared_experts=1)
        bmw = th.make_bf16_model_weights(ae, device="cuda")
        nmw = th.clone_model_weights(bmw)
        for i in range(ae.n_layers):
            nmw.weights[i] = _qlw(bmw.weights[i])
        cb, cn = th.make_fake_model_config(ae), th.make_fake_model_config(ae)
        cn.quant_config = qc_mod.DEFAULT_HY4_NVFP4_FP8_QUANT_CONFIG
        pc = ops.ParallelismConfig()
        mb, mn = Hy4FlashModel(cb, pc, bmw), Hy4FlashModel(cn, pc, nmw)
        for m, a in ((mb, ae), (mn, replace(ae, nvfp4_kv_cache=True))):
            self.assertTrue(m.initialize(SimpleNamespace(kv_cache=_build_kv(a))))
        b0, m1 = mn.transformer.blocks[0], mn.transformer.blocks[1].mlp
        self.assertTrue(mn.hy4_args.nvfp4_kv_cache and not mb.hy4_args.nvfp4_kv_cache)
        self.assertTrue(b0.attn._q_kv_a_fp8 is not None and b0.mlp._w13_fp8 is not None)
        self.assertTrue(m1._nvfp4_moe)
        bp_fn = th.build_paged_test_attention_inputs
        amb, amn = bp_fn([24], 8, "cuda"), bp_fn([24], 8, "cuda")
        ids = torch.arange(1, 22, dtype=torch.int32, device="cuda")
        steps = ((0, 12, True, False), (12, 1, False, False), (13, 4, False, True))
        for st0, cnt, pre, ver in steps:
            up = pre or ver
            pl, sl = [st0 if up else 0], [] if up else [st0]
            for am in (amb, amn):
                for e in am.values():
                    e.is_prefill, e.is_target_verify = pre, ver
                    e.prefix_lengths, e.input_lengths = _t(pl), _t([cnt])
                    e.sequence_lengths = _t(sl)
            inp = ids[st0 : st0 + cnt]
            ib = PyModelInputs(input_ids=inp, attention_inputs=amb)
            in_ = PyModelInputs(input_ids=inp, attention_inputs=amn)
            ob, on = mb.forward(ib).hidden_states, mn.forward(in_).hidden_states
            self.assertEqual(tuple(on.shape), (cnt, ae.dim))
            self.assertTrue(torch.isfinite(on).all() and _cos(on, ob) > 0.96)


if __name__ == "__main__":
    unittest.main()
