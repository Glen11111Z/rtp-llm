"""ERNIE-5.5 mixed-precision NVFP4 + FP8 + BF16/FP32 tests."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import socket
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch as T

from rtp_llm import ops
from rtp_llm.config import kv_cache_config, model_args, model_config
from rtp_llm.config import quant_config as qcm
from rtp_llm.config.py_config_modules import QuantizationConfig as CppQuantConfig
from rtp_llm.model_loader import online_modelopt_fp4_quant_weight as om_fp4
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.ernie55 import Ernie55, Ernie55DSpark
from rtp_llm.models.ernie55 import quant_weight as nqw
from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
from rtp_llm.models_py.modules.ernie55 import attention as e_attn
from rtp_llm.models_py.modules.ernie55 import fused_moe, moe, paged_pools
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.decode import forward as dec_fwd
from rtp_llm.models_py.modules.ernie55.prefill import forward as pf_fwd
from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_d_attn, fused_h_attn
from rtp_llm.models_py.modules.ernie55.sparse_attn import nvfp4_kv_kernels as nvk
from rtp_llm.models_py.modules.ernie55.sparse_attn import step_meta as sm
from rtp_llm.models_py.modules.inkling2.moe import _fake_quant_nvfp4_fouroversix_mae
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity

_BF, _F32, _FP8, _WV = (
    T.bfloat16,
    T.float32,
    T.float8_e4m3fn,
    {**vars(W), **vars(ErnieW)},
)
_KVC, _NS = kv_cache_config.KVCacheConfig, SimpleNamespace
_KV_KW = json.loads(
    '{"h_kv_entry_bytes":288,"d_kv_entry_bytes":416,"indexer_kv_entry_bytes":132}'
)
_rk_f = lambda t: tuple(_WV[f"ernie_routed_{t}_{s}"] for s in ("w", "s", "s2", "i_s"))
_RK = {t: _rk_f(t) for t in ("w1", "w2", "w3")}
_CFG_FULL = (
    '{"model_type":"ernie5_5_moe","hidden_size":4096,"intermediate_size":14336,"vocab_size":201216,'
    '"num_attention_heads":64,"head_dim":512,"qk_rope_head_dim":64,"q_lora_rank":1024,"o_groups":8,"o_lora_rank":1024,'
    '"index_head_dim":128,"index_n_heads":64,"index_topk":2048,"routed_scaling_factor":3.0,"num_experts_per_tok":10,'
    '"n_routed_experts":512,"moe_intermediate_size":2048,"moe_latent_size":2048,"n_shared_experts":1,'
    '"first_k_dense_replace":1,"hybrid_mla_num_attention_heads":64,"hybrid_mla_q_lora_rank":1024,'
    '"hybrid_mla_kv_lora_rank":512,"hybrid_mla_qk_nope_head_dim":192,"hybrid_mla_qk_rope_head_dim":64,'
    '"hybrid_mla_v_head_dim":256,"use_gated_attn":true,"gated_attn_use_q_lora":true,"use_vha_attention":true,'
    '"use_attn_merger":true,"add_full_attention_sink_bias":true,"latent_moe_use_norm":true,'
    '"moe_split_feature_routing":true,"routed_scaling_factor_learnable":true,"num_nextn_predict_layers":1}'
)
_CFG_MINI = (
    '{"hidden_size":128,"intermediate_size":128,"num_attention_heads":4,"head_dim":128,"q_lora_rank":128,'
    '"o_groups":2,"o_lora_rank":64,"compress_ratios":[128,128,-2],"index_n_heads":4,"num_experts_per_tok":2,'
    '"n_routed_experts":2,"moe_intermediate_size":128,"moe_latent_size":128,"hybrid_mla_num_attention_heads":4,'
    '"hybrid_mla_q_lora_rank":128,"hybrid_mla_kv_lora_rank":128,"hybrid_mla_qk_nope_head_dim":128,'
    '"hybrid_mla_v_head_dim":128,"num_nextn_predict_layers":0}'
)


def _write_cfg(tmp, nl, mini=False, **ov):
    cfg = json.loads(_CFG_FULL)
    cfg["num_hidden_layers"], cfg["compress_ratios"] = nl, ([128, -2] * 4)[:nl] + [-2]
    mini and cfg.update(json.loads(_CFG_MINI))
    cfg.update(ov)
    p = os.path.join(tmp, "config.json")
    pathlib.Path(p).write_text(json.dumps(cfg))
    return p


class _DictSource(BaseDatabase, TensorSource):
    def __init__(self, ts):
        self._t = ts

    get_pretrain_tensor_names = lambda self: list(self._t)
    has_tensor = lambda self, n: n in self._t
    has_lora = lambda self: False
    get_database = lambda self: self

    def load_tensor(self, n, data_type=T.float16):
        t = self._t[n]
        return [t if data_type is None else t.to(data_type)]


def _build_nvfp4_moe_weights(a, seed, dev, distinct_s2=False):
    lw = sf.build_mxfp4_moe_weights(a, seed, dev)
    rlw, E = dict(lw), a.n_routed_experts
    lat, inter = a.moe_latent_size, a.moe_inter_dim
    sp = (("w1", inter, lat, 100), ("w3", inter, lat, 200), ("w2", lat, inter, 300))
    for t, o, k, sd in sp:
        g = T.Generator("cpu").manual_seed(seed + sd)
        bf = (T.randn((E, o, k), generator=g) * (0.7 / (k**0.5))).bfloat16()
        qs = [om_fp4.quantize_expert_to_nvfp4(bf[e], block_size=16) for e in range(E)]
        p, s, s2 = (T.stack([q[i] for q in qs], 0).to(dev) for i in range(3))
        bf = bf.to(dev)
        if t == "w3" and distinct_s2:
            s2, bf = s2 * 2.5, (bf.float() * 2.5).bfloat16()
        wk, sk, s2k, isk = _RK[t]
        lw[wk], lw[sk], lw[s2k] = p, s, s2
        lw[isk], rlw[wk] = T.ones(E, dtype=_F32, device=dev), bf
    return lw, rlw


def _attn_w(is_h, a, sd, dev):
    if is_h:
        return sf.build_h_attn_weights(a, sd, dev, with_compressor=True)
    out = dict(sf.build_d_attn_weights(a, sd, dev, with_flashindexer=False))
    if ErnieW.ernie_indexer_wq_b_s in out:
        sc = out.pop(ErnieW.ernie_indexer_wq_b_s)
        w = sf.dequant_fp8_2d_to_fp32(out[ErnieW.ernie_indexer_wq_b_w], sc)
        out[ErnieW.ernie_indexer_wq_b_w] = w.bfloat16()
    return out


def _build_qad_state_dict(d=128, E=2, h=4, rp=64):
    out, fns = {}, {1: T.ones, 0: T.zeros}

    def put(pfx, ks, sh, dt=_BF, v=None):
        fn = fns[v] if v in fns else T.randn
        for k in ks.split():
            out[pfx + k] = fn(*sh, dtype=dt)

    put("", "model.embed_tokens.weight lm_head.weight", (64, d))
    put("", "model.norm.weight", (d,), _BF, 1)
    put("model.lm_head.multimax_", "ranges", (4,), _BF, 1)
    put("model.lm_head.multimax_", "ts", (4,), _BF, 0)
    mh = "model.mhc_contract.hc_head_"
    for k, sh, v in (("base", (4,), 0), ("fn", (4 * d, 4), 0), ("scale", (1,), 1)):
        put(mh, k, sh, _F32, v)
    ca, ix = "core_attention.compressor.", "core_attention.indexer."
    h1 = "linear_q_down_proj.weight linear_kv_proj.weight gate_proj.weight"
    h_w = f"{h1} o_proj.weight {ca}linear_wkv.weight {ca}linear_wgate.weight"
    h_n = f"q_layernorm.weight kv_layernorm.weight {ca}norm.weight"
    for lid in range(3):
        p, a = f"model.layers.{lid}.", f"model.layers.{lid}.self_attn."
        put(p, "input_layernorm.weight post_attention_layernorm.weight", (d,), _BF, 1)
        for sub in ("self_attention_hyper_connection.", "mlp_hyper_connection."):
            put(p + sub, "alpha_pre alpha_post alpha_res", (1,), _F32, 1)
            put(p + sub, "bias", (24,), _F32, 0)
            put(p + sub, "mapping_proj.weight", (4 * d, 24), _F32, 0)
        put(a, "vha_postmix_U vha_postmix_V", (h, 16), _F32, 0)
        if lid < 2:
            put(a, h_w, (d, d))
            put(a, "linear_q_up_proj.weight", (h * d, d))
            put(a, "linear_o_group_proj", (d, 256))
            put(a, h_n, (d,), _BF, 1)
            put(a, "core_attention.attn_sink", (h,), _F32, 0)
            put(a, f"{ca}ape", (d, d), _F32, 0)
        else:
            put(a, f"q_a_proj.weight {ix}wk.weight", (d, d))
            ds = [("q_b_proj", h * (d + rp)), ("kv_a_proj_with_mqa", d + rp)]
            ds += [("kv_b_proj", h * 2 * d), ("gate_proj", h * d)]
            ds += [(f"{ix}wq_b", 4 * d), (f"{ix}weights_proj", 4)]
            [put(a, f"{k}.weight", (r, d)) for k, r in ds]
            put(a, "o_proj.weight", (d, h * d))
            put(a, "q_a_layernorm.weight kv_a_layernorm.weight", (d,), _BF, 1)
            put(a, "core_attention.softmax_offset", (h,), _BF, 0)
            put(a, f"{ix}k_norm.weight", (d,), _F32, 1)
            put(a, f"{ix}k_norm.bias", (d,), _F32, 0)
        if lid == 0:
            put(p + "mlp.", "gate_proj.weight up_proj.weight down_proj.weight", (d, d))
        else:
            m = p + "block_sparse_moe."
            put(m, "gate.weight gate.weight_1", (E, d), _F32)
            put(m, "e_score_correction_bias", (E,), _F32, 0)
            put(m, "gate.routed_scaling_factor_param", (E,), _F32, 1)
            put(m, "fc1_latent_proj.weight fc2_latent_proj.weight", (d, d), _F32)
            put(m, "latent_norm.weight", (d,), _BF, 1)
            for pre in ["shared_experts"] + [f"experts.{e}" for e in range(E)]:
                put(m, f"{pre}.w1.weight {pre}.w2.weight {pre}.w3.weight", (d, d))
    return out


class Ernie55Nvfp4ConfigAndLoaderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_online_and_offline_modelopt_nvfp4_config_and_kv_specs(self):
        kvc, tmp = _KVC(), self._tmp.name
        kv = lambda c, i: {d.tag: d for d in c.kv_cache_spec_descs[i]}
        ee = lambda m, *ks: tuple(m[k].entry_elems for k in ks)
        _write_cfg(tmp, 3, compress_ratios=[128, 128, -2, -2])
        c, ma, cq = (
            Ernie55._create_config(tmp),
            model_args.ModelArgs(),
            CppQuantConfig(),
        )
        ma.ckpt_path, ma.tokenizer_path, ma.model_type = tmp, tmp, "ernie5_5_moe"
        c.quantization = cq.quantization = "MODELOPT_NVFP4"
        kw = {"model_config": c, "model_args": ma, "kv_cache_config": kvc}
        kw["profiling_debug_logging_config"] = ops.ProfilingDebugLoggingConfig()
        model_config.build_model_config(**kw, quantization_config=cq)
        Ernie55._apply_kv_cache_config(c, kvc)
        self.assertIsInstance(c.quant_config, qcm.ModelOptFp4Config)
        assert c.quant_config.hybrid_attn_quant_method == "FP8_PER_BLOCK"
        assert c.dense_weight_dtype == "fp8"
        assert c.ernie55_config["kv_cache_quant_method"] == "nvfp4"
        hm, dm = kv(c, 0), kv(c, 2)
        assert ee(hm, "hca_kv", "swa_kv", "hca_state") == (288, 288, 1024)
        assert ee(dm, "d_kv", "ernie_indexer_kv") == (416, 132)
        assert dm["d_kv"].block_stride_bytes_alignment == 0
        ea = Ernie55Args.from_model_config(c)
        nv_ = ("nvfp4", "fp4", "modelopt_fp4", "modelopt_nvfp4")
        assert str(ea.expert_weight_dtype or "").lower() in nv_ and ea.is_nvfp4_kv
        q_ = (
            '{"quant_method":"modelopt_nvfp4","kv_cache_quant_method":"nvfp4","hybrid_attn_quant_method":'
            '"FP8_PER_BLOCK","exclude":["\\\\.indexer\\\\."],"config_groups":{"group_0":{"weights":{"type":"float",'
            '"num_bits":4,"group_size":16},"input_activations":{"type":"float","num_bits":4,"group_size":16}},'
            '"group_1":{"weights":{"type":"float","num_bits":8,"group_size":[128,128]}}}}'
        )
        ov = {"compress_ratios": [128, -2, -2], "dspark_target_layer_ids": [1]}
        _write_cfg(tmp, 2, **ov, quantization_config=json.loads(q_))
        oc, dc = Ernie55._create_config(tmp), Ernie55DSpark._create_config(tmp)
        Ernie55._apply_kv_cache_config(oc, kvc)
        Ernie55DSpark._apply_kv_cache_config(dc, kvc)
        lq = qcm.QuantizationConfig.load_from_ckpt(tmp)
        assert lq.is_modelopt_fp4 and lq.is_quanted()
        assert lq.hybrid_attn_quant_method == "FP8_PER_BLOCK"
        assert lq.kv_cache_quant_method == "nvfp4" and oc.expert_weight_dtype == "nvfp4"
        assert ee(kv(oc, 0), "swa_kv") == ee(kv(dc, 0), "swa_kv") == (288,)
        assert ee(kv(oc, 1), "d_kv") == (416,)

    def test_bf16_qad_and_split_prequantized_weight_loader_mapping(self):
        d, E, h, rp, tmp = 128, 2, 4, 64, self._tmp.name
        _write_cfg(tmp, 3, mini=True)
        cfg = Ernie55._create_config(tmp)
        cfg.quantization = "MODELOPT_NVFP4"
        ts = _build_qad_state_dict(d, E, h, rp)
        dm = _NS(maybe_rewrite_weight_by_key=lambda n, t, **k: t)

        def prep(tm, qc):
            src, pc = _DictSource(tm), ops.ParallelismConfig()
            wm = Ernie55.get_weight_cls()(cfg, pc, ops.HWKernelConfig(), _KVC())
            wm._process_meta({}, list(tm))
            q = wm._get_weight_info().to_quant_weight_info(qc)
            c = wm.create_load_config(_BF, src, exported_device=dm)
            f = lambda i: {w.name: w.load(src, i, "cpu", c) for w in q.layer_weights[i]}
            return q, c, f

        qi, lc, ld = prep(ts, qcm.init_quant_config("MODELOPT_NVFP4"))
        ref = {n for g in qi.weights for n in g.get_tensor_names(None, lc)}
        for i, ls in enumerate(qi.layer_weights):
            ref.update(n for w in ls for n in w.get_tensor_names(i, lc))
        assert ref == set(ts)
        l1, l2 = ld(1), ld(2)
        w1, fc1 = l1[ErnieW.ernie_routed_w1_w], l1[ErnieW.ernie_moe_fc1_latent_w]
        assert tuple(w1[ErnieW.ernie_routed_w1_w].shape) == (E, d, d // 2)
        assert [w1[k].dtype for k in _RK["w1"][:3]] == [T.uint8, _FP8, _F32]
        f1w, f1s = (
            fc1[ErnieW.ernie_moe_fc1_latent_w],
            fc1[ErnieW.ernie_moe_fc1_latent_s],
        )
        assert (f1w.dtype, f1s.dtype) == (_FP8, _F32)
        iq, ik = l2[ErnieW.ernie_indexer_wq_b_w], ErnieW.ernie_indexer_wq_b_w
        assert iq[ik].dtype == _BF and ErnieW.ernie_indexer_wq_b_s not in iq
        sp = dict(ts)
        kb = sp.pop("model.layers.2.self_attn.kv_b_proj.weight")
        for sub, sl in (("k_b_proj", kb[: h * d]), ("v_b_proj", kb[h * d :])):
            w8, s8 = sf.quant_fp8(sl.float())
            sp[f"model.layers.2.self_attn.{sub}.weight"] = w8
            sp[f"model.layers.2.self_attn.{sub}.weight_scale_inv"] = s8
        for e in range(E):
            kw = f"model.layers.1.block_sparse_moe.experts.{e}.w1.weight"
            p, s, s2 = om_fp4.quantize_expert_to_nvfp4(sp[kw])
            sp[kw], sp[kw[:-6] + "weight_scale"] = p, s
            sp[kw[:-6] + "weight_scale_2"] = s2 * 1.5
            sp[kw[:-6] + "input_scale"] = T.tensor(0.5)
        pkw = {"bits": 4, "group_size": 16, "is_quanted": True}
        pq = qcm.ModelOptFp4Config(**pkw, hybrid_attn_quant_method="FP8_PER_BLOCK")
        _, _, ldp = prep(sp, pq)
        kvb, w1p = ldp(2)[ErnieW.ernie_attn_kv_b_w], ldp(1)[ErnieW.ernie_routed_w1_w]
        kw_ = kvb[ErnieW.ernie_attn_kv_b_w]
        assert (kw_.dtype, tuple(kw_.shape)) == (_FP8, (h * 2 * d, d))
        assert tuple(kvb[ErnieW.ernie_attn_kv_b_s].shape) == (h * 2 * d // 128, 1)
        assert w1p[ErnieW.ernie_routed_w1_w].dtype == T.uint8
        assert T.allclose(w1p[ErnieW.ernie_routed_w1_i_s], T.full((E,), 0.5))


def _routed_46_ref(lw, z, pr, idx, a, blin):
    z46, out = _fake_quant_nvfp4_fouroversix_mae(z), T.zeros_like(z)
    dq = fused_moe.dequantize_nvfp4_weight
    for e in range(a.n_routed_experts):
        m = idx == e
        if bool(m.any()):
            ti, ki = T.where(m)
            rks = (_RK["w1"], _RK["w3"], _RK["w2"])
            f_ = lambda k: dq(lw[k[0]][e], lw[k[1]][e], lw[k[2]][e], _F32)
            w1, w3, w2 = f_(rks[0]), f_(rks[1]), f_(rks[2])
            ze = z46[ti].float()
            g_, u_ = ze @ w1.t(), ze @ w3.t()
            a_ = moe.situ_glu_cat(g_, u_, a.activation_situ_beta, blin)
            hq = _fake_quant_nvfp4_fouroversix_mae(a_).float()
            val = ((hq @ w2.t()) * pr[ti, ki].unsqueeze(-1)).bfloat16()
            out.index_add_(0, ti, val)
    return out


@unittest.skipUnless(T.cuda.is_available(), "CUDA required for GPU NVFP4 tests")
class Ernie55Nvfp4GpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device, cls.cap = T.device("cuda", 0), T.cuda.get_device_capability(0)
        h, nm = socket.gethostname(), T.cuda.get_device_name(0)
        print(f"[SM103-ENV] host={h} device={nm} sm={cls.cap}", flush=True)

    def test_nvfp4_moe_prefill_decode_cudagraph_and_ref_parity(self):
        dev, a, cs = self.device, sf.full_args(False, max_seq_len=2048), sf.cosine_sim
        a.n_routed_experts, a.n_activated_experts = 16, 4
        a.expert_weight_dtype = "nvfp4"
        g = T.Generator("cpu").manual_seed(77)
        rnd = lambda r, c, sc: (T.randn(r, c, generator=g) * sc).to(dev, _BF)
        for blin, ds2 in ((25.0, False), (None, True)):
            a.activation_situ_linear_beta = blin
            lw, rlw = _build_nvfp4_moe_weights(a, 4242, dev, ds2)
            fs = fused_moe.ErnieFusedLatentMoe(a, lw, ep_size=1, ep_rank=0)
            assert fs.is_nvfp4_routed and fs._nvfp4_runner is not None
            assert self.cap[0] != 10 or fs._nvfp4_runner.use_blackwell_cutedsl
            rw4, rbf = moe.ErnieLatentMoe(a, lw), moe.ErnieLatentMoe(a, rlw)
            for L, dec in ((1, True), (6, True), (40, False)):
                x, zin = rnd(L, a.dim, 0.25), rnd(L, a.moe_latent_size, 0.5)
                with T.no_grad():
                    yf, yw4, ybf = fs(x, is_decode=dec), rw4(x), rbf(x)
                    pr, idx = fs.router(x)
                    rc = fs._nvfp4_runner(zin, pr, idx)
                    r46 = _routed_46_ref(lw, zin, pr, idx, a, blin)
                assert T.isfinite(yf).all() and cs(rc, r46) > 0.996
                assert cs(yf, yw4) > 0.978 and cs(yf, ybf) > 0.965
            xpf, err = rnd(48, a.dim, 0.25), AssertionError("item")
            with mock.patch.object(T.Tensor, "item", side_effect=err):
                assert T.isfinite(fs(xpf, is_decode=False)).all()
            zf8, zsc, _, pr, idx = fs.project_input_and_route(xpf)
            rep = fs.forward_routed_experts(zf8, zsc, pr, idx, False, active_tokens=40)
            assert tuple(rep.shape) == (48, a.moe_latent_size)
            assert float(rep[40:].abs().max()) == 0.0
        xcg = rnd(4, a.dim, 0.25)
        fs(xcg, is_decode=True), T.cuda.synchronize()
        gr = T.cuda.CUDAGraph()
        with T.cuda.graph(gr):
            ycg = fs(xcg, is_decode=True)
        ye = fs(xcg, is_decode=True)
        gr.replay(), T.cuda.synchronize()
        assert cs(ycg, ye) > 0.999

    def test_nvfp4_kv_codec_and_fp8_qdq(self):
        dev, g, cs = self.device, T.Generator("cpu").manual_seed(99), sf.cosine_sim
        xh = (T.randn(32, 512, generator=g) * 1.2).to(dev, _BF)
        pg, pc = nvk.pack_nvfp4_512(xh), nvk.pack_nvfp4_512(xh.cpu())
        assert (tuple(pg.shape), pg.dtype) == ((32, 288), T.uint8)
        ug, uc = nvk.unpack_nvfp4_512(pg), nvk.unpack_nvfp4_512(pc)
        assert cs(ug, xh) > 0.975 and cs(uc, xh.cpu()) > 0.975
        assert cs(ug.cpu(), uc) > 0.9999
        xd = (T.randn(16, 576, generator=g) * 0.9).to(dev, _BF)
        ud = nvk.unpack_nvfp4_d_kv(pd := nvk.pack_nvfp4_d_kv(xd))
        assert tuple(pd.shape) == (16, 416) and T.equal(ud[:, 512:], xd[:, 512:])
        assert cs(ud[:, :512], xd[:, :512]) > 0.975
        act = (T.randn(12, 64, 192, generator=g) * 0.8).to(dev, _BF)
        qg, qc = nvk.fp8_group128_ue8m0_qdq(act), nvk.fp8_group128_ue8m0_qdq(act.cpu())
        assert cs(qg, act) > 0.997 and cs(qg.cpu(), qc) > 0.9995

    def test_h_and_d_nvfp4_kv_eager_and_fused_attention(self):
        dev, base = self.device, sf.full_args(False, max_seq_len=2048)
        base.kv_cache_quant_method = base.expert_weight_dtype = "nvfp4"
        g, cs = T.Generator("cpu").manual_seed(55), sf.cosine_sim

        def ameta(ma, kvc, r, ls, pr, pf):
            z = T.zeros(sum(ls), dtype=T.int32, device=dev)
            inp = fk._inputs([r], z, ls, pr, pf, dev).attention_inputs
            fn = sm.build_fused_prefill_meta if pf else sm.build_fused_decode_meta
            return fn(ma, kvc, inp, sum(ls), dev)

        cases = ((True, 128, 140, 0.995, 0.992), (False, -2, 64, 0.992, 0.99))
        for is_h, rat, lpf, pfc, decc in cases:
            with self.subTest(is_h=is_h):
                ma = dataclasses.replace(base, n_layers=1, compress_ratios=[rat])
                lw = _attn_w(is_h, ma, 501 if is_h else 602, dev)
                tags = fk.H_TAGS if is_h else fk.D_TAGS
                pf, df = pf_fwd, dec_fwd
                pff = pf.h_prefill_attention if is_h else pf.d_prefill_attention
                decf = df.h_decode_attention if is_h else df.d_decode_attention
                if is_h:
                    eg = e_attn.ErnieHAttention(ma, lw).to(dev)
                    fs = fused_h_attn.ErnieFusedHAttention(ma, lw).to(dev)
                else:
                    eg = e_attn.ErnieDAttention(ma, lw).to(dev)
                    fs = fused_d_attn.ErnieFusedDAttention(ma, lw).to(dev)
                    assert fs.q_b_gate_idx is None and fs.q_b_gate is not None
                    assert fs.idx_wq_b is not None and fs.apply_latent_fp8_qdq
                    assert eg.apply_latent_fp8_qdq
                mk = lambda **k: fk.FakeKVCache([tags], 2, 16, dev, ma, **k)
                ce = mk(h_kv_entry_bytes=288, d_kv_entry_bytes=416)
                cf = ce.clone_deep() if is_h else mk(**_KV_KW)
                re, rf = fk.FakeRequest(ce), fk.FakeRequest(cf)
                [r_.ensure(lpf + 2) for r_ in (re, rf)]
                t_ = lambda t: T.tensor([re.tables[t]], dtype=T.int32, device=dev)
                pe = paged_pools.ErniePagedPools(ce, {t: t_(t) for t in tags}, ma, _BF)
                xpf = (T.randn(lpf, ma.dim, generator=g) * 0.15).to(dev, _BF)
                xd = (T.randn(1, ma.dim, generator=g) * 0.15).to(dev, _BF)
                ppf = T.arange(lpf, dtype=T.long, device=dev)
                pd = T.tensor([lpf], dtype=T.long, device=dev)
                with T.no_grad():
                    yep = pff(eg, xpf, ppf, [(0, lpf, 0)], pe, layer_id=0)
                    mpf = ameta(ma, cf, rf, [lpf], [0], True)
                    assert cs(fs.forward_paged(xpf, 0, cf, mpf), yep) > pfc
                    yed = decf(eg, xd, pd, pe, layer_id=0, reqs=[(0, 1, lpf)])
                    mfd = ameta(ma, cf, rf, [1], [lpf], False)
                    if not is_h:
                        assert mfd.d_selected_kv_buf is None
                        gm = sm.allocate_decode_graph_meta(ma, cf, 1, 1, False, dev)
                        assert gm.d_selected_kv_buf is not None
                    assert cs(fs.forward_paged(xd, 0, cf, mfd), yed) > decc

    def test_e2e_mini_3layer_ernie55_nvfp4_model_prefill_and_decode(self):
        dev, i32 = self.device, T.int32
        a, tmw, _, _ = sf.build_full_model_weights(dev, max_seq_len=2048)
        a.n_layers, a.compress_ratios, a.first_k_dense = 3, [128, 128, -2], 1
        a.n_routed_experts, a.n_activated_experts = 16, 4
        a.expert_weight_dtype = a.kv_cache_quant_method = "nvfp4"
        cfg = sf.model_config_from_args(a)
        cfg.expert_weight_dtype, cfg.kv_cache_spec_descs = "nvfp4", []
        cfg.ernie55_config["expert_weight_dtype"] = "nvfp4"
        cfg.ernie55_config["kv_cache_quant_method"] = "nvfp4"
        Ernie55._apply_kv_cache_config(cfg, _KVC())
        lys = [sf.build_layer_weights(a, True, 100, dev)]
        o1 = T.ones(a.dim, dtype=_BF, device=dev)
        for is_h, sd in ((True, 200), (False, 300)):
            lw = sf.build_hc_weights(a, sd, dev)
            lw[W.pre_ln_gamma], lw[W.post_ln_gamma] = o1, o1
            lw.update(_attn_w(is_h, a, sd + 1, dev))
            lw.update(_build_nvfp4_moe_weights(a, sd + 2, dev)[0])
            lys.append(lw)
        mw = _NS(global_weights=tmw.global_weights, weights=lys)
        m = Ernie55Model(cfg, None, mw, None, max_generate_batch_size=4)
        c = fk.FakeKVCache([fk.H_TAGS, fk.H_TAGS, fk.D_TAGS], 2, 24, dev, a, **_KV_KW)
        m.initialize(_NS(kv_cache=c, is_speculative=False))
        r = fk.FakeRequest(c)
        with T.no_grad():
            ip = T.arange(1, 33, dtype=i32, device=dev)
            hp = fk.prefill(m.transformer, c, [r], [(ip, 0)], dev)
            id_ = T.tensor([42], dtype=i32, device=dev)
            hd = fk.decode(m.transformer, c, [r], id_, [32], dev)
        assert (tuple(hp.shape), tuple(hd.shape)) == ((32, a.dim), (1, a.dim))
        assert T.isfinite(hp).all() and T.isfinite(hd).all()

    def test_mixed_fp8_weight_preserves_scales_with_bf16_compute_dtype(self):
        kw = "model.layers.0.self_attn.gate_proj.weight"
        ci = CkptWeightInfo("model.layers.{i}.self_attn.gate_proj.weight", identity)
        sw = AtomicWeight(name=ErnieW.ernie_attn_gate_w, weights=[ci], data_type=_BF)
        q1 = {"bits": 4, "group_size": 16, "is_quanted": True}
        q1["kv_cache_quant_method"] = "nvfp4"
        qc = qcm.ModelOptFp4Config(**q1, hybrid_attn_quant_method="FP8_PER_BLOCK")
        mw, lc = nqw.Ernie55MixedFp8Weight(sw, qc, name=sw.name), _NS(compute_dtype=_BF)
        T.manual_seed(11)
        fv = (T.randn(256, 256, dtype=_F32) * 3.0).to(_FP8)
        ue = T.tensor([[0.25, 0.5], [1.0, 2.0]], dtype=_F32)
        ds_, d_ = _DictSource, str(self.device)
        ou = mw._load_raw_tensor(ds_({kw: fv, kw + "_scale_inv": ue}), 0, d_, lc)
        assert ou[ErnieW.ernie_attn_gate_w].dtype == _FP8
        assert T.equal(
            ou[ErnieW.ernie_attn_gate_w].cpu().view(T.uint8), fv.view(T.uint8)
        )
        T.testing.assert_close(
            ou[ErnieW.ernie_attn_gate_s].cpu(), ue, rtol=0.0, atol=0.0
        )
        ns = T.tensor([[0.37, 0.19], [0.73, 0.61]], dtype=_F32)
        on = mw._load_raw_tensor(ds_({kw: fv, kw + "_scale_inv": ns}), 0, d_, lc)
        rep = lambda t: t.repeat_interleave(128, 0).repeat_interleave(128, 1)
        rm = fv.float() * rep(ns)
        gm = on[ErnieW.ernie_attn_gate_w].cpu().float() * rep(
            on[ErnieW.ernie_attn_gate_s].cpu()
        )
        assert float((gm - rm).norm() / rm.norm().clamp_min(1e-12)) < 0.08


if __name__ == "__main__":
    unittest.main()
