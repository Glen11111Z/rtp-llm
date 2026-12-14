"""GPU and config/weight unit tests for ERNIE-5.5-Flash-Preview and DSpARK."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch as T
from safetensors.torch import save_file

from rtp_llm import ops
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.models import ernie55 as em
from rtp_llm.models.ernie55 import kv_cache as ekv
from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.model_desc import ernie55 as md
from rtp_llm.models_py.modules.ernie55 import sparse_attn as sa
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.decode import decode_fmha_impl as dfi
from rtp_llm.models_py.modules.ernie55.fused_moe import ErnieFusedLatentMoe
from rtp_llm.models_py.modules.ernie55.moe import ErnieLatentMoe
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_scoring as dis
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.model_weight import W

_NS, _BF, _F32 = SimpleNamespace, T.bfloat16, T.float32
_I32, _FP8, _WV, _SWA = (
    T.int32,
    T.float8_e4m3fn,
    {**vars(W), **vars(ErnieW)},
    ekv.SWA_KV_TAG,
)
_PREV_JSON = (
    '{"architectures":["Ernie5_5_MoeForCausalLM"],"model_type":"ernie5_5_moe","activation_situ_beta":4.0,'
    '"activation_situ_linear_beta":25.0,"add_full_attention_sink_bias":true,"bos_token_id":1,"eos_token_id":[2,8],'
    '"pad_token_id":0,"compress_rope_theta":160000.0,"csa_dense_mode":true,"dspark_block_size":7,'
    '"dspark_markov_rank":256,"dspark_noise_token_id":1024,"first_k_dense_replace":1,"gated_attn_act":"sigmoid",'
    '"gated_attn_use_q_lora":true,"gated_linear_unit":true,"hc_eps":1e-6,"hc_mult":4,"hc_sinkhorn_iters":20,'
    '"head_dim":512,"hidden_act":"situ","hidden_size":4096,"hybrid_mla_attention":"mqa_dsa",'
    '"hybrid_mla_kv_lora_rank":512,"hybrid_mla_num_attention_heads":64,"hybrid_mla_num_key_value_heads":64,'
    '"hybrid_mla_q_lora_rank":1024,"hybrid_mla_qk_nope_head_dim":192,"hybrid_mla_qk_rope_head_dim":64,'
    '"hybrid_mla_v_head_dim":256,"index_head_dim":128,"index_n_heads":64,"index_topk":2048,"intermediate_size":14336,'
    '"kv_lora_rank":512,"latent_moe_use_norm":true,"max_position_embeddings":1048576,"moe_group_experts":false,'
    '"moe_intermediate_size":2048,"moe_latent_size":2048,"moe_layer_freq":1,"moe_shared_expert_gate":false,'
    '"moe_split_feature_routing":true,"moe_token_dispatcher_type":"deepep","mtp_shared_last_layer":true,'
    '"multimax":"lm_head","n_routed_experts":512,"n_shared_experts":1,"norm_topk_prob":true,"num_attention_heads":64,'
    '"num_experts_per_tok":10,"num_key_value_heads":1,"num_nextn_predict_layers":0,"o_groups":8,"o_lora_rank":1024,'
    '"q_lora_rank":1024,"qk_nope_head_dim":448,"qk_norm_type":"per_head","qk_pos_emb_head_dim":64,'
    '"qk_rope_head_dim":64,"quantization_config":{"activation_scheme":"dynamic","fmt":"e4m3","quant_method":"fp8",'
    '"expert_dtype":"mxfp4","scale_fmt":"ue8m0","weight_block_size":[128,128]},"rms_norm_eps":1e-6,'
    '"rope_interleave":true,"rope_theta":8000000,"rope_scaling":{"beta_fast":32,"beta_slow":1,"factor":16,'
    '"original_max_position_embeddings":65536,"type":"yarn"},"routed_scaling_factor":3.0,'
    '"routed_scaling_factor_learnable":true,"scoring_func":"sigmoid","sliding_window":128,"tie_word_embeddings":false,'
    '"torch_dtype":"bfloat16","use_attn_merger":true,"use_gated_attn":true,"use_vha_attention":true,'
    '"vocab_size":201216}'
)


def _binp(reqs, ids, ls, st, pf, dev, ver=False, dp=False, h=None):
    kw = {"is_prefill": pf, "is_target_verify": ver, "is_s_padded": False}
    kw.update({"use_device_length_proxy": dp, "auto_proxy_large_batch": False})
    kw.update({"always_proxy_prefix_dev": True, "input_hiddens": h, "device": dev})
    return sf.build_model_inputs(reqs, ids, ls, st, **kw)


def _cg_cap(dev, fn):
    fn()
    T.cuda.synchronize(dev)
    g = T.cuda.CUDAGraph()
    with T.cuda.graph(g):
        o = fn()
    return g, o


def _fkc(tags, nb, dev, a, gen):
    return fk.FakeKVCache(tags, 2, nb, dev, a, stride_pad=0, gen_num_per_cycle=gen)


class _CudaCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not T.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.device = T.device("cuda")


class Ernie55PreviewConfigAndWeightTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_preview_config_mxfp4_dspark_and_flashindexer_sidecar_loader(self):
        cd = self._tmp.name
        d = json.loads(_PREV_JSON)
        d["num_hidden_layers"], d["dspark_target_layer_ids"] = 8, [5, 6, 7]
        d["compress_ratios"] = [128 if i % 8 != 7 else -2 for i in range(8)]

        def wj(fn, obj):
            with open(os.path.join(cd, fn), "w", encoding="utf-8") as f:
                json.dump(obj, f)

        wj("config.json", d)
        fd = os.path.join(cd, "flashindexer")
        os.makedirs(fd, exist_ok=True)
        mt = {"model.embed_tokens.weight": T.zeros((16, 4096), dtype=_BF)}
        ck = "model.mtp.confidence_head.projection.weight"
        mt[ck] = T.zeros((1, 4352), dtype=_BF)
        for i in range(3):
            mt[f"model.mtp.{i}.input_layernorm.weight"] = T.ones(4096, dtype=_BF)
        save_file(mt, os.path.join(cd, "model.safetensors"))
        wm = {"weight_map": {k: "model.safetensors" for k in mt}}
        wj("model.safetensors.index.json", wm)
        ip = "model.layers.7.self_attn.core_attention.indexer."
        fk_, fb = ip + "linear_gate.weight", ip + "flashindexer_bias"
        ft = {fk_: T.randn((64, 4096), dtype=_BF), fb: T.zeros(64, dtype=_BF)}
        save_file(ft, os.path.join(fd, "flashindexer.safetensors"))
        assert ModelFactory.get_model_cls("ernie5_5_moe") is em.Ernie55
        assert ModelFactory.get_model_cls("ernie5_5_dspark") is em.Ernie55DSpark
        tc = em.Ernie55.create_config(cd)
        ec = tc.ernie55_config
        assert (tc.expert_weight_dtype, ec["has_compressor"]) == ("mxfp4", True)
        assert ec["has_flashindexer"] is True
        assert (tc.dspark_target_layer_ids, tc.dspark_markov_rank) == ([5, 6, 7], 256)
        assert (tc.dspark_noise_token_id, ec["dspark_block_size"]) == (1024, 7)
        ta = Ernie55Args.from_model_config(tc)
        assert (ta.expert_weight_dtype, ta.has_flashindexer) == ("mxfp4", True)
        assert ta.has_compressor is True
        pc, hw, kvc = ops.ParallelismConfig(), ops.HWKernelConfig(), KVCacheConfig()
        tw = em.Ernie55Weight(tc, pc, hw, kvc)
        tw._process_meta({}, set(mt))
        ti = tw.get_weight_info()
        dbn = {w.name: w for w in ti.layer_weights[7]}
        assert {ErnieW.ernie_indexer_gate_w, ErnieW.ernie_indexer_gate_bias} <= set(dbn)
        w1, s1 = dbn[ErnieW.ernie_routed_w1_w], dbn[ErnieW.ernie_routed_w1_s]
        assert (w1.data_type, s1.data_type) == (T.int8, T.float8_e8m0fnu)
        qi = ti.to_quant_weight_info(Fp8BlockWiseQuantConfig(is_quanted=True))
        tag = "Ernie55PerBlockFp8Weight"
        df8 = {w.name for w in qi.layer_weights[7] if tag in repr(w)}
        assert ErnieW.ernie_attn_o_w in df8 and ErnieW.ernie_routed_w1_w not in df8
        tc.ckpt_path, tc.phy2log_path = cd, ""
        fm = em.Ernie55.__new__(em.Ernie55)
        fm.model_config, fm.parallelism_config, fm.hw_kernel_config = tc, pc, hw
        fm.kv_cache_config, fm.moe_config = kvc, ops.MoeConfig()
        fm.load_method, fm.custom_module = LoadMethod.AUTO, None
        fm.merge_lora = fm.force_cpu_load_weights = False
        fm.loader_recycle_handles = fm.moe_pure_tp_preshard = False
        lg = fm.create_model_loader().get_load_config().database.load_tensor(fk_)
        assert (len(lg), tuple(lg[0].shape)) == (1, (64, 4096))
        dc = em.Ernie55DSpark.create_config(cd)
        dec = dc.ernie55_config
        assert (dc.num_layers, dc.is_mtp) == (3, True)
        assert (dec["has_compressor"], dec["has_flashindexer"]) == (False, False)
        assert dec["use_plain_rope"] and dec["dspark_enable_confidence_head"]
        assert [[x.tag for x in ds] for ds in dc.kv_cache_spec_descs] == [[_SWA]] * 3
        d2 = ekv.build_ernie55_dspark_kv_cache_spec_descs(2, 512)
        assert [[x.tag for x in ly] for ly in d2] == [[_SWA], [_SWA]]
        dsw = em.Ernie55DSparkWeight(dc, pc, hw, kvc)
        dsw._process_meta({}, set(mt))
        dsi = dsw.get_weight_info()
        w1 = "dspark_markov_w1 dspark_markov_w2 dspark_multimax_ranges dspark_multimax_ts"
        w2 = "dspark_hidden_norm_gamma ernie_dspark_fc_w ernie_dspark_confidence_w"
        assert {_WV[k] for k in f"{w1} {w2}".split()} <= {w.name for w in dsi.weights}
        l0 = {w.name for w in dsi.layer_weights[0]}
        assert ErnieW.ernie_routed_w1_w in l0 and ErnieW.ernie_compressor_wkv not in l0
        assert dsi.layer_weights[0][0].weights[0].name.split(".")[1] == "mtp"
        t0 = [x.tag for x in tc.kv_cache_spec_descs[0]]
        t7 = [x.tag for x in tc.kv_cache_spec_descs[7]]
        assert t0 == [ekv.HCA_KV_TAG, ekv.HCA_STATE_TAG, _SWA]
        assert t7 == [ekv.D_KV_TAG, ekv.INDEXER_KV_TAG]


class Ernie55Mxfp4FusedMoeTest(_CudaCase):
    def test_mxfp4_prefill_decode_cuda_graph_and_ep_parity(self):
        dev = self.device
        a = sf.preview_args(n_layers=2, n_routed_experts=8, n_activated_experts=4)
        lw = sf.build_mxfp4_moe_weights(a, seed=3100, device=dev)
        eg = ErnieLatentMoe(a, copy.copy(lw)).eval()
        fs = ErnieFusedLatentMoe(a, copy.copy(lw), ep_size=1, ep_rank=0).eval()
        assert fs.is_mxfp4_routed
        for m in (1, 17, 128):
            g = T.Generator("cpu").manual_seed(4000 + m)
            x = (T.randn(m, a.dim, generator=g) * 0.4).to(dev, _BF)
            with T.inference_mode():
                o = fs(x, is_decode=False)
                assert tuple(o.shape) == (m, a.dim) and sf.cosine_sim(o, eg(x)) > 0.992
        bd, gd = 8, T.Generator("cpu").manual_seed(4200)
        xd = (T.randn(bd, a.dim, generator=gd) * 0.4).to(dev, _BF)
        with T.inference_mode():
            assert sf.cosine_sim(fs(xd, is_decode=True), eg(xd)) > 0.992
            gr, cgo = _cg_cap(dev, lambda: fs(xd, is_decode=True))
            xn = (T.randn(bd, a.dim, generator=gd) * 0.4).to(dev, _BF)
            xd.copy_(xn)
            gr.replay()
            T.cuda.synchronize(dev)
            assert sf.cosine_sim(cgo, eg(xn)) > 0.992
            gr.reset()
        elw = dict(lw)
        for k in "w1_w w1_s w2_w w2_s w3_w w3_s".split():
            wk = _WV["ernie_routed_" + k]
            elw[wk] = lw[wk][:4].contiguous()
        fe0 = ErnieFusedLatentMoe(a, elw, ep_size=2, ep_rank=0).eval()
        with T.inference_mode():
            zf, zs, _, pr, _ = fe0.project_input_and_route(xd)
            rid = T.full((bd, a.n_activated_experts), 5, device=dev, dtype=_I32)
            er_ = fe0.forward_routed_experts(zf, zs, pr, rid, is_decode=False)
            assert float(er_.abs().max()) == 0.0


class Ernie55FlashIndexerTest(_CudaCase):
    def test_flashindexer_select_indices_and_paged_indexer_parity(self):
        dev = self.device
        for nt in (0, 1, 17, 128, 300):
            g = T.Generator("cpu").manual_seed(5100 + nt)
            q = T.randn(nt, 64, 128, generator=g).to(dev, _FP8)
            ws = T.randn(nt, 64, generator=g, dtype=_F32).to(dev)
            gw = (T.randn(64, 4096, generator=g) * 0.05).to(dev, _BF)
            b = T.linspace(-0.2, 0.2, 64, dtype=_BF, device=dev)
            hid = (T.randn(nt, 4096, generator=g) * 0.2).to(dev, _BF)
            qr, wr = sa.flashindexer_select_heads_ref(q, ws, gw, b, hid, topk_heads=8)
            ti, tg = dis.flashindexer_select_indices(gw, b, hid, topk_heads=8)
            assert (tuple(ti.shape), tuple(tg.shape)) == ((nt, 8), (nt, 8))
            if nt > 0:
                rs, i64 = T.arange(nt, device=dev).unsqueeze(1), ti.long()
                assert T.equal(q[rs, i64].float(), qr.float())
                assert (ws[rs, i64] * tg - wr).abs().max().item() < 2e-2
        sl, nb, tpb = 160, 8, fk.TPB
        idx_raw = T.zeros((nb, tpb // 64, 64 * 132), dtype=T.uint8, device=dev)
        dbf = T.zeros((nb, tpb, 576), dtype=_BF, device=dev)
        g = T.Generator("cpu").manual_seed(5500)
        kf8 = T.randn(sl, 128, generator=g).clamp(-4.0, 4.0).to(dev, _FP8)
        for sp in range((sl + 63) // 64):
            s0, s1 = sp * 64, min(sl, (sp + 1) * 64)
            v = idx_raw[1, sp, : (s1 - s0) * 128].view(_FP8).view(s1 - s0, 128)
            v.copy_(kf8[s0:s1])
        idx_raw[1, :, 64 * 128 :].view(_F32).fill_(1.0)
        if8, if3 = idx_raw.view(nb, -1).view(_FP8), idx_raw.view(nb, -1).view(_F32)
        bt = T.tensor([[1]], dtype=_I32, device=dev)
        qf8 = (T.randn(sl, 64, 128, generator=g) * 0.5).to(dev, _FP8)
        wf = T.ones((sl, 64), dtype=_F32, device=dev)
        gw = (T.randn(64, 4096, generator=g) * 0.05).to(dev, _BF)
        b = T.linspace(-1.0, 1.0, 64, dtype=_BF, device=dev)
        hid = (T.randn(sl, 4096, generator=g) * 0.2).to(dev, _BF)
        z = T.zeros(sl, dtype=_I32, device=dev)
        cu = T.tensor([0, sl], dtype=_I32, device=dev)
        pkw = {"is_prefill": True, "window_size": 128, "topk": 16, "total_d_kv": sl}
        pkw.update({"max_seqlen_k": sl, "cu_kv_i32": cu, "ks_i32": z})
        pkw["ke_i32"] = T.arange(1, sl + 1, dtype=_I32, device=dev)
        pkw.update({"max_ctx_len": sl, "zero_offsets_i32": z})
        sl_t = T.tensor([sl], dtype=_I32, device=dev)
        pos = (T.arange(sl, dtype=_I32, device=dev), z, sl_t)
        pos += (T.full((sl,), sl, dtype=_I32, device=dev), if8, if3, bt, tpb * 132, 132)
        pos += (tpb, tpb, dbf, bt, tpb * 576, nb, tpb, tpb)
        fkw = {"flashindexer_gate_w": gw, "flashindexer_bias": b, "hidden_2d": hid}
        fkw["flashindexer_topk_heads"] = 8
        _, pf, lf = sa.ernie_d_paged_fp8_indexer(qf8, wf, *pos, **pkw, **fkw)
        qs, ws = sa.flashindexer_select_heads_ref(qf8, wf, gw, b, hid, topk_heads=8)
        _, pr, lr = sa.ernie_d_paged_fp8_indexer(qs, ws, *pos, **pkw)
        assert T.equal(lf, lr) and T.equal(pf, pr)


class Ernie55PreviewTargetAndDSparkTest(_CudaCase):
    def tearDown(self):
        md.Ernie55Model._mtp_hidden_requested = False

    def _build_gw(self, a, seed, dtl=2):
        g, n, c = T.Generator("cpu").manual_seed(seed), a.hc_mult, a.dim
        dev = self.device
        rg = T.tensor([14.875, 15.8125, 8.75, 0.3046875], dtype=_BF, device=dev)
        tv = [-0.095703125, 0.470703125, -0.15625, -0.01531982421875]
        ts = T.tensor(tv, dtype=_BF, device=dev)
        fcw, fcs = sf.mk_fp8(c, dtl * c, seed + 50, dev, low_rank=False)
        gw = {W.embedding: (T.randn(a.vocab_size, c, generator=g) * 0.2).to(dev, _BF)}
        gw[W.lm_head] = (T.randn(a.vocab_size, c, generator=g) * 0.25).to(dev, _BF)
        o1 = T.ones(c, dtype=_BF, device=dev)
        gw[W.final_ln_gamma] = gw[W.dspark_hidden_norm_gamma] = o1
        gw[ErnieW.ernie_hc_head_fn] = (T.randn(n * c, n, generator=g) * 0.02).to(dev)
        gw[ErnieW.ernie_hc_head_base] = T.zeros(n, dtype=_F32, device=dev)
        gw[ErnieW.ernie_hc_head_scale] = T.tensor([0.5], dtype=_F32, device=dev)
        gw[ErnieW.ernie_multimax_ranges], gw[ErnieW.ernie_multimax_ts] = rg, ts
        gw[W.dspark_multimax_ranges], gw[W.dspark_multimax_ts] = rg.float(), ts.float()
        gw[ErnieW.ernie_dspark_fc_w], gw[ErnieW.ernie_dspark_fc_s] = fcw, fcs
        z64 = lambda: T.zeros((a.vocab_size, 64), dtype=_BF, device=dev)
        gw[W.dspark_markov_w1], gw[W.dspark_markov_w2] = z64(), z64()
        gw[ErnieW.ernie_dspark_confidence_w] = T.zeros(
            (1, c + 256), dtype=_BF, device=dev
        )
        return gw

    def _mk_dspark(self, nl, gamma, seed):
        dev = self.device
        kw = {"n_layers": nl, "compress_ratios": [128] * nl, "has_compressor": False}
        kw.update({"has_flashindexer": False, "use_plain_rope": True, "is_mtp": True})
        da = sf.preview_args(**kw)
        gw, b_ = self._build_gw(da, seed, 2), sf.build_preview_layer_weights
        kw_w = {"is_h": True, "is_dense": False, "device": dev}
        ws = [b_(da, **kw_w, seed=seed + 10 + 100 * i) for i in range(nl)]
        dmw = _NS(global_weights=gw, weights=ws)
        c1 = {"capture_aux_hidden_layer_ids": list(range(nl))}
        c1.update({"dspark_target_layer_ids": [0, 1], "dspark_gamma": gamma})
        c1.update({"dspark_noise_token_id": 7, "dspark_markov_rank": 64})
        dc = sf.preview_model_config_from_args(da, **c1)
        par = ops.ParallelismConfig()
        par.role_type = ops.RoleType.DECODE
        ds = md.Ernie55DSparkModel(dc, par, dmw, None, max_generate_batch_size=4)
        c = _fkc([(_SWA,)] * nl, 24, dev, da, gamma)
        ds.initialize(_NS(kv_cache=c, is_speculative=False))
        return da, gw, dc, dmw, ds, c

    def _din(self, r, ids, pos, pf=True, ver=False, feat=None):
        ls = [int(ids.numel())]
        return _binp([r], ids, ls, [pos], pf, self.device, ver, True, feat)

    def test_target_aux_hidden_capture_and_cuda_graph_isolation(self):
        dev = self.device
        kw = {"n_layers": 3, "compress_ratios": [128, -2, 128]}
        ta = sf.preview_args(**kw, has_compressor=True, has_flashindexer=True)
        gw, b_ = self._build_gw(ta, 6100, 2), sf.build_preview_layer_weights
        sp = ((True, True, 6110), (False, False, 6210), (True, False, 6310))
        ws = [b_(ta, is_h=h, is_dense=d, seed=s, device=dev) for h, d, s in sp]
        ckw = {"capture_aux_hidden_layer_ids": [1, 2], "dspark_gamma": 4}
        tc = sf.preview_model_config_from_args(ta, **ckw)
        tmw = _NS(global_weights=gw, weights=ws)
        tgt = md.Ernie55Model(tc, None, tmw, None, max_generate_batch_size=4)
        c = _fkc([fk.H_TAGS, fk.D_TAGS, fk.H_TAGS], 24, dev, ta, 4)
        tgt.initialize(_NS(kv_cache=c, is_speculative=True))
        assert tgt.has_mtp_hidden_buffer()

        def pre(r, n):
            r.ensure(n)
            ids = T.randint(0, ta.vocab_size, (n,), device=dev)
            tgt.forward(_binp([r], ids, [n], [0], True, dev))

        r0, r1 = fk.FakeRequest(c), fk.FakeRequest(c)
        with T.inference_mode():
            pre(r0, 12)
            ap = tgt.get_mtp_target_hidden_states(12)
            assert ap is not None and tuple(ap.shape) == (12, 2 * ta.dim)
            assert bool(T.isfinite(ap).all())
            aps = ap.clone()
            pre(r1, 8)
            r0.ensure(13), r1.ensure(9)
            dids = T.tensor([11, 22], dtype=_I32, device=dev)
            di = _binp([r0, r1], dids, [1, 1], [12, 8], False, dev, dp=True)
            fm = tgt.prepare_fmha_impl(di, is_cuda_graph=True)
            assert fm.cuda_graph_uses_device_metadata
            assert fm.skip_host_block_table_mirror_d2h
            gr, cgo = _cg_cap(dev, lambda: tgt.forward(di, fmha_impl=fm))
            aw = tgt.get_mtp_target_hidden_states(2).clone()
            pre(fk.FakeRequest(c), 6)
            assert not tgt._last_aux_from_cg
            r0.ensure(14), r1.ensure(10)
            dids.copy_(T.tensor([33, 44], dtype=_I32, device=dev))
            dn = _binp([r0, r1], dids, [1, 1], [13, 9], False, dev, dp=True)
            for tag, w in di.attention_inputs.items():
                wb, nb = w._base, dn.attention_inputs[tag]._base
                sl_ = nb.sequence_lengths_plus_1_device
                wb.sequence_lengths_plus_1_device.copy_(sl_)
                kb = nb.kv_cache_kernel_block_id_device
                wb.kv_cache_kernel_block_id_device[:, : int(kb.shape[1])].copy_(kb)
            fm.prepare_cuda_graph(dn.attention_inputs)
            gr.replay(), T.cuda.synchronize(dev)
            assert tgt._last_aux_from_cg
            acg = tgt.get_mtp_target_hidden_states(2)
            assert tuple(acg.shape) == (2, 2 * ta.dim)
            assert tuple(aps.shape) == (12, 2 * ta.dim)
            assert (not T.equal(acg, aw)) and bool(T.isfinite(cgo.hidden_states).all())
            ref_h = tgt.forward(dn).hidden_states
            assert sf.cosine_sim(cgo.hidden_states, ref_h) > 0.9999
            gr.reset()

    def test_dspark_compressorless_commit_pd_hook_propose_cuda_graph_and_post_layers(
        self,
    ):
        gm, cl, dev = 4, 12, self.device
        da, gw, dc, dmw, ds, c = self._mk_dspark(2, gm, 7100)
        th = (T.randn(5, da.dim, device=dev) * 0.3).bfloat16()
        with T.inference_mode():
            dl = ds.forward_post_layers(th)
            rl = T.mm(th.float(), gw[W.lm_head].float().t())
            ml = multimax(
                rl, gw[ErnieW.ernie_multimax_ranges], gw[ErnieW.ernie_multimax_ts]
            )
            assert (dl - rl).abs().max().item() < 1e-3
            assert (dl - ml).abs().max().item() > 1e-2
        r = fk.FakeRequest(c)
        r.ensure(cl + gm + 4)
        cf = (T.randn(cl, 2 * da.dim, device=dev) * 0.2).bfloat16()
        cids = T.randint(0, da.vocab_size, (cl,), dtype=_I32, device=dev)
        cin, sw = self._din(r, cids, 0, feat=cf), []
        pt = "rtp_llm.models_py.model_desc.ernie55.dspark_model.create_tagged_cache_store_writer"
        with mock.patch(pt, side_effect=lambda *_a: (lambda lid: sw.append(int(lid)))):
            cin.attention_inputs[_SWA].cache_store_inputs = object()
            with T.inference_mode():
                oc = ds.forward_commit(cin)
            assert (sw, tuple(oc.hidden_states.shape)) == ([0, 1], (cl, da.dim))
        kb0 = c.pools[(0, _SWA)][r.tables[_SWA][0]].view(_BF)
        assert bool(T.isfinite(kb0[: cl * da.h_head_dim]).all())
        anc = T.tensor([13] + [0] * (gm - 1), dtype=_I32, device=dev)
        pin = self._din(r, anc, cl)
        with T.inference_mode():
            oe = ds.forward_propose(pin).hidden_states.clone()
            assert tuple(oe.shape) == (gm, da.dim) and bool(T.isfinite(oe).all())
            fm = ds.prepare_fmha_impl(pin, is_cuda_graph=True)
            assert fm.cuda_graph_uses_device_metadata
            assert fm.skip_host_block_table_mirror_d2h
            gr, cgp = _cg_cap(dev, lambda: ds.forward_propose(pin, fmha_impl=fm))
            gr.replay(), T.cuda.synchronize(dev)
            assert sf.cosine_sim(cgp.hidden_states, oe) > 0.9999
            ef = (T.randn(2, 2 * da.dim, device=dev) * 0.2).bfloat16()
            t2 = T.tensor([55, 66], dtype=_I32, device=dev)
            ds.forward_commit(self._din(r, t2, cl, feat=ef))
            anc[0] = 99
            pin.input_ids[:gm].copy_(anc)
            pin.attention_inputs[_SWA]._pl_dev.fill_(cl + 2)
            fm.prepare_cuda_graph(pin.attention_inputs)
            gr.replay(), T.cuda.synchronize(dev)
            o99 = ds.forward_propose(self._din(r, anc, cl + 2)).hidden_states
            assert sf.cosine_sim(cgp.hidden_states, o99) > 0.9999
            assert not T.equal(cgp.hidden_states, oe)
            gr.reset()
        pp = ops.ParallelismConfig()
        pp.role_type = ops.RoleType.PREFILL
        dsp = md.Ernie55DSparkModel(dc, pp, dmw, None, max_generate_batch_size=4)
        dsp.initialize(_NS(kv_cache=c, is_speculative=False))
        with self.assertRaisesRegex(RuntimeError, "PREFILL"):
            dsp.forward_propose(pin)

    def test_dspark_commit_long_prefill_ring_filter_b1_and_commit_cg_h6(self):
        from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis

        gm, L, dev, tpb = 7, 300, self.device, fk.TPB
        da, _, _, _, ds, c = self._mk_dspark(1, gm, 9100)
        win, kc = int(da.window_size), _fkc([(_SWA,)], 16, dev, da, gm)
        eb = int(kc.eb[_SWA])
        assert eb == win + gm + 1
        r = fk.FakeRequest(kc)
        r.ensure(L + gm + 4)
        bt = T.tensor([r.tables[_SWA]], dtype=_I32, device=dev)
        sp = kc.pools[(0, _SWA)].view(_BF)
        ss = int(sp.stride(0))
        g = T.Generator("cpu").manual_seed(4242)
        kvr = (T.randn(L, 512, generator=g) * 0.25).to(dev, _BF)
        kvn = T.full((512,), 0.75, dtype=_BF, device=dev)
        fa = (64, L + 32, da.original_seq_len, da.compress_rope_theta, 1.0)
        fr = precompute_freqs_cis(*fa, da.beta_fast, da.beta_slow, device=dev)
        fri = T.stack([fr.real, fr.imag], -1).float().contiguous()
        pi, ri = T.arange(L, dtype=_I32, device=dev), T.zeros(L, dtype=_I32, device=dev)
        ei = T.tensor([L], dtype=_I32, device=dev)
        ck = sa.ernie_h_dspark_commit_kv
        kref = ck(kvr, kvn, fri, pi, ri, da.norm_eps, emit_kv_rot=True)
        assert kref is not None

        def chk_tail(lbl):
            for p in range(L - win, L):
                blk, ent = r.tables[_SWA][p // tpb], p % eb
                s_ = sp[blk, ent * 512 : (ent + 1) * 512]
                assert T.equal(s_, kref[p]), f"{lbl} p={p}"

        sp.zero_()
        c1 = {"swa_2d": sp, "swa_bt": bt, "swa_stride_bf16": ss, "swa_tpb": tpb}
        c2 = {"swa_eb": eb, "committed_ends": ei, "swa_window": win}
        ck(kvr, kvn, fri, pi, ri, da.norm_eps, **c1, **c2, emit_kv_rot=False)
        chk_tail("commit_kv")
        sp.zero_()
        sk = sa.ernie_h_dspark_scatter_kv
        sk(kref, pi, ri, sp, bt, ss, tpb, eb, committed_ends=ei, swa_window=win)
        chk_tail("scatter_kv")
        rf, rt, rcg = fk.FakeRequest(c), fk.FakeRequest(c), fk.FakeRequest(c)
        [r_.ensure(L + gm + 4) for r_ in (rf, rt)]
        rcg.ensure(gm + 8)
        fl = (T.randn(L, 2 * da.dim, device=dev) * 0.2).bfloat16()
        il = T.randint(0, da.vocab_size, (L,), dtype=_I32, device=dev)
        anc = T.tensor([17] + [0] * (gm - 1), dtype=_I32, device=dev)
        with T.inference_mode():
            ds.forward_commit(self._din(rf, il, 0, feat=fl))
            ds.forward_commit(self._din(rt, il[-win:], L - win, feat=fl[-win:]))
            of = ds.forward_propose(self._din(rf, anc, L)).hidden_states
            ot = ds.forward_propose(self._din(rt, anc, L)).hidden_states
            assert sf.cosine_sim(of, ot) > 0.99999
            fs = (T.randn(gm + 1, 2 * da.dim, device=dev) * 0.2).bfloat16()
            is_ = T.randint(0, da.vocab_size, (gm + 1,), dtype=_I32, device=dev)
            c1_ = self._din(rf, is_, L, ver=True, feat=fs)
            cfm = ds.prepare_fmha_impl(c1_, is_cuda_graph=True)
            cfm.prepare_cuda_graph(c1_.attention_inputs)
            cg, _ = _cg_cap(dev, lambda: ds.forward_commit(c1_, fmha_impl=cfm))
            c2_ = self._din(rcg, is_, 0, ver=True, feat=fs)
            c1_.attention_inputs[_SWA]._pl_dev.zero_()
            cfm.prepare_cuda_graph(c2_.attention_inputs)
            cg.replay(), T.cuda.synchronize(dev)
            cb0 = c.pools[(0, _SWA)][rcg.tables[_SWA][0]].view(_BF)
            assert float(cb0[: (gm + 1) * da.h_head_dim].abs().max()) > 0.0
            cg.reset()

    def test_dspark_propose_cuda_graph_refreshes_swa_bt_buf_via_prepare_callback(self):
        win, gm, dev = 128, 3, self.device
        da, _, _, _, ds, c = self._mk_dspark(1, gm, 9200)
        ra, rb = fk.FakeRequest(c), fk.FakeRequest(c)
        [r_.ensure(win + gm + 4) for r_ in (ra, rb)]
        assert ra.tables[_SWA][0] != rb.tables[_SWA][0]
        pids = T.tensor([11] + [0] * (gm - 1), dtype=_I32, device=dev)
        with T.inference_mode():
            for r in (ra, rb):
                ids = T.randint(0, da.vocab_size, (win,), dtype=_I32, device=dev)
                ft = (T.randn(win, 2 * da.dim, device=dev) * 0.2).bfloat16()
                ds.forward_commit(self._din(r, ids, 0, feat=ft))
            pa, pb = self._din(ra, pids, win, False), self._din(rb, pids, win, False)
            fm = ds.prepare_fmha_impl(pa, is_cuda_graph=True)
            assert ds.needs_prepare_cuda_graph_callback()
            fm.prepare_cuda_graph(pa.attention_inputs)
            cgo = T.empty((gm, da.dim), dtype=_BF, device=dev)
            fn = lambda: cgo.copy_(ds.forward_propose(pa, fmha_impl=fm).hidden_states)
            cg, _ = _cg_cap(dev, fn)
            fm.prepare_cuda_graph(pb.attention_inputs)
            cg.replay(), T.cuda.synchronize(dev)
            ref = ds.forward_propose(pb).hidden_states
            T.testing.assert_close(cgo, ref, rtol=1e-2, atol=1e-2)
            cg.reset()


class TestErnie55OptDRuntimeFlags(unittest.TestCase):
    def test_ernie55_models_advertise_device_only_owned_flags(self):
        par = ops.ParallelismConfig()
        par.role_type = ops.RoleType.DECODE
        mc = sf.preview_model_config_from_args(sf.preview_args())
        tgt = md.Ernie55Model(mc, par, None, None, max_generate_batch_size=4)
        ak = {"n_layers": 1, "compress_ratios": [128], "has_compressor": False}
        ak.update({"has_flashindexer": False, "use_plain_rope": True, "is_mtp": True})
        da = sf.preview_args(**ak)
        c1 = {"capture_aux_hidden_layer_ids": [0], "dspark_target_layer_ids": [0, 1]}
        c2 = {"dspark_gamma": 3, "dspark_noise_token_id": 7, "dspark_markov_rank": 64}
        dc = sf.preview_model_config_from_args(da, **c1, **c2)
        ds = md.Ernie55DSparkModel(dc, par, None, None, max_generate_batch_size=4)
        for m, ncb in ((tgt, False), (ds, True)):
            assert not (
                m.needs_context_total_kv_length() or m.needs_host_attention_mirrors()
            )
            assert m.eager_outputs_owned() and m.supports_native_bf16_lm_head()
            assert m.supports_device_only_attention_metadata
            assert m.needs_prepare_cuda_graph_callback() == ncb
        mtp = md.Ernie55MtpModel.__new__(md.Ernie55MtpModel)
        assert mtp.supports_device_only_attention_metadata
        fmi = dfi.Ernie55DecodeFmhaImpl
        assert fmi.cuda_graph_uses_device_metadata
        assert fmi.skip_host_block_table_mirror_d2h

    def test_triton_dspark_kernels_match_reference(self):
        if not T.cuda.is_available():
            self.skipTest("CUDA required")
        from rtp_llm.models_py.model_desc.ernie55 import dspark_model as dm
        from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm
        from rtp_llm.models_py.speculative.dspark_proposer_mixin import map_context_rows

        dev = T.device("cuda")
        T.manual_seed(42)
        for rows, dim in ((0, 4096), (17, 4096), (5, 384)):
            x = T.randn((rows, dim), device=dev, dtype=_BF)
            w = T.randn(dim, device=dev, dtype=_BF)
            o = dm._triton_dspark_rmsnorm(x, w, 1e-6)
            assert (o.dtype, tuple(o.shape)) == (w.dtype, (rows, dim))
            if rows > 0:
                ref = ErnieRMSNorm(w, 1e-6)(x)
                T.testing.assert_close(o, ref, rtol=1e-2, atol=2e-2)
        c0 = (([10], [5], 5), ([10, 20, 30], [2, 0, 3], 7))
        c1 = ((list(range(3, 195, 3)), [1, 0, 2, 3] * 16, 110),)
        for pfx, ls, rc in c0 + c1:
            pt = T.tensor(pfx, device=dev, dtype=_I32)
            lt = T.tensor(ls, device=dev, dtype=_I32)
            req, pos, ends = dm._triton_dspark_commit_meta(pt, lt, rc)
            l64 = lt.to(T.long)
            er = pt.to(T.long) + l64
            rr, pr = map_context_rows(l64.cumsum(0) - l64, l64, er, rc)
            assert T.equal(req, rr) and T.equal(pos, pr) and T.equal(ends, er.to(_I32))
        buf = T.full((9, 300), -7, device=dev, dtype=_I32)
        src = T.randint(1, 999, (5, 199), device=dev, dtype=_I32)
        dm._triton_padded_copy_2d(buf, src, 5, 199)
        exp = T.zeros((9, 300), device=dev, dtype=_I32)
        exp[:5, :199] = src
        assert T.equal(buf, exp)
        dm._triton_padded_copy_2d(buf)
        assert T.equal(buf, T.zeros_like(buf))

    def test_rebalance_branch_agreement_and_non_pow2_triton(self):
        from rtp_llm.models_py.modules.ernie55.fused_moe import rebalance as rm

        if not T.cuda.is_available():
            self.skipTest("Requires CUDA")
        dev, lat, tk, cap, cts = T.device("cuda:0"), 1536, 6, 384, [1100, 145, 146, 146]
        rkw = {"latent_dim": lat, "topk": tk, "num_experts": 64}
        for rk in (0, 1):
            rb = rm.MegaMoePrefillRebalancer(rk, 4, _NS(), dev, **rkw)
            x0 = T.zeros((cap, lat), device=dev, dtype=_FP8)
            sb = _NS(num_max_tokens_per_rank=cap, x=x0)
            sb.x_sf = T.zeros((cap, rb.scale_k), device=dev, dtype=_I32)
            sb.topk_weights = T.zeros((cap, tk), device=dev, dtype=_F32)
            sb.topk_idx = T.zeros((cap, tk), device=dev, dtype=T.int64)
            seen = []

            def fm(t):
                seen.append(int(t))
                return T.zeros((t, lat), device=dev, dtype=_BF)

            ln = cts[rk]
            with mock.patch("torch.distributed.all_to_all_single"):
                z = T.randn((ln, lat), device=dev, dtype=_BF)
                w = T.rand((ln, tk), device=dev)
                idx = T.zeros((ln, tk), device=dev, dtype=T.int64)
                kw_r = {"sym_buf": sb, "call_mega": fm, "counts": cts}
                out = rb.redistribute_forward(z, w, idx, **kw_r)
            exp_s = [384, 1] if rk == 0 else [384, 0]
            assert (tuple(out.shape), seen) == ((ln, lat), exp_s)
        rb0, rows = rm.MegaMoePrefillRebalancer(0, 2, _NS(), dev, **rkw), 5
        zr = T.randn((rows, lat), device=dev, dtype=_BF)
        wr = T.rand((rows, tk), device=dev)
        ir = T.arange(rows * tk, device=dev, dtype=T.int64).reshape(rows, tk)
        pk = T.empty((rows, rb0.row_bytes), device=dev, dtype=T.uint8)
        rb0._pack_suffix(zr, wr, ir, pk, rows)
        ux = T.empty((rows, lat), device=dev, dtype=_FP8)
        usf = T.empty((rows, rb0.scale_k), device=dev, dtype=_I32)
        uw = T.empty((rows, tk), device=dev)
        ui = T.empty((rows, tk), device=dev, dtype=T.int64)
        rb0._copy_packed_slice(
            rb0._packed_views(pk), (ux.view(T.uint8), usf, uw, ui), rows
        )
        cx, csf, cw, ci = map(T.empty_like, (ux, usf, uw, ui))
        rb0._copy_packed_slice(
            (ux.view(T.uint8), usf, uw, ui), (cx.view(T.uint8), csf, cw, ci), rows
        )
        T.testing.assert_close(cw, wr)
        assert T.equal(ci, ir) and T.equal(csf, usf)
        assert T.equal(cx.view(T.uint8), ux.view(T.uint8))


if __name__ == "__main__":
    unittest.main()
