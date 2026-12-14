"""ERNIE-5.5 registration, config, KV cache, and weight-descriptor tests."""

import json
import os
import pathlib
import tempfile
import unittest
from types import SimpleNamespace

from rtp_llm import ops
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models import ernie55 as em
from rtp_llm.models.ernie55 import kv_cache as ekv
from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.utils.model_weight import W

_WV = {**vars(W), **vars(ErnieW)}
_ws = lambda names: {_WV[k] for k in names.split()}
_DS_S = '{"dspark_noise_token_id":200000,"dspark_target_layer_ids":[1],"dspark_markov_rank":256,"num_dspark_layers":1}'
_MINI = (
    '{"architectures":["Ernie5_5_MoeForCausalLM"],"model_type":"ernie5_5_moe","activation_situ_beta":4.0,'
    '"activation_situ_linear_beta":25.0,"add_full_attention_sink_bias":true,"bos_token_id":1,"eos_token_id":[2,8],'
    '"pad_token_id":0,"compress_rope_theta":160000.0,"csa_dense_mode":true,"first_k_dense_replace":1,'
    '"gated_attn_act":"sigmoid","gated_attn_use_q_lora":true,"gated_linear_unit":true,"hc_eps":1e-6,"hc_mult":4,'
    '"hc_sinkhorn_iters":20,"head_dim":512,"hidden_act":"situ","hidden_size":4096,"hybrid_mla_attention":"mqa_dsa",'
    '"hybrid_mla_kv_lora_rank":512,"hybrid_mla_num_attention_heads":64,"hybrid_mla_num_key_value_heads":64,'
    '"hybrid_mla_q_lora_rank":1024,"hybrid_mla_qk_nope_head_dim":192,"hybrid_mla_qk_rope_head_dim":64,'
    '"hybrid_mla_v_head_dim":256,"index_head_dim":128,"index_n_heads":64,"index_topk":2048,"intermediate_size":14336,'
    '"kv_lora_rank":512,"latent_moe_use_norm":true,"max_position_embeddings":1048576,"moe_group_experts":false,'
    '"moe_intermediate_size":2048,"moe_latent_size":2048,"moe_layer_freq":1,"moe_shared_expert_gate":false,'
    '"moe_split_feature_routing":true,"moe_token_dispatcher_type":"deepep","mtp_shared_last_layer":true,'
    '"multimax":"lm_head","n_routed_experts":512,"n_shared_experts":1,"norm_topk_prob":true,"num_attention_heads":64,'
    '"num_experts_per_tok":10,"num_key_value_heads":1,"num_nextn_predict_layers":1,"o_groups":8,"o_lora_rank":1024,'
    '"q_lora_rank":1024,"qk_nope_head_dim":448,"qk_norm_type":"per_head","qk_pos_emb_head_dim":64,'
    '"qk_rope_head_dim":64,"rms_norm_eps":1e-6,"rope_interleave":true,"rope_theta":8000000,"rope_scaling":{'
    '"beta_fast":32,"beta_slow":1,"factor":16,"original_max_position_embeddings":65536,"type":"yarn"},'
    '"routed_scaling_factor":3.0,"routed_scaling_factor_learnable":true,"scoring_func":"sigmoid","sliding_window":128,'
    '"tie_word_embeddings":false,"torch_dtype":"bfloat16","use_attn_merger":true,"use_gated_attn":true,'
    '"use_vha_attention":true,"vocab_size":201216}'
)


def _mini_config(nl=6):
    d = json.loads(_MINI)
    d["compress_ratios"] = [128, -2, 128, -2, 128, -2, -2][:nl] + [-2]
    d["num_hidden_layers"] = nl
    return d


def _load_cfg(tmp, cls=em.Ernie55, *, public=False, **ov):
    raw = {**_mini_config(), **ov}
    pathlib.Path(tmp, "config.json").write_text(json.dumps(raw))
    return cls.create_config(tmp) if public else cls._create_config(tmp)


def _is_fp8_w(w):
    from rtp_llm.models.ernie55.quant_weight import Ernie55PerBlockFp8Weight

    return issubclass(type(w), Ernie55PerBlockFp8Weight)


class _TmpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)


class Ernie55ConfigTest(_TmpCase):
    def setUp(self):
        super().setUp()
        self.config = _mini_config()

    def test_create_config(self):
        c, eq = _load_cfg(self._tmp.name), self.assertEqual
        a, e, st = c.attn_config, c.ernie55_config, c.special_tokens
        eq((c.num_layers, c.hidden_size, c.vocab_size), (6, 4096, 201216))
        eq((a.head_num, a.size_per_head, a.rope_head_dim, a.o_groups), (64, 512, 64, 8))
        eq((a.sliding_window, a.layer_compress_ratios), (128, [128, -2] * 3))
        eq((c.expert_num, c.moe_k, c.moe_inter_size), (512, 10, 2048))
        eq((c.n_shared_experts, c.moe_layer_index), (1, [1, 2, 3, 4, 5]))
        eq((c.hc_mult, c.hc_sinkhorn_iters), (4, 20))
        eq((st.bos_token_id, st.eos_token_id), (1, 2))
        rc = a.rope_config
        eq((a.compress_rope_theta, rc.base, rc.scale), (160000.0, 8000000, 16))
        w1 = '{"moe_latent_size":2048,"latent_moe_use_norm":true,"moe_split_feature_routing":true,'
        w2 = '"hybrid_mla_kv_lora_rank":512,"hybrid_mla_qk_nope_head_dim":192,"hybrid_mla_v_head_dim":256,'
        w3 = '"num_nextn_predict_layers":1,"mtp_shared_last_layer":true,"mtp_compress_ratios":[-2],'
        w4 = '"hidden_act":"situ","activation_situ_beta":4.0,"activation_situ_linear_beta":25.0,"extra_eos_token_ids":[8]}'
        for k, v in json.loads(w1 + w2 + w3 + w4).items():
            eq(e[k], v, k)

    def test_rejects_unsupported_ratio(self):
        bad = [4] + self.config["compress_ratios"][1:]
        with self.assertRaises(ValueError):
            _load_cfg(self._tmp.name, compress_ratios=bad)

    def test_mtp_config(self):
        c, eq = _load_cfg(self._tmp.name, em.Ernie55Mtp), self.assertEqual
        ec = c.ernie55_config
        eq((c.num_layers, c.attn_config.layer_compress_ratios), (1, [-2]))
        eq((c.moe_layer_index, ec["first_k_dense_replace"], c.is_mtp), ([0], 0, True))
        eq((ec["mtp_layer_prefix"], c.hc_mult * c.hidden_size), (6, 16384))
        dm = _load_cfg(self._tmp.name, em.Ernie55Mtp, use_dense_mtp=True)
        eq((dm.moe_layer_index, dm.ernie55_config["first_k_dense_replace"]), ([], 1))

    def test_mtp_speculative_weight_aliases(self):
        tmp = self._tmp.name
        t_cfg = _load_cfg(tmp, em.Ernie55, public=True)
        d_cfg = em.Ernie55Mtp.create_config(tmp)
        ft = em.Ernie55.__new__(em.Ernie55)
        ft.model_config = t_cfg
        fn = em.Ernie55Mtp.speculative_weight_alias_names
        self.assertEqual(fn(ft, d_cfg), (W.embedding, W.lm_head))
        with self.assertRaises(TypeError):
            fn(SimpleNamespace(), d_cfg)
        bad = em.Ernie55Mtp.create_config(tmp)
        bad.vocab_size += 1
        with self.assertRaises(ValueError):
            fn(ft, bad)

    def test_mtp_python_model_wiring(self):
        try:
            from rtp_llm.models_py.model_desc import ernie55 as md
        except ImportError as exc:
            if "libcuda.so" in str(exc):
                self.skipTest(f"CPU worker without CUDA driver: {exc}")
            raise
        hd = em.Ernie55Mtp.__new__(em.Ernie55Mtp)
        hd.model_config = _load_cfg(self._tmp.name, em.Ernie55Mtp, public=True)
        hd.parallelism_config = ops.ParallelismConfig()
        hd.hw_kernel_config = ops.HWKernelConfig()
        hd.weight = hd.moe_config = hd.fmha_config = None
        hd.max_generate_batch_size = 8
        try:
            hd._create_python_model()
            self.assertIsInstance(hd.py_model, md.Ernie55MtpModel)
            assert md.Ernie55Model._mtp_hidden_requested
        finally:
            md.Ernie55Model._mtp_hidden_requested = False

    def test_factory_registration(self):
        from rtp_llm.model_factory_register import ModelDict

        t = ModelDict.get_ft_model_type_by_hf_architectures("Ernie5_5_MoeForCausalLM")
        self.assertEqual(t, "ernie5_5")
        assert ModelFactory.get_model_cls("ernie5_5_moe") is em.Ernie55
        assert ModelFactory.get_model_cls("ernie5_5_mtp") is em.Ernie55Mtp


class Ernie55WeightInfoTest(_TmpCase):
    def _build_w(self, cfg, cls=em.Ernie55Weight):
        w = cls(cfg, ops.ParallelismConfig(), ops.HWKernelConfig(), KVCacheConfig())
        w._process_meta({}, set())
        return w

    def _ck(self, info, lid):
        ls = info.layer_weights[lid]
        return {c.name.format(i=lid, expert_id=0) for w in ls for c in w.weights}

    def setUp(self):
        super().setUp()
        self.config = _load_cfg(self._tmp.name)

    def test_all_ernie_weights_have_tp_strategy(self):
        eks = [
            v
            for k, v in vars(ErnieW).items()
            if k.startswith("ernie_") and type(v) is str
        ]
        assert len(eks) >= 90
        self.assertEqual([k for k in eks if k not in W.gpt_style_tp_strategy], [])

    def test_fp8_quant_dispatch_is_unique(self):
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

        q = Fp8BlockWiseQuantConfig(is_quanted=True)
        mc = em.Ernie55Mtp._create_config(self._tmp.name)
        for cls, cfg in ((em.Ernie55Weight, self.config), (em.Ernie55MtpWeight, mc)):
            with self.subTest(cls=cls.__name__):
                qi = self._build_w(cfg, cls).get_weight_info().to_quant_weight_info(q)
                fp8 = [w for ly in qi.layer_weights for w in ly if _is_fp8_w(w)]
                assert fp8 and ErnieW.ernie_attn_o_w in {w.name for w in fp8}

    def test_layer_module_sets_and_checkpoint_key_layout(self):
        info = self._build_w(self.config).get_weight_info()
        hn = {w.name for w in info.layer_weights[0]}
        dn = {w.name for w in info.layer_weights[1]}
        c_ = "ernie_hc_attn_mapping ernie_hc_ffn_mapping ernie_attn_gate_w"
        cm = _ws(f"{c_} ernie_vha_u ernie_vha_v")
        h_ = "ernie_compressor_wkv ernie_compressor_ape ernie_attn_ogroup_w"
        hw = cm | _ws(f"{h_} ernie_attn_sink ernie_ffn_w1_w")
        d1 = "ernie_indexer_wk ernie_attn_kv_b_w ernie_attn_softmax_offset"
        d2 = "ernie_router_w ernie_router_w1 ernie_moe_fc1_latent_w ernie_moe_latent_norm"
        dw = cm | _ws(f"{d1} {d2}")
        assert hw <= hn and dw <= dn
        assert hn.isdisjoint(_ws("ernie_indexer_wk ernie_router_w"))
        assert dn.isdisjoint(_ws("ernie_compressor_wkv ernie_ffn_w1_w"))
        hc, dc = self._ck(info, 0), self._ck(info, 1)
        gc = {c.name for w in info.weights for c in w.weights}
        s0 = "self_attn.linear_o_group_proj self_attn.core_attention.compressor.ape"
        s1 = "self_attn.core_attention.indexer.wk.weight block_sparse_moe.gate.weight_1"
        s1b = "block_sparse_moe.experts.0.w2.weight_scale_inv"
        s1c = "self_attention_hyper_connection.mapping_proj.weight"
        sg = "model.embed_tokens.weight lm_head.weight model.mhc_contract.hc_head_fn"
        k0 = (*s0.split(), "mlp.gate_proj.weight")
        assert {f"model.layers.0.{k}" for k in k0} <= hc
        assert {f"model.layers.1.{k}" for k in (*s1.split(), s1b, s1c)} <= dc
        assert {*sg.split(), "model.lm_head.multimax_ranges"} <= gc

    def test_mtp_weight_info_and_ckpt_keys(self):
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

        cfg = em.Ernie55Mtp._create_config(self._tmp.name)
        info = self._build_w(cfg, em.Ernie55MtpWeight).get_weight_info()
        assert len(info.layer_weights) == 1
        ln = {w.name for w in info.layer_weights[0]}
        w_s = "ernie_indexer_wk ernie_router_w ernie_moe_fc1_latent_w ernie_routed_w1_w"
        nw = _ws("ernie_ffn_w1_w ernie_compressor_wkv")
        assert _ws(w_s) <= ln and ln.isdisjoint(nw)
        mc, p6 = self._ck(info, 0), "model.layers.6."
        k1 = "transformer_layer.self_attention_hyper_connection.mapping_proj.weight"
        k2 = "transformer_layer.mlp_hyper_connection.mapping_proj.weight"
        assert {p6 + k for k in (k1, k2, "block_sparse_moe.gate.weight_1")} <= mc
        assert p6 + "self_attention_hyper_connection.mapping_proj.weight" not in mc
        g1 = "embedding lm_head ernie_multimax_ranges ernie_multimax_ts ernie_mtp_enorm"
        g2 = "ernie_mtp_hnorm ernie_mtp_shared_head_norm ernie_mtp_e_proj_w"
        g3 = "ernie_mtp_h_proj_w ernie_mtp_hc_head_base ernie_mtp_hc_head_fn"
        wn = {w.name for w in info.weights}
        assert _ws(f"{g1} {g2} {g3} ernie_mtp_hc_head_scale") <= wn
        qi = info.to_quant_weight_info(Fp8BlockWiseQuantConfig(is_quanted=True))
        gf = {w.name for w in qi.weights if _is_fp8_w(w)}
        assert _ws("ernie_mtp_e_proj_w ernie_mtp_h_proj_w") <= gf


class Ernie55KvCacheSpecTest(_TmpCase):
    def test_layer_routing_ratios_and_widths(self):
        eq = self.assertEqual
        eq(ekv.SWA_KV_TAG, "swa_kv")
        ht = [ekv.HCA_KV_TAG, ekv.HCA_STATE_TAG, ekv.SWA_KV_TAG]
        dt = [ekv.D_KV_TAG, ekv.INDEXER_KV_TAG]
        d5 = ekv.build_ernie55_kv_cache_spec_descs(5, [128, -2, 128, -2, -2], False)
        eq([[x.tag for x in ly] for ly in d5], [ht, dt, ht, dt, dt])
        rg = ops.OpaqueBlockEntryCountMode.STATE_RING
        cp = ops.OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
        for fp8, de, da in ((False, 1152, 576), (True, 656, 0)):
            with self.subTest(fp8_kv=fp8):
                ds = ekv.build_ernie55_kv_cache_spec_descs(2, [128, -2], fp8_kv=fp8)
                h, d = {x.tag: x for x in ds[0]}, {x.tag: x for x in ds[1]}
                eq(h[ekv.HCA_STATE_TAG].state_ring_overlap, 0)
                r0 = (h[ekv.HCA_STATE_TAG], (128, rg, 1024))
                r1 = (h[ekv.SWA_KV_TAG], (128, rg, 1024))
                r2 = (h[ekv.HCA_KV_TAG], (128, cp, 1024))
                r3 = (d[ekv.D_KV_TAG], (1, cp, de))
                r4 = (d[ekv.INDEXER_KV_TAG], (1, cp, 132))
                for x, w in (r0, r1, r2, r3, r4):
                    eq((x.compression_ratio, x.entry_count_mode, x.entry_elems), w)
                eq(d[ekv.D_KV_TAG].block_stride_bytes_alignment, da)
        eq(ekv.resolve_ernie55_tokens_per_block(64), 256)
        assert ekv.resolve_ernie55_tokens_per_block(128) is None

    def test_descs_and_fp8_kv_flow_into_model_config(self):
        from rtp_llm.config.model_args import ModelArgs
        from rtp_llm.config.model_config import build_model_config

        eq, tmp = self.assertEqual, self._tmp.name
        c = _load_cfg(tmp)
        c.attn_config.tokens_per_block = c.attn_config.kernel_tokens_per_block = 64
        em.Ernie55._apply_kv_cache_config(c, None)
        assert c.attn_config.kv_cache_dtype != ops.KvCacheDataType.FP8
        eq(len(c.kv_cache_spec_descs), c.num_layers)
        eq([d.tag for d in c.kv_cache_spec_descs[0]], ["hca_kv", "hca_state", "swa_kv"])
        eq([d.tag for d in c.kv_cache_spec_descs[1]], ["d_kv", "ernie_indexer_kv"])
        eq({d.tag: d.entry_elems for d in c.kv_cache_spec_descs[0]}["hca_kv"], 1024)
        ac = c.attn_config
        eq((ac.tokens_per_block, ac.kernel_tokens_per_block), (256, 256))
        hat = list(c.hybrid_attention_config.hybrid_attention_types)
        eq(hat, [ops.HybridAttentionType.NONE] * c.num_layers)
        dr = _load_cfg(tmp, public=True)
        eq(len(dr.kv_cache_spec_descs), dr.num_layers)
        kvc, ma = KVCacheConfig(), ModelArgs()
        kvc.fp8_kv_cache, ma.model_type = 1, "ernie5_5_moe"
        ma.ckpt_path = ma.tokenizer_path = tmp
        pdl = ops.ProfilingDebugLoggingConfig()
        for cls in (em.Ernie55, em.Ernie55Mtp):
            with self.subTest(cls=cls.__name__):
                mc = cls._create_config(tmp)
                mc.quantization = "FP8_PER_BLOCK"
                kw = {"model_config": mc, "model_args": ma, "kv_cache_config": kvc}
                build_model_config(**kw, profiling_debug_logging_config=pdl)
                cls._apply_kv_cache_config(mc, kvc)
                eq(mc.attn_config.kv_cache_dtype, ops.KvCacheDataType.FP8)
                idx = 1 if cls is em.Ernie55 else 0
                dm = {d.tag: d for d in mc.kv_cache_spec_descs[idx]}
                dk, ik = dm["d_kv"], dm["ernie_indexer_kv"]
                eq((dk.entry_elems, dk.block_stride_bytes_alignment), (656, 0))
                eq(ik.entry_elems, 132)
                if cls is em.Ernie55:
                    hm = {d.tag: d for d in mc.kv_cache_spec_descs[0]}
                    assert hm["hca_kv"].entry_elems == 1024 == hm["swa_kv"].entry_elems


class Ernie55PrepareFmhaImplTest(unittest.TestCase):
    def setUp(self):
        try:
            from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
        except ImportError as exc:
            if "libcuda.so" in str(exc):
                self.skipTest(f"CPU worker without CUDA driver: {exc}")
            raise
        self._Ernie55Model = Ernie55Model

    def test_prepare_fmha_impl_non_graph_and_graph_guards(self):
        from rtp_llm.config import cuda_graph as cg

        fn = self._Ernie55Model.prepare_fmha_impl
        assert fn(object(), None) is None
        mode = cg.CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH
        with self.assertRaises(cg.GenerationPrefillCudaGraphUnsupportedBackend):
            fn(object(), None, cuda_graph_selection_mode=mode)
        with self.assertRaisesRegex(NotImplementedError, "ERNIE55_CUDA_GRAPH_PENDING"):
            fn(object(), None, is_cuda_graph=True)


class Ernie55PreviewSchemaAndSidecarTest(_TmpCase):
    def test_quantization_and_dspark_schema_guards(self):
        tmp = self._tmp.name
        q1 = {"quant_method": "gptq", "weight_block_size": [128, 128]}
        q2 = {"quant_method": "fp8", "weight_block_size": [64, 64]}
        c0 = ({"quantization_config": q1}, "quant_method")
        c1 = ({"quantization_config": q2}, "weight_block_size")
        for ov, pat in (c0, c1, ({"dspark_block_size": 0}, "dspark_block_size")):
            with self.subTest(pat=pat), self.assertRaisesRegex(ValueError, pat):
                _load_cfg(tmp, **ov)
        c = _load_cfg(tmp)
        assert c.dspark_sample_from_anchor
        assert [8] in c.special_tokens.stop_words_id_list
        c2 = _load_cfg(tmp, dspark_sample_from_anchor=False)
        assert not c2.dspark_sample_from_anchor

    def test_flashindexer_sidecar_and_dspark_kv_config(self):
        import torch as T
        from safetensors.torch import save_file

        from rtp_llm.model_loader.load_config import LoadMethod
        from rtp_llm.utils.database import CkptDatabase, CkptFileInfo

        tmp, bf = self._tmp.name, T.bfloat16
        fdir = os.path.join(tmp, "flashindexer")
        os.makedirs(fdir, exist_ok=True)
        fp = os.path.join(fdir, "flashindexer.safetensors")
        ms = os.path.join(tmp, "model.safetensors")
        tn = "model.layers.1.self_attn.core_attention.indexer.linear_gate.weight"
        save_file({tn: T.zeros((64, 4096), dtype=bf)}, fp)
        save_file({"model.embed_tokens.weight": T.zeros((4, 4096), dtype=bf)}, ms)
        db = CkptDatabase(tmp)
        assert not any(fp == f.file_name for f in db._all_pretrain_file_list)
        db.add_pretrain_file(CkptFileInfo(file_name=fp))
        assert any(fp == f.file_name for f in db._all_pretrain_file_list)
        assert len(db.load_tensor(tn)) == 1
        off = _load_cfg(tmp, enable_flashindexer=False)
        assert not off.ernie55_config["has_flashindexer"]
        os.remove(fp)
        kw = {"enable_flashindexer": True, "has_compressor": True, **json.loads(_DS_S)}
        con = _load_cfg(tmp, public=True, **kw)
        con.ckpt_path = tmp
        assert con.ernie55_config["has_flashindexer"]
        pc, hw, kvc = ops.ParallelismConfig(), ops.HWKernelConfig(), KVCacheConfig()
        mo = em.Ernie55.__new__(em.Ernie55)
        mo.model_config, mo.parallelism_config, mo.hw_kernel_config = con, pc, hw
        mo.kv_cache_config, mo.moe_config = kvc, ops.MoeConfig()
        mo.load_method, mo.custom_module = LoadMethod.AUTO, None
        mo.merge_lora = mo.force_cpu_load_weights = False
        mo.loader_recycle_handles = mo.moe_pure_tp_preshard = False
        mo.weight = em.Ernie55Weight(con, pc, hw, kvc)
        with self.assertRaises(FileNotFoundError):
            mo.create_model_loader()
        ek, mk = "model.embed_tokens.weight", "model.mtp.0.input_layernorm.weight"
        save_file({ek: T.zeros((4, 4096), dtype=bf), mk: T.ones(4096, dtype=bf)}, ms)
        dc = em.Ernie55DSpark._create_config(tmp)
        dw = em.Ernie55DSparkWeight(dc, pc, hw, kvc)
        dw._process_meta({}, {ek, mk})
        dn = {w.name for w in dw.get_weight_info().weights}
        no = _ws("ernie_multimax_ranges ernie_multimax_ts ernie_dspark_confidence_w")
        assert dn.isdisjoint(no)
        assert _ws("dspark_multimax_ranges dspark_multimax_ts") <= dn
        kc = KVCacheConfig()
        kc.fp8_kv_cache = True
        em.Ernie55DSpark._apply_kv_cache_config(dc, kc)
        self.assertEqual(dc.attn_config.kv_cache_dtype, ops.KvCacheDataType.FP8)


if __name__ == "__main__":
    unittest.main()
