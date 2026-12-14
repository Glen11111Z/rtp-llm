"""Hy4-flash registration, config, weight-descriptor, and KV cache spec tests."""

import tempfile
import unittest
from types import SimpleNamespace

import torch

import rtp_llm.config.py_config_modules as pcm
import rtp_llm.ops as ops
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import ModelDict
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.models.hy4flash import Hy4Flash, Hy4FlashWeight
from rtp_llm.models.hy4flash import kv_cache as kvc
from rtp_llm.models.hy4flash import weight as wm
from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
from rtp_llm.multimodal.multimodal_mixin_register import get_multimodal_mixin_cls
from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_mixin import Hy4FlashMixin
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as th
from rtp_llm.utils.model_weight import W

_DROP_FLASH = (
    "compressed_indexer_compress_ratio compressed_indexer_group_topk "
    "compressed_indexer_head_dim compressed_indexer_num_attention_heads "
    "engram_fp8_embedding engram_layer_head_vocab_sizes engram_layer_ids "
    "engram_max_ngram_size engram_n_embed_per_ngram engram_n_head_per_ngram "
    "engram_pad_id engram_seed routed_expert_hidden_size sliding_window "
    "swa_num_attention_heads swa_qk_nope_head_dim swa_qk_rope_head_dim swa_v_head_dim"
).split()


class _DictSrc(TensorSource):
    def __init__(self, data=None, fb=None):
        self._d, self._fb, self.loaded = data or {}, fb, []

    def load_tensor(self, name, data_type=torch.float16):
        self.loaded.append((name, data_type))
        return [(self._d[name] if name in self._d else self._fb(name)).to(data_type)]

    def has_tensor(self, name):
        return name in self._d or self._fb is not None

    def get_database(self):
        return None


def _kv_lt(n=8):
    return [
        "indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention"
        for i in range(n)
    ]


def _mini_hy4(n=78):
    tc = dict(th.make_mini_hy4_config_dict(6)["text_config"])
    for k in _DROP_FLASH:
        tc.pop(k, None)
    tc.update(architectures=["HYV4ForCausalLM"], model_type="hy_v4", hidden_size=6144)
    tc.update(image_token_id=120120, index_head_dim=128, index_n_heads=32)
    tc.update(index_topk=2048, intermediate_size=18432, moe_intermediate_size=2048)
    tc.update(n_routed_experts=256, num_attention_heads=64, num_key_value_heads=64)
    tc.update(num_experts_per_tok=8, num_hidden_layers=n, q_lora_rank=2048)
    tc.update(
        routed_scaling_factor=2.827, mlp_layer_types=["dense"] + ["sparse"] * (n - 1)
    )
    tc["layer_types"] = ["deepseek_sparse_attention"] * n
    tc["indexer_types"] = [
        "full" if (i == 0 or (i - 1) % 4 == 0) else "shared" for i in range(n)
    ]
    rp = dict(mrope_interleaved=True, mrope_section=[12, 10, 10], rope_theta=10000000)
    tc["rope_parameters"] = {**rp, "rope_type": "default"}
    wq = dict(type="float", num_bits=8, strategy="block", block_structure=[128, 128])
    qc = dict(quant_method="compressed-tensors", format="float-quantized")
    qc["config_groups"] = {"block_fp8_w8a8": {"targets": ["Linear"], "weights": wq}}
    vc = dict(hidden_size=1536, num_hidden_layers=40, num_attention_heads=16)
    vc["out_hidden_size"] = 6144
    ls = [61, 65, 69, 73, 77]
    out = dict(architectures=["HYV4VLForConditionalGeneration"], model_type="hy_v4_vl")
    out.update(quantization_config=qc, text_config=tc, vision_config=vc)
    out.update(dfly_num_hidden_layers=5, dfly_target_kv_layers=ls)
    out.update(dfly_target_index_layer=ls, dfly_target_index_topk=2048)
    out.update(dfly_mask_token_id=120009, dfly_mtp_fusion="slot0")
    out["dfly_enable_hidden_correction"] = True
    return out


def _bw(w_cls, cfg, keys):
    w = w_cls(cfg, ops.ParallelismConfig(), ops.HWKernelConfig(), KVCacheConfig())
    w._process_meta({}, set(keys))
    return w


def _lcomps(info, lid):
    return {c.name: c for w in info.layer_weights[lid] for c in w.get_components()}


class Hy4FlashAndHy4ConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_hy4flash_and_78l_config_args_registration_and_kv_spec(self):
        eq = self.assertEqual
        th.write_config_json(self._tmp.name, th.make_mini_hy4_config_dict())
        cfg = Hy4Flash._create_config(self._tmp.name)
        ac, st, hc = cfg.attn_config, cfg.special_tokens, cfg.hy4_config
        eq((cfg.num_layers, cfg.hidden_size, cfg.vocab_size), (6, 3072, 120832))
        eq((ac.head_num, ac.nope_head_dim, ac.rope_head_dim), (32, 192, 64))
        eq((ac.v_head_dim, ac.q_lora_rank, ac.kv_lora_rank), (256, 1024, 512))
        eq((ac.sliding_window, ac.indexer_topk, cfg.expert_num), (512, 2048, 512))
        eq((cfg.moe_k, cfg.moe_inter_size, cfg.hc_mult), (16, 1536, 4))
        eq((cfg.moe_layer_index, cfg.swiglu_limit), ([1, 2, 3, 4, 5], 10.0))
        eq(
            (st.bos_token_id, st.eos_token_id, st.pad_token_id),
            (120000, 120025, 120002),
        )
        eq(
            (cfg.mm_model_config.mm_sep_tokens, hc["engram_layer_ids"]),
            ([[120120], [120124]], [2, 4]),
        )
        self.assertTrue(ac.use_mla and cfg.mm_model_config.is_multimodal)
        self.assertIs(Hy4Flash.get_weight_cls(), Hy4FlashWeight)

        eq(wm._layer_type(["deepseek_sparse_attention"] * 6, 0), "indexed_attention")
        c_bad = th.make_mini_hy4_config_dict()
        c_bad["text_config"]["moe_router_use_sigmoid"] = False
        th.write_config_json(self._tmp.name, c_bad)
        with self.assertRaises(ValueError):
            Hy4Flash._create_config(self._tmp.name)

        for arch, mt, cls in (
            ("HYV4FlashForConditionalGeneration", "hy_v4_flash", Hy4Flash),
            ("HYV4VLForConditionalGeneration", "hy_v4_vl", Hy4Flash),
            ("HYV4ForCausalLM", "hy_v4", Hy4Flash),
            ("HYV4ForCausalLMDFly", "hy_v4_dfly", Hy4FlashDfly),
        ):
            eq(ModelDict.get_ft_model_type_by_hf_architectures(arch), mt)
            self.assertIs(ModelFactory.get_model_cls(mt), cls)
        for mt in ("hy_v4_flash", "hy_v4_vl", "hy_v4"):
            self.assertIs(get_multimodal_mixin_cls(mt), Hy4FlashMixin)

        th.write_config_json(self._tmp.name, _mini_hy4(78))
        c78 = Hy4Flash._create_config(self._tmp.name)
        ac7 = c78.attn_config
        eq((c78.num_layers, c78.hidden_size, ac7.head_num), (78, 6144, 64))
        eq(
            (ac7.sliding_window, ac7.indexer_head_num, ac7.indexer_head_dim),
            (0, 32, 128),
        )
        eq((c78.expert_num, c78.moe_k), (256, 8))
        a = Hy4Args.from_model_config(c78)
        self.assertFalse(a.use_compressed_indexer or a.sandwich_norm)
        full_l = [i for i in range(78) if a.has_own_indexer(i)]
        eq((len(full_l), sum(a.is_shared_indexer(i) for i in range(78))), (21, 57))
        eq((full_l[:4], full_l[-1]), ([0, 1, 5, 9], 77))
        Hy4Flash._apply_kv_cache_config(c78, KVCacheConfig())
        ds = c78.kv_cache_spec_descs
        eq(len(ds), 78)
        for lid, ly in enumerate(ds):
            tags = [d.tag for d in ly]
            self.assertNotIn(kvc.SWA_KV_TAG, tags)
            eq(ly[0].entry_elems, kvc.HY_KV_ENTRY_BYTES_FP8)
            if lid == 0 or (lid - 1) % 4 == 0:
                eq(
                    (tags, ly[1].entry_elems),
                    ([kvc.HY_KV_TAG, kvc.INDEXER_KV_TAG], 128),
                )
            else:
                eq(tags, [kvc.HY_KV_TAG])


class Hy4WeightAndDflyDescriptorsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        th.write_config_json(self._tmp.name, th.make_mini_hy4_config_dict())
        self.flash_cfg = Hy4Flash._create_config(self._tmp.name)

    def test_hy4flash_dfly_and_split_fp8_weights_slicing_and_dequant(self):
        eq, f8, f32 = self.assertEqual, torch.float8_e4m3fn, torch.float32
        bk = {
            "model.layers.1.mlp.gate.e_score_correction_bias",
            "model.layers.0.self_attn.q_a_proj.weight",
        }
        w = _bw(Hy4FlashWeight, self.flash_cfg, bk)
        info = w.get_weight_info()
        l0, l1, l3 = (set(_lcomps(info, i)) for i in (0, 1, 3))
        cm = {
            Hy4W.__dict__[f"hy4_{k}"]
            for k in "hc_attn_fn q_a_w kv_kc kv_vc attn_sink q_b_w o_w".split()
        }
        mr = {
            W.moe_gate,
            Hy4W.hy4_moe_norm,
            Hy4W.hy4_moe_gate_up_w,
            Hy4W.hy4_moe_down_w,
            W.e_score_correction_b,
        }
        self.assertTrue(cm <= l0 and (cm | mr) <= l1 and (cm | mr) <= l3)
        self.assertTrue(
            {Hy4W.hy4_indexer_wq, Hy4W.hy4_indexer_ape} <= l3
            and Hy4W.hy4_indexer_wq not in l1
        )
        self.assertTrue(
            {Hy4W.hy4_dense_w1, Hy4W.hy4_post_fc2_norm} <= l0 and W.moe_w1 not in l0
        )
        self.assertTrue(
            {Hy4W.hy4_hc_head_fn, W.lm_head, W.embedding}
            <= {x.name for x in info.weights}
        )
        eq([w._head_num_for(i) for i in (0, 1, 3, 4)], [32, 64, 32, 64])

        quant = Fp8BlockWiseQuantConfig(is_quanted=True)
        qinfo = info.to_quant_weight_info(quant)
        ws = [ow for ly in info.layer_weights for ow in ly]
        self.assertFalse(any(PerBlockFp8Weight.support(quant, ow) for ow in ws))
        self.assertIn(Hy4W.hy4_moe_gate_up_w, _lcomps(qinfo, 3))

        pfx = "model.layers.1.mlp.experts"
        ps = ("gate_up_proj", "down_proj")
        stk_k = bk | {f"{pfx}.{p}{s}" for p in ps for s in ("", "_scale_inv")}
        l1_s = _lcomps(_bw(Hy4FlashWeight, self.flash_cfg, stk_k).get_weight_info(), 1)
        ne = int(self.flash_cfg.expert_num)
        d_st = {
            f"{pfx}.gate_up_proj": torch.ones((ne, 16, 8), dtype=f8),
            f"{pfx}.down_proj": torch.ones((ne, 8, 8), dtype=f8),
        }

        def _lc(sel):
            kw = dict(compute_dtype=torch.bfloat16, moe_pure_tp_preshard=False)
            return SimpleNamespace(get_selected_experts=lambda _l, _e: sel, **kw)

        s_st, g_k, d_k = _DictSrc(d_st), Hy4W.hy4_moe_gate_up_w, Hy4W.hy4_moe_down_w
        t1 = l1_s[g_k]._load_raw_tensor(s_st, 1, "cpu", _lc([0, 1]))[g_k]
        t2 = l1_s[d_k]._load_raw_tensor(s_st, 1, "cpu", _lc([0, 1]))[d_k]
        eq(
            ((t1.dtype, tuple(t1.shape)), (t2.dtype, tuple(t2.shape))),
            ((f8, (2, 16, 8)), (f8, (2, 8, 8))),
        )

        self.assertIs(Hy4FlashDfly.get_weight_cls(), wm.Hy4FlashDflyWeight)
        dcfg = Hy4FlashDfly._create_config(self._tmp.name)
        tgt = Hy4Flash.__new__(Hy4Flash)
        tgt.model_config = self.flash_cfg
        eq(
            Hy4FlashDfly.speculative_weight_alias_names(tgt, dcfg),
            (W.embedding, W.lm_head),
        )
        with self.assertRaises(TypeError):
            Hy4FlashDfly.speculative_weight_alias_names(object(), dcfg)
        t_h, sp = (
            Hy4Flash._create_config(self._tmp.name),
            pcm.SpeculativeExecutionConfig(),
        )
        t_h.num_layers, sp.gen_num_per_cycle = 5, 5
        ModelFactory._setup_dspark_configs(sp, t_h, dcfg)
        self.assertFalse(sp.sp_dspark_sample_from_anchor)
        eq(sp.sp_dspark_mask_token_id, dcfg.dspark_noise_token_id)
        eq(Hy4DflyArgs.from_model_config(dcfg, num_speculative_tokens=3).query_width, 4)

        with tempfile.TemporaryDirectory() as tmp:
            cfg2 = _mini_hy4(2)
            cfg2["text_config"]["n_routed_experts"] = 8
            th.write_config_json(tmp, cfg2)
            sk_s = "0.self_attn.indexer.wq_b.weight 1.mlp.gate.e_score_correction_bias "
            sk_s += "1.mlp.experts.0.gate_proj.weight 1.mlp.experts.0.gate_proj.weight_scale "
            sk_s += "1.self_attn.o_proj.weight_scale"
            sk = {f"model.layers.{s}" for s in sk_s.split()}
            c_2 = Hy4Flash._create_config(tmp)
            info2 = _bw(Hy4FlashWeight, c_2, sk).get_weight_info()
            c0, l1_ep = _lcomps(info2, 0), _lcomps(info2, 1)
            want0 = {
                Hy4W.hy4_dense_w1,
                Hy4W.hy4_indexer_wq,
                Hy4W.hy4_indexer_key_norm_b,
            }
            self.assertTrue(want0 <= set(c0))
            mkeys = (g_k, Hy4W.hy4_moe_gate_up_s, d_k, Hy4W.hy4_moe_down_s)
            for k, dt in zip(mkeys, (f8, f32, f8, f32)):
                self.assertIsInstance(l1_ep[k], MoeAtomicWeight)
                eq((l1_ep[k].stacked_ckpt_keys, l1_ep[k].data_type), (False, dt))
            ts = {}
            for e in (4, 5):
                for pr, off, sh in (
                    ("gate_proj", 1, (4, 8)),
                    ("up_proj", 11, (4, 8)),
                    ("down_proj", 21, (8, 4)),
                ):
                    kp = f"model.layers.1.mlp.experts.{e}.{pr}"
                    ts[f"{kp}.weight"] = torch.full(sh, float(e + off), dtype=f8)
                    ts[f"{kp}.weight_scale"] = torch.full(
                        (1, 1), float(e + off) * 0.25, dtype=f32
                    )
            src2 = _DictSrc(ts)
            w1, s1, w2, _ = [
                l1_ep[k]._load_raw_tensor(src2, 1, "cpu", _lc([4, 5]))[k] for k in mkeys
            ]
            self.assertTrue(
                all(".experts.4." in n or ".experts.5." in n for n, _ in src2.loaded)
            )
            eq(
                (tuple(w1.shape), tuple(s1.shape), tuple(w2.shape)),
                ((2, 8, 8), (2, 2, 1), (2, 8, 4)),
            )
            self.assertTrue(
                torch.all(w1[0, :4].float() == 5.0)
                and torch.all(w1[0, 4:].float() == 15.0)
            )
            eq(
                (round(s1[0, 0, 0].item(), 4), round(s1[0, 1, 0].item(), 4)),
                (1.25, 3.75),
            )

            c_dq = _mini_hy4(6)
            c_dq["text_config"].update(
                num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=256
            )
            c_dq.update(
                dfly_num_hidden_layers=1,
                dfly_target_kv_layers=[1],
                dfly_target_index_layer=[1],
            )
            th.write_config_json(tmp, c_dq)
            dk = {"model.dfly_layers.0.self_attn.kv_b_proj.weight_scale"}
            di = _bw(
                wm.Hy4FlashDflyWeight, Hy4FlashDfly._create_config(tmp), dk
            )._get_weight_info()
            dq0 = _lcomps(di, 0)
            self.assertIsInstance(dq0[Hy4W.hy4_kv_kc], wm._Hy4DequantKvBAtomicWeight)
            self.assertIsInstance(dq0[Hy4W.hy4_kv_vc], wm._Hy4DequantKvBAtomicWeight)
            torch.manual_seed(7)
            rw = (torch.randn(896, 256) * 2.0).to(f8)
            rs = torch.rand(7, 2, dtype=f32) * 0.5 + 0.1
            msrc = _DictSrc(fb=lambda n: rs if n.endswith(".weight_scale") else rw)
            lcd = SimpleNamespace(compute_dtype=torch.bfloat16)
            kc = dq0[Hy4W.hy4_kv_kc]._load_raw_tensor(msrc, 0, "cpu", lcd)[
                Hy4W.hy4_kv_kc
            ]
            vc = dq0[Hy4W.hy4_kv_vc]._load_raw_tensor(msrc, 0, "cpu", lcd)[
                Hy4W.hy4_kv_vc
            ]
            ph = wm._dequant_block_fp8_2d(rw, rs).view(2, 448, 256)
            torch.testing.assert_close(kc, ph[:, :192, :].contiguous(), rtol=0, atol=0)
            torch.testing.assert_close(vc, ph[:, 192:, :].contiguous(), rtol=0, atol=0)


class Hy4KvCacheAndSwaPolicyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        th.write_config_json(self._tmp.name, th.make_mini_hy4_config_dict(6))

    def test_pool_topology_and_fp8_modes(self):
        eq, u8, bf = self.assertEqual, ops.DataType.TYPE_UINT8, ops.DataType.TYPE_BF16
        gt = ops.CacheGroupType.SWA
        for fp8, kv_e, idx_e, dt, al in (
            (False, 576, 128, bf, 4608),
            (True, kvc.HY_KV_ENTRY_BYTES_FP8, 132, u8, 0),
        ):
            ds = kvc.build_hy4_kv_cache_spec_descs(_kv_lt(8), fp8_kv=fp8)
            eq(len(ds), 8)
            for idx, ly in enumerate(ds):
                d0 = ly[0]
                eq(
                    (d0.entry_elems, d0.dtype, d0.block_stride_bytes_alignment),
                    (kv_e, dt, al),
                )
                if idx in (0, 1, 5):
                    eq(
                        ([d.tag for d in ly], ly[1].entry_elems),
                        ([kvc.HY_KV_TAG, kvc.INDEXER_KV_TAG], idx_e),
                    )
                else:
                    eq([d.tag for d in ly], [kvc.SWA_KV_TAG])

        cfg = Hy4Flash._create_config(self._tmp.name)
        cfg.ckpt_path = self._tmp.name
        Hy4Flash._apply_kv_cache_config(cfg, KVCacheConfig())
        eq(
            cfg.hybrid_attention_config.hybrid_attention_types,
            [ops.HybridAttentionType.NONE] * 6,
        )
        eq(cfg.cache_key_hash_seed, kvc.HY_CACHE_KEY_HASH_SEED)

        fp8_kc = KVCacheConfig()
        fp8_kc.fp8_kv_cache = 1
        for cls in (Hy4Flash, Hy4FlashDfly):
            m = cls._create_config(self._tmp.name)
            m.ckpt_path = self._tmp.name
            cls._apply_kv_cache_config(m, fp8_kc)
            eq(m.attn_config.kv_cache_dtype, ops.KvCacheDataType.FP8)
            by_t = {d.tag: d for ly in m.kv_cache_spec_descs for d in ly}
            eq((by_t[kvc.HY_KV_TAG].entry_elems, by_t[kvc.HY_KV_TAG].dtype), (656, u8))
            if cls is Hy4FlashDfly:
                ad = by_t[kvc.DFLY_ANCHOR_TAG]
                eq((ad.dtype, ad.group_type), (bf, gt))
                self.assertIsNone(ad.capacity)
                eq(
                    ad.entry_elems,
                    kvc.dfly_anchor_shard_elems(m.hidden_size, m.num_layers),
                )
            else:
                ix_d = by_t[kvc.INDEXER_KV_TAG]
                eq((ix_d.dtype, ix_d.entry_elems), (u8, 132))

        bad = Hy4Flash._create_config(self._tmp.name)
        bad.attn_config.kv_lora_rank = 256
        with self.assertRaisesRegex(ValueError, "HY4_FP8_KV_GEOMETRY"):
            Hy4Flash._apply_kv_cache_config(bad, fp8_kc)

        def_kc, kdt = KVCacheConfig(), ops.KvCacheDataType
        for ex, kvl, md, ke, pdt in (
            (None, 512, "fp8", kdt.FP8, u8),
            ("bf16", 512, "bf16", kdt.BASE, bf),
            (None, 256, "bf16", kdt.BASE, bf),
        ):
            m = Hy4Flash._create_config(self._tmp.name)
            m.ckpt_path, m.attn_config.kv_lora_rank = self._tmp.name, kvl
            if ex is not None:
                m.hy4_config["kv_cache_dtype"] = ex
            eq(kvc.resolve_hy4_kv_cache_mode(m, def_kc), md)
            Hy4Flash._apply_kv_cache_config(m, def_kc)
            eq(
                (m.attn_config.kv_cache_dtype, m.kv_cache_spec_descs[0][0].dtype),
                (ke, pdt),
            )

    def test_swa_and_dfly_anchor_policy(self):
        eq = self.assertEqual
        for win, tpb, exp in ((512, 128, 5), (512, 64, 9), (0, 128, 2)):
            eq(kvc.compute_swa_active_tail_blocks(win, tpb), exp)

        for reuse, ov in ((True, 0), (False, 0), (True, 123), (False, 123), (False, 1)):
            mc, kc = Hy4Flash._create_config(self._tmp.name), KVCacheConfig()
            kc.seq_size_per_block, kc.reuse_cache, kc.swa_pool_blocks = 128, reuse, ov
            Hy4Flash._apply_kv_cache_config(mc, kc)
            swa_descs = [
                d
                for ly in mc.kv_cache_spec_descs
                for d in ly
                if d.tag == kvc.SWA_KV_TAG
            ]
            self.assertTrue(len(swa_descs) > 0)
            for d in swa_descs:
                self.assertTrue(d.reuse.enable_prefix_reuse)
                if ov == 0:
                    self.assertIsNone(d.capacity)
                else:
                    eq(d.capacity.explicit_block_num, max(2, ov))
                    self.assertTrue(d.capacity.charge_to_paged_budget)

        for ov in (0, 99):
            d_cfg, kc_d = Hy4Flash._create_config(self._tmp.name), KVCacheConfig()
            d_cfg.is_mtp, d_cfg.num_layers, d_cfg.gen_num_per_cycle = True, 5, 5
            d_cfg.hy4_config["layer_types"] = ["indexed_attention"] * 5
            kc_d.seq_size_per_block, kc_d.swa_pool_blocks = 128, ov
            Hy4Flash._apply_kv_cache_config(d_cfg, kc_d)
            anchor_descs = [ld[1] for ld in d_cfg.kv_cache_spec_descs]
            eq(len(anchor_descs), 5)
            for d in anchor_descs:
                self.assertFalse(d.reuse.enable_prefix_reuse)
                if ov == 0:
                    self.assertIsNone(d.capacity)
                else:
                    self.assertTrue(d.capacity.charge_to_paged_budget)
                    eq(d.capacity.explicit_block_num, 99)


if __name__ == "__main__":
    unittest.main()
