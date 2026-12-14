import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.py_config_modules import LoraConfig
from rtp_llm.config.py_config_modules import QuantizationConfig as QuantizationArgs
from rtp_llm.config.quant_config import (
    Fp8BlockWiseQuantConfig,
    ModelOptFp4Config,
    init_quant_config,
)
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import (
    _hf_architecture_2_ft,
    get_lazy_model_module_path,
)
from rtp_llm.models.base_model import BaseModel
from rtp_llm.multimodal.multimodal_mixin_register import get_multimodal_mixin_cls
from rtp_llm.ops import (
    CPRotateMethod,
    DataType,
    EPLBConfig,
    KvCacheDataType,
    KVCacheSpecType,
    MoeConfig,
    ParallelismConfig,
    ProfilingDebugLoggingConfig,
    RoleType,
    TaskType,
    TpCacheTransferMode,
)


def checkpoint_config(model_type="kimi_k31", *, draft=False):
    # Only configuration is materialized; this test never creates fake weights.
    text = {
        "model_type": "kimi_linear",
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
        "hidden_size": 256,
        "vocab_size": 256,
        "max_position_embeddings": 1024,
        "intermediate_size": 128,
        "num_attention_heads": 8,
        "q_lora_rank": 128,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "num_experts": 8,
        "num_experts_per_token": 2,
        "moe_intermediate_size": 128,
        "routed_expert_hidden_size": 128,
        "num_shared_experts": 1,
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "attn_res_block_size": 2,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "linear_attn_config": {
            "num_heads": 8,
            "head_dim": 128,
            "gate_lower_bound": -5.0,
            "use_full_rank_gate": True,
            "kda_layers": [1],
            "full_attn_layers": [2, 3] if draft else [2],
        },
        "quantization_config": {
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {"weights": {"num_bits": 4, "group_size": 32}}
            },
        },
    }
    if model_type == "kimi_k31":
        text["dsa_config"] = {
            "dsa_layers": [2],
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "indexer_use_fp8": True,
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        }
    return {"model_type": model_type, "text_config": text}


class KimiK31ConfigTest(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("RTP_MLA_PREFILL_EXPANDED_KV_BUDGET_GIB", None)
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"

    def build_config(
        self,
        model_type="kimi_k31",
        *,
        fp8_cache=False,
        override=None,
        quantization="",
        eplb_config=None,
    ):
        draft = model_type.endswith("_mtp")
        source_type = "kimi_k3" if draft else model_type
        checkpoint = checkpoint_config(source_type, draft=draft)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        Path(temporary.name, "config.json").write_text(json.dumps(checkpoint))
        args = ModelArgs()
        args.model_type = model_type
        args.ckpt_path = args.tokenizer_path = temporary.name
        args.task_type = TaskType.LANGUAGE_MODEL
        args.act_type = "BF16"
        args.json_model_override_args = json.dumps(override or {})
        cache = KVCacheConfig()
        cache.fp8_kv_cache = int(fp8_cache)
        cache.seq_size_per_block = cache.kernel_seq_size_per_block = 128
        quantization_args = QuantizationArgs()
        quantization_args.quantization = quantization
        return ModelFactory.create_model_config(
            args,
            LoraConfig(),
            cache,
            ProfilingDebugLoggingConfig(),
            quantization_config=quantization_args,
            eplb_config=eplb_config,
        )

    def test_kimi_k3_requires_eplb_to_be_disabled(self):
        for model_type in ("kimi_k3", "kimi_k31"):
            model_cls = ModelFactory.get_model_cls(model_type)
            eplb_config = EPLBConfig()
            config = self.build_config(model_type, eplb_config=eplb_config)
            self.assertFalse(config.eplb_config.enable_eplb())
            sentinel = object()
            with patch.object(
                BaseModel, "from_config", return_value=sentinel
            ) as base_from_config:
                self.assertIs(model_cls.from_config(model_config=config), sentinel)
                base_from_config.assert_called_once_with(config)
            for mode in ("STATS", "EPLB", "ALL"):
                with self.subTest(model_type=model_type, mode=mode):
                    eplb_config.eplb_mode = mode
                    enabled_config = self.build_config(
                        model_type, eplb_config=eplb_config
                    )
                    with patch.object(BaseModel, "from_config") as base_from_config:
                        with self.assertRaisesRegex(
                            ValueError, f"{model_type} requires --eplb_mode NONE"
                        ):
                            model_cls.from_config(model_config=enabled_config)
                        base_from_config.assert_not_called()

    def test_kimi_k3_requires_mega_moe_strategy_in_engine_config(self):
        def make_engine_config(strategy: str):
            moe_config = MoeConfig()
            moe_config.moe_strategy = strategy
            scheduler_config = SimpleNamespace(
                max_context_batch_size=2,
                max_batch_tokens_size=0,
                prefill_chunk_size=0,
            )
            return SimpleNamespace(
                parallelism_config=ParallelismConfig(),
                runtime_config=SimpleNamespace(
                    fifo_scheduler_config=scheduler_config,
                    model_name="",
                    use_batch_decode_scheduler=False,
                ),
                pd_sep_config=SimpleNamespace(role_type=RoleType.PDFUSION),
                moe_config=moe_config,
            )

        for model_type in ("kimi_k3", "kimi_k31", "kimi_k3_mtp", "kimi_k31_mtp"):
            config = self.build_config(model_type)
            for invalid in ("auto", "deepep_normal"):
                with self.subTest(model_type=model_type, moe_strategy=invalid):
                    engine_config = make_engine_config(invalid)
                    with self.assertRaisesRegex(
                        ValueError,
                        f"{model_type} requires --moe_strategy mega_moe or mega_moe_se, "
                        f"got {invalid!r}",
                    ):
                        ModelFactory.update_engine_config_from_model_config(
                            engine_config, config
                        )
            for valid in ("mega_moe", "mega_moe_se"):
                with self.subTest(model_type=model_type, moe_strategy=valid):
                    engine_config = make_engine_config(valid)
                    ModelFactory.update_engine_config_from_model_config(
                        engine_config, config
                    )
                    self.assertEqual(engine_config.moe_config.moe_strategy, valid)

        non_k3_config = SimpleNamespace(
            num_layers=2,
            max_seq_len=128,
            model_name="Qwen2",
            model_type="qwen_2",
            attn_config=SimpleNamespace(tokens_per_block=16, is_causal=True),
        )
        non_k3_engine = make_engine_config("auto")
        ModelFactory.update_engine_config_from_model_config(
            non_k3_engine, non_k3_config
        )
        self.assertEqual(non_k3_engine.moe_config.moe_strategy, "auto")

    def test_factory_and_architecture_registration_select_native_draft(self):
        self.assertEqual(
            get_lazy_model_module_path("kimi_k31"),
            "rtp_llm.models.kimi_k3.kimi_k31",
        )
        self.assertEqual(
            get_lazy_model_module_path("kimi_k31_mtp"),
            "rtp_llm.models.kimi_k3.kimi_k31",
        )
        target_class = ModelFactory.get_model_cls("kimi_k31")
        draft_class = ModelFactory.get_model_cls("kimi_k31_mtp")
        from rtp_llm.models.kimi_k3.kimi_k3 import KimiK3Mtp
        from rtp_llm.models.kimi_k3.kimi_k3_weight import KimiK3MtpWeight
        from rtp_llm.models.kimi_k3.kimi_k31 import KimiK31, KimiK31Mtp
        from rtp_llm.models.kimi_k3.kimi_k31_weight import (
            KimiK31MtpWeight,
            KimiK31Weight,
        )

        self.assertIs(target_class, KimiK31)
        self.assertIs(draft_class, KimiK31Mtp)
        self.assertIn(KimiK3Mtp, draft_class.__bases__)
        self.assertIs(ModelFactory.get_weight_cls("kimi_k31"), KimiK31Weight)
        self.assertIs(ModelFactory.get_weight_cls("kimi_k31_mtp"), KimiK31MtpWeight)
        self.assertIn(KimiK3MtpWeight, KimiK31MtpWeight.__bases__)
        self.assertEqual(
            _hf_architecture_2_ft["KimiK31ForConditionalGeneration"], "kimi_k31"
        )
        self.assertEqual(_hf_architecture_2_ft["KimiK31MTPModel"], "kimi_k31_mtp")
        self.assertIs(
            get_multimodal_mixin_cls("kimi_k31"),
            get_multimodal_mixin_cls("kimi_k3"),
        )

    def test_fp8_cache_retains_bf16_sfa_and_independent_indexer_descriptor(self):
        for fp8_cache in (False, True):
            with self.subTest(fp8_cache=fp8_cache):
                config = self.build_config(fp8_cache=fp8_cache)
                self.assertEqual(config.data_type, DataType.TYPE_BF16)
                self.assertFalse(config.mla_fp8_compute)
                self.assertEqual(
                    config.attn_config.kv_cache_dtype,
                    KvCacheDataType.FP8 if fp8_cache else KvCacheDataType.BASE,
                )
                self.assertIsNotNone(config.indexer_projection_quant_config)
                self.assertTrue(config.use_page_rr_kv_cache)
                linear = config.kv_cache_spec_descs[0]
                self.assertEqual([desc.tag for desc in linear], ["linear"])
                self.assertEqual(
                    linear[0].tp_transfer_mode, TpCacheTransferMode.LINEAR_QKV
                )
                self.assertEqual(linear[0].dtype, DataType.TYPE_BF16)
                groups = {desc.tag: desc for desc in config.kv_cache_spec_descs[1]}
                self.assertEqual(set(groups), {"full", "indexer_kv"})
                self.assertEqual(groups["full"].cache_type, KVCacheSpecType.MLA)
                self.assertEqual(
                    groups["full"].tp_transfer_mode, TpCacheTransferMode.LEGACY
                )
                self.assertEqual(
                    groups["indexer_kv"].cache_type, KVCacheSpecType.OPAQUE_KV
                )
                self.assertEqual(groups["indexer_kv"].entry_dtype, DataType.TYPE_UINT8)
                self.assertEqual(groups["indexer_kv"].entry_elems, 132)
                self.assertEqual(
                    groups["full"].dtype,
                    DataType.TYPE_FP8_E4M3 if fp8_cache else DataType.TYPE_BF16,
                )

    def test_nvfp4_quantization_selects_only_target_projections(self):
        for name in ("KIMI_K31_NVFP4", "kimi_k31_nvfp4"):
            for fp8_cache in (False, True):
                with self.subTest(name=name, fp8_cache=fp8_cache):
                    config = self.build_config(quantization=name, fp8_cache=fp8_cache)
                    quant = config.attention_projection_quant_config
                    self.assertIsInstance(quant, ModelOptFp4Config)
                    self.assertEqual(quant.activation_scheme, "dynamic")
                    self.assertEqual(quant.supported_model_types, ("kimi_k31",))
                    self.assertEqual(
                        set(config.k31_nvfp4_modules),
                        {
                            "kda.input",
                            "kda.forget",
                            "dsa.input",
                            "dsa.query",
                        },
                    )
                    self.assertIsNone(config.quant_config)
                    self.assertFalse(config.quant_algo.isQuant())
                    self.assertEqual(config.expert_weight_dtype, "mxfp4")
                    self.assertEqual(config.data_type, DataType.TYPE_BF16)
                    self.assertFalse(config.mla_fp8_compute)
                    self.assertIsInstance(
                        config.indexer_projection_quant_config, Fp8BlockWiseQuantConfig
                    )
                    self.assertEqual(
                        config.attn_config.kv_cache_dtype,
                        KvCacheDataType.FP8 if fp8_cache else KvCacheDataType.BASE,
                    )
                    with self.assertRaises(AttributeError):
                        _ = config.kda_nvfp4
                    with self.assertRaises(AttributeError):
                        _ = config.dsa_nvfp4

    def test_bf16_and_fp8_projection_modes_remain_available(self):
        for name in ("", "FP8_PER_BLOCK"):
            with self.subTest(name=name):
                config = self.build_config(quantization=name)
                self.assertEqual(config.k31_nvfp4_modules, ())
                self.assertEqual(
                    config.attention_projection_quant_config is not None, bool(name)
                )

    def test_nvfp4_weight_policy_keeps_outputs_fp8(self):
        from rtp_llm.models.kimi_k3.kimi_k31_weight import KimiK31Weight
        from rtp_llm.models.kimi_k3.nvfp4_weight import ATTENTION_PROJECTION_MODULES

        manifest = object.__new__(KimiK31Weight)
        manifest.model_config = self.build_config(quantization="KIMI_K31_NVFP4")
        for name, module in ATTENTION_PROJECTION_MODULES.items():
            with self.subTest(module=module):
                quant = manifest._attention_fp8_quant_config(SimpleNamespace(name=name))
                if module in ("kda.output", "dsa.output"):
                    self.assertIsInstance(quant, Fp8BlockWiseQuantConfig)
                else:
                    self.assertIsNone(quant)

    def test_retired_nvfp4_environment_is_ignored(self):
        with patch.dict(os.environ, KDA_NVFP4="invalid", DSA_NVFP4="invalid"):
            self.assertEqual(self.build_config().k31_nvfp4_modules, ())
            self.assertEqual(
                len(self.build_config(quantization="KIMI_K31_NVFP4").k31_nvfp4_modules),
                4,
            )

    def test_retired_nvfp4_json_options_are_rejected(self):
        for name in ("kda_nvfp4", "dsa_nvfp4"):
            for invalid in (False, True, 1, "1", None):
                with self.subTest(name=name, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, "KIMI_K31_NVFP4"):
                        self.build_config(override={name: invalid})

    def test_k31_nvfp4_does_not_enable_k3_or_native_draft_quantization(self):
        for model_type, name in (
            ("kimi_k3", "KIMI_K31_NVFP4"),
            ("kimi_k31_mtp", "KIMI_K31_NVFP4"),
            ("kimi_k31", "MODELOPT_FP4"),
        ):
            with self.subTest(model=model_type, quantization=name), self.assertRaises(
                ValueError
            ):
                self.build_config(model_type, quantization=name)

    def test_nvfp4_keeps_preset_private(self):
        config = self.build_config(quantization="KIMI_K31_NVFP4")
        self.assertIsNot(
            config.attention_projection_quant_config,
            init_quant_config("KIMI_K31_NVFP4"),
        )
        self.assertEqual(init_quant_config("MODELOPT_FP4").activation_scheme, "static")

    def test_load_preserves_tp_layout_for_configured_prefill_cp(self):
        for model_type in ("kimi_k31", "kimi_k31_mtp"):
            model = object.__new__(ModelFactory.get_model_cls(model_type))
            parallelism = ParallelismConfig()
            model.parallelism_config = parallelism
            parallelism.role_type = RoleType.PREFILL
            parallelism.tp_size = 8
            cp = parallelism.prefill_cp_config

            cp.prefill_cp_size = 4
            cp.kv_cache_sharded = True

            def check_layout(**_):
                self.assertEqual(cp.preserve_tp_layout, cp.is_enabled())
                self.assertEqual(parallelism.get_attn_tp_size(), 8)

            for method in (
                CPRotateMethod.DISABLED,
                CPRotateMethod.ALL_GATHER,
                CPRotateMethod.ALL_GATHER_WITH_OVERLAP,
                CPRotateMethod.ALLTOALL,
            ):
                with self.subTest(model_type=model_type, method=method):
                    cp.method = method
                    cp.preserve_tp_layout = False
                    with patch.object(
                        BaseModel, "load", side_effect=check_layout
                    ) as load:
                        model.load(skip_python_model=True)
                    load.assert_called_once_with(skip_python_model=True)
                    self.assertEqual(cp.method, method)
                    self.assertEqual(cp.prefill_cp_size, 4)

    def test_draft_weight_replicates_only_io_projections_under_prefill_cp(self):
        from rtp_llm.models.kimi_k3.kimi_k3_weight import _MlaReplicatedWeight
        from rtp_llm.utils.model_weight import W

        draft_class = ModelFactory.get_model_cls("kimi_k31_mtp")
        with self.assertRaises(AttributeError):
            _ = draft_class.speculative_parallelism_config
        draft_config = self.build_config("kimi_k31_mtp")

        for role, method, expect_io_rep in (
            (RoleType.PREFILL, CPRotateMethod.ALL_GATHER, True),
            (RoleType.PREFILL, CPRotateMethod.DISABLED, False),
            (RoleType.DECODE, CPRotateMethod.DISABLED, False),
        ):
            with self.subTest(role=role, method=method):
                parallel = ParallelismConfig()
                parallel.role_type = role
                parallel.tp_size = parallel.world_size = parallel.local_world_size = 8
                parallel.tp_rank = 3
                parallel.prefill_cp_config.method = method
                parallel.prefill_cp_config.kv_cache_sharded = True
                parallel.prefill_cp_config.preserve_tp_layout = (
                    role == RoleType.PREFILL and method != CPRotateMethod.DISABLED
                )
                from rtp_llm.ops import HWKernelConfig, KVCacheConfig

                weight_info = draft_class.get_weight_cls()(
                    model_config=draft_config,
                    parallelism_config=parallel,
                    hw_kernel_config=HWKernelConfig(),
                    kv_cache_config=KVCacheConfig(),
                )
                self.assertEqual(weight_info._mla_projection_parallelism(), (8, 3))
                self.assertEqual(
                    weight_info._mla_io_projection_parallelism(),
                    (1, 0) if expect_io_rep else (8, 3),
                )
                info = weight_info.get_weight_info()
                by_name = {w.name: w for w in info.layer_weights[0]}
                self.assertEqual(
                    type(by_name[W.attn_o_w]) is _MlaReplicatedWeight,
                    expect_io_rep,
                )
                self.assertEqual(
                    type(by_name[W.mla_q_b_w]) is _MlaReplicatedWeight,
                    role == RoleType.DECODE,
                )
                kv_sub = by_name[W.mla_kv_b_w].sub_weights
                self.assertIsNot(type(kv_sub[W.mla_kv_b_w]), _MlaReplicatedWeight)
                self.assertEqual(
                    by_name[W.mla_fusedqkrope_w].process_fun.keywords["tp_size"],
                    1 if expect_io_rep else 8,
                )

    def test_native_draft_keeps_independent_embedding_and_head(self):
        target_class = ModelFactory.get_model_cls("kimi_k31")
        draft_class = ModelFactory.get_model_cls("kimi_k31_mtp")
        target = object.__new__(target_class)
        target.model_config = self.build_config()
        draft_config = self.build_config("kimi_k31_mtp")
        self.assertTrue(draft_config.is_mtp)
        self.assertFalse(draft_config.attn_config.is_sparse)
        self.assertTrue(draft_config.use_page_rr_kv_cache)
        self.assertEqual(
            draft_class.speculative_weight_alias_names(target, draft_config), ()
        )
        self.assertIsNone(draft_config.k3_runtime_config.dsa)


if __name__ == "__main__":
    unittest.main()
