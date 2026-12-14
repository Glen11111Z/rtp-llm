"""Hy4-flash (hy_v4_flash) and DFLY draft model descriptors + registration."""

import json
import logging
import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.models.hy4flash.kv_cache import (
    configure_hy4_kv_cache,
    hy4_cfg_compressed_indexer,
    hy4_opt,
)
from rtp_llm.models.hy4flash.weight import Hy4FlashDflyWeight, Hy4FlashWeight
from rtp_llm.utils.model_weight import W

SCORING_FUNC_SIGMOID = 1


class Hy4Flash(DeepSeekV2):
    """Tencent Hy4-flash (hy_v4_flash) entry point (target model)."""

    _is_hy4_target: bool = True

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        configure_hy4_kv_cache(model_config, kv_cache_config)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        with open(os.path.join(ckpt_path, "config.json")) as reader:
            raw = json.load(reader)
        text = {**raw, **(hy4_opt(raw, "text_config") or {})}
        text.pop("text_config", None)
        text.pop("vision_config", None)
        text["checkpoint_path"] = ckpt_path

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        if not config.model_type:
            config.model_type = str(hy4_opt(text, "model_type", "") or "hy_v4_flash")
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        Hy4Flash._from_hf(config, ckpt_path, config_json=text)

        config.hy4_config = text
        vis_cfg = hy4_opt(raw, "vision_config")
        config.mm_model_config.is_multimodal = bool(vis_cfg)
        config.mm_model_config.mm_position_ids_style = 2
        config.mm_model_config.mm_sep_tokens = [
            [int(hy4_opt(text, "image_token_id", 120120))],
            [int(hy4_opt(text, "video_token_id", 120124))],
        ]
        config.mm_related_params.config["hy4_config"] = {
            "text_config": text,
            "vision_config": vis_cfg if vis_cfg is not None else {},
            "dfly": {
                k: v
                for k, v in raw.items()
                if k.startswith("dfly") or k == "speculative_config"
            },
        }
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str, config_json=None):
        config_path = os.path.join(ckpt_path, "config.json")
        if config_json is None:
            if not os.path.exists(config_path):
                return
            with open(config_path) as reader:
                config_json = json.load(reader)

        def _c(key: str, default=None):
            return hy4_opt(config_json, key, default)

        config.num_layers = int(config_json["num_hidden_layers"])
        config.hidden_size = int(config_json["hidden_size"])
        config.vocab_size = int(config_json["vocab_size"])
        config.layernorm_eps = float(_c("rms_norm_eps", 1e-5))
        config.tie_word_embeddings = bool(_c("tie_word_embeddings", False))
        config.max_seq_len = int(_c("max_position_embeddings", 1048576))
        attn = config.attn_config
        attn.head_num = int(config_json["num_attention_heads"])
        attn.kv_head_num = int(_c("num_key_value_heads", attn.head_num))
        qk_nope, qk_rope = int(config_json["qk_nope_head_dim"]), int(
            config_json["qk_rope_head_dim"]
        )
        attn.size_per_head = qk_nope + qk_rope
        attn.nope_head_dim, attn.rope_head_dim = qk_nope, qk_rope
        attn.v_head_dim = int(config_json["v_head_dim"])
        attn.use_mla = True
        attn.q_lora_rank = int(config_json["q_lora_rank"])
        attn.kv_lora_rank = int(config_json["kv_lora_rank"])
        attn.sliding_window = int(_c("sliding_window", 0))
        attn.v41_kv_source_layer_ids = [
            int(x) - 1
            for x in (_c("engram_layer_ids") or [])
            if 0 < int(x) <= config.num_layers
        ]
        rp = _c("rope_parameters") or {}
        indexed_rope = (
            hy4_opt(rp, "deepseek_sparse_attention")
            or hy4_opt(rp, "indexed_attention")
            or rp
        )
        attn.rope_config.base = int(hy4_opt(indexed_rope, "rope_theta", 10000000))
        attn.rope_config.dim = qk_rope
        attn.rope_config.offset = qk_nope
        attn.rope_config.style = 1
        attn.rope_config.index_factor = 3
        attn.is_sparse = True
        use_compressed = hy4_cfg_compressed_indexer(config_json)
        if use_compressed:
            attn.indexer_head_dim = int(_c("compressed_indexer_head_dim", 128))
            attn.indexer_head_num = int(
                _c("compressed_indexer_num_attention_heads", 16)
            )
            attn.indexer_topk = int(_c("compressed_indexer_group_topk", 512)) * int(
                _c("compressed_indexer_compress_ratio", 4)
            )
        else:
            attn.indexer_head_dim = int(_c("index_head_dim", 128))
            attn.indexer_head_num = int(_c("index_n_heads", 32))
            attn.indexer_topk = int(_c("index_topk", 2048))
        if not _c("moe_router_use_sigmoid", True):
            raise ValueError("hy_v4_flash: only sigmoid routing is supported")
        config.scoring_func = SCORING_FUNC_SIGMOID
        config.routed_scaling_factor = float(config_json["routed_scaling_factor"])
        config.moe_k = int(config_json["num_experts_per_tok"])
        config.expert_num = int(config_json["n_routed_experts"])
        config.moe_n_group = config.moe_topk_group = 0
        config.has_moe_norm = bool(_c("norm_topk_prob", True))
        n_shared = int(_c("n_shared_experts", 1))
        config.moe_style = 2 if n_shared > 0 else 1
        config.n_shared_experts = n_shared
        moe_inter = int(config_json["moe_intermediate_size"])
        config.inter_size = n_shared * moe_inter
        config.moe_inter_size = moe_inter
        mlp_types = _c("mlp_layer_types") or ["dense"] + ["sparse"] * (
            config.num_layers - 1
        )
        config.moe_layer_index = [
            i for i, kind in enumerate(mlp_types) if kind == "sparse"
        ]
        config.hc_mult = int(_c("hc_mult", 4))
        config.hc_sinkhorn_iters = 0
        config.hc_eps = float(_c("hc_eps", 1e-6))
        config.swiglu_limit = float(_c("swiglu_limit", 10.0))
        config.num_hash_layers = 0
        config.enable_fp32_lm_head = False
        config.special_tokens.bos_token_id = int(_c("bos_token_id", 0))
        config.special_tokens.eos_token_id = int(_c("eos_token_id", 1))
        config.special_tokens.pad_token_id = int(_c("pad_token_id", -1))
        config.config_dtype = _c("dtype") or _c("torch_dtype", "bfloat16")
        logging.info(
            "Hy4-flash config loaded: layers=%d hidden=%d heads=%d q_lora=%d "
            "kv_lora=%d window=%d indexer_topk=%d experts=%d topk=%d shared=%d",
            config.num_layers,
            config.hidden_size,
            attn.head_num,
            attn.q_lora_rank,
            attn.kv_lora_rank,
            attn.sliding_window,
            attn.indexer_topk,
            config.expert_num,
            config.moe_k,
            config.n_shared_experts,
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel

        self.py_model = Hy4FlashModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            moe_config=self.moe_config,
            repeat_layer_weights=self.repeat_layer_weights,
        )

    @staticmethod
    def get_weight_cls():
        return Hy4FlashWeight


class Hy4FlashDfly(Hy4Flash):
    """DFLY speculative draft entry (``model.dfly_layers.*``)."""

    _is_hy4_target: bool = False

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        text = dict(config.hy4_config or {})
        dfly = {k: v for k, v in text.items() if k.startswith("dfly_")}
        required = (
            "dfly_num_hidden_layers",
            "dfly_target_kv_layers",
            "dfly_target_index_layer",
            "dfly_target_index_topk",
            "dfly_mask_token_id",
            "dfly_mtp_fusion",
            "dfly_enable_hidden_correction",
        )
        missing = [k for k in required if k not in dfly]
        if missing:
            raise ValueError(
                f"HY4_DFLY_CONFIG: checkpoint config at {ckpt_path} misses the "
                f"dfly keys {missing}"
            )
        num_draft_layers = int(dfly["dfly_num_hidden_layers"])
        target_layers = int(text["num_hidden_layers"])
        if num_draft_layers < 1:
            raise ValueError(
                f"HY4_DFLY_CONFIG: dfly_num_hidden_layers={num_draft_layers} must be >= 1"
            )
        for key in ("dfly_target_kv_layers", "dfly_target_index_layer"):
            layers = [int(x) for x in dfly[key]]
            if len(layers) != num_draft_layers:
                raise ValueError(
                    f"HY4_DFLY_TARGET_LAYERS: {key} has {len(layers)} entries, "
                    f"expected dfly_num_hidden_layers={num_draft_layers}"
                )
            bad = [x for x in layers if not 0 <= x < target_layers]
            if bad:
                raise ValueError(
                    f"HY4_DFLY_TARGET_LAYERS: {key} entries {bad} "
                    f"outside the target layer range [0, {target_layers})"
                )
        if str(dfly["dfly_mtp_fusion"]) != "slot0":
            raise ValueError(
                f"HY4_DFLY_FUSION_MODE: only 'slot0' is supported, got {dfly['dfly_mtp_fusion']!r}"
            )
        config.num_layers = num_draft_layers
        config.model_type = "hy_v4_flash_dfly"
        config.moe_layer_index = []
        config.is_mtp = True
        raw_bs = hy4_opt(dfly, "dfly_block_size")
        if (
            raw_bs is not None
            and int(raw_bs) > 1
            and int(config.gen_num_per_cycle or 0) <= 0
        ):
            config.gen_num_per_cycle = int(raw_bs) - 1
        config.dspark_noise_token_id = int(dfly["dfly_mask_token_id"])
        config.dspark_sample_from_anchor = False
        config.dspark_markov_rank = 1
        config.dspark_target_layer_ids = list(range(num_draft_layers))
        draft_text = dict(text)
        draft_text["layer_types"] = ["indexed_attention"] * num_draft_layers
        draft_text["indexer_types"] = ["full"] * num_draft_layers
        config.hy4_config = draft_text
        logging.info(
            "Hy4-flash DFLY draft config loaded: layers=%d target_kv=%s "
            "target_index=%s mask_token=%d fusion=%s",
            num_draft_layers,
            list(dfly["dfly_target_kv_layers"]),
            list(dfly["dfly_target_index_layer"]),
            int(dfly["dfly_mask_token_id"]),
            dfly["dfly_mtp_fusion"],
        )
        return config

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        self.py_model = Hy4FlashDflyModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

    @staticmethod
    def get_weight_cls():
        return Hy4FlashDflyWeight

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        try:
            is_target = bool(target_model._is_hy4_target)
        except AttributeError:
            is_target = False
        if not is_target:
            raise TypeError(
                f"Hy4-flash DFLY requires a hy_v4_flash target owner, got {type(target_model).__name__}"
            )
        tc, dc = target_model.model_config, draft_model_config
        mismatches = [
            name
            for name, lhs, rhs in (
                ("vocab_size", tc.vocab_size, dc.vocab_size),
                ("hidden_size", tc.hidden_size, dc.hidden_size),
                ("data_type", tc.data_type, dc.data_type),
                ("enable_fp32_lm_head", tc.enable_fp32_lm_head, dc.enable_fp32_lm_head),
            )
            if lhs != rhs
        ]
        if mismatches:
            raise ValueError(
                "Hy4-flash DFLY cannot alias incompatible target weights: "
                + ", ".join(mismatches)
            )
        return (W.embedding, W.lm_head)


register_model("hy_v4_flash", Hy4Flash, ["HYV4FlashForConditionalGeneration"])
register_model("hy_v4_flash_dfly", Hy4FlashDfly, ["HYV4DFlyForCausalLM"])
register_model("hy_v4", Hy4Flash, ["HYV4ForCausalLM"])
register_model("hy_v4_vl", Hy4Flash, ["HYV4VLForConditionalGeneration"])
register_model("hy_v4_dfly", Hy4FlashDfly, ["HYV4ForCausalLMDFly"])
