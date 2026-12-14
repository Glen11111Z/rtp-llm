"""ERNIE-5.5-Flash model descriptors (config parsing + registration).

Reference: NVIDIA Megatron-Bridge ``src/megatron/bridge/models/ernie/`` @
1223d8e2.  Layer ``i`` is an H layer (heavily compressed attention) when
``compress_ratios[i] == 128`` and a D layer (latent MQA with DSA top-k, window
and sink) when it is ``-2``; the trailing ``num_nextn_predict_layers`` entries
describe the ECHO MTP depth whose checkpoint entry
(``model.layers.<num_hidden_layers>``) is a materialized copy of the last
decoder layer plus MTP-only projections (identical to layer 42 except for
``e_score_correction_bias``).  The checkpoint is FP8 e4m3 block-wise (128x128,
``weight_scale_inv``) for attention/MLP/MoE tensors and BF16 elsewhere.
"""

import json
import logging
import os
import struct
from typing import List

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.loader import ModelLoader, get_model_loader
from rtp_llm.model_loader.model_weight_info import ModelDeployWeightInfo
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.models.ernie55.weight import (
    Ernie55DSparkWeight,
    Ernie55MtpWeight,
    Ernie55Weight,
)
from rtp_llm.utils.ckpt_file_info import CkptFileInfo
from rtp_llm.utils.database import CkptDatabase

_ERNIE55_OWNER_SENTINEL = object()
_NVFP4_QM = ("modelopt", "modelopt_fp4", "modelopt_nvfp4")
_KV_QUANT_MAP = {
    "nvfp4": "nvfp4",
    "fp4": "nvfp4",
    "modelopt_nvfp4": "nvfp4",
    "fp8": "fp8",
    "bf16": "bf16",
    "base": "bf16",
    "none": "bf16",
}
# ERNIE-only boolean config keys that default to False.
_ERNIE_FALSE_FLAGS = (
    "mqa_split_kv_b_proj",
    "use_gated_attn",
    "gated_attn_use_q_lora",
    "use_vha_attention",
    "use_attn_merger",
    "add_full_attention_sink_bias",
    "rope_interleave",
    "latent_moe_use_norm",
    "moe_split_feature_routing",
    "routed_scaling_factor_learnable",
    "mtp_shared_last_layer",
    "use_dense_mtp",
)
_HYBRID_MLA_INT_KEYS = (
    "hybrid_mla_num_attention_heads",
    "hybrid_mla_q_lora_rank",
    "hybrid_mla_kv_lora_rank",
    "hybrid_mla_qk_nope_head_dim",
    "hybrid_mla_qk_rope_head_dim",
    "hybrid_mla_v_head_dim",
)


def _read_safetensors_keys(path: str) -> List[str]:
    with open(path, "rb") as reader:
        header_len = struct.unpack("<Q", reader.read(8))[0]
        header = json.loads(reader.read(header_len).decode("utf-8"))
    return [key for key in header.keys() if key != "__metadata__"]


def _detect_dspark_num_layers(ckpt_path: str, target_layer_ids: List[int]) -> int:
    keys: List[str] = []
    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    if ckpt_path and os.path.isfile(index_path):
        with open(index_path) as reader:
            index_json = json.loads(reader.read())
        keys = list(index_json["weight_map"]) if "weight_map" in index_json else []
    elif ckpt_path and os.path.isdir(ckpt_path):
        for fname in sorted(os.listdir(ckpt_path)):
            if fname.endswith(".safetensors"):
                keys.extend(_read_safetensors_keys(os.path.join(ckpt_path, fname)))
    layer_indices: set[int] = set()
    for key in keys:
        parts = key.split(".")
        if key.startswith("model.mtp.") and len(parts) > 3 and parts[2].isdigit():
            layer_indices.add(int(parts[2]))
    if layer_indices:
        return max(layer_indices) + 1
    if target_layer_ids:
        return len(target_layer_ids)
    raise ValueError("Cannot determine ERNIE-5.5 DSpARK draft layer count")


class Ernie55(DeepSeekV2):
    """ERNIE-5.5-Flash entry point (target model)."""

    _ernie55_target_owner_tag = _ERNIE55_OWNER_SENTINEL

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.max_seq_len = 1048576
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        # Dense MLP / experts use SiTU-GLU inside the ernie55 python modules;
        # "SiGLU" is the nearest framework-level activation.
        config.activation_type = "SiGLU"
        Ernie55._from_hf(config, ckpt_path)
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str, config_json=None):
        if config_json is None:
            with open(os.path.join(ckpt_path, "config.json")) as reader:
                config_json = json.loads(reader.read())

        def _opt(key, default=None):
            return config_json[key] if key in config_json else default

        config.num_layers = config_json["num_hidden_layers"]
        config.hidden_size = config_json["hidden_size"]
        config.vocab_size = config_json["vocab_size"]
        config.layernorm_eps = _opt("rms_norm_eps", 1e-06)
        config.tie_word_embeddings = _opt("tie_word_embeddings", False)

        # H-layer attention geometry (the global attn_config fields).
        attn = config.attn_config
        head_dim = config_json["head_dim"]
        rope_dim = config_json["qk_rope_head_dim"]
        attn.head_num = config_json["num_attention_heads"]
        attn.kv_head_num = _opt("num_key_value_heads", 1)
        attn.size_per_head = head_dim
        attn.nope_head_dim = head_dim - rope_dim
        attn.rope_head_dim = rope_dim
        attn.v_head_dim = head_dim
        attn.use_mla = False  # H layers are compressed MQA
        attn.q_lora_rank = int(_opt("q_lora_rank", 0))
        attn.kv_lora_rank = 0  # H-layer kv latent is a plain 512 proj
        attn.o_groups = int(config_json["o_groups"])
        attn.o_lora_rank = int(config_json["o_lora_rank"])
        attn.sliding_window = int(_opt("sliding_window", 0))

        rope = attn.rope_config
        rope.base = int(_opt("rope_theta", 10000))
        rope.dim = rope_dim
        rope.offset = head_dim - rope_dim  # tail RoPE
        rope.style = 0  # interleaved (V4-compatible)
        attn.compress_rope_theta = float(_opt("compress_rope_theta", 160000))
        rope_scaling = _opt("rope_scaling")
        if rope_scaling is not None:
            rope.scale = rope_scaling["factor"]
            rope.factor1 = float(
                rope_scaling["beta_slow"] if "beta_slow" in rope_scaling else 1
            )
            rope.factor2 = float(
                rope_scaling["beta_fast"] if "beta_fast" in rope_scaling else 32
            )
            rope.max_pos = rope_scaling["original_max_position_embeddings"]

        compress_ratios = list(config_json["compress_ratios"])
        if len(compress_ratios) < config.num_layers:
            raise ValueError(
                f"ERNIE-5.5 compress_ratios has {len(compress_ratios)} entries "
                f"but the model has {config.num_layers} layers"
            )
        main_ratios = compress_ratios[: config.num_layers]
        for ratio in main_ratios:
            if int(ratio) not in (128, -2):
                raise ValueError(
                    f"ERNIE-5.5 only supports H (128) and D (-2) layers, got {ratio}"
                )
        attn.layer_compress_ratios = [int(r) for r in main_ratios]

        # DSA indexer (D layers).
        attn.is_sparse = True
        attn.indexer_head_dim = int(config_json["index_head_dim"])
        attn.indexer_head_num = int(config_json["index_n_heads"])
        attn.indexer_topk = int(config_json["index_topk"])

        scoring_func = _opt("scoring_func", "sigmoid")
        if scoring_func != "sigmoid":
            raise ValueError(
                f"ERNIE-5.5 split-feature router requires sigmoid, got {scoring_func}"
            )
        config.scoring_func = 1  # SCORING_FUNC_SIGMOID
        config.routed_scaling_factor = float(config_json["routed_scaling_factor"])
        config.moe_k = config_json["num_experts_per_tok"]
        config.expert_num = config_json["n_routed_experts"]
        moe_intermediate_size = config_json["moe_intermediate_size"]
        config.moe_n_group = 0
        config.moe_topk_group = 0
        config.has_moe_norm = _opt("norm_topk_prob", False)
        n_shared_experts = int(_opt("n_shared_experts", 0) or 0)
        config.moe_style = 2 if n_shared_experts > 0 else 1
        config.n_shared_experts = n_shared_experts
        config.inter_size = n_shared_experts * moe_intermediate_size
        config.moe_inter_size = int(moe_intermediate_size)
        first_k_dense = int(_opt("first_k_dense_replace", 0) or 0)
        config.moe_layer_index = list(range(first_k_dense, config.num_layers))

        config.hc_mult = int(_opt("hc_mult", 1))
        config.hc_sinkhorn_iters = int(_opt("hc_sinkhorn_iters", 0))
        config.hc_eps = float(_opt("hc_eps", 1e-6))

        # ERNIE-only fields (consumed by the ernie55 python modules).
        num_nextn = int(_opt("num_nextn_predict_layers", 0) or 0)
        ernie = {
            "hidden_act": _opt("hidden_act", "silu"),
            "activation_situ_beta": float(_opt("activation_situ_beta", 4.0)),
            "activation_situ_linear_beta": _opt("activation_situ_linear_beta", None),
            "intermediate_size": int(config_json["intermediate_size"]),
            "first_k_dense_replace": first_k_dense,
            "hybrid_mla_attention": _opt("hybrid_mla_attention", "mha"),
            "hybrid_mla_num_key_value_heads": int(
                _opt("hybrid_mla_num_key_value_heads", 1)
            ),
            "mqa_latent_rope_adjacent_pairing": bool(_opt("rope_interleave", False)),
            "gated_attn_act": _opt("gated_attn_act", "sigmoid"),
            "vha_rank": 16,
            "use_qk_norm": bool(_opt("use_qk_norm", True)),
            "qk_norm_type": _opt("qk_norm_type", "per_head"),
            "csa_dense_mode": bool(_opt("csa_dense_mode", True)),
            "sigmoid_gate_fusion": False,
            "moe_latent_size": int(_opt("moe_latent_size", 0) or 0),
            "moe_token_dispatcher_type": _opt("moe_token_dispatcher_type", "deepep"),
            "num_nextn_predict_layers": num_nextn,
            "mtp_compress_ratios": [
                int(r) for r in compress_ratios[config.num_layers :][:num_nextn]
            ],
        }
        for key in _HYBRID_MLA_INT_KEYS:
            ernie[key] = int(config_json[key])
        for key in _ERNIE_FALSE_FLAGS:
            ernie[key] = bool(_opt(key, False))

        quant_cfg = _opt("quantization_config") or {}

        def _quant(key):
            return quant_cfg[key] if key in quant_cfg else None

        qm = str("" if "quant_method" not in quant_cfg else quant_cfg["quant_method"])
        qm = qm.strip().lower()
        if qm not in ("", "fp8", *_NVFP4_QM):
            raise ValueError(f"Unsupported ERNIE-5.5 quant_method: {qm!r}")
        if _quant("weight_block_size") is not None:
            bs = [int(v) for v in quant_cfg["weight_block_size"]]
            if bs != [128, 128]:
                raise ValueError(f"Unsupported ERNIE-5.5 weight_block_size: {bs!r}")
        ed = str(_quant("expert_dtype") or "").strip().lower()
        if ed not in ("", "fp8", "mxfp4", "nvfp4", *_NVFP4_QM[1:]):
            raise ValueError(f"Unsupported ERNIE-5.5 expert_dtype: {ed!r}")
        is_nvfp4 = qm in _NVFP4_QM or ed in ("nvfp4", *_NVFP4_QM[1:])
        norm_ed = "mxfp4" if ed == "mxfp4" else ("nvfp4" if is_nvfp4 else "")
        if norm_ed:
            config.expert_weight_dtype = norm_ed
        raw_kv = str(
            _quant("kv_cache_quant_method") or _quant("kv_cache_quant_algo") or ""
        )
        raw_kv = raw_kv.strip().lower()

        flashindexer_path = (
            os.path.join(ckpt_path, "flashindexer", "flashindexer.safetensors")
            if ckpt_path
            else ""
        )
        default_flashindexer = bool(
            flashindexer_path and os.path.isfile(flashindexer_path)
        )
        ernie["expert_weight_dtype"] = norm_ed
        ernie["kv_cache_quant_method"] = (
            _KV_QUANT_MAP[raw_kv]
            if raw_kv in _KV_QUANT_MAP
            else ("nvfp4" if is_nvfp4 else "")
        )
        ernie["has_compressor"] = bool(_opt("has_compressor", True))
        ernie["has_flashindexer"] = bool(
            _opt("enable_flashindexer", default_flashindexer)
        )
        ernie["flashindexer_topk_heads"] = int(_opt("flashindexer_topk_heads", 8) or 8)
        ernie["use_plain_rope"] = bool(_opt("use_plain_rope", False))
        ernie["dspark_enable_confidence_head"] = bool(
            _opt("dspark_enable_confidence_head", False)
        )

        if _opt("dspark_noise_token_id") is not None:
            config.dspark_noise_token_id = int(config_json["dspark_noise_token_id"])
        target_layer_ids = _opt("dspark_target_layer_ids")
        if target_layer_ids is not None:
            config.dspark_target_layer_ids = [int(i) for i in target_layer_ids]
        if _opt("dspark_markov_rank") is not None:
            config.dspark_markov_rank = int(config_json["dspark_markov_rank"])
        if _opt("dspark_block_size") is not None:
            block_size_dspark = int(config_json["dspark_block_size"])
            if block_size_dspark <= 0:
                raise ValueError(
                    f"dspark_block_size must be positive, got {block_size_dspark}"
                )
            ernie["dspark_block_size"] = block_size_dspark
        config.dspark_sample_from_anchor = bool(_opt("dspark_sample_from_anchor", True))

        config.ernie55_config = ernie

        config.special_tokens.bos_token_id = int(_opt("bos_token_id", 1))
        eos = _opt("eos_token_id", 2)
        if type(eos) is list:
            if not eos:
                raise ValueError("ERNIE-5.5 eos_token_id list must not be empty")
            config.special_tokens.eos_token_id = int(eos[0])
            extra_eos = [int(t) for t in eos[1:]]
            ernie["extra_eos_token_ids"] = extra_eos
            if extra_eos:
                stop_list = [
                    list(entry)
                    for entry in (config.special_tokens.stop_words_id_list or [])
                ]
                for stop_tok in extra_eos:
                    if [stop_tok] not in stop_list:
                        stop_list.append([stop_tok])
                config.special_tokens.stop_words_id_list = stop_list
        else:
            config.special_tokens.eos_token_id = int(eos)
        config.special_tokens.pad_token_id = int(_opt("pad_token_id", 0))
        config.config_dtype = _opt("torch_dtype", None)
        config.max_seq_len = int(_opt("max_position_embeddings", 1048576))
        # lm_head ships BF16 in the released checkpoint; keep it that way.
        config.enable_fp32_lm_head = False

        logging.info(
            "ERNIE-5.5 config loaded: layers=%d hidden=%d vocab=%d heads=%d "
            "experts=%d moe_k=%d latent=%d hc_mult=%d mtp=%d dense=%d",
            config.num_layers,
            config.hidden_size,
            config.vocab_size,
            attn.head_num,
            config.expert_num,
            config.moe_k,
            ernie["moe_latent_size"],
            config.hc_mult,
            ernie["num_nextn_predict_layers"],
            first_k_dense,
        )

    @staticmethod
    def get_weight_cls():
        return Ernie55Weight

    @classmethod
    def _resolve_kv_cache_modes(cls, model_config, kv_cache_config):
        from rtp_llm.ops import KvCacheDataType

        if kv_cache_config is not None and bool(kv_cache_config.fp8_kv_cache):
            model_config.attn_config.kv_cache_dtype = KvCacheDataType.FP8

        ernie = dict(model_config.ernie55_config or {})
        cur = ernie["kv_cache_quant_method"] if "kv_cache_quant_method" in ernie else ""
        raw_kv = str(cur or "").strip().lower()
        if not raw_kv:
            q_cfg = model_config.quant_config
            q_method = str(q_cfg.get_method()).lower() if q_cfg is not None else ""
            raw_kv_cfg = str(
                (q_cfg.kv_cache_quant_method if q_cfg is not None else "") or ""
            )
            raw_kv_cfg = raw_kv_cfg.strip().lower()
            q_str = str(model_config.quantization or "").strip().upper()
            if raw_kv_cfg:
                raw_kv = raw_kv_cfg
            elif q_method == "modelopt_fp4" or q_str in (
                "MODELOPT_FP4",
                "MODELOPT_NVFP4",
            ):
                raw_kv = "nvfp4"

        nvfp4_kv = raw_kv == "nvfp4"
        fp8_kv = (not nvfp4_kv) and (
            raw_kv == "fp8"
            or model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8
        )
        if nvfp4_kv and cur != "nvfp4":
            ernie["kv_cache_quant_method"] = "nvfp4"
            model_config.ernie55_config = ernie
        return fp8_kv, nvfp4_kv

    @classmethod
    def _init_kv_cache_common(cls, model_config, kv_cache_config, *, log_promote: bool):
        from rtp_llm.models.ernie55.kv_cache import resolve_ernie55_tokens_per_block
        from rtp_llm.ops import HybridAttentionType

        fp8_kv, nvfp4_kv = cls._resolve_kv_cache_modes(model_config, kv_cache_config)
        attn_config = model_config.attn_config
        layer_num = int(model_config.num_layers)
        promoted = resolve_ernie55_tokens_per_block(int(attn_config.tokens_per_block))
        if promoted is not None:
            if int(attn_config.kernel_tokens_per_block) == int(
                attn_config.tokens_per_block
            ):
                attn_config.kernel_tokens_per_block = promoted
            attn_config.tokens_per_block = promoted
            if log_promote:
                logging.info(
                    "ERNIE-5.5 promoted tokens_per_block to %d (kernel %d)",
                    attn_config.tokens_per_block,
                    attn_config.kernel_tokens_per_block,
                )
        model_config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ] * layer_num
        return fp8_kv, nvfp4_kv, attn_config, layer_num

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        from rtp_llm.models.ernie55.kv_cache import build_ernie55_kv_cache_spec_descs

        if model_config.kv_cache_spec_descs:
            return
        fp8_kv, nvfp4_kv, attn_config, layer_num = cls._init_kv_cache_common(
            model_config, kv_cache_config, log_promote=True
        )
        model_config.kv_cache_spec_descs = build_ernie55_kv_cache_spec_descs(
            layer_num=layer_num,
            layer_compress_ratios=list(attn_config.layer_compress_ratios),
            fp8_kv=fp8_kv,
            nvfp4_kv=nvfp4_kv,
            h_head_dim=int(attn_config.size_per_head),
        )

    @classmethod
    def _post_build_model_config(cls, model_config):
        cls._apply_kv_cache_config(model_config, None)

    def _build_py_model(self, model_cls):
        return model_cls(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

        self.py_model = self._build_py_model(Ernie55Model)

    @staticmethod
    def _validate_speculative_alias(tc: ModelConfig, dc: ModelConfig, label: str):
        from rtp_llm.utils.model_weight import W

        if (
            tc.vocab_size != dc.vocab_size
            or tc.hidden_size != dc.hidden_size
            or tc.data_type != dc.data_type
            or tc.enable_fp32_lm_head != dc.enable_fp32_lm_head
            or tc.enable_output_vocab_pruning
            or dc.enable_output_vocab_pruning
        ):
            raise ValueError(
                f"{label} cannot alias semantically incompatible weights: "
                f"vocab_size={tc.vocab_size!r}/{dc.vocab_size!r}, "
                f"hidden_size={tc.hidden_size!r}/{dc.hidden_size!r}, "
                f"data_type={tc.data_type!r}/{dc.data_type!r}, "
                f"enable_fp32_lm_head={tc.enable_fp32_lm_head!r}/{dc.enable_fp32_lm_head!r}"
            )
        return (W.embedding, W.lm_head)

    def create_model_loader(self) -> ModelLoader:
        ckpt_path = self.model_config.ckpt_path
        ernie_cfg = self.model_config.ernie55_config or {}
        has_flashindexer = bool(
            ernie_cfg["has_flashindexer"] if "has_flashindexer" in ernie_cfg else False
        )
        if not ckpt_path or not has_flashindexer:
            return super().create_model_loader()
        try:
            ckpt_cache_config = self.ckpt_cache_config
        except AttributeError:
            ckpt_cache_config = None
        database = CkptDatabase(
            ckpt_path,
            self.model_config.ptuning_path,
            recycle_handles=self.loader_recycle_handles,
            ckpt_cache_config=ckpt_cache_config,
        )
        fi_path = os.path.join(ckpt_path, "flashindexer", "flashindexer.safetensors")
        if not os.path.isfile(fi_path):
            raise FileNotFoundError(
                f"FlashIndexer enabled but weights not found: {fi_path}"
            )
        database.add_pretrain_file(
            CkptFileInfo(file_name=fi_path, shard_reader=database._shard_reader)
        )
        lora_infos = self.model_config.lora_infos
        if len(lora_infos) == 1:
            for name, path in lora_infos.items():
                database.load_lora(name, path)
            database.dump_lora_info()
        weights_info: ModelDeployWeightInfo = self.get_weight_cls()(
            moe_strategy=self.moe_config.moe_strategy,
            model_config=self.model_config,
            parallelism_config=self.parallelism_config,
            hw_kernel_config=self.hw_kernel_config,
            kv_cache_config=self.kv_cache_config,
            merge_lora=self.merge_lora,
            load_method=self.load_method,
        )
        misc_weights_info = (
            self.custom_module.get_custom_weight_info() if self.custom_module else []
        )
        return get_model_loader(
            self.model_config,
            weights_info,
            misc_weights_info,
            database,
            load_method=self.load_method,
            force_cpu_load_weights=self.force_cpu_load_weights,
            moe_pure_tp_preshard=self.moe_pure_tp_preshard,
            repeat_layer_weights=self.repeat_layer_weights,
        )


class Ernie55Mtp(Ernie55):
    """ECHO MTP draft (single depth): a D-attention + latent-MoE layer loaded
    from the materialized ``model.layers.<num_hidden_layers>`` checkpoint
    entry, with its own enorm/hnorm/e_proj/h_proj/shared_head/hc_head."""

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = Ernie55._create_config(ckpt_path)
        ernie = dict(config.ernie55_config)
        layers = ernie["num_nextn_predict_layers"]
        if layers != 1:
            raise ValueError(
                f"ERNIE-5.5 MTP supports a single ECHO depth, got {layers}"
            )
        if ernie["mtp_compress_ratios"] != [-2]:
            raise ValueError(
                "ERNIE-5.5 MTP depth must be a D layer (compress_ratios trailing -2), "
                f"got {ernie['mtp_compress_ratios']}"
            )
        target_layers = config.num_layers
        use_dense_mtp = bool(
            ernie["use_dense_mtp"] if "use_dense_mtp" in ernie else False
        )
        config.num_layers = 1
        config.attn_config.layer_compress_ratios = [-2]
        config.moe_layer_index = [] if use_dense_mtp else [0]
        config.is_mtp = True
        ernie["mtp_layer_prefix"] = target_layers
        ernie["first_k_dense_replace"] = 1 if use_dense_mtp else 0
        config.ernie55_config = ernie
        return config

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model, draft_model_config: ModelConfig
    ):
        try:
            is_ernie55_owner = (
                target_model._ernie55_target_owner_tag is _ERNIE55_OWNER_SENTINEL
            )
        except AttributeError:
            is_ernie55_owner = False
        if not is_ernie55_owner:
            raise TypeError(
                "ERNIE-5.5 ECHO MTP requires an Ernie55 target owner, got "
                f"{type(target_model).__name__}"
            )
        return cls._validate_speculative_alias(
            target_model.model_config, draft_model_config, "ERNIE-5.5 ECHO MTP"
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55MtpModel

        self.py_model = self._build_py_model(Ernie55MtpModel)

    @staticmethod
    def get_weight_cls():
        return Ernie55MtpWeight


class Ernie55DSpark(Ernie55):
    """ERNIE-5.5-Flash-Preview bundled DSpARK block-diffusion draft model.

    ``model.mtp.{0..K-1}`` compressor-less H-attention + MXFP4 latent-MoE layers
    with plain RoPE at base ``rope_theta``, plus Markov head, feature fusion
    projection, confidence head and target-aliased embedding / LM-head.
    """

    def support_pp(self) -> bool:
        return False

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        target_ids = list(config.dspark_target_layer_ids or [])
        num_dspark_layers = _detect_dspark_num_layers(ckpt_path, target_ids)
        config.num_layers = num_dspark_layers
        config.attn_config.layer_compress_ratios = [128] * num_dspark_layers
        config.moe_layer_index = list(range(num_dspark_layers))
        config.is_mtp = True
        config.attn_config.is_sparse = False
        config.attn_config.is_causal = False
        config.attn_config.compress_rope_theta = float(
            config.attn_config.rope_config.base
        )
        config.attn_config.rope_config.scale = 1
        ernie = dict(config.ernie55_config)
        ernie["first_k_dense_replace"] = 0
        ernie["has_compressor"] = False
        ernie["has_flashindexer"] = False
        ernie["use_plain_rope"] = True
        ernie["dspark_enable_confidence_head"] = True
        ernie["mtp_compress_ratios"] = []
        config.ernie55_config = ernie
        logging.info(
            "ERNIE-5.5 DSpARK config loaded: draft_layers=%d block_size=%s noise_token=%s",
            num_dspark_layers,
            ernie["dspark_block_size"] if "dspark_block_size" in ernie else None,
            config.dspark_noise_token_id,
        )
        return config

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        from rtp_llm.models.ernie55.kv_cache import (
            build_ernie55_dspark_kv_cache_spec_descs,
        )
        from rtp_llm.ops import KvCacheDataType

        if model_config.kv_cache_spec_descs:
            return
        fp8_kv, nvfp4_kv, attn_config, layer_num = cls._init_kv_cache_common(
            model_config, kv_cache_config, log_promote=False
        )
        if fp8_kv:
            attn_config.kv_cache_dtype = KvCacheDataType.FP8
        model_config.kv_cache_spec_descs = build_ernie55_dspark_kv_cache_spec_descs(
            layer_num=layer_num,
            nvfp4_kv=nvfp4_kv,
            h_head_dim=int(attn_config.size_per_head),
        )

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model, draft_model_config: ModelConfig
    ):
        tc = target_model.model_config
        if tc.model_type not in ("ernie5_5", "ernie5_5_moe"):
            raise TypeError(
                "ERNIE-5.5 DSpARK requires an ernie5_5 or ernie5_5_moe target "
                f"owner, got {tc.model_type!r}"
            )
        return cls._validate_speculative_alias(
            tc, draft_model_config, "ERNIE-5.5 DSpARK"
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55DSparkModel

        self.py_model = self._build_py_model(Ernie55DSparkModel)

    @staticmethod
    def get_weight_cls():
        return Ernie55DSparkWeight


register_model("ernie5_5", Ernie55, ["Ernie5_5_MoeForCausalLM"])
register_model("ernie5_5_moe", Ernie55)
register_model("ernie5_5_mtp", Ernie55Mtp)
register_model("ernie5_5_dspark", Ernie55DSpark)
