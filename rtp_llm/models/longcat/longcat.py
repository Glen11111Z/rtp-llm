import ctypes
import importlib.util
import json
import os
from typing import Any, Mapping, Optional, Sequence, Tuple

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.ops import (
    AttentionConfigs,
    DataType,
    KvCacheDataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)
from rtp_llm.utils.model_weight import W, yarn_get_mscale


def cfg_opt(mapping: Optional[Mapping[str, Any]], key: str, default: Any = None) -> Any:
    return mapping[key] if mapping is not None and key in mapping else default


def _vals_to_ignore_bounds(vals_raw: Sequence[int]) -> Optional[Tuple[int, int]]:
    vals = sorted({int(x) for x in vals_raw})
    if not vals:
        return None
    if vals[-1] - vals[0] + 1 == len(vals):
        return (vals[0], vals[-1] + 1)
    raise ValueError(
        "oe_ignore_tokens must resolve to a contiguous id range for "
        f"n-gram hashing; got discrete list {vals}"
    )


def _parse_oe_ignore_tokens(raw_val: object) -> Optional[Tuple[int, int]]:
    try:
        if type(raw_val) is str:
            text = raw_val.strip()
            if not text:
                return None
            if ":" in text:
                parts = text.split(":")
                if len(parts) == 2:
                    s, e = int(parts[0]), int(parts[1])
                    return (s, e) if e > s else None
            return _vals_to_ignore_bounds(
                [int(x) for x in text.split(",") if x.strip()]
            )
        if type(raw_val) is dict:
            s, e = int(raw_val["start"]), int(raw_val["end"])
            return (s, e) if e > s else None
        if type(raw_val) in (list, tuple):
            return _vals_to_ignore_bounds(raw_val)
    except (KeyError, TypeError, ValueError) as exc:
        if "contiguous" in str(exc):
            raise
    return None


def _make_kv_desc(
    tag: str, cache_type: KVCacheSpecType, entry_bytes: Optional[int] = None
) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.cache_type = cache_type
    if entry_bytes is not None:
        desc.is_state_cache = False
        desc.dtype = DataType.TYPE_UINT8
        desc.entry_dtype = DataType.TYPE_UINT8
        desc.entry_elems = int(entry_bytes)
        desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
        desc.compression_ratio = 1
    return desc


def _default_kv_desc(model_config: ModelConfig) -> KVCacheSpecDesc:
    return _make_kv_desc(
        "default",
        (
            KVCacheSpecType.MLA
            if model_config.attn_config.use_mla
            else KVCacheSpecType.MHA
        ),
    )


_CUDA_SM90_PLUS_CACHE: Optional[bool] = None


def _has_sm90_plus_without_cuda_ctx() -> bool:
    """Check deep_gemm + SM90+ via CUDA Driver API without creating any GPU context."""
    global _CUDA_SM90_PLUS_CACHE
    if _CUDA_SM90_PLUS_CACHE is not None:
        return _CUDA_SM90_PLUS_CACHE
    ok = False
    if importlib.util.find_spec("deep_gemm") is not None:
        try:
            libcuda = ctypes.CDLL("libcuda.so.1")
            cnt, dev, maj = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
            # 75 == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            ok = (
                libcuda.cuInit(0) == 0
                and libcuda.cuDeviceGetCount(ctypes.byref(cnt)) == 0
                and cnt.value > 0
                and libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
                and libcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev.value) == 0
                and maj.value >= 9
            )
        except Exception:
            ok = False
    _CUDA_SM90_PLUS_CACHE = ok
    return ok


def _indexer_entry_bytes(attn_config: AttentionConfigs) -> int:
    head_dim = int(attn_config.indexer_head_dim or 0)
    head_num = int(attn_config.indexer_head_num or 0)
    if (
        _has_sm90_plus_without_cuda_ctx()
        and head_dim == 128
        and head_num in (8, 16, 32, 64)
    ):
        return 132
    return int(attn_config.indexer_head_dim or 128) * 2


class LongCat25(DeepSeekV2):
    """Meituan LongCat-2.5 model (text/VL decoder + ScMoE + Over-Embedding)."""

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.vocab_size = 163840
        config.max_seq_len = 8192
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        cls._from_hf(config, ckpt_path)
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"config.json not found in {ckpt_path}")
        with open(config_path) as reader:
            cj = json.loads(reader.read())

        config.attn_config.head_num = cj["num_attention_heads"]
        config.attn_config.kv_head_num = cfg_opt(
            cj, "num_key_value_heads", config.attn_config.head_num
        )
        config.num_layers = cfg_opt(
            cj, "num_layers", cfg_opt(cj, "num_hidden_layers", 0)
        )
        config.vocab_size = cj["vocab_size"]
        config.hidden_size = cj["hidden_size"]
        config.layernorm_eps = cfg_opt(cj, "rms_norm_eps", 1e-05)
        config.max_seq_len = cfg_opt(cj, "max_position_embeddings", 8192)
        config.tie_word_embeddings = cfg_opt(cj, "tie_word_embeddings", False)
        config.config_dtype = (
            cfg_opt(cj, "dtype") or cfg_opt(cj, "torch_dtype") or "bfloat16"
        )
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"

        ffn_hidden = cfg_opt(cj, "ffn_hidden_size", cfg_opt(cj, "intermediate_size"))
        if ffn_hidden:
            config.inter_size = config.dense_inter_size = int(ffn_hidden)

        attn = config.attn_config
        attn.use_mla = bool(cfg_opt(cj, "use_mla", 1))
        attn.q_lora_rank = int(cfg_opt(cj, "q_lora_rank") or 0)
        attn.kv_lora_rank = int(cfg_opt(cj, "kv_lora_rank") or 0)
        attn.nope_head_dim = cj["qk_nope_head_dim"]
        attn.rope_head_dim = cj["qk_rope_head_dim"]
        attn.v_head_dim = cj["v_head_dim"]
        attn.size_per_head = attn.nope_head_dim + attn.rope_head_dim
        rope = attn.rope_config
        rope.dim, rope.offset = attn.rope_head_dim, attn.nope_head_dim
        rope.base = int(cfg_opt(cj, "rope_theta", 10000))
        rope.style = 0 if attn.use_mla else 5

        rs = cfg_opt(cj, "rope_scaling") or cfg_opt(cj, "rope_parameters")
        if rs is not None:
            factor = rs["factor"]
            mscale = cfg_opt(rs, "mscale", 1)
            mscale_all = cfg_opt(rs, "mscale_all_dim", 1)
            rope.scale = factor
            rope.factor1 = float(cfg_opt(rs, "beta_slow", 1))
            rope.factor2 = float(cfg_opt(rs, "beta_fast", 32))
            rope.max_pos = rs["original_max_position_embeddings"]
            config.deepseek_rope_mscale = mscale
            config.deepseek_mscale_all_dim = mscale_all
            rope.mscale = yarn_get_mscale(factor, mscale) / yarn_get_mscale(
                factor, mscale_all
            )
            sm = yarn_get_mscale(factor, mscale_all)
            attn.softmax_extra_scale = sm * sm

        rope.is_neox_style = not bool(cfg_opt(cj, "rope_interleave", True))
        rope.indexer_is_neox_style = not bool(
            cfg_opt(cj, "indexer_rope_interleave", True)
        )

        # LongCat uses softmax routing without top-k renormalization
        config.scoring_func = 0
        config.routed_scaling_factor = cj["routed_scaling_factor"]
        config.moe_k = cj["moe_topk"]
        config.expert_num = cj["n_routed_experts"]
        config.moe_inter_size = cj["expert_ffn_hidden_size"]
        config.has_moe_norm = bool(cfg_opt(cj, "norm_topk_prob", False))
        config.moe_style = 2
        config.moe_n_group = config.moe_topk_group = config.n_shared_experts = 1
        config.moe_layer_index = list(range(config.num_layers))

        if cfg_opt(cj, "index_topk") is not None:
            attn.is_sparse = True
            attn.indexer_head_dim = cj["index_head_dim"]
            attn.indexer_head_num = cj["index_n_heads"]
            attn.indexer_topk = cj["index_topk"]

        use_scmoe = bool(cfg_opt(cj, "use_scmoe", True))
        oe_ratio = cfg_opt(cj, "oe_vocab_size_ratio")
        vision_cfg = cfg_opt(cj, "visual_config") or cfg_opt(cj, "vision_config")
        quantizer_cfg = cfg_opt(cj, "visual_quantizer_config") or cfg_opt(
            cj, "quantizer_config"
        )
        video_cfg = cfg_opt(cj, "video_config")
        bridge_cfg = cfg_opt(cj, "bridge_config")
        if bridge_cfg is None and vision_cfg is not None:
            bridge_cfg = {
                "intermediate_size": int(
                    cfg_opt(vision_cfg, "bridge_intermediate_size", 16384)
                ),
                "hidden_size": int(config.hidden_size),
            }

        extra = {
            "use_scmoe": use_scmoe,
            "cli_factor": int(cfg_opt(cj, "cli_factor", 2 if use_scmoe else 1)),
            "enable_over_embedding": bool(
                cfg_opt(cj, "enable_over_embedding", oe_ratio is not None)
            ),
            "oe_vocab_size_ratio": float(oe_ratio) if oe_ratio is not None else 0.0,
            "oe_ignore_tokens": _parse_oe_ignore_tokens(
                cfg_opt(cj, "oe_ignore_tokens")
            ),
            "eos_token_id": cfg_opt(cj, "eos_token_id", 2),
            "vision_config": vision_cfg,
            "quantizer_config": quantizer_cfg,
            "video_config": video_cfg,
            "bridge_config": bridge_cfg,
            "mtp_num_layers": int(
                cfg_opt(
                    cj, "mtp_num_layers", cfg_opt(cj, "num_nextn_predict_layers", 0)
                )
            ),
        }
        for key, conv, default in (
            ("mla_scale_q_lora", bool, False),
            ("mla_scale_kv_lora", bool, False),
            ("zero_expert_num", int, 0),
            ("zero_expert_type", str, "identity"),
            ("index_init_tokens", int, 16),
            ("index_local_tokens", int, 1024),
            ("index_dtype", str, "bf16"),
            ("index_k_norm_type", str, "rms"),
            ("oe_neighbor_num", int, 5),
            ("oe_split_num", int, 4),
            ("oe_embed_dim", int, 512),
            ("mtp_replicate_modules", bool, True),
            ("mtp_disable_over_tokenizer", bool, True),
            ("mtp_reuse_base_embedding", bool, False),
        ):
            extra[key] = conv(cfg_opt(cj, key, default))
        config.longcat_extra_config = extra

        if vision_cfg is not None and bool(cfg_opt(vision_cfg, "enable", True)):
            vid = video_cfg or {}
            img_start = int(
                cfg_opt(
                    vision_cfg,
                    "image_start_token_id",
                    cfg_opt(cj, "image_start_token_id", 223),
                )
            )
            img_end = int(
                cfg_opt(
                    vision_cfg,
                    "image_end_token_id",
                    cfg_opt(cj, "image_end_token_id", 222),
                )
            )
            img_pad = int(
                cfg_opt(
                    vision_cfg,
                    "image_pad_token_id",
                    cfg_opt(
                        cj, "image_token_id", cfg_opt(vision_cfg, "image_token_id", 221)
                    ),
                )
            )
            vid_start = int(
                cfg_opt(
                    vid,
                    "video_start_token_id",
                    cfg_opt(cj, "video_start_token_id", 216),
                )
            )
            vid_end = int(
                cfg_opt(
                    vid, "video_end_token_id", cfg_opt(cj, "video_end_token_id", 215)
                )
            )
            vid_place = int(
                cfg_opt(vid, "video_place_token_id", cfg_opt(cj, "video_token_id", 214))
            )
            config.mm_model_config.is_multimodal = True
            config.mm_model_config.mm_sep_tokens = [
                [img_start, img_end],
                [vid_start, vid_end],
            ]
            config.mm_related_params.config.update(
                {
                    "ckpt_path": ckpt_path,
                    "vision_config": vision_cfg,
                    "quantizer_config": quantizer_cfg,
                    "video_config": video_cfg,
                    "bridge_config": bridge_cfg,
                    "hidden_size": config.hidden_size,
                    "rms_norm_eps": config.layernorm_eps,
                    "image_start_token_id": img_start,
                    "image_end_token_id": img_end,
                    "image_pad_token_id": img_pad,
                    "image_token_id": img_pad,
                    "video_start_token_id": vid_start,
                    "video_end_token_id": vid_end,
                    "video_place_token_id": vid_place,
                    "video_token_id": vid_place,
                }
            )

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        extra = model_config.longcat_extra_config or {}
        use_scmoe = bool(cfg_opt(extra, "use_scmoe", False))
        enable_oe = bool(cfg_opt(extra, "enable_over_embedding", False))
        default_desc = _default_kv_desc(model_config)
        indexer_bytes = _indexer_entry_bytes(model_config.attn_config)
        no_pe = int(model_config.attn_config.kv_lora_rank or 512)
        rope = int(model_config.attn_config.rope_head_dim or 64)
        attn1_bytes = (
            no_pe + (no_pe // 128) * 4 + rope * 2
            if model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8
            else (no_pe + rope) * 2
        )

        base_descs = [default_desc]
        if model_config.attn_config.is_sparse:
            base_descs.append(
                _make_kv_desc("indexer_kv", KVCacheSpecType.OPAQUE_KV, indexer_bytes)
            )
        if use_scmoe:
            base_descs.append(
                _make_kv_desc("attn1_kv", KVCacheSpecType.OPAQUE_KV, attn1_bytes)
            )
        oe_desc = (
            _make_kv_desc("oe_token_kv", KVCacheSpecType.OPAQUE_KV, 4)
            if enable_oe
            else None
        )
        model_config.kv_cache_spec_descs = [
            (
                [*base_descs, oe_desc]
                if oe_desc is not None and lid == 0
                else list(base_descs)
            )
            for lid in range(model_config.num_layers)
        ]

    @staticmethod
    def get_weight_cls():
        from rtp_llm.models.longcat.longcat_weight import LongCat25Weight

        return LongCat25Weight

    def _create_python_model(self) -> Optional[Any]:
        from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import LongCat25Model

        self.py_model = LongCat25Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


class LongCat25Mtp(LongCat25):
    """Meituan LongCat-2.5 single-layer dense MTP draft model."""

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config.num_layers = 1
        config.is_mtp = True
        config.moe_layer_index = []
        config.moe_style = 0
        config.expert_num = 0
        extra = dict(config.longcat_extra_config or {})
        extra["use_scmoe"] = False
        extra["cli_factor"] = 1
        extra["zero_expert_num"] = 0
        if (
            extra["mtp_disable_over_tokenizer"]
            if "mtp_disable_over_tokenizer" in extra
            else True
        ):
            extra["enable_over_embedding"] = False
        config.longcat_extra_config = extra
        config.mm_model_config.is_multimodal = False
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        descs = [_default_kv_desc(model_config)]
        if model_config.attn_config.is_sparse:
            descs.append(
                _make_kv_desc(
                    "indexer_kv",
                    KVCacheSpecType.OPAQUE_KV,
                    _indexer_entry_bytes(model_config.attn_config),
                )
            )
        model_config.kv_cache_spec_descs = [descs]

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model: BaseModel, draft_model_config: ModelConfig
    ) -> Sequence[str]:
        extra = draft_model_config.longcat_extra_config or {}
        if cfg_opt(extra, "mtp_reuse_base_embedding", False):
            ckpt_path = draft_model_config.ckpt_path or ""
            index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
            has_mtp_embed = False
            if os.path.exists(index_path):
                with open(index_path) as f:
                    weight_map = cfg_opt(json.load(f), "weight_map", {})
                    has_mtp_embed = "model.mtp.embed_tokens.weight" in weight_map
            if not has_mtp_embed:
                return (W.embedding, W.lm_head)
        return (W.lm_head,)

    @staticmethod
    def get_weight_cls():
        from rtp_llm.models.longcat.longcat_weight import LongCat25MtpWeight

        return LongCat25MtpWeight

    def _create_python_model(self) -> Optional[Any]:
        from rtp_llm.models_py.model_desc.longcat.longcat_2_5_mtp import (
            LongCat25MtpModel,
        )

        self.py_model = LongCat25MtpModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


register_model(
    "longcat_2_5",
    LongCat25,
    ["LongcatCausalLM"],
    ["meituan-longcat/LongCat-2.5"],
)
register_model(
    "longcat_2_5_mtp",
    LongCat25Mtp,
    ["LongcatCausalLMNextN"],
)
