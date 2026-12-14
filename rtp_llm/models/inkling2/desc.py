"""Inkling-2 & Inkling-2-Loop model descriptors (config parsing & registration).

Supports both ``inkling2`` (48 physical -> 48 logical layers: 40 local SWA-1024 +
8 global FULL at ``[5, 11, ..., 47]``, NVFP4 MoE 0..39, MXFP8 MoE 40..47) and
``inkling2_loop`` (24 physical -> 48 logical layers via ``loop_config``
``core_start=6, core_end=18, num_passes=3``, NVFP4 MoE 0..19, MXFP8 MoE 20..23).
``model_config.num_layers`` is always the **logical** count (48) so the C++ KV
cache allocates 48 KV + sconv slots; physical layer count and schedule metadata
live in ``inkling2_config`` (see :func:`get_inkling2_config`).
"""

import importlib
import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.inkling2.kv_cache import (  # noqa: F401 (re-exported)
    DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK,
    DEFAULT_SLIDING_WINDOW_SIZE,
    Inkling2LayerStep,
    build_inkling2_logical_schedule,
    cfg_opt,
    configure_inkling2_kv_cache,
    get_inkling2_config,
    get_inkling2_logical_schedule,
)
from rtp_llm.models.inkling2.quant_config import Inkling2QuantConfig
from rtp_llm.models.inkling2.weight import Inkling2WeightInfo
from rtp_llm.ops import RopeStyle

SCORING_FUNC_SIGMOID = 1
DEFAULT_UNPADDED_VOCAB_SIZE = 200058
DEFAULT_FINAL_LOGIT_SOFTCAPPING = 30.0
DEFAULT_EOS_TOKEN_ID = 200006
DEFAULT_IMAGE_TOKEN_ID = 200054
# ``inkling2_config`` fields read straight from the text config: (key, cast, default).
_TEXT_FIELDS = (
    ("d_rel", int, 16),
    ("rel_extent", int, 1024),
    ("sconv_kernel_size", int, 4),
    ("log_scaling_n_floor", int, 8192),
    ("log_scaling_alpha", float, 0.1),
    ("qk_l2_clip_threshold", float, 22.627416997969522),
    ("rel_l2_clip_threshold", float, 8.0),
    ("use_value_norm_no_gamma", bool, True),
    ("attn_res_normalize_values", bool, True),
    ("mlp_gate_softcap", float, 4.0),
    ("mlp_up_softcap", float, 25.0),
    ("use_gate_bias", bool, True),
    ("unpadded_vocab_size", int, DEFAULT_UNPADDED_VOCAB_SIZE),
    ("final_logit_softcapping", float, DEFAULT_FINAL_LOGIT_SOFTCAPPING),
    ("q_bias", bool, False),
    ("o_bias", bool, False),
)


class _Inkling2RawHFConfig(PydanticBaseModel):
    """Schema for nested top-level HF config sections."""

    model_config = ConfigDict(extra="allow")
    text_config: Optional[Dict[str, Any]] = None
    vision_config: Optional[Dict[str, Any]] = None
    mtp_config: Optional[Dict[str, Any]] = None


class _Inkling2TextLoopSchema(PydanticBaseModel):
    """Schema for extracting optional loop_config from text config."""

    model_config = ConfigDict(extra="allow")
    loop_config: Optional[Dict[str, Any]] = None


def parse_inkling2_hf_config(
    raw: Dict[str, Any]
) -> Tuple[Dict[str, Any], Optional[Dict], Optional[Dict], Optional[Dict]]:
    """Split a top-level HF config into ``(text, vision, mtp, loop_config)``."""
    parsed = _Inkling2RawHFConfig.model_validate(raw)
    text = dict(parsed.model_extra or {})
    if parsed.text_config is not None:
        text.update(parsed.text_config)
    for key in ("text_config", "vision_config", "mtp_config"):
        text.pop(key, None)
    loop = _Inkling2TextLoopSchema.model_validate(text).loop_config
    return (
        text,
        None if parsed.vision_config is None else dict(parsed.vision_config),
        None if parsed.mtp_config is None else dict(parsed.mtp_config),
        None if loop is None else dict(loop),
    )


def _has_inkling2_multimodal_mixin(model_type: str) -> bool:
    """True iff the Inkling-2 multimodal mixin is importable and registered.

    Imported lazily so text-only config/weight paths work without the vision mixin.
    """
    try:
        importlib.import_module("rtp_llm.multimodal.multimodal_mixins.inkling2")
    except ModuleNotFoundError:
        return False
    try:
        from rtp_llm.multimodal.multimodal_mixin_register import (
            _multimodal_mixin_factory,
        )
    except Exception:
        return False
    return model_type in _multimodal_mixin_factory


class Inkling2(BaseModel):
    """Inkling-2 model descriptor (non-loop 48-layer Small and base for Loop)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        attn_tp_size = (
            max(1, int(self.parallelism_config.get_attn_tp_size()))
            if self.parallelism_config is not None
            else 1
        )
        configure_inkling2_kv_cache(
            self.model_config, self.kv_cache_config, tp_size=attn_tp_size
        )

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        configure_inkling2_kv_cache(model_config, kv_cache_config, tp_size=1)

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        configure_inkling2_kv_cache(model_config, kv_cache_config=None, tp_size=1)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        with open(os.path.join(ckpt_path, "config.json"), "r", encoding="utf-8") as f:
            raw_json = json.load(f)
        text_json, vision_config, mtp_config, loop_config = parse_inkling2_hf_config(
            raw_json
        )
        _t = lambda key, default=None: cfg_opt(text_json, key, default)
        _tr = lambda key, default=None: _t(key, cfg_opt(raw_json, key, default))

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"

        model_type = str(_tr("model_type") or "inkling2")
        top_model_type = str(cfg_opt(raw_json, "model_type") or model_type)
        num_physical_layers = int(text_json["num_hidden_layers"])
        local_layer_ids = sorted(int(i) for i in _t("local_layer_ids", []))
        global_layer_ids = sorted(
            set(range(num_physical_layers)) - set(local_layer_ids)
        )
        n_layers_per_attn_res_block = int(
            _t("n_layers_per_attn_res_block", DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK)
        )
        schedule = build_inkling2_logical_schedule(
            num_physical_layers=num_physical_layers,
            local_layer_ids=local_layer_ids,
            loop_config=loop_config,
            n_layers_per_attn_res_block=n_layers_per_attn_res_block,
        )
        num_logical_layers = len(schedule)

        # ---- Quantization scheme from hf_quant_config.json (Inkling2QuantConfig) ----
        nvfp4_layers, mxfp8_layers = [], []
        hf_quant_path = os.path.join(ckpt_path, "hf_quant_config.json")
        if os.path.exists(hf_quant_path):
            with open(hf_quant_path, "r", encoding="utf-8") as reader:
                hf_quant_json = json.load(reader)
            nvfp4_layers, mxfp8_layers = Inkling2QuantConfig.parse_layer_schemes(
                hf_quant_json
            )
            raw_method = (
                hf_quant_json["quant_method"] if "quant_method" in hf_quant_json else ""
            )
            if type(raw_method) is str and raw_method.lower() == "inkling2":
                config.quant_config = Inkling2QuantConfig.from_config(
                    {
                        "bits": 4,
                        "method": Inkling2QuantConfig.get_method(),
                        "group_size": 16,
                        "is_quanted": True,
                        "nvfp4_layers": nvfp4_layers,
                        "mxfp8_layers": mxfp8_layers,
                    }
                )
                nvfp4_layers = sorted(int(i) for i in config.quant_config.nvfp4_layers)
                mxfp8_layers = sorted(int(i) for i in config.quant_config.mxfp8_layers)

        # ---- Core geometry; num_layers tracks LOGICAL layers (48 for Small & Mini) ----
        config.num_layers = num_logical_layers
        config.hidden_size = int(text_json["hidden_size"])
        config.vocab_size = int(text_json["vocab_size"])
        config.layernorm_eps = float(_t("rms_norm_eps", 1e-6))
        config.tie_word_embeddings = bool(_t("tie_word_embeddings", False))
        config.max_seq_len = int(
            _t("model_max_length", _t("max_position_embeddings", 1048576))
        )

        # ---- Attention geometry (NoPE + relative position bias; SWA-1024 + FULL) ----
        head_num = int(text_json["num_attention_heads"])
        head_num_kv = int(_t("num_key_value_heads", head_num))
        head_dim = int(_t("head_dim", 128))
        sliding_window_size = int(
            _t("sliding_window_size", DEFAULT_SLIDING_WINDOW_SIZE)
        )
        attn = config.attn_config
        attn.head_num = head_num
        attn.kv_head_num = head_num_kv
        attn.size_per_head = head_dim
        attn.sliding_window = sliding_window_size
        attn.use_mla = False
        attn.q_scaling = 1.0
        attn.is_causal = True
        attn.rope_config.style = RopeStyle.No

        # ---- MoE geometry (physical layers only for pricing / EPLB) ----
        config.expert_num = int(text_json["n_routed_experts"])
        config.moe_k = int(text_json["num_experts_per_tok"])
        n_shared_experts = int(_t("n_shared_experts", 0))
        config.n_shared_experts = n_shared_experts
        config.moe_style = 2 if n_shared_experts > 0 else 1
        raw_moe_inter = _t("moe_intermediate_size")
        moe_inter_size = int(
            text_json["intermediate_size"] if raw_moe_inter is None else raw_moe_inter
        )
        config.moe_inter_size = moe_inter_size
        config.inter_size = n_shared_experts * moe_inter_size
        config.scoring_func = SCORING_FUNC_SIGMOID
        config.has_moe_norm = True
        route_scale = float(_t("route_scale", 8.0))
        config.routed_scaling_factor = route_scale
        config.moe_n_group = 0
        config.moe_topk_group = 0
        config.moe_layer_index = list(range(num_physical_layers))
        config.enable_fp32_lm_head = False  # keep BF16 unembed.weight verbatim

        special = config.special_tokens
        special.eos_token_id = int(_tr("eos_token_id", DEFAULT_EOS_TOKEN_ID))
        special.bos_token_id = int(_tr("bos_token_id", -1))
        special.pad_token_id = int(_tr("pad_token_id", -1))
        config.config_dtype = str(
            _t("torch_dtype") or _t("dtype") or cfg_opt(raw_json, "dtype") or "bfloat16"
        )

        image_token_id = int(_tr("image_token_id", DEFAULT_IMAGE_TOKEN_ID))
        inkling2_config: Dict[str, Any] = {
            "model_type": model_type,
            "num_physical_layers": num_physical_layers,
            "num_logical_layers": num_logical_layers,
            "local_layer_ids": local_layer_ids,
            "global_layer_ids": global_layer_ids,
            "logical_to_physical_schedule": [
                {
                    "logical_idx": step.logical_idx,
                    "physical_idx": step.physical_idx,
                    "pass_idx": step.pass_idx,
                    "loop_layer_idx": step.loop_layer_idx,
                    "is_local": step.is_local,
                    "is_block_boundary": step.is_block_boundary,
                }
                for step in schedule
            ],
            "loop_config": loop_config,
            "sliding_window_size": sliding_window_size,
            "swa_head_dim": int(_t("swa_head_dim", head_dim)),
            "swa_num_attention_heads": int(_t("swa_num_attention_heads", head_num)),
            "swa_num_key_value_heads": int(_t("swa_num_key_value_heads", head_num_kv)),
            "n_layers_per_attn_res_block": n_layers_per_attn_res_block,
            "moe_intermediate_size": moe_inter_size,
            "route_scale": route_scale,
            "nvfp4_layers": nvfp4_layers,
            "mxfp8_layers": mxfp8_layers,
            "vision_config": vision_config,
            "mtp_config": mtp_config,
            "image_token_id": image_token_id,
            **{key: cast(_t(key, default)) for key, cast, default in _TEXT_FIELDS},
        }
        config.inkling2_config = inkling2_config
        mm_params = config.mm_related_params.config
        mm_params["inkling2_config"] = inkling2_config
        if vision_config is not None:
            mm_params["vision_config"] = vision_config
        if mtp_config is not None:
            mm_params["mtp_config"] = mtp_config

        config.mm_model_config.mm_sep_tokens = [[image_token_id]]
        has_mm_mixin = _has_inkling2_multimodal_mixin(
            top_model_type
        ) or _has_inkling2_multimodal_mixin(model_type)
        if bool(vision_config) and not has_mm_mixin:
            logging.warning(
                "Inkling-2 vision_config present but no multimodal mixin registered "
                "for model_type=%s (top_model_type=%s); treating as text-only",
                model_type,
                top_model_type,
            )
        config.mm_model_config.is_multimodal = bool(vision_config) and has_mm_mixin

        logging.info(
            "Inkling-2 config loaded: type=%s phys_layers=%d logical_layers=%d "
            "hidden=%d heads=%d/%d head_dim=%d experts=%d topk=%d inter=%d "
            "log_floor=%d nvfp4=%d mxfp8=%d multimodal=%s",
            model_type,
            num_physical_layers,
            num_logical_layers,
            config.hidden_size,
            head_num,
            head_num_kv,
            head_dim,
            config.expert_num,
            config.moe_k,
            config.moe_inter_size,
            inkling2_config["log_scaling_n_floor"],
            len(nvfp4_layers),
            len(mxfp8_layers),
            config.mm_model_config.is_multimodal,
        )
        return config

    def support_cuda_graph(self) -> bool:
        return True

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.inkling2.model import Inkling2Model

        self.py_model = Inkling2Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            moe_config=self.moe_config,
        )

    @staticmethod
    def get_weight_cls():
        return Inkling2WeightInfo


class Inkling2Loop(Inkling2):
    """Inkling-2-Loop (Mini: 24 physical layers unrolled to 48 logical layers)."""

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        if not cfg_opt(get_inkling2_config(config), "loop_config"):
            raise ValueError(
                f"Inkling2Loop config at {ckpt_path} requires a non-empty loop_config"
            )
        return config


register_model("inkling2", Inkling2, ["Inkling2ForConditionalGeneration"])
register_model("inkling2_loop", Inkling2Loop, ["Inkling2LoopForConditionalGeneration"])
