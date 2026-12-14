"""Inkling-2 per-layer mixed NVFP4 + MXFP8 quantization config (model-owned)."""

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from rtp_llm.config.quant_config import QuantizationConfig, preset_quant_config


class Inkling2QuantConfig(QuantizationConfig):
    """Per-layer mixed NVFP4 + MXFP8 quantization config for Inkling-2 models.

    Early MoE layers use dynamic per-token NVFP4 (block-16, E2M1 weights with
    F8_E4M3 scales and per-expert ``amax / outer_scale_denominator``), while the
    final MoE layers use MXFP8 (block-32, E4M3 weights with U8 UE8M0 scales).
    Attention, sconv, embeddings, vision, and lm_head remain BF16/FP32.
    """

    _LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.")

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 16,
        is_quanted: bool = True,
        nvfp4_layers: Optional[Sequence[int]] = None,
        mxfp8_layers: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        self._nvfp4_layers = sorted(set(int(x) for x in (nvfp4_layers or ())))
        self._mxfp8_layers = sorted(set(int(x) for x in (mxfp8_layers or ())))
        self._nvfp4_set = set(self._nvfp4_layers)
        self._mxfp8_set = set(self._mxfp8_layers)

    @classmethod
    def get_method(cls) -> str:
        return "inkling2"

    @classmethod
    def get_algo(cls) -> str:
        return "modelopt_fp4"

    @property
    def nvfp4_layers(self) -> List[int]:
        return list(self._nvfp4_layers)

    @property
    def mxfp8_layers(self) -> List[int]:
        return list(self._mxfp8_layers)

    def layer_quant_scheme(self, layer_id: int) -> str:
        if layer_id in self._mxfp8_set:
            return "mxfp8"
        if layer_id in self._nvfp4_set:
            return "nvfp4"
        return "nvfp4"

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        return layer_id in self._mxfp8_set

    def is_nvfp4_layer(self, layer_id: int) -> bool:
        return not self.is_mxfp8_layer(layer_id)

    @classmethod
    def parse_layer_schemes(
        cls, hf_quant_json: Dict[str, Any]
    ) -> Tuple[List[int], List[int]]:
        nvfp4_set = set()
        mxfp8_set = set()
        model_block = hf_quant_json["model"] if "model" in hf_quant_json else {}
        groups = (
            model_block["parameter_groups"] if "parameter_groups" in model_block else []
        )
        for group in groups:
            compute_dtype = str(
                group["compute_dtype"] if "compute_dtype" in group else ""
            ).lower()
            if compute_dtype not in ("nvfp4", "mxfp8"):
                continue
            target_set = nvfp4_set if compute_dtype == "nvfp4" else mxfp8_set
            tensors = group["tensors"] if "tensors" in group else []
            for tensor_name in tensors:
                m = cls._LAYER_RE.search(tensor_name)
                if m:
                    target_set.add(int(m.group(1)))
        return sorted(nvfp4_set), sorted(mxfp8_set)

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float8_e4m3fn]

    def apply_pricing_scope(self, model_config: Any) -> None:
        # Inkling-2 checkpoints keep dense/attention/vision/lm_head weights BF16
        # while routed MoE experts use NVFP4 (early layers) or MXFP8 (final layers).
        model_config.dense_weight_dtype = "bf16"
        if not (model_config.expert_weight_dtype or "").strip():
            model_config.expert_weight_dtype = "fp4"

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return cls(
            bits=config["bits"] if "bits" in config else 4,
            group_size=config["group_size"] if "group_size" in config else 16,
            is_quanted=config["is_quanted"] if "is_quanted" in config else True,
            nvfp4_layers=config["nvfp4_layers"] if "nvfp4_layers" in config else None,
            mxfp8_layers=config["mxfp8_layers"] if "mxfp8_layers" in config else None,
        )


DEFAULT_INKLING2_QUANT_CONFIG = Inkling2QuantConfig(
    bits=4, group_size=16, is_quanted=True
)

preset_quant_config["INKLING2"] = DEFAULT_INKLING2_QUANT_CONFIG
