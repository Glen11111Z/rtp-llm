"""Inkling-2 multimodal mixin: registration, weight loading, ViT embedding adapter.

Covers ``inkling2`` (Small) and ``inkling2_loop`` (Mini). Vision weights live under
``model.visual.*`` and map 1-to-1 onto ``self.mm_part.visual.state_dict()``. Each
image expands the image token into ``ceil(H/40) * ceil(W/40)`` embeddings; there is
no 3D M-RoPE so ``embedding()`` / ``batched_embedding()`` return ``(embed, None)``.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.metrics.kmonitor_metric_reporter import GaugeMetrics
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalMixin,
    BaseVitWeights,
)
from rtp_llm.multimodal.multimodal_mixins.inkling2.image_processor import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IMAGE_TOKEN_ID,
    Inkling2ImageProcessor,
    Inkling2ImageProcessorConfig,
    _opt,
    _positive_int,
)
from rtp_llm.multimodal.multimodal_mixins.inkling2.vit import (
    Inkling2VisionConfig,
    Inkling2VisionModel,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MMWorkEstimate,
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_util import get_bytes_io_from_url
from rtp_llm.multimodal.vit_metrics import (
    record_vit_preprocess_value,
    vit_preprocess_timer,
)
from rtp_llm.ops import MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType, VitParameters
from rtp_llm.utils.util import to_torch_dtype


def _load_ckpt_config_json(ckpt_path: Optional[str]) -> Dict[str, Any]:
    if not ckpt_path:
        return {}
    config_path = os.path.join(ckpt_path, "config.json")
    if not os.path.isfile(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as reader:
        return json.load(reader)


_VISION_SENTINEL_KEYS = (
    "native_patch_size",
    "patch_size",
    "posemb_grid_size",
    "adapter_merge_size",
)


def _extract_vision_dict(
    root_cfg: Dict[str, Any], ckpt_json: Dict[str, Any]
) -> Dict[str, Any]:
    match _opt(root_cfg, "vision_config"):
        case dict() as nested if nested:
            return dict(nested)
    if any(k in root_cfg for k in _VISION_SENTINEL_KEYS):
        return dict(root_cfg)
    match _opt(ckpt_json, "vision_config"):
        case dict() as ckpt_vis:
            return dict(ckpt_vis)
    return {}


def _extract_text_hidden_size(
    root_cfg: Dict[str, Any],
    vision_dict: Dict[str, Any],
    ckpt_json: Dict[str, Any],
) -> Optional[int]:
    text_dict = {}
    for cand in (_opt(root_cfg, "text_config"), _opt(ckpt_json, "text_config")):
        match cand:
            case dict():
                text_dict = cand
                break

    root_hidden = (
        _opt(root_cfg, "hidden_size")
        if "vision_config" in root_cfg
        and _opt(root_cfg, "hidden_size") != _opt(vision_dict, "hidden_size")
        else None
    )
    for candidate in (
        _opt(vision_dict, "text_hidden_size"),
        _opt(text_dict, "hidden_size"),
        _opt(root_cfg, "text_hidden_size"),
        root_hidden,
        _opt(ckpt_json, "hidden_size"),
    ):
        if candidate is not None:
            return int(candidate)
    return None


def _resolve_configs(
    mm_related_params: VitParameters,
    ckpt_path: Optional[str] = None,
) -> Tuple[Inkling2VisionConfig, Inkling2ImageProcessorConfig, int]:
    """Resolve vision & image-processor configs from ``mm_related_params`` + ckpt fallback."""
    raw_cfg: Dict[str, Any] = dict(mm_related_params.config or {})
    match _opt(raw_cfg, "inkling2_config"):
        case dict() as ic:
            root_cfg = dict(ic)
        case _:
            root_cfg = raw_cfg
    resolved_ckpt = (
        ckpt_path or _opt(root_cfg, "ckpt_path") or _opt(root_cfg, "checkpoint_path")
    )
    ckpt_json = _load_ckpt_config_json(resolved_ckpt)

    vision_dict = _extract_vision_dict(root_cfg, ckpt_json)
    text_hidden_size = _extract_text_hidden_size(root_cfg, vision_dict, ckpt_json)

    special_ids = mm_related_params.special_token_ids or {}
    image_token_id = int(
        _opt(
            special_ids,
            "image_token_id",
            _opt(
                root_cfg,
                "image_token_id",
                _opt(ckpt_json, "image_token_id", DEFAULT_IMAGE_TOKEN_ID),
            ),
        )
    )

    vision_cfg = Inkling2VisionConfig.from_dict(
        vision_dict, text_hidden_size=text_hidden_size
    )
    proc_cfg = Inkling2ImageProcessorConfig.from_checkpoint(resolved_ckpt, vision_dict)
    return vision_cfg, proc_cfg, image_token_id


_IMAGE_TYPES = (MMUrlType.DEFAULT, MMUrlType.IMAGE)


def _require_image(mm_type: Any) -> None:
    if mm_type not in _IMAGE_TYPES:
        raise ValueError(
            f"Inkling2 only supports image multimodal inputs, got {mm_type}"
        )


def _extract_preprocess_overrides(
    mm_preprocess_config: Any,
) -> Dict[str, Optional[int]]:
    if mm_preprocess_config is None:
        return {}
    return {
        "resized_height": _positive_int(mm_preprocess_config.height),
        "resized_width": _positive_int(mm_preprocess_config.width),
        "min_pixels": _positive_int(mm_preprocess_config.min_pixels),
        "max_pixels": _positive_int(mm_preprocess_config.max_pixels),
        "max_long_side_pixel": _positive_int(mm_preprocess_config.max_long_side_pixel),
    }


class Inkling2ImageEmbedding(MultiModalEmbeddingInterface):
    """RTP-LLM multimodal embedding adapter wrapping ``Inkling2VisionModel``."""

    def __init__(
        self,
        mm_related_params: VitParameters,
        ckpt_path: Optional[str] = None,
        *,
        use_flash_attn: bool = True,
    ) -> None:
        vision_cfg, proc_cfg, image_token_id = _resolve_configs(
            mm_related_params, ckpt_path=ckpt_path
        )
        self.vision_config = vision_cfg
        self.image_processor = Inkling2ImageProcessor(proc_cfg)
        self.visual = Inkling2VisionModel(vision_cfg, use_flash_attn=use_flash_attn)
        self.image_token_id = image_token_id
        self.image_token = proc_cfg.image_token or DEFAULT_IMAGE_TOKEN

    @property
    def _device(self) -> torch.device:
        return self.visual.proj_out.weight.device

    @property
    def _data_type(self) -> torch.dtype:
        return self.visual.proj_out.weight.dtype

    def validate_inputs(self, mm_inputs: List[MultimodalInput]) -> None:
        for mm_input in mm_inputs:
            _require_image(mm_input.mm_type)

    def get_preprocess_params(self) -> Dict[str, Any]:
        return {"processor_config": self.image_processor.config}

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput],
        vit_config: VitConfig,
        processor_config: Optional[Inkling2ImageProcessorConfig] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fetch, decode (preserving alpha for checkerboard compositing), and tile one image."""
        assert len(mm_inputs) == 1
        mm_input = mm_inputs[0]
        _require_image(mm_input.mm_type)
        config = (
            processor_config
            if processor_config is not None
            else Inkling2ImageProcessorConfig()
        )
        processor = Inkling2ImageProcessor(config)
        tags = {"model": "inkling2", "mm_type": "image"}

        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
            data = get_bytes_io_from_url(
                mm_input.url,
                vit_config.download_headers,
                max_file_size_kb=vit_config.mm_image_max_file_size_kb,
            )
        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
            # Do NOT convert to RGB here; Inkling2ImageProcessor composites RGBA onto
            # its 8x8 checkerboard when alpha transparency is present.
            image = Image.open(data)
            image.load()
        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags):
            overrides = _extract_preprocess_overrides(mm_input.mm_preprocess_config)
            pixel_values, grid_thw = processor.preprocess_one(image, **overrides)

        record_vit_preprocess_value(
            GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
            int(grid_thw[0, 1])
            * int(grid_thw[0, 2])
            * config.tile_height
            * config.tile_width,
            tags,
        )
        return pixel_values, grid_thw

    def estimate_work(
        self,
        data: Any,
        mm_type: Optional[MMUrlType] = None,
    ) -> Optional[MMWorkEstimate]:
        match data:
            case (_, torch.Tensor() as grid_thw) if (
                grid_thw.ndim == 2 and grid_thw.shape[1] == 3 and grid_thw.shape[0] > 0
            ):
                per_image_tokens = grid_thw.prod(dim=-1).tolist()
                merge_sq = self.visual.merge_size**2
                segments = [int(tok) * merge_sq + 1 for tok in per_image_tokens]
                return MMWorkEstimate(
                    input_patches=sum(segments),
                    output_tokens=sum(int(tok) for tok in per_image_tokens),
                    max_attention_segment=max(segments),
                    attention_work=sum(seg * seg for seg in segments),
                )
        return None

    def _normalize_data_item(self, data: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        match data:
            case (torch.Tensor() as pixel_values, torch.Tensor() as grid_thw):
                return pixel_values, grid_thw
            case {"pixel_values": pixel_values, "image_grid_thw": grid_thw}:
                return pixel_values, grid_thw
            case _:
                return self.image_processor.preprocess_one(data)

    @torch.inference_mode()
    def batched_embedding(
        self,
        data_list: List[Any],
        mm_types: List[MMUrlType],
        **kwargs: Any,
    ) -> List[Tuple[torch.Tensor, None]]:
        """Encode a batch of preprocessed (or raw) images in a single varlen ViT forward."""
        if not data_list:
            return []
        for mm_type in mm_types:
            if mm_type is not None:
                _require_image(mm_type)

        pixels_list: List[torch.Tensor] = []
        grids_list: List[torch.Tensor] = []
        counts: List[int] = []
        for data in data_list:
            pix, grid = self._normalize_data_item(data)
            pixels_list.append(pix)
            grids_list.append(grid.to(device="cpu", dtype=torch.int64))
            counts.append(int(grid.prod(dim=-1).sum()))

        pixel_values = torch.cat(pixels_list, dim=0).to(
            device=self._device, dtype=self._data_type
        )
        image_grid_thw = torch.cat(grids_list, dim=0)
        embeddings = self.visual(pixel_values, image_grid_thw)
        embeddings = embeddings.to(dtype=self._data_type)
        return [
            (chunk.contiguous(), None)
            for chunk in torch.split(embeddings, counts, dim=0)
        ]

    @torch.inference_mode()
    def embedding(self, data: Any, **kwargs: Any) -> Tuple[torch.Tensor, None]:
        return self.batched_embedding([data], [MMUrlType.IMAGE], **kwargs)[0]


class Inkling2VitWeight(BaseVitWeights):
    """Maps ``model.visual.*`` checkpoint keys 1-to-1 onto ``self.mm_part.visual``."""

    def _set_weight_prefix(self) -> None:
        self._ckpt_prefix = "model.visual."
        self._ft_prefix = "self.mm_part.visual."


class Inkling2MultimodalMixin(BaseMultiModalMixin):
    """Inkling-2 multimodal mixin for ``inkling2`` (Small) and ``inkling2_loop`` (Mini)."""

    def _init_multimodal(self) -> None:
        self.mm_part = Inkling2ImageEmbedding(
            self.mm_related_params, ckpt_path=self.ckpt_path
        )
        self.mm_related_params.vit_weights = Inkling2VitWeight(
            {"visual": self.mm_part.visual}, with_prefix=False
        )

    @classmethod
    def _get_mm_module(
        cls,
        mm_related_params: VitParameters,
        vit_config: VitConfig,
    ) -> Inkling2VisionModel:
        return Inkling2ImageEmbedding(mm_related_params).visual

    def load_mm_weight(self, ctype: Any, device: str) -> None:
        if not self.weights:
            raise RuntimeError(
                f"No Inkling2 vision weights loaded from {self.ckpt_path!r}"
            )
        target_dtype = to_torch_dtype(ctype)
        state = self.mm_part.visual.state_dict()
        for name in state:
            if name not in self.weights:
                raise KeyError(
                    f"Missing Inkling2 vision weight tensor 'model.visual.{name}'"
                )
        loaded = {
            name: self.weights[name]
            .reshape(tensor.shape)
            .to(device=device, dtype=target_dtype)
            .contiguous()
            for name, tensor in state.items()
        }
        self.mm_part.visual.load_state_dict(loaded, strict=True, assign=True)
        self.mm_part.visual.eval().requires_grad_(False)
        self.weights.clear()


register_multimodal_mixin(
    ["inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text"],
    Inkling2MultimodalMixin,
)
