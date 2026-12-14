"""Multimodal mixin wiring LongCat-VL into RTP-LLM's MultimodalMixinFactory."""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.multimodal_mixin_loader import MultimodalMixinLoader
from rtp_llm.model_loader.weight_module import CustomAtomicWeight
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalDeployWeightInfo,
    BaseMultiModalMixin,
    BaseVitWeights,
)
from rtp_llm.multimodal.multimodal_mixins.longcat_vl.longcat_vl_vit import (
    LongcatVLImageEmbedding,
)
from rtp_llm.utils.base_model_datatypes import VitParameters
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, identity
from rtp_llm.utils.util import to_torch_dtype

_CODEBOOK = "vision_tower.quantizer.codebook.embed"
_CKPT_PREFIXES = (
    ("vision_tower.encoder.", "model.visual_model.discrete_visualModel."),
    ("vision_tower.bridge.", "model.visual_model.discrete_visualBridgeModel."),
    (_CODEBOOK, "model.visual_model.visual_quantizer.quantize.codebooks.0.embed"),
    ("vision_tower.quantizer.", "model.visual_model.visual_quantizer."),
    (
        "visual_embedding_bridge.embedding_layers.",
        "model.visual_bridge_model.embedding_layers.",
    ),
    (
        "visual_embedding_bridge.post_attention_layernorm.",
        "model.visual_bridge_model.transformer_block.post_attention_layernorm.",
    ),
    (
        "visual_embedding_bridge.",
        "model.visual_bridge_model.transformer_block.mlp.",
    ),
)


def _param_name_to_ckpt_key(param_name: str) -> str:
    for src, dst in _CKPT_PREFIXES:
        if param_name.startswith(src):
            return (dst + param_name[len(src) :]).replace(
                ".attn.qkv_proj.", ".attn.qkv."
            )
    return param_name


def _slice_codebook_embed(ts: List[torch.Tensor], codebook_size: int) -> torch.Tensor:
    t = ts[0]
    if t.shape[0] > codebook_size:
        t = t[:codebook_size]
    return t.float().contiguous()


class LongCatVitWeights(BaseVitWeights):
    codebook_size: int = 16384

    def _set_weight_prefix(self):
        self._ckpt_prefix = ""
        self._ft_prefix = "self.mm_part."


class LongCatMultimodalMixinLoader(MultimodalMixinLoader):
    """Preserve FP32 RVQ codebooks and model compute dtype when loading LongCat-VL weights."""

    def __init__(
        self,
        weights_info: ModelDeployWeightInfo,
        database: CkptDatabase,
        load_method: LoadMethod = LoadMethod.AUTO,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(weights_info, database, load_method=load_method)
        self._compute_dtype = compute_dtype

    def load_weights(
        self, device: str = "cpu", data_type: Optional[torch.dtype] = None
    ) -> Dict[str, torch.Tensor]:
        weight_info = self.weights_info.get_weight_info()
        default_dtype = data_type if data_type is not None else self._compute_dtype
        loaded: Dict[str, torch.Tensor] = {}
        for weight in weight_info.weights:
            target_dtype = torch.float32 if weight.name == _CODEBOOK else default_dtype
            tensors = [
                ckpt.merge_fun(
                    self.database.load_tensor(
                        ckpt.tensor_name(None), data_type=target_dtype
                    )
                )
                for ckpt in weight.weights
            ]
            loaded[weight.name] = weight.process_fun(tensors).to(device)
        return loaded


class LongCatVLWeightInfo(BaseMultiModalDeployWeightInfo):
    def get_weight_info(self):
        codebook_size = int(self.vit_weights.codebook_size)
        weights = [
            CustomAtomicWeight(
                name,
                [CkptWeightInfo(_param_name_to_ckpt_key(name), identity)],
                (
                    functools.partial(
                        _slice_codebook_embed, codebook_size=codebook_size
                    )
                    if name == _CODEBOOK
                    else identity
                ),
            )
            for name in self.vit_weights.weight_names
        ]
        return ModelWeightInfo(layer_weights=[], weights=weights)


class LongCatVLMixin(BaseMultiModalMixin):
    """LongCat-2.5 multimodal mixin handling ViT + RVQ + Embedding Bridge."""

    def _init_multimodal(self) -> None:
        self.mm_part = LongcatVLImageEmbedding(self.mm_related_params)
        vit_weights = LongCatVitWeights(
            {
                "vision_tower": self.mm_part.vision_tower,
                "visual_embedding_bridge": self.mm_part.visual_embedding_bridge,
            },
            with_prefix=True,
        )
        vit_weights.codebook_size = self.mm_part.vision_tower.quantizer.codebook_size
        self.mm_related_params.vit_weights = vit_weights

    @classmethod
    def get_multimodal_mixin_weight_info(cls) -> Any:
        return LongCatVLWeightInfo

    def create_mm_mixin_loader(self) -> MultimodalMixinLoader:
        database = CkptDatabase(self.ckpt_path)
        self._prepare_vit_weights(database)

        weights_info: ModelDeployWeightInfo = self.get_multimodal_mixin_weight_info()(
            vit_weights=self.mm_related_params.vit_weights,
            vit_config=self.vit_config,
        )

        return LongCatMultimodalMixinLoader(
            weights_info,
            database,
            load_method=self.load_method,
            compute_dtype=to_torch_dtype(self.compute_dtype),
        )

    @classmethod
    def _get_mm_module(cls, mm_related_params: VitParameters, vit_config: VitConfig):
        return LongcatVLImageEmbedding(mm_related_params)

    def load_mm_weight(self, ctype: Any, device: str) -> None:
        if not self.weights:
            raise RuntimeError(
                f"No LongCat multimodal weights loaded from {self.ckpt_path!r}"
            )
        vit_weights = self.mm_related_params.vit_weights
        assert vit_weights.ft_prefix == "self.mm_part."
        target_dtype = to_torch_dtype(ctype)
        named_targets: Dict[str, torch.Tensor] = {}
        for prefix, module in (
            ("vision_tower", self.mm_part.vision_tower),
            ("visual_embedding_bridge", self.mm_part.visual_embedding_bridge),
        ):
            for name, param in module.named_parameters():
                named_targets[f"{prefix}.{name}"] = param
            for name, buf in module.named_buffers():
                named_targets[f"{prefix}.{name}"] = buf

        for w in vit_weights.weight_names:
            if w not in self.weights:
                raise KeyError(f"Missing LongCat multimodal weight tensor: {w}")
            param = named_targets[w]
            dtype_use = torch.float32 if w == _CODEBOOK else target_dtype
            param.data = (
                self.weights[w].reshape(param.data.shape).to(dtype_use).to(device)
            )

        self.mm_part.visual_embedding_bridge.invalidate_cache()


register_multimodal_mixin(["pro_v", "longcat_2_5", "longcat25"], LongCatVLMixin)
