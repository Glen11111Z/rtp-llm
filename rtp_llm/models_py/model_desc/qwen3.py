import logging
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.device.device_type import is_ppu
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import select_fmha_impl_for_layer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    FMHAImplBase,
    RMSNorm,
)
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


logger = logging.getLogger(__name__)


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        layer_idx: int,
        weights: Dict[str, torch.Tensor],
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
    ):
        super().__init__()
        attn_configs = config.getAttentionConfigs(parallelism_config.get_attn_tp_size())
        self.self_attn = CausalAttention(
            attn_configs,
            parallelism_config,
            weights,
            config.layernorm_eps,
            quant_config,
            hw_kernel_config,
            layer_idx,
        )
        self.mlp = DenseMLP(
            config.activation_type,
            parallelism_config,
            weights,
            quant_config,
            hw_kernel_config,
        )
        self.input_layernorm = RMSNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            fmha_impl=fmha_impl,
            kv_cache=kv_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3Model(GptModelBase):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        max_generate_batch_size: int,
        quant_config: Optional[object] = None,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        """Build owned decoder layers with global weight IDs and local cache IDs."""
        super().__init__(
            config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )

        self._prefill_chain = None
        fusion_mode = None
        select_layer_class = None
        if is_ppu():
            from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_fusion_config import (
                enable_ppu_int8_host_opt,
                get_int8_quant_fusion_mode,
                is_w8a8_config,
            )

            requested_mode = get_int8_quant_fusion_mode()
            fusion_mode = (
                requested_mode
                if requested_mode != "off" and is_w8a8_config(quant_config)
                else "off"
            )
            if fusion_mode != "off":
                enable_ppu_int8_host_opt(fusion_mode)
                from rtp_llm.models_py.model_desc.qwen3_ppu_int8_fusion import (
                    select_ppu_qwen3_layer_class,
                )

                select_layer_class = select_ppu_qwen3_layer_class
                if fusion_mode == "all":
                    from rtp_llm.models_py.model_desc.qwen3_ppu_int8_fusion import try_prefill_chain

                    self._prefill_chain = try_prefill_chain

        layer_ids = self.layer_ids()
        self.embed_tokens = (
            Embedding(
                config, parallelism_config, weights.get_global_weight(W.embedding)
            )
            if self.owns_model_input
            else None
        )

        def build_layer(idx):
            layer_class = Qwen3DecoderLayer
            if select_layer_class is not None:
                layer_class = select_layer_class(
                    config,
                    parallelism_config,
                    weights.weights[idx],
                    quant_config,
                    fusion_mode,
                )
            if layer_class is Qwen3DecoderLayer:
                return layer_class(
                    config,
                    parallelism_config,
                    idx,
                    weights.weights[idx],
                    quant_config,
                    py_hw_kernel_config,
                )
            return layer_class(
                config,
                parallelism_config,
                idx,
                weights.weights[idx],
                quant_config,
                py_hw_kernel_config,
                fusion_mode=fusion_mode,
            )

        self.layers = nn.ModuleList([build_layer(idx) for idx in layer_ids])
        if fusion_mode is not None:
            summaries = [
                layer.fusion_summary()
                for layer in self.layers
                if hasattr(layer, "fusion_summary")
            ]
            logger.info(
                "PPU Qwen3 W8A8 kernel fusion mode=%s layers=%d fused_layers=%d "
                "attention_norm=%d mlp_norm=%d silu=%d attention_tp=%d ffn_tp=%d",
                fusion_mode,
                len(self.layers),
                len(summaries),
                sum(plan[0] for plan in summaries),
                sum(plan[1] for plan in summaries),
                sum(plan[2] for plan in summaries),
                parallelism_config.get_attn_tp_size(),
                parallelism_config.get_ffn_tp_size(),
            )
        self.norm = (
            RMSNorm(
                weights.get_global_weight(W.final_ln_gamma), eps=config.layernorm_eps
            )
            if self.owns_model_output
            else None
        )
        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        return hidden_states

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        return self.norm(hidden_states)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        """Embed at the model entry or resume the upstream PP hidden states.

        The first target stage and a complete draft own their embedding.
        Later target stages require the hidden-state boundary supplied by
        the upstream stage; stage-local warmup supplies the same boundary with zeros.
        """
        if self.embed_tokens is not None:
            hidden_states = self.embed_tokens(inputs.input_ids)
        else:
            hidden_states = inputs.pp_intermediates["hidden_states"]
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        capture = self.capture_context(inputs.capture_hidden_states)
        chain = getattr(self, "_prefill_chain", None)
        if chain is not None and not inputs.capture_hidden_states and self.norm is not None:
            fused = chain(self.layers, hidden_states, fmha_impl, self.kv_cache)
            if fused is not None:
                return capture.finalize(fused)
        layer_ids = self.layer_ids()
        # Cache surfaces are indexed by model-local layer ids (the C++ layout is projected to this stage).
        for local_idx, decoder_layer in enumerate(self.layers):
            layer_fmha_impl = select_fmha_impl_for_layer(
                fmha_impl, self.kv_cache, local_idx
            )
            hidden_states = decoder_layer(
                hidden_states,
                layer_fmha_impl,
                kv_cache=(
                    self.kv_cache.get_layer_cache(local_idx) if self.kv_cache else None
                ),
            )
            capture.capture_layer(layer_ids[local_idx], hidden_states)
        if self.norm is not None:
            return capture.finalize(hidden_states)
        # Non-last stage: emit the single boundary tensor (fused-residual models emit two, see qwen3_next).
        outputs = PyModelOutputs(hidden_states)
        outputs.pp_intermediates = {"hidden_states": hidden_states}
        return outputs


__all__ = [
    "Qwen3Model",
]
