"""ERNIE-5.5-Flash weight descriptors.

Per-layer module sets are heterogeneous, driven by the layer's
``compress_ratio`` (128 = H layer, -2 = D layer) and whether the layer has a
dense MLP (``layer_id < first_k_dense_replace``) or a latent MoE.  Checkpoint
keys use the ``model.layers.{i}.`` prefix (``{i}`` / ``{expert_id}`` are
templated by the framework); the MTP draft keeps its mHC tensors under
``transformer_layer.``.

FP8 tensors (e4m3 + ``.weight_scale_inv`` F32 block scales) are declared as
kernel-only entries; the scale entry is derived by ``Ernie55PerBlockFp8Weight``
(models/ernie55/quant_weight.py) from the ``.weight`` suffix rule,
which keeps ckpt bytes exact.  The o-group projection has NO ``.weight`` suffix.
"""

import functools
from typing import List

import torch

from rtp_llm.config.quant_config import QuantizationConfig
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, AttnConfig
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.models.ernie55 import quant_weight as _ernie55_quant_weight  # noqa: F401
from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0,
    identity,
    stack_,
    transpose,
    zeros,
)

_ERNIE_ROUTED_FP8_SCALE_NAMES = frozenset(
    {ErnieW.ernie_routed_w1_s, ErnieW.ernie_routed_w2_s, ErnieW.ernie_routed_w3_s}
)

_F8 = object()  # row marker: FP8 kernel entry (scale derived by the quant wrapper)
_BF16, _F32 = torch.bfloat16, torch.float32
_A = "self_attn"
_CORE = f"{_A}.core_attention"
_IDX = f"{_CORE}.indexer"
_MOE = "block_sparse_moe"

# (weight name, relative ckpt key[, dtype | _F8]) rows.
_H_ATTN_ROWS = (
    (ErnieW.ernie_attn_q_down_w, f"{_A}.linear_q_down_proj.weight", _F8),
    (ErnieW.ernie_attn_q_up_w, f"{_A}.linear_q_up_proj.weight", _F8),
    (ErnieW.ernie_attn_kv_w, f"{_A}.linear_kv_proj.weight", _F8),
    (ErnieW.ernie_attn_q_norm, f"{_A}.q_layernorm.weight"),
    (ErnieW.ernie_attn_kv_norm, f"{_A}.kv_layernorm.weight"),
    (ErnieW.ernie_attn_sink, f"{_CORE}.attn_sink", _F32),
    (ErnieW.ernie_attn_gate_w, f"{_A}.gate_proj.weight", _F8),
    (ErnieW.ernie_vha_u, f"{_A}.vha_postmix_U"),
    (ErnieW.ernie_vha_v, f"{_A}.vha_postmix_V"),
    (ErnieW.ernie_attn_ogroup_w, f"{_A}.linear_o_group_proj", _F8),
    (ErnieW.ernie_attn_o_w, f"{_A}.o_proj.weight", _F8),
)
_COMPRESSOR_ROWS = (
    (ErnieW.ernie_compressor_wkv, f"{_CORE}.compressor.linear_wkv.weight", _BF16),
    (ErnieW.ernie_compressor_wgate, f"{_CORE}.compressor.linear_wgate.weight", _BF16),
    (ErnieW.ernie_compressor_norm, f"{_CORE}.compressor.norm.weight"),
    (ErnieW.ernie_compressor_ape, f"{_CORE}.compressor.ape", _F32),
)
_D_ATTN_PRE_ROWS = (
    (ErnieW.ernie_attn_q_a_w, f"{_A}.q_a_proj.weight", _F8),
    (ErnieW.ernie_attn_q_b_w, f"{_A}.q_b_proj.weight", _F8),
    (ErnieW.ernie_attn_qa_norm, f"{_A}.q_a_layernorm.weight"),
    (ErnieW.ernie_attn_kv_a_w, f"{_A}.kv_a_proj_with_mqa.weight", _F8),
    (ErnieW.ernie_attn_kva_norm, f"{_A}.kv_a_layernorm.weight"),
)
_D_ATTN_POST_ROWS = (
    (ErnieW.ernie_attn_softmax_offset, f"{_CORE}.softmax_offset"),
    (ErnieW.ernie_attn_gate_w, f"{_A}.gate_proj.weight", _F8),
    (ErnieW.ernie_vha_u, f"{_A}.vha_postmix_U"),
    (ErnieW.ernie_vha_v, f"{_A}.vha_postmix_V"),
    (ErnieW.ernie_attn_o_w, f"{_A}.o_proj.weight", _F8),
    (ErnieW.ernie_indexer_wq_b_w, f"{_IDX}.wq_b.weight", _F8),
    (ErnieW.ernie_indexer_wk, f"{_IDX}.wk.weight", _BF16),
    (ErnieW.ernie_indexer_k_norm_w, f"{_IDX}.k_norm.weight"),
    (ErnieW.ernie_indexer_k_norm_b, f"{_IDX}.k_norm.bias"),
    (ErnieW.ernie_indexer_weights_proj_w, f"{_IDX}.weights_proj.weight", _BF16),
)
_FLASHINDEXER_ROWS = (
    (ErnieW.ernie_indexer_gate_w, f"{_IDX}.linear_gate.weight", _BF16),
    (ErnieW.ernie_indexer_gate_bias, f"{_IDX}.flashindexer_bias", _F32),
)
_DENSE_MLP_ROWS = (
    (ErnieW.ernie_ffn_w1_w, "mlp.gate_proj.weight", _F8),
    (ErnieW.ernie_ffn_w3_w, "mlp.up_proj.weight", _F8),
    (ErnieW.ernie_ffn_w2_w, "mlp.down_proj.weight", _F8),
)
_LATENT_ROWS = (
    (ErnieW.ernie_moe_fc1_latent_w, f"{_MOE}.fc1_latent_proj.weight", _F8),
    (ErnieW.ernie_moe_fc2_latent_w, f"{_MOE}.fc2_latent_proj.weight", _F8),
    (ErnieW.ernie_moe_latent_norm, f"{_MOE}.latent_norm.weight"),
    (ErnieW.ernie_router_w, f"{_MOE}.gate.weight", _F32),
    (ErnieW.ernie_router_w1, f"{_MOE}.gate.weight_1", _F32),
    (ErnieW.ernie_router_bias, f"{_MOE}.e_score_correction_bias", _F32),
    (ErnieW.ernie_router_rho, f"{_MOE}.gate.routed_scaling_factor_param", _F32),
)
_ROUTED_EXPERTS = (
    ("w1", ErnieW.ernie_routed_w1_w, ErnieW.ernie_routed_w1_s),
    ("w2", ErnieW.ernie_routed_w2_w, ErnieW.ernie_routed_w2_s),
    ("w3", ErnieW.ernie_routed_w3_w, ErnieW.ernie_routed_w3_s),
)
_SHARED_ROWS = tuple(
    (w, f"{_MOE}.shared_experts.{sub}.weight", _F8)
    for sub, w in (
        ("w1", ErnieW.ernie_shared_w1_w),
        ("w2", ErnieW.ernie_shared_w2_w),
        ("w3", ErnieW.ernie_shared_w3_w),
    )
)
_MTP_ROWS = (
    (ErnieW.ernie_mtp_enorm, "enorm.weight"),
    (ErnieW.ernie_mtp_hnorm, "hnorm.weight"),
    (ErnieW.ernie_mtp_shared_head_norm, "shared_head.norm.weight"),
    (ErnieW.ernie_mtp_e_proj_w, "e_proj.weight", _F8),
    (ErnieW.ernie_mtp_h_proj_w, "h_proj.weight", _F8),
    (ErnieW.ernie_mtp_hc_head_base, "hc_head_base", _F32),
    (ErnieW.ernie_mtp_hc_head_fn, "hc_head_fn", _F32),
    (ErnieW.ernie_mtp_hc_head_scale, "hc_head_scale", _F32),
)


class Ernie55ModelWeightInfo(ModelWeightInfo):
    """Filter raw FP8/MXFP4 routed scale descriptors when ModelOpt NVFP4 owns them."""

    def to_quant_weight_info(self, quant_config: QuantizationConfig):
        if quant_config.is_modelopt_fp4:
            filtered = [
                (
                    [w for w in layer if w.name not in _ERNIE_ROUTED_FP8_SCALE_NAMES]
                    if type(layer) is list
                    else layer
                )
                for layer in self.layer_weights
                if type(layer) is list
                or layer.name not in _ERNIE_ROUTED_FP8_SCALE_NAMES
            ]
            return ModelWeightInfo(self.weights, filtered).to_quant_weight_info(
                quant_config
            )
        return super().to_quant_weight_info(quant_config)


class Ernie55Weight(DeepSeekV2Weight):
    """ERNIE-5.5-Flash target-model weight info."""

    _LAYER_PREFIX: str = "model.layers.{i}"

    def _process_meta(self, meta_dict, weight_keys):
        # ERNIE has no DSv2-style LoRA/aux flags to sniff; only the per-layer
        # schedule and expert geometry are needed.
        self.q_use_lora = False
        self.has_e_score_correction_bias = True
        ratios = list(self.model_config.attn_config.layer_compress_ratios)
        if len(ratios) < self._num_layers:
            ratios = ratios + [128] * (self._num_layers - len(ratios))
        self._compress_ratios = [int(r) for r in ratios[: self._num_layers]]
        ernie_cfg = self.model_config.ernie55_config or {}

        def _c(key, default):
            return ernie_cfg[key] if key in ernie_cfg else default

        self._first_k_dense = int(_c("first_k_dense_replace", 0) or 0)
        self._n_shared_experts = int(self.model_config.n_shared_experts)
        self._moe_latent_size = int(_c("moe_latent_size", 0) or 0)
        self._expert_weight_dtype = str(_c("expert_weight_dtype", "") or "")
        self._has_flashindexer = bool(_c("has_flashindexer", False))
        self._has_compressor = bool(_c("has_compressor", True))
        self._split_kv_b_ckpt = any(
            k.endswith(".self_attn.k_b_proj.weight") for k in (weight_keys or ())
        )
        if self._moe_latent_size == 0:
            raise ValueError("ERNIE-5.5 requires moe_latent_size > 0")

    def _compress_ratio(self, layer_id: int) -> int:
        if layer_id < 0 or layer_id >= len(self._compress_ratios):
            return 128
        return self._compress_ratios[layer_id]

    def _is_h_layer(self, layer_id: int) -> bool:
        return self._compress_ratio(layer_id) == 128

    def _key(self, suffix: str) -> str:
        return f"{self._LAYER_PREFIX}.{suffix}"

    def _ernie_attn_cfg(self) -> AttnConfig:
        return AttnConfig(
            hidden_size=self._hidden_size,
            size_per_head=self._size_per_head,
            head_num=self._head_num,
            head_num_kv=self._head_num_kv,
        )

    def _aw(
        self,
        name,
        ckpt_key: str,
        *,
        data_type=None,
        raw: bool = False,
        process=identity,
    ) -> AtomicWeight:
        key = ckpt_key if raw else self._key(ckpt_key)
        return AtomicWeight(
            name, [CkptWeightInfo(key, identity)], process, data_type=data_type
        )

    def _rows(self, rows, raw: bool = False) -> List[WeightModule]:
        """Build modules from ``(name, key[, dtype | _F8])`` rows."""
        cfg = self._ernie_attn_cfg()
        out: List[WeightModule] = []
        for name, key, *kind in rows:
            kind = kind[0] if kind else None
            if kind is _F8:
                ckpt = [CkptWeightInfo(key if raw else self._key(key), identity)]
                out.append(
                    AttnAtomicWeight(name, ckpt, identity, config=cfg, data_type=None)
                )
            else:
                out.append(self._aw(name, key, data_type=kind, raw=raw))
        return out

    def _ln_beta(self) -> AtomicWeight:
        return AtomicWeight(
            W.final_ln_beta, [], functools.partial(zeros, shape=[self._hidden_size])
        )

    def _build_hc(self, layer_id: int, hc_prefix: str = "") -> List[WeightModule]:
        """mHC hyper-connection tensors for both sublayers."""
        from rtp_llm.models_py.modules.ernie55.hc import HC_WEIGHT_KEYS

        return [
            self._aw(
                w_name, f"{hc_prefix}{sub}_hyper_connection.{leaf}", data_type=_F32
            )
            for sub, tag in (("self_attention", "attn"), ("mlp", "ffn"))
            for leaf, w_name in zip(
                ("alpha_pre", "alpha_post", "alpha_res", "bias", "mapping_proj.weight"),
                HC_WEIGHT_KEYS[tag],
            )
        ]

    def _build_d_attention(self, layer_id: int) -> List[WeightModule]:
        if self._split_kv_b_ckpt:
            kv_b_w = [
                AttnAtomicWeight(
                    ErnieW.ernie_attn_kv_b_w,
                    [
                        CkptWeightInfo(self._key(f"{_A}.k_b_proj.weight"), identity),
                        CkptWeightInfo(self._key(f"{_A}.v_b_proj.weight"), identity),
                    ],
                    concat_0,
                    config=self._ernie_attn_cfg(),
                )
            ]
        else:
            kv_b_w = self._rows(
                ((ErnieW.ernie_attn_kv_b_w, f"{_A}.kv_b_proj.weight", _F8),)
            )
        out = self._rows(_D_ATTN_PRE_ROWS) + kv_b_w + self._rows(_D_ATTN_POST_ROWS)
        if self._has_flashindexer:
            out += self._rows(_FLASHINDEXER_ROWS)
        return out

    def _build_latent_moe(self, layer_id: int) -> List[WeightModule]:
        moe_cfg = MoeConfig(
            expert_num=self.expert_num_, align_size=self._moe_align_size
        )
        out = self._rows(_LATENT_ROWS)
        is_mxfp4 = self._expert_weight_dtype == "mxfp4"
        w_dtype = torch.int8 if is_mxfp4 else torch.float8_e4m3fn
        s_dtype = torch.float8_e8m0fnu if is_mxfp4 else torch.float32
        for sub, w_name, s_name in _ROUTED_EXPERTS:
            for name, suffix, dtype in (
                (w_name, "weight", w_dtype),
                (s_name, "weight_scale_inv", s_dtype),
            ):
                ckpt = self._key(f"{_MOE}.experts.{{expert_id}}.{sub}.{suffix}")
                out.append(
                    MoeAtomicWeight(
                        name,
                        [CkptWeightInfo(ckpt, identity)],
                        stack_,
                        config=moe_cfg,
                        data_type=dtype,
                    )
                )
        if self._n_shared_experts > 0:
            out += self._rows(_SHARED_ROWS)
        return out

    def _get_hf_layer_weight_info(self, layer_id: int) -> List[WeightModule]:  # type: ignore[override]
        weights = self._rows(
            (
                (W.pre_ln_gamma, "input_layernorm.weight"),
                (W.post_ln_gamma, "post_attention_layernorm.weight"),
            )
        )
        if self._is_h_layer(layer_id):
            weights += self._rows(_H_ATTN_ROWS)
            if self._has_compressor:
                weights += self._rows(_COMPRESSOR_ROWS)
        else:
            weights += self._build_d_attention(layer_id)
        weights += self._build_hc(layer_id)
        if layer_id < self._first_k_dense:
            weights += self._rows(_DENSE_MLP_ROWS)
        else:
            weights += self._build_latent_moe(layer_id)
        return weights

    def _layer_weights(self) -> List[List[WeightModule]]:
        return [self._get_hf_layer_weight_info(i) for i in range(self._num_layers)]

    def _get_weight_info(self) -> ModelWeightInfo:
        weights = [
            *self._rows(
                (
                    (W.embedding, "model.embed_tokens.weight"),
                    (W.final_ln_gamma, "model.norm.weight"),
                ),
                raw=True,
            ),
            self._ln_beta(),
            *self._rows(
                (
                    (W.lm_head, "lm_head.weight"),
                    (
                        ErnieW.ernie_hc_head_base,
                        "model.mhc_contract.hc_head_base",
                        _F32,
                    ),
                    (ErnieW.ernie_hc_head_fn, "model.mhc_contract.hc_head_fn", _F32),
                    (
                        ErnieW.ernie_hc_head_scale,
                        "model.mhc_contract.hc_head_scale",
                        _F32,
                    ),
                    (ErnieW.ernie_multimax_ranges, "model.lm_head.multimax_ranges"),
                    (ErnieW.ernie_multimax_ts, "model.lm_head.multimax_ts"),
                ),
                raw=True,
            ),
        ]
        return Ernie55ModelWeightInfo(
            layer_weights=self._layer_weights(), weights=weights
        )


class Ernie55MtpWeight(Ernie55Weight):
    """ECHO MTP draft weight info.

    Reuses the per-layer builder against the materialized ECHO checkpoint entry
    ``model.layers.<mtp_layer_prefix>`` (a D + latent-MoE layer), with the mHC
    tensors under ``transformer_layer.`` and the MTP-only fusion tensors as globals.
    """

    def _process_meta(self, meta_dict, weight_keys):
        super()._process_meta(meta_dict, weight_keys)
        ernie = self.model_config.ernie55_config or {}
        self._mtp_layer_prefix = int(
            ernie["mtp_layer_prefix"] if "mtp_layer_prefix" in ernie else 0
        )
        use_dense_mtp = bool(
            ernie["use_dense_mtp"] if "use_dense_mtp" in ernie else False
        )
        self._first_k_dense = 1 if use_dense_mtp else 0
        self._has_flashindexer = False

    def _key(self, suffix: str) -> str:
        return f"model.layers.{self._mtp_layer_prefix}.{suffix}"

    def _get_hf_layer_weight_info(self, layer_id: int) -> List[WeightModule]:
        from rtp_llm.models_py.modules.ernie55.hc import HC_WEIGHT_KEYS

        # Replace the plain hc entries with the transformer_layer.* copies.
        plain_hc = {n for keys in HC_WEIGHT_KEYS.values() for n in keys}
        weights = super()._get_hf_layer_weight_info(layer_id)
        weights = [w for w in weights if w.name not in plain_hc]
        return weights + self._build_hc(layer_id, hc_prefix="transformer_layer.")

    def _get_weight_info(self) -> ModelWeightInfo:
        info = super()._get_weight_info()
        info.weights += self._rows(_MTP_ROWS)
        return info


class Ernie55DSparkWeight(Ernie55Weight):
    """ERNIE-5.5-Flash-Preview bundled DSpARK draft weight info."""

    _LAYER_PREFIX: str = "model.mtp.{i}"

    def _process_meta(self, meta_dict, weight_keys):
        super()._process_meta(meta_dict, weight_keys)
        self._first_k_dense = 0
        self._has_compressor = False
        self._has_flashindexer = False
        self._has_confidence_head = (
            not weight_keys
            or "model.mtp.confidence_head.projection.weight" in weight_keys
        )

    def _get_weight_info(self) -> ModelWeightInfo:
        weights = [
            *self._rows(
                (
                    (W.embedding, "model.embed_tokens.weight"),
                    (W.lm_head, "lm_head.weight"),
                    (W.final_ln_gamma, "model.mtp.norm.weight"),
                ),
                raw=True,
            ),
            self._ln_beta(),
            *self._rows(
                (
                    (
                        ErnieW.ernie_hc_head_base,
                        "model.mtp.mhc_contract.hc_head_base",
                        _F32,
                    ),
                    (
                        ErnieW.ernie_hc_head_fn,
                        "model.mtp.mhc_contract.hc_head_fn",
                        _F32,
                    ),
                    (
                        ErnieW.ernie_hc_head_scale,
                        "model.mtp.mhc_contract.hc_head_scale",
                        _F32,
                    ),
                    (W.dspark_multimax_ranges, "model.lm_head.multimax_ranges", _F32),
                    (W.dspark_multimax_ts, "model.lm_head.multimax_ts", _F32),
                    (W.dspark_hidden_norm_gamma, "model.mtp.feature_norm.weight"),
                    (
                        ErnieW.ernie_dspark_fc_w,
                        "model.mtp.feature_projection.weight",
                        _F8,
                    ),
                ),
                raw=True,
            ),
            self._aw(
                W.dspark_markov_w1,
                "model.mtp.markov_head.markov_w1.weight",
                data_type=_BF16,
                raw=True,
                process=transpose,
            ),
            self._aw(
                W.dspark_markov_w2,
                "model.mtp.markov_head.markov_w2.weight",
                data_type=_BF16,
                raw=True,
            ),
        ]
        if self._has_confidence_head:
            weights += self._rows(
                (
                    (
                        ErnieW.ernie_dspark_confidence_w,
                        "model.mtp.confidence_head.projection.weight",
                    ),
                ),
                raw=True,
            )
        return Ernie55ModelWeightInfo(
            layer_weights=self._layer_weights(), weights=weights
        )
