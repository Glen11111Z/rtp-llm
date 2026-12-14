"""Hy4-flash weight descriptors (target + DFLY draft checkpoint mapping)."""

import functools
from typing import List, Optional

import torch

from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight, MlaConfig
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    MoeAtomicWeight,
    MoeConfig,
)
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.models.hy4flash.kv_cache import hy4_cfg_compressed_indexer, hy4_opt
from rtp_llm.models.hy4flash.nvfp4_weight import (
    Hy4Nvfp4MoeWeight,
    Hy4OnlineFp8BlockWeight,
    _dequantize_block_fp8,
    is_hy4_hybrid_fp8,
    is_hy4_nvfp4_moe,
)
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    stack_,
    stack_moe_w1,
    transpose_slice_k,
    zeros,
)

_INDEXED_SPELINGS = ("indexed_attention", "deepseek_sparse_attention", "full")
_SLIDING_SPELINGS = ("sliding_attention", "sliding")
_F32 = torch.float32
_F8 = torch.float8_e4m3fn
_DFLY = "dfly_layers"
_PROJ3 = ("gate_proj", "down_proj", "up_proj")

_dequant_block_fp8_2d = _dequantize_block_fp8


def _hy4_kv_slice_v(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    t = ts[0].transpose(0, 1).view(lora_rank, head_num, nope_head_dim + v_head_dim)
    return t[:, :, nope_head_dim:].permute(1, 2, 0).contiguous()


def _hy4_dequant_kv_slice_k(ts: List[torch.Tensor], **dims) -> torch.Tensor:
    return transpose_slice_k([_dequant_block_fp8_2d(ts[0], ts[1])], **dims)


def _hy4_dequant_kv_slice_v(ts: List[torch.Tensor], **dims) -> torch.Tensor:
    return _hy4_kv_slice_v([_dequant_block_fp8_2d(ts[0], ts[1])], **dims)


class _Hy4DequantKvBAtomicWeight(MlaAttnAtomicWeight):
    """Load block-128 FP8 kv_b_proj + F32 scale, dequantizing before slicing."""

    def _load_raw_tensor(
        self, tensor_source, layer_id: Optional[int], device: str, load_config
    ):
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )

        def _load(info, dtype):
            return info.merge_fun(
                [
                    x.to(device)
                    for x in tensor_source.load_tensor(
                        info.tensor_name(layer_id), dtype
                    )
                ]
            )

        w_info, s_info = self.weights
        w_tensor, s_tensor = _load(w_info, convert_type), _load(s_info, _F32)
        out = self.process_fun([w_tensor, s_tensor]).to(device).to(convert_type)
        return {self.name: out}


def _layer_type(layer_types: list, layer_idx: int) -> str:
    name = str(layer_types[layer_idx])
    if name in _INDEXED_SPELINGS:
        return "indexed_attention"
    if name in _SLIDING_SPELINGS:
        return "sliding_attention"
    raise ValueError(f"hy_v4_flash: unknown layer_types[{layer_idx}] = {name!r}")


class Hy4FlashWeight(DeepSeekV2Weight):
    """Hy4 / Hy4-flash weight info (target model)."""

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        super()._process_meta(meta_dict, weight_keys)
        self.q_use_lora = True
        hy4 = dict(self.model_config.hy4_config or {})
        n = self._num_layers
        layer_types = hy4_opt(hy4, "layer_types") or ["sliding_attention"] * n
        wk = self._weight_keys = set(weight_keys or ())

        def has(*subs, backbone=False):
            return any(
                any(s in k for s in subs) and not (backbone and f".{_DFLY}." in k)
                for k in wk
            )

        self._is_indexed = [
            _layer_type(layer_types, i) == "indexed_attention" for i in range(n)
        ]
        raw_idx = hy4_opt(hy4, "indexer_types")
        self._has_own_indexer = (
            [
                self._is_indexed[i] and (i >= len(raw_idx) or str(raw_idx[i]) == "full")
                for i in range(n)
            ]
            if raw_idx
            else list(self._is_indexed)
        )
        self._swa_head_num = int(hy4_opt(hy4, "swa_num_attention_heads", 0)) or None
        if any(k.endswith(".weight_scale") and f"{k}_2" not in wk for k in wk):
            sfx = ".weight_scale"
        elif any(k.endswith("_scale_inv") for k in wk):
            sfx = ".weight_scale_inv"
        else:
            qc = hy4_opt(hy4, "quantization_config")
            qm = hy4_opt(qc, "quant_method", "") if type(qc) is dict else ""
            sfx = (
                ".weight_scale"
                if str(qm).lower() == "compressed-tensors"
                else ".weight_scale_inv"
            )
        self._scale_suffix = sfx

        def tri(pos, neg, default):
            return True if pos else (False if neg else default)

        self._use_compressed_indexer = tri(
            has("compressed_indexer"),
            has(".self_attn.indexer."),
            hy4_cfg_compressed_indexer(hy4),
        )
        latent_size = int(hy4_opt(hy4, "routed_expert_hidden_size") or 0)
        self._split_experts = tri(
            has(".mlp.experts.0."),
            has(".mlp.experts.gate_up_proj"),
            not self._use_compressed_indexer and not latent_size,
        )
        has_full = self._has_backbone_full_keys = has(
            ".self_attn.o_proj.weight", backbone=True
        )
        self._has_sandwich_norm = tri(
            has(
                "post_proj_norm", "post_fc2_norm", "combine_output_norm", backbone=True
            ),
            has_full,
            (
                bool(hy4["sandwich_norm"])
                if "sandwich_norm" in hy4
                else (
                    str(hy4_opt(hy4, "model_type") or "") == "hy_v4_flash"
                    or self._use_compressed_indexer
                )
            ),
        )
        self._has_routed_latent = tri(
            has("routed_expert_down_proj"), has_full, latent_size > 0
        )
        self._has_q_b_scale = tri(
            has(f".self_attn.q_b_proj{sfx}", backbone=True),
            has_full,
            sfx == ".weight_scale_inv",
        )
        s_pat, w_pat = (
            (f".mlp.experts.0.gate_proj{sfx}", ".mlp.experts.0.gate_proj.weight")
            if self._split_experts
            else (".mlp.experts.gate_up_proj_scale_inv", ".mlp.experts.gate_up_proj")
        )
        self._has_fp8_moe = tri(has(s_pat), has(w_pat), True)
        self._nvfp4_moe = is_hy4_nvfp4_moe(self._quant_config)
        self._hybrid_fp8 = is_hy4_hybrid_fp8(self._quant_config)
        self._has_nvfp4_moe = tri(
            any(k.endswith(".weight_scale_2") and ".mlp.experts." in k for k in wk),
            bool(wk),
            bool(self._nvfp4_moe and self._quant_config.is_quanted()),
        )
        self._has_kv_b_scale = has(f".self_attn.kv_b_proj{sfx}", backbone=True)

    def _key(self, suffix: str) -> str:
        return f"model.layers.{{i}}.{suffix}"

    def _ckpt(self, *rels: str) -> List[CkptWeightInfo]:
        return [CkptWeightInfo(self._key(rel), identity) for rel in rels]

    def _atomic(
        self,
        name: str,
        rel: str,
        cls=AtomicWeight,
        cfg=None,
        dtype=None,
        raw_key: bool = False,
    ) -> WeightModule:
        kw = {}
        if cfg is not None:
            kw["config"] = cfg
        if dtype is not None:
            kw["data_type"] = dtype
        key = rel if raw_key else self._key(rel)
        return cls(name, [CkptWeightInfo(key, identity)], identity, **kw)

    def _atoms(
        self, rows, cls=AtomicWeight, cfg=None, raw_key: bool = False
    ) -> List[WeightModule]:
        """Build atomic weights from ``(name, rel[, dtype])`` rows."""
        return [
            self._atomic(n, r, cls, cfg, *dt, raw_key=raw_key) for n, r, *dt in rows
        ]

    def _layer_norms(self) -> List[WeightModule]:
        return self._atoms(
            (
                (W.pre_ln_gamma, "input_layernorm.weight"),
                (W.post_ln_gamma, "post_attention_layernorm.weight"),
            )
        )

    def _linear_group(
        self,
        atomic_cls,
        weight_name: str,
        ckpt_rel: str,
        scale_name: str,
        has_scale: bool,
        config=None,
    ) -> List[WeightModule]:
        ckpt_w = self._ckpt(ckpt_rel)
        kw = {"config": config} if config is not None else {}
        stem = ckpt_rel[:-7] if ckpt_rel.endswith(".weight") else ckpt_rel
        scale_rel = f"{stem}{self._scale_suffix}"
        if self._hybrid_fp8:
            return [
                Hy4OnlineFp8BlockWeight(
                    atomic_cls(weight_name, ckpt_w, identity, **kw),
                    scale_name=scale_name,
                    quant_config=self._quant_config,
                    scale_ckpt_name=self._key(scale_rel) if has_scale else None,
                )
            ]
        out: List[WeightModule] = [
            atomic_cls(
                weight_name,
                ckpt_w,
                identity,
                data_type=_F8 if has_scale else None,
                **kw,
            )
        ]
        if has_scale:
            out.append(self._atomic(scale_name, scale_rel, dtype=_F32))
        return out

    def _build_kv_bc(
        self, cfg: MlaConfig, head_num: int, use_dequant_scale: bool
    ) -> List[WeightModule]:
        dim_kw = dict(
            head_num=head_num,
            nope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            lora_rank=self.kv_lora_rank,
        )
        if use_dequant_scale:
            infos = self._ckpt(
                "self_attn.kv_b_proj.weight", f"self_attn.kv_b_proj{self._scale_suffix}"
            )
            cls, fk, fv = (
                _Hy4DequantKvBAtomicWeight,
                _hy4_dequant_kv_slice_k,
                _hy4_dequant_kv_slice_v,
            )
        else:
            infos = self._ckpt("self_attn.kv_b_proj.weight")
            cls, fk, fv = MlaAttnAtomicWeight, transpose_slice_k, _hy4_kv_slice_v
        return [
            cls(name, infos, functools.partial(fn, **dim_kw), config=cfg)
            for name, fn in ((Hy4W.hy4_kv_kc, fk), (Hy4W.hy4_kv_vc, fv))
        ]

    def _head_num_for(self, layer_id: int) -> int:
        return (
            self._head_num
            if self._is_indexed[layer_id]
            else (self._swa_head_num or self._head_num)
        )

    def _mla_cfg(self, layer_id: int) -> MlaConfig:
        return MlaConfig(
            head_num=self._head_num_for(layer_id),
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            ope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            use_mla=True,
            q_use_lora=True,
        )

    def _build_hc(self, layer_id: int) -> List[WeightModule]:
        names = (
            Hy4W.hy4_hc_attn_fn,
            Hy4W.hy4_hc_attn_base,
            Hy4W.hy4_hc_attn_scale,
            Hy4W.hy4_hc_ffn_fn,
            Hy4W.hy4_hc_ffn_base,
            Hy4W.hy4_hc_ffn_scale,
        )
        rels = (
            f"hc_{sub}_layer.hc_pre.hc_{leaf}"
            for sub in ("attn", "mlp")
            for leaf in ("fn", "base", "scale")
        )
        return self._atoms(
            ((n, r, _F32) for n, r in zip(names, rels)),
            MlaAttnAtomicWeight,
            self._mla_cfg(layer_id),
        )

    def _build_indexer(self, layer_id: int) -> List[WeightModule]:
        if not self._use_compressed_indexer:
            rows = (
                (Hy4W.hy4_indexer_wq, "self_attn.indexer.wq_b.weight"),
                (Hy4W.hy4_indexer_wk, "self_attn.indexer.wk.weight"),
                (Hy4W.hy4_indexer_key_norm, "self_attn.indexer.k_norm.weight"),
                (Hy4W.hy4_indexer_key_norm_b, "self_attn.indexer.k_norm.bias"),
                (Hy4W.hy4_indexer_head_w, "self_attn.indexer.weights_proj.weight"),
            )
        else:
            p = "self_attn.compressed_indexer"
            rows = (
                (Hy4W.hy4_indexer_wq, f"{p}.query_projection.weight"),
                (Hy4W.hy4_indexer_head_w, f"{p}.head_weight_projection.weight"),
                (Hy4W.hy4_indexer_wk, f"{p}.token_key_projection.weight"),
                (Hy4W.hy4_indexer_token_norm, f"{p}.token_key_norm.weight"),
                (Hy4W.hy4_indexer_key_norm, f"{p}.key_norm.weight"),
                (Hy4W.hy4_indexer_ape, f"{p}.intra_group_ape", _F32),
                (Hy4W.hy4_indexer_kv_proj, f"{p}.key_value_projection.weight", _F32),
                (Hy4W.hy4_indexer_kgate, f"{p}.key_gate_projection.weight", _F32),
            )
        return self._atoms(rows, MlaAttnAtomicWeight, self._mla_cfg(layer_id))

    def _has_layer_scale(self, layer_id: int, proj: str, default: bool) -> bool:
        if layer_id == 0:
            return False
        if self._has_backbone_full_keys:
            return (
                f"model.layers.{layer_id}.self_attn.{proj}{self._scale_suffix}"
                in self._weight_keys
            )
        return default

    def _build_attn_common(
        self, layer_id: int, q_a_s: str, kv_a_s: str, has: dict
    ) -> List[WeightModule]:
        """``has`` flags: q_a/q_b/kv_a/kv_b/gate/o scales and post (post_proj_norm)."""
        cfg = self._mla_cfg(layer_id)
        a = "self_attn"

        def lin(wn, rel, sn, flag):
            return self._linear_group(MlaAttnAtomicWeight, wn, rel, sn, flag, cfg)

        def norm(name, rel, *dt):
            return self._atoms(((name, rel, *dt),), MlaAttnAtomicWeight, cfg)

        weights = [
            *lin(Hy4W.hy4_q_a_w, f"{a}.q_a_proj.weight", q_a_s, has["q_a"]),
            *norm(W.mla_q_a_ln_gamma, f"{a}.q_a_layernorm.weight"),
            *lin(Hy4W.hy4_q_b_w, f"{a}.q_b_proj.weight", Hy4W.hy4_q_b_s, has["q_b"]),
            *lin(
                Hy4W.hy4_kv_a_w, f"{a}.kv_a_proj_with_mqa.weight", kv_a_s, has["kv_a"]
            ),
            *norm(W.mla_kv_a_ln_gamma, f"{a}.kv_a_layernorm.weight"),
            *self._build_kv_bc(cfg, self._head_num_for(layer_id), has["kv_b"]),
            *lin(
                Hy4W.hy4_gate_w, f"{a}.linear_gate.weight", Hy4W.hy4_gate_s, has["gate"]
            ),
            *lin(Hy4W.hy4_o_w, f"{a}.o_proj.weight", Hy4W.hy4_o_s, has["o"]),
        ]
        if has["post"]:
            weights += norm(Hy4W.hy4_post_proj_norm, f"{a}.post_proj_norm.weight")
        return weights + norm(Hy4W.hy4_attn_sink, f"{a}.learnable_sink_param", _F32)

    def _build_attn(self, layer_id: int) -> List[WeightModule]:
        def scale(proj, default=True):
            return self._has_layer_scale(layer_id, proj, default)

        return self._build_attn_common(
            layer_id,
            Hy4W.hy4_q_a_s,
            Hy4W.hy4_kv_a_s,
            {
                "q_a": self._hybrid_fp8 and scale("q_a_proj", False),
                "q_b": scale("q_b_proj", self._has_q_b_scale),
                "kv_a": self._hybrid_fp8 and scale("kv_a_proj_with_mqa", False),
                "kv_b": self._has_kv_b_scale,
                "gate": scale("linear_gate"),
                "o": scale("o_proj"),
                "post": self._has_sandwich_norm,
            },
        )

    def _build_dense_ffn_common(
        self, s_names, has_scale_fn, include_post_fc2: bool
    ) -> List[WeightModule]:
        ffn_cfg = FfnConfig(align_size=self._align_size, is_gated_activation=True)
        weights: List[WeightModule] = []
        for w_name, s_name, proj in zip(
            (Hy4W.hy4_dense_w1, Hy4W.hy4_dense_w2, Hy4W.hy4_dense_w3), s_names, _PROJ3
        ):
            weights += self._linear_group(
                FfnAtomicWeight,
                w_name,
                f"mlp.{proj}.weight",
                s_name,
                has_scale_fn(proj),
                ffn_cfg,
            )
        if include_post_fc2:
            weights += self._atoms(
                ((Hy4W.hy4_post_fc2_norm, "mlp.post_fc2_norm.weight"),)
            )
        return weights

    def _build_dense_ffn(self, layer_id: int) -> List[WeightModule]:
        return self._build_dense_ffn_common(
            (Hy4W.hy4_dense_s1, Hy4W.hy4_dense_s2, Hy4W.hy4_dense_s3),
            lambda p: self._hybrid_fp8
            and f"model.layers.{layer_id}.mlp.{p}{self._scale_suffix}"
            in self._weight_keys,
            self._has_sandwich_norm,
        )

    def _build_moe(self, layer_id: int) -> List[WeightModule]:
        moe_cfg = MoeConfig(
            expert_num=self.model_config.expert_num,
            align_size=self._align_size,
            routed_scaling_factor=self.model_config.routed_scaling_factor,
        )
        weights = self._atoms(
            ((W.moe_gate, "mlp.gate.weight", _F32),), MoeAtomicWeight, moe_cfg
        )
        expert_dtype = None if self._nvfp4_moe or not self._has_fp8_moe else _F8
        routed_specs = (
            (
                Hy4W.hy4_moe_gate_up_w,
                Hy4W.hy4_moe_gate_up_s,
                Hy4W.hy4_moe_gate_up_s2,
                Hy4W.hy4_moe_gate_up_i_s,
                ("gate_proj", "up_proj"),
                "gate_up_proj",
                stack_moe_w1,
            ),
            (
                Hy4W.hy4_moe_down_w,
                Hy4W.hy4_moe_down_s,
                Hy4W.hy4_moe_down_s2,
                Hy4W.hy4_moe_down_i_s,
                ("down_proj",),
                "down_proj",
                stack_,
            ),
        )
        for dst_w, dst_s, dst_s2, dst_is, split_projs, stack_proj, fn in routed_specs:
            if self._split_experts:
                exp = "mlp.experts.{expert_id}"
                k_infos = self._ckpt(*(f"{exp}.{p}.weight" for p in split_projs))
                s_infos = self._ckpt(
                    *(f"{exp}.{p}{self._scale_suffix}" for p in split_projs)
                )
                k_fn, is_stacked = fn, False
            else:
                k_infos = self._ckpt(f"mlp.experts.{stack_proj}")
                s_infos = self._ckpt(f"mlp.experts.{stack_proj}_scale_inv")
                k_fn, is_stacked = stack_, True
            kernel = MoeAtomicWeight(
                dst_w,
                k_infos,
                k_fn,
                config=moe_cfg,
                data_type=expert_dtype,
                stacked_ckpt_keys=is_stacked,
            )
            if self._nvfp4_moe:
                weights.append(
                    Hy4Nvfp4MoeWeight(
                        kernel,
                        scale_name=dst_s,
                        scale_2_name=dst_s2,
                        input_scale_name=dst_is,
                        quant_config=self._quant_config,
                        prequant_nvfp4=self._has_nvfp4_moe,
                        source_fp8_scale_ckpts=s_infos if self._has_fp8_moe else (),
                    )
                )
                continue
            weights.append(kernel)
            if self._has_fp8_moe:
                weights.append(
                    AtomicWeight(dst_s, s_infos, identity, data_type=_F32)
                    if is_stacked
                    else MoeAtomicWeight(
                        dst_s,
                        s_infos,
                        k_fn,
                        config=moe_cfg,
                        data_type=_F32,
                        stacked_ckpt_keys=False,
                    )
                )
        if self.model_config.n_shared_experts > 0:
            ffn_cfg = FfnConfig(align_size=self._align_size, is_gated_activation=True)
            for wn, sn, proj in zip(
                (Hy4W.hy4_shared_w1, Hy4W.hy4_shared_w2, Hy4W.hy4_shared_w3),
                (Hy4W.hy4_shared_s1, Hy4W.hy4_shared_s2, Hy4W.hy4_shared_s3),
                _PROJ3,
            ):
                weights += self._linear_group(
                    FfnAtomicWeight,
                    wn,
                    f"mlp.shared_experts.{proj}.weight",
                    sn,
                    False,
                    ffn_cfg,
                )
        if self._has_routed_latent:
            for wn, sn, rel in (
                (
                    Hy4W.hy4_routed_expert_down_w,
                    Hy4W.hy4_routed_expert_down_s,
                    "mlp.routed_expert_down_proj.weight",
                ),
                (
                    Hy4W.hy4_routed_expert_up_w,
                    Hy4W.hy4_routed_expert_up_s,
                    "mlp.routed_expert_up_proj.weight",
                ),
            ):
                weights += self._linear_group(AtomicWeight, wn, rel, sn, False)
        if self._has_sandwich_norm:
            weights += self._atoms(
                ((Hy4W.hy4_moe_norm, "mlp.combine_output_norm.weight"),)
            )
        if self.has_e_score_correction_bias:
            weights += self._atoms(
                ((W.e_score_correction_b, "mlp.gate.e_score_correction_bias", _F32),)
            )
        return weights

    def _get_hf_layer_weight_info(self, layer_id: int):
        layer_weights = self._layer_norms()
        layer_weights += self._build_hc(layer_id)
        layer_weights += self._build_attn(layer_id)
        if self._has_own_indexer[layer_id]:
            layer_weights += self._build_indexer(layer_id)
        layer_weights += (
            self._build_moe(layer_id)
            if layer_id in self.model_config.moe_layer_index
            else self._build_dense_ffn(layer_id)
        )
        return layer_weights

    def _ln_beta(self) -> AtomicWeight:
        return AtomicWeight(
            W.final_ln_beta, [], functools.partial(zeros, shape=[self._hidden_size])
        )

    def _layer_weights(self) -> List[list]:
        return [self._get_hf_layer_weight_info(i) for i in range(self._num_layers)]

    def _get_weight_info(self):
        weights = [
            *self._atoms(
                (
                    (W.embedding, "model.embed_tokens.weight"),
                    (W.final_ln_gamma, "model.norm.weight"),
                ),
                raw_key=True,
            ),
            self._ln_beta(),
            *self._atoms(((W.lm_head, "lm_head.weight"),), raw_key=True),
            *self._atoms(
                (
                    (Hy4W.hy4_hc_head_fn, "model.hc_head.hc_head_fn", _F32),
                    (Hy4W.hy4_hc_head_base, "model.hc_head.hc_head_base", _F32),
                    (Hy4W.hy4_hc_head_scale, "model.hc_head.hc_head_scale", _F32),
                ),
                raw_key=True,
            ),
        ]
        return ModelWeightInfo(layer_weights=self._layer_weights(), weights=weights)


class Hy4FlashDflyWeight(Hy4FlashWeight):
    """DFLY draft weight info (``model.dfly_layers.{0..4}.*``)."""

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        super()._process_meta(meta_dict, weight_keys)
        self._is_indexed = [True] * self._num_layers
        self._has_own_indexer = [False] * self._num_layers
        sfx = self._scale_suffix
        is_ct = sfx == ".weight_scale"
        has_full = any(
            f"{_DFLY}.0.self_attn.o_proj.weight" in k for k in self._weight_keys
        )
        a = f"{_DFLY}.0.self_attn"
        # (flag, checkpoint-key substring, fallback when the ckpt gives no hint)
        probes = (
            ("post", f"{a}.post_proj_norm", self._has_sandwich_norm),
            ("q_a", f"{a}.q_a_proj{sfx}", is_ct),
            ("q_b", f"{a}.q_b_proj{sfx}", True),
            ("kv_a", f"{a}.kv_a_proj_with_mqa{sfx}", is_ct),
            ("kv_b", f"{a}.kv_b_proj{sfx}", is_ct),
            ("gate", f"{a}.linear_gate{sfx}", True),
            ("o", f"{a}.o_proj{sfx}", True),
            ("mlp", f"{_DFLY}.0.mlp.gate_proj{sfx}", True),
            ("corr", f"{_DFLY}.hidden_correction.gate_proj{sfx}", is_ct),
        )
        self._dfly = {
            flag: (
                True
                if any(sub in k for k in self._weight_keys)
                else (False if has_full else fallback)
            )
            for flag, sub, fallback in probes
        }

    def _key(self, suffix: str) -> str:
        return f"model.{_DFLY}.{{i}}.{suffix}"

    def _get_hf_layer_weight_info(self, layer_id: int):
        weights = self._layer_norms()
        weights += self._build_attn_common(
            layer_id, Hy4W.hy4_dfly_q_a_s, Hy4W.hy4_dfly_kv_a_s, self._dfly
        )
        weights += self._build_dense_ffn_common(
            (Hy4W.hy4_dfly_dense_s1, Hy4W.hy4_dfly_dense_s2, Hy4W.hy4_dfly_dense_s3),
            lambda _: self._dfly["mlp"],
            False,
        )
        return weights

    def _get_weight_info(self):
        g = f"model.{_DFLY}"
        markov = functools.partial(zeros, shape=[int(self.model_config.vocab_size), 1])
        corr = self._dfly["corr"]
        weights = [
            *self._atoms(
                (
                    (W.embedding, "model.embed_tokens.weight"),
                    (W.lm_head, "lm_head.weight"),
                    (W.final_ln_gamma, f"{g}.final_norm.weight"),
                ),
                raw_key=True,
            ),
            self._ln_beta(),
            AtomicWeight(W.dspark_markov_w1, [], markov, data_type=torch.bfloat16),
            AtomicWeight(W.dspark_markov_w2, [], markov, data_type=torch.bfloat16),
            *self._atoms(
                (
                    (Hy4W.hy4_dfly_fusion_eh_proj, f"{g}.mtp_fusion.eh_proj.weight"),
                    (Hy4W.hy4_dfly_fusion_enorm, f"{g}.mtp_fusion.enorm.weight"),
                    (Hy4W.hy4_dfly_fusion_hnorm, f"{g}.mtp_fusion.hnorm.weight"),
                    (Hy4W.hy4_dfly_fusion_gate, f"{g}.mtp_fusion.gate"),
                ),
                raw_key=True,
            ),
        ]
        for wn, sn, proj in (
            (Hy4W.hy4_dfly_corr_gate, Hy4W.hy4_dfly_corr_gate_s, "gate_proj"),
            (Hy4W.hy4_dfly_corr_up, Hy4W.hy4_dfly_corr_up_s, "up_proj"),
            (Hy4W.hy4_dfly_corr_down, Hy4W.hy4_dfly_corr_down_s, "down_proj"),
        ):
            rel = f"{g}.hidden_correction.{proj}"
            weights += self._atoms(
                ((wn, f"{rel}.weight", _F8),) if corr else ((wn, f"{rel}.weight"),),
                raw_key=True,
            )
            if corr:
                weights += self._atoms(
                    ((sn, f"{rel}{self._scale_suffix}", _F32),), raw_key=True
                )
        weights += self._atoms(
            (
                (
                    Hy4W.hy4_dfly_corr_hidden_norm,
                    f"{g}.hidden_correction.hidden_norm.weight",
                ),
                (
                    Hy4W.hy4_dfly_corr_embed_norm,
                    f"{g}.hidden_correction.embed_norm.weight",
                ),
                (Hy4W.hy4_dfly_conf_w, f"{g}.confidence_head.proj.weight"),
                (Hy4W.hy4_dfly_conf_b, f"{g}.confidence_head.proj.bias"),
            ),
            raw_key=True,
        )
        return ModelWeightInfo(layer_weights=self._layer_weights(), weights=weights)
