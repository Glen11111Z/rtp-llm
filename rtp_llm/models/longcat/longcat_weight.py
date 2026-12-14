import functools
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight, MlaConfig
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    FfnWeight,
    MoeAtomicWeight,
    MoeConfig,
    MoeWeight,
    w13_func_wrap,
)
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.models.longcat.longcat import cfg_opt
from rtp_llm.models.longcat.weight_keys import LongCatW
from rtp_llm.ops import ParallelismConfig
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0_tranpose,
    identity,
    mla_pad_t,
    stack_,
    stack_moe_w1,
    transpose,
    transpose_pad,
    transpose_slice_k,
    transpose_slice_v,
    zeros,
)


def _register_longcat_fp8_aliases() -> None:
    from rtp_llm.model_loader.dynamic_fp8_quant_weight import (
        LoadQuantDynamicPerTensorFp8Weight,
    )
    from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight
    from rtp_llm.utils.model_weight import (
        ffn_sp_0,
        ffn_sp_neg1,
        sp_0,
        sp_0_w13,
        sp_id,
        sp_neg1,
    )

    per_block_aliases = (
        (LongCatW.lc_attn1_o_w, W.attn_o_w, LongCatW.lc_attn1_o_s, sp_neg1, sp_neg1),
        (
            LongCatW.lc_attn1_fusedqkrope_w,
            W.mla_fusedqkrope_w,
            LongCatW.lc_attn1_fusedqkrope_s,
            sp_id,
            sp_id,
        ),
        (LongCatW.lc_attn1_q_b_w, W.mla_q_b_w, LongCatW.lc_attn1_q_b_s, sp_0, sp_0),
        (LongCatW.lc_attn1_kv_b_w, W.mla_kv_b_w, LongCatW.lc_attn1_kv_b_s, sp_0, sp_0),
        (LongCatW.lc_attn1_kc, W.mla_kc, None, sp_0, None),
        (LongCatW.lc_attn1_vc, W.mla_vc, None, sp_0, None),
        (LongCatW.lc_ffn1_w1, W.ffn_w1, LongCatW.lc_ffn1_s1, ffn_sp_0, ffn_sp_0),
        (LongCatW.lc_ffn1_w3, W.ffn_w3, LongCatW.lc_ffn1_s3, ffn_sp_0, ffn_sp_0),
        (LongCatW.lc_ffn1_w13, W.ffn_w13, LongCatW.lc_ffn1_s13, sp_0_w13, sp_0_w13),
        (LongCatW.lc_ffn1_w2, W.ffn_w2, LongCatW.lc_ffn1_s2, ffn_sp_neg1, ffn_sp_neg1),
    )
    for alias_w, canonical_w, alias_s, sw, ss in per_block_aliases:
        PerBlockFp8Weight.register_weight_alias(
            alias_w, canonical_w, alias_s, tp_strategy_w=sw, tp_strategy_s=ss
        )
        if alias_s is not None:
            LoadQuantDynamicPerTensorFp8Weight.register_weight_alias(
                alias_w, canonical_w, alias_s, tp_strategy_w=sw, tp_strategy_s=sp_id
            )


_register_longcat_fp8_aliases()


_FASTSAFETENSORS_SINGLE_TENSOR_CAP_BYTES = 3 * 1024 * 1024 * 1024
# MLA lane weight keys: (pre_ln, post_ln, o, kv_b, kv_a_ln, q_b, q_a_ln, fused_qkrope, kc, vc).
_LANE0_KEYS = (
    W.pre_ln_gamma,
    W.post_ln_gamma,
    W.attn_o_w,
    W.mla_kv_b_w,
    W.mla_kv_a_ln_gamma,
    W.mla_q_b_w,
    W.mla_q_a_ln_gamma,
    W.mla_fusedqkrope_w,
    W.mla_kc,
    W.mla_vc,
)
_LANE1_KEYS = (
    LongCatW.lc_pre_ln1_gamma,
    LongCatW.lc_post_ln1_gamma,
    LongCatW.lc_attn1_o_w,
    LongCatW.lc_attn1_kv_b_w,
    LongCatW.lc_attn1_kv_a_ln_gamma,
    LongCatW.lc_attn1_q_b_w,
    LongCatW.lc_attn1_q_a_ln_gamma,
    LongCatW.lc_attn1_fusedqkrope_w,
    LongCatW.lc_attn1_kc,
    LongCatW.lc_attn1_vc,
)


def _ckpt(*names: str) -> List[CkptWeightInfo]:
    return [CkptWeightInfo(name, identity) for name in names]


class _OversizedSafeAtomicWeight(AtomicWeight):
    """AtomicWeight that bypasses fastsafetensors 4 GiB single-tensor caps via direct/sliced reads."""

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        process_fun=identity,
        data_type: Optional[torch.dtype] = None,
        vocab_slice: Optional[int] = None,
        allow_rank0_broadcast: bool = False,
        **kwargs,
    ) -> None:
        self._vocab_slice = vocab_slice
        self._allow_rank0_broadcast = allow_rank0_broadcast
        super().__init__(
            name, weights, process_fun=process_fun, data_type=data_type, **kwargs
        )

    def create_from(self, *args, **kwargs) -> "_OversizedSafeAtomicWeight":
        kwargs.setdefault("vocab_slice", self._vocab_slice)
        kwargs.setdefault("allow_rank0_broadcast", self._allow_rank0_broadcast)
        return _OversizedSafeAtomicWeight(*args, **kwargs)

    def _has_oversized_tensor(self, load_config: LoadConfig) -> bool:
        db = load_config.database
        if db is None:
            return False
        for ckpt_w in self.weights:
            tname = ckpt_w.tensor_name(None)
            if not db.has_tensor(tname):
                continue
            try:
                numel = math.prod(int(dim) for dim in db.get_tensor_shape(tname))
                if numel * 2 >= _FASTSAFETENSORS_SINGLE_TENSOR_CAP_BYTES:
                    return True
            except Exception:
                continue
        return False

    def get_tensor_names(self, layer_id, load_config) -> set[str]:
        if layer_id is None and self._has_oversized_tensor(load_config):
            return set()
        return super().get_tensor_names(layer_id, load_config)

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ):
        db = None
        if self._vocab_slice is not None and layer_id is None:
            db = tensor_source.get_safetensor_database()
        if db is None:
            return super()._load_raw_tensor(
                tensor_source, layer_id, device, load_config
            )
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )
        target_dev = torch.device(device)
        is_dist = dist.is_initialized() and dist.get_world_size() > 1
        bcast_backend = dist.get_backend() if is_dist else ""
        can_bcast = (
            self._allow_rank0_broadcast
            and is_dist
            and (target_dev.type, bcast_backend) in (("cuda", "nccl"), ("cpu", "gloo"))
        )
        world_rank = dist.get_rank() if can_bcast else 0
        parts = []
        for ckpt_w in self.weights:
            name = ckpt_w.tensor_name(layer_id)
            shape = db.get_tensor_shape(name) if db.has_tensor(name) else ()
            if len(shape) < 1 or int(shape[0]) <= self._vocab_slice:
                loaded = tensor_source.load_tensor(name, convert_type)
                parts.append(ckpt_w.merge_fun([x.to(device) for x in loaded]))
                continue
            expected_shape = (self._vocab_slice, *(int(d) for d in shape[1:]))
            if can_bcast and world_rank != 0:
                sliced_dev = torch.empty(
                    expected_shape, dtype=convert_type, device=target_dev
                )
            else:
                sliced = db.load_tensor_slice(
                    name, (slice(0, self._vocab_slice), slice(None)), convert_type
                )
                sliced_dev = sliced.to(device=target_dev, dtype=convert_type)
                if can_bcast:
                    sliced_dev = sliced_dev.contiguous()
                    if tuple(sliced_dev.shape) != expected_shape:
                        raise ValueError(
                            f"{name} slice shape {tuple(sliced_dev.shape)} != {expected_shape}"
                        )
            if can_bcast:
                dist.broadcast(sliced_dev, src=0)
            parts.append(ckpt_w.merge_fun([sliced_dev]))
        return {
            self.name: self.process_fun(parts).to(device=device, dtype=convert_type)
        }


def slice_vocab(ts: List[torch.Tensor], vocab_size: int) -> torch.Tensor:
    """Slice padded checkpoint vocab matrices down to configured vocab_size."""
    t = ts[0]
    return t[:vocab_size].contiguous() if t.shape[0] > vocab_size else t


def concat_oe_embeds(ts: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-head Over-Embedding tables along vocab dim."""
    return torch.cat(ts, dim=0).contiguous()


def stack_oe_projs(ts: List[torch.Tensor]) -> torch.Tensor:
    """Stack [H, oe_dim] Linear projection weights into [N_grams, oe_dim, H] for bmm."""
    return torch.stack([t.transpose(0, 1) for t in ts], dim=0).contiguous()


def fix_merge_lc_w13(
    sub_weight_dict: Dict[str, FfnAtomicWeight]
) -> Dict[str, FfnAtomicWeight]:
    """Merge Lane-1 gate (lc_ffn1_w1) and up (lc_ffn1_w3) weights into lc_ffn1_w13."""
    origin_w1 = sub_weight_dict.pop(LongCatW.lc_ffn1_w1)
    origin_w3 = sub_weight_dict.pop(LongCatW.lc_ffn1_w3)
    sub_weight_dict[LongCatW.lc_ffn1_w13] = FfnAtomicWeight(
        name=LongCatW.lc_ffn1_w13,
        weights=origin_w1.weights + origin_w3.weights,
        process_fun=functools.partial(
            w13_func_wrap, origin_w1=origin_w1, origin_w3=origin_w3
        ),
        data_type=origin_w1.data_type,
        config=origin_w1.config,
    )
    return sub_weight_dict


class LongCatFfn1Weight(FfnWeight):
    """FfnWeight variant for LongCat-2.5 mlps.1 merging lc_ffn1_w1/w3 into lc_ffn1_w13."""

    def __init__(
        self,
        sub_weights: List[FfnAtomicWeight],
        config: FfnConfig,
        *args,
        **kwargs,
    ):
        sub_weight_dict = {sub_weight.name: sub_weight for sub_weight in sub_weights}
        if (
            LongCatW.lc_ffn1_w1 in sub_weight_dict
            and LongCatW.lc_ffn1_w3 in sub_weight_dict
        ):
            self.origin_w1 = sub_weight_dict[LongCatW.lc_ffn1_w1]
            self.origin_w3 = sub_weight_dict[LongCatW.lc_ffn1_w3]
            sub_weight_dict = fix_merge_lc_w13(sub_weight_dict)
        super().__init__(list(sub_weight_dict.values()), config=config, *args, **kwargs)
        self.w13 = cfg_opt(self.sub_weights, LongCatW.lc_ffn1_w13)
        self.w2 = cfg_opt(self.sub_weights, LongCatW.lc_ffn1_w2)


class LongCat25Weight(DeepSeekV2Weight):
    """LongCat-2.5 weight loader supporting dual-lane ScMoE, zero experts, and OE."""

    q_use_lora = True
    has_e_score_correction_bias = True

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        *args,
        **kwargs,
    ):
        super().__init__(model_config, parallelism_config, *args, **kwargs)
        self.world_rank = int(parallelism_config.world_rank)
        self.world_size = int(parallelism_config.world_size)
        extra = self.model_config.longcat_extra_config or {}
        self.has_lane1 = bool(cfg_opt(extra, "use_scmoe", False))
        self.has_oe = bool(cfg_opt(extra, "enable_over_embedding", False))
        oe_neighbor = int(cfg_opt(extra, "oe_neighbor_num", 5))
        oe_split = int(cfg_opt(extra, "oe_split_num", 4))
        self.oe_num = max(1, (oe_neighbor - 1) * oe_split)
        self._reset_oe_placement()

    def _reset_oe_placement(self) -> None:
        self.oe_cpu_offload = False
        self.oe_gpu_shard = False
        self._defer_oe_gpu_shard_load = False
        self.offloaded_oe_ckpt_keys: List[str] = []

    def _process_meta(self, meta_dict, weight_keys):
        self.q_use_lora = True
        self.has_e_score_correction_bias = True
        if not any(k.startswith("model.layers.") for k in weight_keys):
            return
        extra = self.model_config.longcat_extra_config or {}
        self.has_lane1 = any("self_attn.1." in k for k in weight_keys)
        self.has_oe = bool(cfg_opt(extra, "enable_over_embedding", False)) and any(
            "oe_embed_tokens0." in k for k in weight_keys
        )
        self._reset_oe_placement()
        if not self.has_oe:
            return
        from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
            _OE_AUTO_QUANT_THRESHOLD_BYTES,
            resolve_oe_placement,
        )

        oe_ratio = float(cfg_opt(extra, "oe_vocab_size_ratio", 0.0))
        oe_dim = int(cfg_opt(extra, "oe_embed_dim", 512) or 512)
        est_bytes = (
            int(self.model_config.vocab_size * oe_ratio) * oe_dim * 2 * self.oe_num
        )
        self.oe_cpu_offload, self.oe_gpu_shard = resolve_oe_placement(
            world_size=self.world_size,
            oe_num=self.oe_num,
            est_table_bytes=est_bytes,
        )
        ckpt_path = self.model_config.ckpt_path or ""
        has_index_json = bool(
            ckpt_path
            and os.path.isfile(os.path.join(ckpt_path, "model.safetensors.index.json"))
        )
        if (
            self.oe_gpu_shard
            and est_bytes > _OE_AUTO_QUANT_THRESHOLD_BYTES
            and has_index_json
        ):
            self._defer_oe_gpu_shard_load = True
        if self.oe_cpu_offload or self._defer_oe_gpu_shard_load:
            self.offloaded_oe_ckpt_keys = [
                f"model.oe_embed_tokens{j}.weight" for j in range(self.oe_num)
            ]

    def _attn_prefix(self) -> str:
        return "model.layers.{i}.self_attn.0"

    def _build_mla_lane_weights(
        self,
        prefix: str,
        attn_config: MlaConfig,
        include_indexer: bool,
        *,
        pre_ln_ckpt: str,
        post_ln_ckpt: str,
        keys: Tuple[str, ...],
    ) -> List[WeightModule]:
        pre_ln, post_ln, o_w, kv_b_w, kv_a_ln, q_b_w, q_a_ln, fused, kc, vc = keys
        attn_cfg = self.model_config.attn_config

        def mla(key, names, fn=identity, **kw) -> MlaAttnAtomicWeight:
            return MlaAttnAtomicWeight(key, _ckpt(*names), fn, **kw)

        kv_b = f"{prefix}.kv_b_proj.weight"
        weights: List[WeightModule] = [
            AtomicWeight(pre_ln, _ckpt(pre_ln_ckpt), identity),
            mla(
                o_w,
                [f"{prefix}.o_proj.weight"],
                functools.partial(
                    mla_pad_t,
                    head_num=self._head_num,
                    nope_head_dim=self.v_head_dim,
                    rope_head_dim=0,
                ),
                config=attn_config,
            ),
            mla(post_ln, [post_ln_ckpt], config=attn_config),
            mla(kv_b_w, [kv_b], transpose, config=attn_config),
            mla(kv_a_ln, [f"{prefix}.kv_a_layernorm.weight"], config=attn_config),
            mla(q_b_w, [f"{prefix}.q_b_proj.weight"], transpose, config=attn_config),
            mla(q_a_ln, [f"{prefix}.q_a_layernorm.weight"], config=attn_config),
            mla(
                fused,
                [f"{prefix}.q_a_proj.weight", f"{prefix}.kv_a_proj_with_mqa.weight"],
                concat_0_tranpose,
                config=attn_config,
            ),
        ]
        if include_indexer and attn_cfg.is_sparse:
            idx = f"{prefix}.indexer"
            weights += [
                mla(W.mla_indexer_qb_w, [f"{idx}.wq_b.weight"], transpose),
                mla(W.mla_indexer_k_w, [f"{idx}.wk.weight"], transpose),
                AtomicWeight(
                    W.mla_indexer_k_norm_w, _ckpt(f"{idx}.k_norm.weight"), identity
                ),
                AtomicWeight(
                    W.mla_indexer_k_norm_b,
                    [],
                    functools.partial(zeros, shape=[attn_cfg.indexer_head_dim]),
                ),
                AtomicWeight(
                    W.mla_indexer_weights_proj_w,
                    _ckpt(f"{idx}.weights_proj.weight"),
                    transpose,
                    data_type=torch.float32,
                ),
            ]
        if attn_cfg.use_mla:
            for key, fn in ((kc, transpose_slice_k), (vc, transpose_slice_v)):
                weights.append(
                    mla(
                        key,
                        [kv_b],
                        functools.partial(
                            fn,
                            head_num=self._head_num,
                            nope_head_dim=self.nope_head_dim,
                            v_head_dim=self.v_head_dim,
                            lora_rank=self.kv_lora_rank,
                        ),
                        config=attn_config,
                    )
                )
        return weights

    def _vocab_weight(
        self, name: str, weights: List[CkptWeightInfo], data_type=None
    ) -> _OversizedSafeAtomicWeight:
        vocab_size = self.model_config.vocab_size
        return _OversizedSafeAtomicWeight(
            name,
            weights,
            functools.partial(slice_vocab, vocab_size=vocab_size),
            data_type=data_type,
            vocab_slice=vocab_size,
            allow_rank0_broadcast=(self.pp_size == 1),
        )

    def _get_weight_info(self):
        weight_info = super()._get_weight_info()
        new_globals: List[WeightModule] = []
        for w in weight_info.weights:
            if w.name in (W.embedding, W.lm_head):
                new_globals.append(self._vocab_weight(w.name, w.weights, w.data_type))
            else:
                new_globals.append(w)

        if self.has_oe:
            if not self.oe_cpu_offload and not self._defer_oe_gpu_shard_load:
                oe_indices = [
                    j
                    for j in range(self.oe_num)
                    if not self.oe_gpu_shard or j % self.world_size == self.world_rank
                ]
                if oe_indices:
                    new_globals.append(
                        _OversizedSafeAtomicWeight(
                            LongCatW.lc_oe_embed_merged,
                            _ckpt(
                                *(
                                    f"model.oe_embed_tokens{j}.weight"
                                    for j in oe_indices
                                )
                            ),
                            concat_oe_embeds,
                        )
                    )
            new_globals.append(
                AtomicWeight(
                    LongCatW.lc_oe_proj_stacked,
                    _ckpt(
                        *(f"model.oe_embed_proj{j}.weight" for j in range(self.oe_num))
                    ),
                    stack_oe_projs,
                )
            )
        return ModelWeightInfo(
            layer_weights=weight_info.layer_weights, weights=new_globals
        )

    def _build_mla_config(self) -> MlaConfig:
        return MlaConfig(
            head_num=self._head_num,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            ope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            use_mla=self.model_config.attn_config.use_mla,
            q_use_lora=self.q_use_lora,
        )

    def _build_lane0_mla_weights(
        self, pre_ln_ckpt: str, post_ln_ckpt: str
    ) -> List[WeightModule]:
        return self._build_mla_lane_weights(
            self._attn_prefix(),
            self._build_mla_config(),
            include_indexer=True,
            pre_ln_ckpt=pre_ln_ckpt,
            post_ln_ckpt=post_ln_ckpt,
            keys=_LANE0_KEYS,
        )

    def _build_dense_ffn_weight(
        self,
        ckpt_prefix: str,
        w1_key: str = W.ffn_w1,
        w2_key: str = W.ffn_w2,
        w3_key: str = W.ffn_w3,
        weight_cls=FfnWeight,
    ) -> WeightModule:
        align_size = self._align_size
        ffn_config = FfnConfig(
            align_size=align_size,
            is_gated_activation=self._is_gated_activation,
            is_moe=False,
        )
        return weight_cls(
            sub_weights=[
                FfnAtomicWeight(
                    key,
                    _ckpt(f"{ckpt_prefix}.{suffix}"),
                    functools.partial(transpose_pad, align_size=align_size, dim=dim),
                    config=ffn_config,
                )
                for key, suffix, dim in (
                    (w1_key, "gate_proj.weight", 0),
                    (w2_key, "down_proj.weight", 1),
                    (w3_key, "up_proj.weight", 0),
                )
            ],
            config=ffn_config,
        )

    def _get_hf_layer_weight_info(self, layer_id: int):
        layer_weights = self._build_lane0_mla_weights(
            "model.layers.{i}.input_layernorm.0.weight",
            "model.layers.{i}.post_attention_layernorm.0.weight",
        )
        if self.has_lane1:
            layer_weights.extend(
                self._build_mla_lane_weights(
                    "model.layers.{i}.self_attn.1",
                    self._build_mla_config(),
                    include_indexer=False,
                    pre_ln_ckpt="model.layers.{i}.input_layernorm.1.weight",
                    post_ln_ckpt="model.layers.{i}.post_attention_layernorm.1.weight",
                    keys=_LANE1_KEYS,
                )
            )
        layer_weights.extend(self._get_hf_ffn_layer_weight_info(layer_id))
        return layer_weights

    def _get_hf_ffn_layer_weight_info(self, layer_id: int):
        moe_config = MoeConfig(align_size=self._align_size, expert_num=self.expert_num_)
        experts = "model.layers.{i}.mlp.experts.{expert_id}"

        def moe(name, names, fn, **kw) -> MoeAtomicWeight:
            return MoeAtomicWeight(name, _ckpt(*names), fn, config=moe_config, **kw)

        layer_weights: List[WeightModule] = [
            self._build_dense_ffn_weight("model.layers.{i}.mlps.0"),
            MoeWeight(
                sub_weights=[
                    moe(
                        W.moe_gate,
                        ["model.layers.{i}.mlp.router.classifier.weight"],
                        transpose,
                        data_type=torch.float32,
                    ),
                    moe(W.moe_w2, [f"{experts}.down_proj.weight"], stack_),
                    moe(
                        W.moe_w1,
                        [f"{experts}.up_proj.weight", f"{experts}.gate_proj.weight"],
                        stack_moe_w1,
                    ),
                ],
                config=moe_config,
            ),
            AtomicWeight(
                W.e_score_correction_b,
                _ckpt("model.layers.{i}.mlp.router.e_score_correction_bias"),
                identity,
                data_type=torch.float32,
            ),
        ]
        if self.has_lane1:
            layer_weights.append(
                self._build_dense_ffn_weight(
                    "model.layers.{i}.mlps.1",
                    LongCatW.lc_ffn1_w1,
                    LongCatW.lc_ffn1_w2,
                    LongCatW.lc_ffn1_w3,
                    weight_cls=LongCatFfn1Weight,
                )
            )
        return layer_weights


class LongCat25MtpWeight(LongCat25Weight):
    """LongCat-2.5 single-layer dense MTP draft weight loader."""

    has_e_score_correction_bias = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.has_lane1 = False
        self.has_oe = False
        self._enorm_key = "model.mtp.layers.0.enorm.m.weight"
        self._hnorm_key = "model.mtp.layers.0.hnorm.m.weight"
        self._mlp_prefix = "model.mtp.layers.{i}.transformer_layer.mlp"
        self._embed_key = "model.mtp.embed_tokens.weight"

    def _process_meta(self, meta_dict, weight_keys):
        self.q_use_lora = True
        self.has_e_score_correction_bias = self.has_lane1 = self.has_oe = False
        p0 = "model.mtp.layers.0."
        if (
            p0 + "enorm.m.weight" not in weight_keys
            and p0 + "enorm.weight" in weight_keys
        ):
            self._enorm_key = p0 + "enorm.weight"
        if (
            p0 + "hnorm.m.weight" not in weight_keys
            and p0 + "hnorm.weight" in weight_keys
        ):
            self._hnorm_key = p0 + "hnorm.weight"
        if (
            p0 + "transformer_layer.mlp.gate_proj.weight" not in weight_keys
            and p0 + "mlp.gate_proj.weight" in weight_keys
        ):
            self._mlp_prefix = "model.mtp.layers.{i}.mlp"
        if (
            "model.mtp.embed_tokens.weight" not in weight_keys
            and "model.embed_tokens.weight" in weight_keys
        ):
            self._embed_key = "model.embed_tokens.weight"

    def _attn_prefix(self) -> str:
        return "model.mtp.layers.{i}.self_attn"

    def _get_hf_layer_weight_info(self, layer_id: int):
        layer_weights = self._build_lane0_mla_weights(
            "model.mtp.layers.{i}.input_layernorm.weight",
            "model.mtp.layers.{i}.post_attention_layernorm.weight",
        )
        layer_weights.append(self._build_dense_ffn_weight(self._mlp_prefix))
        layer_weights += [
            AtomicWeight(
                W.multi_tokens_predict_enorm, _ckpt(self._enorm_key), identity
            ),
            AtomicWeight(
                W.multi_tokens_predict_hnorm, _ckpt(self._hnorm_key), identity
            ),
            AtomicWeight(
                W.multi_tokens_predict_eh_proj,
                _ckpt("model.mtp.layers.0.eh_proj.weight"),
                transpose,
            ),
        ]
        return layer_weights

    def _get_weight_info(self):
        weights: List[WeightModule] = [
            self._vocab_weight(W.embedding, _ckpt(self._embed_key)),
            self._vocab_weight(W.lm_head, _ckpt("lm_head.weight")),
            AtomicWeight(W.final_ln_gamma, _ckpt("model.mtp.norm.weight"), identity),
            AtomicWeight(
                W.final_ln_beta, [], functools.partial(zeros, shape=[self._hidden_size])
            ),
        ]
        rope_w = self._create_rope_w()
        if rope_w is not None:
            weights.append(rope_w)

        assert self._num_layers == 1
        return ModelWeightInfo(
            layer_weights=[self._get_hf_layer_weight_info(0)], weights=weights
        )
