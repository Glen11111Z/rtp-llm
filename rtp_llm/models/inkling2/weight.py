"""Inkling-2 / Inkling-2-Loop weight descriptors and exact-dtype loader classes.

All ``model.llm.*`` tensors load verbatim in their storage dtypes (BF16, F32,
NVFP4 ``uint8`` + ``float8_e4m3fn`` scales + F32 amax/denom, MXFP8
``float8_e4m3fn`` + ``uint8`` UE8M0 scales). Contract with downstream modules:
  * AttnRes query tensors are raw F32 checkpoint values (NOT pre-divided by
    ``sqrt(hidden_size)``).
  * Loop cross-pass query tables (``inkling2_loop``) merge into one F32 tensor
    ``[num_core_layers, 4, hidden_size]`` ordered ``(q, k, v, mlp)``.
  * MoE ``w13`` keeps the checkpoint's interleaved ``[g0, u0, ...]`` layout and is
    EP-sharded along expert dim 0.
  * For ``inkling2_loop`` ``model_config.num_layers == 48`` (logical slots) while
    physical weights live in ``layer_weights[0..23]``; ``24..47`` stay empty.
"""

import functools
import logging
import traceback
from typing import Any, Callable, Dict, List, Optional, Set, Union, cast

import torch

from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CustomAtomicWeight,
    WeightModule,
)
from rtp_llm.models.inkling2.kv_cache import (
    cfg_opt,
    get_inkling2_config,
    resolve_local_kv_heads,
)
from rtp_llm.models.inkling2.quant_config import Inkling2QuantConfig
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, sp_0, sp_id, sp_neg1


class INKLING2_W:
    """Canonical ``ModelWeights`` key names for Inkling-2 & Inkling-2-Loop."""

    embedding = W.embedding
    lm_head = W.lm_head
    final_norm_weight = W.final_ln_gamma
    embed_norm_weight = "inkling2.embed_norm.weight"
    attn_res_output_query = "inkling2.attn_res.output_query"  # raw F32
    loop_cross_pass_queries = "inkling2.loop.cross_pass_queries"  # loop-only F32
    # Per-physical-layer weights (BF16 unless noted).
    attn_res_attn_query = "attn_res_attn_query"  # F32
    attn_res_mlp_query = "attn_res_mlp_query"  # F32
    attn_norm_weight = "attn_norm_weight"  # local layers only
    q_input_norm_weight = "q_input_norm_weight"  # global layers only
    k_input_norm_weight = "k_input_norm_weight"  # global layers only
    v_input_norm_weight = "v_input_norm_weight"  # global layers only
    mlp_norm_weight = "mlp_norm_weight"
    attn_wq_du = "attn_wq_du"
    attn_wk_dv = "attn_wk_dv"
    attn_wv_dv = "attn_wv_dv"
    attn_wr_du = "attn_wr_du"
    attn_gate_attn = "attn_gate_attn"
    attn_sink_proj = "attn_sink_proj"
    attn_wo_ud = "attn_wo_ud"
    attn_q_l2_clip_scale = "attn_q_l2_clip_scale"
    attn_rel_l2_clip_scale = "attn_rel_l2_clip_scale"
    attn_rel_logits_proj = "attn_rel_logits_proj"
    k_sconv_weight = "k_sconv_weight"  # local layers only
    v_sconv_weight = "v_sconv_weight"  # local layers only
    k_sconv_static_w = "k_sconv_static_w"  # global layers only
    k_sconv_weight_proj = "k_sconv_weight_proj"  # global layers only
    v_sconv_static_w = "v_sconv_static_w"  # global layers only
    v_sconv_weight_proj = "v_sconv_weight_proj"  # global layers only
    attn_sconv_weight = "attn_sconv_weight"
    mlp_sconv_weight = "mlp_sconv_weight"
    # Loop controllers (Mini core layers 6..17): ``controller_{name}_{param}``.
    CONTROLLER_NAMES = ("attn", "k", "v", "mlp")
    CONTROLLER_PARAMS = ("down_weight", "forget_weight", "gain_weight")
    controller_attn_down_weight = "controller_attn_down_weight"
    controller_mlp_gain_weight = "controller_mlp_gain_weight"
    # MoE router & experts. amax/denom exist on NVFP4 layers only.
    moe_gate_weight = "moe_gate_weight"  # BF16 [E, H]
    moe_gate_bias = "moe_gate_bias"  # F32 [E]
    moe_w13_weight = "moe_w13_weight"  # NVFP4 uint8 | MXFP8 float8_e4m3fn
    moe_w13_scale = "moe_w13_scale"  # NVFP4 float8_e4m3fn | MXFP8 uint8
    moe_w2_weight = "moe_w2_weight"
    moe_w2_scale = "moe_w2_scale"
    moe_w13_amax = "moe_w13_amax"  # F32 [E_local]
    moe_w13_denom = "moe_w13_denom"  # F32 [1]
    moe_w2_amax = "moe_w2_amax"
    moe_w2_denom = "moe_w2_denom"

    @classmethod
    def controller_key(cls, controller_name: str, param_name: str) -> str:
        return f"controller_{controller_name}_{param_name}"


def merge_inkling2_loop_message_queries(ts: List[torch.Tensor]) -> torch.Tensor:
    """Merge cross-pass query tables into ``[num_core_layers, 4, hidden_size]``.

    ``ts[0]`` is ``middle_cycle_cross_pass_queries`` ``[2*C, H]`` -> ``(q, mlp)``,
    ``ts[1]`` is ``middle_cycle_cross_pass_kv_queries`` ``[2*C, H]`` -> ``(k, v)``;
    result is ``cat([q[:, :1], kv, q[:, 1:]], dim=1)`` in ``(q, k, v, mlp)`` order.
    """
    if len(ts) != 2:
        raise ValueError(
            f"merge_inkling2_loop_message_queries expects 2 tensors, got {len(ts)}"
        )
    queries, kv_queries = ts[0].to(torch.float32), ts[1].to(torch.float32)
    shapes = f"{tuple(queries.shape)} vs {tuple(kv_queries.shape)}"
    if queries.dim() != 2 or kv_queries.dim() != 2:
        raise ValueError(
            "Expected 2D cross-pass query tensors, got "
            f"{tuple(queries.shape)} and {tuple(kv_queries.shape)}"
        )
    if queries.shape != kv_queries.shape or queries.shape[0] % 2 != 0:
        raise ValueError(f"Incompatible cross-pass query shapes: {shapes}")
    q_mlp = queries.unflatten(0, (-1, 2))
    kv = kv_queries.unflatten(0, (-1, 2))
    return torch.cat([q_mlp[:, :1], kv, q_mlp[:, 1:]], dim=1).contiguous()


def _split_kv_dim(
    t: torch.Tensor, dim: int, tp: int, tp_rank: int, head_num_kv: int
) -> torch.Tensor:
    if tp <= 1:
        return t
    local_kv_heads = resolve_local_kv_heads(head_num_kv, tp)
    dim_size = t.shape[dim]
    if dim_size % head_num_kv != 0:
        raise ValueError(
            f"KV tensor dim {dim} size {dim_size} is not divisible by head_num_kv={head_num_kv}"
        )
    per_head = dim_size // head_num_kv
    if head_num_kv >= tp:
        start_head = tp_rank * local_kv_heads
    else:
        start_head = tp_rank // (tp // head_num_kv)
    return t.narrow(dim, start_head * per_head, local_kv_heads * per_head)


def sp_kv_0(t, tp, tp_rank, head_num_kv, **kwargs: Any) -> torch.Tensor:
    """Shard KV-head-aligned tensors along dim 0 (TP <= H_kv or replicated KV)."""
    return _split_kv_dim(t, 0, tp, tp_rank, head_num_kv)


def sp_kv_1(t, tp, tp_rank, head_num_kv, **kwargs: Any) -> torch.Tensor:
    """Shard KV-head-aligned tensors along dim 1 (e.g. global ``static_w``)."""
    return _split_kv_dim(t, 1, tp, tp_rank, head_num_kv)


def sp_ep_0(t: torch.Tensor, ep: int, ep_rank: int, **kwargs: Any) -> torch.Tensor:
    """Shard stacked MoE expert tensors along expert dimension 0."""
    if ep <= 1:
        return t
    if t.shape[0] % ep != 0:
        raise ValueError(
            f"Expert tensor dim 0 size {t.shape[0]} is not divisible by ep_size={ep}"
        )
    per_ep = t.shape[0] // ep
    return t.narrow(0, ep_rank * per_ep, per_ep)


class Inkling2AtomicWeight(CustomAtomicWeight):
    """Exact-dtype, exact-shape ``AtomicWeight`` for Inkling-2 tensors.

    Never applies the legacy ``"scale" in name and x.dim() == 1 -> unsqueeze(-1)``
    reshape of the base class, which would corrupt 1D ``[1]`` NVFP4 denominators.
    """

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        process_fun: Callable[[List[torch.Tensor]], torch.Tensor] = identity,
        data_type: Optional[torch.dtype] = None,
        split_func: Optional[Callable[..., torch.Tensor]] = sp_id,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            weights=weights,
            process_fun=process_fun,
            data_type=data_type,
            split_func=split_func,
            **kwargs,
        )

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ) -> Dict[str, torch.Tensor]:
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )
        tensor_name = None
        try:
            parts: List[torch.Tensor] = []
            for ckpt_weight in self.weights:
                tensor_name = ckpt_weight.tensor_name(layer_id)
                loaded = [
                    x.to(device)
                    for x in tensor_source.load_tensor(tensor_name, convert_type)
                ]
                parts.append(ckpt_weight.merge_fun(loaded))
            tensor_name = None
            merged = self.process_fun(parts).to(device=device, dtype=convert_type)
        except Exception:
            logging.error(
                "Failed loading Inkling-2 weight %s (%s):\n%s",
                self.name,
                tensor_name,
                traceback.format_exc(),
            )
            raise
        return {self.name: merged}


_FASTSAFETENSORS_MAX_TENSOR_BYTES = 4 * 1024**3


@functools.singledispatch
def _unwrap_raw_tensor(tensor: Dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return tensor[name]


@_unwrap_raw_tensor.register(torch.Tensor)
def _(tensor: torch.Tensor, name: str) -> torch.Tensor:
    return tensor


class Inkling2ExpertAtomicWeight(Inkling2AtomicWeight):
    """EP-sharded stacked MoE expert tensor with direct safetensors slicing.

    In scratch-load mode (safetensors-backed ``DatabaseTensorSource``) with
    ``ep_size > 1`` only this rank's ``[start:end]`` expert slice is read from disk
    (memory ``1 / ep_size``); in collector / fastsafetensors mode the full tensor
    is sliced in ``_split()``.
    """

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        expert_num: int,
        data_type: torch.dtype,
        supports_fastsafetensors_iteration: bool = True,
        **kwargs: Any,
    ) -> None:
        if expert_num <= 0:
            raise ValueError(f"expert_num must be positive, got {expert_num}")
        self._expert_num = int(expert_num)
        self.supports_fastsafetensors_iteration = bool(
            supports_fastsafetensors_iteration
        )
        super().__init__(
            name=name,
            weights=weights,
            process_fun=identity,
            data_type=data_type,
            split_func=sp_ep_0,
            **kwargs,
        )

    def _get_direct_slice_database(
        self, tensor_source: TensorSource, load_config: LoadConfig
    ) -> Optional[BaseDatabase]:
        if load_config.ep_size <= 1 or len(self.weights) != 1:
            return None
        database = tensor_source.get_safetensor_database()
        if database is None or not database.is_safetensor:
            return None
        return database

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ) -> Dict[str, torch.Tensor]:
        database = self._get_direct_slice_database(tensor_source, load_config)
        if database is None:
            return super()._load_raw_tensor(
                tensor_source, layer_id, device, load_config
            )
        ckpt_name = self.weights[0].tensor_name(layer_id)
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )
        total_experts = int(database.get_tensor_shape(ckpt_name)[0])
        ep_size = load_config.ep_size
        if total_experts != self._expert_num:
            raise ValueError(
                f"{self.name} ({ckpt_name}): checkpoint expert dim {total_experts} "
                f"!= configured expert_num {self._expert_num}"
            )
        if total_experts % ep_size != 0:
            raise ValueError(
                f"{self.name} ({ckpt_name}): expert_num={total_experts} "
                f"not divisible by ep_size={ep_size}"
            )
        per_ep = total_experts // ep_size
        start = load_config.ep_rank * per_ep
        end = start + per_ep
        sliced = database.load_tensor_slice(
            ckpt_name, (slice(start, end),), convert_type
        )
        sliced = sliced.to(device=device, dtype=convert_type)
        return {self.name: sliced.contiguous()}

    def _split(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        load_config: LoadConfig,
    ) -> Dict[str, torch.Tensor]:
        raw_tensor = _unwrap_raw_tensor(tensor, self.name)
        ep_size = load_config.ep_size
        if ep_size <= 1:
            return {self.name: raw_tensor}
        if self._expert_num % ep_size != 0:
            raise ValueError(
                f"{self.name}: expert_num={self._expert_num} not divisible by ep_size={ep_size}"
            )
        per_ep = self._expert_num // ep_size
        if raw_tensor.shape[0] == per_ep:
            # Already sliced on disk by the direct-slice fast path.
            return {self.name: raw_tensor.contiguous()}
        if raw_tensor.shape[0] == self._expert_num:
            sliced = sp_ep_0(raw_tensor, ep=ep_size, ep_rank=load_config.ep_rank)
            return {self.name: sliced.contiguous().clone()}
        raise ValueError(
            f"{self.name}: unexpected expert dim {raw_tensor.shape[0]} "
            f"(expected {self._expert_num} or pre-sliced {per_ep} for ep_size={ep_size})"
        )


def inkling2_atomic(
    name: str,
    ckpt_name: str,
    data_type: torch.dtype = torch.bfloat16,
    split_func: Callable[..., torch.Tensor] = sp_id,
) -> Inkling2AtomicWeight:
    """Single-checkpoint-tensor ``Inkling2AtomicWeight`` (identity merge/process)."""
    return Inkling2AtomicWeight(
        name=name,
        weights=[CkptWeightInfo(ckpt_name, identity)],
        process_fun=identity,
        data_type=data_type,
        split_func=split_func,
    )


def inkling2_bf16_atomic(name: str, ckpt_name: str, **kwargs: Any) -> AtomicWeight:
    """Framework ``AtomicWeight`` (BF16) so embedding/lm_head TP hooks still apply."""
    return AtomicWeight(
        name,
        [CkptWeightInfo(ckpt_name, identity)],
        identity,
        data_type=torch.bfloat16,
        **kwargs,
    )


_BF, _F32 = torch.bfloat16, torch.float32
K = INKLING2_W
# Per-layer specs: (weight key, checkpoint suffix under ``layers.{i}.``, dtype, split).
_NORMS_LOCAL = ((K.attn_norm_weight, "attn_norm.weight", _BF, sp_id),)
_NORMS_GLOBAL = (
    (K.q_input_norm_weight, "q_input_norm.weight", _BF, sp_id),
    (K.k_input_norm_weight, "k_input_norm.weight", _BF, sp_id),
    (K.v_input_norm_weight, "v_input_norm.weight", _BF, sp_id),
)
_ATTN_SPECS = (
    (K.mlp_norm_weight, "mlp_norm.weight", _BF, sp_id),
    (K.attn_wq_du, "attn.wq_du.weight", _BF, sp_0),
    (K.attn_wk_dv, "attn.wk_dv.weight", _BF, sp_kv_0),
    (K.attn_wv_dv, "attn.wv_dv.weight", _BF, sp_kv_0),
    (K.attn_wr_du, "attn.wr_du.weight", _BF, sp_0),
    (K.attn_gate_attn, "attn.gate_attn.weight", _BF, sp_0),
    (K.attn_sink_proj, "attn.attn_sink_proj.weight", _BF, sp_0),
    (K.attn_wo_ud, "attn.wo_ud.weight", _BF, sp_neg1),
    (K.attn_q_l2_clip_scale, "attn.q_l2_clip.scale", _BF, sp_0),
    (K.attn_rel_l2_clip_scale, "attn.rel_l2_clip.scale", _BF, sp_0),
    (K.attn_rel_logits_proj, "attn.rel_logits_proj.proj", _BF, sp_id),
)
_SCONV_LOCAL = (
    (K.k_sconv_weight, "attn.k_sconv.weight", _BF, sp_kv_0),
    (K.v_sconv_weight, "attn.v_sconv.weight", _BF, sp_kv_0),
)
_SCONV_GLOBAL = (
    (K.k_sconv_static_w, "attn.k_sconv.static_w", _BF, sp_kv_1),
    (K.k_sconv_weight_proj, "attn.k_sconv.weight_proj", _BF, sp_kv_0),
    (K.v_sconv_static_w, "attn.v_sconv.static_w", _BF, sp_kv_1),
    (K.v_sconv_weight_proj, "attn.v_sconv.weight_proj", _BF, sp_kv_0),
)
_POST_SPECS = (
    (K.attn_sconv_weight, "attn_sconv.weight", _BF, sp_id),
    (K.mlp_sconv_weight, "mlp_sconv.weight", _BF, sp_id),
    (K.moe_gate_weight, "mlp.gate.weight", _BF, sp_id),
    (K.moe_gate_bias, "mlp.gate.bias", _F32, sp_id),
)
# MoE projections: (ckpt stem, weight, scale, amax, denom keys).
_MOE_PROJS = (
    ("w13", K.moe_w13_weight, K.moe_w13_scale, K.moe_w13_amax, K.moe_w13_denom),
    ("w2", K.moe_w2_weight, K.moe_w2_scale, K.moe_w2_amax, K.moe_w2_denom),
)


class Inkling2WeightInfo(ModelDeployWeightInfo):
    """Weight descriptor builder for both ``inkling2`` and ``inkling2_loop``."""

    def __init__(
        self,
        model_config,
        parallelism_config,
        hw_kernel_config,
        kv_cache_config=None,
        merge_lora: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            model_config,
            parallelism_config,
            hw_kernel_config,
            kv_cache_config,
            merge_lora=merge_lora,
            **kwargs,
        )
        # Inkling-2 does not use legacy W.attn_o_w static quant reciprocals.
        self.gen_dummy_reciprocal = False
        self._ckpt_weight_keys: Set[str] = set()
        self._init_inkling2_metadata()

    def _inkling2_quant(self) -> Optional[Inkling2QuantConfig]:
        qc = self._quant_config
        if qc is not None and qc.get_method() == Inkling2QuantConfig.get_method():
            return cast(Inkling2QuantConfig, qc)
        return None

    def _init_inkling2_metadata(self) -> None:
        cfg = get_inkling2_config(self.model_config)
        self._inkling2_cfg = cfg
        self._num_physical_layers = int(
            cfg_opt(cfg, "num_physical_layers", self._num_layers)
        )
        self._local_layer_ids: Set[int] = {
            int(i) for i in cfg_opt(cfg, "local_layer_ids", [])
        }
        loop_cfg = cfg_opt(cfg, "loop_config")
        self._loop_config: Optional[Dict[str, Any]] = (
            dict(loop_cfg) if loop_cfg else None
        )
        self._core_start = int(loop_cfg["core_start"]) if loop_cfg else -1
        self._core_end = int(loop_cfg["core_end"]) if loop_cfg else -1

        self._nvfp4_layers: Set[int] = set()
        self._mxfp8_layers: Set[int] = set()
        quant = self._inkling2_quant()
        if quant is not None:
            self._nvfp4_layers = {int(i) for i in quant.nvfp4_layers}
            self._mxfp8_layers = {int(i) for i in quant.mxfp8_layers}
        if not self._nvfp4_layers and not self._mxfp8_layers:
            self._nvfp4_layers = {int(i) for i in cfg_opt(cfg, "nvfp4_layers", [])}
            self._mxfp8_layers = {int(i) for i in cfg_opt(cfg, "mxfp8_layers", [])}

    @staticmethod
    def _amax_key(layer_id: int) -> str:
        return f"model.llm.layers.{layer_id}.mlp.experts.w13_weight_amax"

    def _process_meta(self, meta_dict, weight_keys):
        self._ckpt_weight_keys = set(weight_keys) if weight_keys else set()
        if not self._nvfp4_layers and not self._mxfp8_layers and self._ckpt_weight_keys:
            for layer_id in range(self._num_physical_layers):
                if self._amax_key(layer_id) in self._ckpt_weight_keys:
                    self._nvfp4_layers.add(layer_id)
                else:
                    self._mxfp8_layers.add(layer_id)

    def _is_local_layer(self, physical_layer_id: int) -> bool:
        return physical_layer_id in self._local_layer_ids

    def _is_loop_core_layer(self, physical_layer_id: int) -> bool:
        return (
            self._loop_config is not None
            and self._core_start <= physical_layer_id < self._core_end
        )

    def _is_mxfp8_layer(self, physical_layer_id: int) -> bool:
        if physical_layer_id in self._mxfp8_layers:
            return True
        if physical_layer_id in self._nvfp4_layers:
            return False
        quant = self._inkling2_quant()
        if quant is not None:
            return quant.is_mxfp8_layer(physical_layer_id)
        if self._ckpt_weight_keys:
            return self._amax_key(physical_layer_id) not in self._ckpt_weight_keys
        return False

    def _expert_tensor_supports_fastsafetensors(
        self, weight_name: str, is_mxfp8: bool, data_type: torch.dtype
    ) -> bool:
        """Return False when a stacked expert tensor exceeds fastsafetensors' 4 GiB plan limit.

        fastsafetensors checks raw ``nbytes > max_batch_bytes`` before
        ``dim0_split_templates`` expansion; ``False`` lets ``LoadMethod.AUTO`` pick
        direct EP-sliced ``SCRATCH`` reads (1/ep_size disk I/O and memory).
        """
        hidden_size = int(self.model_config.hidden_size or 0)
        moe_inter_size = int(
            cfg_opt(self._inkling2_cfg, "moe_intermediate_size")
            or self.model_config.moe_inter_size
            or 0
        )
        if hidden_size <= 0 or moe_inter_size <= 0:
            return True
        packed = 1 if is_mxfp8 else 2
        if weight_name == INKLING2_W.moe_w13_weight:
            numel = self.expert_num_ * (2 * moe_inter_size) * (hidden_size // packed)
        elif weight_name == INKLING2_W.moe_w2_weight:
            numel = self.expert_num_ * hidden_size * (moe_inter_size // packed)
        else:
            return True
        return (numel * data_type.itemsize) <= _FASTSAFETENSORS_MAX_TENSOR_BYTES

    def _expert_atomic(
        self,
        name: str,
        ckpt_name: str,
        data_type: torch.dtype,
        supports_fastsafetensors_iteration: bool = True,
    ) -> Inkling2ExpertAtomicWeight:
        return Inkling2ExpertAtomicWeight(
            name=name,
            weights=[CkptWeightInfo(ckpt_name, identity)],
            expert_num=self.expert_num_,
            data_type=data_type,
            supports_fastsafetensors_iteration=supports_fastsafetensors_iteration,
        )

    def _build_physical_layer_weights(self, layer_id: int) -> List[WeightModule]:
        prefix = f"model.llm.layers.{layer_id}"
        is_local = self._is_local_layer(layer_id)
        is_mxfp8 = self._is_mxfp8_layer(layer_id)
        weights: List[WeightModule] = []
        if layer_id >= 1:
            attn_q = f"model.llm.attn_res.attn_queries.{layer_id - 1}"
            weights.append(inkling2_atomic(K.attn_res_attn_query, attn_q, _F32))
        mlp_q = f"model.llm.attn_res.mlp_queries.{layer_id}"
        weights.append(inkling2_atomic(K.attn_res_mlp_query, mlp_q, _F32))

        specs = (
            *(_NORMS_LOCAL if is_local else _NORMS_GLOBAL),
            *_ATTN_SPECS,
            *(_SCONV_LOCAL if is_local else _SCONV_GLOBAL),
            *_POST_SPECS,
        )
        for name, suffix, dtype, split in specs:
            weights.append(inkling2_atomic(name, f"{prefix}.{suffix}", dtype, split))

        if self._is_loop_core_layer(layer_id):
            for ctrl in INKLING2_W.CONTROLLER_NAMES:
                for param in INKLING2_W.CONTROLLER_PARAMS:
                    key = INKLING2_W.controller_key(ctrl, param)
                    weights.append(
                        inkling2_atomic(key, f"{prefix}.controllers.{ctrl}.{param}")
                    )

        w_dtype, s_dtype = (
            (torch.float8_e4m3fn, torch.uint8)
            if is_mxfp8
            else (torch.uint8, torch.float8_e4m3fn)
        )
        experts = f"{prefix}.mlp.experts"
        for stem, w_key, s_key, _, _ in _MOE_PROJS:
            fast = self._expert_tensor_supports_fastsafetensors(
                w_key, is_mxfp8, w_dtype
            )
            weights.append(
                self._expert_atomic(w_key, f"{experts}.{stem}_weight", w_dtype, fast)
            )
            weights.append(
                self._expert_atomic(s_key, f"{experts}.{stem}_weight_scale", s_dtype)
            )
        if not is_mxfp8:
            for stem, _, _, amax_key, denom_key in _MOE_PROJS:
                weights.append(
                    self._expert_atomic(amax_key, f"{experts}.{stem}_weight_amax", _F32)
                )
                weights.append(
                    inkling2_atomic(
                        denom_key,
                        f"{experts}.{stem}_weight_outer_scale_denominator",
                        _F32,
                    )
                )
        return weights

    def _get_weight_info(self) -> ModelWeightInfo:
        # embedding / final norm / lm_head stay framework AtomicWeights so
        # lm_head_tp_size, vocab pruning and embedding TP sharding apply.
        global_weights: List[WeightModule] = [
            inkling2_bf16_atomic(W.embedding, "model.llm.embed.weight"),
            inkling2_atomic(K.embed_norm_weight, "model.llm.embed_norm.weight"),
            inkling2_bf16_atomic(W.final_ln_gamma, "model.llm.norm.weight"),
            inkling2_bf16_atomic(W.lm_head, "model.llm.unembed.weight"),
            inkling2_atomic(
                K.attn_res_output_query, "model.llm.attn_res.output_query", _F32
            ),
        ]
        if self._loop_config is not None:
            global_weights.append(
                Inkling2AtomicWeight(
                    K.loop_cross_pass_queries,
                    [
                        CkptWeightInfo(
                            f"model.llm.middle_cycle_cross_pass_{n}", identity
                        )
                        for n in ("queries", "kv_queries")
                    ],
                    merge_inkling2_loop_message_queries,
                    data_type=_F32,
                    split_func=sp_id,
                )
            )
        layer_weights: List[List[WeightModule]] = [
            self._build_physical_layer_weights(layer_id)
            for layer_id in range(self._num_physical_layers)
        ]
        # Pad remaining logical slots (e.g. 24..47 for Mini) with empty lists so
        # ModelLoader's 0..num_layers-1 loop aligns with the 48-slot KV topology.
        layer_weights.extend([] for _ in range(self._num_layers - len(layer_weights)))
        return ModelWeightInfo(layer_weights=layer_weights, weights=global_weights)
