"""Qwen3 PPU W8A8 decoder with explicit dense INT8 fusion wiring.

Only :class:`Qwen3PpuInt8DecoderLayer`, selected by the Qwen3 model
constructor, enters these kernels.  The generic ``DenseMLP`` and
``CausalAttention`` keep their original call semantics.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
    dense_fusion_supported_width,
)
from rtp_llm.models_py.model_desc.qwen3 import Qwen3DecoderLayer
from rtp_llm.models_py.modules.hybrid import causal_attention as _causal_attention
from rtp_llm.models_py.modules.hybrid import dense_mlp as _dense_mlp
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W

logger = logging.getLogger(__name__)

_FUSION_MODES = ("silu", "norm", "all")
_W8A8_INT8_METHOD = "W8A8_INT8_PER_CHANNEL_COMPRESSED"
_QK_ROPE = os.environ.get("PPU_INT8_QK_NORM_ROPE") == "1"
_CHUNK_OUTPUT = os.environ.get("PPU_INT8_CHUNK_OUTPUT") == "1"
_QK_FORWARD = id(_causal_attention.FusedQKRMSNorm.forward)


def _attention_from_qkv_attn_only(attn, qkv, input_shape, fmha_impl, kv_cache):
    norm = attn.qk_fuse_norm
    if (
        _QK_ROPE
        and attn.tp_size == 1
        and _module_is_standard(norm, _causal_attention.FusedQKRMSNorm, _QK_FORWARD)
        and not _global_hooks_present()
        and hasattr(fmha_impl, "try_qwen3_prefill_qk_rope")
    ):
        out = fmha_impl.try_qwen3_prefill_qk_rope(qkv, norm, kv_cache)
        if out is not None:
            return out.reshape(*input_shape, -1).contiguous()
    if norm is not None:
        qkv = norm(qkv)
    attn_output = fmha_impl.forward(qkv, kv_cache, attn.layer_idx)
    return attn_output.reshape(*input_shape, -1).contiguous()


def _attention_from_qkv(
    attn, qkv, input_shape, fmha_impl, kv_cache, gate: Optional[torch.Tensor] = None
):
    attn_output = _attention_from_qkv_attn_only(
        attn, qkv, input_shape, fmha_impl, kv_cache
    )
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
    output = attn.o_proj(attn_output)
    if attn.tp_size > 1:
        output = _causal_attention.all_reduce(
            output, group=_causal_attention.Group.TP
        )
    return output


def _apply_output_allreduce(mlp, output: torch.Tensor) -> torch.Tensor:
    if mlp.parallelism_config.get_ffn_tp_size() > 1:
        output = _dense_mlp.all_reduce(output, group=_dense_mlp.Group.TP)
    return output


def _hooks_present(module: nn.Module) -> bool:
    # Only presence matters: any hook makes _can_use_original_semantics fall
    # back, so a hook swap while non-empty cannot need a different plan.
    return bool(
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
    )





def _global_hooks_present() -> bool:
    namespace = nn.modules.module
    return any(
        getattr(namespace, name, {})
        for name in (
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
        )
    )


def _module_is_standard(module: nn.Module, expected_type: type, expected_forward) -> bool:
    return (
        type(module) is expected_type
        and id(type(module).forward) == expected_forward
        and "forward" not in module.__dict__
        and not _hooks_present(module)
    )


@dataclass(frozen=True)
class _FusionPlan:
    attention_norm: bool
    mlp_norm: bool
    silu: bool

    def any(self) -> bool:
        return self.attention_norm or self.mlp_norm or self.silu


@dataclass(frozen=True)
class _MlpAccPlan:
    """Static facts for the int32-accumulator MLP path, resolved at build time."""

    up: nn.Module
    down: nn.Module
    tp1: bool
    max_rows: int
    up_k: int
    tail_ok: bool
    mlp_tail_available: bool
    mlp_block_available: bool
    mlp_block_add_available: bool
    o_attn_block_available: bool
    chunk_fused: bool = False


def _projection_supports(op: str, projection) -> bool:
    k = getattr(projection, "k", None)
    if k is None:
        return False
    probe = getattr(projection, "supports_ppu_dense_fusion", None)
    method_name = "forward_silu_and_mul_quantized" if op == "silu" else "forward_rmsnorm_quantized"
    if not callable(probe) or not callable(getattr(projection, method_name, None)):
        return False
    width = 2 * k if op == "silu" else k
    try:
        return bool(probe(op, width))
    except (ValueError, AttributeError):
        return False


def _supports_acc_fusion(up, down) -> bool:
    """True when up/down can chain through an int32 accumulator."""
    return (
        hasattr(type(up), "forward_quantized_int32")
        and hasattr(type(up), "forward_rmsnorm_quantized_int32")
        and hasattr(type(down), "forward_silu_and_mul_from_acc")
        and getattr(up, "n", -1) == 2 * getattr(down, "k", -2)
    )


class Qwen3PpuInt8DecoderLayer(Qwen3DecoderLayer):
    def __init__(self, *args, fusion_mode: str, **kwargs):
        super().__init__(*args, **kwargs)
        if fusion_mode not in _FUSION_MODES:
            raise ValueError(f"Unsupported PPU Qwen3 fusion mode {fusion_mode!r}")
        self.fusion_mode = fusion_mode
        self._fusion_plan: Optional[_FusionPlan] = None
        self._plan_signature = None
        self._mlp_acc: Optional[_MlpAccPlan] = None
        self._acc_fusion_broken = False
        self._slot_types = {
            "input_layernorm": (self.input_layernorm,),
            "post_attention_layernorm": (self.post_attention_layernorm,),
            "self_attn": (self.self_attn,),
            "mlp": (self.mlp,),
            "act_fn": (self.mlp.act_fn,),
            "qkv_proj": (self.self_attn.qkv_proj,),
            "o_proj": (self.self_attn.o_proj,),
            "up_proj": (self.mlp.up_proj,),
            "down_proj": (self.mlp.down_proj,),
        }
        self._baseline = {
            name: (type(module), id(type(module).forward))
            for name, (module,) in self._slot_types.items()
        }
        self._refresh_fusion_plan_if_modules_changed()

    def _module(self, name: str):
        if name == "input_layernorm":
            return self.input_layernorm
        if name == "post_attention_layernorm":
            return self.post_attention_layernorm
        if name == "self_attn":
            return self.self_attn
        if name == "mlp":
            return self.mlp
        if name == "act_fn":
            return self.mlp.act_fn
        if name == "qkv_proj":
            return self.self_attn.qkv_proj
        if name == "o_proj":
            return self.self_attn.o_proj
        if name == "up_proj":
            return self.mlp.up_proj
        if name == "down_proj":
            return self.mlp.down_proj
        raise KeyError(name)

    def _can_use_original_semantics(self) -> bool:
        if _global_hooks_present():
            return False
        if torch.is_grad_enabled() and any(
            parameter.requires_grad for parameter in self.parameters()
        ):
            return False
        for name, (expected_type, expected_forward) in self._baseline.items():
            try:
                module = self._module(name)
            except KeyError:
                return False
            if not _module_is_standard(module, expected_type, expected_forward):
                return False
        attn = self.self_attn
        mlp = self.mlp
        if not all(
            hasattr(attn, name)
            for name in ("qk_fuse_norm", "layer_idx", "o_proj", "tp_size")
        ):
            return False
        parallelism_config = getattr(mlp, "parallelism_config", None)
        if not callable(getattr(parallelism_config, "get_ffn_tp_size", None)):
            return False
        return True

    def _structure_signature(self):
        # Training/eval toggles and new trainable parameters must invalidate the
        # plan, but serving runs with grad disabled: skip the parameter walk
        # there so it costs nothing on the hot path.
        grad_enabled = torch.is_grad_enabled()
        trainable = (
            sum(1 for parameter in self.parameters() if parameter.requires_grad)
            if grad_enabled
            else None
        )
        modules = []
        for name in self._baseline:
            try:
                module = self._module(name)
            except KeyError:
                modules.append((name, None))
                continue
            modules.append(
                (
                    name,
                    id(module),
                    type(module),
                    id(type(module).forward),
                    "forward" in module.__dict__,
                    _hooks_present(module),
                )
            )
        gamma_signature = []
        for name in ("input_layernorm", "post_attention_layernorm"):
            gamma = getattr(self._module(name), "weight", None)
            gamma_signature.append(
                None if gamma is None else (id(gamma), tuple(gamma.shape))
            )
        projection_signature = []
        for name in ("qkv_proj", "up_proj", "down_proj"):
            projection = self._module(name)
            projection_signature.append(
                (id(projection), getattr(projection, "k", None), getattr(projection, "n", None))
            )
        # Weights do not change after load; checking requires_grad here walked
        # every parameter on every forward. Keep the module/type/hook/gamma
        # signature (enough to detect module swaps) and leave the parameter
        # check to _build_plan, which runs only when this signature changes.
        return (
            _global_hooks_present(),
            grad_enabled,
            trainable,
            tuple(modules),
            tuple(gamma_signature),
            tuple(projection_signature),
        )

    def _build_plan(self) -> Optional[_FusionPlan]:
        self._mlp_acc = None
        if not self._can_use_original_semantics():
            return None
        if not self.mlp.is_gated:
            return None
        qkv = self.self_attn.qkv_proj
        up = self.mlp.up_proj
        down = self.mlp.down_proj

        attention_norm = False
        if self.fusion_mode in ("norm", "all"):
            gamma = self.input_layernorm.weight
            qkv_k = getattr(qkv, "k", None)
            attention_norm = (
                qkv_k is not None
                and _projection_supports("rmsnorm", qkv)
                and gamma.dtype == torch.bfloat16
                and gamma.is_contiguous()
                and gamma.shape == (qkv_k,)
            )
        mlp_norm = False
        if self.fusion_mode in ("norm", "all"):
            gamma = self.post_attention_layernorm.weight
            up_k = getattr(up, "k", None)
            mlp_norm = (
                up_k is not None
                and _projection_supports("rmsnorm", up)
                and gamma.dtype == torch.bfloat16
                and gamma.is_contiguous()
                and gamma.shape == (up_k,)
            )
        silu = False
        if self.fusion_mode in ("silu", "all"):
            down_k = getattr(down, "k", None)
            silu = (
                down_k is not None
                and _projection_supports("silu", down)
                and getattr(up, "n", 2 * down_k) == 2 * down_k
            )
        plan = _FusionPlan(attention_norm, mlp_norm, silu)
        self._mlp_acc = self._build_mlp_acc(plan, up, down)
        return plan if plan.any() else None

    def _build_mlp_acc(self, plan: _FusionPlan, up, down) -> Optional[_MlpAccPlan]:
        if not (plan.silu and _supports_acc_fusion(up, down)):
            return None
        try:
            tp1 = self.mlp.parallelism_config.get_ffn_tp_size() == 1
        except (AttributeError, TypeError):
            tp1 = False
        max_rows = min(
            getattr(up, "max_int32_rows", 0),
            getattr(down, "max_int32_rows", 0),
        )
        tail_ok = (
            hasattr(type(down), "silu_and_mul_quant_int32_from_acc")
            and hasattr(type(down), "forward_prequantized_int32")
            and hasattr(type(down), "dequant_add")
        )
        return _MlpAccPlan(
            up=up,
            down=down,
            tp1=tp1,
            max_rows=max_rows,
            up_k=getattr(up, "k", -1),
            tail_ok=tail_ok,
            mlp_tail_available=hasattr(type(down), "mlp_tail"),
            mlp_block_available=hasattr(type(down), "mlp_block"),
            mlp_block_add_available=hasattr(type(down), "mlp_block_add"),
            o_attn_block_available=(
                hasattr(type(down), "mlp_block_from_attn")
                and getattr(
                    type(self.self_attn.o_proj), "supports_attn_block", False
                )
            ),
            chunk_fused=(
                max_rows > 0
                and plan.attention_norm
                and plan.mlp_norm
                and tp1 and tail_ok
                and self.self_attn.tp_size == 1
                and all(
                    getattr(op, "consistent_prefill", False)
                    and getattr(op, "_fast_linear", None) is not None
                    and getattr(op, "max_int32_rows", 0) == max_rows
                    for op in (self.self_attn.qkv_proj, self.self_attn.o_proj, up, down)
                )
            ),
        )

    def _refresh_fusion_plan_if_modules_changed(self) -> Optional[_FusionPlan]:
        signature = self._structure_signature()
        if signature != self._plan_signature:
            self._plan_signature = signature
            self._fusion_plan = self._build_plan()
        return self._fusion_plan

    def fusion_summary(self) -> tuple[bool, bool, bool]:
        plan = self._fusion_plan
        if plan is None:
            return (False, False, False)
        return (plan.attention_norm, plan.mlp_norm, plan.silu)

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl,
        kv_cache: Optional[LayerKVCache] = None,
    ) -> torch.Tensor:
        plan = self._refresh_fusion_plan_if_modules_changed()
        if plan is None:
            return super().forward(hidden_states, fmha_impl, kv_cache)
        return self._forward_qwen3_ppu_fused(hidden_states, fmha_impl, kv_cache)

    def _forward_qwen3_ppu_fused(
        self, hidden_states: torch.Tensor, fmha_impl, kv_cache: Optional[LayerKVCache]
    ) -> torch.Tensor:
        plan = self._fusion_plan
        residual = hidden_states
        ma = self._mlp_acc
        # Split row-local projections only. Attention must see the full packed
        # sequence and update KV once, even if a split crosses a request.
        if (
            ma is not None
            and ma.chunk_fused
            and ma.o_attn_block_available
            and not self._acc_fusion_broken
            and residual.ndim == 2
            and residual.shape[0] > ma.max_rows
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and getattr(self.self_attn.qkv_proj, "_rmsnorm_op", False)
            and getattr(ma.down, "_mlp_o_attn_op", True)
        ):
            return self._forward_chunked_prefill(residual, fmha_impl, kv_cache, ma)
        qkv = None
        if plan.attention_norm:
            qkv = self.self_attn.qkv_proj.forward_rmsnorm_quantized(
                hidden_states,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            )
        if qkv is None:
            hidden_states = self.input_layernorm(hidden_states)
            qkv = self.self_attn.qkv_proj(hidden_states)
        attn_out = None
        if (
            ma is not None
            and not self._acc_fusion_broken
            and plan.mlp_norm
            and ma.o_attn_block_available
            and residual.ndim == 2
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and residual.shape[0] <= ma.max_rows
            and ma.tp1
            and ma.tail_ok
            and getattr(ma.down, "_mlp_o_attn_op", True)
        ):
            try:
                attn_out = _attention_from_qkv_attn_only(
                    self.self_attn, qkv, hidden_states.shape[:-1], fmha_impl, kv_cache
                )
            except Exception:  # noqa: BLE001 - keep the layer alive
                # The opt-in op mutates Q/K. Never retry on a possibly
                # normalized or rotated buffer, or after a KV append.
                if _QK_ROPE:
                    raise
                attn_out = None
            if attn_out is not None:
                try:
                    o_proj = self.self_attn.o_proj
                    out = ma.down.mlp_block_from_attn(
                        o_proj,
                        ma.up,
                        attn_out,
                        o_proj.weight_scale,
                        o_proj.bias,
                        residual,
                        self.post_attention_layernorm.weight,
                        self.post_attention_layernorm.variance_epsilon,
                        ma.up.weight_scale,
                        ma.up.bias,
                        ma.down.weight_scale,
                        ma.down.bias,
                    )
                    return out
                except Exception:  # noqa: BLE001 - keep the layer alive
                    ma.down._mlp_o_attn_op = False
                    logger.exception(
                        "fused mlp_block_from_attn failed; falling back"
                    )
                    try:
                        attn_out = self.self_attn.o_proj(attn_out)
                    except Exception:  # noqa: BLE001
                        if _QK_ROPE:
                            raise
                        attn_out = None
        if attn_out is None:
            attn_out = _attention_from_qkv(
                self.self_attn, qkv, hidden_states.shape[:-1], fmha_impl, kv_cache
            )

        if (
            ma is not None
            and not self._acc_fusion_broken
            and plan.mlp_norm
            and ma.mlp_block_add_available
            and attn_out.ndim == 2
            and attn_out.shape[0] <= ma.max_rows
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and residual.shape == (attn_out.shape[0], ma.up_k)
            and ma.tp1
            and ma.tail_ok
            and getattr(ma.down, "_mlp_block_add_op", True)
        ):
            try:
                out = ma.down.mlp_block_add(
                    ma.up,
                    residual,
                    attn_out,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    ma.up.weight_scale,
                    ma.up.bias,
                    ma.down.weight_scale,
                    ma.down.bias,
                )
                return out
            except Exception:  # noqa: BLE001 - keep the layer alive
                ma.down._mlp_block_add_op = False
                logger.exception(
                    "fused mlp_block_add failed; falling back to separate kernels"
                )
        hidden_states = residual + attn_out

        residual = hidden_states
        up = None
        down = None
        acc_fused = (
            ma is not None
            and hidden_states.ndim == 2
            and not self._acc_fusion_broken
            and hidden_states.shape[0] <= ma.max_rows
        )
        if acc_fused:
            try:
                up_proj = ma.up
                down_proj = ma.down
                if (
                    plan.mlp_norm
                    and ma.mlp_block_available
                    and ma.tp1
                    and ma.tail_ok
                    and residual.dtype == torch.bfloat16
                    and residual.is_contiguous()
                    and residual.shape == (hidden_states.shape[0], ma.up_k)
                    and getattr(down_proj, "_mlp_block_op", True)
                ):
                    try:
                        out = down_proj.mlp_block(
                            up_proj,
                            hidden_states,
                            self.post_attention_layernorm.weight,
                            self.post_attention_layernorm.variance_epsilon,
                            up_proj.weight_scale,
                            up_proj.bias,
                            residual,
                            down_proj.weight_scale,
                            down_proj.bias,
                        )
                        return out
                    except Exception:  # noqa: BLE001 - keep the layer alive
                        down_proj._mlp_block_op = False
                        logger.exception(
                            "fused mlp_block failed; falling back to separate kernels"
                        )
                if plan.mlp_norm:
                    state = up_proj.forward_rmsnorm_quantized_int32(
                        hidden_states,
                        self.post_attention_layernorm.weight,
                        self.post_attention_layernorm.variance_epsilon,
                    )
                else:
                    state = up_proj.forward_quantized_int32(
                        self.post_attention_layernorm(hidden_states)
                    )
                fused_tail = (
                    ma.tp1
                    and residual.dtype == torch.bfloat16
                    and residual.is_contiguous()
                    and residual.shape == (state[2], ma.up_k)
                    and ma.tail_ok
                    and state[2] <= ma.max_rows
                )
                if fused_tail:
                    if (
                        ma.mlp_tail_available
                        and getattr(down_proj, "_mlp_tail_op", False)
                    ):
                        try:
                            out = down_proj.mlp_tail(
                                state[0],
                                state[1],
                                up_proj.weight_scale,
                                up_proj.bias,
                                residual,
                                down_proj.weight_scale,
                                down_proj.bias,
                                state[2],
                            )
                            return out
                        except Exception:  # noqa: BLE001 - keep the layer alive
                            down_proj._mlp_tail_op = False
                            logger.exception(
                                "fused mlp_tail failed; falling back to separate kernels"
                            )
                    q, s = down_proj.silu_and_mul_quant_int32_from_acc(
                        state[0],
                        state[1],
                        up_proj.weight_scale,
                        up_proj.bias,
                        rows=state[2],
                    )
                    dacc, _, drows = down_proj.forward_prequantized_int32(q, s)
                    # TP=1: no allreduce, so the dequant can absorb the residual.
                    return down_proj.dequant_add(
                        dacc,
                        s,
                        down_proj.weight_scale,
                        residual,
                        down_proj.bias,
                        rows=drows,
                    )
                down = down_proj.forward_silu_and_mul_from_acc(
                    state[0],
                    state[1],
                    up_proj.weight_scale,
                    up_proj.bias,
                    rows=state[2],
                )
            except Exception:  # noqa: BLE001 - keep the layer alive
                self._acc_fusion_broken = True
                down = None
                logger.exception(
                    "PPU int8 int32-accumulator MLP fusion failed; "
                    "falling back to the separate quant/SiLU path"
                )
        if down is None:
            up = None
            if plan.mlp_norm:
                up = self.mlp.up_proj.forward_rmsnorm_quantized(
                    hidden_states,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                )
            if up is None:
                hidden_states = self.post_attention_layernorm(hidden_states)
                up = self.mlp.up_proj(hidden_states)
            if plan.silu:
                down = self.mlp.down_proj.forward_silu_and_mul_quantized(up)
            if down is None:
                down = self.mlp.down_proj(self.mlp.act_fn(up))
        down = _apply_output_allreduce(self.mlp, down)
        return residual + down

    def _forward_chunked_prefill(self, residual, fmha_impl, kv_cache, ma):
        # Preserve the prebuilt QKV and post-attention arithmetic on both
        # sides of the scratch cap. The Triton fallback uses different FP32
        # division / reduction semantics near INT8 rounding boundaries.
        parts = residual.split(ma.max_rows, dim=0)
        qkv = torch.cat([
            self.self_attn.qkv_proj.forward_rmsnorm_quantized(
                x, self.input_layernorm.weight, self.input_layernorm.variance_epsilon
            )
            for x in parts
        ], dim=0)
        attn = _attention_from_qkv_attn_only(
            self.self_attn, qkv, residual.shape[:-1], fmha_impl, kv_cache
        )
        del qkv
        o = self.self_attn.o_proj
        post = self.post_attention_layernorm
        return torch.cat([
            ma.down.mlp_block_from_attn(
                o, ma.up, x, o.weight_scale, o.bias, r, post.weight,
                post.variance_epsilon, ma.up.weight_scale, ma.up.bias,
                ma.down.weight_scale, ma.down.bias,
            )
            for x, r in zip(attn.split(ma.max_rows, dim=0), parts)
        ], dim=0)


_DECODER_FORWARD = id(Qwen3PpuInt8DecoderLayer.forward)


def _chain_ready(layer, cap):
    if not _module_is_standard(layer, Qwen3PpuInt8DecoderLayer, _DECODER_FORWARD):
        return False
    if layer._refresh_fusion_plan_if_modules_changed() is None:
        return False
    ma = layer._mlp_acc
    if (ma is None or not ma.chunk_fused or not ma.o_attn_block_available
            or layer._acc_fusion_broken or ma.max_rows != cap
            or not getattr(ma.down, "_mlp_o_attn_op", True)
            or not hasattr(ma.down, "mlp_block_from_attn_next")
            or not hasattr(ma.down._fast_linear, "mlp_block_from_attn_next")):
        return False
    qkv = layer.self_attn.qkv_proj
    o = layer.self_attn.o_proj
    if not getattr(qkv, "_rmsnorm_op", False):
        return False
    return all(
        (op.k, op.n) == shape and op.bias is None and not op._acblas_disabled
        for op, shape in ((qkv, (1024, 4096)), (o, (2048, 1024)),
                          (ma.up, (1024, 6144)), (ma.down, (3072, 1024)))
    )


def try_prefill_chain(layers, hidden, fmha, cache):
    """Keep all carry tensors local. Only reject *before* writing any KV."""
    if (len(layers) != 28 or type(layers[0]) is not Qwen3PpuInt8DecoderLayer
            or torch.is_grad_enabled() or hidden.ndim != 2 or hidden.shape[1] != 1024
            or not hidden.shape[0] or hidden.dtype != torch.bfloat16
            or not hidden.is_cuda or not hidden.is_contiguous()
            or _global_hooks_present()):
        return None
    from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
        PyFlashinferPrefillImpl, PyFlashinferPagedPrefillImpl,
    )

    if (type(fmha) not in (PyFlashinferPrefillImpl, PyFlashinferPagedPrefillImpl)
            or fmha.attn_inputs.is_cuda_graph or "forward" in fmha.__dict__):
        return None
    cap = getattr(getattr(layers[0].self_attn, "qkv_proj", None), "max_int32_rows", 0)
    if not 0 < cap <= 4096 or not all(_chain_ready(layer, cap) for layer in layers):
        return None
    if _CHUNK_OUTPUT and hidden.shape[0] > cap and all(
        hasattr(op, method) and hasattr(getattr(op, "_fast_linear", None), method)
        for layer in layers
        for op, method in ((layer.self_attn.qkv_proj, "qwen3_chunked_qkv"),
                           (layer._mlp_acc.down, "qwen3_chunked_block"))
    ):
        return _run_chunked_prefill_chain(layers, hidden, fmha, cache, cap)
    return _run_prefill_chain(layers, hidden, fmha, cache, cap)


def _run_chunked_prefill_chain(layers, hidden, fmha, cache, cap):
    """Chunk only row-local work. Every attention sees one full QKV tensor."""
    first = layers[0]
    qkv = first.self_attn.qkv_proj.qwen3_chunked_qkv(hidden, first.input_layernorm, cap)
    for i, layer in enumerate(layers):
        attn = _attention_from_qkv_attn_only(
            layer.self_attn, qkv, hidden.shape[:-1], fmha,
            cache.get_layer_cache(i) if cache is not None else None,
        )
        del qkv
        ma = layer._mlp_acc
        following = layers[i + 1] if i + 1 < len(layers) else None
        hidden, qkv = ma.down.qwen3_chunked_block(
            layer.self_attn.o_proj, ma.up, attn, hidden, layer.post_attention_layernorm,
            cap, following,
        )
        del attn
    return hidden


def _run_prefill_chain(layers, hidden, fmha, cache, cap):
    # Only row-local projections are chunked. Never split attention or append
    # pages twice. The paired return keeps the residual available for O.
    first = layers[0]
    norm = first.input_layernorm
    residuals = (hidden,) if hidden.shape[0] <= cap else hidden.split(cap)
    projected = [
        first.self_attn.qkv_proj.forward_rmsnorm_quantized(
            h, norm.weight, norm.variance_epsilon
        ) for h in residuals
    ]
    for i, layer in enumerate(layers):
        ma = layer._mlp_acc
        qkv = projected[0] if len(projected) == 1 else torch.cat(projected)
        del projected
        attn = _attention_from_qkv_attn_only(
            layer.self_attn, qkv, hidden.shape[:-1], fmha,
            cache.get_layer_cache(i) if cache is not None else None,
        )
        del qkv
        o = layer.self_attn.o_proj
        post = layer.post_attention_layernorm
        parts = (attn,) if len(residuals) == 1 else attn.split(cap)
        if i + 1 == len(layers):
            result = [
                ma.down.mlp_block_from_attn(
                    o, ma.up, x, o.weight_scale, o.bias, h, post.weight,
                    post.variance_epsilon, ma.up.weight_scale, ma.up.bias,
                    ma.down.weight_scale, ma.down.bias,
                ) for x, h in zip(parts, residuals)
            ]
            return result[0] if len(result) == 1 else torch.cat(result)
        following = layers[i + 1]
        residuals, projected = zip(*(
            ma.down.mlp_block_from_attn_next(
                o, ma.up, x, h, post, following.self_attn.qkv_proj,
                following.input_layernorm,
            ) for x, h in zip(parts, residuals)
        ))
        del parts, attn


def _layer_widths(layer_weights) -> tuple[Optional[int], Optional[int]]:
    hidden = layer_weights.get(W.pre_ln_gamma)
    if hidden is None:
        return None, None
    down = layer_weights.get(W.ffn_w2)
    return hidden.numel(), None if down is None else down.shape[0]


def _select_ppu_qwen3_layer_class(
    config,
    parallelism_config,
    layer_weights,
    quant_config,
    mode: str,
) -> type:
    if not is_ppu() or mode not in _FUSION_MODES or quant_config is None:
        return Qwen3DecoderLayer
    get_method = getattr(quant_config, "get_method", None)
    if not callable(get_method):
        return Qwen3DecoderLayer
    try:
        if get_method() != _W8A8_INT8_METHOD:
            return Qwen3DecoderLayer
    except Exception:
        return Qwen3DecoderLayer
    hidden_width, down_width = _layer_widths(layer_weights)
    if hidden_width is None or down_width is None:
        return Qwen3DecoderLayer
    norm_ok = mode in ("norm", "all") and dense_fusion_supported_width(hidden_width)
    silu_ok = mode in ("silu", "all") and dense_fusion_supported_width(down_width)
    return Qwen3PpuInt8DecoderLayer if (norm_ok or silu_ok) else Qwen3DecoderLayer


def select_ppu_qwen3_layer_class(
    config,
    parallelism_config,
    layer_weights,
    quant_config,
    mode: str,
) -> type:
    return _select_ppu_qwen3_layer_class(
        config, parallelism_config, layer_weights, quant_config, mode
    )
