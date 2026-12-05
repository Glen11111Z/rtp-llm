"""Branch-local fast path on top of the migrated PPU W8A8 Linear.

The migrated implementation pays host-side overhead that the fused Qwen3
decoder does not need:

* a per-GEMM ``configure_deep_gemm_num_sms`` context manager whose get/set is a
  semantic no-op (the wheel default is already in effect process-wide),
* redundant ``view``/``reshape``/same-dtype ``to`` calls on already-2D
  activations, and
* per-call allocations for the quantized activation and its per-token scale.

All are reimplemented here as overrides instead of editing the migrated files,
so the baseline module stays byte-identical. The quant scratch buffers are
thread-local, bucketed by capacity, and only ever handed to kernels that run
later on the same CUDA stream, so stream order keeps reuse safe.
``install_fast_linear`` replaces the registered baseline strategy; every other
caller (benchmarks, unit tests) keeps using the original class.
"""

import logging
import threading
from typing import Optional

import torch
import triton

from rtp_llm.models_py.kernels.ppu.deepgemm_wrapper import int8_gemm_nt
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
    _per_token_quant_int8_kernel,
    per_token_quant_int8,
)
from rtp_llm.models_py.modules.factory.linear import LinearFactory

from .int8_deepgemm_linear import PpuInt8DeepGemmLinear

logger = logging.getLogger(__name__)

# Prefill M varies per step; bucket the scratch capacity instead of caching
# exact shapes. Buffers are per thread and shared across layers, which is safe
# because every consumer is enqueued on the same stream right after the write.
_SCRATCH_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096)
_SCRATCH_MAX_ENTRIES = 64
_scratch_local = threading.local()


def _capacity_for(rows: int) -> int | None:
    if rows <= _SCRATCH_BUCKETS[0]:
        return _SCRATCH_BUCKETS[0]
    if rows > _SCRATCH_BUCKETS[-1]:
        return None
    capacity = _SCRATCH_BUCKETS[0]
    while capacity < rows:
        capacity <<= 1
    return capacity


def _scratch_state() -> dict:
    state = getattr(_scratch_local, "state", None)
    if state is None:
        state = _scratch_local.state = {"bases": {}, "views": {}, "out_bases": {}, "out_views": {}}
    return state


def _quant_scratch(
    rows: int, width: int, device: torch.device
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    capacity = _capacity_for(rows)
    if capacity is None:
        return None, None

    state = _scratch_state()
    bases, views = state["bases"], state["views"]

    base_key = (device, width, capacity)
    base = bases.get(base_key)
    if base is None:
        base = (
            torch.empty((capacity, width), dtype=torch.int8, device=device),
            torch.empty((capacity, 1), dtype=torch.float32, device=device),
        )
        bases[base_key] = base
        if len(bases) > _SCRATCH_MAX_ENTRIES:
            bases.pop(next(iter(bases)))

    # Cache the row-shaped views too: every layer in a step calls with the same
    # rows, and a fresh slice would otherwise cost as much as the allocation it
    # replaced.
    view_key = (device, width, capacity, rows)
    entry = views.get(view_key)
    if entry is None:
        q_base, scale_base = base
        entry = (q_base[:rows], scale_base[:rows])
        views[view_key] = entry
        if len(views) > _SCRATCH_MAX_ENTRIES:
            views.pop(next(iter(views)))
    return entry


def linear_out_scratch(
    rows: int, width: int, device: torch.device
) -> torch.Tensor | None:
    """Caller-provided BF16 GEMM output for the fused decoder (TP=1 only)."""
    capacity = _capacity_for(rows)
    if capacity is None:
        return None
    state = _scratch_state()
    bases, views = state["out_bases"], state["out_views"]
    base_key = (device, width, capacity)
    base = bases.get(base_key)
    if base is None:
        base = torch.empty((capacity, width), dtype=torch.bfloat16, device=device)
        bases[base_key] = base
        if len(bases) > _SCRATCH_MAX_ENTRIES:
            bases.pop(next(iter(bases)))
    view_key = (device, width, capacity, rows)
    view = views.get(view_key)
    if view is None:
        view = base[:rows]
        views[view_key] = view
        if len(views) > _SCRATCH_MAX_ENTRIES:
            views.pop(next(iter(views)))
    return view


def _per_token_quant_int8_2d(
    x: torch.Tensor,
    out_q: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Skip the contiguous + view chain when ``x`` is already 2D contiguous."""
    if x.dim() != 2 or not x.is_contiguous():
        return per_token_quant_int8(x)

    if out_q is None or out_scale is None:
        x_q = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty(
            (x.shape[0], 1),
            device=x.device,
            dtype=torch.float32,
        )
    else:
        x_q, scales = out_q, out_scale
    if x.numel() == 0:
        return x_q, scales

    n_cols = x.shape[-1]
    block = triton.next_power_of_2(n_cols)
    num_warps = min(max(block // 256, 1), 8)
    _per_token_quant_int8_kernel[(x.shape[0],)](
        x,
        x_q,
        scales,
        stride_x=x.stride(-2),
        stride_xq=x_q.stride(-2),
        n_cols=n_cols,
        BLOCK=block,
        num_warps=num_warps,
        num_stages=1,
    )
    return x_q, scales


class PpuInt8DeepGemmLinearFast(PpuInt8DeepGemmLinear):
    """Same math as ``PpuInt8DeepGemmLinear`` with the 2D host fast paths."""

    SUPPORTS_OUT_BUFFER = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.shape[-1] != self.k:
            raise ValueError(
                f"W8A8 Linear expected input K={self.k}, got {input.shape[-1]}"
            )
        input_2d = input if input.ndim == 2 else input.reshape(-1, self.k)
        if input_2d.shape[0] == 0:
            return input.new_empty((*input.shape[:-1], self.n))

        q_buf = scale_buf = None
        if input_2d is input and input_2d.is_contiguous():
            q_buf, scale_buf = _quant_scratch(
                input_2d.shape[0], self.k, input_2d.device
            )
        input_q, input_scale = _per_token_quant_int8_2d(input_2d, q_buf, scale_buf)
        output = self.forward_quantized(input_q, input_scale, output_dtype=input.dtype)
        return output if output.ndim == input.ndim else output.view(*input.shape[:-1], self.n)

    def forward_silu_and_mul_quantized(
        self, gate_up: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> Optional[torch.Tensor]:
        if not self.supports_ppu_dense_fusion(
            "silu", gate_up.shape[-1] if gate_up.ndim else 0
        ) or not self._supports_fusion_input(gate_up, 2 * self.k):
            return None
        if gate_up.ndim != 2:
            return super().forward_silu_and_mul_quantized(gate_up)

        q_buf, scale_buf = _quant_scratch(gate_up.shape[0], self.k, gate_up.device)
        if q_buf is None:
            return super().forward_silu_and_mul_quantized(gate_up)

        from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_dense_silu_mul_int8_quant import (
            silu_mul_per_token_quant_int8_dense,
        )

        q, scale = silu_mul_per_token_quant_int8_dense(
            gate_up, out_q=q_buf, out_scale=scale_buf
        )
        return self.forward_quantized(q, scale, output_dtype=gate_up.dtype, out=out)

    def forward_rmsnorm_quantized(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, *, out: torch.Tensor | None = None
    ) -> Optional[torch.Tensor]:
        if (
            not self.supports_ppu_dense_fusion("rmsnorm", self.k)
            or not self._supports_fusion_input(x, self.k)
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
            or weight.shape != (self.k,)
            or not weight.is_contiguous()
        ):
            return None
        if x.ndim != 2:
            return super().forward_rmsnorm_quantized(x, weight, eps)

        q_buf, scale_buf = _quant_scratch(x.shape[0], self.k, x.device)
        if q_buf is None:
            return super().forward_rmsnorm_quantized(x, weight, eps)

        from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
            rmsnorm_per_token_quant_int8_dense,
        )

        q, scale = rmsnorm_per_token_quant_int8_dense(
            x, weight, eps, out_q=q_buf, out_scale=scale_buf
        )
        return self.forward_quantized(q, scale, output_dtype=x.dtype, out=out)

    def forward_quantized(
        self,
        input_q: torch.Tensor,
        input_scale: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_q.ndim == 0 or input_q.shape[-1] != self.k:
            raise ValueError(f"Expected quantized activation [..., {self.k}], got {input_q.shape}")
        if (
            input_q.dtype != torch.int8
            or input_scale.dtype != torch.float32
            or input_scale.shape != (*input_q.shape[:-1], 1)
            or input_q.device != self.weight.device
            or input_scale.device != input_q.device
            or not input_q.is_contiguous()
            or not input_scale.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous INT8 activation and FP32 scale [..., 1] "
                "on the Linear weight device"
            )

        output_shape = (*input_q.shape[:-1], self.n)
        if input_q.ndim != 2 or input_q.shape[-1] != self.k:
            input_q = input_q.view(-1, self.k)
        if input_scale.ndim != 2 or input_scale.shape[-1] != 1:
            input_scale = input_scale.view(-1, 1)
        rows = input_q.shape[0]
        if rows == 0:
            return input_q.new_empty(output_shape, dtype=output_dtype)

        if out is not None and (
            output_dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or out.device != input_q.device
            or out.shape != (rows, self.n)
            or not out.is_contiguous()
        ):
            out = None
        output = out if out is not None else input_q.new_empty((rows, self.n), dtype=torch.bfloat16)
        # num_sms is the wheel default, already in effect process-wide; the
        # migrated per-call context manager only added pybind round trips.
        int8_gemm_nt(
            (input_q, input_scale),
            (self.weight, self.weight_scale),
            output,
        )
        if self.bias is not None:
            output.add_(self.bias.to(output.dtype))
        if output.dtype != output_dtype:
            output = output.to(output_dtype)
        return output if output.shape == output_shape else output.view(output_shape)


def install_fast_linear() -> bool:
    """Swap the registered baseline strategy for the fast subclass.

    Returns ``False`` (and leaves the baseline in place) when the factory shape
    is not what we expect, so callers can fall back without failing model load.
    """
    strategies = LinearFactory._strategies
    if PpuInt8DeepGemmLinearFast in strategies:
        return True
    try:
        strategies.remove(PpuInt8DeepGemmLinear)
    except ValueError:
        logger.warning(
            "[ppu int8 fast linear] baseline strategy not registered yet; "
            "keeping the migrated implementation"
        )
        return False
    strategies.append(PpuInt8DeepGemmLinearFast)
    logger.info("[ppu int8 fast linear] registered host-fast W8A8 Linear strategy")
    return True
