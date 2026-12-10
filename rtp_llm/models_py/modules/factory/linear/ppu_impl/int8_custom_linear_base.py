"""Branch-local customisation layer over the migrated PPU W8A8 Linear.

The migrated ``PpuInt8DeepGemmLinear`` must stay byte-identical across
branches, but every GEMM backend we test (DeepGEMM, acblasLt) needs the same
host-side fast paths:

* 2D short-circuits before quantization,
* bucketed per-token quant scratch buffers shared across layers,
* fused RMSNorm+quant / SiLU+mul+quant entry points that hand an INT8
  activation to ``forward_quantized``.

Those live here, once. ``PpuInt8DeepGemmLinearFast`` and the acblasLt backend
are sibling subclasses: neither imports the other, and a process runs exactly
one of them (selected by ``install_fast_linear``). Backends implement
``forward_quantized`` only.
"""

import threading
from typing import Optional

import torch
import triton

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
    dense_fusion_supported_width,
)
from rtp_llm.models_py.kernels.ppu.int8_kernel.int8_quant import (
    _per_token_quant_int8_kernel,
    per_token_quant_int8,
)

from .int8_deepgemm_linear import PpuInt8DeepGemmLinear

_IS_PPU = is_ppu()

# Prefill M varies per step; bucket the scratch capacity instead of caching
# exact shapes. Buffers are per thread and shared across layers, which is safe
# because every consumer is enqueued on the same stream right after the write.
_SCRATCH_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096)
_SCRATCH_MAX_ENTRIES = 64
_scratch_local = threading.local()


def _quant_scratch(
    rows: int, width: int, device: torch.device
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    capacity = None
    for bucket in _SCRATCH_BUCKETS:
        if rows <= bucket:
            capacity = bucket
            break
    if capacity is None:
        return None, None

    state = getattr(_scratch_local, "state", None)
    if state is None:
        state = _scratch_local.state = {"bases": {}, "views": {}}
    bases, views = state["bases"], state["views"]

    base_key = (str(device), width, capacity)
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
    view_key = (str(device), width, capacity, rows)
    entry = views.get(view_key)
    if entry is None:
        q_base, scale_base = base
        entry = (q_base[:rows], scale_base[:rows])
        views[view_key] = entry
        if len(views) > _SCRATCH_MAX_ENTRIES:
            views.pop(next(iter(views)))
    return entry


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


class PpuInt8CustomFastLinearBase(PpuInt8DeepGemmLinear):
    """Shared host fast paths; subclasses only implement ``forward_quantized``."""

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
        self, gate_up: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if not self.supports_ppu_dense_fusion(
            "silu", gate_up.shape[-1] if gate_up.ndim else 0
        ) or not self._supports_fusion_input(gate_up, 2 * self.k):
            return None
        from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_dense_silu_mul_int8_quant import (
            silu_mul_per_token_quant_int8_dense,
        )

        q_buf = scale_buf = None
        if gate_up.ndim == 2:
            q_buf, scale_buf = _quant_scratch(gate_up.shape[0], self.k, gate_up.device)
        if q_buf is None:
            q, scale = silu_mul_per_token_quant_int8_dense(gate_up)
        else:
            q, scale = silu_mul_per_token_quant_int8_dense(
                gate_up, out_q=q_buf, out_scale=scale_buf
            )
        return self.forward_quantized(q, scale, output_dtype=gate_up.dtype)

    def forward_rmsnorm_quantized(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float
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
        from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
            rmsnorm_per_token_quant_int8_dense,
        )

        q_buf, scale_buf = None, None
        if x.ndim == 2:
            q_buf, scale_buf = _quant_scratch(x.shape[0], self.k, x.device)
        if q_buf is None:
            q, scale = rmsnorm_per_token_quant_int8_dense(x, weight, eps)
        else:
            q, scale = rmsnorm_per_token_quant_int8_dense(
                x, weight, eps, out_q=q_buf, out_scale=scale_buf
            )
        return self.forward_quantized(q, scale, output_dtype=x.dtype)

    def _supports_fusion_input(self, x: torch.Tensor, width: int) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.device == self.weight.device
            and x.ndim >= 1
            and x.shape[-1] == width
            and x.is_contiguous()
        )

    def supports_ppu_dense_fusion(self, operation: str, width: int) -> bool:
        if self.weight.device.type != "cuda" or not _IS_PPU:
            return False
        if operation == "rmsnorm":
            return width == self.k and dense_fusion_supported_width(width)
        if operation == "silu":
            return width == 2 * self.k and dense_fusion_supported_width(self.k)
        raise ValueError(f"Unknown PPU dense fusion operation {operation!r}")

    def forward_quantized(
        self,
        input_q: torch.Tensor,
        input_scale: torch.Tensor,
        *,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        raise NotImplementedError
