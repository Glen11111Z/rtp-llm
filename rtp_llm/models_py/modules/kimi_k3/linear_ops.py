"""K3-local linear projection predicates and fused BF16 helpers."""

from __future__ import annotations

from math import prod
from typing import Optional

import torch


def is_f16_linear(projection) -> bool:
    try:
        return bool(projection.is_f16_linear)
    except AttributeError:
        pass
    try:
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
            CudaF16Linear,
        )
    except ImportError:
        return False
    return type(projection) is CudaF16Linear


def is_fp8_gemm_linear(projection) -> bool:
    try:
        return bool(projection.is_fp8_gemm_linear)
    except AttributeError:
        pass
    try:
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
            CudaFp8GEMMLinear,
        )
    except ImportError:
        return False
    return type(projection) is CudaFp8GEMMLinear


def is_fp8_natural(projection) -> bool:
    try:
        return bool(projection.is_fp8_natural)
    except AttributeError:
        return False


def linear_add(
    input: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """Apply addmm to a same-shaped residual using PyTorch's math policy."""
    shape = (*input.shape[:-1], weight.shape[0])
    if tuple(residual.shape) != shape:
        raise ValueError("Projection residual must match the output shape")
    rows = prod(input.shape[:-1])
    x = input.reshape(rows, input.shape[-1])
    residual_2d = residual.reshape(rows, weight.shape[0])
    result = torch.addmm(residual_2d, x, weight.t())
    return result.reshape(shape)


def linear_add_inplace(
    input: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """Consume an owned residual in an addmm epilogue."""
    shape = (*input.shape[:-1], weight.shape[0])
    if tuple(residual.shape) != shape:
        raise ValueError("Projection residual must match the output shape")
    if not residual.is_contiguous():
        raise ValueError("in-place projection residual must be contiguous")
    rows = prod(input.shape[:-1])
    result = residual.reshape(rows, weight.shape[0]).addmm_(
        input.reshape(rows, input.shape[-1]), weight.t()
    )
    return result.reshape(shape)


def supports_skip_head_mid(
    projection, input: torch.Tensor, head_splits: tuple[int, int, int]
) -> bool:
    try:
        fn = projection.supports_skip_head_mid
    except AttributeError:
        fn = None
    if fn is not None:
        return bool(fn(input, head_splits))
    if not is_f16_linear(projection):
        return False
    if len(head_splits) != 3 or min(head_splits) <= 0:
        return False
    left, middle, right = head_splits
    if any(part % 64 for part in head_splits) or projection.weight.shape[0] % (
        left + right
    ):
        return False
    if (
        projection.bias is not None
        or input.ndim != 2
        or not input.is_cuda
        or input.dtype != projection.weight.dtype
        or input.dtype != torch.bfloat16
        or input.device != projection.weight.device
        or input.shape[1] != projection.weight.shape[1]
        or not input.is_contiguous()
        or not projection.weight.T.is_contiguous()
        or torch.cuda.get_device_capability(input.device)[0] != 10
    ):
        return False
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
        has_bf16_gemm_nt_skip_head_mid,
    )

    return has_bf16_gemm_nt_skip_head_mid()


def forward_skip_head_mid(
    projection,
    input: torch.Tensor,
    head_splits: tuple[int, int, int],
    *,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project each head around an untouched middle gap in a reusable buffer."""
    try:
        fn = projection.forward_skip_head_mid
    except AttributeError:
        fn = None
    if fn is not None:
        return (
            fn(input, head_splits)
            if output is None
            else fn(input, head_splits, output=output)
        )
    if not supports_skip_head_mid(projection, input, head_splits):
        raise RuntimeError("BF16 skip-head-mid projection is unavailable")
    left, middle, right = head_splits
    heads = projection.weight.shape[0] // (left + right)
    shape = (input.shape[0], heads * (left + middle + right))
    if output is None:
        output = torch.empty(shape, dtype=input.dtype, device=input.device)
    if (
        tuple(output.shape) != shape
        or output.dtype != input.dtype
        or output.device != input.device
        or not output.is_contiguous()
    ):
        raise ValueError("skip-head-mid output buffer does not match the projection")
    if input.shape[0] == 0:
        return output
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
        bf16_gemm_nt_skip_head_mid,
    )

    bf16_gemm_nt_skip_head_mid(input, projection.weight, output, head_splits)
    return output
