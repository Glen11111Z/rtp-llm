import math
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from rtp_llm.models_py.utils.nvfp4_types import Fp8Activation


@triton.jit(do_not_specialize=["rows", "cols", "stride_o", "stride_a", "stride_g"])
def _gate_sigmoid_mul_kernel(
    out_ptr,
    attn_ptr,
    gate_ptr,
    mask_ptr,
    rows,
    cols,
    stride_o,
    stride_a,
    stride_g,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    offs = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = offs < cols
    out_row = out_ptr + row * stride_o + offs
    if HAS_MASK:
        valid = tl.load(mask_ptr + row) != 0
        if not valid:
            tl.store(
                out_row,
                tl.zeros((BLOCK_N,), dtype=out_ptr.dtype.element_ty),
                mask=col_mask,
            )
            return
    a = tl.load(attn_ptr + row * stride_a + offs, mask=col_mask, other=0.0)
    g = tl.load(gate_ptr + row * stride_g + offs, mask=col_mask, other=0.0)
    g_sig = tl.sigmoid(g.to(tl.float32)).to(g.dtype)
    res = (a.to(tl.float32) * g_sig.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_row, res, mask=col_mask)


def gate_sigmoid_mul(
    attn_out: torch.Tensor, gate: torch.Tensor, valid_mask: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        not attn_out.is_cuda
        or not gate.is_cuda
        or attn_out.ndim != 2
        or gate.shape != attn_out.shape
        or (
            valid_mask is not None
            and (
                not valid_mask.is_cuda
                or valid_mask.ndim != 1
                or valid_mask.shape[0] != attn_out.shape[0]
            )
        )
    ):
        result = attn_out * gate.sigmoid()
        return (
            result
            if valid_mask is None
            else torch.where(valid_mask[:, None], result, 0)
        )
    rows, cols = attn_out.shape
    if rows == 0 or cols == 0:
        return torch.empty_like(attn_out)
    a = attn_out if attn_out.stride(1) == 1 else attn_out.contiguous()
    g = gate if gate.stride(1) == 1 else gate.contiguous()
    out = torch.empty_like(a)
    mask_tensor = valid_mask.contiguous() if valid_mask is not None else out
    block_n = 1024
    grid = (rows, triton.cdiv(cols, block_n))
    _gate_sigmoid_mul_kernel[grid](
        out,
        a,
        g,
        mask_tensor,
        rows,
        cols,
        out.stride(0),
        a.stride(0),
        g.stride(0),
        HAS_MASK=valid_mask is not None,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out



@triton.jit
def store_group128(values, out, scales, token, M, K: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    values = values.to(tl.bfloat16).to(tl.float32)
    grouped = tl.reshape(tl.where(cols < K, values, 0.0), (BLOCK // 128, 128))
    amax = tl.maximum(tl.max(tl.abs(grouped), axis=1), 1.0e-4)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax / 448.0, 1.0e-10))))
    quantized = tl.reshape(
        tl.minimum(tl.maximum(grouped / scale[:, None], -448.0), 448.0), (BLOCK,)
    )
    tl.store(out + token * K + cols, quantized, cols < K)
    groups = tl.arange(0, BLOCK // 128)
    exp = (scale.to(tl.int32, bitcast=True) >> 23) & 255
    exp = tl.where(groups < K // 128, exp, 127)
    exp4 = tl.reshape(exp, (BLOCK // 512, 4))
    shifts = tl.arange(0, 4) * 8
    packed = tl.sum(exp4 << shifts[None, :], axis=1)
    pg = tl.arange(0, BLOCK // 512)
    aligned_m = tl.cdiv(M, 4) * 4
    tl.store(scales + pg * aligned_m + token, packed, pg < triton.cdiv(K, 512))
    if token == 0:
        padding = M + tl.arange(0, 4)
        tl.store(
            scales + pg[:, None] * aligned_m + padding[None, :],
            0x7F7F7F7F,
            (pg[:, None] < triton.cdiv(K, 512)) & (padding[None, :] < aligned_m),
        )


def is_fp8_attn_res_supported(
    prefix_sum,
    block_residual,
    norm_weight,
    projection_weight,
    output_norm_weight,
    delta,
    active_blocks,
    block_write_idx,
):
    if (
        not prefix_sum.is_cuda
        or prefix_sum.ndim != 2
        or prefix_sum.shape[0] == 0
        or prefix_sum.shape[1] != 7168
        or prefix_sum.stride(-1) != 1
        or prefix_sum.dtype != torch.bfloat16
        or active_blocks < 0
        or active_blocks > 8
        or block_residual.ndim != 3
        or block_residual.shape[0] != prefix_sum.shape[0]
        or block_residual.shape[2] != prefix_sum.shape[1]
        or block_residual.shape[1] < active_blocks
        or block_residual.stride(-1) != 1
        or block_residual.dtype != prefix_sum.dtype
        or block_residual.device != prefix_sum.device
        or block_write_idx < -1
        or block_write_idx >= block_residual.shape[1]
    ):
        return False
    if delta is not None and (
        delta.shape != prefix_sum.shape
        or delta.stride(-1) != 1
        or delta.dtype != prefix_sum.dtype
        or delta.device != prefix_sum.device
    ):
        return False
    required_weights = (norm_weight, projection_weight)
    if not all(
        weight is not None
        and weight.device == prefix_sum.device
        and weight.numel() == prefix_sum.shape[1]
        and weight.is_contiguous()
        for weight in required_weights
    ):
        return False
    if output_norm_weight is not None and (
        output_norm_weight.device != prefix_sum.device
        or output_norm_weight.numel() != prefix_sum.shape[1]
        or not output_norm_weight.is_contiguous()
    ):
        return False
    return True


@triton.jit(do_not_specialize=["token_count"])
def _multi_block_attn_res_fp8_kernel(
    prefix,
    delta,
    shared_delta,
    blocks,
    norm_weight,
    projection_weight,
    output_norm_weight,
    output,
    output_scales,
    token_count,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    has_delta: tl.constexpr,
    has_shared_delta: tl.constexpr,
    write_block: tl.constexpr,
    apply_output_norm: tl.constexpr,
    block_l: tl.constexpr,
    block_d: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    hidden_offsets = tl.max_contiguous(tl.arange(0, block_d), block_d)
    hidden_mask = hidden_offsets < hidden_size
    updated_prefix = tl.load(
        prefix + token * stride_prefix_m + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)
    if has_delta:
        update = tl.load(
            delta + token * stride_delta_m + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        if has_shared_delta:
            shared = tl.load(
                shared_delta + token * hidden_size + hidden_offsets,
                mask=hidden_mask,
                other=0.0,
            ).to(tl.float32)
            update = (update + shared).to(prefix.dtype.element_ty).to(tl.float32)
        updated_prefix += update
        updated_prefix = updated_prefix.to(prefix.dtype.element_ty).to(tl.float32)
        tl.store(
            prefix + token * stride_prefix_m + hidden_offsets,
            updated_prefix,
            mask=hidden_mask,
        )
    if write_block:
        tl.store(
            blocks
            + token * stride_block_m
            + block_write_idx * stride_block_r
            + hidden_offsets,
            updated_prefix,
            mask=hidden_mask,
        )

    if num_blocks == 0:
        mixed = updated_prefix
    else:
        if has_delta:
            tl.debug_barrier()
        input_projection_weight = tl.load(
            norm_weight + hidden_offsets, mask=hidden_mask, other=0.0
        ).to(tl.float32) * tl.load(
            projection_weight + hidden_offsets, mask=hidden_mask, other=0.0
        ).to(
            tl.float32
        )
        max_logit = tl.full((), -float("inf"), tl.float32)
        denominator = tl.zeros((), tl.float32)
        mixed = tl.zeros((block_d,), tl.float32)
        num_sources: tl.constexpr = num_blocks + 1
        for source_tile in range(tl.cdiv(num_sources, block_l)):
            source_offsets = source_tile * block_l + tl.arange(0, block_l)
            source_mask = source_offsets < num_sources
            is_prefix = source_offsets == num_blocks
            block_ptrs = (
                blocks
                + token * stride_block_m
                + source_offsets[:, None] * stride_block_r
                + hidden_offsets[None, :]
            )
            prefix_ptrs = (
                prefix
                + token * stride_prefix_m
                + source_offsets[:, None] * 0
                + hidden_offsets[None, :]
            )
            value_ptrs = tl.where(is_prefix[:, None], prefix_ptrs, block_ptrs)
            values = tl.load(
                value_ptrs,
                mask=source_mask[:, None] & hidden_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            inverse_rms = tl.rsqrt(
                tl.sum(values * values, axis=1) * (1.0 / hidden_size) + eps
            )
            logits = (
                tl.sum(values * input_projection_weight[None, :], axis=1) * inverse_rms
            )
            scores = tl.where(source_mask, logits, -float("inf"))

            new_max_logit = tl.maximum(max_logit, tl.max(scores, axis=0))
            old_scale = tl.exp(max_logit - new_max_logit)
            source_scales = tl.exp(scores - new_max_logit)
            denominator = denominator * old_scale + tl.sum(source_scales, axis=0)
            mixed = mixed * old_scale + tl.sum(source_scales[:, None] * values, axis=0)
            max_logit = new_max_logit

        mixed /= denominator
    if apply_output_norm:
        # Preserve both eager BF16 rounding points: the AttnRes output store
        # and RMSNorm's normalized activation before the affine multiply.
        mixed = mixed.to(prefix.dtype.element_ty).to(tl.float32)
        output_inverse_rms = tl.rsqrt(
            tl.sum(tl.where(hidden_mask, mixed * mixed, 0.0), axis=0)
            * (1.0 / hidden_size)
            + output_norm_eps
        )
        normalized = (mixed * output_inverse_rms).to(prefix.dtype.element_ty)
        gamma = tl.load(
            output_norm_weight + hidden_offsets, mask=hidden_mask, other=0.0
        ).to(tl.float32)
        mixed = normalized.to(tl.float32) * gamma
    store_group128(
        mixed, output, output_scales, token, token_count, hidden_size, block_d
    )


@torch.compiler.disable
def attn_res_fp8(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    norm_weight: torch.Tensor,
    projection_weight: torch.Tensor,
    eps: float,
    output_norm_weight: Optional[torch.Tensor] = None,
    output_norm_eps: Optional[float] = None,
    delta: Optional[torch.Tensor] = None,
    num_blocks: Optional[int] = None,
    block_write_idx: int = -1,
    shared_delta: Optional[torch.Tensor] = None,
) -> "Fp8Activation":
    from rtp_llm.models_py.utils.nvfp4_types import Fp8Activation

    active_blocks = block_residual.shape[1] if num_blocks is None else int(num_blocks)
    if not is_fp8_attn_res_supported(
        prefix_sum,
        block_residual,
        norm_weight,
        projection_weight,
        output_norm_weight,
        delta,
        active_blocks,
        block_write_idx,
    ):
        raise ValueError("unsupported input for fused AttnRes")
    if output_norm_weight is not None and output_norm_eps is None:
        raise ValueError("output_norm_eps is required when output RMSNorm is fused")
    if shared_delta is not None and (
        delta is None
        or shared_delta.shape != prefix_sum.shape
        or shared_delta.device != prefix_sum.device
        or shared_delta.dtype != prefix_sum.dtype
        or not shared_delta.is_contiguous()
    ):
        raise ValueError("FP8 AttnRes shared delta requires matching dense MoE deltas")

    m, k = prefix_sum.shape
    output = Fp8Activation(
        torch.empty((m, k), dtype=torch.float8_e4m3fn, device=prefix_sum.device),
        torch.empty(
            ((k + 511) // 512, (m + 3) // 4 * 4),
            dtype=torch.int32,
            device=prefix_sum.device,
        ),
    )
    if prefix_sum.shape[0] >= 256 or active_blocks <= 1:
        block_l, num_warps = 1, 4
    else:
        block_l, num_warps = 4, 8
    _multi_block_attn_res_fp8_kernel[(prefix_sum.shape[0],)](
        prefix_sum,
        delta,
        shared_delta,
        block_residual,
        norm_weight,
        projection_weight.reshape(-1),
        norm_weight if output_norm_weight is None else output_norm_weight,
        output.values,
        output.scale_wire,
        prefix_sum.shape[0],
        prefix_sum.stride(0),
        0 if delta is None else delta.stride(0),
        block_residual.stride(0),
        block_residual.stride(1),
        output.values.stride(0),
        num_blocks=active_blocks,
        hidden_size=prefix_sum.shape[1],
        block_write_idx=block_write_idx,
        eps=float(eps),
        output_norm_eps=(0.0 if output_norm_eps is None else float(output_norm_eps)),
        has_delta=delta is not None,
        has_shared_delta=shared_delta is not None,
        write_block=block_write_idx >= 0,
        apply_output_norm=output_norm_weight is not None,
        block_l=block_l,
        block_d=max(512, triton.next_power_of_2(prefix_sum.shape[1])),
        num_warps=num_warps,
        num_stages=2,
    )
    return output



# FP8 activation quantization and fused pointwise producers.


@triton.jit
def _store_group128(
    values, out, scales, row, rows, width: tl.constexpr, block: tl.constexpr
):
    columns = tl.arange(0, block)
    # The existing quantizer observes the BF16 result of the pointwise op.
    values = values.to(tl.bfloat16).to(tl.float32)
    groups = tl.reshape(tl.where(columns < width, values, 0.0), (block // 128, 128))
    amax = tl.maximum(tl.max(tl.abs(groups), axis=1), 1.0e-4)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax / 448.0, 1.0e-10))))
    quantized = tl.reshape(
        tl.minimum(tl.maximum(groups / scale[:, None], -448.0), 448.0), (block,)
    )
    tl.store(out + row * width + columns, quantized, columns < width)

    exponent = (scale.to(tl.int32, bitcast=True) >> 23) & 255
    # Match the existing quantizer's legacy/v2 padding at its 4M-element switch.
    pad_exponent = tl.where(rows.to(tl.int64) * width >= 4 * 1024 * 1024, 0, 0x3F)
    exponent = tl.where(
        tl.arange(0, block // 128) < width // 128, exponent, pad_exponent
    )
    packed = tl.sum(
        tl.reshape(exponent, (block // 512, 4)) << (tl.arange(0, 4)[None, :] * 8),
        axis=1,
    )
    packs = tl.arange(0, block // 512)
    aligned_rows = tl.cdiv(rows, 4) * 4
    tl.store(
        scales + packs * aligned_rows + row, packed, packs < triton.cdiv(width, 512)
    )
    if row == 0:
        padding = rows + tl.arange(0, 4)
        tl.store(
            scales + packs[:, None] * aligned_rows + padding[None, :],
            0x7F7F7F7F,
            (packs[:, None] < triton.cdiv(width, 512))
            & (padding[None, :] < aligned_rows),
        )


@triton.jit(do_not_specialize=["rows"])
def _sigmoid_mul_group128_kernel(
    x,
    gate,
    valid_rows,
    out,
    scales,
    rows,
    width: tl.constexpr,
    x_row_stride: tl.constexpr,
    gate_row_stride: tl.constexpr,
    block: tl.constexpr,
    masked: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, block)
    valid = columns < width
    if masked:
        valid = valid & tl.load(valid_rows + row)
    a = tl.load(x + row * x_row_stride + columns, valid, other=0.0).to(tl.float32)
    b = tl.load(gate + row * gate_row_stride + columns, valid, other=0.0).to(tl.float32)
    # Match BF16 eager gating: sigmoid rounds before the multiply, then the
    # grouped quantizer observes the BF16 product.
    sigmoid_bf16 = tl.sigmoid(b).to(tl.bfloat16).to(tl.float32)
    _store_group128(a * sigmoid_bf16, out, scales, row, rows, width, block)


def sigmoid_mul_per_token_group_quant_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    valid_rows: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return grouped E4M3 values and packed UE8M0 scales for ``x*sigmoid(gate)``.

    The scale layout matches ``sgl_per_token_group_quant_fp8`` with group 128,
    column-major TMA-aligned scales, and UE8M0 packing.
    """
    if x.ndim != 2 or gate.shape != x.shape:
        raise ValueError("FP8 sigmoid-mul requires matching [rows, width] inputs")
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError("FP8 sigmoid-mul requires BF16 inputs")
    if not x.is_cuda or gate.device != x.device:
        raise ValueError("FP8 sigmoid-mul inputs must share a CUDA device")
    if x.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("FP8 sigmoid-mul requires contiguous feature dimensions")
    rows, width = x.shape
    if width == 0 or width % 128:
        raise ValueError("FP8 sigmoid-mul width must be divisible by 128")
    if valid_rows is not None and (
        valid_rows.shape != (rows,)
        or valid_rows.dtype != torch.bool
        or valid_rows.device != x.device
        or not valid_rows.is_contiguous()
    ):
        raise ValueError("FP8 sigmoid-mul requires a contiguous CUDA bool row mask")

    scale_shape = ((width + 511) // 512, (rows + 3) // 4 * 4)
    if out is None:
        values = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
        scale_wire = torch.empty(scale_shape, device=x.device, dtype=torch.int32)
    else:
        values, scale_wire = out
        if (
            values.shape != x.shape
            or scale_wire.shape != scale_shape
            or values.dtype != torch.float8_e4m3fn
            or scale_wire.dtype != torch.int32
            or values.device != x.device
            or scale_wire.device != x.device
            or not values.is_contiguous()
            or not scale_wire.is_contiguous()
        ):
            raise ValueError("invalid caller-owned FP8 values or packed scales")
    if rows:
        _sigmoid_mul_group128_kernel[(rows,)](
            x,
            gate,
            x if valid_rows is None else valid_rows,
            values,
            scale_wire,
            rows,
            width,
            x.stride(0),
            gate.stride(0),
            max(512, triton.next_power_of_2(width)),
            valid_rows is not None,
        )
    return values, scale_wire.T[:rows, :]


@triton.jit(do_not_specialize=["rows"])
def _rmsnorm_sigmoid_gate_group128_kernel(
    x,
    gate,
    valid_rows,
    weight,
    out,
    scales,
    rows,
    heads: tl.constexpr,
    x_row_stride: tl.constexpr,
    x_head_stride: tl.constexpr,
    x_dim_stride: tl.constexpr,
    gate_row_stride: tl.constexpr,
    gate_head_stride: tl.constexpr,
    gate_dim_stride: tl.constexpr,
    eps: tl.constexpr,
    block: tl.constexpr,
    masked: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, block)
    head = columns // 128
    dim = columns % 128
    valid = columns < heads * 128
    if masked:
        valid = valid & tl.load(valid_rows + row)
    a = tl.load(
        x + row * x_row_stride + head * x_head_stride + dim * x_dim_stride,
        valid,
        other=0.0,
    ).to(tl.float32)
    b = tl.load(
        gate + row * gate_row_stride + head * gate_head_stride + dim * gate_dim_stride,
        valid,
        other=0.0,
    ).to(tl.float32)
    gamma = tl.load(weight + dim).to(tl.float32)
    groups = tl.reshape(a, (block // 128, 128))
    variance = tl.sum(groups * groups, axis=1) / 128.0
    # Preserve the native gated-norm kernel's BF16 rounding at quantization input.
    inverse = 1 / tl.sqrt(variance + eps)
    normalized = tl.reshape(groups * inverse[:, None], (block,))
    _store_group128(
        normalized * gamma * tl.sigmoid(b),
        out,
        scales,
        row,
        rows,
        heads * 128,
        block,
    )


def rmsnorm_sigmoid_gate_per_token_group_quant_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse per-head RMSNorm, sigmoid gate and group128 E4M3 production.

    Inputs are BF16 ``[tokens, heads, 128]``. Scales use the same packed UE8M0
    layout as ``sigmoid_mul_per_token_group_quant_fp8``.
    """
    if x.ndim != 3 or gate.shape != x.shape or x.shape[-1] != 128:
        raise ValueError(
            "FP8 gated RMSNorm requires matching [tokens, heads, 128] inputs"
        )
    if weight.shape != (128,):
        raise ValueError("FP8 gated RMSNorm requires a 128-element weight")
    if x.dtype != torch.bfloat16 or gate.dtype != x.dtype or weight.dtype != x.dtype:
        raise ValueError("FP8 gated RMSNorm requires BF16 inputs and weight")
    if not x.is_cuda or gate.device != x.device or weight.device != x.device:
        raise ValueError("FP8 gated RMSNorm tensors must share a CUDA device")
    rows, heads, _ = x.shape
    if heads <= 0:
        raise ValueError("FP8 gated RMSNorm requires at least one head")
    if valid_rows is not None and (
        valid_rows.shape != (rows,)
        or valid_rows.dtype != torch.bool
        or valid_rows.device != x.device
        or not valid_rows.is_contiguous()
    ):
        raise ValueError("FP8 gated RMSNorm requires a contiguous CUDA bool row mask")
    width = heads * 128
    out = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale_wire = torch.empty(
        ((width + 511) // 512, (rows + 3) // 4 * 4),
        device=x.device,
        dtype=torch.int32,
    )
    if rows:
        _rmsnorm_sigmoid_gate_group128_kernel[(rows,)](
            x,
            gate,
            x if valid_rows is None else valid_rows,
            weight,
            out,
            scale_wire,
            rows,
            heads,
            *x.stride(),
            *gate.stride(),
            eps,
            max(512, triton.next_power_of_2(width)),
            valid_rows is not None,
        )
    return out, scale_wire.T[:rows, :]


@triton.jit(do_not_specialize=["rows"])
def _quantize_strided_group128_kernel(
    x,
    out,
    scales,
    rows,
    row_stride: tl.constexpr,
    block_rows: tl.constexpr,
    fp32_scale: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    column = tl.arange(0, 128)
    values = tl.load(
        x + row[:, None] * row_stride + column[None, :],
        row[:, None] < rows,
        other=0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1.0e-4)
    if fp32_scale:
        # Same power-of-two scale as the native UE8M0 quantizer, without
        # materializing packed exponent bytes just to unpack them later.
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = (exponent << 23).to(tl.float32, bitcast=True)
    else:
        scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax / 448.0, 1.0e-10))))
    quantized = tl.minimum(tl.maximum(values / scale[:, None], -448.0), 448.0)
    tl.store(out + row[:, None] * 128 + column[None, :], quantized, row[:, None] < rows)

    if fp32_scale:
        tl.store(scales + row, scale, row < rows)
    else:
        exponent = (scale.to(tl.int32, bitcast=True) >> 23) & 255
        packed = tl.where(row < rows, exponent | 0x7F7F7F00, 0x7F7F7F7F)
        tl.store(scales + row, packed, row < ((rows + 3) // 4) * 4)


def quantize_strided_group128_fp8(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 [M,128]; an optional FP32 [M] destination bypasses packing."""
    if x.ndim != 2 or x.shape[1] != 128 or x.stride(1) != 1 or x.stride(0) < 128:
        raise ValueError("FP8 strided group128 input must be row-strided [M,128]")
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("FP8 strided group128 input must be CUDA BF16")
    rows = x.shape[0]
    if out is None:
        out = torch.empty((rows, 128), dtype=torch.float8_e4m3fn, device=x.device)
    elif (
        out.shape != x.shape
        or out.dtype != torch.float8_e4m3fn
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "group128 quantization requires a matching contiguous E4M3 output"
        )
    if out_scale is None:
        scales = torch.empty(
            (1, triton.cdiv(rows, 4) * 4), dtype=torch.int32, device=x.device
        ).T
    else:
        if (
            out_scale.shape != (rows,)
            or out_scale.dtype != torch.float32
            or out_scale.device != x.device
            or not out_scale.is_contiguous()
        ):
            raise ValueError(
                "group128 quantization requires a contiguous FP32 [M] scale output"
            )
        scales = out_scale
    if rows:
        block_rows = 16 if out_scale is not None else 4
        _quantize_strided_group128_kernel[(triton.cdiv(rows, block_rows),)](
            x,
            out,
            scales,
            rows,
            x.stride(0),
            block_rows,
            out_scale is not None,
            num_warps=4,
        )
    return out, scales[:rows] if out_scale is None else scales


@triton.jit
def _convert_fp8(X, Y, source, offsets, N, INV_SCALE: tl.constexpr):
    values = tl.load(X + source, offsets < N, other=0.0).to(tl.float32) * INV_SCALE
    # Preserve NaNs and saturate infinities/overflow to E4M3's finite range.
    values = tl.where(
        values != values, values, tl.minimum(tl.maximum(values, -448.0), 448.0)
    )
    tl.store(Y + offsets, values, offsets < N)


@triton.jit(do_not_specialize=["N", "SHAPE", "STRIDES"])
def _quantize(
    X,
    Y,
    N,
    INV_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    SHAPE,
    STRIDES,
    CONTIGUOUS: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if CONTIGUOUS:
        src = offsets
    else:
        src = tl.full((BLOCK,), 0, tl.int64)
        remaining = offsets
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            src += (remaining % SHAPE[dim]).to(tl.int64) * STRIDES[dim]
            remaining = remaining // SHAPE[dim]
    _convert_fp8(X, Y, src, offsets, N, INV_SCALE)


def quantize_fp8(
    x: torch.Tensor,
    scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("FP8 MLA scale must be finite and positive")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(
            f"FP8 MLA quantizer requires floating activations, got {x.dtype}"
        )
    if out is None:
        out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    if (
        out.shape != x.shape
        or out.dtype != torch.float8_e4m3fn
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("FP8 MLA quantization output buffer mismatch")
    if x.numel():
        # Runtime tuples avoid exact-shape specialization. Triton may still
        # keep a bounded set of tuple alignment variants for strided layouts.
        _quantize[(triton.cdiv(x.numel(), 1024),)](
            x,
            out,
            x.numel(),
            1.0 / scale,
            1024,
            () if x.is_contiguous() else tuple(x.shape),
            () if x.is_contiguous() else tuple(x.stride()),
            x.is_contiguous(),
        )
    return out


@triton.jit
def _quantize_operand(
    X,
    Y,
    block,
    N,
    SHAPE: tl.constexpr,
    STRIDES,
    CONTIGUOUS: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    N = N.to(tl.int64)
    if (SHAPE[0] * SHAPE[1]) % 8 == 0:
        # N = tokens * heads * features. Preserve its proven alignment without
        # specializing the token count; otherwise the tail mask scalarizes IO.
        N = tl.multiple_of(N, 8)
    if CONTIGUOUS:
        source = offsets
    else:
        # Only head/feature geometry is specialized. Token counts and strides
        # remain runtime values, with wide products for large prefix views.
        token = offsets // (SHAPE[0] * SHAPE[1])
        head = (offsets // SHAPE[1]) % SHAPE[0]
        feature = offsets % SHAPE[1]
        source = token * STRIDES[0] + head * STRIDES[1] + feature * STRIDES[2]
    _convert_fp8(X, Y, source, offsets, N, INV_SCALE)


@triton.jit(
    do_not_specialize=[
        "Q_N",
        "K_N",
        "V_N",
        "Q_BLOCKS",
        "K_BLOCKS",
        "Q_STRIDES",
        "K_STRIDES",
        "V_STRIDES",
    ]
)
def _quantize_qkv(
    Q,
    K,
    V,
    OQ,
    OK,
    OV,
    Q_N,
    K_N,
    V_N,
    Q_BLOCKS,
    K_BLOCKS,
    Q_SHAPE: tl.constexpr,
    K_SHAPE: tl.constexpr,
    V_SHAPE: tl.constexpr,
    Q_STRIDES,
    K_STRIDES,
    V_STRIDES,
    Q_CONTIGUOUS: tl.constexpr,
    K_CONTIGUOUS: tl.constexpr,
    V_CONTIGUOUS: tl.constexpr,
    Q_INV_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    # Partition CTAs, not elements: each CTA has one operand and one uniform
    # branch. Unequal Q/KV lengths need neither concatenation nor padded work.
    if block < Q_BLOCKS:
        _quantize_operand(
            Q, OQ, block, Q_N, Q_SHAPE, Q_STRIDES, Q_CONTIGUOUS, Q_INV_SCALE, BLOCK
        )
    elif block < Q_BLOCKS + K_BLOCKS:
        _quantize_operand(
            K, OK, block - Q_BLOCKS, K_N, K_SHAPE, K_STRIDES, K_CONTIGUOUS, 1.0, BLOCK
        )
    else:
        _quantize_operand(
            V,
            OV,
            block - Q_BLOCKS - K_BLOCKS,
            V_N,
            V_SHAPE,
            V_STRIDES,
            V_CONTIGUOUS,
            1.0,
            BLOCK,
        )


def quantize_qkv_fp8(q, k, v, q_scale=1.0):
    """Quantize three [tokens, heads, features] operands without staging.

    Q uses q_scale; expanded K/V use the existing unit scale. Each operand may
    have independent lengths, strides and floating dtype. Return three dense
    E4M3 tensors; there is no change to compressed KV-cache quantization.
    """
    if not math.isfinite(q_scale) or q_scale <= 0:
        raise ValueError("FP8 MLA scale must be finite and positive")
    inputs = (q, k, v)
    for x in inputs:
        if not x.is_cuda or x.device != q.device:
            raise ValueError("MLA Q/K/V must share one CUDA device")
        if x.ndim != 3 or x.shape[1] <= 0 or x.shape[2] <= 0:
            raise ValueError(
                "MLA Q/K/V require [tokens, heads, features] with positive head/feature sizes"
            )
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError("FP8 MLA quantizer requires floating activations")
    outputs = tuple(
        torch.empty_like(
            x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format
        )
        for x in inputs
    )
    block = 1024
    sizes = tuple(x.numel() for x in inputs)
    blocks = tuple(triton.cdiv(n, block) for n in sizes)
    if sum(blocks):
        _quantize_qkv[(sum(blocks),)](
            *inputs,
            *outputs,
            *sizes,
            blocks[0],
            blocks[1],
            *(tuple(x.shape[1:]) for x in inputs),
            *(tuple(x.stride()) for x in inputs),
            *(x.is_contiguous() for x in inputs),
            1.0 / q_scale,
            block,
        )
    return outputs


def quantize_kv_fp8(k, v):
    """Quantize expanded MLA K/V in one launch without staging Q."""
    for x in (k, v):
        if not x.is_cuda or x.device != k.device:
            raise ValueError("MLA K/V must share one CUDA device")
        if x.ndim != 3 or x.shape[1] <= 0 or x.shape[2] <= 0:
            raise ValueError("MLA K/V require [tokens, heads, features]")
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError("FP8 MLA quantizer requires floating activations")
    out_k, out_v = (
        torch.empty_like(
            x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format
        )
        for x in (k, v)
    )
    block = 1024
    k_blocks = triton.cdiv(k.numel(), block)
    v_blocks = triton.cdiv(v.numel(), block)
    if k_blocks + v_blocks:
        # The existing Q/K/V kernel accepts an empty Q partition. Reuse its
        # K and V branches so long historical prefixes need only one launch.
        _quantize_qkv[(k_blocks + v_blocks,)](
            k,
            k,
            v,
            out_k,
            out_k,
            out_v,
            0,
            k.numel(),
            v.numel(),
            0,
            k_blocks,
            tuple(k.shape[1:]),
            tuple(k.shape[1:]),
            tuple(v.shape[1:]),
            tuple(k.stride()),
            tuple(k.stride()),
            tuple(v.stride()),
            k.is_contiguous(),
            k.is_contiguous(),
            v.is_contiguous(),
            1.0,
            block,
        )
    return out_k, out_v
