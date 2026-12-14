"""Triton sparse MLA forward kernels (BF16/FP16 & fp8_ds_mla) for SM12x / fallback."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl
from rtp_llm.models_py.utils.arch import get_sm


def is_flash_mla_gpu_supported() -> bool:
    """Return True when the current CUDA device has native flash_mla cubin support (SM90/SM10x)."""
    return torch.cuda.is_available() and get_sm()[0] in (9, 10)


@triton.jit
def _sparse_mla_fwd_kernel(
    q_ptr,
    kv_ptr,
    kv_scales_ptr,
    kv_pe_ptr,
    indices_ptr,
    out_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_k_s_t,
    stride_k_pe_t,
    stride_it,
    stride_ot,
    stride_oh,
    sm_scale,
    num_heads,
    total_kv_slots,
    topk,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8_DS: tl.constexpr,
    PE_OFFSET: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < num_heads
    offs_128 = tl.arange(0, 128)
    offs_pe = tl.arange(0, 64)
    offs_n = tl.arange(0, BLOCK_N)

    q_base = q_ptr + pid_t * stride_qt + offs_h[:, None].to(tl.int64) * stride_qh
    q0 = tl.load(q_base + offs_128[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(q_base + (128 + offs_128)[None, :], mask=mask_h[:, None], other=0.0)
    q2 = tl.load(q_base + (256 + offs_128)[None, :], mask=mask_h[:, None], other=0.0)
    q3 = tl.load(q_base + (384 + offs_128)[None, :], mask=mask_h[:, None], other=0.0)
    q_pe = tl.load(q_base + (512 + offs_pe)[None, :], mask=mask_h[:, None], other=0.0)

    m_i = tl.full([BLOCK_H], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)

    idx_row = indices_ptr + pid_t * stride_it
    for k_start in range(0, topk, BLOCK_N):
        k_offs = k_start + offs_n
        in_bounds = k_offs < topk
        raw_idx = tl.load(idx_row + k_offs, mask=in_bounds, other=-1).to(tl.int64)
        valid = in_bounds & (raw_idx >= 0) & (raw_idx < total_kv_slots)
        safe_idx = tl.where(valid, raw_idx, 0)

        kv_rows = kv_ptr + safe_idx[:, None] * stride_kt
        pe_rows = kv_pe_ptr + safe_idx[:, None] * stride_k_pe_t
        k0 = tl.load(kv_rows + offs_128[None, :], mask=valid[:, None], other=0.0)
        k1 = tl.load(
            kv_rows + (128 + offs_128)[None, :], mask=valid[:, None], other=0.0
        )
        k2 = tl.load(
            kv_rows + (256 + offs_128)[None, :], mask=valid[:, None], other=0.0
        )
        k3 = tl.load(
            kv_rows + (384 + offs_128)[None, :], mask=valid[:, None], other=0.0
        )
        k_pe = tl.load(
            pe_rows + (PE_OFFSET + offs_pe)[None, :], mask=valid[:, None], other=0.0
        )

        if IS_FP8_DS:
            # fp8_ds_mla entry layout (656B): 512 fp8 (4x128) + 4 fp32 scales + 64 bf16/fp16 k_pe.
            s_rows = kv_scales_ptr + safe_idx * stride_k_s_t
            k0 = (
                k0.to(tl.float32)
                * tl.load(s_rows + 128, mask=valid, other=0.0)[:, None]
            ).to(q0.dtype)
            k1 = (
                k1.to(tl.float32)
                * tl.load(s_rows + 129, mask=valid, other=0.0)[:, None]
            ).to(q0.dtype)
            k2 = (
                k2.to(tl.float32)
                * tl.load(s_rows + 130, mask=valid, other=0.0)[:, None]
            ).to(q0.dtype)
            k3 = (
                k3.to(tl.float32)
                * tl.load(s_rows + 131, mask=valid, other=0.0)[:, None]
            ).to(q0.dtype)

        qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        qk += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
        qk += tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
        qk += tl.dot(q3, tl.trans(k3), out_dtype=tl.float32)
        qk += tl.dot(q_pe, tl.trans(k_pe), out_dtype=tl.float32)
        qk = tl.where(valid[None, :] & mask_h[:, None], qk * sm_scale, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        # Guard empty/all-masked tiles so (-inf) - (-inf) never turns into NaN.
        safe_m = tl.where(m_new > -1e30, m_new, 0.0)
        p = tl.exp(qk - safe_m[:, None])
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - safe_m), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_cast = p.to(q0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, k0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, k1, out_dtype=tl.float32)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_cast, k2, out_dtype=tl.float32)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_cast, k3, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_ty = out_ptr.dtype.element_ty
    out_base = out_ptr + pid_t * stride_ot + offs_h[:, None].to(tl.int64) * stride_oh
    tl.store(
        out_base + offs_128[None, :],
        (acc0 * inv_l[:, None]).to(out_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (128 + offs_128)[None, :],
        (acc1 * inv_l[:, None]).to(out_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (256 + offs_128)[None, :],
        (acc2 * inv_l[:, None]).to(out_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (384 + offs_128)[None, :],
        (acc3 * inv_l[:, None]).to(out_ty),
        mask=mask_h[:, None],
    )


def _normalize_indices_2d(topk_indices: torch.Tensor) -> Tuple[torch.Tensor, int]:
    if topk_indices.dim() == 2:
        idx_2d = topk_indices
    elif topk_indices.dim() == 3:
        assert (
            topk_indices.shape[1] == 1
        ), f"Expected h_kv == 1 for sparse MLA, got {topk_indices.shape}"
        idx_2d = topk_indices[:, 0, :]
    else:
        raise ValueError(
            f"Expected 2D or 3D topk_indices, got shape {topk_indices.shape}"
        )
    idx_2d = idx_2d.contiguous()
    return idx_2d, idx_2d.shape[1]


def _torch_sparse_mla_ref(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    idx_2d: torch.Tensor,
    sm_scale: float,
    d_v: int,
) -> torch.Tensor:
    num_tokens, num_heads, _ = q.shape
    total_slots = kv_flat.shape[0]
    if total_slots == 0 or idx_2d.shape[1] == 0:
        return torch.zeros((num_tokens, num_heads, d_v), dtype=q.dtype, device=q.device)
    valid = (idx_2d >= 0) & (idx_2d < total_slots)
    safe_idx = idx_2d.clamp(min=0, max=total_slots - 1).to(torch.int64)
    gathered_k = kv_flat[safe_idx].float()
    scores = (
        torch.einsum("thd,tkd->thk", q.float(), gathered_k) * sm_scale
    ).masked_fill(~valid.unsqueeze(1), float("-inf"))
    weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.einsum("thk,tkd->thd", weights, gathered_k[..., :d_v]).to(q.dtype)


def _launch_sparse_mla_fwd(
    q: torch.Tensor,
    kv_data: torch.Tensor,
    kv_scales: torch.Tensor,
    kv_pe: torch.Tensor,
    idx_2d: torch.Tensor,
    sm_scale: float,
    total_kv_slots: int,
    topk: int,
    d_v: int,
    *,
    is_fp8_ds: bool,
) -> torch.Tensor:
    num_tokens, num_heads, _ = q.shape
    if q.stride(-1) != 1:
        q = q.contiguous()
    out = q.new_empty((num_tokens, num_heads, d_v))
    block_h, block_n = 16, 32
    _sparse_mla_fwd_kernel[(num_tokens, triton.cdiv(num_heads, block_h))](
        q,
        kv_data,
        kv_scales,
        kv_pe,
        idx_2d,
        out,
        q.stride(0),
        q.stride(1),
        kv_data.stride(0),
        kv_scales.stride(0) if is_fp8_ds else 0,
        kv_pe.stride(0),
        idx_2d.stride(0),
        out.stride(0),
        out.stride(1),
        float(sm_scale),
        num_heads,
        total_kv_slots,
        topk,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        IS_FP8_DS=is_fp8_ds,
        PE_OFFSET=264 if is_fp8_ds else 512,
    )
    return out


def triton_sparse_mla_bf16_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    global_indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
) -> torch.Tensor:
    """Compute BF16/FP16 sparse MLA attention over flat global KV cache slots."""
    num_tokens, num_heads, qk_dim = q.shape
    if num_tokens == 0:
        return q.new_empty((0, num_heads, d_v))
    idx_2d, topk = _normalize_indices_2d(global_indices)
    assert (
        idx_2d.shape[0] == num_tokens
    ), f"Mismatch between q tokens ({num_tokens}) and indices ({idx_2d.shape[0]})"

    kv_flat = kv.reshape(-1, qk_dim)
    if kv_flat.stride(-1) != 1:
        kv_flat = kv_flat.contiguous()
    if (
        d_v != 512
        or qk_dim != 576
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16)
    ):
        return _torch_sparse_mla_ref(q, kv_flat, idx_2d, sm_scale, d_v)
    return _launch_sparse_mla_fwd(
        q,
        kv_flat,
        q,
        kv_flat,
        idx_2d,
        sm_scale,
        kv_flat.shape[0],
        topk,
        d_v,
        is_fp8_ds=False,
    )


def triton_sparse_mla_fp8_ds_fwd(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    global_indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
) -> torch.Tensor:
    """Compute FP8-KV (fp8_ds_mla 656-byte) sparse MLA attention over global slots."""
    num_tokens, num_heads, qk_dim = q.shape
    if num_tokens == 0:
        return q.new_empty((0, num_heads, d_v))
    idx_2d, topk = _normalize_indices_2d(global_indices)
    assert (
        idx_2d.shape[0] == num_tokens
    ), f"Mismatch between q tokens ({num_tokens}) and indices ({idx_2d.shape[0]})"

    entry_bytes = kv_cache.shape[-1] * kv_cache.element_size()
    assert (
        d_v == 512 and qk_dim == 576 and entry_bytes == 656
    ), f"Expected fp8_ds_mla layout (d_v=512, qk_dim=576, 656B/slot), got {(d_v, qk_dim, entry_bytes)}"
    assert q.is_cuda and q.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"Expected CUDA bf16/fp16 query, got {q.device}, {q.dtype}"

    kv_u8 = kv_cache.view(torch.uint8).reshape(-1, entry_bytes)
    if not kv_u8.is_contiguous():
        kv_u8 = kv_u8.contiguous()
    return _launch_sparse_mla_fwd(
        q,
        kv_u8.view(torch.float8_e4m3fn),
        kv_u8.view(torch.float32),
        kv_u8.view(q.dtype),
        idx_2d,
        sm_scale,
        kv_u8.shape[0],
        topk,
        d_v,
        is_fp8_ds=True,
    )
