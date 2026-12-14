"""Fused Triton vision RoPE (Qwen2-VL-style 2D MROPE): q and k in one launch, fp32 math."""

import torch
import triton
import triton.language as tl


@triton.jit
def _vision_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    T,
    HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_cs,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    offs_h = tl.arange(0, HEADS).to(tl.int64)
    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    t_mask = offs_t < T
    r_mask = offs_r < HALF_DIM
    mask2 = t_mask[:, None] & r_mask[None, :]
    mask3 = t_mask[:, None, None] & r_mask[None, None, :]
    row = offs_t[:, None] * stride_cs

    cos_f = tl.load(cos_ptr + row + offs_r[None, :], mask=mask2, other=1.0).to(
        tl.float32
    )
    cos_s = tl.load(
        cos_ptr + row + HALF_DIM + offs_r[None, :], mask=mask2, other=1.0
    ).to(tl.float32)
    sin_f = tl.load(sin_ptr + row + offs_r[None, :], mask=mask2, other=0.0).to(
        tl.float32
    )
    sin_s = tl.load(
        sin_ptr + row + HALF_DIM + offs_r[None, :], mask=mask2, other=0.0
    ).to(tl.float32)

    for which in tl.static_range(2):
        ptr = q_ptr if which == 0 else k_ptr
        stride_t = stride_qt if which == 0 else stride_kt
        stride_h = stride_qh if which == 0 else stride_kh
        base = ptr + offs_t[:, None, None] * stride_t + offs_h[None, :, None] * stride_h

        x1 = tl.load(base + offs_r[None, None, :], mask=mask3, other=0.0).to(tl.float32)
        x2 = tl.load(base + HALF_DIM + offs_r[None, None, :], mask=mask3, other=0.0).to(
            tl.float32
        )
        # rotate_half(x) = cat(-x2, x1); out = x*cos + rotate_half(x)*sin
        # with cos/sin themselves split into (first, second) halves.
        out1 = x1 * cos_f[:, None, :] - x2 * sin_f[:, None, :]
        out2 = x2 * cos_s[:, None, :] + x1 * sin_s[:, None, :]
        tl.store(
            base + offs_r[None, None, :], out1.to(ptr.dtype.element_ty), mask=mask3
        )
        tl.store(
            base + HALF_DIM + offs_r[None, None, :],
            out2.to(ptr.dtype.element_ty),
            mask=mask3,
        )


def fused_vision_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple:
    """Rotate ``q``/``k`` in one kernel; ``None`` if outside the kernel contract."""
    if (
        q.dim() != 3
        or k.dim() != 3
        or q.shape != k.shape
        or q.shape[2] % 2 != 0
        or cos.dim() != 2
        or cos.shape != sin.shape
        or cos.shape[0] != q.shape[0]
        or cos.shape[1] != q.shape[2]
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or q.stride(2) != 1
        or k.stride(2) != 1
        or cos.stride(1) != 1
        or sin.stride(1) != 1
    ):
        return None
    t_tokens, heads, head_dim = q.shape
    half_dim = head_dim // 2
    if heads > 64 or half_dim > 128 or triton.next_power_of_2(heads) != heads:
        return None
    block_t = 8
    grid = (triton.cdiv(t_tokens, block_t),)
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    _vision_rope_kernel[grid](
        q,
        k,
        cos_c,
        sin_c,
        t_tokens,
        HEADS=heads,
        HALF_DIM=half_dim,
        BLOCK_R=triton.next_power_of_2(half_dim),
        stride_qt=q.stride(0),
        stride_qh=q.stride(1),
        stride_kt=k.stride(0),
        stride_kh=k.stride(1),
        stride_cs=cos_c.stride(0),
        BLOCK_T=block_t,
        num_warps=8,
    )
    return q, k
