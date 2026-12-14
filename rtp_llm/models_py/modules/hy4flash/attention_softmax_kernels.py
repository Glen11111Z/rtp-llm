"""Fused attention softmax epilogue: scale + causal/sliding/recall masks + virtual-sink softmax."""

from typing import Optional

import torch
from rtp_llm.models_py.modules.hy4flash._utils import (
    _HAS_TRITON,
    _next_pow2,
    tl,
    triton,
)

if _HAS_TRITON:

    @triton.jit
    def _attn_keep_mask(
        offs,
        kmask,
        q_pos,
        kv_len,
        imask_ptr,
        b,
        K,
        WINDOW: tl.constexpr,
        HAS_IMASK: tl.constexpr,
    ):
        if WINDOW > 0:
            neg = ~((offs <= q_pos) & (offs > q_pos - WINDOW)) | (offs >= kv_len)
        else:
            neg = (offs > q_pos) | (offs >= kv_len)
        if HAS_IMASK:
            neg = neg | (tl.load(imask_ptr + b * K + offs, mask=kmask, other=0) == 0)
        return kmask & (~neg)

    @triton.jit
    def _hy4_attn_softmax_kernel(
        scores_ptr,
        kv_lens_ptr,
        sink_ptr,
        imask_ptr,
        probs_ptr,
        HS,
        S,
        K,
        H: tl.constexpr,
        scale,
        WINDOW: tl.constexpr,
        HAS_IMASK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rem, b = pid % HS, pid // HS
        h, s = rem // S, rem % S
        kv_len = tl.load(kv_lens_ptr + b)
        q_pos = kv_len - S + s
        offs_k = tl.arange(0, BLOCK_K)
        kmask = offs_k < K
        x = (
            tl.load(scores_ptr + pid * K + offs_k, mask=kmask, other=float("-inf"))
            * scale
        )
        keep = _attn_keep_mask(
            offs_k, kmask, q_pos, kv_len, imask_ptr, b, K, WINDOW, HAS_IMASK
        )
        x = tl.where(keep, x, float("-inf"))
        sink = tl.load(sink_ptr + h)
        m = tl.maximum(tl.max(x, axis=0), sink)
        e = tl.exp(x - m)
        p = e / (tl.sum(e, axis=0) + tl.exp(sink - m))
        tl.store(
            probs_ptr + pid * K + offs_k, p.to(probs_ptr.dtype.element_ty), mask=kmask
        )

    @triton.jit
    def _hy4_attn_softmax_split_kernel(
        scores_ptr,
        kv_lens_ptr,
        imask_ptr,
        ws_ptr,
        part_ptr,
        HS,
        S,
        K,
        H: tl.constexpr,
        scale,
        WINDOW: tl.constexpr,
        HAS_IMASK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        pid, split = tl.program_id(0).to(tl.int64), tl.program_id(1)
        b, s = pid // HS, (pid % HS) % S
        kv_len = tl.load(kv_lens_ptr + b)
        q_pos = kv_len - S + s
        row = scores_ptr + pid * K
        k_lo = split * SPLIT_K
        k_hi = tl.minimum(k_lo + SPLIT_K, K)
        m = float("-inf")
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            kmask = offs < k_hi
            x = tl.load(row + offs, mask=kmask, other=float("-inf")) * scale
            keep = _attn_keep_mask(
                offs, kmask, q_pos, kv_len, imask_ptr, b, K, WINDOW, HAS_IMASK
            )
            m = tl.maximum(m, tl.max(tl.where(keep, x, float("-inf")), axis=0))
        ssum = 0.0
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            kmask = offs < k_hi
            x = tl.load(row + offs, mask=kmask, other=float("-inf")) * scale
            keep = _attn_keep_mask(
                offs, kmask, q_pos, kv_len, imask_ptr, b, K, WINDOW, HAS_IMASK
            )
            e = tl.where(keep, tl.exp(x - m), 0.0)
            ssum += tl.sum(e, axis=0)
            tl.store(ws_ptr + pid * K + offs, e, mask=kmask)
        tl.store(part_ptr + (pid * SPLITS + split) * 2 + 0, m)
        tl.store(part_ptr + (pid * SPLITS + split) * 2 + 1, ssum)

    @triton.jit
    def _hy4_attn_softmax_combine_kernel(
        ws_ptr,
        part_ptr,
        sink_ptr,
        probs_ptr,
        HS,
        S,
        K,
        H: tl.constexpr,
        SPLIT_K: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        sink = tl.load(sink_ptr + (pid % HS) // S)
        m = sink
        for i in tl.static_range(SPLITS):
            m = tl.maximum(m, tl.load(part_ptr + (pid * SPLITS + i) * 2 + 0))
        denom = tl.exp(sink - m)
        for i in tl.static_range(SPLITS):
            mi = tl.load(part_ptr + (pid * SPLITS + i) * 2 + 0)
            si = tl.load(part_ptr + (pid * SPLITS + i) * 2 + 1)
            denom += si * tl.exp(mi - m)
        inv = 1.0 / denom
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            kmask = offs < K
            e = tl.load(ws_ptr + pid * K + offs, mask=kmask, other=0.0)
            mi_vec = tl.load(
                part_ptr + (pid * SPLITS + offs // SPLIT_K) * 2 + 0,
                mask=kmask,
                other=float("-inf"),
            )
            p = e * tl.exp(mi_vec - m) * inv
            tl.store(
                probs_ptr + pid * K + offs,
                p.to(probs_ptr.dtype.element_ty),
                mask=kmask,
            )


def _can_use_attn_softmax_common(
    scores: torch.Tensor,
    kv_lens,
    sink: torch.Tensor,
    indexer_mask: Optional[torch.Tensor],
    splitk: bool,
) -> bool:
    if (
        not _HAS_TRITON
        or torch.is_grad_enabled()
        or not scores.is_cuda
        or not scores.is_contiguous()
        or scores.dim() != 4
        or scores.dtype != torch.float32
    ):
        return False
    B, H, S, K = scores.shape
    if S < 1 or (K < 8192 if splitk else K > 8192):
        return False
    if not splitk and (not torch.is_tensor(kv_lens) or not kv_lens.is_cuda):
        return False
    kv = kv_lens.reshape(-1)
    if kv.numel() != B or kv.dtype != torch.long:
        return False
    if (
        sink.dtype != torch.float32
        or sink.numel() != H
        or (not splitk and not sink.is_cuda)
    ):
        return False
    if indexer_mask is not None and (
        not indexer_mask.is_cuda
        or indexer_mask.dtype != torch.bool
        or tuple(indexer_mask.shape) != (B, K)
    ):
        return False
    return True


def _can_use_attn_softmax(
    scores: torch.Tensor,
    kv_lens,
    sink: torch.Tensor,
    indexer_mask: Optional[torch.Tensor],
) -> bool:
    return _can_use_attn_softmax_common(scores, kv_lens, sink, indexer_mask, False)


def _can_use_attn_softmax_splitk(
    scores: torch.Tensor,
    kv_lens,
    sink: torch.Tensor,
    indexer_mask: Optional[torch.Tensor],
) -> bool:
    return _can_use_attn_softmax_common(scores, kv_lens, sink, indexer_mask, True)


def attn_softmax_fused(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    window: int,
    indexer_mask: Optional[torch.Tensor],
    layer_is_sliding: bool,
) -> torch.Tensor:
    B, H, S, K = scores.shape
    probs = torch.empty_like(scores, dtype=torch.bfloat16)
    BLOCK_K = _next_pow2(max(K, 32))
    _hy4_attn_softmax_kernel[(B * H * S,)](
        scores,
        kv_lens.reshape(-1).to(scores.device),
        sink,
        indexer_mask if indexer_mask is not None else kv_lens,
        probs,
        H * S,
        S,
        K,
        H=H,
        scale=scale,
        WINDOW=int(window) if layer_is_sliding else 0,
        HAS_IMASK=indexer_mask is not None,
        BLOCK_K=BLOCK_K,
        num_warps=8 if BLOCK_K >= 2048 else 4,
    )
    return probs


def attn_softmax_fused_splitk(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    window: int,
    indexer_mask: Optional[torch.Tensor],
    layer_is_sliding: bool,
) -> torch.Tensor:
    B, H, S, K = scores.shape
    rows = B * H * S
    probs = torch.empty_like(scores, dtype=torch.bfloat16)
    ws = torch.empty_like(scores)
    SPLIT_K, BLOCK_K = 4096, 1024
    splits = triton.cdiv(K, SPLIT_K)
    part = torch.empty((rows, splits, 2), dtype=torch.float32, device=scores.device)
    _hy4_attn_softmax_split_kernel[(rows, splits)](
        scores,
        kv_lens.reshape(-1).to(scores.device),
        indexer_mask if indexer_mask is not None else kv_lens,
        ws,
        part,
        H * S,
        S,
        K,
        H=H,
        scale=scale,
        WINDOW=int(window) if layer_is_sliding else 0,
        HAS_IMASK=indexer_mask is not None,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
        SPLITS=splits,
        num_warps=4,
    )
    _hy4_attn_softmax_combine_kernel[(rows,)](
        ws,
        part,
        sink,
        probs,
        H * S,
        S,
        K,
        H=H,
        SPLIT_K=SPLIT_K,
        SPLITS=splits,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return probs
