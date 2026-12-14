"""Triton fused router, FP32-weight linear, zero-expert residual, and ScMoE epilogue kernels."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# ---------------------------------------------------------------------------
# Shared FP32-weight BF16-split / small-M linear projection kernels
# (reused by both LongCat router and DSA indexer weights_proj)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M"])
def _fp32w_linear_small_m_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    if SPLIT_K > 1:
        pid_k = tl.program_id(2)
        k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
        k_start = pid_k * k_chunk
        k_end = tl.minimum(k_start + k_chunk, K)
    else:
        k_start = 0
        k_end = K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k0 = k_start
    while k0 < k_end:
        k_idx = k0 + offs_k
        k_mask = k_idx < k_end
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        k0 += BLOCK_K

    if SPLIT_K > 1:
        pid_k = tl.program_id(2)
        base = out_ptr + pid_k.to(tl.int64) * (M.to(tl.int64) * N)
        tl.store(
            base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )


@triton.jit(do_not_specialize=["M"])
def _fp32w_linear_bf16_split_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    NUM_W_TERMS: tl.constexpr,
    IS_X_BF16: tl.constexpr,
):
    if SPLIT_K == 1 and GROUP_M > 1:
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    if SPLIT_K > 1:
        pid_k = tl.program_id(2)
        k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
        k_start = pid_k * k_chunk
        k_end = tl.minimum(k_start + k_chunk, K)
    else:
        k_start = 0
        k_end = K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if NUM_W_TERMS == 3:
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k0 = k_start
    while k0 < k_end:
        k_idx = k0 + offs_k
        k_mask = k_idx < k_end
        x_val = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_f32 = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        w0 = w_f32.to(tl.bfloat16)
        r1 = w_f32 - w0.to(tl.float32)
        w1 = r1.to(tl.bfloat16)
        if NUM_W_TERMS == 3:
            w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
            if IS_X_BF16:
                x0 = x_val.to(tl.bfloat16)
                acc = tl.dot(x0, tl.trans(w0), acc=acc)
                acc_lo = tl.dot(x0, tl.trans(w1), acc=acc_lo)
                acc_lo = tl.dot(x0, tl.trans(w2), acc=acc_lo)
            else:
                x_f32 = x_val.to(tl.float32)
                x0 = x_f32.to(tl.bfloat16)
                x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(x0, tl.trans(w0), acc=acc)
                acc_lo = tl.dot(x0, tl.trans(w1), acc=acc_lo)
                acc_lo = tl.dot(x0, tl.trans(w2), acc=acc_lo)
                acc_lo = tl.dot(x1, tl.trans(w0), acc=acc_lo)
                acc_lo = tl.dot(x1, tl.trans(w1), acc=acc_lo)
        else:
            if IS_X_BF16:
                x0 = x_val.to(tl.bfloat16)
                acc = tl.dot(x0, tl.trans(w0), acc=acc)
                acc = tl.dot(x0, tl.trans(w1), acc=acc)
            else:
                x_f32 = x_val.to(tl.float32)
                x0 = x_f32.to(tl.bfloat16)
                x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(x0, tl.trans(w0), acc=acc)
                acc = tl.dot(x0, tl.trans(w1), acc=acc)
                acc = tl.dot(x1, tl.trans(w0), acc=acc)
        k0 += BLOCK_K

    if NUM_W_TERMS == 3:
        acc = acc + acc_lo
    if SPLIT_K > 1:
        pid_k = tl.program_id(2)
        base = out_ptr + pid_k.to(tl.int64) * (M.to(tl.int64) * N)
        tl.store(
            base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )


@triton.jit(do_not_specialize=["MN"])
def _reduce_splitk_kernel(
    partial_ptr,
    out_ptr,
    MN,
    SPLIT_K: tl.constexpr,
    BLOCK_MN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_MN + tl.arange(0, BLOCK_MN)
    mask = offs < MN
    acc = tl.zeros((BLOCK_MN,), dtype=tl.float32)
    mn64 = tl.full((), MN, tl.int64)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + k * mn64 + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _split_fp32_to_bf16_t_kernel(
    w_ptr,  # [N, K] fp32
    w_t_ptr,  # [K, NUM_TERMS*N] bf16
    K: tl.constexpr,
    N: tl.constexpr,
    stride_wn,
    stride_tk,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_TERMS: tl.constexpr,
):
    pk = tl.program_id(0)
    pn = tl.program_id(1)
    offs_k = pk * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    wf = tl.load(
        w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None], mask=mask, other=0.0
    ).to(tl.float32)
    w0 = wf.to(tl.bfloat16)
    r1 = wf - w0.to(tl.float32)
    w1 = r1.to(tl.bfloat16)
    base = w_t_ptr + offs_k[:, None].to(tl.int64) * stride_tk + offs_n[None, :]
    tl.store(base, w0, mask=mask)
    tl.store(base + N, w1, mask=mask)
    if NUM_TERMS == 3:
        w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
        tl.store(base + 2 * N, w2, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _sum_split_terms_fp32_kernel(
    y_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    stride_ym,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_TERMS: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    base = y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    s = tl.load(base, mask=mask, other=0.0) + tl.load(base + N, mask=mask, other=0.0)
    if NUM_TERMS == 3:
        s = s + tl.load(base + 2 * N, mask=mask, other=0.0)
    tl.store(
        out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :],
        s,
        mask=mask,
    )


_MM_OUT_FP32_OK: Optional[bool] = None


def can_use_mm_out_fp32() -> bool:
    """Return whether ``torch.mm(..., out_dtype=torch.float32)`` is supported."""
    global _MM_OUT_FP32_OK
    if _MM_OUT_FP32_OK is None:
        try:
            a = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            b = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            _ = torch.mm(a, b, out_dtype=torch.float32)
            _MM_OUT_FP32_OK = True
        except (TypeError, RuntimeError):
            _MM_OUT_FP32_OK = False
    return bool(_MM_OUT_FP32_OK)


def _reduce_splitk(
    partial: torch.Tensor, m_tokens: int, n_cols: int, split_k: int
) -> torch.Tensor:
    out = torch.empty((m_tokens, n_cols), device=partial.device, dtype=torch.float32)
    mn = m_tokens * n_cols
    bmn = min(1024, max(32, triton.next_power_of_2(mn)))
    _reduce_splitk_kernel[(triton.cdiv(mn, bmn),)](
        partial, out, mn, SPLIT_K=split_k, BLOCK_MN=bmn, num_warps=4
    )
    return out


def split_fp32_to_bf16_t(weight: torch.Tensor, num_terms: int) -> torch.Tensor:
    """Pack ``[N, K]`` FP32 weights into ``[K, num_terms*N]`` BF16 split transposed."""
    n_cols, k_dim = int(weight.shape[0]), int(weight.shape[1])
    wt = torch.empty(
        (k_dim, num_terms * n_cols), device=weight.device, dtype=torch.bfloat16
    )
    if n_cols == 0 or k_dim == 0:
        return wt
    bn = min(32, max(16, triton.next_power_of_2(n_cols)))
    bk = 128 if num_terms == 3 else 64
    _split_fp32_to_bf16_t_kernel[(triton.cdiv(k_dim, bk), triton.cdiv(n_cols, bn))](
        weight,
        wt,
        K=k_dim,
        N=n_cols,
        stride_wn=weight.stride(0),
        stride_tk=wt.stride(0),
        BLOCK_K=bk,
        BLOCK_N=bn,
        NUM_TERMS=num_terms,
        num_warps=4,
    )
    return wt


def _sum_split_terms_fp32(
    y_split: torch.Tensor, n_cols: int, num_terms: int
) -> torch.Tensor:
    m_tokens = y_split.shape[0]
    out = torch.empty((m_tokens, n_cols), device=y_split.device, dtype=torch.float32)
    bm = 1 if num_terms == 2 else 32
    bn = 1024 if num_terms == 2 else min(32, max(16, triton.next_power_of_2(n_cols)))
    _sum_split_terms_fp32_kernel[(triton.cdiv(m_tokens, bm), triton.cdiv(n_cols, bn))](
        y_split,
        out,
        m_tokens,
        N=n_cols,
        stride_ym=y_split.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        NUM_TERMS=num_terms,
        num_warps=4,
    )
    return out


def _try_mm_split_fp32(
    x: torch.Tensor, w: torch.Tensor, n_cols: int, num_terms: int
) -> Optional[torch.Tensor]:
    global _MM_OUT_FP32_OK
    if not can_use_mm_out_fp32():
        return None
    try:
        wt = split_fp32_to_bf16_t(w, num_terms)
        y_split = torch.mm(x, wt, out_dtype=torch.float32)
        return _sum_split_terms_fp32(y_split, n_cols, num_terms)
    except (TypeError, RuntimeError):
        _MM_OUT_FP32_OK = False
        return None


def _launch_small_m_fp32w(
    x: torch.Tensor,
    w: torch.Tensor,
    m_tokens: int,
    n_cols: int,
    k_dim: int,
    block_m: int,
    block_n: int,
    block_k: int,
    split_k: int = 1,
) -> torch.Tensor:
    if split_k > 1:
        partial = torch.empty(
            (split_k, m_tokens, n_cols), device=x.device, dtype=torch.float32
        )
        grid = (triton.cdiv(m_tokens, block_m), triton.cdiv(n_cols, block_n), split_k)
        _fp32w_linear_small_m_kernel[grid](
            x,
            w,
            partial,
            m_tokens,
            n_cols,
            k_dim,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            n_cols,
            1,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            num_warps=4,
        )
        return _reduce_splitk(partial, m_tokens, n_cols, split_k)
    out = torch.empty((m_tokens, n_cols), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m_tokens, block_m), triton.cdiv(n_cols, block_n))
    _fp32w_linear_small_m_kernel[grid](
        x,
        w,
        out,
        m_tokens,
        n_cols,
        k_dim,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=1,
        num_warps=4,
    )
    return out


def _launch_bf16_split_fp32w(
    x: torch.Tensor,
    w: torch.Tensor,
    m_tokens: int,
    n_cols: int,
    k_dim: int,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    num_w_terms: int,
    split_k: int = 1,
    group_m: int = 1,
    num_warps: int = 4,
) -> torch.Tensor:
    is_x_bf16 = x.dtype == torch.bfloat16
    if split_k > 1:
        partial = torch.empty(
            (split_k, m_tokens, n_cols), device=x.device, dtype=torch.float32
        )
        grid = (triton.cdiv(m_tokens, block_m), triton.cdiv(n_cols, block_n), split_k)
        _fp32w_linear_bf16_split_kernel[grid](
            x,
            w,
            partial,
            m_tokens,
            n_cols,
            k_dim,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            n_cols,
            1,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=1,
            SPLIT_K=split_k,
            NUM_W_TERMS=num_w_terms,
            IS_X_BF16=is_x_bf16,
            num_warps=num_warps,
            num_stages=3,
        )
        return _reduce_splitk(partial, m_tokens, n_cols, split_k)
    out = torch.empty((m_tokens, n_cols), device=x.device, dtype=torch.float32)
    if group_m > 1:
        grid = (triton.cdiv(m_tokens, block_m) * triton.cdiv(n_cols, block_n),)
    else:
        grid = (triton.cdiv(m_tokens, block_m), triton.cdiv(n_cols, block_n))
    _fp32w_linear_bf16_split_kernel[grid](
        x,
        w,
        out,
        m_tokens,
        n_cols,
        k_dim,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        SPLIT_K=1,
        NUM_W_TERMS=num_w_terms,
        IS_X_BF16=is_x_bf16,
        num_warps=num_warps,
        num_stages=3,
    )
    return out


def fused_router_linear_fp32(
    hidden_states: torch.Tensor,
    gate_weight_t: torch.Tensor,
) -> torch.Tensor:
    """Compute ``F.linear(hidden_states.float(), gate_weight_t)`` without allocating ``hidden_states.float()``."""
    global _MM_OUT_FP32_OK
    if (
        hidden_states.dim() != 2
        or gate_weight_t.dim() != 2
        or hidden_states.shape[1] != gate_weight_t.shape[1]
    ):
        return F.linear(hidden_states.float(), gate_weight_t)

    m_tokens, k_dim = hidden_states.shape
    n_experts = gate_weight_t.shape[0]
    if m_tokens == 0:
        return torch.empty(
            (0, n_experts), device=hidden_states.device, dtype=torch.float32
        )

    if (
        not hidden_states.is_cuda
        or not gate_weight_t.is_cuda
        or hidden_states.device != gate_weight_t.device
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or gate_weight_t.dtype not in _SUPPORTED_DTYPES
        or k_dim <= 0
        or n_experts <= 0
    ):
        return F.linear(hidden_states.float(), gate_weight_t)

    if m_tokens == 1:
        return F.linear(hidden_states.float(), gate_weight_t)

    if hidden_states.dtype == torch.float32:
        if m_tokens <= 8:
            return _launch_small_m_fp32w(
                hidden_states,
                gate_weight_t,
                m_tokens,
                n_experts,
                k_dim,
                triton.next_power_of_2(m_tokens),
                4 if m_tokens <= 4 else 2,
                min(512, max(16, triton.next_power_of_2(k_dim))),
            )
        return F.linear(hidden_states, gate_weight_t)

    if (
        m_tokens >= 256
        and hidden_states.dtype == torch.bfloat16
        and gate_weight_t.dtype == torch.float32
        and gate_weight_t.stride(1) == 1
        and k_dim >= 512
        and n_experts >= 64
    ):
        out_mm = _try_mm_split_fp32(hidden_states, gate_weight_t, n_experts, 2)
        if out_mm is not None:
            return out_mm

    if m_tokens <= 512 and k_dim >= 512:
        if m_tokens <= 16:
            bm, bn, bk, sk = 16, 32, 128, 8
        elif m_tokens <= 32:
            bm, bn, bk, sk = 32, 32, 128, 8
        elif m_tokens <= 128:
            bm, bn, bk, sk = 64, 32, 64, 4
        else:
            bm, bn, bk, sk = 128, 64, 64, 2
        sk = min(sk, max(1, k_dim // bk))
        if sk > 1:
            return _launch_bf16_split_fp32w(
                hidden_states,
                gate_weight_t,
                m_tokens,
                n_experts,
                k_dim,
                block_m=bm,
                block_n=bn,
                block_k=bk,
                num_w_terms=2,
                split_k=sk,
            )

    if m_tokens <= 8:
        return _launch_small_m_fp32w(
            hidden_states,
            gate_weight_t,
            m_tokens,
            n_experts,
            k_dim,
            triton.next_power_of_2(m_tokens),
            4 if m_tokens <= 4 else 2,
            min(512, max(16, triton.next_power_of_2(k_dim))),
        )

    if m_tokens >= 128:
        bm, bn, nw = 128, 64, 8
    elif m_tokens <= 16:
        bm, bn, nw = 16, 64, 4
    elif m_tokens <= 64:
        bm, bn, nw = 32, 64, 4
    else:
        bm, bn, nw = 64, 64, 4
    return _launch_bf16_split_fp32w(
        hidden_states,
        gate_weight_t,
        m_tokens,
        n_experts,
        k_dim,
        block_m=bm,
        block_n=bn,
        block_k=64,
        num_w_terms=2,
        group_m=8,
        num_warps=nw,
    )


# ---------------------------------------------------------------------------
# Fused LongCat softmax top-k router (single logits or hi+lo pair)
# ---------------------------------------------------------------------------


def is_supported(
    logits: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12,
    zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
    is_pair: bool = False,
) -> bool:
    """Return True when the Triton fused router supports the given inputs."""
    if (
        out_ids_dtype not in (torch.int32, torch.int64)
        or not logits.is_cuda
        or logits.dim() != 2
        or logits.dtype not in _SUPPORTED_DTYPES
        or zero_expert_type not in ("identity", "drop")
    ):
        return False
    cols = logits.shape[1]
    if is_pair and (logits.stride(1) != 1 or cols % 2 != 0):
        return False
    num_experts = cols // 2 if is_pair else cols
    if top_k <= 0 or num_experts < top_k or num_experts > 2048:
        return False
    if pad_topk_to != 0 and (pad_topk_to < top_k or pad_topk_to > 64):
        return False
    if e_score_correction_bias is not None and (
        not e_score_correction_bias.is_cuda
        or e_score_correction_bias.dim() != 1
        or e_score_correction_bias.shape[0] != num_experts
    ):
        return False
    return True


@triton.jit
def _longcat_router_kernel(
    logits_ptr,
    bias_ptr,
    out_weights_ptr,
    out_ids_ptr,
    out_zero_scale_ptr,
    stride_lm: tl.constexpr,
    stride_ln: tl.constexpr,
    stride_wm: tl.constexpr,
    stride_im: tl.constexpr,
    stride_zm: tl.constexpr,
    num_experts: tl.constexpr,
    n_routed_experts: tl.constexpr,
    zero_expert_num: tl.constexpr,
    routed_scaling_factor,
    zero_id_sentinel: tl.constexpr,
    TOP_K: tl.constexpr,
    OUT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_IDENTITY: tl.constexpr,
    OUT_INT64: tl.constexpr,
    HAS_PAIR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < num_experts

    if HAS_PAIR:
        base = logits_ptr + row * stride_lm
        x = tl.load(base + offs, mask=valid, other=0.0).to(tl.float32) + tl.load(
            base + num_experts + offs, mask=valid, other=0.0
        ).to(tl.float32)
    else:
        x = tl.load(
            logits_ptr + row * stride_lm + offs * stride_ln, mask=valid, other=0.0
        ).to(tl.float32)

    row_max = tl.max(tl.where(valid, x, float("-inf")), axis=0)
    exp_x = tl.where(valid, tl.exp(x - row_max), 0.0)
    sig = exp_x / tl.sum(exp_x, axis=0)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        choice = tl.where(valid, sig + bias, float("-inf"))
    else:
        choice = tl.where(valid, sig, float("-inf"))

    zero_acc = 0.0
    zero_end = n_routed_experts + zero_expert_num
    id_ty = tl.int64 if OUT_INT64 else tl.int32
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(choice, axis=0)
        pick_mask = offs == best_idx
        w = tl.sum(tl.where(pick_mask, sig, 0.0), axis=0) * routed_scaling_factor
        is_zero = (best_idx >= n_routed_experts) & (best_idx < zero_end)
        if IS_IDENTITY:
            zero_acc += tl.where(is_zero, w.to(tl.bfloat16).to(tl.float32), 0.0)
        tl.store(
            out_weights_ptr + row * stride_wm + k,
            tl.where(is_zero, 0.0, w).to(tl.float32),
        )
        tl.store(
            out_ids_ptr + row * stride_im + k,
            tl.where(is_zero, zero_id_sentinel, best_idx).to(id_ty),
        )
        choice = tl.where(pick_mask, float("-inf"), choice)

    if OUT_K > TOP_K:
        pad_w = tl.full((), 0.0, tl.float32)
        pad_id = tl.full((), -1, id_ty)
        for k in tl.static_range(TOP_K, OUT_K):
            tl.store(out_weights_ptr + row * stride_wm + k, pad_w)
            tl.store(out_ids_ptr + row * stride_im + k, pad_id)

    tl.store(out_zero_scale_ptr + row * stride_zm, zero_acc.to(tl.bfloat16))


def _eager_longcat_router(
    logits: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor],
    top_k: int,
    n_routed_experts: int,
    zero_expert_num: int,
    routed_scaling_factor: float,
    zero_id_sentinel: int,
    zero_expert_type: str,
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_tokens = logits.shape[0]
    scores = torch.softmax(logits.float(), dim=-1)
    scores_for_choice = (
        scores + e_score_correction_bias.float().unsqueeze(0)
        if e_score_correction_bias is not None
        else scores
    )
    _, topk_idx = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=True)
    weights = torch.gather(scores, dim=1, index=topk_idx) * routed_scaling_factor
    zero_mask = (topk_idx >= n_routed_experts) & (
        topk_idx < n_routed_experts + zero_expert_num
    )
    if zero_expert_type == "identity":
        zero_scale = (
            (weights.to(torch.bfloat16) * zero_mask)
            .sum(dim=-1, keepdim=True)
            .to(torch.bfloat16)
        )
    else:
        zero_scale = torch.zeros(
            (t_tokens, 1), device=logits.device, dtype=torch.bfloat16
        )
    topk_weights = torch.where(zero_mask, torch.zeros_like(weights), weights).to(
        torch.float32
    )
    topk_ids = torch.where(
        zero_mask, torch.full_like(topk_idx, zero_id_sentinel), topk_idx
    ).to(out_ids_dtype)
    out_k = max(top_k, int(pad_topk_to))
    if out_k > top_k:
        pad_cols = out_k - top_k
        topk_weights = F.pad(topk_weights, (0, pad_cols), value=0.0)
        topk_ids = F.pad(topk_ids, (0, pad_cols), value=-1)
    return topk_weights, topk_ids, zero_scale


def fused_longcat_router(
    logits: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12,
    n_routed_experts: int = 768,
    zero_expert_num: int = 128,
    routed_scaling_factor: float = 9.0,
    zero_id_sentinel: int = -1,
    zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
    use_routing_flash: bool = True,
    *,
    is_pair: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute LongCat softmax top-k routing and identity zero-expert residual scale."""
    t_tokens, cols = logits.shape
    num_experts = cols // 2 if is_pair else cols
    out_k = max(top_k, int(pad_topk_to))
    if t_tokens == 0:
        return (
            torch.empty((0, out_k), device=logits.device, dtype=torch.float32),
            torch.empty((0, out_k), device=logits.device, dtype=out_ids_dtype),
            torch.empty((0, 1), device=logits.device, dtype=torch.bfloat16),
        )
    if not is_supported(
        logits,
        e_score_correction_bias=e_score_correction_bias,
        top_k=top_k,
        zero_expert_type=zero_expert_type,
        out_ids_dtype=out_ids_dtype,
        pad_topk_to=pad_topk_to,
        is_pair=is_pair,
    ):
        if is_pair:
            flat = logits[:, :num_experts] + logits[:, num_experts:]
            return fused_longcat_router(
                flat,
                e_score_correction_bias=e_score_correction_bias,
                top_k=top_k,
                n_routed_experts=n_routed_experts,
                zero_expert_num=zero_expert_num,
                routed_scaling_factor=routed_scaling_factor,
                zero_id_sentinel=zero_id_sentinel,
                zero_expert_type=zero_expert_type,
                out_ids_dtype=out_ids_dtype,
                pad_topk_to=pad_topk_to,
                use_routing_flash=use_routing_flash,
            )
        return _eager_longcat_router(
            logits,
            e_score_correction_bias,
            top_k,
            n_routed_experts,
            zero_expert_num,
            routed_scaling_factor,
            zero_id_sentinel,
            zero_expert_type,
            out_ids_dtype=out_ids_dtype,
            pad_topk_to=pad_topk_to,
        )

    flash_ok = (
        use_routing_flash
        and pad_topk_to in (0, top_k)
        and zero_id_sentinel == -1
        and zero_expert_type == "identity"
        and e_score_correction_bias is not None
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and num_experts == 896
    )
    if is_pair and flash_ok and t_tokens >= 2048:
        logits = _sum_split_terms_fp32(logits, num_experts, 2)
        is_pair = False

    out_weights = torch.empty(
        (t_tokens, out_k), device=logits.device, dtype=torch.float32
    )
    out_ids = torch.empty((t_tokens, out_k), device=logits.device, dtype=out_ids_dtype)
    out_zero_scale = torch.empty(
        (t_tokens, 1), device=logits.device, dtype=torch.bfloat16
    )

    if (not is_pair) and flash_ok:
        try:
            from rtp_llm.ops import rtp_llm_ops

            handled = rtp_llm_ops.longcat_routing_flash(
                logits,
                e_score_correction_bias,
                out_ids[:, :top_k],
                out_weights[:, :top_k],
                out_zero_scale,
                n_routed_experts,
                routed_scaling_factor,
            )
        except (ImportError, AttributeError, RuntimeError):
            handled = False
        if handled:
            if out_k > top_k:
                out_weights[:, top_k:] = 0.0
                out_ids[:, top_k:] = -1
            return out_weights, out_ids, out_zero_scale

    has_bias = e_score_correction_bias is not None
    bias_ptr = e_score_correction_bias.contiguous() if has_bias else logits
    _longcat_router_kernel[(t_tokens,)](
        logits,
        bias_ptr,
        out_weights,
        out_ids,
        out_zero_scale,
        logits.stride(0),
        logits.stride(1),
        out_weights.stride(0),
        out_ids.stride(0),
        out_zero_scale.stride(0),
        num_experts=num_experts,
        n_routed_experts=n_routed_experts,
        zero_expert_num=zero_expert_num,
        routed_scaling_factor=float(routed_scaling_factor),
        zero_id_sentinel=int(zero_id_sentinel),
        TOP_K=top_k,
        OUT_K=out_k,
        BLOCK_N=triton.next_power_of_2(num_experts),
        HAS_BIAS=has_bias,
        IS_IDENTITY=(zero_expert_type == "identity"),
        OUT_INT64=(out_ids_dtype == torch.int64),
        HAS_PAIR=is_pair,
        num_warps=4,
    )
    return out_weights, out_ids, out_zero_scale


def fused_longcat_router_from_pair(
    logits_pair: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12,
    n_routed_experts: int = 768,
    zero_expert_num: int = 128,
    routed_scaling_factor: float = 9.0,
    zero_id_sentinel: int = -1,
    zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
    use_routing_flash: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused hi+lo pair-add + LongCat softmax top-k router directly from ``[T, 2*E]``."""
    return fused_longcat_router(
        logits_pair,
        e_score_correction_bias=e_score_correction_bias,
        top_k=top_k,
        n_routed_experts=n_routed_experts,
        zero_expert_num=zero_expert_num,
        routed_scaling_factor=routed_scaling_factor,
        zero_id_sentinel=zero_id_sentinel,
        zero_expert_type=zero_expert_type,
        out_ids_dtype=out_ids_dtype,
        pad_topk_to=pad_topk_to,
        use_routing_flash=use_routing_flash,
        is_pair=True,
    )


# ---------------------------------------------------------------------------
# Stream-safe non-aliasing Add+RMSNorm, zero-expert residual, 3-way add
# ---------------------------------------------------------------------------


@triton.jit
def _add_rmsnorm_kernel(
    a_ptr,
    b_ptr,
    w_ptr,
    added_ptr,
    normed_ptr,
    stride_am,
    stride_ak,
    stride_bm,
    stride_bk,
    stride_w,
    stride_add_m,
    stride_add_k,
    stride_norm_m,
    stride_norm_k,
    hidden_size: tl.constexpr,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < hidden_size

    a_val = tl.load(
        a_ptr + row * stride_am + offs * stride_ak, mask=valid, other=0.0
    ).to(tl.float32)
    b_val = tl.load(
        b_ptr + row * stride_bm + offs * stride_bk, mask=valid, other=0.0
    ).to(tl.float32)
    w_val = tl.load(w_ptr + offs * stride_w, mask=valid, other=0.0).to(tl.float32)

    s = a_val + b_val
    tl.store(
        added_ptr + row * stride_add_m + offs * stride_add_k,
        s.to(added_ptr.dtype.element_ty),
        mask=valid,
    )
    rstd = tl.rsqrt(tl.sum(s * s, axis=0) / hidden_size + eps)
    tl.store(
        normed_ptr + row * stride_norm_m + offs * stride_norm_k,
        ((s * rstd) * w_val).to(normed_ptr.dtype.element_ty),
        mask=valid,
    )


def _eager_add_rmsnorm(
    a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    s = a.float() + b.float()
    rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return s.to(a.dtype), (s * rstd * weight.float()).to(a.dtype)


def fused_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stream-safe non-aliasing ``(added = a + b, normed = RMSNorm(added, weight, eps))``."""
    if (
        a.shape != b.shape
        or a.dim() < 1
        or weight.dim() != 1
        or weight.shape[0] != a.shape[-1]
    ):
        return _eager_add_rmsnorm(a, b, weight, eps)
    hidden_size = a.shape[-1]
    if a.numel() == 0 or hidden_size == 0:
        return torch.empty_like(a), torch.empty_like(a)

    can_triton = (
        a.is_cuda
        and b.is_cuda
        and weight.is_cuda
        and a.device == b.device == weight.device
        and a.dtype == b.dtype
        and a.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and hidden_size <= 16384
        and (a.dim() == 2 or (a.is_contiguous() and b.is_contiguous()))
    )
    if not can_triton:
        return _eager_add_rmsnorm(a, b, weight, eps)

    a_2d = a if a.dim() == 2 else a.view(-1, hidden_size)
    b_2d = b if a.dim() == 2 else b.view(-1, hidden_size)
    added, normed = torch.empty_like(a), torch.empty_like(a)
    added_2d = added if a.dim() == 2 else added.view(-1, hidden_size)
    normed_2d = normed if a.dim() == 2 else normed.view(-1, hidden_size)
    block_n = triton.next_power_of_2(hidden_size)
    _add_rmsnorm_kernel[(a_2d.shape[0],)](
        a_2d,
        b_2d,
        weight,
        added_2d,
        normed_2d,
        a_2d.stride(0),
        a_2d.stride(1),
        b_2d.stride(0),
        b_2d.stride(1),
        weight.stride(0),
        added_2d.stride(0),
        added_2d.stride(1),
        normed_2d.stride(0),
        normed_2d.stride(1),
        hidden_size=hidden_size,
        eps=float(eps),
        BLOCK_N=block_n,
        num_warps=4 if block_n <= 2048 else (8 if block_n <= 8192 else 16),
    )
    return added, normed


@triton.jit
def _zero_expert_residual_kernel(
    routed_ptr,
    x_ptr,
    scale_ptr,
    out_ptr,
    hidden_size,
    stride_rm,
    stride_rk,
    stride_xm,
    stride_xk,
    stride_zm,
    stride_om,
    stride_ok,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < hidden_size
    scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
    r_val = tl.load(
        routed_ptr + row * stride_rm + offs_k * stride_rk, mask=mask, other=0.0
    ).to(tl.float32)
    x_val = tl.load(
        x_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(
        out_ptr + row * stride_om + offs_k * stride_ok,
        (r_val + scale * x_val).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _eager_zero_expert_residual(
    routed_out: torch.Tensor,
    hidden_states: torch.Tensor,
    zero_scale: torch.Tensor,
) -> torch.Tensor:
    scale = zero_scale.unsqueeze(-1) if zero_scale.dim() == 1 else zero_scale
    return (routed_out.float() + scale.float() * hidden_states.float()).to(
        routed_out.dtype
    )


def _zero_scale_ok(zero_scale: torch.Tensor, n_rows: int) -> bool:
    return (zero_scale.dim() == 2 and zero_scale.shape == (n_rows, 1)) or (
        zero_scale.dim() == 1 and zero_scale.shape[0] == n_rows
    )


def fused_zero_expert_residual(
    routed_out: torch.Tensor,
    hidden_states: torch.Tensor,
    zero_scale: torch.Tensor,
) -> torch.Tensor:
    """Compute ``routed_out + zero_scale * hidden_states`` in one fused kernel."""
    if routed_out.shape != hidden_states.shape or routed_out.dim() != 2:
        return _eager_zero_expert_residual(routed_out, hidden_states, zero_scale)
    t_tokens, hidden_size = routed_out.shape
    if t_tokens == 0 or hidden_size == 0:
        return torch.empty_like(routed_out)
    if (
        not _zero_scale_ok(zero_scale, t_tokens)
        or not (routed_out.is_cuda and hidden_states.is_cuda and zero_scale.is_cuda)
        or not (routed_out.device == hidden_states.device == zero_scale.device)
        or routed_out.dtype != hidden_states.dtype
        or routed_out.dtype not in _SUPPORTED_DTYPES
        or zero_scale.dtype not in _SUPPORTED_DTYPES
    ):
        return _eager_zero_expert_residual(routed_out, hidden_states, zero_scale)

    out = torch.empty_like(routed_out)
    block_n = 256 if t_tokens <= 16 else 1024
    _zero_expert_residual_kernel[(t_tokens, triton.cdiv(hidden_size, block_n))](
        routed_out,
        hidden_states,
        zero_scale,
        out,
        hidden_size,
        routed_out.stride(0),
        routed_out.stride(1),
        hidden_states.stride(0),
        hidden_states.stride(1),
        zero_scale.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        num_warps=4 if block_n <= 256 else 8,
    )
    return out


@triton.jit
def _scmoe_3way_add_1d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    out = (
        tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        + tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    )
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _scmoe_3way_add_2d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    x_ptr,
    scale_ptr,
    out_ptr,
    n_cols,
    stride_am,
    stride_ak,
    stride_bm,
    stride_bk,
    stride_cm,
    stride_ck,
    stride_xm,
    stride_xk,
    stride_zm,
    stride_om,
    stride_ok,
    BLOCK_N: tl.constexpr,
    HAS_ZERO: tl.constexpr,
    CONTIG_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < n_cols
    ak = offs_k if CONTIG_K else offs_k * stride_ak
    bk = offs_k if CONTIG_K else offs_k * stride_bk
    ck = offs_k if CONTIG_K else offs_k * stride_ck
    out = (
        tl.load(a_ptr + row * stride_am + ak, mask=mask, other=0.0).to(tl.float32)
        + tl.load(b_ptr + row * stride_bm + bk, mask=mask, other=0.0).to(tl.float32)
        + tl.load(c_ptr + row * stride_cm + ck, mask=mask, other=0.0).to(tl.float32)
    )
    if HAS_ZERO:
        scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
        xk = offs_k if CONTIG_K else offs_k * stride_xk
        out = out + scale * tl.load(
            x_ptr + row * stride_xm + xk, mask=mask, other=0.0
        ).to(tl.float32)
    ok = offs_k if CONTIG_K else offs_k * stride_ok
    tl.store(
        out_ptr + row * stride_om + ok, out.to(out_ptr.dtype.element_ty), mask=mask
    )


def _eager_scmoe_3way_add(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = a.float() + b.float() + c.float()
    if zero_x is not None and zero_scale is not None:
        scale = zero_scale.unsqueeze(-1) if zero_scale.dim() == 1 else zero_scale
        out = out + scale.float() * zero_x.float()
    return out.to(a.dtype)


def fused_scmoe_3way_add(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``a + b + c [+ zero_scale * zero_x]`` in one fused kernel."""
    has_zero = zero_x is not None and zero_scale is not None
    if not (a.shape == b.shape == c.shape) or (has_zero and zero_x.shape != a.shape):
        return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
    numel = a.numel()
    if numel == 0:
        return torch.empty_like(a)

    if (
        not (a.is_cuda and b.is_cuda and c.is_cuda)
        or not (a.device == b.device == c.device)
        or not (a.dtype == b.dtype == c.dtype)
        or a.dtype not in _SUPPORTED_DTYPES
    ):
        return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)

    if not has_zero and a.is_contiguous() and b.is_contiguous() and c.is_contiguous():
        out = torch.empty_like(a)
        block_size = 256 if numel <= 16384 else 1024
        _scmoe_3way_add_1d_kernel[(triton.cdiv(numel, block_size),)](
            a,
            b,
            c,
            out,
            numel,
            BLOCK_SIZE=block_size,
            num_warps=4 if block_size <= 256 else 8,
        )
        return out

    if a.dim() != 2:
        return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
    n_rows, n_cols = a.shape
    if has_zero:
        assert zero_x is not None and zero_scale is not None
        if (
            not _zero_scale_ok(zero_scale, n_rows)
            or not (zero_x.is_cuda and zero_scale.is_cuda)
            or not (a.device == zero_x.device == zero_scale.device)
            or zero_x.dtype != a.dtype
            or zero_scale.dtype not in _SUPPORTED_DTYPES
        ):
            return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)

    out = torch.empty_like(a)
    x_arg = zero_x if has_zero and zero_x is not None else a
    s_arg = zero_scale if has_zero and zero_scale is not None else a
    contig_k = (
        a.stride(1) == 1
        and b.stride(1) == 1
        and c.stride(1) == 1
        and out.stride(1) == 1
        and (not has_zero or x_arg.stride(1) == 1)
    )
    block_n = 256 if n_rows <= 16 else 1024
    _scmoe_3way_add_2d_kernel[(n_rows, triton.cdiv(n_cols, block_n))](
        a,
        b,
        c,
        x_arg,
        s_arg,
        out,
        n_cols,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        x_arg.stride(0) if has_zero else 0,
        x_arg.stride(1) if has_zero else 1,
        s_arg.stride(0) if has_zero else 0,
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        HAS_ZERO=has_zero,
        CONTIG_K=contig_k,
        num_warps=4 if block_n <= 256 else 8,
    )
    return out


@triton.jit
def _scmoe_3way_add_rmsnorm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    x_ptr,
    scale_ptr,
    w_ptr,
    sum_ptr,
    norm_ptr,
    stride_am,
    stride_bm,
    stride_cm,
    stride_xm,
    stride_zm,
    stride_sm,
    stride_nm,
    hidden_size: tl.constexpr,
    eps,
    BLOCK_N: tl.constexpr,
    HAS_ZERO: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < hidden_size

    s = (
        tl.load(a_ptr + row * stride_am + offs, mask=valid, other=0.0).to(tl.float32)
        + tl.load(b_ptr + row * stride_bm + offs, mask=valid, other=0.0).to(tl.float32)
        + tl.load(c_ptr + row * stride_cm + offs, mask=valid, other=0.0).to(tl.float32)
    )
    if HAS_ZERO:
        z_scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
        s = s + z_scale * tl.load(
            x_ptr + row * stride_xm + offs, mask=valid, other=0.0
        ).to(tl.float32)

    s_out = s.to(sum_ptr.dtype.element_ty)
    tl.store(sum_ptr + row * stride_sm + offs, s_out, mask=valid)
    # Preserve exact BF16/FP16 boundary rounding matching standalone RMSNorm(summed).
    s_norm = s_out.to(tl.float32)
    w_val = tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(s_norm * s_norm, axis=0) / hidden_size + eps)
    tl.store(
        norm_ptr + row * stride_nm + offs,
        ((s_norm * rstd) * w_val).to(norm_ptr.dtype.element_ty),
        mask=valid,
    )


def _eager_scmoe_3way_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    summed = _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
    s_f = summed.float()
    rstd = torch.rsqrt(s_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return summed, (s_f * rstd * weight.float()).to(summed.dtype)


def fused_scmoe_3way_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused cross-layer epilogue: ``(summed = a + b + c [+ zero_scale*zero_x], RMSNorm(summed))``."""
    has_zero = zero_x is not None and zero_scale is not None
    if (
        not (a.shape == b.shape == c.shape)
        or a.dim() != 2
        or weight.dim() != 1
        or weight.shape[0] != a.shape[-1]
        or (has_zero and zero_x.shape != a.shape)
    ):
        return _eager_scmoe_3way_add_rmsnorm(
            a, b, c, weight, eps, zero_x=zero_x, zero_scale=zero_scale
        )

    n_rows, hidden_size = a.shape
    if n_rows == 0 or hidden_size == 0:
        return torch.empty_like(a), torch.empty_like(a)

    can_triton = (
        a.is_cuda
        and b.is_cuda
        and c.is_cuda
        and weight.is_cuda
        and (a.device == b.device == c.device == weight.device)
        and (a.dtype == b.dtype == c.dtype)
        and a.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and a.stride(1) == 1
        and b.stride(1) == 1
        and c.stride(1) == 1
        and weight.stride(0) == 1
        and hidden_size <= 16384
    )
    if can_triton and has_zero:
        assert zero_x is not None and zero_scale is not None
        can_triton = (
            _zero_scale_ok(zero_scale, n_rows)
            and zero_x.is_cuda
            and zero_scale.is_cuda
            and (a.device == zero_x.device == zero_scale.device)
            and zero_x.dtype == a.dtype
            and zero_scale.dtype in _SUPPORTED_DTYPES
            and zero_x.stride(1) == 1
        )
    if not can_triton:
        return _eager_scmoe_3way_add_rmsnorm(
            a, b, c, weight, eps, zero_x=zero_x, zero_scale=zero_scale
        )

    summed, normed = torch.empty_like(a), torch.empty_like(a)
    block_n = triton.next_power_of_2(hidden_size)
    x_arg = zero_x if has_zero and zero_x is not None else a
    s_arg = zero_scale if has_zero and zero_scale is not None else weight
    _scmoe_3way_add_rmsnorm_kernel[(n_rows,)](
        a,
        b,
        c,
        x_arg,
        s_arg,
        weight,
        summed,
        normed,
        a.stride(0),
        b.stride(0),
        c.stride(0),
        x_arg.stride(0) if has_zero else 0,
        s_arg.stride(0) if has_zero else 0,
        summed.stride(0),
        normed.stride(0),
        hidden_size=hidden_size,
        eps=float(eps),
        BLOCK_N=block_n,
        HAS_ZERO=has_zero,
        num_warps=4 if block_n <= 2048 else (8 if block_n <= 8192 else 16),
    )
    return summed, normed
