"""Fused MLA K/V materialization (k_nope + k_rope -> fp32 key32, contiguous bf16 value)."""

from typing import Optional, Tuple

import torch
from rtp_llm.models_py.modules.hy4flash._utils import _HAS_TRITON, tl, triton

if _HAS_TRITON:

    @triton.jit
    def _hy4_kv_materialize_kernel(
        kn_ptr,
        rope_ptr,
        v_ptr,
        key32_ptr,
        vout_ptr,
        K,
        kn_sB,
        kn_sK,
        kn_sH,
        rope_sB,
        rope_sK,
        v_sB,
        v_sK,
        v_sH,
        H: tl.constexpr,
        NOPE: tl.constexpr,
        ROPE: tl.constexpr,
        V: tl.constexpr,
        QK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_k, pid_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        b, h = pid_bh // H, pid_bh % H
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        kmask = offs_k < K
        offs_d = tl.arange(0, BLOCK_D)
        nmask, rmask, vmask = offs_d < NOPE, offs_d < ROPE, offs_d < V
        n = tl.load(
            kn_ptr + b * kn_sB + h * kn_sH + offs_k[:, None] * kn_sK + offs_d[None, :],
            mask=kmask[:, None] & nmask[None, :],
            other=0.0,
        )
        r = tl.load(
            rope_ptr + b * rope_sB + offs_k[:, None] * rope_sK + offs_d[None, :],
            mask=kmask[:, None] & rmask[None, :],
            other=0.0,
        )
        vv = tl.load(
            v_ptr + b * v_sB + h * v_sH + offs_k[:, None] * v_sK + offs_d[None, :],
            mask=kmask[:, None] & vmask[None, :],
            other=0.0,
        )
        out_base = (b * H + h) * K + offs_k[:, None]
        tl.store(
            key32_ptr + out_base * QK + offs_d[None, :],
            n.to(tl.float32),
            mask=kmask[:, None] & nmask[None, :],
        )
        tl.store(
            key32_ptr + out_base * QK + NOPE + offs_d[None, :],
            r.to(tl.float32),
            mask=kmask[:, None] & rmask[None, :],
        )
        tl.store(
            vout_ptr + out_base * V + offs_d[None, :],
            vv,
            mask=kmask[:, None] & vmask[None, :],
        )


def _can_materialize(
    k_nope: torch.Tensor, value: torch.Tensor, k_rope: torch.Tensor
) -> bool:
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    if any(not t.is_cuda or t.dtype != torch.bfloat16 for t in (k_nope, value, k_rope)):
        return False
    if (
        k_nope.dim() != 4
        or value.dim() != 4
        or k_rope.dim() != 3
        or k_nope.stride(3) != 1
        or value.stride(3) != 1
        or k_rope.stride(2) != 1
    ):
        return False
    B, H, K, _ = k_nope.shape
    return (
        K > 0
        and value.shape == (B, H, K, value.shape[3])
        and k_rope.shape[:2] == (B, K)
    )


def materialize_kv(
    k_nope: torch.Tensor, value: torch.Tensor, k_rope: torch.Tensor
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not _can_materialize(k_nope, value, k_rope):
        return None, None
    B, H, K, nope = k_nope.shape
    rope, v = k_rope.shape[2], value.shape[3]
    key32 = torch.empty(
        (B, H, K, nope + rope), dtype=torch.float32, device=k_nope.device
    )
    vout = torch.empty((B, H, K, v), dtype=torch.bfloat16, device=k_nope.device)
    BLOCK_K = 64
    _hy4_kv_materialize_kernel[(triton.cdiv(K, BLOCK_K), B * H)](
        k_nope,
        k_rope,
        value,
        key32,
        vout,
        K,
        k_nope.stride(0),
        k_nope.stride(2),
        k_nope.stride(1),
        k_rope.stride(0),
        k_rope.stride(1),
        value.stride(0),
        value.stride(2),
        value.stride(1),
        H=H,
        NOPE=nope,
        ROPE=rope,
        V=v,
        QK=nope + rope,
        BLOCK_K=BLOCK_K,
        BLOCK_D=triton.next_power_of_2(max(nope, rope, v)),
        num_warps=4,
    )
    return key32, vout
