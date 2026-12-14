"""Shared Triton helpers for LongCat-2.5 DSA indexers (FP8 primary & BF16 fallback)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from rtp_llm.models_py.modules.longcat._router_zero_expert_triton import (
    _launch_bf16_split_fp32w,
    _launch_small_m_fp32w,
    _try_mm_split_fp32,
    can_use_mm_out_fp32,
    split_fp32_to_bf16_t,
)


@triton.jit
def _indexer_qk_norm_rope_kernel(
    q_ptr,
    k_ptr,
    k_norm_w_ptr,
    cos_sin_ptr,
    q_positions_ptr,
    k_positions_ptr,
    q_out_ptr,
    k_out_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_cs: tl.constexpr,
    stride_qot: tl.constexpr,
    stride_qoh: tl.constexpr,
    stride_kot: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cp: tl.constexpr,
    t_q: tl.constexpr,
    t_k: tl.constexpr,
    block_size: tl.constexpr,
    eps,
    num_heads: tl.constexpr,
    HAS_KV_CACHE: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    pair_offs = tl.arange(0, 64)
    even_offs = pair_offs * 2
    odd_offs = even_offs + 1
    rope_mask = pair_offs < 32

    if head_idx < num_heads:
        if tok_idx >= t_q:
            return
        pos = tl.load(q_positions_ptr + tok_idx).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        q_base = q_ptr + tok_idx * stride_qt + head_idx * stride_qh
        qo_base = q_out_ptr + tok_idx * stride_qot + head_idx * stride_qoh
        q_e_raw = tl.load(q_base + even_offs)
        q_o_raw = tl.load(q_base + odd_offs)
        q_e, q_o = q_e_raw.to(tl.float32), q_o_raw.to(tl.float32)
        tl.store(qo_base + even_offs, (q_e * cos_v - q_o * sin_v).to(q_e_raw.dtype))
        tl.store(qo_base + odd_offs, (q_o * cos_v + q_e * sin_v).to(q_o_raw.dtype))
    else:
        if tok_idx >= t_k:
            return
        pos = tl.load(k_positions_ptr + tok_idx).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        k_base = k_ptr + tok_idx * stride_kt
        ko_base = k_out_ptr + tok_idx * stride_kot
        k_e_raw = tl.load(k_base + even_offs)
        k_o_raw = tl.load(k_base + odd_offs)
        k_e, k_o = k_e_raw.to(tl.float32), k_o_raw.to(tl.float32)
        w_e = tl.load(k_norm_w_ptr + even_offs).to(tl.float32)
        w_o = tl.load(k_norm_w_ptr + odd_offs).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(k_e * k_e + k_o * k_o, axis=0) / 128.0 + eps)
        kn_e = (k_e * rstd * w_e).to(k_e_raw.dtype).to(tl.float32)
        kn_o = (k_o * rstd * w_o).to(k_o_raw.dtype).to(tl.float32)
        out_e = (kn_e * cos_v - kn_o * sin_v).to(k_e_raw.dtype)
        out_o = (kn_o * cos_v + kn_e * sin_v).to(k_o_raw.dtype)
        tl.store(ko_base + even_offs, out_e)
        tl.store(ko_base + odd_offs, out_o)
        if HAS_KV_CACHE:
            slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
            if slot >= 0:
                c_base = (
                    kv_cache_ptr
                    + (slot // block_size) * stride_cb
                    + (slot % block_size) * stride_cp
                )
                tl.store(c_base + even_offs, out_e)
                tl.store(c_base + odd_offs, out_o)


def _eager_indexer_q_k_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    indexer_kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    k_positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rope_dim = cos_sin_cache.shape[-1]
    half = rope_dim // 2

    def _rot(x: torch.Tensor, pos: torch.Tensor, expand_h: bool) -> torch.Tensor:
        cs = cos_sin_cache[pos.to(torch.int64)].float()
        c, s = cs[:, :half], cs[:, half:]
        if expand_h:
            c, s = c.unsqueeze(1), s.unsqueeze(1)
        rf = x[..., :rope_dim].float()
        xe, xo = rf[..., 0::2], rf[..., 1::2]
        rot = torch.empty_like(rf)
        rot[..., 0::2] = xe * c - xo * s
        rot[..., 1::2] = xo * c + xe * s
        return torch.cat([rot.to(x.dtype), x[..., rope_dim:]], dim=-1)

    q_out = _rot(q, positions, True) if q.shape[0] > 0 else torch.empty_like(q)
    if k.shape[0] > 0:
        kf = k.float()
        kn = (
            kf
            * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
            * k_norm_weight.float()
        ).to(k.dtype)
        k_out = _rot(kn, k_positions if k_positions is not None else positions, False)
    else:
        k_out = torch.empty_like(k)

    if indexer_kv_cache is not None and slot_mapping is not None and k.shape[0] > 0:
        valid = slot_mapping >= 0
        if valid.any():
            bs = indexer_kv_cache.shape[1]
            slots = slot_mapping[valid].to(torch.int64)
            indexer_kv_cache[slots // bs, slots % bs] = k_out[valid]
    return q_out, k_out


def fused_indexer_q_k_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-5,
    indexer_kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    k_positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm ``k`` before interleaved RoPE on ``(q, k)`` and optionally scatter ``k``."""
    t_q, num_heads, head_dim = q.shape
    t_k = k.shape[0]
    if t_q == 0 and t_k == 0:
        return torch.empty_like(q), torch.empty_like(k)

    k_pos_use = k_positions if k_positions is not None else positions
    can_triton = (
        q.is_cuda
        and k.is_cuda
        and k_norm_weight.is_cuda
        and cos_sin_cache.is_cuda
        and positions.is_cuda
        and k_pos_use.is_cuda
        and head_dim == 128
        and cos_sin_cache.shape[-1] == 64
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and k_norm_weight.shape == (128,)
        and positions.shape[0] == t_q
        and k_pos_use.shape[0] == t_k
    )
    if not can_triton:
        return _eager_indexer_q_k_norm_rope(
            q,
            k,
            k_norm_weight,
            cos_sin_cache,
            positions,
            eps,
            indexer_kv_cache,
            slot_mapping,
            k_positions=k_positions,
        )

    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    has_kv = indexer_kv_cache is not None and slot_mapping is not None and t_k > 0
    _indexer_qk_norm_rope_kernel[(max(t_q, t_k), num_heads + 1)](
        q,
        k,
        k_norm_weight,
        cos_sin_cache,
        positions,
        k_pos_use,
        q_out,
        k_out,
        indexer_kv_cache if has_kv else k_out,
        slot_mapping if has_kv else k_pos_use,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        cos_sin_cache.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        indexer_kv_cache.stride(0) if has_kv else 0,
        indexer_kv_cache.stride(1) if has_kv else 0,
        t_q=t_q,
        t_k=t_k,
        block_size=indexer_kv_cache.shape[1] if has_kv else 1,
        eps=float(eps),
        num_heads=num_heads,
        HAS_KV_CACHE=has_kv,
    )
    return q_out, k_out


def split_fp32_weights_proj_triplet_t(weights_proj_w: torch.Tensor) -> torch.Tensor:
    """Pack ``[N, K]`` FP32 weights into ``[K, 3*N]`` BF16 3-term split transposed."""
    return split_fp32_to_bf16_t(weights_proj_w, 3)


def fused_indexer_weights_proj(
    hidden_states: torch.Tensor,
    weights_proj_w: torch.Tensor,
) -> torch.Tensor:
    """Project BF16/FP16 ``hidden_states`` against FP32 ``weights_proj_w`` without global FP32 cast."""
    if (
        not hidden_states.is_cuda
        or not weights_proj_w.is_cuda
        or hidden_states.dim() != 2
        or weights_proj_w.dim() != 2
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or hidden_states.stride(-1) != 1
        or weights_proj_w.stride(-1) != 1
        or hidden_states.shape[1] != weights_proj_w.shape[1]
    ):
        return F.linear(hidden_states.float(), weights_proj_w)

    t_tokens, hidden_size = hidden_states.shape
    num_heads = weights_proj_w.shape[0]
    if t_tokens == 0 or num_heads == 0:
        return torch.empty(
            (t_tokens, num_heads), device=hidden_states.device, dtype=torch.float32
        )
    if hidden_size == 0:
        return F.linear(hidden_states.float(), weights_proj_w)

    if t_tokens <= 8 and hidden_size >= 512:
        sk = min(16, max(1, hidden_size // 256))
        if sk > 1:
            return _launch_small_m_fp32w(
                hidden_states,
                weights_proj_w,
                t_tokens,
                num_heads,
                hidden_size,
                triton.next_power_of_2(t_tokens),
                4,
                256,
                split_k=sk,
            )

    if (
        hidden_states.dtype == torch.bfloat16
        and weights_proj_w.dtype == torch.float32
        and hidden_size >= 128
        and (
            t_tokens >= 2048
            or (t_tokens >= 32 and torch.cuda.is_current_stream_capturing())
        )
    ):
        out_mm = _try_mm_split_fp32(hidden_states, weights_proj_w, num_heads, 3)
        if out_mm is not None:
            return out_mm

    if t_tokens >= 9 and hidden_size >= 128:
        bn = max(16, min(32, triton.next_power_of_2(num_heads)))
        if t_tokens <= 4096:
            bk, target_sk = (128, 16) if t_tokens <= 128 else (64, 8)
            sk = min(target_sk, max(1, hidden_size // bk))
            if sk > 1:
                return _launch_bf16_split_fp32w(
                    hidden_states,
                    weights_proj_w,
                    t_tokens,
                    num_heads,
                    hidden_size,
                    block_m=16,
                    block_n=bn,
                    block_k=bk,
                    num_w_terms=3,
                    split_k=sk,
                )
        return _launch_bf16_split_fp32w(
            hidden_states,
            weights_proj_w,
            t_tokens,
            num_heads,
            hidden_size,
            block_m=128,
            block_n=bn,
            block_k=128,
            num_w_terms=3,
            num_warps=8,
        )

    if hidden_size % 64 != 0:
        return F.linear(hidden_states.float(), weights_proj_w)
    bm = 1 if t_tokens <= 8 else (8 if t_tokens <= 256 else 16)
    bk = next((c for c in (512, 256, 128, 64) if hidden_size % c == 0), 64)
    return _launch_small_m_fp32w(
        hidden_states, weights_proj_w, t_tokens, num_heads, hidden_size, bm, 4, bk
    )


_FAST_TOPK_V2_FN: Any = None
_FAST_TOPK_V2_PROBED = False
_DSV4_SELECT_TOPK_FN: Any = None
_DSV4_SELECT_TOPK_PROBED = False


def _get_fast_topk_v2() -> Any:
    global _FAST_TOPK_V2_FN, _FAST_TOPK_V2_PROBED
    if not _FAST_TOPK_V2_PROBED:
        _FAST_TOPK_V2_PROBED = True
        try:
            from rtp_llm.models_py.kernels.cuda.fast_topk import fast_topk_v2

            _FAST_TOPK_V2_FN = fast_topk_v2
        except Exception:
            _FAST_TOPK_V2_FN = None
    return _FAST_TOPK_V2_FN


def _get_dsv4_select_topk() -> Any:
    global _DSV4_SELECT_TOPK_FN, _DSV4_SELECT_TOPK_PROBED
    if not _DSV4_SELECT_TOPK_PROBED:
        _DSV4_SELECT_TOPK_PROBED = True
        try:
            from rtp_llm.models_py.modules.dsv4.indexer_topk import (
                select_indexer_topk as _dsv4_select_indexer_topk,
            )

            _DSV4_SELECT_TOPK_FN = _dsv4_select_indexer_topk
        except Exception:
            _DSV4_SELECT_TOPK_FN = None
    return _DSV4_SELECT_TOPK_FN


def _torch_select_indexer_topk(
    scores: torch.Tensor,
    topk: int,
    valid_lengths: Optional[torch.Tensor],
    offset: int,
) -> torch.Tensor:
    t_q, cols = scores.shape
    k_use = min(topk, cols)
    idx_i32 = torch.topk(
        scores, k=k_use, dim=-1, largest=True, sorted=False
    ).indices.to(torch.int32)
    if k_use < topk:
        idx_i32 = torch.cat(
            [
                idx_i32,
                torch.full(
                    (t_q, topk - k_use), -1, device=scores.device, dtype=torch.int32
                ),
            ],
            dim=-1,
        )
    if valid_lengths is not None:
        lengths = valid_lengths.to(device=scores.device, dtype=torch.int32).view(-1, 1)
        idx_i32 = torch.where(idx_i32 < lengths, idx_i32, -1)
    if offset != 0:
        idx_i32 = torch.where(idx_i32 >= 0, idx_i32 + offset, idx_i32)
    return idx_i32


def select_indexer_topk(
    scores: torch.Tensor,
    topk: int,
    valid_lengths: Optional[torch.Tensor] = None,
    offset: int = 0,
    *,
    valid_lengths_prevalidated: bool = False,
) -> torch.Tensor:
    """Select top-``topk`` ``int32`` indices from indexer scores with ``-1`` padding."""
    t_q = scores.shape[0]
    if t_q == 0 or topk <= 0:
        return torch.empty((t_q, topk), device=scores.device, dtype=torch.int32)

    if (
        topk == 2048
        and valid_lengths_prevalidated
        and valid_lengths is not None
        and offset == 0
        and scores.is_cuda
        and scores.dtype == torch.float32
        and scores.dim() == 2
        and scores.is_contiguous()
        and valid_lengths.is_cuda
        and valid_lengths.dtype == torch.int32
        and valid_lengths.dim() == 1
        and valid_lengths.is_contiguous()
        and valid_lengths.shape[0] == t_q
    ):
        fast_fn = _get_fast_topk_v2()
        if fast_fn is not None:
            try:
                return fast_fn(scores, valid_lengths, 2048)
            except Exception:
                pass

    dsv4_fn = _get_dsv4_select_topk()
    if dsv4_fn is not None:
        try:
            return dsv4_fn(scores, topk, lengths=valid_lengths, offset=offset)
        except Exception:
            pass
    return _torch_select_indexer_topk(scores, topk, valid_lengths, offset)


def resolve_prefill_length_meta(
    attention_inputs: Any,
    fallback_max_input: int,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, int]:
    """Resolve and cache ``(has_prefix, max_input_len)`` once per forward step."""
    cache_key = ("prefill_len_meta", id(attention_inputs))
    if shared_cache is not None and cache_key in shared_cache:
        return shared_cache[cache_key]

    pref = attention_inputs.prefix_lengths
    has_prefix = pref is not None and pref.numel() > 0 and int(pref.max().item()) > 0
    in_lens = attention_inputs.input_lengths
    max_input = (
        int(in_lens.max().item())
        if (in_lens is not None and in_lens.numel() > 0)
        else int(fallback_max_input)
    )
    result = (has_prefix, max_input)
    if shared_cache is not None:
        shared_cache[cache_key] = result
    return result


def resolve_cp_max_kv_len(
    attention_inputs: Any,
    cp_params: Any,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    """Resolve CP prefill ``max_kv_len`` once per forward without GPU syncs."""
    cache_key = ("cp_max_kv_len", id(attention_inputs), id(cp_params))
    if shared_cache is not None and cache_key in shared_cache:
        return shared_cache[cache_key]

    max_kv: Optional[int] = None
    cp_info = attention_inputs.context_parallel_info
    if cp_info is not None:
        act_cpu = cp_info.prefill_actual_input_lengths_cpu
        if act_cpu is not None and act_cpu.device.type == "cpu" and act_cpu.numel() > 0:
            pref_cpu = cp_info.prefill_prefix_lengths_cpu
            if (
                pref_cpu is None
                or pref_cpu.device.type != "cpu"
                or pref_cpu.numel() != act_cpu.numel()
            ):
                pc = attention_inputs.prefix_lengths
                pref_cpu = (
                    pc
                    if (
                        pc is not None
                        and pc.device.type == "cpu"
                        and pc.numel() == act_cpu.numel()
                    )
                    else None
                )
            if pref_cpu is not None:
                max_kv = int((act_cpu + pref_cpu).max().item())
            elif (
                attention_inputs.prefix_lengths is None
                or attention_inputs.prefix_lengths.numel() == 0
            ):
                max_kv = int(act_cpu.max().item())

    if max_kv is None:
        cu_k = cp_params.cu_kv_seqlens_global if cp_params is not None else None
        if cu_k is not None and cu_k.numel() > 1:
            max_kv = int((cu_k[1:] - cu_k[:-1]).max().item())

    if shared_cache is not None and max_kv is not None:
        shared_cache[cache_key] = max_kv
    return max_kv


__all__ = [
    "can_use_mm_out_fp32",
    "fused_indexer_q_k_norm_rope",
    "fused_indexer_weights_proj",
    "resolve_cp_max_kv_len",
    "resolve_prefill_length_meta",
    "select_indexer_topk",
    "split_fp32_weights_proj_triplet_t",
]
