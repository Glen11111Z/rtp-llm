"""Hy4-flash DFLY speculative draft-side Triton index, planning, and decode kernels."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

from rtp_llm.models_py.modules.hy4flash._utils import _HAS_TRITON, _next_pow2
from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
    _alloc_ue8m0,
)
from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
    _num_warps as _num_warps_for_d,
)

_MAX_QUERY_WIDTH = 128
_MAX_WINDOW = 1024


if _HAS_TRITON:
    import triton
    import triton.language as tl

    from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
        _hy4_add_rmsnorm_with_sum_kernel,
        _quant_store_ue8m0,
    )

    @triton.jit
    def _build_dfly_reuse_mask_kernel(
        Hist,
        Out,
        T,
        K,
        BLOCK_START,
        HIST_STRIDE,
        OUT_PLANE_STRIDE,
        WINDOW: tl.constexpr,
        WIDTH: tl.constexpr,
        HAS_HIST: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = Out + row * OUT_PLANE_STRIDE
        win_start = BLOCK_START - WINDOW
        if HAS_HIST:
            h0 = (
                tl.load(Hist + row * HIST_STRIDE).to(tl.int32)
                if T > 0
                else tl.full((), -1, dtype=tl.int32)
            )
            is_recent = h0 == -3
            use_scatter = (h0 != -2) & (~is_recent)
            if use_scatter:
                for k0 in range(0, K, BLOCK_K):
                    k = k0 + tl.arange(0, BLOCK_K)
                    tl.store(base + k, False, mask=k < K)
                tl.debug_barrier()
                for t0 in range(0, T, BLOCK_T):
                    t = t0 + tl.arange(0, BLOCK_T)
                    idx = tl.load(
                        Hist + row * HIST_STRIDE + t, mask=t < T, other=-1
                    ).to(tl.int64)
                    tl.store(base + idx, True, mask=(idx >= 0) & (idx < win_start))
                tl.debug_barrier()
            rec_lo = tl.maximum(win_start - T, 0)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            kmask = k < K
            window_v = (k >= win_start) & (k < BLOCK_START) & kmask
            if HAS_HIST:
                row0_v = tl.load(base + k, mask=kmask & use_scatter, other=False)
                fallback_v = tl.where(
                    is_recent,
                    (k >= rec_lo) & (k < win_start) & kmask,
                    (k < win_start) & kmask,
                )
                hist_v = tl.where(use_scatter, row0_v, fallback_v)
            else:
                hist_v = (k < win_start) & kmask
            for s in tl.static_range(WIDTH):
                causal = (k >= BLOCK_START) & (k <= BLOCK_START + s) & kmask
                tl.store(base + s * K + k, ~(window_v | causal | hist_v), mask=kmask)

    @triton.jit
    def _dfly_anchor_write_multi_kernel(
        feat_ptr,
        starts_ptr,
        table_ptr,
        flags_ptr,
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        S,
        WIDTH,
        N_BLOCKS,
        layer_offset,
        DIM: tl.constexpr,
        SHARD: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        N_CHUNK_LAYERS: tl.constexpr,
        VALIDATE: tl.constexpr,
        BLOCK_SHARD: tl.constexpr,
        ALLOW_NULL: tl.constexpr = 0,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        local_l = tl.program_id(1)
        b = pid_t // S
        s = pid_t % S
        layer_idx = layer_offset + local_l

        slot = tl.load(starts_ptr + b).to(tl.int64) + s
        block = tl.maximum(tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1), 0)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (not id_ok) if ALLOW_NULL == 0 else ((not id_ok) & (bid != -1))
            if bad:
                tl.atomic_max(flags_ptr + b, 1)
        if id_ok:
            offs = tl.arange(0, BLOCK_SHARD)
            in_shard = offs < SHARD
            dim_col = layer_idx * SHARD + offs
            val = tl.load(
                feat_ptr + pid_t * DIM + dim_col,
                mask=in_shard & (dim_col < DIM),
                other=0.0,
            ).to(p0.dtype.element_ty)
            dst_off = bid.to(tl.int64) * ROW + (slot % SEQ) * SHARD + offs
            if local_l == 0:
                tl.store(p0 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 1:
                if local_l == 1:
                    tl.store(p1 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 2:
                if local_l == 2:
                    tl.store(p2 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 3:
                if local_l == 3:
                    tl.store(p3 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 4:
                if local_l == 4:
                    tl.store(p4 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 5:
                if local_l == 5:
                    tl.store(p5 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 6:
                if local_l == 6:
                    tl.store(p6 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 7:
                if local_l == 7:
                    tl.store(p7 + dst_off, val, mask=in_shard)

    @triton.jit
    def _dfly_anchor_read_multi_kernel(
        idx_ptr,
        table_ptr,
        out_ptr,
        flags_ptr,
        out_starts_ptr,
        out_ends_ptr,
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        WIDTH,
        N_BLOCKS,
        layer_offset,
        query_width,
        DIM: tl.constexpr,
        SHARD: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        N_CHUNK_LAYERS: tl.constexpr,
        FROM_BASES: tl.constexpr,
        EMIT_BOUNDS: tl.constexpr,
        VALIDATE: tl.constexpr,
        BLOCK_SHARD: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        local_l = tl.program_id(1)
        layer_idx = layer_offset + local_l

        raw = tl.load(idx_ptr + b).to(tl.int64)
        if FROM_BASES:
            active = raw > 0
            slot = tl.where(active, raw - 1, 0)
            if EMIT_BOUNDS and layer_idx == 0:
                tl.store(out_starts_ptr + b, raw)
                tl.store(out_ends_ptr + b, raw + query_width)
        else:
            active = True
            slot = raw

        block = tl.maximum(tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1), 0)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            if active and not id_ok:
                tl.atomic_max(flags_ptr + b, 1)

        offs = tl.arange(0, BLOCK_SHARD)
        dim_col = layer_idx * SHARD + offs
        in_dim = (offs < SHARD) & (dim_col < DIM)
        rmem = in_dim & id_ok & active
        src_off = bid.to(tl.int64) * ROW + (slot % SEQ) * SHARD + offs

        val = tl.zeros((BLOCK_SHARD,), dtype=out_ptr.dtype.element_ty)
        if local_l == 0:
            val = tl.load(p0 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 1:
            if local_l == 1:
                val = tl.load(p1 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 2:
            if local_l == 2:
                val = tl.load(p2 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 3:
            if local_l == 3:
                val = tl.load(p3 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 4:
            if local_l == 4:
                val = tl.load(p4 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 5:
            if local_l == 5:
                val = tl.load(p5 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 6:
            if local_l == 6:
                val = tl.load(p6 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 7:
            if local_l == 7:
                val = tl.load(p7 + src_off, mask=rmem, other=0.0)
        tl.store(out_ptr + b * DIM + dim_col, val, mask=in_dim)

    @triton.jit
    def _dfly_clamp_embed_kernel(
        ids_ptr,
        embed_ptr,
        out_ptr,
        embed_row_stride,
        vocab_size,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        raw_id = tl.load(ids_ptr + row).to(tl.int64)
        tok_id = tl.where((raw_id >= 0) & (raw_id < vocab_size), raw_id, 0)
        cols = tile * BLOCK_D + tl.arange(0, BLOCK_D)
        cmask = cols < DIM
        val = tl.load(embed_ptr + tok_id * embed_row_stride + cols, mask=cmask, other=0)
        tl.store(out_ptr + row * DIM + cols, val, mask=cmask)

    @triton.jit
    def _dfly_dual_rmsnorm_cat_strided_kernel(
        a_ptr,
        wa_ptr,
        b_ptr,
        wb_ptr,
        out_ptr,
        stride_a,
        stride_b,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        branch = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if branch == 0:
            x = tl.load(a_ptr + row * stride_a + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            w = tl.load(wa_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out_row = out_ptr + row * (2 * D)
        else:
            x = tl.load(b_ptr + row * stride_b + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            w = tl.load(wb_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out_row = out_ptr + row * (2 * D) + D
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(out_row + offs, (x * inv * w).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _dfly_slot0_add_rmsnorm_ue8m0_kernel(
        emb_ptr,
        fused_ptr,
        gate_ptr,
        ln_ptr,
        hidden_out_ptr,
        norm_out_ptr,
        q_fp8_ptr,
        q_s_ptr,
        Q,
        aligned_m,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        GATE_BF16: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        INPLACE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b = pid // Q
        q = pid % Q
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D

        x_raw = tl.load(emb_ptr + pid * D + d_off, mask=d_mask, other=0.0)
        x = x_raw.to(tl.float32)
        if q == 0:
            f = tl.load(fused_ptr + b * D + d_off, mask=d_mask, other=0.0).to(
                tl.float32
            )
            g = tl.load(gate_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
            prod = (g * f).to(tl.bfloat16).to(tl.float32) if GATE_BF16 else (g * f)
            xb = (x + prod).to(hidden_out_ptr.dtype.element_ty)
            tl.store(hidden_out_ptr + pid * D + d_off, xb, mask=d_mask)
            x = xb.to(tl.float32)
        elif not INPLACE:
            tl.store(hidden_out_ptr + pid * D + d_off, x_raw, mask=d_mask)

        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        w = tl.load(ln_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        yb = (x * inv * w).to(norm_out_ptr.dtype.element_ty)
        tl.store(norm_out_ptr + pid * D + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            _quant_store_ue8m0(
                yb, q_fp8_ptr, q_s_ptr, pid, d_off, d_mask, aligned_m, D, BLOCK_D
            )

    @triton.jit
    def _store_pos_cos_sin(
        src_ptr,
        bases_ptr,
        inv_ptr,
        plane_ptr,
        cos_ptr,
        sin_ptr,
        t,
        b,
        q,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        POS_MODE: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_R)
        rmask = offs < R // 2
        inv = tl.load(inv_ptr + offs, mask=rmask, other=0.0)
        if POS_MODE == 0:
            pos_sel = (tl.load(bases_ptr + b).to(tl.int64) + q).to(tl.float32)
        elif POS_MODE == 1:
            pos_sel = tl.load(src_ptr + t).to(tl.int64).to(tl.float32)
        else:
            p0 = tl.load(src_ptr + 3 * t).to(tl.int64).to(tl.float32)
            p1 = tl.load(src_ptr + 3 * t + 1).to(tl.int64).to(tl.float32)
            p2 = tl.load(src_ptr + 3 * t + 2).to(tl.int64).to(tl.float32)
            plane = tl.load(plane_ptr + offs, mask=rmask, other=0)
            pos_sel = tl.where(plane == 1, p1, tl.where(plane == 2, p2, p0))
        freq = pos_sel * inv
        c = tl.cos(freq)
        sn = tl.sin(freq)
        tl.store(cos_ptr + t * R + offs, c, mask=rmask)
        tl.store(cos_ptr + t * R + R // 2 + offs, c, mask=rmask)
        tl.store(sin_ptr + t * R + offs, sn, mask=rmask)
        tl.store(sin_ptr + t * R + R // 2 + offs, sn, mask=rmask)

    @triton.jit
    def _accum_anchor_shard(
        p, pool_row, d_off, d_mask, valid, h_f32, k: tl.constexpr, SHARD: tl.constexpr
    ):
        mk = valid & (d_off >= k * SHARD) & (d_off < (k + 1) * SHARD) & d_mask
        vk = tl.load(p + pool_row + (d_off - k * SHARD), mask=mk, other=0.0).to(
            tl.float32
        )
        return tl.where(mk, vk, h_f32)

    @triton.jit
    def _dfly_cos_sin_from_inputs_kernel(
        src_ptr,
        inv_ptr,
        plane_ptr,
        cos_ptr,
        sin_ptr,
        Q,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        POS_MODE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        _store_pos_cos_sin(
            src_ptr,
            src_ptr,
            inv_ptr,
            plane_ptr,
            cos_ptr,
            sin_ptr,
            pid,
            pid // Q,
            pid % Q,
            R,
            BLOCK_R,
            POS_MODE,
        )

    @triton.jit
    def _dfly_propose_preamble_kernel(
        ids_ptr,
        embed_ptr,
        bases_ptr,
        table_ptr,
        flags_ptr,
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        enorm_ptr,
        hnorm_ptr,
        pos_ptr,
        inv_ptr,
        plane_ptr,
        emb_out_ptr,
        combined_ptr,
        cos_ptr,
        sin_ptr,
        starts_out_ptr,
        ends_out_ptr,
        Q,
        embed_stride,
        vocab_size,
        tbl_width,
        n_blocks,
        eps,
        DIM: tl.constexpr,
        SHARD: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        N_LAYERS: tl.constexpr,
        R: tl.constexpr,
        POS_MODE: tl.constexpr,
        VALIDATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        role = tl.program_id(1).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < DIM

        if role < Q:
            t = b * Q + role
            raw_id = tl.load(ids_ptr + t).to(tl.int64)
            tok_id = tl.where((raw_id >= 0) & (raw_id < vocab_size), raw_id, 0)
            e_val = tl.load(
                embed_ptr + tok_id * embed_stride + d_off, mask=d_mask, other=0.0
            )
            tl.store(emb_out_ptr + t * DIM + d_off, e_val, mask=d_mask)
            if role == 0:
                ef = e_val.to(tl.float32)
                e_inv = tl.rsqrt(tl.sum(ef * ef, axis=0) / DIM + eps)
                ew = tl.load(enorm_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(
                    combined_ptr + b * (2 * DIM) + d_off,
                    (ef * e_inv * ew).to(combined_ptr.dtype.element_ty),
                    mask=d_mask,
                )
            _store_pos_cos_sin(
                pos_ptr,
                bases_ptr,
                inv_ptr,
                plane_ptr,
                cos_ptr,
                sin_ptr,
                t,
                b,
                role,
                R,
                BLOCK_R,
                POS_MODE,
            )
        else:
            base = tl.load(bases_ptr + b).to(tl.int64)
            tl.store(starts_out_ptr + b, base)
            tl.store(ends_out_ptr + b, base + Q)
            active = base > 0
            slot = tl.where(active, base - 1, 0)
            block_raw = slot // SEQ
            in_range = (block_raw >= 0) & (block_raw < tbl_width)
            bid = tl.load(
                table_ptr
                + b * tbl_width
                + tl.where(in_range, block_raw, 0).to(tl.int32)
            )
            id_ok = in_range & (bid >= 0) & (bid < n_blocks)
            if VALIDATE:
                if active and not id_ok:
                    tl.store(flags_ptr + b, 1)
            valid = active & id_ok
            pool_row = tl.where(valid, bid.to(tl.int64), 0) * ROW + (slot % SEQ) * SHARD

            h_f32 = tl.load(
                p0 + pool_row + d_off, mask=valid & (d_off < SHARD) & d_mask, other=0.0
            ).to(tl.float32)
            if N_LAYERS > 1:
                h_f32 = _accum_anchor_shard(
                    p1, pool_row, d_off, d_mask, valid, h_f32, 1, SHARD
                )
            if N_LAYERS > 2:
                h_f32 = _accum_anchor_shard(
                    p2, pool_row, d_off, d_mask, valid, h_f32, 2, SHARD
                )
            if N_LAYERS > 3:
                h_f32 = _accum_anchor_shard(
                    p3, pool_row, d_off, d_mask, valid, h_f32, 3, SHARD
                )
            if N_LAYERS > 4:
                h_f32 = _accum_anchor_shard(
                    p4, pool_row, d_off, d_mask, valid, h_f32, 4, SHARD
                )
            if N_LAYERS > 5:
                h_f32 = _accum_anchor_shard(
                    p5, pool_row, d_off, d_mask, valid, h_f32, 5, SHARD
                )
            if N_LAYERS > 6:
                h_f32 = _accum_anchor_shard(
                    p6, pool_row, d_off, d_mask, valid, h_f32, 6, SHARD
                )
            if N_LAYERS > 7:
                h_f32 = _accum_anchor_shard(
                    p7, pool_row, d_off, d_mask, valid, h_f32, 7, SHARD
                )

            h_inv = tl.rsqrt(tl.sum(h_f32 * h_f32, axis=0) / DIM + eps)
            hw = tl.load(hnorm_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(
                combined_ptr + b * (2 * DIM) + DIM + d_off,
                (h_f32 * h_inv * hw).to(combined_ptr.dtype.element_ty),
                mask=d_mask,
            )


# ---------------------------------------------------------------------------
# shared gate / helpers (triton-free: the module stays CPU-importable)
# ---------------------------------------------------------------------------


def _normalize_device(device) -> torch.device:
    """Concrete device (a ``cuda`` device without index resolves to the
    current one, so ``torch.device("cuda")`` compares equal to ``cuda:0``
    tensors — no device sync, host metadata only)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _shape_ctx(t: torch.Tensor, *, extra: str = "") -> str:
    base = (
        f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, "
        f"dtype={t.dtype}, device={t.device}"
    )
    return f"{base}, {extra}" if extra else base


def _can_use_dfly_kernels(device, *, query_width: int, window: int) -> bool:
    """Shared availability axes: triton importable, CUDA non-HIP, inference,
    geometry in bounds. A miss keeps the caller's eager body verbatim."""
    if not _HAS_TRITON:
        return False
    if torch.is_grad_enabled():
        return False
    return (
        torch.device(device).type == "cuda"
        and torch.version.hip is None
        and 0 < query_width <= _MAX_QUERY_WIDTH
        and 0 <= window <= _MAX_WINDOW
    )


# ---------------------------------------------------------------------------
# K3: the derived dense reuse mask (our module-consumer form)
# ---------------------------------------------------------------------------


def _launch_build_dfly_reuse_mask(
    history_indices,
    out,
    *,
    width: int,
    window: int,
    cache_len: int,
    block_start: int,
    num_warps: int,
):
    """The K3 Triton seam: grid=(B,), BLOCK_K=1024 / BLOCK_T=256 tiles, the
    runtime-bound K/T loops, WIDTH/WINDOW/HAS_HIST constexprs."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_DFLY_KERNEL_TRITON: triton is unavailable; the dfly reuse "
            "mask kernel requires it. "
            + _shape_ctx(out, extra=f"width={width}, cache_len={cache_len}")
        )
    if history_indices is None:
        hist, hist_t, hist_stride = None, 0, 0
    else:
        hist, hist_t, hist_stride = (
            history_indices,
            history_indices.shape[1],
            history_indices.stride(0),
        )
    _build_dfly_reuse_mask_kernel[(out.shape[0],)](
        hist,
        out,
        hist_t,
        cache_len,
        block_start,
        hist_stride,
        out.stride(0),
        WINDOW=window,
        WIDTH=width,
        HAS_HIST=history_indices is not None,
        BLOCK_K=1024,
        BLOCK_T=256,
        num_warps=num_warps,
    )


def build_dfly_reuse_mask(
    *,
    history_indices: Optional[torch.Tensor],
    batch_size: int,
    width: int,
    cache_len: int,
    window: int,
    device,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """The [B, S, K] bool MASKED tensor (True = invisible) that replaces
    ``Hy4DflyAttention._reuse_mask``'s ~10-op torch chain with ONE launch.

    ``history_indices`` ``[B, T]`` int32/int64 (the target topk snapshot's
    logical row ids; -1 invalid), or ``None`` for the full-history oracle
    form. ``cache_len`` K >= width (the block rows are K-S .. K-1);
    ``window`` = dfly_context_local_window. Bit-exact vs the eager
    ``_reuse_mask`` (integers). Entries >= cache_len in the snapshot are
    ignored here where the eager scatter would raise — the producer
    contract (snapshot positions < anchor <= K-S) keeps them in range.
    Returns ``None`` on a gate miss (the caller runs the eager body).
    """
    device = _normalize_device(device)
    if not _can_use_dfly_kernels(device, query_width=width, window=window):
        return None
    if batch_size <= 0 or cache_len < width:
        return None
    if history_indices is not None and (
        history_indices.device != device or not history_indices.is_contiguous()
    ):
        return None
    block_start = int(cache_len) - int(width)
    if out is None:
        out = torch.empty(
            (batch_size, width, cache_len), dtype=torch.bool, device=device
        )
    if (
        tuple(out.shape) != (batch_size, width, cache_len)
        or out.dtype != torch.bool
        or out.device != torch.device(device)
        or out.stride(2) != 1
        or out.stride(1) != cache_len
    ):
        raise RuntimeError(
            "HY4_DFLY_KERNEL_REUSE_MASK_OUT: expected a [B, S, K] bool "
            f"row-contiguous mask for B={batch_size}, S={width}, "
            f"K={cache_len} on {device}; got " + _shape_ctx(out)
        )
    if history_indices is not None:
        if (
            history_indices.dim() != 2
            or history_indices.shape[0] != batch_size
            or history_indices.dtype not in (torch.int32, torch.int64)
        ):
            raise RuntimeError(
                "HY4_DFLY_KERNEL_REUSE_MASK_HIST: history_indices must be "
                f"[B, T] int32/int64 for B={batch_size}; got "
                + _shape_ctx(history_indices)
            )
    try:
        _launch_build_dfly_reuse_mask(
            history_indices,
            out,
            width=width,
            window=int(window),
            cache_len=int(cache_len),
            block_start=block_start,
            num_warps=4,
        )
    except Exception as e:
        hist_desc = "None" if history_indices is None else tuple(history_indices.shape)
        raise RuntimeError(
            "HY4_DFLY_KERNEL_LAUNCH: the dfly reuse-mask Triton kernel "
            "failed: "
            + _shape_ctx(
                out,
                extra=(
                    f"batch_size={batch_size}, width={width}, "
                    f"cache_len={cache_len}, window={window}, "
                    f"block_start={block_start}, "
                    f"history_indices={hist_desc} "
                    f"cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return out


# ---------------------------------------------------------------------------
# plane map (the producer/dedup semantics)
# ---------------------------------------------------------------------------


def dfly_producer_layers(index_layers) -> Tuple[int, ...]:
    """The distinct target index layers, in layer order: one top-k plane
    each (upstream ``dfly_utils.dfly_producer_layers``)."""
    return tuple(sorted(set(int(x) for x in index_layers)))


def dfly_draft_topk_planes(index_layers) -> Tuple[int, ...]:
    """The top-k plane each draft layer reads, for ``index_layers[i]`` of
    draft layer ``i``; draft layers sharing a target index layer share its
    plane (upstream ``dfly_utils.dfly_draft_topk_planes``)."""
    producers = dfly_producer_layers(index_layers)
    return tuple(producers.index(int(layer)) for layer in index_layers)


# ---------------------------------------------------------------------------
# Runtime fused DFLY decode/commit kernels (multi-layer anchor I/O, embed,
# strided dual-RMSNorm, slot0+input_ln, post_norm+add+post_ln, direct RoPE)
# ---------------------------------------------------------------------------


def _cuda_triton_ok() -> bool:
    return _HAS_TRITON and not torch.is_grad_enabled() and torch.version.hip is None


def _validate_anchor_io(
    idx_or_starts: torch.Tensor,
    table: torch.Tensor,
    pools,
    *,
    batch: int,
    dim: int,
    shard_elems: int,
    dev: torch.device,
    pool_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if (
        not idx_or_starts.is_cuda
        or not table.is_cuda
        or idx_or_starts.dtype not in (torch.int32, torch.int64)
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or not pools
        or shard_elems <= 0
        or shard_elems > 4096
        or dim <= 0
        or len(pools) * shard_elems < dim
    ):
        return None
    s1d = idx_or_starts.reshape(-1)
    if (
        s1d.shape[0] < batch
        or not s1d.is_contiguous()
        or table.dim() != 2
        or table.shape[0] < batch
        or table.shape[1] <= 0
        or s1d.device != dev
        or table.device != dev
    ):
        return None
    for p in pools:
        if not p.is_cuda or p.device != dev or p.dtype != pool_dtype:
            return None
    return s1d


def _pad8_pools(chunk_pools):
    return list(chunk_pools) + [chunk_pools[0]] * (8 - len(chunk_pools))


def dfly_write_anchor_shards(
    features: torch.Tensor,
    starts: torch.Tensor,
    table: torch.Tensor,
    pools,
    *,
    seq: int,
    row_stride: int,
    n_blocks: int,
    shard_elems: int,
    validate: bool = True,
    allow_null: bool = False,
) -> Optional[bool]:
    if (
        not _cuda_triton_ok()
        or not features.is_cuda
        or features.dim() != 3
        or not features.is_contiguous()
        or not pools
    ):
        return None
    B, S, D = int(features.shape[0]), int(features.shape[1]), int(features.shape[2])
    if B == 0 or S == 0:
        return True if len(pools) * shard_elems >= D else None
    dev = features.device
    starts_1d = _validate_anchor_io(
        starts,
        table,
        pools,
        batch=B,
        dim=D,
        shard_elems=shard_elems,
        dev=dev,
        pool_dtype=features.dtype,
    )
    if starts_1d is None:
        return None
    flags = torch.zeros(B, dtype=torch.int32, device=dev) if validate else table
    block_shard = _next_pow2(max(shard_elems, 16))
    nw = 4 if block_shard <= 1024 else 8
    for base_l in range(0, len(pools), 8):
        chunk = pools[base_l : base_l + 8]
        p = _pad8_pools(chunk)
        _dfly_anchor_write_multi_kernel[(B * S, len(chunk))](
            features,
            starts_1d,
            table,
            flags,
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[7],
            S,
            int(table.shape[1]),
            n_blocks,
            base_l,
            DIM=D,
            SHARD=shard_elems,
            SEQ=seq,
            ROW=row_stride,
            N_CHUNK_LAYERS=len(chunk),
            VALIDATE=validate,
            BLOCK_SHARD=block_shard,
            ALLOW_NULL=1 if allow_null else 0,
            num_warps=nw,
        )
    if validate and bool(flags.any()):
        raise RuntimeError(
            f"HY4_PAGED_BLOCK_ID: tag=dfly_anchor: invalid block id in "
            f"anchor shard write (pool [0, {n_blocks}))"
        )
    return True


def dfly_read_anchor_shards(
    indices: torch.Tensor,
    table: torch.Tensor,
    pools,
    *,
    dim: int,
    shard_elems: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    from_bases: bool = False,
    query_width: int = 0,
    emit_bounds: bool = False,
    validate: bool = True,
):
    if not _cuda_triton_ok() or not pools:
        return None
    dev, pool_dtype = pools[0].device, pools[0].dtype
    B = int(indices.numel())
    idx_1d = _validate_anchor_io(
        indices,
        table,
        pools,
        batch=B,
        dim=dim,
        shard_elems=shard_elems,
        dev=dev,
        pool_dtype=pool_dtype,
    )
    if idx_1d is None:
        return None
    out = torch.empty((B, dim), dtype=pool_dtype, device=dev)
    if emit_bounds:
        out_starts = torch.empty((B,), dtype=torch.int64, device=dev)
        out_ends = torch.empty((B,), dtype=torch.int64, device=dev)
    else:
        out_starts = out_ends = idx_1d
    if B == 0:
        return (out, out_starts, out_ends) if emit_bounds else out
    flags = torch.zeros(B, dtype=torch.int32, device=dev) if validate else table
    block_shard = _next_pow2(max(shard_elems, 16))
    nw = 4 if block_shard <= 1024 else 8
    for base_l in range(0, len(pools), 8):
        chunk = pools[base_l : base_l + 8]
        p = _pad8_pools(chunk)
        _dfly_anchor_read_multi_kernel[(B, len(chunk))](
            idx_1d,
            table,
            out,
            flags,
            out_starts,
            out_ends,
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[7],
            int(table.shape[1]),
            n_blocks,
            base_l,
            query_width,
            DIM=dim,
            SHARD=shard_elems,
            SEQ=seq,
            ROW=row_stride,
            N_CHUNK_LAYERS=len(chunk),
            FROM_BASES=from_bases,
            EMIT_BOUNDS=emit_bounds and base_l == 0,
            VALIDATE=validate,
            BLOCK_SHARD=block_shard,
            num_warps=nw,
        )
    if validate and bool(flags.any()):
        raise RuntimeError(
            f"HY4_PAGED_BLOCK_ID: tag=dfly_anchor: invalid block id in "
            f"anchor shard read (pool [0, {n_blocks}))"
        )
    return (out, out_starts, out_ends) if emit_bounds else out


def dfly_clamp_embed(ids: torch.Tensor, embed: torch.Tensor) -> Optional[torch.Tensor]:
    if (
        not _cuda_triton_ok()
        or not ids.is_cuda
        or not embed.is_cuda
        or ids.device != embed.device
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
        or embed.dim() != 2
        or embed.stride(1) != 1
        or embed.shape[0] <= 0
        or embed.shape[1] <= 0
    ):
        return None
    n_rows, dim = int(ids.numel()), int(embed.shape[1])
    out = torch.empty((*ids.shape, dim), dtype=embed.dtype, device=embed.device)
    if n_rows > 0:
        block_d = 512 if dim >= 512 else _next_pow2(max(dim, 16))
        _dfly_clamp_embed_kernel[(n_rows, (dim + block_d - 1) // block_d)](
            ids.reshape(-1),
            embed,
            out.view(n_rows, dim),
            int(embed.stride(0)),
            int(embed.shape[0]),
            DIM=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out


def _flatten_uniform_rows(x: torch.Tensor) -> Optional[torch.Tensor]:
    if x.dim() == 2:
        return x
    if x.dim() == 3:
        b, s, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if b == 1 or s == 1 or x.stride(0) == s * x.stride(1):
            return x.view(b * s, d)
    return None


def dfly_dual_rmsnorm_cat(
    a: torch.Tensor,
    wa: torch.Tensor,
    b: torch.Tensor,
    wb: torch.Tensor,
    eps: float,
) -> Optional[torch.Tensor]:
    if (
        not _cuda_triton_ok()
        or not (a.is_cuda and b.is_cuda and wa.is_cuda and wb.is_cuda)
        or not (a.device == b.device == wa.device == wb.device)
        or a.shape != b.shape
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or a.stride(-1) != 1
        or b.stride(-1) != 1
        or wa.dim() != 1
        or wb.dim() != 1
        or not wa.is_contiguous()
        or not wb.is_contiguous()
    ):
        return None
    d = int(a.shape[-1])
    if d < 1 or d > 8192 or wa.numel() != d or wb.numel() != d:
        return None
    fa, fb = _flatten_uniform_rows(a), _flatten_uniform_rows(b)
    if fa is None or fb is None:
        return None
    n = int(fa.shape[0])
    out = torch.empty((n, 2 * d), dtype=a.dtype, device=a.device)
    if n > 0:
        block_d = _next_pow2(d)
        _dfly_dual_rmsnorm_cat_strided_kernel[(n, 2)](
            fa,
            wa,
            fb,
            wb,
            out,
            int(fa.stride(0)),
            int(fb.stride(0)),
            eps,
            D=d,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_d(block_d),
        )
    return out.view(*a.shape[:-1], 2 * d)


def dfly_slot0_add_rmsnorm_ue8m0(
    embeddings: torch.Tensor,
    fused_delta: torch.Tensor,
    gate: torch.Tensor,
    ln_weight: torch.Tensor,
    eps: float,
    *,
    return_fp8_ue8m0: bool = False,
    inplace: bool = False,
):
    if (
        not _cuda_triton_ok()
        or not (
            embeddings.is_cuda
            and fused_delta.is_cuda
            and gate.is_cuda
            and ln_weight.is_cuda
        )
        or not (
            embeddings.device == fused_delta.device == gate.device == ln_weight.device
        )
        or embeddings.dtype != torch.bfloat16
        or fused_delta.dtype != torch.bfloat16
        or gate.dtype not in (torch.bfloat16, torch.float32)
        or ln_weight.dtype not in (torch.bfloat16, torch.float32)
        or embeddings.dim() != 3
        or fused_delta.dim() != 2
        or not (
            embeddings.is_contiguous()
            and fused_delta.is_contiguous()
            and gate.is_contiguous()
            and ln_weight.is_contiguous()
        )
        or gate.dim() != 1
        or ln_weight.dim() != 1
    ):
        return None
    B, Q, D = (
        int(embeddings.shape[0]),
        int(embeddings.shape[1]),
        int(embeddings.shape[2]),
    )
    if (
        B <= 0
        or Q <= 0
        or D < 1
        or D > 8192
        or tuple(fused_delta.shape) != (B, D)
        or gate.numel() != D
        or ln_weight.numel() != D
    ):
        return None
    quant = bool(return_fp8_ue8m0 and (D % 512) == 0)
    n = B * Q
    emb_2d = embeddings.view(n, D)
    hidden_out_2d = emb_2d if inplace else torch.empty_like(emb_2d)
    block_d = _next_pow2(D)
    if quant:
        aligned_m, norm_out_2d, q_fp8, q_s_raw = _alloc_ue8m0(
            n, D, embeddings.device, True, hidden_out_2d
        )
    else:
        aligned_m, norm_out_2d = 1, torch.empty_like(emb_2d)
        q_fp8 = q_s_raw = norm_out_2d
    _dfly_slot0_add_rmsnorm_ue8m0_kernel[(n,)](
        emb_2d,
        fused_delta,
        gate,
        ln_weight,
        hidden_out_2d,
        norm_out_2d,
        q_fp8,
        q_s_raw,
        Q,
        aligned_m,
        eps,
        D=D,
        BLOCK_D=block_d,
        GATE_BF16=gate.dtype == torch.bfloat16,
        QUANT_UE8M0=quant,
        INPLACE=inplace,
        num_warps=_num_warps_for_d(block_d),
        enable_fp_fusion=False,
    )
    if quant:
        return (
            hidden_out_2d.view(B, Q, D),
            norm_out_2d.view(B, Q, D),
            q_fp8,
            q_s_raw.transpose(0, 1)[:n, :],
        )
    return hidden_out_2d.view(B, Q, D), norm_out_2d.view(B, Q, D), None, None


def dfly_norm_add_rmsnorm_ue8m0(
    hidden: torch.Tensor,
    o_out: torch.Tensor,
    post_norm: torch.Tensor,
    post_ln: torch.Tensor,
    eps: float,
    *,
    return_fp8_ue8m0: bool = False,
    return_bf16: bool = True,
    inplace: bool = False,
):
    if (
        not _cuda_triton_ok()
        or not (
            hidden.is_cuda and o_out.is_cuda and post_norm.is_cuda and post_ln.is_cuda
        )
        or not (hidden.device == o_out.device == post_norm.device == post_ln.device)
        or hidden.dtype != torch.bfloat16
        or o_out.dtype != torch.bfloat16
        or hidden.shape != o_out.shape
        or hidden.dim() < 2
        or not (
            hidden.is_contiguous()
            and o_out.is_contiguous()
            and post_norm.is_contiguous()
            and post_ln.is_contiguous()
        )
        or post_norm.dim() != 1
        or post_ln.dim() != 1
    ):
        return None
    d = int(hidden.shape[-1])
    if d < 1 or d > 8192 or post_norm.numel() != d or post_ln.numel() != d:
        return None
    h2d, o2d = hidden.view(-1, d), o_out.view(-1, d)
    n = int(h2d.shape[0])
    if n == 0:
        return None
    quant = bool(return_fp8_ue8m0 and (d % 512) == 0)
    sum_out = h2d if inplace else torch.empty_like(h2d)
    block_d = _next_pow2(d)
    if quant:
        aligned_m, norm_out, q_fp8, q_s_raw = _alloc_ue8m0(
            n, d, hidden.device, return_bf16, sum_out
        )
        out_bf16 = return_bf16
    else:
        aligned_m, norm_out, out_bf16 = 1, torch.empty_like(h2d), True
        q_fp8 = q_s_raw = norm_out
    _hy4_add_rmsnorm_with_sum_kernel[(n,)](
        h2d,
        o2d,
        post_ln,
        post_norm,
        sum_out,
        norm_out,
        q_fp8,
        q_s_raw,
        eps,
        n,
        aligned_m,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=quant,
        OUT_BF16=out_bf16,
        WRITE_SUM=True,
        HAS_PRE_NORM=True,
        USE_GDC=False,
        num_warps=_num_warps_for_d(block_d),
    )
    if quant:
        return (
            sum_out.view(hidden.shape),
            norm_out.view(hidden.shape) if return_bf16 else None,
            q_fp8,
            q_s_raw.transpose(0, 1)[:n, :],
        )
    return sum_out.view(hidden.shape), norm_out.view(hidden.shape), None, None


def _resolve_pos_src(
    combo: Optional[torch.Tensor],
    bases_1d: Optional[torch.Tensor],
    batch: int,
    q_width: int,
    dev: torch.device,
) -> Optional[Tuple[torch.Tensor, int]]:
    if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
        if (
            not combo.is_cuda
            or combo.device != dev
            or combo.dtype not in (torch.int32, torch.int64)
            or not combo.is_contiguous()
        ):
            return None
        if combo.dim() == 1 and combo.numel() == 3 * batch * q_width:
            return combo, 2
        if combo.dim() == 1 and combo.numel() == batch * q_width:
            return combo, 1
        if combo.dim() == 2 and tuple(combo.shape) == (batch, q_width):
            return combo.view(-1), 1
        if combo.dim() == 3 and tuple(combo.shape) == (batch, q_width, 3):
            return combo.view(-1), 2
        return None
    if bases_1d is None:
        return None
    return bases_1d, 0


def dfly_cos_sin_from_inputs(
    combo: Optional[torch.Tensor],
    bases: torch.Tensor,
    batch: int,
    q_width: int,
    inv: torch.Tensor,
    plane_ids: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        not _cuda_triton_ok()
        or batch <= 0
        or q_width <= 0
        or not (
            inv.is_cuda
            and plane_ids.is_cuda
            and inv.is_contiguous()
            and plane_ids.is_contiguous()
        )
        or inv.dtype != torch.float32
        or inv.dim() != 1
        or plane_ids.device != inv.device
        or plane_ids.dtype != torch.int8
        or plane_ids.numel() != inv.numel()
    ):
        return None
    rope_dim = int(inv.numel()) * 2
    if rope_dim <= 0 or rope_dim > 512:
        return None
    dev = inv.device
    bases_1d = None
    if combo is None or not torch.is_tensor(combo) or combo.numel() == 0:
        if (
            not torch.is_tensor(bases)
            or not bases.is_cuda
            or bases.device != dev
            or bases.dtype not in (torch.int32, torch.int64)
        ):
            return None
        bases_1d = bases.reshape(-1)
        if bases_1d.shape[0] < batch or not bases_1d.is_contiguous():
            return None
    resolved = _resolve_pos_src(combo, bases_1d, batch, q_width, dev)
    if resolved is None:
        return None
    src, pos_mode = resolved
    cos = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    sin = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    _dfly_cos_sin_from_inputs_kernel[(batch * q_width,)](
        src,
        inv,
        plane_ids,
        cos,
        sin,
        q_width,
        R=rope_dim,
        BLOCK_R=_next_pow2(max(rope_dim // 2, 16)),
        POS_MODE=pos_mode,
        num_warps=2,
    )
    return cos, sin


def dfly_propose_preamble(
    *,
    ids_2d: torch.Tensor,
    embed: torch.Tensor,
    bases: torch.Tensor,
    table: torch.Tensor,
    pools,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    eps: float,
    combo: Optional[torch.Tensor],
    inv: torch.Tensor,
    plane_ids: torch.Tensor,
    shard_elems: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    validate: bool = True,
):
    if (
        not _cuda_triton_ok()
        or not (
            ids_2d.is_cuda
            and embed.is_cuda
            and bases.is_cuda
            and table.is_cuda
            and enorm.is_cuda
            and hnorm.is_cuda
            and inv.is_cuda
            and plane_ids.is_cuda
        )
        or ids_2d.dim() != 2
        or not ids_2d.is_contiguous()
        or ids_2d.dtype not in (torch.int32, torch.int64)
        or embed.dim() != 2
        or embed.dtype != torch.bfloat16
        or embed.stride(1) != 1
        or embed.shape[0] <= 0
        or bases.dtype not in (torch.int32, torch.int64)
        or table.dim() != 2
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or not pools
        or len(pools) > 8
        or shard_elems <= 0
        or not (
            enorm.dim() == 1
            and enorm.is_contiguous()
            and enorm.dtype in (torch.bfloat16, torch.float32)
        )
        or not (
            hnorm.dim() == 1
            and hnorm.is_contiguous()
            and hnorm.dtype in (torch.bfloat16, torch.float32)
        )
        or not (inv.dim() == 1 and inv.dtype == torch.float32 and inv.is_contiguous())
        or not (
            plane_ids.dim() == 1
            and plane_ids.dtype == torch.int8
            and plane_ids.is_contiguous()
            and plane_ids.numel() == inv.numel()
        )
    ):
        return None
    batch, q_width = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    dim = int(embed.shape[1])
    rope_dim = int(inv.numel()) * 2
    dev = embed.device
    bases_1d = bases.reshape(-1)
    if (
        batch <= 0
        or q_width <= 0
        or dim < 1
        or dim > 8192
        or len(pools) * shard_elems < dim
        or enorm.numel() != dim
        or hnorm.numel() != dim
        or rope_dim <= 0
        or rope_dim > 512
        or table.shape[0] < batch
        or table.shape[1] <= 0
        or bases_1d.shape[0] < batch
        or not bases_1d.is_contiguous()
        or not (
            ids_2d.device
            == bases_1d.device
            == table.device
            == enorm.device
            == hnorm.device
            == inv.device
            == plane_ids.device
            == dev
        )
    ):
        return None
    for p in pools:
        if not p.is_cuda or p.device != dev or p.dtype != torch.bfloat16:
            return None
    resolved = _resolve_pos_src(combo, bases_1d, batch, q_width, dev)
    if resolved is None:
        return None
    pos_src, pos_mode = resolved

    embeddings = torch.empty((batch, q_width, dim), dtype=torch.bfloat16, device=dev)
    combined = torch.empty((batch, 2 * dim), dtype=torch.bfloat16, device=dev)
    cos = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    sin = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    starts_out = torch.empty((batch,), dtype=torch.int64, device=dev)
    ends_out = torch.empty((batch,), dtype=torch.int64, device=dev)
    flags = torch.zeros(batch, dtype=torch.int32, device=dev) if validate else table
    p = _pad8_pools(pools)
    block_d = _next_pow2(dim)
    _dfly_propose_preamble_kernel[(batch, q_width + 1)](
        ids_2d.view(-1),
        embed,
        bases_1d,
        table,
        flags,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        enorm,
        hnorm,
        pos_src,
        inv,
        plane_ids,
        embeddings.view(batch * q_width, dim),
        combined,
        cos,
        sin,
        starts_out,
        ends_out,
        q_width,
        int(embed.stride(0)),
        int(embed.shape[0]),
        int(table.shape[1]),
        n_blocks,
        eps,
        DIM=dim,
        SHARD=shard_elems,
        SEQ=seq,
        ROW=row_stride,
        N_LAYERS=len(pools),
        R=rope_dim,
        POS_MODE=pos_mode,
        VALIDATE=validate,
        BLOCK_D=block_d,
        BLOCK_R=_next_pow2(max(rope_dim // 2, 16)),
        num_warps=_num_warps_for_d(block_d),
    )
    if validate and bool(flags.any()):
        raise RuntimeError(
            f"HY4_PAGED_BLOCK_ID: tag=dfly_anchor: invalid block id in "
            f"anchor shard read (pool [0, {n_blocks}))"
        )
    return embeddings, combined, (cos, sin), starts_out, ends_out


# ---------------------------------------------------------------------------
# Target -> Draft Top-K Indexer Snapshot Bus & Device Ring Buffer (zero host sync)
# ---------------------------------------------------------------------------

_TOPK_RING_CAP = 8192
_TOPK_BUS_MAX_VERIFY_S = 16
_TARGET_TOPK_BUSES: Dict[int, "_TargetTopkBus"] = {}


if _HAS_TRITON:

    @triton.jit
    def _build_inv_page_base_kernel(
        table_ptr,  # int32 [B, TABLE_WIDTH]
        ends_ptr,  # int64 [B]
        inv_page_ptr,  # int32 [B, INV_STRIDE]
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        INV_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Map ``inv_page[b, bid] = page * SEQ`` for all live pages ``page * SEQ < ends[b]``."""
        b = tl.program_id(0).to(tl.int64)
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        page0 = tl.program_id(1).to(tl.int64) * BLOCK
        offs = page0 + tl.arange(0, BLOCK)
        page_base = offs * SEQ
        ok = (offs < TABLE_WIDTH) & (page_base < end)
        bid = tl.load(table_ptr + b * TABLE_WIDTH + offs, mask=ok, other=-1).to(
            tl.int64
        )
        valid = ok & (bid >= 0) & (bid < N_BLOCKS)
        tl.store(
            inv_page_ptr + b * INV_STRIDE + bid,
            page_base.to(tl.int32),
            mask=valid,
        )

    @triton.jit
    def _translate_target_topk_kernel(
        src_ptr,  # int32 [ROW_STRIDE_IN, W_IN]
        src_len_ptr,  # int32 [ROW_STRIDE_IN] (unused if not HAS_LEN)
        inv_page_ptr,  # int32 [B, INV_STRIDE] (unused if not IS_PHYS)
        ends_ptr,  # int64 [B]
        out_topk_ptr,  # int32 [PEND_B, PEND_S, TOPK]
        out_mode_ptr,  # int8 [PEND_B, PEND_S]
        W_IN,
        ROW_S,
        ROW_OFFSET,
        STRIDE_SLOTS,
        N_BLOCKS,
        PEND_S,
        SEQ: tl.constexpr,
        INV_STRIDE: tl.constexpr,
        TOPK: tl.constexpr,
        IS_PHYS: tl.constexpr,
        HAS_LEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Translate Target top-k indices (physical hy_kv slots or logical positions)
        into normalized logical positions ``[0, ends[b])`` padded with ``-1``."""
        b = tl.program_id(0).to(tl.int64)
        q = tl.program_id(1).to(tl.int64)
        src_row = b * ROW_S + ROW_OFFSET + q
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        row_len = (
            tl.load(src_len_ptr + src_row).to(tl.int64)
            if HAS_LEN
            else tl.full((), 0, dtype=tl.int64) + W_IN
        )
        valid_limit = tl.minimum(tl.full((), 0, dtype=tl.int64) + W_IN, row_len)
        dst_base = out_topk_ptr + (b * PEND_S + q) * TOPK
        for k0 in range(0, TOPK, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            k_mask = offs < TOPK
            in_mask = k_mask & (offs < valid_limit)
            raw = tl.load(src_ptr + src_row * W_IN + offs, mask=in_mask, other=-1).to(
                tl.int64
            )
            if IS_PHYS:
                raw_nonneg = in_mask & (raw >= 0)
                bid = raw // STRIDE_SLOTS
                in_page = raw - bid * STRIDE_SLOTS
                bid_ok = raw_nonneg & (bid >= 0) & (bid < N_BLOCKS) & (in_page < SEQ)
                safe_bid = tl.where(bid_ok, bid, 0)
                page_base = tl.load(
                    inv_page_ptr + b * INV_STRIDE + safe_bid, mask=bid_ok, other=-1
                ).to(tl.int64)
                pos = page_base + in_page
                ok = bid_ok & (page_base >= 0) & (pos < end)
                val = tl.where(ok, pos, -1).to(tl.int32)
            else:
                ok = in_mask & (raw >= 0) & (raw < end)
                val = tl.where(ok, raw, -1).to(tl.int32)
            tl.store(dst_base + offs, val, mask=k_mask)
        tl.store(out_mode_ptr + b * PEND_S + q, tl.cast(1, tl.int8))

    @triton.jit
    def _commit_target_topk_ring_kernel(
        starts_ptr,  # int64/int32 [B]
        idx_table_ptr,  # int32 [B, TABLE_WIDTH]
        pending_valid_ptr,  # int32 [1]
        pending_q_len_ptr,  # int32 [1]
        pending_starts_ptr,  # int64 [PEND_B]
        pending_mode_ptr,  # int8 [P, PEND_B, PEND_S]
        pending_topk_ptr,  # int32 [P, PEND_B, PEND_S, TOPK]
        ring_cursor_ptr,  # int32 [1]
        slot_to_entry_ptr,  # int32 [MAX_SLOTS]
        entry_stamp_ptr,  # int64 [RING_CAP]
        entry_valid_ptr,  # int8 [RING_CAP]
        entry_mode_ptr,  # int8 [RING_CAP, P]
        ring_data_ptr,  # int32 [RING_CAP, P, TOPK]
        TABLE_WIDTH,
        N_BLOCKS,
        MAX_SLOTS,
        PEND_B,
        PEND_S,
        PEND_BS_STRIDE,
        HAS_PENDING: tl.constexpr,
        WIDTH: tl.constexpr,
        SEQ: tl.constexpr,
        P: tl.constexpr,
        TOPK: tl.constexpr,
        RING_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Commit Target's pending top-k planes into the persistent device ring keyed
        by Draft's ``dfly_anchor`` physical slot (or invalidate if no Target pending).
        """
        row_id = tl.program_id(0).to(tl.int64)
        b = row_id // WIDTH
        w = row_id - b * WIDTH
        pos = tl.load(starts_ptr + b).to(tl.int64) + w
        if pos < 0:
            return
        page = (pos // SEQ).to(tl.int32)
        in_page = pos - (pos // SEQ) * SEQ
        if page >= TABLE_WIDTH:
            return
        bid = tl.load(idx_table_ptr + b * TABLE_WIDTH + page).to(tl.int64)
        if (bid < 0) | (bid >= N_BLOCKS):
            return
        anchor_phys = bid * SEQ + in_page
        if (anchor_phys < 0) | (anchor_phys >= MAX_SLOTS):
            return

        if not HAS_PENDING:
            tl.store(slot_to_entry_ptr + anchor_phys, -1)
            return

        p_valid = tl.load(pending_valid_ptr)
        if (p_valid == 0) | (b >= PEND_B):
            tl.store(slot_to_entry_ptr + anchor_phys, -1)
            return

        p_q_len = tl.load(pending_q_len_ptr).to(tl.int64)
        p_start = tl.load(pending_starts_ptr + b).to(tl.int64)
        q = pos - p_start
        if (q < 0) | (q >= p_q_len) | (q >= PEND_S):
            tl.store(slot_to_entry_ptr + anchor_phys, -1)
            return

        cur_cursor = tl.load(ring_cursor_ptr).to(tl.int64)
        e = ((cur_cursor + row_id) & RING_MASK).to(tl.int32)
        e64 = e.to(tl.int64)
        p_bs_stride = tl.full((), 0, dtype=tl.int64) + PEND_BS_STRIDE
        bq_off = b * PEND_S + q
        for p in tl.static_range(P):
            m = tl.load(pending_mode_ptr + p * p_bs_stride + bq_off)
            tl.store(entry_mode_ptr + e64 * P + p, m)
            if m == 1:
                src_p = pending_topk_ptr + (p * p_bs_stride + bq_off) * TOPK
                dst_p = ring_data_ptr + (e64 * P + p) * TOPK
                for k0 in range(0, TOPK, BLOCK):
                    offs = k0 + tl.arange(0, BLOCK)
                    mask = offs < TOPK
                    val = tl.load(src_p + offs, mask=mask, other=-1)
                    tl.store(dst_p + offs, val, mask=mask)
        stamp = (anchor_phys << 32) | (pos & 0xFFFFFFFF)
        tl.store(entry_stamp_ptr + e64, stamp)
        tl.store(entry_valid_ptr + e64, tl.cast(1, tl.int8))
        tl.store(slot_to_entry_ptr + anchor_phys, e)

    @triton.jit
    def _lookup_dfly_history_snapshots_kernel(
        bases_ptr,  # int64 [B]
        idx_table_ptr,  # int32 [B, TABLE_WIDTH]
        slot_to_entry_ptr,  # int32 [MAX_SLOTS]
        entry_stamp_ptr,  # int64 [RING_CAP]
        entry_valid_ptr,  # int8 [RING_CAP]
        entry_mode_ptr,  # int8 [RING_CAP, P]
        ring_data_ptr,  # int32 [RING_CAP, P, TOPK]
        out_ptr,  # int32 [P, B, TOPK]
        B,
        TABLE_WIDTH,
        N_BLOCKS,
        MAX_SLOTS,
        SEQ: tl.constexpr,
        P: tl.constexpr,
        TOPK: tl.constexpr,
        RING_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fetch committed Target top-k snapshots ``[P, B, TOPK]`` keyed by ``bases[b] - 1``.
        Writes ``-2`` (dense shortcut) when ``anchor_pos <= 0`` or Target used dense,
        or ``-3`` (ring miss fallback to recent-K) when no valid snapshot exists."""
        b = tl.program_id(0).to(tl.int64)
        p = tl.program_id(1).to(tl.int64)
        base = tl.load(bases_ptr + b).to(tl.int64)
        anchor_pos = base - 1
        dst_base = out_ptr + (p * B + b) * TOPK

        hit = tl.full((), False, dtype=tl.int1)
        e64 = tl.full((), 0, dtype=tl.int64)
        m = tl.cast(0, tl.int8)
        if anchor_pos > 0:
            page = (anchor_pos // SEQ).to(tl.int32)
            in_page = anchor_pos - (anchor_pos // SEQ) * SEQ
            if page < TABLE_WIDTH:
                bid = tl.load(idx_table_ptr + b * TABLE_WIDTH + page).to(tl.int64)
                if (bid >= 0) & (bid < N_BLOCKS):
                    anchor_phys = bid * SEQ + in_page
                    if (anchor_phys >= 0) & (anchor_phys < MAX_SLOTS):
                        e = tl.load(slot_to_entry_ptr + anchor_phys)
                        if (e >= 0) & (e < RING_CAP):
                            e64 = e.to(tl.int64)
                            ev = tl.load(entry_valid_ptr + e64)
                            if ev != 0:
                                expected = (anchor_phys << 32) | (
                                    anchor_pos & 0xFFFFFFFF
                                )
                                actual = tl.load(entry_stamp_ptr + e64)
                                if actual == expected:
                                    m = tl.load(entry_mode_ptr + e64 * P + p)
                                    if (m == 1) | (m == 2):
                                        hit = tl.full((), True, dtype=tl.int1)

        if hit & (m == 1):
            src_base = ring_data_ptr + (e64 * P + p) * TOPK
            for k0 in range(0, TOPK, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                mask = offs < TOPK
                val = tl.load(src_base + offs, mask=mask, other=-1)
                tl.store(dst_base + offs, val, mask=mask)
        else:
            sentinel = tl.where((anchor_pos <= 0) | (hit & (m == 2)), -2, -3)
            for k0 in range(0, TOPK, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                mask = offs < TOPK
                val = tl.where(offs == 0, sentinel, -1).to(tl.int32)
                tl.store(dst_base + offs, val, mask=mask)


@dataclass
class _TargetTopkBus:
    device: torch.device
    producers: Tuple[int, ...]
    producer_to_plane: Dict[int, int]
    topk: int
    active: bool
    max_b: int
    max_s: int
    max_n_blocks: int
    pending_valid_dev: torch.Tensor
    pending_q_len_dev: torch.Tensor
    pending_starts: torch.Tensor
    pending_ends: torch.Tensor
    pending_mode: torch.Tensor
    pending_topk: torch.Tensor
    inv_page_base: torch.Tensor
    inv_built: bool = False
    frozen: bool = False


@dataclass
class DflyTopkRing:
    device: torch.device
    producers: Tuple[int, ...]
    topk: int
    ring_cap: int
    max_slots: int
    slot_to_entry: torch.Tensor
    entry_stamp: torch.Tensor
    entry_valid: torch.Tensor
    entry_mode: torch.Tensor
    ring_data: torch.Tensor
    cursor: torch.Tensor
    frozen: bool = False


def _alloc_bus_tensors(
    bus: _TargetTopkBus, max_b: int, max_s: int, max_n_blocks: int
) -> None:
    p = max(len(bus.producers), 1)
    dev = bus.device
    bus.max_b = int(max_b)
    bus.max_s = int(max_s)
    bus.max_n_blocks = int(max_n_blocks)
    bus.pending_starts = torch.zeros((bus.max_b,), dtype=torch.int64, device=dev)
    bus.pending_ends = torch.zeros((bus.max_b,), dtype=torch.int64, device=dev)
    bus.pending_mode = torch.zeros(
        (p, bus.max_b, bus.max_s), dtype=torch.int8, device=dev
    )
    bus.pending_topk = torch.full(
        (p, bus.max_b, bus.max_s, bus.topk), -1, dtype=torch.int32, device=dev
    )
    bus.inv_page_base = torch.full(
        (bus.max_b, bus.max_n_blocks), -1, dtype=torch.int32, device=dev
    )


def register_target_topk_producers(
    device,
    producers: Sequence[int],
    topk: int,
    *,
    active: bool = True,
    max_batch: int = 64,
    max_q_len: int = _TOPK_BUS_MAX_VERIFY_S,
    max_n_blocks: int = 16384,
) -> Optional[_TargetTopkBus]:
    """Register Target producer layers -> Draft top-k bus on a CUDA device."""
    if not _HAS_TRITON or torch.version.hip is not None:
        return None
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    prod_t = tuple(int(x) for x in producers)
    topk_i = max(int(topk), 1)
    max_b = max(int(max_batch), 1)
    max_s = max(int(max_q_len), 1)
    max_nb = max(int(max_n_blocks), 1)
    idx = int(dev.index or 0)
    bus = _TARGET_TOPK_BUSES[idx] if idx in _TARGET_TOPK_BUSES else None
    if (
        bus is not None
        and bus.frozen
        and bus.producers == prod_t
        and bus.topk == topk_i
    ):
        if bus.max_b < max_b or bus.max_s < max_s or bus.max_n_blocks < max_nb:
            logging.warning(
                "[hy4_dfly] preserving frozen TargetTopkBus on %s instead of reallocating "
                "(requested producers=%s topk=%d max_b=%d max_s=%d max_nb=%d; "
                "frozen producers=%s topk=%d max_b=%d max_s=%d max_nb=%d)",
                dev,
                prod_t,
                topk_i,
                max_b,
                max_s,
                max_nb,
                bus.producers,
                bus.topk,
                bus.max_b,
                bus.max_s,
                bus.max_n_blocks,
            )
        bus.active = bool(active)
        if not torch.cuda.is_current_stream_capturing():
            bus.pending_valid_dev.zero_()
        return bus
    if (
        bus is not None
        and bus.producers == prod_t
        and bus.topk == topk_i
        and bus.max_b >= max_b
        and bus.max_s >= max_s
        and bus.max_n_blocks >= max_nb
    ):
        bus.active = bool(active)
        bus.pending_valid_dev.zero_()
        return bus
    bus = _TargetTopkBus(
        device=dev,
        producers=prod_t,
        producer_to_plane={lid: i for i, lid in enumerate(prod_t)},
        topk=topk_i,
        active=bool(active),
        max_b=max_b,
        max_s=max_s,
        max_n_blocks=max_nb,
        pending_valid_dev=torch.zeros((1,), dtype=torch.int32, device=dev),
        pending_q_len_dev=torch.zeros((1,), dtype=torch.int32, device=dev),
        pending_starts=torch.empty(0, dtype=torch.int64, device=dev),
        pending_ends=torch.empty(0, dtype=torch.int64, device=dev),
        pending_mode=torch.empty(0, dtype=torch.int8, device=dev),
        pending_topk=torch.empty(0, dtype=torch.int32, device=dev),
        inv_page_base=torch.empty(0, dtype=torch.int32, device=dev),
    )
    _alloc_bus_tensors(bus, max_b, max_s, max_nb)
    _TARGET_TOPK_BUSES[idx] = bus
    return bus


def get_registered_target_topk_bus(device) -> Optional[_TargetTopkBus]:
    """Return the device's registered Target->Draft top-k bus if present."""
    if not _HAS_TRITON or torch.version.hip is not None:
        return None
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    idx = int(dev.index or 0)
    return _TARGET_TOPK_BUSES[idx] if idx in _TARGET_TOPK_BUSES else None


def clear_pending_target_topk(device) -> None:
    """Clear the device bus's pending flag without host sync."""
    bus = get_registered_target_topk_bus(device)
    if bus is not None:
        bus.pending_valid_dev.zero_()


def _ensure_bus_capacity(
    bus: _TargetTopkBus, batch: int, capture_s: int, n_blocks: int
) -> bool:
    if batch <= bus.max_b and capture_s <= bus.max_s and n_blocks <= bus.max_n_blocks:
        return True
    if bus.frozen or torch.cuda.is_current_stream_capturing():
        return False
    _alloc_bus_tensors(
        bus,
        max(bus.max_b, batch),
        max(bus.max_s, capture_s),
        max(bus.max_n_blocks, n_blocks),
    )
    return True


def begin_target_topk_step(
    bus: _TargetTopkBus,
    batch: int,
    q_len: int,
    ends: torch.Tensor,
    write_starts: torch.Tensor,
) -> Optional[Tuple[int, int, int]]:
    """Prepare the Target bus for capturing producer top-k snapshots in one step.

    Returns ``(batch, capture_s, row_select)`` or ``None`` if this forward should
    not publish (e.g. batched ``B > 1`` long prefill ``S > max_s``).
    """
    bus.pending_valid_dev.zero_()
    bus.inv_built = False
    if batch <= 0 or q_len <= 0 or not bus.producers:
        return None
    if q_len <= bus.max_s:
        capture_s = q_len
        row_select = -1
    elif batch == 1:
        capture_s = 1
        row_select = q_len - 1
    else:
        return None
    if not _ensure_bus_capacity(bus, batch, capture_s, bus.max_n_blocks):
        return None
    if torch.cuda.is_current_stream_capturing():
        bus.frozen = True
    starts_1d = write_starts.reshape(-1)[:batch].to(
        device=bus.device, dtype=torch.int64
    )
    ends_1d = ends.reshape(-1)[:batch].to(device=bus.device, dtype=torch.int64)
    if row_select >= 0:
        bus.pending_starts[:1].copy_(starts_1d + row_select)
    else:
        bus.pending_starts[:batch].copy_(starts_1d)
    bus.pending_ends[:batch].copy_(ends_1d)
    bus.pending_q_len_dev.fill_(capture_s)
    bus.pending_mode[:, :batch, :capture_s].zero_()
    return (batch, capture_s, row_select)


def record_target_topk_layer(
    bus: _TargetTopkBus,
    layer_id: int,
    record: Optional[tuple],
    batch: int,
    q_len: int,
    capture_s: int,
    row_select: int,
    *,
    table: Optional[torch.Tensor] = None,
    seq: int = 0,
    stride_slots: int = 0,
    n_blocks: int = 0,
) -> None:
    """Record one Target producer layer into ``bus`` right after its attention."""
    lid = int(layer_id)
    plane = bus.producer_to_plane[lid] if lid in bus.producer_to_plane else None
    if plane is None or record is None:
        return
    kind = record[0]
    if kind == "dense":
        if torch.cuda.is_current_stream_capturing():
            bus.frozen = True
        bus.pending_mode[plane, :batch, :capture_s].fill_(2)
        return
    idx_out = record[1]
    len_out = record[2] if len(record) > 2 else None
    if idx_out is None or not idx_out.is_cuda:
        return
    is_phys = kind == "phys"
    if is_phys:
        if table is None or seq <= 0 or stride_slots < seq or n_blocks <= 0:
            return
        if not _ensure_bus_capacity(bus, batch, capture_s, n_blocks):
            return
        if torch.cuda.is_current_stream_capturing():
            bus.frozen = True
        if not bus.inv_built:
            tbl_c = (
                table
                if table.dtype == torch.int32 and table.is_contiguous()
                else table.to(device=bus.device, dtype=torch.int32).contiguous()
            )
            bus.inv_page_base[:batch, :n_blocks].fill_(-1)
            t_width = int(tbl_c.shape[1])
            _build_inv_page_base_kernel[(batch, max(1, triton.cdiv(t_width, 256)))](
                tbl_c,
                bus.pending_ends,
                bus.inv_page_base,
                t_width,
                int(n_blocks),
                SEQ=int(seq),
                INV_STRIDE=bus.max_n_blocks,
                BLOCK=256,
                num_warps=4,
            )
            bus.inv_built = True

    if torch.cuda.is_current_stream_capturing():
        bus.frozen = True
    w_in = int(idx_out.shape[-1])
    if w_in <= 0 or idx_out.numel() != batch * q_len * w_in:
        return
    src_2d = idx_out.reshape(batch * q_len, w_in)
    if src_2d.dtype != torch.int32 or not src_2d.is_contiguous():
        src_2d = src_2d.to(device=bus.device, dtype=torch.int32).contiguous()
    has_len = (
        len_out is not None and len_out.is_cuda and len_out.numel() == batch * q_len
    )
    if has_len:
        len_1d = len_out.reshape(batch * q_len)
        if len_1d.dtype != torch.int32 or not len_1d.is_contiguous():
            len_1d = len_1d.to(device=bus.device, dtype=torch.int32).contiguous()
    else:
        len_1d = bus.pending_q_len_dev
    row_off = max(row_select, 0)
    _translate_target_topk_kernel[(batch, capture_s)](
        src_2d,
        len_1d,
        bus.inv_page_base,
        bus.pending_ends,
        bus.pending_topk[plane],
        bus.pending_mode[plane],
        w_in,
        q_len,
        row_off,
        max(int(stride_slots), 1),
        max(int(n_blocks), 1),
        bus.max_s,
        SEQ=max(int(seq), 1),
        INV_STRIDE=bus.max_n_blocks,
        TOPK=bus.topk,
        IS_PHYS=is_phys,
        HAS_LEN=has_len,
        BLOCK=512,
        num_warps=4,
    )


def finish_target_topk_step(bus: _TargetTopkBus) -> None:
    """Publish Target's pending top-k planes on device without host sync."""
    if torch.cuda.is_current_stream_capturing():
        bus.frozen = True
    bus.pending_valid_dev.fill_(1)


def create_dfly_topk_ring(
    device,
    producers: Sequence[int],
    topk: int,
    *,
    max_slots: int = 131072,
    ring_cap: int = _TOPK_RING_CAP,
) -> Optional[DflyTopkRing]:
    """Allocate persistent Draft ring buffers keyed by ``dfly_anchor`` slots."""
    if not _HAS_TRITON or torch.version.hip is not None:
        return None
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    prod_t = tuple(int(x) for x in producers)
    p = max(len(prod_t), 1)
    topk_i = max(int(topk), 1)
    cap = _next_pow2(max(int(ring_cap), 16))
    slots = max(int(max_slots), 1)
    return DflyTopkRing(
        device=dev,
        producers=prod_t,
        topk=topk_i,
        ring_cap=cap,
        max_slots=slots,
        slot_to_entry=torch.full((slots,), -1, dtype=torch.int32, device=dev),
        entry_stamp=torch.full((cap,), -1, dtype=torch.int64, device=dev),
        entry_valid=torch.zeros((cap,), dtype=torch.int8, device=dev),
        entry_mode=torch.zeros((cap, p), dtype=torch.int8, device=dev),
        ring_data=torch.full((cap, p, topk_i), -1, dtype=torch.int32, device=dev),
        cursor=torch.zeros((1,), dtype=torch.int32, device=dev),
    )


def _ensure_ring_slots(ring: DflyTopkRing, seq: int, n_blocks: int) -> bool:
    need = int(seq) * int(n_blocks)
    if need <= ring.max_slots:
        return True
    if ring.frozen or torch.cuda.is_current_stream_capturing():
        return False
    ring.max_slots = need
    ring.slot_to_entry = torch.full((need,), -1, dtype=torch.int32, device=ring.device)
    ring.entry_valid.zero_()
    return True


def commit_target_topk_to_ring(
    ring: DflyTopkRing,
    device,
    starts_t: torch.Tensor,
    width: int,
    idx_table: torch.Tensor,
    idx_seq: int,
    idx_n_blocks: int,
    *,
    clear_pending: bool = True,
) -> None:
    """Commit Target's pending top-k snapshots into ``ring`` (or invalidate slots)."""
    if width <= 0 or idx_seq <= 0 or idx_n_blocks <= 0:
        return
    starts_1d = starts_t.reshape(-1)
    batch = int(starts_1d.shape[0])
    if batch <= 0:
        return
    if not _ensure_ring_slots(ring, idx_seq, idx_n_blocks):
        if clear_pending:
            clear_pending_target_topk(device)
        return
    if (
        starts_1d.dtype not in (torch.int32, torch.int64)
        or not starts_1d.is_contiguous()
    ):
        starts_1d = starts_1d.to(device=ring.device, dtype=torch.int64).contiguous()
    tbl_c = (
        idx_table
        if idx_table.dtype == torch.int32 and idx_table.is_contiguous()
        else idx_table.to(device=ring.device, dtype=torch.int32).contiguous()
    )
    bus = get_registered_target_topk_bus(device)
    has_pending = (
        bus is not None
        and bus.producers == ring.producers
        and bus.topk == ring.topk
        and len(ring.producers) > 0
    )
    if has_pending:
        p_valid = bus.pending_valid_dev
        p_qlen = bus.pending_q_len_dev
        p_starts = bus.pending_starts
        p_mode = bus.pending_mode
        p_topk = bus.pending_topk
        pend_b = bus.max_b
        pend_s = bus.max_s
    else:
        p_valid = ring.cursor
        p_qlen = ring.cursor
        p_starts = ring.entry_stamp
        p_mode = ring.entry_valid
        p_topk = ring.cursor
        pend_b = 0
        pend_s = 1
    if torch.cuda.is_current_stream_capturing():
        ring.frozen = True
        if has_pending and bus is not None:
            bus.frozen = True
    p_cnt = max(len(ring.producers), 1)
    n_rows = batch * int(width)
    _commit_target_topk_ring_kernel[(n_rows,)](
        starts_1d,
        tbl_c,
        p_valid,
        p_qlen,
        p_starts,
        p_mode,
        p_topk,
        ring.cursor,
        ring.slot_to_entry,
        ring.entry_stamp,
        ring.entry_valid,
        ring.entry_mode,
        ring.ring_data,
        int(tbl_c.shape[1]),
        int(idx_n_blocks),
        ring.max_slots,
        pend_b,
        pend_s,
        pend_b * pend_s,
        HAS_PENDING=has_pending,
        WIDTH=int(width),
        SEQ=int(idx_seq),
        P=p_cnt,
        TOPK=ring.topk,
        RING_MASK=ring.ring_cap - 1,
        BLOCK=512,
        num_warps=4,
    )
    ring.cursor.add_(n_rows)
    if clear_pending and bus is not None:
        bus.pending_valid_dev.zero_()


def lookup_dfly_history_snapshots(
    ring: DflyTopkRing,
    device,
    bases: torch.Tensor,
    idx_table: torch.Tensor,
    idx_seq: int,
    idx_n_blocks: int,
) -> Optional[torch.Tensor]:
    """Lookup ``[P, B, topk]`` history snapshots on device for ``bases``."""
    del device
    if not ring.producers:
        return None
    bases_1d = bases.reshape(-1)
    batch = int(bases_1d.shape[0])
    if batch <= 0 or idx_seq <= 0 or idx_n_blocks <= 0:
        return None
    if not _ensure_ring_slots(ring, idx_seq, idx_n_blocks):
        return None
    if torch.cuda.is_current_stream_capturing():
        ring.frozen = True
    if bases_1d.dtype not in (torch.int32, torch.int64) or not bases_1d.is_contiguous():
        bases_1d = bases_1d.to(device=ring.device, dtype=torch.int64).contiguous()
    tbl_c = (
        idx_table
        if idx_table.dtype == torch.int32 and idx_table.is_contiguous()
        else idx_table.to(device=ring.device, dtype=torch.int32).contiguous()
    )
    p_cnt = len(ring.producers)
    out = torch.empty((p_cnt, batch, ring.topk), dtype=torch.int32, device=ring.device)
    _lookup_dfly_history_snapshots_kernel[(batch, p_cnt)](
        bases_1d,
        tbl_c,
        ring.slot_to_entry,
        ring.entry_stamp,
        ring.entry_valid,
        ring.entry_mode,
        ring.ring_data,
        out,
        batch,
        int(tbl_c.shape[1]),
        int(idx_n_blocks),
        ring.max_slots,
        SEQ=int(idx_seq),
        P=p_cnt,
        TOPK=ring.topk,
        RING_CAP=ring.ring_cap,
        BLOCK=512,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Target -> Draft ``hy_kv`` bus
#
# DFLY draft layer ``i`` is trained to attend the Target layer
# ``dfly_target_kv_layers[i]`` KV rows.  The draft owns an independent
# ``hy_kv`` pool, so the Target publishes its per-step block table here and the
# draft commit copies the freshly written Target rows into its own pool
# (bit-exact byte copy, graph-safe: fixed staging buffers, no host sync).
# ---------------------------------------------------------------------------


@dataclass
class TargetHyKvPool:
    """One layer's flat uint8 ``hy_kv`` pool and its paging geometry."""

    flat: torch.Tensor
    seq: int
    row_bytes: int
    entry_bytes: int
    n_blocks: int


@dataclass
class _TargetHyKvBus:
    device: torch.device
    target_layers: Tuple[int, ...]
    active: bool
    max_b: int
    max_table_w: int
    pending_table: torch.Tensor
    pending_valid_dev: torch.Tensor
    owner: object = None
    pools: Tuple[TargetHyKvPool, ...] = ()
    resolved: bool = False
    eager_pending: bool = False
    graph_published: bool = False


_TARGET_HY_KV_BUSES: Dict[int, _TargetHyKvBus] = {}


def _hy_kv_bus_key(dev: torch.device) -> int:
    return int(dev.index or 0) if dev.type == "cuda" else -1


@torch.inference_mode()
def register_target_hy_kv_layers(
    device,
    target_layers: Sequence[int],
    *,
    active: bool = True,
    max_batch: int = 64,
    max_table_w: int = 16384,
) -> _TargetHyKvBus:
    """Register the Target layers whose ``hy_kv`` rows the draft reuses.

    An existing bus with the same layers is kept as is: Target CUDA graphs may
    already hold pointers into its staging buffers.
    """
    dev = _normalize_device(device)
    layers = tuple(int(x) for x in target_layers)
    key = _hy_kv_bus_key(dev)
    bus = _TARGET_HY_KV_BUSES[key] if key in _TARGET_HY_KV_BUSES else None
    if bus is not None and bus.target_layers == layers:
        bus.active = bool(active)
        return bus
    max_b = max(int(max_batch), 1)
    max_w = max(int(max_table_w), 1)
    bus = _TargetHyKvBus(
        device=dev,
        target_layers=layers,
        active=bool(active),
        max_b=max_b,
        max_table_w=max_w,
        pending_table=torch.zeros((max_b, max_w), dtype=torch.int32, device=dev),
        pending_valid_dev=torch.zeros((1,), dtype=torch.int32, device=dev),
    )
    _TARGET_HY_KV_BUSES[key] = bus
    return bus


def get_target_hy_kv_bus(device) -> Optional[_TargetHyKvBus]:
    key = _hy_kv_bus_key(_normalize_device(device))
    return _TARGET_HY_KV_BUSES[key] if key in _TARGET_HY_KV_BUSES else None


@torch.inference_mode()
def clear_pending_target_hy_kv(device) -> None:
    bus = get_target_hy_kv_bus(device)
    if bus is not None:
        bus.pending_valid_dev.zero_()
        bus.eager_pending = False


@torch.inference_mode()
def publish_target_hy_kv_step(
    device, kv_owner, table: torch.Tensor, graph_mode: bool, resolve_pools
) -> None:
    """Record the Target step's ``hy_kv`` block table for the draft commit."""
    bus = get_target_hy_kv_bus(device)
    if bus is None or not bus.active:
        return
    if bus.owner is not kv_owner:
        pools = resolve_pools(bus.target_layers)
        bus.pools = tuple(pools) if pools is not None else ()
        bus.resolved = pools is not None
        bus.owner = kv_owner
        bus.graph_published = False
        bus.eager_pending = False
        bus.pending_valid_dev.zero_()
        if not bus.resolved:
            logging.warning(
                "[hy4_dfly] Target hy_kv layers %s unavailable; draft keeps "
                "computing its own hy_kv",
                bus.target_layers,
            )
    if not bus.resolved:
        return
    rows, width = int(table.shape[0]), int(table.shape[1])
    if rows > bus.max_b or width > bus.max_table_w:
        logging.warning(
            "[hy4_dfly] Target hy_kv table %dx%d exceeds bus %dx%d; draft commit "
            "will not receive Target KV for this step",
            rows,
            width,
            bus.max_b,
            bus.max_table_w,
        )
        bus.eager_pending = False
        bus.pending_valid_dev.zero_()
        return
    bus.pending_table[:rows, :width].copy_(table)
    bus.pending_valid_dev.fill_(1)
    if graph_mode:
        # Replays publish through the device flag; Python only sees capture.
        bus.graph_published = True
    else:
        bus.eager_pending = True


if _HAS_TRITON:

    @triton.jit
    def _copy_hy_kv_rows_kernel(
        Src,
        Dst,
        SrcTbl,
        DstTbl,
        Starts,
        Valid,
        WIDTH,
        SRC_SEQ,
        DST_SEQ,
        SRC_ROW_BYTES,
        DST_ROW_BYTES,
        ENTRY_BYTES,
        SRC_TBL_STRIDE,
        DST_TBL_STRIDE,
        SRC_COLS,
        DST_COLS,
        SRC_BLOCKS,
        DST_BLOCKS,
        SRC_ROW_OFFSET,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if tl.load(Valid) != 0:
            b = row // WIDTH
            pos = tl.load(Starts + b).to(tl.int64) + row % WIDTH
            sb = pos // SRC_SEQ
            db = pos // DST_SEQ
            if (sb < SRC_COLS) & (db < DST_COLS):
                sp = tl.load(SrcTbl + (b + SRC_ROW_OFFSET) * SRC_TBL_STRIDE + sb).to(
                    tl.int64
                )
                dp = tl.load(DstTbl + b * DST_TBL_STRIDE + db).to(tl.int64)
                if (sp >= 0) & (sp < SRC_BLOCKS) & (dp >= 0) & (dp < DST_BLOCKS):
                    src_off = sp * SRC_ROW_BYTES + (pos % SRC_SEQ) * ENTRY_BYTES
                    dst_off = dp * DST_ROW_BYTES + (pos % DST_SEQ) * ENTRY_BYTES
                    for c in range(0, ENTRY_BYTES, BLOCK):
                        idx = c + tl.arange(0, BLOCK)
                        m = idx < ENTRY_BYTES
                        v = tl.load(Src + src_off + idx, mask=m)
                        tl.store(Dst + dst_off + idx, v, mask=m)


def _copy_hy_kv_rows_torch(
    bus: _TargetHyKvBus,
    src: TargetHyKvPool,
    dst: TargetHyKvPool,
    dst_table: torch.Tensor,
    starts: torch.Tensor,
    width: int,
    src_row_offset: int,
) -> None:
    if int(bus.pending_valid_dev.item()) == 0:
        return
    eb = src.entry_bytes
    for b in range(int(dst_table.shape[0])):
        start = int(starts[b])
        for off in range(width):
            pos = start + off
            sb, db = pos // src.seq, pos // dst.seq
            if sb >= bus.max_table_w or db >= int(dst_table.shape[1]):
                continue
            sp = int(bus.pending_table[b + src_row_offset, sb])
            dp = int(dst_table[b, db])
            if not (0 <= sp < src.n_blocks and 0 <= dp < dst.n_blocks):
                continue
            so = sp * src.row_bytes + (pos % src.seq) * eb
            do = dp * dst.row_bytes + (pos % dst.seq) * eb
            dst.flat[do : do + eb].copy_(src.flat[so : so + eb])


@torch.inference_mode()
def copy_target_hy_kv_to_draft(
    device,
    dst_pools: Sequence[TargetHyKvPool],
    dst_table: torch.Tensor,
    starts: torch.Tensor,
    width: int,
    *,
    graph_mode: bool,
    src_row_offset: int = 0,
    clear_pending: bool = True,
) -> bool:
    """Copy the Target rows written this step into the draft's own ``hy_kv``.

    Returns ``False`` when the Target did not publish (caller must then compute
    the draft KV itself).
    """
    bus = get_target_hy_kv_bus(device)
    if bus is None or not bus.active or not bus.resolved:
        return False
    if len(dst_pools) != len(bus.pools):
        return False
    for src, dst in zip(bus.pools, dst_pools):
        if src.entry_bytes != dst.entry_bytes:
            return False
    if not graph_mode and not (bus.eager_pending or bus.graph_published):
        return False
    width = int(width)
    batch = int(dst_table.shape[0])
    if int(src_row_offset) + batch > bus.max_b:
        return False
    if dst_table.device != bus.device:
        dst_table = dst_table.to(bus.device)
    if batch * width > 0:
        if starts.device != bus.device:
            starts = starts.to(bus.device)
        for src, dst in zip(bus.pools, dst_pools):
            if _cuda_triton_ok() and bus.device.type == "cuda":
                _copy_hy_kv_rows_kernel[(batch * width,)](
                    src.flat,
                    dst.flat,
                    bus.pending_table,
                    dst_table,
                    starts,
                    bus.pending_valid_dev,
                    width,
                    src.seq,
                    dst.seq,
                    src.row_bytes,
                    dst.row_bytes,
                    src.entry_bytes,
                    bus.pending_table.stride(0),
                    dst_table.stride(0),
                    bus.max_table_w,
                    int(dst_table.shape[1]),
                    src.n_blocks,
                    dst.n_blocks,
                    int(src_row_offset),
                    BLOCK=256,
                )
            else:
                _copy_hy_kv_rows_torch(
                    bus, src, dst, dst_table, starts, width, int(src_row_offset)
                )
    if clear_pending:
        bus.pending_valid_dev.zero_()
        bus.eager_pending = False
    return True


__all__ = [
    "TargetHyKvPool",
    "clear_pending_target_hy_kv",
    "copy_target_hy_kv_to_draft",
    "get_target_hy_kv_bus",
    "publish_target_hy_kv_step",
    "register_target_hy_kv_layers",
    "DflyTopkRing",
    "begin_target_topk_step",
    "build_dfly_reuse_mask",
    "clear_pending_target_topk",
    "commit_target_topk_to_ring",
    "create_dfly_topk_ring",
    "dfly_clamp_embed",
    "dfly_cos_sin_from_inputs",
    "dfly_draft_topk_planes",
    "dfly_dual_rmsnorm_cat",
    "dfly_norm_add_rmsnorm_ue8m0",
    "dfly_producer_layers",
    "dfly_propose_preamble",
    "dfly_read_anchor_shards",
    "dfly_slot0_add_rmsnorm_ue8m0",
    "dfly_write_anchor_shards",
    "finish_target_topk_step",
    "get_registered_target_topk_bus",
    "lookup_dfly_history_snapshots",
    "record_target_topk_layer",
    "register_target_topk_producers",
]
