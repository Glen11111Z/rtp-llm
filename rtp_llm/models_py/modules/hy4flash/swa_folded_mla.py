"""SM100/SM103 SWA G=2 folded Head128 & native 656B FP8 KV prefill FlashMLA helpers."""

import sys
from typing import Dict, Optional

import rtp_llm.models_py.modules.hy4flash.flash_mla_decode as flash_mla_decode
import torch
from rtp_llm.models_py.modules.hy4flash import fused_kv_write
from rtp_llm.models_py.modules.hy4flash._utils import _HAS_TRITON, _ceil_align

if _HAS_TRITON:
    import triton
    import triton.language as tl

_FP8_KV_ENTRY_BYTES = 656
_FP8_KV_PAGE_SIZE = 64
_FP8_PREFILL_CHUNK_Q = 4096


def _pad_topk(k: int, align: int) -> int:
    return max(align, _ceil_align(int(k), align))


def _is_valid_fp8_prefill_kv(
    kv_3d: Optional[torch.Tensor], seq: int, stride_slots: int
) -> bool:
    return (
        kv_3d is not None
        and kv_3d.dtype == torch.uint8
        and kv_3d.dim() == 3
        and int(kv_3d.shape[-1]) == _FP8_KV_ENTRY_BYTES
        and kv_3d.is_contiguous()
        and int(seq) % _FP8_KV_PAGE_SIZE == 0
        and int(stride_slots) == int(seq)
    )


def _normalize_fp8_indices_2d(idx: torch.Tensor, T: int) -> Optional[torch.Tensor]:
    if idx.dim() == 3:
        if int(idx.shape[1]) == 1:
            idx = idx.view(T, int(idx.shape[2]))
        else:
            idx = idx.reshape(T, -1)
    elif idx.dim() != 2:
        return None
    k_width = int(idx.shape[-1])
    pad_k = _pad_topk(k_width, _FP8_KV_PAGE_SIZE)
    if pad_k != k_width:
        padded = torch.full((T, pad_k), -1, dtype=torch.int32, device=idx.device)
        padded[:, :k_width].copy_(idx)
        idx = padded
    return idx


def _ensure_flash_mla_probed() -> None:
    if "flash_mla_legacy" not in sys.modules and "flash_mla" not in sys.modules:
        flash_mla_decode._native_available()


def _get_native_fp8_with_kvcache():
    _ensure_flash_mla_probed()
    pair = flash_mla_decode._probe_unpatched_native_fp8_with_kvcache()
    if pair is not None:
        return pair[0]
    return None


def _get_flash_mla_meta_factory():
    _ensure_flash_mla_probed()
    pair = flash_mla_decode._probe_unpatched_native_fp8_with_kvcache()
    if pair is not None:
        return pair[1]
    try:
        from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

        return get_legacy_flash_mla().get_mla_metadata
    except Exception:
        return None


if _HAS_TRITON:

    @triton.jit
    def _hy4_swa_folded_phys_slots_g2_kernel(
        table_ptr,
        ends_ptr,
        qpos_ptr,
        req_id_ptr,
        slots_out_ptr,
        tl_out_ptr,
        eslots_out_ptr,
        G_cnt: tl.constexpr,
        width: tl.constexpr,
        window: tl.constexpr,
        seq: tl.constexpr,
        stride_slots: tl.constexpr,
        n_blocks: tl.constexpr,
        pad_k: tl.constexpr,
        HAS_REQ_ID: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
        S_Q: tl.constexpr,
        NG: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        g = tl.program_id(0)
        if g >= G_cnt:
            return
        t0 = g * 2
        if HAS_Q_POS:
            r = (
                tl.load(req_id_ptr + t0).to(tl.int64)
                if HAS_REQ_ID
                else (g // NG).to(tl.int64)
            )
            p0 = tl.load(qpos_ptr + t0).to(tl.int32)
            if p0 < 0:
                p0 = 0
            # Window [lo_shared, p0] is visible to both t0 (window [p0-W+1, p0])
            # and t1=p0+1 (window [p0-W+2, p0+1]). Edge rows: left = p0-W+1 (t0 only),
            # right = p0+1 (t1 only).
            lo_shared = tl.maximum(0, p0 + 2 - window)
            hi_shared = p0
            left_pos = p0 + 1 - window
            left_ok = left_pos >= 0
            right_pos = p0 + 1
            right_ok = right_pos >= 0
        else:
            r = (g // NG).to(tl.int64)
            s0 = (g % NG) * 2
            end_r = tl.load(ends_ptr + r).to(tl.int32)
            p0 = end_r - S_Q + s0
            lo_shared = tl.maximum(0, p0 + 2 - window)
            hi_shared = tl.minimum(p0, end_r - 1)
            left_pos = p0 + 1 - window
            left_ok = (p0 >= 0) & (left_pos >= 0) & (left_pos < end_r)
            right_pos = p0 + 1
            right_ok = (right_pos >= 0) & (right_pos < end_r)

        n_shared = tl.maximum(0, hi_shared - lo_shared + 1)
        n_shared = tl.minimum(n_shared, pad_k)
        tl.store(tl_out_ptr + g, tl.maximum(n_shared, 1).to(tl.int32))

        tbl_row = table_ptr + r * width
        l_phys, l_ok = flash_mla_decode._resolve_phys_scalar(
            tbl_row, left_pos, left_ok, width, n_blocks, seq, stride_slots
        )
        tl.store(eslots_out_ptr + g * 2, tl.where(l_ok, l_phys, -1).to(tl.int32))
        r_phys, r_ok = flash_mla_decode._resolve_phys_scalar(
            tbl_row, right_pos, right_ok, width, n_blocks, seq, stride_slots
        )
        tl.store(eslots_out_ptr + g * 2 + 1, tl.where(r_ok, r_phys, -1).to(tl.int32))

        k_offs = tl.arange(0, BLOCK_K)
        out_base = slots_out_ptr + g.to(tl.int64) * pad_k
        for k0 in range(0, pad_k, BLOCK_K):
            kk = k0 + k_offs
            phys = flash_mla_decode._resolve_phys_slot(
                table_ptr,
                r,
                lo_shared + kk,
                kk < n_shared,
                width,
                n_blocks,
                seq,
                stride_slots,
            )
            tl.store(out_base + kk, phys, mask=kk < pad_k)

    @triton.jit
    def _load_kv128(
        kv_bf16_ptr,
        kv_fp8_ptr,
        kv_f32_ptr,
        eslot,
        d0,
        d128,
        KV_ROW_BF16: tl.constexpr,
        IS_FP8_KV: tl.constexpr,
    ):
        if IS_FP8_KV:
            ksf = tl.load(kv_f32_ptr + eslot * 164 + 128 + (d0 // 128))
            return tl.load(kv_fp8_ptr + eslot * 656 + d0 + d128).to(tl.float32) * ksf
        return tl.load(kv_bf16_ptr + eslot * KV_ROW_BF16 + d0 + d128).to(tl.float32)

    @triton.jit(do_not_specialize=["G_cnt", "LSE_STRIDE_G", "LSE_STRIDE_H"])
    def _hy4_swa_folded_inplace_combine_g2_kernel(
        q_abs_ptr,
        o_ptr,
        lse_ptr,
        kv_bf16_ptr,
        kv_fp8_ptr,
        kv_f32_ptr,
        eslots_ptr,
        sink_ptr,
        scale,
        G_cnt,
        LSE_STRIDE_G,
        LSE_STRIDE_H,
        H_TOK: tl.constexpr,
        KV_ROW_BF16: tl.constexpr,
        IS_FP8_KV: tl.constexpr,
        H_SUB: tl.constexpr,
        H_ITERS: tl.constexpr,
        GRID_2D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        g = t // 2
        if g >= G_cnt:
            return
        sub = t - g * 2
        eslot = tl.load(eslots_ptr + g * 2 + sub).to(tl.int64)
        has_edge = eslot >= 0
        d128 = tl.arange(0, 128)
        d64 = tl.arange(0, 64)
        h_local = tl.arange(0, H_SUB)
        lse_base = g * LSE_STRIDE_G + sub * H_TOK * LSE_STRIDE_H
        h_base = tl.program_id(1).to(tl.int64) * H_SUB if GRID_2D else 0

        for h_iter in tl.static_range(0, H_ITERS):
            hs = h_base + h_iter * H_SUB + h_local
            sink_h = tl.load(sink_ptr + hs).to(tl.float32)
            lse_cur = tl.load(lse_ptr + lse_base + hs * LSE_STRIDE_H).to(tl.float32)
            cur_valid = (lse_cur == lse_cur) & (lse_cur > -1e30) & (lse_cur < 1e20)
            lse_safe = tl.where(cur_valid, lse_cur, float("-inf"))

            if has_edge:
                dot = tl.zeros((H_SUB,), dtype=tl.float32)
                q_row = q_abs_ptr + (t * H_TOK + hs[:, None]) * 576
                for d0 in tl.static_range(0, 512, 128):
                    qt = tl.load(q_row + d0 + d128[None, :]).to(tl.float32)
                    kt = _load_kv128(
                        kv_bf16_ptr,
                        kv_fp8_ptr,
                        kv_f32_ptr,
                        eslot,
                        d0,
                        d128,
                        KV_ROW_BF16,
                        IS_FP8_KV,
                    )
                    dot += tl.sum(qt * kt[None, :], axis=1)
                qr = tl.load(q_row + 512 + d64[None, :]).to(tl.float32)
                kr_off = eslot * 328 + 264 if IS_FP8_KV else eslot * KV_ROW_BF16 + 512
                kr = tl.load(kv_bf16_ptr + kr_off + d64).to(tl.float32)
                s_edge = (dot + tl.sum(qr * kr[None, :], axis=1)) * scale
            else:
                s_edge = tl.full((H_SUB,), float("-inf"), dtype=tl.float32)

            m = tl.maximum(
                tl.maximum(lse_safe, sink_h), tl.where(has_edge, s_edge, float("-inf"))
            )
            m_ok = (m > -1e30) & (m < 1e30)
            m_safe = tl.where(m_ok, m, 0.0)
            ex_c = tl.where(cur_valid & m_ok, tl.exp(lse_safe - m_safe), 0.0)
            ex_e = tl.where(has_edge & m_ok, tl.exp(s_edge - m_safe), 0.0)
            ex_s = tl.where(m_ok, tl.exp(sink_h - m_safe), 0.0)
            denom = ex_c + ex_e + ex_s
            inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            wc = ex_c * inv_d
            we = ex_e * inv_d

            o_row = o_ptr + (t * H_TOK + hs[:, None]) * 512
            for d0 in tl.static_range(0, 512, 128):
                ot = (
                    tl.where(
                        cur_valid[:, None],
                        tl.load(o_row + d0 + d128[None, :]).to(tl.float32),
                        0.0,
                    )
                    * wc[:, None]
                )
                if has_edge:
                    kt = _load_kv128(
                        kv_bf16_ptr,
                        kv_fp8_ptr,
                        kv_f32_ptr,
                        eslot,
                        d0,
                        d128,
                        KV_ROW_BF16,
                        IS_FP8_KV,
                    )
                    ot += we[:, None] * kt[None, :]
                tl.store(o_row + d0 + d128[None, :], ot.to(tl.bfloat16))

    @triton.jit
    def _hy4_copy_th_to_ht_kernel(
        src_ptr,  # [T_c, H_CALL, 512] bf16
        dst_ptr,  # [H_REAL, T_TOTAL, 512] bf16
        t0,
        T_c: tl.constexpr,
        T_TOTAL: tl.constexpr,
        SRC_STRIDE_T: tl.constexpr,
        H_REAL: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        t = tl.program_id(0)
        h_blk = tl.program_id(1)
        if t >= T_c:
            return
        h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        hm = h_offs < H_REAL
        d_offs = tl.arange(0, D_V)
        vals = tl.load(
            src_ptr
            + t.to(tl.int64) * SRC_STRIDE_T
            + h_offs.to(tl.int64)[:, None] * D_V
            + d_offs[None, :],
            mask=hm[:, None],
            other=0.0,
        )
        tl.store(
            dst_ptr
            + (h_offs.to(tl.int64)[:, None] * T_TOTAL + (t0 + t)) * D_V
            + d_offs[None, :],
            vals,
            mask=hm[:, None],
        )

    @triton.jit
    def _hy4_swa_mark_active_blocks_g2_kernel(
        table_ptr,
        qpos_ptr,
        req_id_ptr,
        mask_ptr,  # [B_tbl, width] uint8
        G_cnt: tl.constexpr,
        B_tbl: tl.constexpr,
        width: tl.constexpr,
        window: tl.constexpr,
        seq: tl.constexpr,
        n_blocks: tl.constexpr,
        HAS_REQ_ID: tl.constexpr,
        BLOCK_G: tl.constexpr,
        MAX_SPAN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        gm = g < G_cnt
        t0 = g * 2
        r = (
            tl.load(req_id_ptr + t0, mask=gm, other=0).to(tl.int64)
            if HAS_REQ_ID
            else tl.zeros((BLOCK_G,), dtype=tl.int64)
        )
        r_ok = gm & (r >= 0) & (r < B_tbl)
        p0 = tl.load(qpos_ptr + t0, mask=r_ok, other=-1).to(tl.int32)
        p0_eff = tl.maximum(p0, 0)
        lo_pos = tl.maximum(0, p0_eff + 1 - window)
        hi_pos = p0_eff + 1
        b_lo = lo_pos // seq
        b_hi = tl.minimum(width - 1, hi_pos // seq)
        ones = tl.full((BLOCK_G,), 1, dtype=tl.uint8)
        for db in range(0, MAX_SPAN):
            b = b_lo + db
            bm = r_ok & (b >= 0) & (b <= b_hi) & (b < width)
            bid = tl.load(table_ptr + r * width + b, mask=bm, other=-1).to(tl.int64)
            ok = bm & (bid >= 0) & (bid < n_blocks)
            tl.store(mask_ptr + r * width + b, ones, mask=ok)

    @triton.jit
    def _hy4_dequant_fp8_blocks_to_bf16_kernel(
        kv_fp8_ptr,  # [total_slots * 656] float8_e4m3fn
        kv_f32_ptr,  # [total_slots * 164] float32
        kv_bf16_ptr,  # [total_slots * 328] bfloat16
        src_blocks_ptr,  # [M] int32
        dst_bf16_ptr,  # [M * seq * 576] bfloat16
        seq: tl.constexpr,
        stride_slots: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        m = tl.program_id(0)
        s_blk = tl.program_id(1)
        bid = tl.load(src_blocks_ptr + m).to(tl.int64)
        s_offs = s_blk * BLOCK_S + tl.arange(0, BLOCK_S)
        sm = s_offs < seq
        src_slot = bid * stride_slots + s_offs.to(tl.int64)
        dst_slot = (m.to(tl.int64) * seq + s_offs).to(tl.int64)
        d_n = tl.arange(0, 512)
        d_r = tl.arange(0, 64)
        x_fp8 = tl.load(
            kv_fp8_ptr + src_slot[:, None] * 656 + d_n[None, :],
            mask=sm[:, None],
            other=0.0,
        ).to(tl.float32)
        x_sf = tl.load(
            kv_f32_ptr + src_slot[:, None] * 164 + 128 + (d_n[None, :] // 128),
            mask=sm[:, None],
            other=1.0,
        )
        x_bf16 = (x_fp8 * x_sf).to(tl.bfloat16)
        tl.store(
            dst_bf16_ptr + dst_slot[:, None] * 576 + d_n[None, :],
            x_bf16,
            mask=sm[:, None],
        )
        r_bf16 = tl.load(
            kv_bf16_ptr + src_slot[:, None] * 328 + 264 + d_r[None, :],
            mask=sm[:, None],
            other=0.0,
        )
        tl.store(
            dst_bf16_ptr + dst_slot[:, None] * 576 + 512 + d_r[None, :],
            r_bf16,
            mask=sm[:, None],
        )


def _fp8_prefill_sched_meta(
    meta_fn,
    sched_cache: Optional[Dict],
    t0: int,
    t1: int,
    t_c: int,
    h_call: int,
    topk: int,
    page_size: int,
    tl_parent: Optional[torch.Tensor],
):
    """Cache ``FlashMLASchedMeta`` within one step for identical chunk shapes & topk_length."""
    if sched_cache is None:
        meta, _ = meta_fn()
        return meta
    cache = sched_cache.setdefault("_fp8_prefill_meta", {})
    tl_ptr = int(tl_parent.data_ptr()) if tl_parent is not None else 0
    key = (int(t0), int(t1), int(t_c), int(h_call), int(topk), int(page_size), tl_ptr)
    meta = cache[key] if key in cache else None
    if meta is None:
        meta, _ = meta_fn()
        cache[key] = meta
        if tl_parent is not None:
            sched_cache.setdefault("_keepalive", []).append(tl_parent)
    return meta


def _copy_th_to_ht(
    src_3d: torch.Tensor,
    dst_ht: torch.Tensor,
    t0: int,
    h_real: int,
) -> None:
    """Coalesced copy from ``src_3d [T_c, >=H_real, 512]`` into ``dst_ht [H_real, T_total, 512]``."""
    tc = int(src_3d.shape[0])
    if tc == 0:
        return
    if (
        _HAS_TRITON
        and src_3d.is_cuda
        and dst_ht.is_cuda
        and dst_ht.is_contiguous()
        and int(src_3d.stride(1)) == 512
        and int(src_3d.stride(2)) == 1
        and int(src_3d.shape[2]) == 512
    ):
        _hy4_copy_th_to_ht_kernel[(tc, triton.cdiv(h_real, 8))](
            src_3d,
            dst_ht,
            int(t0),
            T_c=tc,
            T_TOTAL=int(dst_ht.shape[1]),
            SRC_STRIDE_T=int(src_3d.stride(0)),
            H_REAL=int(h_real),
            D_V=512,
            BLOCK_H=8,
            num_warps=4,
        )
        return
    dst_ht[:, t0 : t0 + tc, :].copy_(src_3d[:, :h_real, :].transpose(0, 1))


def _flash_mla_kvcache_chunked(
    q_abs: torch.Tensor,
    kv_3d: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    scale: float,
    sink: Optional[torch.Tensor],
    seq: int,
    h_real: int,
    return_lse: bool = False,
    step_index_cache: Optional[Dict] = None,
    sink_pad: Optional[torch.Tensor] = None,
):
    fn = _get_native_fp8_with_kvcache()
    meta_fn = _get_flash_mla_meta_factory()
    if (
        fn is None
        or meta_fn is None
        or kv_3d.dtype != torch.uint8
        or int(seq) % _FP8_KV_PAGE_SIZE != 0
        or int(kv_3d.shape[-1]) != _FP8_KV_ENTRY_BYTES
        or not kv_3d.is_contiguous()
        or h_real not in (32, 64, 128)
    ):
        return None
    T = int(q_abs.shape[0])
    if T == 0:
        out_empty = torch.empty(
            (h_real, 0, 512), dtype=torch.bfloat16, device=q_abs.device
        )
        return (
            (
                out_empty,
                torch.empty((0, h_real), dtype=torch.float32, device=q_abs.device),
            )
            if return_lse
            else out_empty
        )

    h_call = 64 if h_real <= 64 else 128
    k_cache = kv_3d.view(-1, _FP8_KV_PAGE_SIZE, 1, _FP8_KV_ENTRY_BYTES)
    indices = _normalize_fp8_indices_2d(indices, T)
    if indices is None:
        return None
    topk = int(indices.shape[-1])

    if sink is None:
        sink_call = None
    elif h_call == h_real:
        sink_call = sink.contiguous()
    elif sink_pad is not None and int(sink_pad.numel()) >= h_call:
        sink_call = sink_pad[:h_call]
    else:
        sink_call = torch.full(
            (h_call,), float("inf"), dtype=torch.float32, device=q_abs.device
        )
        sink_call[:h_real] = sink

    pre_padded = int(q_abs.shape[1]) == h_call
    out_ht = torch.empty((h_real, T, 512), dtype=torch.bfloat16, device=q_abs.device)
    lse_out = (
        torch.empty((T, h_real), dtype=torch.float32, device=q_abs.device)
        if return_lse
        else None
    )
    q_chunk_buf = (
        torch.zeros(
            (min(T, _FP8_PREFILL_CHUNK_Q), 1, h_call, 576),
            dtype=torch.bfloat16,
            device=q_abs.device,
        )
        if not pre_padded
        else None
    )
    for t0 in range(0, T, _FP8_PREFILL_CHUNK_Q):
        t1 = min(t0 + _FP8_PREFILL_CHUNK_Q, T)
        tc = t1 - t0
        if pre_padded:
            q_c = (q_abs if tc == T else q_abs[t0:t1]).unsqueeze(1)
        else:
            q_c = q_chunk_buf[:tc]
            q_c[:, 0, :h_real, :] = q_abs[t0:t1]
        idx_c = (indices if tc == T else indices[t0:t1]).unsqueeze(1)
        tl_c = (
            None
            if topk_length is None
            else (topk_length if tc == T else topk_length[t0:t1])
        )
        meta_c = _fp8_prefill_sched_meta(
            meta_fn,
            step_index_cache,
            t0,
            t1,
            tc,
            h_call,
            topk,
            _FP8_KV_PAGE_SIZE,
            topk_length,
        )
        out_c, lse_c = fn(
            q_c,
            k_cache,
            None,
            None,
            512,
            meta_c,
            None,
            scale,
            False,
            True,
            idx_c,
            sink_call,
            topk_length=tl_c,
        )
        _copy_th_to_ht(out_c[:, 0, :, :], out_ht, t0, h_real)
        if lse_out is not None:
            lse_out[t0:t1, :].copy_(
                lse_c[:, :h_real, 0] if lse_c.dim() == 3 else lse_c[:, :h_real]
            )
    return (out_ht, lse_out) if return_lse else out_ht


def _prepare_q_abs(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    q_pe_cos_sin,
    h_real: int,
    h_pad: int,
) -> torch.Tensor:
    """Compute ``q_abs [T, h_pad, 576]`` with fused ``q_nope @ kc`` and fused Q RoPE."""
    B, S = int(q_nope.shape[0]), int(q_nope.shape[1])
    T = B * S
    qn_h = q_nope.view(T, h_real, -1).transpose(0, 1)  # [H, T, nope]
    q_abs = torch.empty((T, h_pad, 576), dtype=torch.bfloat16, device=q_nope.device)
    torch.bmm(qn_h, kc, out=q_abs[:, :h_real, :512].transpose(0, 1))
    zp = q_abs if h_pad > h_real else None
    if q_pe_cos_sin is not None and fused_kv_write.fused_q_rope_into(
        q_pe,
        q_pe_cos_sin[0],
        q_pe_cos_sin[1],
        q_abs[:, :h_real, 512:],
        zero_pad_tensor=zp,
    ):
        return q_abs
    if h_pad > h_real:
        q_abs[:, h_real:, :].zero_()
    if q_pe_cos_sin is not None:
        from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

        q_pe, _ = apply_hy4_rope(q_pe, q_pe, q_pe_cos_sin[0], q_pe_cos_sin[1])
    q_abs[:, :h_real, 512:].copy_(q_pe.reshape(T, h_real, 64))
    return q_abs


def _build_window_or_dense_slots(
    *,
    ends,
    table,
    q_len: int,
    window: Optional[int],
    max_width: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    q_positions=None,
    tok_req_id=None,
    tok_is_real=None,
    step_index_cache: Optional[Dict] = None,
):
    if tok_req_id is not None and q_positions is not None:
        return flash_mla_decode._build_ragged_window_phys_slots(
            ends=ends,
            tok_req_id=tok_req_id,
            tok_q_pos=q_positions.reshape(-1),
            table=table,
            q_len=q_len,
            window=window,
            max_width=max_width,
            seq=seq,
            stride_slots=stride_slots,
            n_blocks=n_blocks,
            step_index_cache=step_index_cache,
            tok_is_real=tok_is_real,
        )
    return flash_mla_decode._build_window_phys_slots(
        ends=ends,
        table=table,
        q_len=q_len,
        window=window,
        max_width=max_width,
        seq=seq,
        stride_slots=stride_slots,
        n_blocks=n_blocks,
        step_index_cache=step_index_cache,
        q_positions=q_positions,
    )


def _run_fp8_prefill_with_slots(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    phys_idx: torch.Tensor,
    tl: Optional[torch.Tensor],
    seq: int,
    scale: float,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
    tok_is_real: Optional[torch.Tensor] = None,
    step_index_cache: Optional[Dict] = None,
):
    B, S, H, _ = q_nope.shape
    T = B * S
    v = int(vc.shape[1])
    phys_idx = _normalize_fp8_indices_2d(phys_idx, T)
    if phys_idx is None:
        return None
    h_pad = 64 if H <= 64 else 128
    q_abs = _prepare_q_abs(q_nope, q_pe, kc, q_pe_cos_sin, H, h_pad)
    out_ht = _flash_mla_kvcache_chunked(
        q_abs,
        kv_3d,
        phys_idx,
        tl,
        scale,
        sink,
        seq,
        H,
        return_lse=False,
        step_index_cache=step_index_cache,
        sink_pad=sink_pad,
    )
    if out_ht is None:
        return None
    if tok_is_real is not None:
        out_ht = out_ht * tok_is_real.reshape(1, T, 1).to(dtype=torch.bool)
    return flash_mla_decode._folded_epilogue(
        out_ht, vc, gate, B, S, H, v, return_fp8_ue8m0
    )


def direct_paged_fp8_topk_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    table: torch.Tensor,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    ends: Optional[torch.Tensor],
    q_len: int,
    max_width: int,
    topk_len: int,
    scale: float,
    pre_phys_indices: Optional[torch.Tensor] = None,
    topk_indices: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    use_dense: bool = False,
    window: Optional[int] = None,
    q_positions: Optional[torch.Tensor] = None,
    tok_req_id: Optional[torch.Tensor] = None,
    tok_is_real: Optional[torch.Tensor] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    sink_pad: Optional[torch.Tensor] = None,
    step_index_cache: Optional[Dict] = None,
):
    del topk_len
    if (
        not _is_valid_fp8_prefill_kv(kv_3d, seq, stride_slots)
        or _get_native_fp8_with_kvcache() is None
    ):
        return None
    B, S, H, _ = q_nope.shape
    if H not in (32, 64, 128):
        return None
    T = B * S

    if pre_phys_indices is not None:
        tl = None
        if type(pre_phys_indices) in (tuple, list):
            phys_idx, tl_pre = pre_phys_indices
            if tl_pre is not None:
                tl = (
                    tl_pre.reshape(T)
                    .to(device=q_nope.device, dtype=torch.int32)
                    .contiguous()
                )
        else:
            phys_idx = pre_phys_indices
        phys_idx = _normalize_fp8_indices_2d(phys_idx, T)
        if phys_idx is None:
            return None
        if tok_is_real is not None:
            real_b = tok_is_real.reshape(T).to(dtype=torch.bool)
            base_tl = (
                tl
                if tl is not None
                else torch.full(
                    (T,),
                    int(phys_idx.shape[-1]),
                    dtype=torch.int32,
                    device=q_nope.device,
                )
            )
            tl = torch.where(
                real_b,
                base_tl,
                torch.zeros((T,), dtype=torch.int32, device=q_nope.device),
            )
    elif topk_indices is not None:
        if ends is None:
            return None
        tr = flash_mla_decode._translate_topk_to_phys_slots(
            topk_indices,
            ends,
            table,
            seq,
            stride_slots,
            n_blocks,
            max_width,
            topk_length_in=topk_length,
        )
        if tr is None:
            return None
        phys_idx, tl = tr
    elif use_dense or window is not None:
        if window is None and max_width <= 0:
            out_z = torch.zeros((H, T, 512), dtype=torch.bfloat16, device=q_nope.device)
            return flash_mla_decode._folded_epilogue(
                out_z, vc, gate, B, S, H, int(vc.shape[1]), return_fp8_ue8m0
            )
        w_bound = (
            min(max(int(max_width), 1), int(window))
            if window is not None
            else max_width
        )
        res = _build_window_or_dense_slots(
            ends=ends,
            table=table,
            q_len=q_len,
            window=window,
            max_width=w_bound,
            seq=seq,
            stride_slots=stride_slots,
            n_blocks=n_blocks,
            q_positions=q_positions,
            tok_req_id=tok_req_id,
            tok_is_real=tok_is_real,
            step_index_cache=step_index_cache if window is not None else None,
        )
        if res is None:
            return None
        phys_idx, tl = res
    else:
        return None

    return _run_fp8_prefill_with_slots(
        q_nope=q_nope,
        q_pe=q_pe,
        kc=kc,
        vc=vc,
        gate=gate,
        sink=sink,
        kv_3d=kv_3d,
        phys_idx=phys_idx,
        tl=tl,
        seq=seq,
        scale=scale,
        q_pe_cos_sin=q_pe_cos_sin,
        return_fp8_ue8m0=return_fp8_ue8m0,
        sink_pad=sink_pad,
        tok_is_real=tok_is_real,
        step_index_cache=step_index_cache,
    )


def _build_swa_folded_g2_slots(
    table_c: torch.Tensor,
    ends_c: torch.Tensor,
    qpos_c: torch.Tensor,
    req_id_c: Optional[torch.Tensor],
    *,
    G_cnt: int,
    width: int,
    window: int,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    pad_k: int,
    has_q_pos: bool,
    S: int,
    ng_cnt: int,
    device: torch.device,
):
    slots = torch.empty((G_cnt, pad_k), dtype=torch.int32, device=device)
    tl = torch.empty((G_cnt,), dtype=torch.int32, device=device)
    e_slots = torch.empty((G_cnt, 2), dtype=torch.int32, device=device)
    _hy4_swa_folded_phys_slots_g2_kernel[(G_cnt,)](
        table_c,
        ends_c,
        qpos_c,
        req_id_c if req_id_c is not None else ends_c,
        slots,
        tl,
        e_slots,
        G_cnt=G_cnt,
        width=width,
        window=window,
        seq=seq,
        stride_slots=stride_slots,
        n_blocks=n_blocks,
        pad_k=pad_k,
        HAS_REQ_ID=req_id_c is not None,
        HAS_Q_POS=has_q_pos,
        S_Q=S,
        NG=ng_cnt,
        BLOCK_K=min(512, pad_k),
        num_warps=4,
    )
    return slots, tl, e_slots


def direct_paged_swa_folded_g2_flash_mla(
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv_3d: torch.Tensor,
    table: torch.Tensor,
    seq: int,
    stride_slots: int,
    n_blocks: int,
    ends: torch.Tensor,
    q_len: int,
    window: int,
    scale: float,
    step_index_cache: Optional[Dict] = None,
    q_pe_cos_sin=None,
    return_fp8_ue8m0: bool = False,
    q_positions: Optional[torch.Tensor] = None,
    tok_req_id: Optional[torch.Tensor] = None,
):
    """Head128 token-folded (G=2) SWA FlashMLA for ``H == 64`` supporting BOTH
    BF16 KV (``flash_mla_sparse_fwd``) and 656B FP8 KV (``flash_mla_with_kvcache``).
    """
    if not _HAS_TRITON or torch.is_grad_enabled() or not q_nope.is_cuda:
        return None
    B, S, H, _ = q_nope.shape
    T = B * S
    if H != 64 or (T % 2) != 0 or T == 0 or int(window) < 2:
        return None
    is_fp8_kv = (
        kv_3d.dtype == torch.uint8
        and kv_3d.dim() == 3
        and int(kv_3d.shape[-1]) == _FP8_KV_ENTRY_BYTES
    )
    _ensure_flash_mla_probed()
    native_sparse = flash_mla_decode._probe_unpatched_native_sparse()
    if is_fp8_kv:
        if (
            int(seq) % _FP8_KV_PAGE_SIZE != 0
            or int(stride_slots) != int(seq)
            or int(kv_3d.shape[-1]) != _FP8_KV_ENTRY_BYTES
            or not kv_3d.is_contiguous()
            or (native_sparse is None and _get_native_fp8_with_kvcache() is None)
        ):
            return None
    else:
        if kv_3d.dtype != torch.bfloat16:
            return None
        if native_sparse is None:
            return None

    v = int(vc.shape[1])
    G_cnt = T // 2
    shared_max = max(int(window) - 1, 1)
    pad_k = _pad_topk(
        shared_max, 128
    )  # 128 divides both 128 (sparse_fwd) and 64 (kvcache)

    q_abs_flat = _prepare_q_abs(q_nope, q_pe, kc, q_pe_cos_sin, H, H)
    q_folded = q_abs_flat.view(G_cnt, 128, 576)

    has_q_pos = q_positions is not None
    if not has_q_pos:
        if tok_req_id is not None or S < 2 or (S % 2) != 0:
            return None
    ends_c = ends.reshape(-1).contiguous()
    req_ptr = int(tok_req_id.data_ptr()) if tok_req_id is not None else 0
    if has_q_pos:
        qpos_ptr = int(q_positions.data_ptr())
        pos_key = ("swa_qpos_i32", qpos_ptr, req_ptr, T)
        cached_qp = (
            step_index_cache[pos_key]
            if step_index_cache is not None and pos_key in step_index_cache
            else None
        )
        if cached_qp is not None:
            qpos_c, req_id_c = cached_qp
        else:
            qpos_c = (
                q_positions.reshape(T)
                .to(device=q_nope.device, dtype=torch.int32)
                .contiguous()
            )
            req_id_c = (
                tok_req_id.reshape(T)
                .to(device=q_nope.device, dtype=torch.int32)
                .contiguous()
                if tok_req_id is not None
                else None
            )
            if step_index_cache is not None:
                step_index_cache[pos_key] = (qpos_c, req_id_c)
                keep = step_index_cache.setdefault("_keepalive", [])
                keep.append(q_positions)
                if tok_req_id is not None:
                    keep.append(tok_req_id)
    else:
        qpos_ptr = 0
        qpos_c = ends_c
        req_id_c = None
    ng_cnt = max(1, S // 2)

    compact_plan = None
    if (
        is_fp8_kv
        and has_q_pos
        and native_sparse is not None
        and int(q_len) > 16
        and not torch.cuda.is_current_stream_capturing()
    ):
        ckey = (
            "swa_fold_g2_compact",
            int(table.data_ptr()),
            int(ends.data_ptr()),
            int(n_blocks),
            qpos_ptr,
            req_ptr,
            G_cnt,
            int(window),
            pad_k,
            int(seq),
            int(stride_slots),
        )
        if step_index_cache is not None and ckey in step_index_cache:
            compact_plan = step_index_cache[ckey]
        else:
            b_tbl, width = int(table.shape[0]), int(table.shape[1])
            if b_tbl <= 0 or width <= 0:
                compact_plan = ("empty",)
            else:
                tbl_mask = torch.zeros(
                    (b_tbl, width), dtype=torch.uint8, device=q_nope.device
                )
                max_span = (int(window) + int(seq) - 1) // int(seq) + 2
                _hy4_swa_mark_active_blocks_g2_kernel[(triton.cdiv(G_cnt, 128),)](
                    table,
                    qpos_c,
                    req_id_c if req_id_c is not None else ends,
                    tbl_mask,
                    G_cnt=G_cnt,
                    B_tbl=b_tbl,
                    width=width,
                    window=int(window),
                    seq=int(seq),
                    n_blocks=int(n_blocks),
                    HAS_REQ_ID=req_id_c is not None,
                    BLOCK_G=128,
                    MAX_SPAN=max_span,
                    num_warps=4,
                )
                active_pos = torch.nonzero(tbl_mask.view(-1), as_tuple=False).squeeze(
                    -1
                )
                m_blocks = int(active_pos.numel())
                if m_blocks == 0:
                    compact_plan = ("empty",)
                elif m_blocks <= 4096:
                    src_blocks = (
                        table.reshape(-1)
                        .index_select(0, active_pos)
                        .to(dtype=torch.int32)
                        .contiguous()
                    )
                    compact_table = torch.full_like(table, -1)
                    compact_table.view(-1).index_put_(
                        (active_pos,),
                        torch.arange(m_blocks, dtype=torch.int32, device=table.device),
                    )
                    slots_c, tl_c, e_slots_c = _build_swa_folded_g2_slots(
                        compact_table,
                        ends_c,
                        qpos_c,
                        req_id_c,
                        G_cnt=G_cnt,
                        width=width,
                        window=int(window),
                        seq=int(seq),
                        stride_slots=int(seq),
                        n_blocks=m_blocks,
                        pad_k=pad_k,
                        has_q_pos=has_q_pos,
                        S=S,
                        ng_cnt=ng_cnt,
                        device=q_nope.device,
                    )
                    kv_compact_bf16 = torch.empty(
                        (m_blocks * int(seq), 1, 576),
                        dtype=torch.bfloat16,
                        device=q_nope.device,
                    )
                    compact_plan = (
                        "ok",
                        src_blocks,
                        slots_c,
                        tl_c,
                        e_slots_c,
                        kv_compact_bf16,
                        m_blocks,
                    )
                else:
                    compact_plan = None
            if step_index_cache is not None:
                step_index_cache[ckey] = compact_plan
                step_index_cache.setdefault("_keepalive", []).extend([table, ends])

    if compact_plan is not None and compact_plan[0] == "empty":
        out_ht = torch.zeros((H, T, 512), dtype=torch.bfloat16, device=q_nope.device)
        return flash_mla_decode._folded_epilogue(
            out_ht, vc, gate, B, S, H, v, return_fp8_ue8m0
        )

    if compact_plan is not None and compact_plan[0] == "ok":
        _, src_blocks, slots_c, tl_c, e_slots_c, kv_compact_bf16, m_blocks = (
            compact_plan
        )
        kv_flat_u8 = kv_3d.reshape(-1, _FP8_KV_ENTRY_BYTES)
        _hy4_dequant_fp8_blocks_to_bf16_kernel[(m_blocks, triton.cdiv(int(seq), 8))](
            kv_flat_u8.view(torch.float8_e4m3fn),
            kv_flat_u8.view(torch.float32),
            kv_flat_u8.view(torch.bfloat16),
            src_blocks,
            kv_compact_bf16.view(-1),
            seq=int(seq),
            stride_slots=int(stride_slots),
            BLOCK_S=8,
            num_warps=4,
        )
        out_folded, _, lse_folded = native_sparse(
            q_folded,
            kv_compact_bf16,
            slots_c.unsqueeze(1),
            scale,
            512,
            None,
            tl_c,
        )
        combine_is_fp8 = False
        kv_bf16_arg = kv_compact_bf16.view(-1, 576)
        kv_fp8_arg = kv_bf16_arg
        kv_f32_arg = kv_bf16_arg
        e_slots_use = e_slots_c
        kv_row_bf16 = 576
    else:
        cache_key = (
            "swa_fold_g2",
            int(table.data_ptr()),
            int(ends.data_ptr()),
            int(n_blocks),
            qpos_ptr,
            req_ptr,
            S,
            G_cnt,
            int(window),
            pad_k,
            int(stride_slots),
        )
        cached = (
            step_index_cache[cache_key]
            if step_index_cache is not None and cache_key in step_index_cache
            else None
        )
        if cached is not None:
            slots, tl, e_slots = cached
        else:
            table_c = table.to(device=q_nope.device, dtype=torch.int32).contiguous()
            slots, tl, e_slots = _build_swa_folded_g2_slots(
                table_c,
                ends_c,
                qpos_c,
                req_id_c,
                G_cnt=G_cnt,
                width=int(table_c.shape[1]),
                window=int(window),
                seq=int(seq),
                stride_slots=int(stride_slots),
                n_blocks=int(n_blocks),
                pad_k=pad_k,
                has_q_pos=has_q_pos,
                S=S,
                ng_cnt=ng_cnt,
                device=q_nope.device,
            )
            if step_index_cache is not None:
                step_index_cache[cache_key] = (slots, tl, e_slots)
                step_index_cache.setdefault("_keepalive", []).extend([table, ends])

        e_slots_use = e_slots
        if is_fp8_kv:
            fn = _get_native_fp8_with_kvcache()
            meta_fn = _get_flash_mla_meta_factory()
            if fn is None or meta_fn is None:
                return None
            k_cache = kv_3d.view(-1, _FP8_KV_PAGE_SIZE, 1, _FP8_KV_ENTRY_BYTES)
            use_fp8_m3 = int(q_len) <= 16 or torch.cuda.is_current_stream_capturing()
            fp8_tl = None if use_fp8_m3 else tl
            single_chunk = G_cnt <= _FP8_PREFILL_CHUNK_Q
            out_folded = (
                None
                if single_chunk
                else torch.empty(
                    (G_cnt, 128, 512), dtype=torch.bfloat16, device=q_nope.device
                )
            )
            lse_folded = (
                None
                if single_chunk
                else torch.empty(
                    (G_cnt, 128), dtype=torch.float32, device=q_nope.device
                )
            )
            for g0 in range(0, G_cnt, _FP8_PREFILL_CHUNK_Q):
                g1 = min(g0 + _FP8_PREFILL_CHUNK_Q, G_cnt)
                meta_c = (
                    flash_mla_decode._fp8_sched_meta(
                        meta_fn,
                        g1 - g0,
                        128,
                        pad_k,
                        q_nope.device,
                        None,
                        step_index_cache,
                    )
                    if use_fp8_m3
                    else _fp8_prefill_sched_meta(
                        meta_fn,
                        step_index_cache,
                        g0,
                        g1,
                        g1 - g0,
                        128,
                        pad_k,
                        _FP8_KV_PAGE_SIZE,
                        tl,
                    )
                )
                oc, lc = fn(
                    (q_folded if single_chunk else q_folded[g0:g1]).unsqueeze(1),
                    k_cache,
                    None,
                    None,
                    512,
                    meta_c,
                    None,
                    scale,
                    False,
                    True,
                    (slots if single_chunk else slots[g0:g1]).unsqueeze(1),
                    None,
                    topk_length=(
                        None
                        if fp8_tl is None
                        else (fp8_tl if single_chunk else fp8_tl[g0:g1])
                    ),
                )
                if single_chunk:
                    out_folded = oc[:, 0, :, :]
                    lse_folded = lc[:, :, 0] if lc.dim() == 3 else lc
                else:
                    out_folded[g0:g1].copy_(oc[:, 0, :, :])
                    lse_folded[g0:g1].copy_(lc[:, :, 0] if lc.dim() == 3 else lc)
            combine_is_fp8 = True
            kv_flat_u8 = kv_3d.reshape(-1, _FP8_KV_ENTRY_BYTES)
            kv_bf16_arg = kv_flat_u8.view(torch.bfloat16)
            kv_fp8_arg = kv_flat_u8.view(torch.float8_e4m3fn)
            kv_f32_arg = kv_flat_u8.view(torch.float32)
            kv_row_bf16 = 328
        else:
            kv_slots = kv_3d.reshape(-1, 1, 576)
            out_folded, _, lse_folded = native_sparse(
                q_folded,
                kv_slots,
                slots.unsqueeze(1),
                scale,
                512,
                None,
                tl,
            )
            combine_is_fp8 = False
            kv_bf16_arg = kv_3d.reshape(-1, 576)
            kv_fp8_arg = kv_bf16_arg
            kv_f32_arg = kv_bf16_arg
            kv_row_bf16 = 576

    sink_c = sink.contiguous()
    if not out_folded.is_contiguous():
        out_folded = out_folded.contiguous()
    o_flat = out_folded.view(T, H, 512)
    h_sub = 32
    _hy4_swa_folded_inplace_combine_g2_kernel[(T, H // h_sub)](
        q_abs_flat,
        o_flat,
        lse_folded,
        kv_bf16_arg,
        kv_fp8_arg,
        kv_f32_arg,
        e_slots_use,
        sink_c,
        float(scale),
        G_cnt,
        int(lse_folded.stride(0)),
        int(lse_folded.stride(1)),
        H_TOK=H,
        KV_ROW_BF16=kv_row_bf16,
        IS_FP8_KV=combine_is_fp8,
        H_SUB=h_sub,
        H_ITERS=1,
        GRID_2D=True,
        num_warps=4,
    )
    return flash_mla_decode._folded_epilogue(
        o_flat.transpose(0, 1), vc, gate, B, S, H, v, return_fp8_ue8m0
    )


def direct_paged_fp8_window_flash_mla(*, window: int, **kwargs):
    return direct_paged_fp8_topk_flash_mla(topk_len=0, window=int(window), **kwargs)


def _kw_opt(kwargs: dict, key: str, default=None):
    return kwargs[key] if key in kwargs else default


def dispatch_direct_paged_topk(
    *,
    force_fp8_prefill: bool = False,
    **kwargs,
):
    kv_3d = kwargs["kv_3d"]
    q_nope = kwargs["q_nope"]
    seq = int(kwargs["seq"])
    S = int(q_nope.shape[1])
    fp8_sched_cache = kwargs.pop("fp8_sched_cache", None)
    step_index_cache = _kw_opt(kwargs, "step_index_cache")
    if (
        kv_3d is not None
        and kv_3d.dtype == torch.uint8
        and kv_3d.dim() == 3
        and int(kv_3d.shape[-1]) == _FP8_KV_ENTRY_BYTES
        and (force_fp8_prefill or S > 16)
        and seq % _FP8_KV_PAGE_SIZE == 0
    ):
        res = direct_paged_fp8_topk_flash_mla(
            q_nope=q_nope,
            q_pe=kwargs["q_pe"],
            kc=kwargs["kc"],
            vc=kwargs["vc"],
            gate=kwargs["gate"],
            sink=kwargs["sink"],
            kv_3d=kv_3d,
            table=kwargs["table"],
            seq=seq,
            stride_slots=int(kwargs["stride_slots"]),
            n_blocks=int(kwargs["n_blocks"]),
            ends=_kw_opt(kwargs, "kv_lens"),
            q_len=S,
            max_width=int(kwargs["width_limit"]),
            topk_len=0,
            scale=float(kwargs["scale"]),
            pre_phys_indices=_kw_opt(kwargs, "pre_phys_indices"),
            topk_indices=_kw_opt(kwargs, "topk_indices"),
            topk_length=_kw_opt(kwargs, "topk_length"),
            tok_is_real=_kw_opt(kwargs, "tok_is_real"),
            q_pe_cos_sin=_kw_opt(kwargs, "q_pe_cos_sin"),
            return_fp8_ue8m0=bool(_kw_opt(kwargs, "return_fp8_ue8m0", False)),
            sink_pad=_kw_opt(kwargs, "sink_pad"),
            step_index_cache=(
                fp8_sched_cache if fp8_sched_cache is not None else step_index_cache
            ),
        )
        if res is not None:
            return res
    return flash_mla_decode.direct_paged_topk_flash_mla(**kwargs)


def dispatch_direct_paged_window(
    *,
    force_fp8_prefill: bool = False,
    use_dense_indexed: bool = False,
    **kwargs,
):
    q_nope = kwargs["q_nope"]
    kv_3d = kwargs["kv_3d"]
    seq = int(kwargs["seq"])
    H = int(q_nope.shape[2])
    q_len = int(kwargs["q_len"])
    align = int(_kw_opt(kwargs, "consecutive_group_align", 0) or 0)
    window = _kw_opt(kwargs, "window")
    tok_is_real = _kw_opt(kwargs, "tok_is_real")
    q_positions = _kw_opt(kwargs, "q_positions")
    tok_req_id = _kw_opt(kwargs, "tok_req_id")
    common = dict(
        q_nope=q_nope,
        q_pe=kwargs["q_pe"],
        kc=kwargs["kc"],
        vc=kwargs["vc"],
        gate=kwargs["gate"],
        sink=kwargs["sink"],
        kv_3d=kv_3d,
        table=kwargs["table"],
        seq=seq,
        stride_slots=int(kwargs["stride_slots"]),
        n_blocks=int(kwargs["n_blocks"]),
        ends=kwargs["ends"],
        q_len=q_len,
        scale=float(kwargs["scale"]),
        step_index_cache=_kw_opt(kwargs, "step_index_cache"),
        q_pe_cos_sin=_kw_opt(kwargs, "q_pe_cos_sin"),
        return_fp8_ue8m0=bool(_kw_opt(kwargs, "return_fp8_ue8m0", False)),
        q_positions=q_positions,
        tok_req_id=tok_req_id,
    )
    is_fp8_kv = (
        kv_3d is not None
        and kv_3d.dtype == torch.uint8
        and kv_3d.dim() == 3
        and int(kv_3d.shape[-1]) == _FP8_KV_ENTRY_BYTES
    )
    if (
        window is not None
        and H == 64
        and align >= 2
        and (align % 2) == 0
        and tok_is_real is None
        and (
            q_positions is not None
            or (tok_req_id is None and q_len >= 2 and (q_len % 2) == 0)
        )
    ):
        res = direct_paged_swa_folded_g2_flash_mla(window=int(window), **common)
        if res is not None:
            return res

    if is_fp8_kv and (force_fp8_prefill or q_len > 16) and seq % _FP8_KV_PAGE_SIZE == 0:
        is_dense = window is None or use_dense_indexed
        res = direct_paged_fp8_topk_flash_mla(
            max_width=int(kwargs["max_width"]),
            topk_len=0,
            use_dense=is_dense,
            window=None if is_dense else int(window),
            tok_is_real=tok_is_real,
            sink_pad=_kw_opt(kwargs, "sink_pad"),
            **common,
        )
        if res is not None:
            return res
    if is_fp8_kv and tok_req_id is not None:
        return None
    return flash_mla_decode.direct_paged_window_flash_mla(**kwargs)
