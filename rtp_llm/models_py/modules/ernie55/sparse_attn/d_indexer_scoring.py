"""ERNIE-5.5 D-layer FP8 DSA prefill scoring, top-k selection, and FlashIndexer head selection."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from rtp_llm.models_py.kernels.cuda.fast_topk import fast_topk_transform_ragged_fused
from rtp_llm.models_py.modules.ernie55.sparse_attn.sparse_mla_dispatch import (
    _RTP_DSV4_PERSISTENT_TOPK,
    _RTP_FAST_TOPK_V2_VARIABLE,
    _align_up,
    _can_use_sm10x_topk_v3,
    _get_dg_sm100_mqa_funcs,
    _get_sm10x_topk_v3_workspace,
    _get_sm120_topk_workspace,
    deep_gemm,
    get_sm,
    is_sm12x,
    rtp_llm_ops,
)
from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    legacy_fp8_mqa_logits,
)


def build_hadamard_128_bf16(device: torch.device) -> torch.Tensor:
    """Build exact +-1.0 Sylvester-Hadamard matrix [128, 128] in bfloat16 (cold init)."""
    y = torch.eye(128, device=device, dtype=torch.float32).reshape(128, *([2] * 7))
    for bit in range(7):
        axis = bit + 1
        a = y.select(axis, 0)
        b = y.select(axis, 1)
        y = torch.stack((a + b, a - b), dim=axis)
    return y.reshape(128, 128).to(torch.bfloat16).contiguous()


_MAX_PREFILL_LOGITS_ELEMS = 1 << 27  # 128M float32 = 512 MiB cap per Q chunk

_MAX_PREFILL_LOGITS_ELEMS_SM10X = (
    1 << 31
)  # 2G float32 = 8 GiB cap on SM10x (eliminates 64K reuse chunk splits)


def _prefill_score_chunk_q(
    num_q: int,
    num_k: int,
    *,
    max_elems: int = _MAX_PREFILL_LOGITS_ELEMS,
    max_q_rows: Optional[int] = None,
) -> int:
    if num_q <= 0:
        return 1
    cap = num_q
    if num_k > 0 and num_q * num_k > max_elems:
        raw = max(256, max_elems // num_k)
        cap = min(cap, max(256, (raw // 256) * 256))
    if max_q_rows is not None and int(max_q_rows) > 0 and cap > int(max_q_rows):
        raw_rows = max(256, int(max_q_rows))
        cap = min(cap, max(256, (raw_rows // 256) * 256))
    return cap


def _score_mqa_logits_raw(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    w_fold: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    *,
    clean_logits: bool = False,
    pack_to_row_start: bool = False,
    out: Optional[torch.Tensor] = None,
    out_cols: Optional[int] = None,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    num_q = int(q_fp8.shape[0])
    num_heads = int(q_fp8.shape[1])
    num_k = int(k_fp8.shape[0])
    sm_major = get_sm(q_fp8.device)[0]
    if (
        out is None
        and out_cols is None
        and sm_major == 10
        and num_heads in (8, 32, 64)
        and deep_gemm is not None
    ):
        compressed_k = (
            int(max_seqlen_k)
            if (pack_to_row_start and (not clean_logits) and int(max_seqlen_k) > 0)
            else 0
        )
        if (not pack_to_row_start) or compressed_k > 0:
            fp8_fp4_mqa, get_mqa_meta, _, fp8_mqa = _get_dg_sm100_mqa_funcs()
            block_q = 128 // num_heads
            num_q_blocks = (num_q + block_q - 1) // block_q if num_q > 0 else 0
            if num_q > 0 and num_k > 0 and num_q_blocks <= 16384:
                if fp8_mqa is not None or (
                    fp8_fp4_mqa is not None and get_mqa_meta is not None
                ):
                    ks_c = ks if ks.is_contiguous() else ks.contiguous()
                    ke_c = ke if ke.is_contiguous() else ke.contiguous()
                    q_c = q_fp8 if q_fp8.is_contiguous() else q_fp8.contiguous()
                    k_c = k_fp8 if k_fp8.is_contiguous() else k_fp8.contiguous()
                    ks_f = k_scale if k_scale.is_contiguous() else k_scale.contiguous()
                    if fp8_mqa is not None:
                        w_c = w_fold if w_fold.stride(-1) == 1 else w_fold.contiguous()
                        return fp8_mqa(
                            q_c,
                            (k_c, ks_f),
                            w_c,
                            ks_c,
                            ke_c,
                            bool(clean_logits),
                            compressed_k,
                        )
                    assert fp8_fp4_mqa is not None and get_mqa_meta is not None
                    sched = get_mqa_meta(ks_c, ke_c, num_k, num_heads)
                    return fp8_fp4_mqa(
                        (q_c, None),
                        (k_c, ks_f),
                        w_fold,
                        ks_c,
                        ke_c,
                        bool(clean_logits),
                        compressed_k,
                        torch.float32,
                        sched,
                    )
    if (
        not pack_to_row_start
        and out is None
        and out_cols is None
        and sm_major == 9
        and num_heads in (32, 64)
        and deep_gemm is not None
    ):
        _, _, _, fp8_mqa = _get_dg_sm100_mqa_funcs()
        if fp8_mqa is not None:
            return fp8_mqa(
                q_fp8,
                (k_fp8, k_scale),
                w_fold,
                ks,
                ke,
                bool(clean_logits),
                0,
            )
    logits = legacy_fp8_mqa_logits(
        q_fp8,
        (k_fp8, k_scale),
        w_fold,
        ks,
        ke,
        clean_logits=bool(clean_logits),
        max_seqlen_k=0,
    )
    if pack_to_row_start:
        target_cols = (
            int(out_cols)
            if out_cols is not None
            else (
                int(max_seqlen_k)
                if int(max_seqlen_k) > 0
                else (int(out.shape[1]) if out is not None else num_k)
            )
        )
        packed = (
            out
            if out is not None
            else torch.empty(
                (num_q, target_cols), dtype=torch.float32, device=q_fp8.device
            )
        )
        if num_q > 0 and target_cols > 0:
            _indexer_pack_ragged_logits_kernel[(num_q, triton.cdiv(target_cols, 256))](
                logits,
                ks,
                ke,
                packed,
                num_q,
                num_k,
                logits.stride(0),
                packed.stride(0),
                target_cols,
                USE_KE_DIFF=True,
                BLOCK_N=256,
                num_warps=4,
            )
        return packed
    if out is not None:
        out[:, : logits.shape[1]].copy_(logits)
        return out
    return logits


@triton.jit(do_not_specialize=["num_rows", "idx_stride_m"])
def _indexer_add_ks_offset_inplace_kernel(
    idx_ptr,
    ks_ptr,
    num_rows,
    idx_stride_m,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= num_rows:
        return
    ks_v = tl.load(ks_ptr + pid).to(tl.int32)
    if ks_v == 0:
        return
    row_ptr = idx_ptr + pid * idx_stride_m
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, TOPK, BLOCK_K):
        cols = k0 + offs
        m = cols < TOPK
        v = tl.load(row_ptr + cols, mask=m, other=-1).to(tl.int32)
        v_out = tl.where(v >= 0, v + ks_v, -1)
        tl.store(row_ptr + cols, v_out, mask=m)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_k",
        "in_stride_m",
        "out_stride_m",
        "max_cols",
    ]
)
def _indexer_pack_ragged_logits_kernel(
    in_ptr,
    ks_ptr,
    rem_len_ptr,
    out_ptr,
    num_rows,
    num_k,
    in_stride_m,
    out_stride_m,
    max_cols,
    USE_KE_DIFF: tl.constexpr = False,
    BLOCK_N: tl.constexpr = 256,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if pid_m >= num_rows:
        return
    ks_v = tl.load(ks_ptr + pid_m).to(tl.int64)
    if USE_KE_DIFF:
        ke_v = tl.load(rem_len_ptr + pid_m).to(tl.int64)
        diff = ke_v - ks_v
        diff = tl.where(diff > 0, diff, 0)
        mc = max_cols.to(tl.int64)
        rem_len = tl.where(diff < mc, diff, mc)
    else:
        rem_len = tl.load(rem_len_ptr + pid_m).to(tl.int64)
    c0 = pid_n * BLOCK_N
    if c0 >= rem_len:
        return
    cols = c0 + tl.arange(0, BLOCK_N).to(tl.int64)
    src_cols = ks_v + cols
    valid = (cols < rem_len) & (src_cols >= 0) & (src_cols < num_k)
    vals = tl.load(
        in_ptr + pid_m * in_stride_m + src_cols,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    tl.store(out_ptr + pid_m * out_stride_m + cols, vals, mask=cols < rem_len)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_k",
        "in_stride_m",
        "out_stride_m",
    ]
)
def _indexer_mask_ragged_logits_kernel(
    in_ptr,
    ks_ptr,
    ke_ptr,
    rem_len_ptr,
    out_ptr,
    num_rows,
    num_k,
    in_stride_m,
    out_stride_m,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if pid_m >= num_rows:
        return
    c0 = pid_n * BLOCK_N
    if c0 >= num_k:
        return
    ks_v = tl.load(ks_ptr + pid_m).to(tl.int64)
    ke_v = tl.load(ke_ptr + pid_m).to(tl.int64)
    rem_len = tl.load(rem_len_ptr + pid_m).to(tl.int64)
    hi_v = tl.minimum(ke_v, ks_v + rem_len)
    cols = c0 + tl.arange(0, BLOCK_N).to(tl.int64)
    in_bounds = cols < num_k
    valid = in_bounds & (cols >= ks_v) & (cols < hi_v)
    vals = tl.load(
        in_ptr + pid_m * in_stride_m + cols,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    tl.store(
        out_ptr + pid_m * out_stride_m + cols,
        tl.where(valid, vals, -float("inf")),
        mask=in_bounds,
    )


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "k_eff",
        "vals_stride_m",
        "idx_stride_m",
        "out_stride_m",
    ]
)
def _indexer_finalize_small_topk_kernel(
    top_vals_ptr,
    top_idx_ptr,
    rem_len_ptr,
    out_ptr,
    num_rows,
    k_eff,
    vals_stride_m,
    idx_stride_m,
    out_stride_m,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    if pid_m >= num_rows:
        return
    rem_len = tl.load(rem_len_ptr + pid_m).to(tl.int32)
    out_row = out_ptr + pid_m * out_stride_m
    vals_row = top_vals_ptr + pid_m * vals_stride_m
    idx_row = top_idx_ptr + pid_m * idx_stride_m
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, TOPK, BLOCK_K):
        cols = k0 + offs
        m = cols < TOPK
        in_k = (cols < k_eff) & (cols < rem_len)
        tv = tl.load(vals_row + cols, mask=in_k, other=-float("inf")).to(tl.float32)
        ti = tl.load(idx_row + cols, mask=in_k, other=-1).to(tl.int32)
        valid = in_k & (tv > -float("inf")) & (tv == tv)
        tl.store(out_row + cols, tl.where(valid, ti, -1), mask=m)


def _add_ks_offset_inplace(
    out_buf: torch.Tensor, ks: torch.Tensor, num_rows: int, topk_i: int
) -> None:
    _indexer_add_ks_offset_inplace_kernel[(num_rows,)](
        out_buf, ks, num_rows, out_buf.stride(0), TOPK=topk_i, BLOCK_K=256, num_warps=4
    )


def _run_sm10x_zero_offset_topk(
    logits: torch.Tensor,
    remote_lens: torch.Tensor,
    out_buf: torch.Tensor,
    topk_i: int,
    num_k: int,
    topk_workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dispatch zero-offset SM10x top-k directly to ``rtp_llm_ops.topk_v3``."""
    rl_c = remote_lens if remote_lens.is_contiguous() else remote_lens.contiguous()
    ws = _get_sm10x_topk_v3_workspace(logits.device, topk_workspace)
    rtp_llm_ops.topk_v3(logits, rl_c, out_buf, ws, topk_i, int(num_k))
    return out_buf


def _select_remote_topk(
    logits: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    remote_lens: torch.Tensor,
    topk: int,
    *,
    out: Optional[torch.Tensor] = None,
    topk_workspace: Optional[torch.Tensor] = None,
    ks_is_zero: bool = False,
) -> torch.Tensor:
    num_q, num_k = int(logits.shape[0]), int(logits.shape[1])
    topk_i = int(topk)

    def _get_out() -> torch.Tensor:
        return (
            out
            if out is not None
            else torch.empty((num_q, topk_i), dtype=torch.int32, device=logits.device)
        )

    if num_q == 0:
        return _get_out()

    if is_sm12x(logits.device):
        if topk_i in (512, 1024, 2048) and _RTP_DSV4_PERSISTENT_TOPK is not None:
            packed_cols = max(16, _align_up(num_k, 16))
            packed = torch.empty(
                (num_q, packed_cols), dtype=torch.float32, device=logits.device
            )
            if num_k > 0:
                _indexer_pack_ragged_logits_kernel[(num_q, triton.cdiv(num_k, 256))](
                    logits,
                    ks,
                    remote_lens,
                    packed,
                    num_q,
                    num_k,
                    logits.stride(0),
                    packed.stride(0),
                    0,
                    USE_KE_DIFF=False,
                    BLOCK_N=256,
                    num_warps=4,
                )
            out_buf = _get_out()
            rl_c = (
                remote_lens if remote_lens.is_contiguous() else remote_lens.contiguous()
            )
            ws = (
                topk_workspace
                if topk_workspace is not None
                else _get_sm120_topk_workspace(logits.device, num_rows=num_q)
            )
            rtp_llm_ops.dsv4_persistent_topk(
                packed, rl_c, out_buf, ws, topk_i, packed_cols
            )
            _add_ks_offset_inplace(out_buf, ks, num_q, topk_i)
            return out_buf
    else:
        if (
            ks_is_zero
            and topk_i in (512, 1024, 2048)
            and num_k > 0
            and _can_use_sm10x_topk_v3(logits.device)
        ):
            return _run_sm10x_zero_offset_topk(
                logits,
                remote_lens,
                _get_out(),
                topk_i,
                num_k,
                topk_workspace=topk_workspace,
            )
        if topk_i == 2048:
            if out is not None:
                rtp_llm_ops.fast_topk_transform_ragged_fused(
                    logits, remote_lens, out, ks, ks
                )
                return out
            return fast_topk_transform_ragged_fused(
                score=logits,
                lengths=remote_lens,
                topk_indices_offset=ks,
                topk=2048,
                row_starts=ks,
            )
        if topk_i in (512, 1024) and _RTP_FAST_TOPK_V2_VARIABLE is not None:
            out_buf = _get_out()
            rtp_llm_ops.fast_topk_v2_variable(logits, out_buf, remote_lens, ks, topk_i)
            _add_ks_offset_inplace(out_buf, ks, num_q, topk_i)
            return out_buf

    out_buf = _get_out()
    k_eff = min(topk_i, num_k)
    block_k = min(256, max(64, _align_up(topk_i, 64)))
    if k_eff <= 0:
        _indexer_finalize_small_topk_kernel[(num_q,)](
            logits,
            ks,
            remote_lens,
            out_buf,
            num_q,
            0,
            0,
            0,
            out_buf.stride(0),
            TOPK=topk_i,
            BLOCK_K=block_k,
            num_warps=2,
        )
        return out_buf

    masked = torch.empty((num_q, num_k), dtype=torch.float32, device=logits.device)
    _indexer_mask_ragged_logits_kernel[(num_q, triton.cdiv(num_k, 256))](
        logits,
        ks,
        ke,
        remote_lens,
        masked,
        num_q,
        num_k,
        logits.stride(0),
        masked.stride(0),
        BLOCK_N=256,
        num_warps=4,
    )
    top_vals, top_idx = torch.topk(masked, k=k_eff, dim=-1)
    _indexer_finalize_small_topk_kernel[(num_q,)](
        top_vals,
        top_idx,
        remote_lens,
        out_buf,
        num_q,
        k_eff,
        top_vals.stride(0),
        top_idx.stride(0),
        out_buf.stride(0),
        TOPK=topk_i,
        BLOCK_K=block_k,
        num_warps=2,
    )
    return out_buf


def _score_and_select_remote_topk_impl(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    w_fold: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    remote_lens: torch.Tensor,
    topk: int,
    *,
    score_chunk_q: Optional[int] = None,
    ks_is_zero: bool = False,
    max_doc_kv: int = 0,
    allow_doc_relative: bool = False,
) -> Tuple[torch.Tensor, bool]:
    num_q = int(q_fp8.shape[0])
    num_k = int(k_fp8.shape[0])
    num_heads = int(q_fp8.shape[1])
    topk_i = int(topk)
    is_sm10x_dev = (get_sm(q_fp8.device)[0] == 10) and (not is_sm12x(q_fp8.device))

    def _resolve_chunk_q(cols: int, max_elems: int, max_rows: Optional[int]) -> int:
        if score_chunk_q is not None and int(score_chunk_q) > 0:
            return int(score_chunk_q)
        return _prefill_score_chunk_q(
            num_q, cols, max_elems=max_elems, max_q_rows=max_rows
        )

    def _run_chunked(
        step_q: int,
        run_fn,
    ) -> torch.Tensor:
        top_remote = torch.empty(
            (num_q, topk_i), dtype=torch.int32, device=q_fp8.device
        )
        for q0 in range(0, num_q, step_q):
            q1 = min(num_q, q0 + step_q)
            run_fn(q0, q1, top_remote[q0:q1])
        return top_remote

    use_sm10x_multidoc_compressed = (
        (not ks_is_zero)
        and is_sm10x_dev
        and 0 < int(max_doc_kv) < num_k
        and topk_i in (512, 1024, 2048)
        and num_heads in (8, 32, 64)
        and deep_gemm is not None
        and _can_use_sm10x_topk_v3(q_fp8.device)
    )
    if use_sm10x_multidoc_compressed:
        comp_k = int(max_doc_kv)
        chunk_q_md = _resolve_chunk_q(
            comp_k, _MAX_PREFILL_LOGITS_ELEMS_SM10X, 16384 * (128 // num_heads)
        )
        ws_v3 = _get_sm10x_topk_v3_workspace(q_fp8.device)

        def _step_md(q0: int, q1: int, out_c: torch.Tensor) -> None:
            ks_c, ke_c, rl_c = ks[q0:q1], ke[q0:q1], remote_lens[q0:q1]
            logits_c = _score_mqa_logits_raw(
                q_fp8[q0:q1],
                k_fp8,
                k_scale,
                w_fold[q0:q1],
                ks_c,
                ke_c,
                clean_logits=False,
                pack_to_row_start=True,
                max_seqlen_k=comp_k,
            )
            rl_contig = rl_c if rl_c.is_contiguous() else rl_c.contiguous()
            rtp_llm_ops.topk_v3(
                logits_c, rl_contig, out_c, ws_v3, topk_i, int(logits_c.size(1))
            )
            if not allow_doc_relative:
                _add_ks_offset_inplace(out_c, ks_c, q1 - q0, topk_i)

        return _run_chunked(chunk_q_md, _step_md), bool(allow_doc_relative)

    chunk_q = _resolve_chunk_q(
        num_k,
        _MAX_PREFILL_LOGITS_ELEMS_SM10X if is_sm10x_dev else _MAX_PREFILL_LOGITS_ELEMS,
        (16384 * (128 // num_heads)) if is_sm10x_dev else None,
    )

    if (
        is_sm12x(q_fp8.device)
        and topk_i in (512, 1024, 2048)
        and _RTP_DSV4_PERSISTENT_TOPK is not None
    ):
        max_rows = min(num_q, chunk_q)
        logits_cols = max(16, _align_up(num_k, 16))
        logits_buf = torch.empty(
            (max_rows, logits_cols), dtype=torch.float32, device=q_fp8.device
        )
        ws = _get_sm120_topk_workspace(q_fp8.device, num_rows=max_rows)

        def _step_sm120(q0: int, q1: int, out_c: torch.Tensor) -> None:
            m_c = q1 - q0
            ks_c, ke_c, rl_c = ks[q0:q1], ke[q0:q1], remote_lens[q0:q1]
            rl_c = rl_c if rl_c.is_contiguous() else rl_c.contiguous()
            logits_c = logits_buf[:m_c]
            _score_mqa_logits_raw(
                q_fp8[q0:q1],
                k_fp8,
                k_scale,
                w_fold[q0:q1],
                ks_c,
                ke_c,
                clean_logits=False,
                pack_to_row_start=True,
                out=logits_c,
                out_cols=logits_cols,
            )
            rtp_llm_ops.dsv4_persistent_topk(
                logits_c, rl_c, out_c, ws, topk_i, logits_cols
            )
            if not allow_doc_relative:
                _add_ks_offset_inplace(out_c, ks_c, m_c, topk_i)

        return _run_chunked(chunk_q, _step_sm120), bool(allow_doc_relative)

    if chunk_q >= num_q:
        logits = _score_mqa_logits_raw(
            q_fp8, k_fp8, k_scale, w_fold, ks, ke, clean_logits=False
        )
        return (
            _select_remote_topk(
                logits, ks, ke, remote_lens, topk_i, ks_is_zero=ks_is_zero
            ),
            bool(ks_is_zero),
        )

    use_sm10x_v3 = (
        ks_is_zero
        and topk_i in (512, 1024, 2048)
        and num_k > 0
        and _can_use_sm10x_topk_v3(q_fp8.device)
    )
    ws_v3 = _get_sm10x_topk_v3_workspace(q_fp8.device) if use_sm10x_v3 else None

    def _step_generic(q0: int, q1: int, out_c: torch.Tensor) -> None:
        ks_c, ke_c, rl_c = ks[q0:q1], ke[q0:q1], remote_lens[q0:q1]
        logits_c = _score_mqa_logits_raw(
            q_fp8[q0:q1], k_fp8, k_scale, w_fold[q0:q1], ks_c, ke_c, clean_logits=False
        )
        if use_sm10x_v3 and ws_v3 is not None and int(logits_c.size(1)) > 0:
            rl_contig = rl_c if rl_c.is_contiguous() else rl_c.contiguous()
            rtp_llm_ops.topk_v3(
                logits_c, rl_contig, out_c, ws_v3, topk_i, int(logits_c.size(1))
            )
        elif not is_sm12x(q_fp8.device) and topk_i == 2048:
            rtp_llm_ops.fast_topk_transform_ragged_fused(
                logits_c, rl_c, out_c, ks_c, ks_c
            )
        else:
            _select_remote_topk(
                logits_c, ks_c, ke_c, rl_c, topk_i, out=out_c, ks_is_zero=ks_is_zero
            )

    return _run_chunked(chunk_q, _step_generic), bool(ks_is_zero)


@triton.jit(do_not_specialize=["num_tokens", "gates_stride_t"])
def _flashindexer_bias_topk_indices_kernel(
    gates_ptr,
    bias_ptr,
    top_idx_ptr,
    top_gates_ptr,
    num_tokens,
    gates_stride_t,
    NH: tl.constexpr,
    NH_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = offs_m < num_tokens
    offs_n = tl.arange(0, NH_PAD).to(tl.int64)
    n_mask = offs_n < NH

    gates = tl.load(
        gates_ptr + offs_m[:, None] * gates_stride_t + offs_n[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    cur = tl.where(n_mask[None, :], gates + bias, -float("inf"))

    for i in range(TOPK):
        idx = tl.argmax(cur, axis=1).to(tl.int32)
        sel_mask = offs_n[None, :] == idx[:, None]
        cur = tl.where(sel_mask, -float("inf"), cur)
        gate_at = tl.sum(tl.where(sel_mask, gates, 0.0), axis=1)
        tl.store(top_idx_ptr + offs_m * TOPK + i, idx, mask=m_mask)
        tl.store(top_gates_ptr + offs_m * TOPK + i, gate_at, mask=m_mask)


def _compute_flashindexer_gates_f32(
    hidden_bf16: torch.Tensor,
    gate_bf16: torch.Tensor,
) -> torch.Tensor:
    """Compute ``hidden_bf16 @ gate_bf16.T`` in FP32 using cuBLASLt when available."""
    num_tokens = int(hidden_bf16.shape[0])
    num_heads = int(gate_bf16.shape[0])
    hidden_dim = int(hidden_bf16.shape[-1])
    _, _, cublaslt_nt, _ = _get_dg_sm100_mqa_funcs()
    if (
        cublaslt_nt is not None
        and hidden_bf16.is_cuda
        and hidden_bf16.is_contiguous()
        and gate_bf16.is_contiguous()
        and (num_heads % 8 == 0)
        and (hidden_dim % 8 == 0)
    ):
        gates_f32 = torch.empty(
            (num_tokens, num_heads), dtype=torch.float32, device=hidden_bf16.device
        )
        cublaslt_nt(hidden_bf16, gate_bf16, gates_f32)
        return gates_f32
    return F.linear(hidden_bf16, gate_bf16).to(torch.float32)


def flashindexer_select_indices(
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
    topk_heads: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FlashIndexer top-k head indices ``[T, K]`` int32 and gate weights ``[T, K]`` fp32."""
    num_tokens = int(hidden.shape[0])
    num_heads = int(gate_weight.shape[0])
    topk_i = int(topk_heads)
    if topk_i <= 0 or topk_i > num_heads:
        raise ValueError(
            f"flashindexer topk_heads={topk_i} out of range [1, {num_heads}]"
        )
    if num_tokens == 0:
        return (
            torch.empty((0, topk_i), dtype=torch.int32, device=hidden.device),
            torch.empty((0, topk_i), dtype=torch.float32, device=hidden.device),
        )
    hidden_bf16 = (
        hidden if hidden.dtype == torch.bfloat16 else hidden.to(torch.bfloat16)
    )
    if hidden_bf16.stride(-1) != 1:
        hidden_bf16 = hidden_bf16.contiguous()
    gate_bf16 = (
        gate_weight
        if (gate_weight.dtype == torch.bfloat16 and gate_weight.is_contiguous())
        else gate_weight.to(torch.bfloat16).contiguous()
    )
    bias_f32 = (
        bias
        if (bias.dtype == torch.float32 and bias.is_contiguous())
        else bias.to(torch.float32).contiguous()
    )
    gates_f32 = _compute_flashindexer_gates_f32(hidden_bf16, gate_bf16)
    top_idx = torch.empty((num_tokens, topk_i), dtype=torch.int32, device=hidden.device)
    top_gates = torch.empty(
        (num_tokens, topk_i), dtype=torch.float32, device=hidden.device
    )
    block_m = 64
    nh_pad = max(16, triton.next_power_of_2(num_heads))
    _flashindexer_bias_topk_indices_kernel[(triton.cdiv(num_tokens, block_m),)](
        gates_f32,
        bias_f32,
        top_idx,
        top_gates,
        num_tokens,
        int(gates_f32.stride(0)),
        NH=num_heads,
        NH_PAD=nh_pad,
        TOPK=topk_i,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return top_idx, top_gates


def flashindexer_select_heads_ref(
    q: torch.Tensor,
    weights: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
    topk_heads: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch FlashIndexer dynamic top-k head selection for prefill."""
    num_tokens = int(q.shape[0])
    if num_tokens == 0:
        return (
            torch.empty(
                (0, int(topk_heads), int(q.shape[2])), dtype=q.dtype, device=q.device
            ),
            torch.empty((0, int(topk_heads)), dtype=torch.float32, device=q.device),
        )
    gates = F.linear(hidden.to(torch.float32), gate_weight.to(torch.float32))
    scores = gates + bias.to(torch.float32).unsqueeze(0)
    top_idx = torch.topk(scores, k=int(topk_heads), dim=-1).indices
    row_idx = torch.arange(num_tokens, device=q.device).unsqueeze(1)
    q_sel = q[row_idx, top_idx]
    w_sel = weights.to(torch.float32)[row_idx, top_idx] * gates[row_idx, top_idx]
    return q_sel.contiguous(), w_sel.contiguous()
