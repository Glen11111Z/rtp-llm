"""Hy4-flash engram UVA host-table lookup (CUDA-graph-safe row gather & fused hash+norm)."""

import weakref
from typing import Optional

import torch
from rtp_llm.models_py.modules.hy4flash._utils import _HAS_TRITON, _next_pow2

if _HAS_TRITON:
    import triton
    import triton.language as tl


class _UvaArrayInterface:
    def __init__(self, tensor, pointer, typestr, element_size):
        self.__cuda_array_interface__ = {
            "shape": tuple(tensor.shape),
            "strides": tuple(s * element_size for s in tensor.stride()),
            "typestr": typestr,
            "data": (pointer, False),
            "version": 3,
        }


def register_host_tensor(tensor, device, typestr):
    from cuda.bindings import runtime

    if tensor.device.type != "cpu":
        raise RuntimeError(
            "HY4_ENGRAM_UVA_HOST_ONLY: register_host_tensor got a "
            f"{tensor.device.type} tensor; the engram table must stay on the host"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(
            "HY4_ENGRAM_UVA_CONTIGUOUS: register_host_tensor requires a "
            f"contiguous tensor, got strides={tuple(tensor.stride())}"
        )
    pointer = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    with torch.cuda.device(device):
        (result,) = runtime.cudaHostRegister(pointer, nbytes, 3)  # Portable | Mapped
        if int(result) != 0:
            raise RuntimeError(
                f"HY4_ENGRAM_UVA_REGISTER: cudaHostRegister({nbytes} bytes) failed with {result}"
            )
        (result, device_pointer) = runtime.cudaHostGetDevicePointer(pointer, 0)
        if int(result) != 0:
            _safe_unregister(runtime, pointer)
            raise RuntimeError(
                f"HY4_ENGRAM_UVA_POINTER: cudaHostGetDevicePointer failed with {result}"
            )
    try:
        view = torch.as_tensor(
            _UvaArrayInterface(tensor, device_pointer, typestr, tensor.element_size()),
            device=device,
        )
    except Exception:
        _safe_unregister(runtime, pointer)
        raise
    return view, weakref.finalize(view, lambda: _safe_unregister(runtime, pointer))


def _safe_unregister(runtime, pointer):
    try:
        (result,) = runtime.cudaHostUnregister(pointer)
        if int(result) != 0:
            import logging

            logging.getLogger(__name__).warning(
                "HY4_ENGRAM_UVA_UNREGISTER failed with %s", result
            )
    except Exception as e:  # pragma: no cover - teardown paths
        import logging

        logging.getLogger(__name__).warning(
            "HY4_ENGRAM_UVA_UNREGISTER raised %s: %s", type(e).__name__, e
        )


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "rows",
            "row_lo",
            "row_hi",
            "ids_stride_t",
            "ids_stride_h",
        ]
    )
    def _lookup_host_kernel(
        weight,
        scales,
        indices,
        output,
        rows,
        row_lo,
        row_hi,
        ids_stride_t,
        ids_stride_h,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        GRID: tl.constexpr,
    ):
        """Grid-stride row gather: for flat row r = token*HEADS + head, load
        ``indices[token, head]`` (a GLOBAL table id), gather the FP8 row at
        UVA host address ``weight + (index - row_lo) * DIM`` when the id is
        inside this rank's window [row_lo, row_hi), dequant
        ``q * scales[index - row_lo]`` (fp32), store bf16 to
        ``output[token, head, :]`` with -0 normalization."""
        columns = tl.arange(0, BLOCK_D)
        col_ok = columns < DIM
        for base in tl.range(tl.program_id(0) * BLOCK_R, rows, GRID * BLOCK_R):
            row = base + tl.arange(0, BLOCK_R)
            token = row // HEADS
            head = row % HEADS
            index = tl.load(
                indices + token.to(tl.int64) * ids_stride_t + head * ids_stride_h,
                row < rows,
                other=-1,
            ).to(tl.int64)
            owned = (row < rows) & (index >= row_lo) & (index < row_hi)
            local = tl.where(owned, index - row_lo, 0)
            raw = tl.load(
                weight + local[:, None] * DIM + columns[None, :],
                owned[:, None] & col_ok[None, :],
                other=0,
            )
            value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = tl.load(scales + local, owned, other=0.0)
            gathered = (value * scale[:, None]).to(tl.bfloat16)
            gathered = tl.where(owned[:, None], gathered, 0.0)
            gathered = tl.where(gathered == 0.0, 0.0, gathered)
            tl.store(
                output + row.to(tl.int64)[:, None] * DIM + columns[None, :],
                gathered,
                (row < rows)[:, None] & col_ok[None, :],
            )

    @triton.jit
    def _compress_tok(tok, lookup_ptr, TABLE_SIZE, pad_c):
        idx = tl.where(tok < 0, tok + TABLE_SIZE, tok)
        idx = tl.where((idx >= 0) & (idx < TABLE_SIZE), idx, 0)
        return tl.where(tok < TABLE_SIZE, tl.load(lookup_ptr + idx).to(tl.int64), pad_c)

    @triton.jit
    def _dedup_local_idx(mix, mod, off, row_lo, row_hi):
        rem = mix % mod
        rem = tl.where((rem != 0) & ((rem < 0) != (mod < 0)), rem + mod, rem)
        gid = rem + off
        owned = (gid >= row_lo) & (gid < row_hi)
        return owned, tl.where(owned, gid - row_lo, 0)

    @triton.jit
    def _dedup_dequant_store(
        raw,
        scale,
        owned,
        hw,
        out_ptr,
        out_base,
        col_ok,
        eps,
        DIM: tl.constexpr,
        APPLY_NORM: tl.constexpr,
    ):
        g = (raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale[:, None]).to(
            tl.bfloat16
        )
        g = tl.where(owned[:, None], g, 0.0)
        g = tl.where(g == 0.0, 0.0, g)
        if APPLY_NORM:
            x = tl.where(col_ok[None, :], g.to(tl.float32), 0.0)
            inv = tl.rsqrt(tl.sum(x * x, axis=1) / DIM + eps)
            tl.store(
                out_ptr + out_base,
                (x * inv[:, None] * hw).to(out_ptr.dtype.element_ty),
                mask=col_ok[None, :],
            )
        else:
            tl.store(
                out_ptr + out_base, g.to(out_ptr.dtype.element_ty), mask=col_ok[None, :]
            )

    @triton.jit
    def _hash_lookup_norm_one(
        pid_t,
        pid_h,
        tok_ptr,
        lookup_ptr,
        mult_ptr,
        mod_ptr,
        off_ptr,
        pad_ptr,
        weight_ptr,
        scales_ptr,
        head_norm_w_ptr,
        out_ptr,
        TABLE_SIZE,
        row_lo,
        row_hi,
        eps,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_NORM: tl.constexpr = True,
    ):
        target_order = (pid_h // N_HEAD_PER) + 2
        pad_c = tl.load(pad_ptr).to(tl.int64)
        c0 = _compress_tok(
            tl.load(tok_ptr + pid_t * MAX_NGRAM).to(tl.int64),
            lookup_ptr,
            TABLE_SIZE,
            pad_c,
        )
        mix = c0 * tl.load(mult_ptr).to(tl.int64)
        for k in tl.static_range(1, MAX_NGRAM):
            if k < target_order:
                ck = _compress_tok(
                    tl.load(tok_ptr + pid_t * MAX_NGRAM + k).to(tl.int64),
                    lookup_ptr,
                    TABLE_SIZE,
                    pad_c,
                )
                mix = mix ^ (ck * tl.load(mult_ptr + k).to(tl.int64))

        owned, local = _dedup_local_idx(
            mix,
            tl.load(mod_ptr + pid_h).to(tl.int64),
            tl.load(off_ptr + pid_h).to(tl.int64),
            row_lo,
            row_hi,
        )
        cols = tl.arange(0, BLOCK_D)
        col_ok = cols < DIM
        raw = tl.load(
            weight_ptr + local * DIM + cols,
            mask=owned & col_ok,
            other=0,
            eviction_policy="evict_first",
        )
        scale = tl.load(
            scales_ptr + local, mask=owned, other=0.0, eviction_policy="evict_first"
        )
        gathered = (raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale).to(
            tl.bfloat16
        )
        gathered = tl.where(owned, gathered, 0.0)
        gathered = tl.where(gathered == 0.0, 0.0, gathered)
        if APPLY_NORM:
            x = tl.where(col_ok, gathered.to(tl.float32), 0.0)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + eps)
            w = tl.load(
                head_norm_w_ptr + pid_h * DIM + cols, mask=col_ok, other=0.0
            ).to(tl.float32)
            out_v = (x * inv * w).to(out_ptr.dtype.element_ty)
        else:
            out_v = gathered.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + (pid_t * HEADS + pid_h) * DIM + cols, out_v, mask=col_ok)

    @triton.jit(do_not_specialize=["TABLE_SIZE", "row_lo", "row_hi", "eps"])
    def _hash_lookup_norm_kernel(
        tok_ptr,
        lookup_ptr,
        mult_ptr,
        mod_ptr,
        off_ptr,
        pad_ptr,
        weight_ptr,
        scales_ptr,
        head_norm_w_ptr,
        out_ptr,
        TABLE_SIZE,
        row_lo,
        row_hi,
        eps,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_NORM: tl.constexpr = True,
    ):
        _hash_lookup_norm_one(
            tl.program_id(0).to(tl.int64),
            tl.program_id(1).to(tl.int64),
            tok_ptr,
            lookup_ptr,
            mult_ptr,
            mod_ptr,
            off_ptr,
            pad_ptr,
            weight_ptr,
            scales_ptr,
            head_norm_w_ptr,
            out_ptr,
            TABLE_SIZE,
            row_lo,
            row_hi,
            eps,
            MAX_NGRAM=MAX_NGRAM,
            N_HEAD_PER=N_HEAD_PER,
            HEADS=HEADS,
            DIM=DIM,
            BLOCK_D=BLOCK_D,
            APPLY_NORM=APPLY_NORM,
        )

    @triton.jit(
        do_not_specialize=["TABLE_SIZE", "row_lo", "row_hi", "eps", "TOTAL_ROWS"]
    )
    def _hash_lookup_norm_grid_kernel(
        tok_ptr,
        lookup_ptr,
        mult_ptr,
        mod_ptr,
        off_ptr,
        pad_ptr,
        weight_ptr,
        scales_ptr,
        head_norm_w_ptr,
        out_ptr,
        TABLE_SIZE,
        row_lo,
        row_hi,
        eps,
        TOTAL_ROWS,
        MAX_NGRAM: tl.constexpr,
        N_HEAD_PER: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_NORM: tl.constexpr = True,
        TOKEN_DEDUP: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        if TOKEN_DEDUP:
            cols = tl.arange(0, BLOCK_D)
            col_ok = cols < DIM
            T = TOTAL_ROWS // 16
            pad_c = tl.load(pad_ptr).to(tl.int64)
            m0 = tl.load(mult_ptr).to(tl.int64)
            m1 = tl.load(mult_ptr + 1).to(tl.int64)
            m2 = tl.load(mult_ptr + 2).to(tl.int64)
            h0, h1 = tl.arange(0, 8), 8 + tl.arange(0, 8)
            mod0, off0 = tl.load(mod_ptr + h0).to(tl.int64), tl.load(off_ptr + h0).to(
                tl.int64
            )
            mod1, off1 = tl.load(mod_ptr + h1).to(tl.int64), tl.load(off_ptr + h1).to(
                tl.int64
            )
            if APPLY_NORM:
                hw0 = tl.load(
                    head_norm_w_ptr + h0[:, None] * DIM + cols[None, :],
                    mask=col_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                hw1 = tl.load(
                    head_norm_w_ptr + h1[:, None] * DIM + cols[None, :],
                    mask=col_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                hw0 = 0.0
                hw1 = 0.0
            for t in tl.range(pid, T, n_ctas):
                t64 = t.to(tl.int64)
                c0 = _compress_tok(
                    tl.load(tok_ptr + t64 * 3).to(tl.int64),
                    lookup_ptr,
                    TABLE_SIZE,
                    pad_c,
                )
                c1 = _compress_tok(
                    tl.load(tok_ptr + t64 * 3 + 1).to(tl.int64),
                    lookup_ptr,
                    TABLE_SIZE,
                    pad_c,
                )
                c2 = _compress_tok(
                    tl.load(tok_ptr + t64 * 3 + 2).to(tl.int64),
                    lookup_ptr,
                    TABLE_SIZE,
                    pad_c,
                )
                mix2 = (c0 * m0) ^ (c1 * m1)
                mix3 = mix2 ^ (c2 * m2)
                owned0, local0 = _dedup_local_idx(mix2, mod0, off0, row_lo, row_hi)
                owned1, local1 = _dedup_local_idx(mix3, mod1, off1, row_lo, row_hi)
                raw0 = tl.load(
                    weight_ptr + local0[:, None] * DIM + cols[None, :],
                    mask=owned0[:, None] & col_ok[None, :],
                    other=0,
                    cache_modifier=".cg",
                )
                scale0 = tl.load(
                    scales_ptr + local0, mask=owned0, other=0.0, cache_modifier=".cg"
                )
                raw1 = tl.load(
                    weight_ptr + local1[:, None] * DIM + cols[None, :],
                    mask=owned1[:, None] & col_ok[None, :],
                    other=0,
                    cache_modifier=".cg",
                )
                scale1 = tl.load(
                    scales_ptr + local1, mask=owned1, other=0.0, cache_modifier=".cg"
                )
                _dedup_dequant_store(
                    raw0,
                    scale0,
                    owned0,
                    hw0,
                    out_ptr,
                    (t64 * 16 + h0[:, None]) * DIM + cols[None, :],
                    col_ok,
                    eps,
                    DIM,
                    APPLY_NORM,
                )
                _dedup_dequant_store(
                    raw1,
                    scale1,
                    owned1,
                    hw1,
                    out_ptr,
                    (t64 * 16 + h1[:, None]) * DIM + cols[None, :],
                    col_ok,
                    eps,
                    DIM,
                    APPLY_NORM,
                )
        else:
            for row in tl.range(pid, TOTAL_ROWS, n_ctas):
                _hash_lookup_norm_one(
                    (row // HEADS).to(tl.int64),
                    (row % HEADS).to(tl.int64),
                    tok_ptr,
                    lookup_ptr,
                    mult_ptr,
                    mod_ptr,
                    off_ptr,
                    pad_ptr,
                    weight_ptr,
                    scales_ptr,
                    head_norm_w_ptr,
                    out_ptr,
                    TABLE_SIZE,
                    row_lo,
                    row_hi,
                    eps,
                    MAX_NGRAM=MAX_NGRAM,
                    N_HEAD_PER=N_HEAD_PER,
                    HEADS=HEADS,
                    DIM=DIM,
                    BLOCK_D=BLOCK_D,
                    APPLY_NORM=APPLY_NORM,
                )


def lookup_host_rows(
    weight_uva, scales_uva, indices, num_sms, head_dim: int, row_lo=0, row_hi=None
):
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_ENGRAM_UVA_TRITON: triton is unavailable; the CUDA engram lookup requires it"
        )
    local_rows = int(weight_uva.shape[0])
    row_lo = int(row_lo)
    row_hi = local_rows + row_lo if row_hi is None else int(row_hi)
    if not 0 <= row_lo <= row_hi or row_hi - row_lo > local_rows:
        raise RuntimeError(
            f"HY4_ENGRAM_UVA_WINDOW: the row window [{row_lo}, {row_hi}) does "
            f"not fit the registered table of {local_rows} rows"
        )
    tokens, heads = indices.shape
    output = torch.empty(
        (tokens, heads, head_dim), dtype=torch.bfloat16, device=indices.device
    )
    rows = tokens * heads
    if not rows:
        return output
    block_d = _next_pow2(max(head_dim, 2))
    if rows <= num_sms * 2:
        block_r, grid, num_warps = 1, min(rows, num_sms), (1 if block_d <= 128 else 4)
    else:
        block_r, grid, num_warps = 16, min(triton.cdiv(rows, 16), num_sms), 4
    _lookup_host_kernel[(grid,)](
        weight_uva,
        scales_uva,
        indices,
        output,
        rows,
        row_lo,
        row_hi,
        indices.stride(0),
        indices.stride(1),
        HEADS=heads,
        DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        GRID=grid,
        num_warps=num_warps,
    )
    return output


def lookup_hash_and_norm(
    ngram_tokens: torch.Tensor,
    lookup_table: torch.Tensor,
    multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    pad_compressed: torch.Tensor,
    weight_uva: torch.Tensor,
    scales_uva: torch.Tensor,
    head_norms_w: torch.Tensor,
    *,
    max_ngram: int,
    n_head_per_ngram: int,
    head_dim: int,
    eps: float,
    out_dtype: torch.dtype,
    row_lo: int = 0,
    row_hi: int = 0,
    apply_norm: bool = True,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_ENGRAM_UVA_TRITON: triton is unavailable; the CUDA engram lookup requires it"
        )
    flat_tok = ngram_tokens.reshape(-1, max_ngram).contiguous()
    T = int(flat_tok.shape[0])
    n_heads = (max_ngram - 1) * n_head_per_ngram
    out = torch.empty((T, n_heads * head_dim), dtype=out_dtype, device=flat_tok.device)
    if T == 0:
        return out
    block_d = _next_pow2(max(head_dim, 16))
    num_warps = 1 if block_d <= 128 else 4
    total_rows = T * n_heads
    common_args = (
        flat_tok,
        lookup_table.contiguous(),
        multipliers.contiguous(),
        head_vocab_sizes.contiguous(),
        offsets.contiguous(),
        pad_compressed.reshape(-1),
        weight_uva,
        scales_uva,
        head_norms_w,
        out,
        int(lookup_table.shape[0]),
        int(row_lo),
        int(row_hi),
        float(eps),
    )
    common_kw = dict(
        MAX_NGRAM=max_ngram,
        N_HEAD_PER=n_head_per_ngram,
        HEADS=n_heads,
        DIM=head_dim,
        BLOCK_D=block_d,
        APPLY_NORM=apply_norm,
    )
    if max_ctas is not None and max_ctas > 0 and total_rows > max_ctas:
        token_dedup = (
            block_d == 128
            and n_heads == 16
            and n_head_per_ngram == 8
            and max_ngram == 3
        )
        _hash_lookup_norm_grid_kernel[(max_ctas,)](
            *common_args,
            total_rows,
            TOKEN_DEDUP=token_dedup,
            num_warps=8 if token_dedup else num_warps,
            **common_kw,
        )
    else:
        _hash_lookup_norm_kernel[(T, n_heads)](
            *common_args, num_warps=num_warps, **common_kw
        )
    return out
