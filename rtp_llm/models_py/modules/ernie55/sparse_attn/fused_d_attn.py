"""ERNIE-5.5 D-layer fused paged and standalone attention kernels & module."""

from __future__ import annotations

import weakref
from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.modules.ernie55.args import is_sm103_device as _is_sm103
from rtp_llm.models_py.modules.ernie55.args import rope_table_len as _rope_table_len
from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
    ErnieFp8Linear,
    ErnieMergedFp8Linear,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    fp8_group_quant_1x128,
    fused_rmsnorm_fp8_quant_1x128,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    D_KV_TAG,
    INDEXER_KV_TAG,
    fused_indexer_pool_views,
    fused_typed_pool_2d,
    pool_geometry_for_tag,
)
from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_paged import (
    _indexer_sp64_offsets_jit,
    ernie_d_indexer_fused_ln_rope_had_quant_cache,
    ernie_d_paged_fp8_indexer,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
    _bf16_64_load_u8,
    _d_kv_store_416,
    _nvfp4_load_unpack_512,
    _nvfp4_load_unpack_dequant_only_512,
    fp8_group128_ue8m0_qdq,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.sparse_mla_dispatch import (
    d_absorb_q,
    d_project_v,
    ernie_d_sparse_attn,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.step_meta import (
    ErnieAttnStepMeta,
    _build_sm103_n_chunks,
    _forward_sm103_n_chunked,
    _get_cp_async_workspace,
    _get_or_build_hadamard_128_bf16,
    _get_or_build_rope_freqs_ri,
    _init_vha_mix,
    _linear_prequant_scale_dtype,
    _linear_scale_ue8m0,
    _make_weight_ops,
    _run_linear_maybe_prequant,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    ernie_vha_sigmoid_gate_mul_fp8_quant,
)


@triton.jit
def _d_fp8_store_656_raw_jit(q_u8_flat, fp8_scale, k_pe_rot, dst_u8):
    tl.store(dst_u8 + tl.arange(0, 512), q_u8_flat)
    tl.store(dst_u8.to(tl.pointer_type(tl.float32)) + 128 + tl.arange(0, 4), fp8_scale)
    tl.store(dst_u8.to(tl.pointer_type(tl.bfloat16)) + 264 + tl.arange(0, 64), k_pe_rot)


@triton.jit
def _d_fp8_quant_512_jit(c_kv_bf16):
    tiles = tl.reshape(c_kv_bf16.to(tl.float32), (4, 128))
    amax = tl.max(tl.abs(tiles), axis=1)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax * (1.0 / 448.0), 1e-30))))
    q_tiles = tl.minimum(tl.maximum(tiles / scale[:, None], -448.0), 448.0).to(
        tl.float8e4nv
    )
    return q_tiles, tl.reshape(q_tiles.to(tl.uint8, bitcast=True), (512,)), scale


@triton.jit
def _d_store_kv_row_jit(
    c_kv_bf16,
    k_pe_rot,
    q_u8_flat,
    fp8_scale,
    dst_base,
    FP8_PAGED: tl.constexpr,
    NVFP4_PAGED: tl.constexpr,
):
    if FP8_PAGED:
        _d_fp8_store_656_raw_jit(q_u8_flat, fp8_scale, k_pe_rot, dst_base)
    elif NVFP4_PAGED:
        _d_kv_store_416(c_kv_bf16, k_pe_rot, dst_base)
    else:
        tl.store(dst_base + tl.arange(0, 512), c_kv_bf16)
        tl.store(dst_base + 512 + tl.arange(0, 64), k_pe_rot)


def _alloc_pregathered_bypass(
    n_rows: int, device: torch.device, need_k: bool, need_d_kv: bool
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    k_fp8 = (
        torch.empty((n_rows, 128), dtype=torch.float8_e4m3fn, device=device)
        if need_k
        else None
    )
    k_sc = (
        torch.empty((n_rows,), dtype=torch.float32, device=device) if need_k else None
    )
    d_kv = (
        torch.empty((n_rows, 1, 576), dtype=torch.bfloat16, device=device)
        if need_d_kv
        else None
    )
    return k_fp8, k_sc, d_kv


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "packed_stride_bf16",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bf16",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
    ]
)
def _ernie_d_cp_write_paged_pools_kernel(
    packed_bf16_ptr,
    pos_ptr,
    doc_ids_ptr,
    d_pool_bf16_ptr,
    d_bt_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    num_tokens,
    packed_stride_bf16,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bf16,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    d_kv_out_ptr,
    FP8_PAGED: tl.constexpr,
    FP8_PACKED: tl.constexpr = False,
    EMIT_K_OUT: tl.constexpr = False,
    EMIT_D_KV_OUT: tl.constexpr = False,
    NVFP4_PAGED: tl.constexpr = False,
    NVFP4_PACKED: tl.constexpr = False,
):
    """Write gathered full-sequence [latent_bf16(576) or fp8(656B) | k_idx_fp8(128B) | k_idx_scale(f32)] to D + indexer paged pools."""
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    valid_p = p >= 0
    doc_id = tl.load(doc_ids_ptr + pid_t, mask=valid_p, other=-1).to(tl.int64)
    row_bf16 = packed_bf16_ptr + pid_t * packed_stride_bf16

    c_offs = tl.arange(0, 512)
    r_offs = 512 + tl.arange(0, 64)

    d_col = tl.where(valid_p, p // d_tpb, d_mb)
    can_d_bt = valid_p & (doc_id >= 0) & (d_col < d_mb)
    d_blk = tl.load(
        d_bt_ptr + doc_id * d_bt_stride_b + d_col,
        mask=can_d_bt,
        other=0,
    ).to(tl.int64)
    write_d = can_d_bt & (d_blk > 0)
    if write_d or (
        EMIT_D_KV_OUT and ((FP8_PAGED and FP8_PACKED) or (NVFP4_PAGED and NVFP4_PACKED))
    ):
        if NVFP4_PAGED and NVFP4_PACKED:
            row_u8 = row_bf16.to(tl.pointer_type(tl.uint8))
            if write_d:
                d_ratio = d_tpb // d_eb
                d_ent = (p % d_tpb) // d_ratio
                dst_u8 = d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 416
                tl.store(
                    dst_u8 + tl.arange(0, 256), tl.load(row_u8 + tl.arange(0, 256))
                )
                tl.store(
                    dst_u8 + 256 + tl.arange(0, 32),
                    tl.load(row_u8 + 256 + tl.arange(0, 32)),
                )
                tl.store(
                    dst_u8 + 288 + tl.arange(0, 128),
                    tl.load(row_u8 + 288 + tl.arange(0, 128)),
                )
            if EMIT_D_KV_OUT:
                c_kv_bf16 = _nvfp4_load_unpack_512(row_u8)
                k_pe_rot = _bf16_64_load_u8(row_u8 + 288)
                d_kv_dst = d_kv_out_ptr + pid_t * 576
                tl.store(d_kv_dst + c_offs, c_kv_bf16)
                tl.store(d_kv_dst + r_offs, k_pe_rot)
        elif FP8_PAGED and FP8_PACKED:
            row_u8 = row_bf16.to(tl.pointer_type(tl.uint8))
            q_u8 = tl.load(row_u8 + c_offs)
            sc4 = tl.load(
                row_u8.to(tl.pointer_type(tl.float32)) + 128 + tl.arange(0, 4)
            )
            k_pe_rot = tl.load(row_bf16 + 264 + tl.arange(0, 64))
            if write_d:
                d_ent = (p % d_tpb) // (d_tpb // d_eb)
                _d_fp8_store_656_raw_jit(
                    q_u8,
                    sc4,
                    k_pe_rot,
                    d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 656,
                )
            if EMIT_D_KV_OUT:
                q_f32_tiles = tl.reshape(
                    q_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32), (4, 128)
                )
                deq_bf16 = tl.reshape(
                    (q_f32_tiles * sc4[:, None]).to(tl.bfloat16), (512,)
                )
                d_kv_dst = d_kv_out_ptr + pid_t * 576
                tl.store(d_kv_dst + c_offs, deq_bf16)
                tl.store(d_kv_dst + r_offs, k_pe_rot)
        elif write_d:
            d_ent = (p % d_tpb) // (d_tpb // d_eb)
            c_v = tl.load(row_bf16 + c_offs)
            r_v = tl.load(row_bf16 + r_offs)
            if FP8_PAGED:
                _, q_u8, scale = _d_fp8_quant_512_jit(c_v)
            else:
                q_u8, scale = c_v, c_v
            slot_w: tl.constexpr = 656 if FP8_PAGED else (416 if NVFP4_PAGED else 576)
            _d_store_kv_row_jit(
                c_v,
                r_v,
                q_u8,
                scale,
                d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * slot_w,
                FP8_PAGED,
                NVFP4_PAGED,
            )

    idx_col = tl.where(valid_p, p // idx_tpb, idx_mb)
    can_idx_bt = valid_p & (doc_id >= 0) & (idx_col < idx_mb)
    idx_blk = tl.load(
        idx_bt_ptr + doc_id * idx_bt_stride_b + idx_col,
        mask=can_idx_bt,
        other=0,
    ).to(tl.int64)
    write_idx = can_idx_bt & (idx_blk > 0)
    if write_idx or EMIT_K_OUT:
        k_off = (
            (328, 392)
            if (FP8_PAGED and FP8_PACKED)
            else ((208, 272) if (NVFP4_PAGED and NVFP4_PACKED) else (576, 640))
        )
        d128 = tl.arange(0, 128)
        k_q = tl.load((row_bf16 + k_off[0]).to(tl.pointer_type(tl.float8e4nv)) + d128)
        k_scale = tl.load((row_bf16 + k_off[1]).to(tl.pointer_type(tl.float32)))
        if EMIT_K_OUT:
            tl.store(k_fp8_out_ptr + pid_t * 128 + d128, k_q)
            tl.store(k_scale_out_ptr + pid_t, k_scale)
        if write_idx:
            ent = (p % idx_tpb) // (idx_tpb // idx_eb)
            val_base, sf_base = _indexer_sp64_offsets_jit(
                idx_blk, ent, idx_eb, idx_block_stride_bytes, idx_entry_bytes
            )
            tl.store(idx_pool_fp8_ptr + val_base + d128, k_q)
            tl.store(idx_pool_f32_ptr + (sf_base >> 2), k_scale)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_raw_stride_t",
        "qn_htd_stride_h",
        "kv_a_stride_t",
        "latent_out_stride_t",
        "rope_max_len",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bf16",
    ]
)
def _ernie_d_attn_q_kv_rope_write_kernel(
    q_raw_ptr,
    kv_a_raw_ptr,
    kv_a_norm_w_ptr,
    pos_ptr,
    doc_ids_ptr,
    freqs_ri_ptr,
    q_nope_htd_ptr,
    q_abs_ptr,
    d_pool_bf16_ptr,
    d_bt_ptr,
    latent_out_ptr,
    num_tokens,
    q_raw_stride_t,
    qn_htd_stride_h,
    kv_a_stride_t,
    latent_out_stride_t,
    rope_max_len,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bf16,
    norm_eps,
    d_kv_out_ptr,
    HEADS_PER_CTA: tl.constexpr = 8,
    DO_KV: tl.constexpr = True,
    WRITE_PAGED: tl.constexpr = True,
    WRITE_CONTIG: tl.constexpr = False,
    FP8_PAGED: tl.constexpr = False,
    EMIT_DEQUANT_CONTIG: tl.constexpr = False,
    DO_Q: tl.constexpr = True,
    NVFP4_PAGED: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    p32 = tl.arange(0, 32)
    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + p32 * 2)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + p32 * 2 + 1)

    if DO_Q and pid_hb < 8:
        h_offs = pid_hb * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA).to(tl.int64)
        in_base = q_raw_ptr + pid_t * q_raw_stride_t + h_offs[:, None] * 256
        c128 = tl.arange(0, 128)
        c64 = 128 + tl.arange(0, 64)
        qn_dst = q_nope_htd_ptr + h_offs[:, None] * qn_htd_stride_h + pid_t * 192
        tl.store(qn_dst + c128[None, :], tl.load(in_base + c128[None, :]))
        tl.store(qn_dst + c64[None, :], tl.load(in_base + c64[None, :]))

        pe_f32 = tl.load(in_base + (192 + tl.arange(0, 64))[None, :]).to(tl.float32)
        pe_even, pe_odd = tl.split(tl.reshape(pe_f32, (HEADS_PER_CTA, 32, 2)))
        rot_e = (pe_even * cos_v[None, :] - pe_odd * sin_v[None, :]).to(tl.bfloat16)
        rot_o = (pe_odd * cos_v[None, :] + pe_even * sin_v[None, :]).to(tl.bfloat16)
        tl.store(
            q_abs_ptr
            + (pid_t * 64 + h_offs[:, None]) * 576
            + 512
            + tl.arange(0, 64)[None, :],
            tl.interleave(rot_e, rot_o),
        )
        return

    if not DO_KV:
        return
    if DO_Q and pid_hb != 8:
        return

    c_offs = tl.arange(0, 512)
    in_base = kv_a_raw_ptr + pid_t * kv_a_stride_t
    c_f32 = tl.load(in_base + c_offs).to(tl.float32)
    w_f32 = tl.load(kv_a_norm_w_ptr + c_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(c_f32 * c_f32, axis=0) * (1.0 / 512.0) + norm_eps)
    c_kv_bf16 = (c_f32 * rstd * w_f32).to(tl.bfloat16)

    k_pe_even = tl.load(in_base + 512 + p32 * 2).to(tl.float32)
    k_pe_odd = tl.load(in_base + 512 + p32 * 2 + 1).to(tl.float32)
    rot_e = (k_pe_even * cos_v - k_pe_odd * sin_v).to(tl.bfloat16)
    rot_o = (k_pe_odd * cos_v + k_pe_even * sin_v).to(tl.bfloat16)
    k_pe_rot = tl.interleave(rot_e, rot_o)
    r_offs = 512 + tl.arange(0, 64)

    if FP8_PAGED and (WRITE_CONTIG or WRITE_PAGED or EMIT_DEQUANT_CONTIG):
        q_fp8_tiles, q_u8_flat, fp8_scale = _d_fp8_quant_512_jit(c_kv_bf16)
        if EMIT_DEQUANT_CONTIG:
            deq_bf16 = tl.reshape(
                (q_fp8_tiles.to(tl.float32) * fp8_scale[:, None]).to(tl.bfloat16),
                (512,),
            )
            deq_base = d_kv_out_ptr + pid_t * 576
            tl.store(deq_base + c_offs, deq_bf16)
            tl.store(deq_base + r_offs, k_pe_rot)
    elif NVFP4_PAGED and EMIT_DEQUANT_CONTIG:
        deq_base = d_kv_out_ptr + pid_t * 576
        tl.store(deq_base + c_offs, _nvfp4_load_unpack_dequant_only_512(c_kv_bf16))
        tl.store(deq_base + r_offs, k_pe_rot)

    if WRITE_CONTIG:
        out_base = latent_out_ptr + pid_t * latent_out_stride_t
        if FP8_PAGED or NVFP4_PAGED:
            out_base = out_base.to(tl.pointer_type(tl.uint8))
        _d_store_kv_row_jit(
            c_kv_bf16,
            k_pe_rot,
            q_u8_flat if FP8_PAGED else c_kv_bf16,
            fp8_scale if FP8_PAGED else c_kv_bf16,
            out_base,
            FP8_PAGED,
            NVFP4_PAGED,
        )

    if WRITE_PAGED:
        if p < 0:
            return
        doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
        col = p // d_tpb
        if col >= d_mb:
            return
        phys_blk = tl.load(d_bt_ptr + doc_id * d_bt_stride_b + col).to(tl.int64)
        if phys_blk <= 0:
            return
        ent = (p % d_tpb) // (d_tpb // d_eb)
        slot_w: tl.constexpr = 656 if FP8_PAGED else (416 if NVFP4_PAGED else 576)
        _d_store_kv_row_jit(
            c_kv_bf16,
            k_pe_rot,
            q_u8_flat if FP8_PAGED else c_kv_bf16,
            fp8_scale if FP8_PAGED else c_kv_bf16,
            d_pool_bf16_ptr + phys_blk * d_blk_stride_bf16 + ent * slot_w,
            FP8_PAGED,
            NVFP4_PAGED,
        )


class ErnieFusedDAttention(torch.nn.Module):
    """Fused ERNIE-5.5 D-layer attention (latent MQA + FP8 DSA top-k)."""

    def __init__(
        self,
        args,
        layer_weights: Dict[str, torch.Tensor],
        *,
        consume_weights: bool = False,
    ):
        super().__init__()
        self.args = args
        self.heads = int(args.d_heads)
        self.nope = int(args.d_qk_nope_head_dim)
        self.rope = int(args.d_qk_rope_head_dim)
        self.v_dim = int(args.d_v_head_dim)
        self.c_kv = int(args.d_kv_lora_rank)
        self.window = int(args.window_size)
        self.topk = int(args.index_topk)
        self.index_n_heads = int(args.index_n_heads)
        self.index_head_dim = int(args.index_head_dim)
        self.norm_eps = float(args.norm_eps)
        try:
            self.apply_latent_fp8_qdq = bool(args.is_nvfp4_kv)
        except AttributeError:
            self.apply_latent_fp8_qdq = False
        self.w_total_scale = float(
            (self.index_n_heads**-0.5)
            * (self.index_head_dim**-0.5)
            * (self.index_head_dim**-0.5)
        )

        device = layer_weights[ErnieW.ernie_attn_q_a_w].device
        _pop, _opt, _reg = _make_weight_ops(
            self, layer_weights, device, consume_weights
        )

        self.q_a_kv_a = ErnieMergedFp8Linear(
            [
                (layer_weights[ErnieW.ernie_attn_q_a_w], _opt(ErnieW.ernie_attn_q_a_s)),
                (
                    layer_weights[ErnieW.ernie_attn_kv_a_w],
                    _opt(ErnieW.ernie_attn_kv_a_s),
                ),
            ]
        )
        _pop(
            ErnieW.ernie_attn_q_a_w,
            ErnieW.ernie_attn_q_a_s,
            ErnieW.ernie_attn_kv_a_w,
            ErnieW.ernie_attn_kv_a_s,
        )

        idx_wk = layer_weights[ErnieW.ernie_indexer_wk].to(
            device=device, dtype=torch.bfloat16
        )
        idx_wproj = layer_weights[ErnieW.ernie_indexer_weights_proj_w].to(
            device=device, dtype=torch.bfloat16
        )
        self.register_buffer(
            "idx_wk_w_t",
            torch.cat([idx_wk, idx_wproj], dim=0).t().contiguous(),
            persistent=False,
        )
        del idx_wk, idx_wproj
        _pop(ErnieW.ernie_indexer_wk, ErnieW.ernie_indexer_weights_proj_w)

        _reg("q_a_norm_w", ErnieW.ernie_attn_qa_norm, torch.bfloat16)
        _reg("kv_a_norm_w", ErnieW.ernie_attn_kva_norm, torch.bfloat16)
        _reg("idx_k_norm_w_f32", ErnieW.ernie_indexer_k_norm_w, torch.float32)
        _reg("idx_k_norm_b_f32", ErnieW.ernie_indexer_k_norm_b, torch.float32)
        _pop(
            ErnieW.ernie_attn_qa_norm,
            ErnieW.ernie_attn_kva_norm,
            ErnieW.ernie_indexer_k_norm_w,
            ErnieW.ernie_indexer_k_norm_b,
        )

        q_b_w, q_b_s = layer_weights[ErnieW.ernie_attn_q_b_w], _opt(
            ErnieW.ernie_attn_q_b_s
        )
        d_gate_w, d_gate_s = layer_weights[ErnieW.ernie_attn_gate_w], _opt(
            ErnieW.ernie_attn_gate_s
        )
        idx_wq_b_w, idx_wq_b_s = (
            layer_weights[ErnieW.ernie_indexer_wq_b_w],
            _opt(ErnieW.ernie_indexer_wq_b_s),
        )
        base_pairs = [(q_b_w, q_b_s), (d_gate_w, d_gate_s)]
        if q_b_s is not None and idx_wq_b_s is None:
            self.q_b_gate_idx = None
            self.q_b_gate = ErnieMergedFp8Linear(base_pairs)
            self.idx_wq_b = ErnieFp8Linear(idx_wq_b_w, None)
            _q_b_gate_target = self.q_b_gate
            _q_b_gate_slice_specs = [(int(w.shape[0]), s) for w, s in base_pairs]
        else:
            all_pairs = [*base_pairs, (idx_wq_b_w, idx_wq_b_s)]
            self.q_b_gate_idx = ErnieMergedFp8Linear(all_pairs)
            self.q_b_gate = None
            self.idx_wq_b = None
            _q_b_gate_target = self.q_b_gate_idx
            _q_b_gate_slice_specs = [(int(w.shape[0]), s) for w, s in all_pairs]
        _pop(
            ErnieW.ernie_attn_q_b_w,
            ErnieW.ernie_attn_q_b_s,
            ErnieW.ernie_attn_gate_w,
            ErnieW.ernie_attn_gate_s,
            ErnieW.ernie_indexer_wq_b_w,
            ErnieW.ernie_indexer_wq_b_s,
        )

        kv_b_deq = Fp8BlockLinear(
            layer_weights[ErnieW.ernie_attn_kv_b_w], _opt(ErnieW.ernie_attn_kv_b_s)
        ).weight.to(device=device, dtype=torch.bfloat16)
        _pop(ErnieW.ernie_attn_kv_b_w, ErnieW.ernie_attn_kv_b_s)
        per_head = kv_b_deq.view(self.heads, self.nope + self.v_dim, self.c_kv)
        self.register_buffer(
            "w_uk_t", per_head[:, : self.nope].contiguous(), persistent=False
        )
        self.register_buffer(
            "w_uv_t",
            per_head[:, self.nope :].transpose(1, 2).contiguous(),
            persistent=False,
        )
        del kv_b_deq, per_head

        _reg("softmax_offset_f32", ErnieW.ernie_attn_softmax_offset, torch.float32)
        _pop(ErnieW.ernie_attn_softmax_offset)

        _init_vha_mix(self, layer_weights, device, _pop)

        self.o_proj = ErnieFp8Linear(
            layer_weights[ErnieW.ernie_attn_o_w], _opt(ErnieW.ernie_attn_o_s)
        )
        _pop(ErnieW.ernie_attn_o_w, ErnieW.ernie_attn_o_s)

        init_rope_len = _rope_table_len(max(int(args.max_seq_len) + 256, 8192))
        self.register_buffer(
            "freqs_ri",
            _get_or_build_rope_freqs_ri(
                self.rope, init_rope_len, 0, args.rope_theta, 1.0, 1, 32, device=device
            ),
            persistent=False,
        )
        self.register_buffer(
            "hadamard_128_bf16",
            _get_or_build_hadamard_128_bf16(device),
            persistent=False,
        )
        self._freqs_len: int = int(self.freqs_ri.shape[0])
        self._q_a_kv_a_scale_dtype = _linear_prequant_scale_dtype(self.q_a_kv_a)
        self._q_b_gate_idx_ue8m0: bool = _linear_scale_ue8m0(_q_b_gate_target)
        self._q_b_gate_idx_sm103_chunks = (
            _build_sm103_n_chunks(_q_b_gate_slice_specs, int(q_b_w.shape[1]))
            if (
                _is_sm103(device)
                and _q_b_gate_target.is_deepgemm
                and self._q_b_gate_idx_ue8m0
            )
            else None
        )
        del q_b_w, q_b_s, d_gate_w, d_gate_s, idx_wq_b_w, idx_wq_b_s
        self._o_proj_ue8m0: bool = _linear_scale_ue8m0(self.o_proj)
        gate_w = (
            layer_weights[ErnieW.ernie_indexer_gate_w]
            if bool(args.has_flashindexer)
            else None
        )
        gate_b = (
            _opt(ErnieW.ernie_indexer_gate_bias)
            if bool(args.has_flashindexer)
            else None
        )
        self.register_buffer(
            "idx_gate_w",
            (
                None
                if gate_w is None
                else gate_w.to(device=device, dtype=torch.bfloat16).contiguous()
            ),
            persistent=False,
        )
        self.register_buffer(
            "idx_gate_bias_f32",
            (
                None
                if gate_b is None
                else gate_b.to(device=device, dtype=torch.float32).contiguous()
            ),
            persistent=False,
        )
        self.flashindexer_topk_heads: int = int(args.flashindexer_topk_heads)
        _pop(ErnieW.ernie_indexer_gate_w, ErnieW.ernie_indexer_gate_bias)
        self._paged_pool_cache: Optional[Any] = None

    def _maybe_grow_rope(self, max_pos_hint: int) -> None:
        if (
            max_pos_hint > self._freqs_len
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.freqs_ri = _get_or_build_rope_freqs_ri(
                self.rope,
                max_pos_hint,
                0,
                self.args.rope_theta,
                1.0,
                1,
                32,
                device=self.freqs_ri.device,
            )
            self._freqs_len = int(self.freqs_ri.shape[0])

    def _get_paged_pools(self, kv_cache: Any, layer_id: int) -> Tuple[
        Tuple[torch.Tensor, int, int, int, int, bool],
        Tuple[torch.Tensor, torch.Tensor, int, int, int, int, int],
    ]:
        lid = int(layer_id)
        d_base = kv_cache.get_layer_cache(lid, D_KV_TAG).kv_cache_base
        idx_base = kv_cache.get_layer_cache(lid, INDEXER_KV_TAG).kv_cache_base
        pc = self._paged_pool_cache
        if (
            pc is not None
            and pc[0]() is kv_cache
            and pc[1] == lid
            and pc[2]() is d_base
            and pc[3]() is idx_base
        ):
            return pc[4], pc[5]
        d_tpb_geom, d_eb_geom = pool_geometry_for_tag(kv_cache, D_KV_TAG)
        d_row_bytes = int(d_base.shape[1]) * int(d_base.element_size())
        d_entry_bytes = d_row_bytes // max(1, int(d_eb_geom))
        d_fp8_paged = d_entry_bytes == 656
        d_nvfp4_paged = d_entry_bytes == 416
        if d_fp8_paged:
            d_views_base = fused_typed_pool_2d(
                kv_cache, lid, D_KV_TAG, torch.uint8, 656
            )
        elif d_nvfp4_paged:
            d_views_base = fused_typed_pool_2d(
                kv_cache, lid, D_KV_TAG, torch.uint8, 416
            )
        else:
            d_views_base = fused_typed_pool_2d(
                kv_cache, lid, D_KV_TAG, torch.bfloat16, 576
            )
        d_views = (*d_views_base, d_fp8_paged, d_nvfp4_paged)
        idx_views = fused_indexer_pool_views(kv_cache, lid, INDEXER_KV_TAG)
        try:
            kv_wr = weakref.ref(kv_cache)
        except TypeError:
            kv_wr = None
        if kv_wr is not None:
            self._paged_pool_cache = (
                kv_wr,
                lid,
                weakref.ref(d_base),
                weakref.ref(idx_base),
                d_views,
                idx_views,
            )
        return d_views, idx_views

    def _project_q_b_gate_idx(
        self, q_a_raw: torch.Tensor, num_tokens: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Norm ``q_a_raw`` and compute ``(q_raw, gate_raw, q_idx_raw)``."""
        if self.q_b_gate_idx is not None:
            target = self.q_b_gate_idx
            c_q_fp8, c_q_s = fused_rmsnorm_fp8_quant_1x128(
                q_a_raw,
                self.q_a_norm_w,
                norm_eps=self.norm_eps,
                scale_ue8m0=self._q_b_gate_idx_ue8m0,
            )
            q_idx_raw = None
        else:
            assert self.q_b_gate is not None and self.idx_wq_b is not None
            target = self.q_b_gate
            qf = q_a_raw.to(torch.float32)
            rstd = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
            c_q_bf16 = (qf * rstd * self.q_a_norm_w.to(torch.float32)).to(q_a_raw.dtype)
            q_idx_raw = self.idx_wq_b(c_q_bf16)
            c_q_fp8, c_q_s = fp8_group_quant_1x128(
                c_q_bf16, scale_ue8m0=self._q_b_gate_idx_ue8m0
            )

        if num_tokens >= 4096 and self._q_b_gate_idx_sm103_chunks is not None:
            outs = _forward_sm103_n_chunked(
                c_q_fp8,
                c_q_s,
                target.weight,
                self._q_b_gate_idx_sm103_chunks,
                num_tokens,
                device,
            )
        else:
            outs = target.forward_quantized(c_q_fp8, c_q_s)
        return outs if q_idx_raw is None else (outs[0], outs[1], q_idx_raw)

    def _finish_output(
        self, latent_out: torch.Tensor, gate_raw: torch.Tensor
    ) -> torch.Tensor:
        if self.apply_latent_fp8_qdq:
            latent_out = fp8_group128_ue8m0_qdq(latent_out)
        v_proj = d_project_v(latent_out, w_uv_t=self.w_uv_t, contiguous=False)
        y_fp8, y_scale = ernie_vha_sigmoid_gate_mul_fp8_quant(
            v_proj,
            gate_raw,
            vha_mix=self.vha_mix,
            is_identity=self.vha_is_identity,
            scale_ue8m0=self._o_proj_ue8m0,
        )
        return self.o_proj.forward_quantized(y_fp8, y_scale)

    def forward_paged(
        self,
        x: torch.Tensor,
        layer_id: int,
        kv_cache: Any,
        meta: ErnieAttnStepMeta,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Paged forward (prefill, decode, target verify, and CUDA graph)."""
        T = int(x.shape[0])
        if T == 0:
            return torch.empty_like(x)
        x_2d = x.reshape(T, -1)
        self._maybe_grow_rope(meta.max_pos_hint)

        q_a_raw, kv_a_raw = _run_linear_maybe_prequant(
            self.q_a_kv_a, self._q_a_kv_a_scale_dtype, x_2d, x_prequant
        )
        idx_kw_raw = torch.matmul(x_2d, self.idx_wk_w_t)
        q_raw, gate_raw, q_idx_raw = self._project_q_b_gate_idx(q_a_raw, T, x.device)
        del q_a_raw

        (
            (
                d_pool_bf16,
                d_blk_stride_bf16,
                d_num_blocks,
                d_tpb,
                d_eb,
                d_fp8_paged,
                d_nvfp4_paged,
            ),
            (
                idx_pool_fp8,
                idx_pool_f32,
                idx_block_stride_bytes,
                idx_entry_bytes,
                _,
                idx_tpb,
                idx_eb,
            ),
        ) = self._get_paged_pools(kv_cache, layer_id)
        d_bt = meta.block_tables[D_KV_TAG]
        idx_bt = meta.block_tables[INDEXER_KV_TAG]

        fi_gate_w = self.idx_gate_w if meta.is_prefill else None
        fi_gate_bias = self.idx_gate_bias_f32 if meta.is_prefill else None
        fi_hidden = x_2d if (meta.is_prefill and fi_gate_w is not None) else None
        fi_need_q_score = (not meta.is_prefill) or (
            int(meta.d_max_seqlen_k) > int(self.topk) + int(self.window)
        )

        q_nope_htd = torch.empty((64, T, 192), dtype=torch.bfloat16, device=x.device)
        q_abs = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=x.device)

        def _launch_q_kv_rope(
            grid_y: int,
            kv_arg: torch.Tensor,
            lat_arg: torch.Tensor,
            lat_stride: int,
            *,
            do_q: bool,
            do_kv: bool,
            write_paged: bool,
            write_contig: bool,
            d_kv_out: torch.Tensor = q_abs,
            emit_dequant: bool = False,
        ) -> None:
            _ernie_d_attn_q_kv_rope_write_kernel[(T, grid_y)](
                q_raw,
                kv_arg,
                self.kv_a_norm_w,
                meta.positions_i32,
                meta.doc_ids_i32,
                self.freqs_ri,
                q_nope_htd,
                q_abs,
                d_pool_bf16,
                d_bt,
                lat_arg,
                T,
                q_raw.stride(0),
                q_nope_htd.stride(0),
                kv_arg.stride(0) if do_kv else 1,
                lat_stride,
                int(self.freqs_ri.shape[0]),
                d_bt.stride(0),
                int(d_bt.shape[1]),
                d_tpb,
                d_eb,
                d_blk_stride_bf16,
                self.norm_eps,
                d_kv_out,
                HEADS_PER_CTA=8,
                DO_KV=do_kv,
                WRITE_PAGED=write_paged,
                WRITE_CONTIG=write_contig,
                FP8_PAGED=d_fp8_paged,
                EMIT_DEQUANT_CONTIG=emit_dequant,
                DO_Q=do_q,
                NVFP4_PAGED=d_nvfp4_paged,
                num_warps=4,
            )

        def _launch_idx_fused(
            *,
            k_fp8_out: Optional[torch.Tensor] = None,
            k_scale_out: Optional[torch.Tensor] = None,
            write_paged: bool,
            need_q_score: bool,
            skip_k: bool = False,
            with_fi: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            return ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_idx_raw,
                idx_kw_raw,
                self.idx_k_norm_w_f32,
                self.idx_k_norm_b_f32,
                meta.positions_i32,
                meta.doc_ids_i32,
                self.freqs_ri,
                self.hadamard_128_bf16,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_block_stride_bytes,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                norm_eps=self.norm_eps,
                w_total_scale=self.w_total_scale,
                num_idx_heads=self.index_n_heads,
                k_fp8_out=k_fp8_out,
                k_scale_out=k_scale_out,
                write_paged=write_paged,
                flashindexer_gate_w=fi_gate_w if with_fi else None,
                flashindexer_bias=fi_gate_bias if with_fi else None,
                hidden_2d=fi_hidden if with_fi else None,
                flashindexer_topk_heads=self.flashindexer_topk_heads,
                need_q_score=need_q_score,
                skip_k=skip_k,
            )

        def _absorb_q(qn_htd: torch.Tensor) -> torch.Tensor:
            if self.apply_latent_fp8_qdq:
                qn_htd = fp8_group128_ue8m0_qdq(qn_htd)
            return d_absorb_q(
                None,
                None,
                None,
                q_nope_htd=qn_htd,
                w_uk_t=self.w_uk_t,
                out=q_abs,
                q_pe_written=True,
            )

        q_abs_done = False
        pregathered_k_fp8: Optional[torch.Tensor] = None
        pregathered_k_scale: Optional[torch.Tensor] = None
        pregathered_d_kv_mla: Optional[torch.Tensor] = None
        if meta.cp_ctx is not None:
            from rtp_llm.models_py.modules.ernie55.sparse_attn.cp_async import (
                cp_all_gather_full_varlen,
                cp_all_gather_full_varlen_async,
                cp_wait_gather_full_varlen,
                should_async_overlap_cp_varlen,
            )

            assert meta.cp_kv_write_meta is not None
            wmeta = meta.cp_kv_write_meta
            packed_cols = 400 if d_fp8_paged else (280 if d_nvfp4_paged else 648)
            packed_local = torch.empty(
                (T, packed_cols), dtype=torch.bfloat16, device=x.device
            )
            latent_out = (
                packed_local
                if (d_fp8_paged or d_nvfp4_paged)
                else packed_local[:, :576]
            )
            k_fp8_off = 656 if d_fp8_paged else (416 if d_nvfp4_paged else 1152)
            k_scale_idx = 196 if d_fp8_paged else (136 if d_nvfp4_paged else 320)
            k_fp8_local = packed_local.view(torch.uint8)[
                :, k_fp8_off : k_fp8_off + 128
            ].view(torch.float8_e4m3fn)
            k_scale_local = packed_local.view(torch.float32)[:, k_scale_idx]
            d_cp_overlap = (
                not torch.cuda.is_current_stream_capturing()
            ) and should_async_overlap_cp_varlen(
                T, meta.cp_ctx.padded_seq_len, packed_cols, x.element_size()
            )
            if d_cp_overlap:
                _launch_q_kv_rope(
                    1,
                    kv_a_raw,
                    latent_out,
                    packed_cols,
                    do_q=False,
                    do_kv=True,
                    write_paged=False,
                    write_contig=True,
                )
                del kv_a_raw, latent_out
                _launch_idx_fused(
                    k_fp8_out=k_fp8_local,
                    k_scale_out=k_scale_local,
                    write_paged=False,
                    need_q_score=False,
                    with_fi=False,
                )
                del k_fp8_local, k_scale_local

                cp_handle = cp_all_gather_full_varlen_async(
                    packed_local,
                    meta.cp_ctx,
                    workspace=_get_cp_async_workspace(meta),
                    profile_name="ernie55.cp.d_kv_idx",
                )
                _launch_q_kv_rope(
                    8,
                    q_raw,
                    q_abs,
                    1,
                    do_q=True,
                    do_kv=False,
                    write_paged=False,
                    write_contig=False,
                )
                del q_raw
                q_fp8, w_fold = _launch_idx_fused(
                    write_paged=False,
                    need_q_score=fi_need_q_score,
                    skip_k=True,
                )
                del q_idx_raw, idx_kw_raw
                q_abs = _absorb_q(q_nope_htd)
                del q_nope_htd
                q_abs_done = True
                packed_full = cp_wait_gather_full_varlen(cp_handle)
                del cp_handle
            else:
                _launch_q_kv_rope(
                    9,
                    kv_a_raw,
                    latent_out,
                    packed_cols,
                    do_q=True,
                    do_kv=True,
                    write_paged=False,
                    write_contig=True,
                )
                del q_raw, kv_a_raw, latent_out
                q_fp8, w_fold = _launch_idx_fused(
                    k_fp8_out=k_fp8_local,
                    k_scale_out=k_scale_local,
                    write_paged=False,
                    need_q_score=fi_need_q_score,
                )
                del q_idx_raw, idx_kw_raw, k_fp8_local, k_scale_local
                packed_full = cp_all_gather_full_varlen(
                    packed_local, meta.cp_ctx, profile_name="ernie55.cp.d_kv_idx"
                )
            del packed_local
            if wmeta.num_tokens > 0:
                try:
                    restore_pos = meta.cp_ctx.gather_restore_positions
                except AttributeError:
                    restore_pos = None
                cp_bypass = (
                    meta.is_prefill
                    and meta.all_prefix_zero
                    and int(wmeta.num_tokens) == int(meta.d_total_kv)
                    and int(packed_full.shape[0]) == int(wmeta.num_tokens)
                    and restore_pos is None
                )
                pregathered_k_fp8, pregathered_k_scale, pregathered_d_kv_mla = (
                    _alloc_pregathered_bypass(
                        int(wmeta.num_tokens),
                        x.device,
                        cp_bypass and fi_need_q_score,
                        cp_bypass and (d_fp8_paged or d_nvfp4_paged),
                    )
                )
                _ernie_d_cp_write_paged_pools_kernel[(wmeta.num_tokens,)](
                    packed_full,
                    wmeta.positions_i32,
                    wmeta.doc_ids_i32,
                    d_pool_bf16,
                    d_bt,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    wmeta.num_tokens,
                    packed_full.stride(0),
                    d_bt.stride(0),
                    int(d_bt.shape[1]),
                    d_tpb,
                    d_eb,
                    d_blk_stride_bf16,
                    idx_bt.stride(0),
                    int(idx_bt.shape[1]),
                    idx_tpb,
                    idx_eb,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    (
                        pregathered_k_fp8
                        if pregathered_k_fp8 is not None
                        else idx_pool_fp8
                    ),
                    (
                        pregathered_k_scale
                        if pregathered_k_scale is not None
                        else idx_pool_f32
                    ),
                    pregathered_d_kv_mla if pregathered_d_kv_mla is not None else q_abs,
                    FP8_PAGED=d_fp8_paged,
                    FP8_PACKED=d_fp8_paged,
                    EMIT_K_OUT=(pregathered_k_fp8 is not None),
                    EMIT_D_KV_OUT=(pregathered_d_kv_mla is not None),
                    NVFP4_PAGED=d_nvfp4_paged,
                    NVFP4_PACKED=d_nvfp4_paged,
                    num_warps=4,
                )
            del packed_full
        else:
            noncp_bypass = (
                meta.is_prefill
                and meta.all_prefix_zero
                and T > 0
                and T == int(meta.d_total_kv)
            )
            pregathered_k_fp8, pregathered_k_scale, pregathered_d_kv_mla = (
                _alloc_pregathered_bypass(
                    T,
                    x.device,
                    noncp_bypass and fi_need_q_score,
                    noncp_bypass and (d_fp8_paged or d_nvfp4_paged),
                )
            )
            _launch_q_kv_rope(
                9,
                kv_a_raw,
                d_pool_bf16,
                576,
                do_q=True,
                do_kv=True,
                write_paged=True,
                write_contig=False,
                d_kv_out=(
                    pregathered_d_kv_mla if pregathered_d_kv_mla is not None else q_abs
                ),
                emit_dequant=(pregathered_d_kv_mla is not None),
            )
            del q_raw, kv_a_raw
            q_fp8, w_fold = _launch_idx_fused(
                k_fp8_out=pregathered_k_fp8,
                k_scale_out=pregathered_k_scale,
                write_paged=True,
                need_q_score=fi_need_q_score,
            )
            del q_idx_raw, idx_kw_raw

        if not q_abs_done:
            q_abs = _absorb_q(q_nope_htd)
            del q_nope_htd

        assert meta.d_remote_lens_i32 is not None
        d_kv_mla, d_indices, d_topk_len = ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            meta.positions_i32,
            meta.doc_ids_i32,
            meta.req_seq_end_i32,
            meta.d_remote_lens_i32,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_block_stride_bytes,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            d_pool_bf16,
            d_bt,
            d_blk_stride_bf16,
            d_num_blocks,
            d_tpb,
            d_eb,
            is_prefill=meta.is_prefill,
            window_size=self.window,
            topk=self.topk,
            total_d_kv=meta.d_total_kv,
            max_seqlen_k=meta.d_max_seqlen_k,
            cu_kv_i32=meta.d_cu_kv_i32,
            ks_i32=meta.d_ks_i32,
            ke_i32=meta.d_ke_i32,
            max_ctx_len=meta.d_max_ctx_len,
            zero_offsets_i32=meta.d_zero_offsets_i32,
            logits_buf=meta.d_logits_buf,
            top_remote_buf=meta.d_top_remote_buf,
            out_indices_buf=meta.d_indices_buf,
            topk_len_buf=meta.d_topk_len_buf,
            selected_kv_buf=meta.d_selected_kv_buf,
            topk_workspace_buf=meta.d_topk_workspace_buf,
            batch_size=meta.batch_size,
            q_len_per_req=meta.q_len_per_req,
            is_draft_prefill=meta.is_draft_prefill,
            dg_bt_buf=meta.d_dg_bt_buf,
            dg_bt_precomputed=meta.d_dg_bt_active,
            dg_schedule_precomputed=meta.d_dg_schedule,
            dg_next_n_precomputed=meta.d_dg_next_n,
            flashindexer_gate_w=fi_gate_w,
            flashindexer_bias=fi_gate_bias,
            hidden_2d=fi_hidden,
            flashindexer_topk_heads=self.flashindexer_topk_heads,
            pregathered_k_fp8=pregathered_k_fp8,
            pregathered_k_scale=pregathered_k_scale,
            pregathered_d_kv_mla=pregathered_d_kv_mla,
        )
        del q_fp8, w_fold, pregathered_k_fp8, pregathered_k_scale, pregathered_d_kv_mla

        if d_topk_len is not None and meta.d_mla_sched_cache is None:
            meta.d_mla_sched_cache = {}
        latent_out = ernie_d_sparse_attn(
            q_abs,
            d_kv_mla,
            d_indices,
            self.softmax_offset_f32,
            topk_length=d_topk_len,
            page_size=d_tpb if d_kv_mla.dtype == torch.uint8 else None,
            step_sched_cache=meta.d_mla_sched_cache,
            step_sched_tag=(int(self.window), int(self.topk)),
        )
        del q_abs, d_kv_mla, d_indices, d_topk_len
        return self._finish_output(latent_out, gate_raw)
