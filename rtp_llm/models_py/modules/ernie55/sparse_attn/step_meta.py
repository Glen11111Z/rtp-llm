"""ERNIE-5.5 step metadata, CUDA Graph update helpers, and shared table utilities."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_gemm_nt
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    as_attention_inputs_by_tag,
    primary_attention_inputs,
)
from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.ernie55.args import rope_table_len as _rope_table_len
from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
    repack_ernie_fp8_scale_to_int32,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_masked_fp8_scale,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    D_KV_TAG,
    HCA_KV_TAG,
    HCA_STATE_TAG,
    INDEXER_KV_TAG,
    INPUTS_TAG,
    SWA_KV_TAG,
    fused_indexer_pool_views,
    fused_typed_pool_2d,
    pool_geometry_for_tag,
    validate_cpu_block_tables,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_paged import (
    can_use_dg_paged_indexer,
    prepare_d_indexer_dg_paged_step,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_scoring import (
    build_hadamard_128_bf16,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.sparse_mla_dispatch import (
    _align_sparse_k,
    _align_up,
    _sparse_indices_pad_align,
    allocate_sm120_topk_workspace,
)

try:
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_update_decode_graph_meta as _CPP_UPDATE_DECODE_GRAPH_META,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_update_draft_prefill_graph_meta as _CPP_UPDATE_DRAFT_PREFILL_GRAPH_META,
    )

    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
except Exception:
    _CPP_UPDATE_DECODE_GRAPH_META = None
    _CPP_UPDATE_DRAFT_PREFILL_GRAPH_META = None
from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    build_vha_matrix,
    is_vha_identity,
)
from rtp_llm.models_py.utils.arch import get_sm, is_sm12x

ALL_ERNIE55_TAGS: Tuple[str, ...] = (
    HCA_KV_TAG,
    HCA_STATE_TAG,
    SWA_KV_TAG,
    D_KV_TAG,
    INDEXER_KV_TAG,
)

# Module-level shared RoPE & Hadamard tables across all 37 H layers and 7 D layers
# (eliminates ~2.44 GiB/rank of duplicate per-layer RoPE allocations at 128K).
_ROPE_FREQ_CACHE: Dict[Tuple[Any, ...], torch.Tensor] = {}
_HADAMARD_128_CACHE: Dict[str, torch.Tensor] = {}

# Benchmarked on SM103 DeepGEMM (K=1024, M=16640): N=8192 beats 16384 and 32768.
_SM103_N_CHUNK = 8192


def _pack_slice_scale_int32(
    scale_t: torch.Tensor, local_start: int, chunk_len: int, k: int
) -> torch.Tensor:
    if scale_t.dtype == torch.int32:
        packed_k = int(scale_t.shape[1])
        tma_n = ((chunk_len + 3) // 4) * 4
        storage = torch.zeros(
            (packed_k, tma_n), dtype=torch.int32, device=scale_t.device
        )
        view = storage.transpose(0, 1)[:chunk_len, :]
        view.copy_(scale_t[local_start : local_start + chunk_len])
        return view
    sub_f32 = scale_t[local_start // 128 : (local_start + chunk_len + 127) // 128]
    return repack_ernie_fp8_scale_to_int32(sub_f32, chunk_len, k)


def _build_sm103_n_chunks(
    slices: Sequence[Tuple[int, Optional[torch.Tensor]]],
    k: int,
    chunk_n: int = _SM103_N_CHUNK,
) -> Optional[
    Tuple[Tuple[int, Tuple[Tuple[int, int, int, int, torch.Tensor], ...]], ...]
]:
    groups: List[Tuple[int, Tuple[Tuple[int, int, int, int, torch.Tensor], ...]]] = []
    global_off = 0
    for proj_n, s_t in slices:
        if s_t is None or proj_n <= 0 or proj_n % 8 != 0:
            return None
        proj_chunks: List[Tuple[int, int, int, int, torch.Tensor]] = []
        if proj_n % 128 != 0 or proj_n <= chunk_n:
            s_packed = _pack_slice_scale_int32(s_t, 0, proj_n, k)
            proj_chunks.append((global_off, global_off + proj_n, 0, proj_n, s_packed))
        else:
            loc0 = 0
            while loc0 < proj_n:
                step = min(chunk_n, proj_n - loc0)
                if step % 128 != 0 and loc0 + step < proj_n:
                    step = (step // 128) * 128
                loc1 = loc0 + step
                s_packed = _pack_slice_scale_int32(s_t, loc0, step, k)
                proj_chunks.append(
                    (global_off + loc0, global_off + loc1, loc0, loc1, s_packed)
                )
                loc0 = loc1
        groups.append((proj_n, tuple(proj_chunks)))
        global_off += proj_n
    return tuple(groups)


def _forward_sm103_n_chunked(
    x_fp8: torch.Tensor,
    x_scales: torch.Tensor,
    merged_weight: torch.Tensor,
    chunk_groups: Tuple[
        Tuple[int, Tuple[Tuple[int, int, int, int, torch.Tensor], ...]], ...
    ],
    num_tokens: int,
    device: torch.device,
) -> Tuple[torch.Tensor, ...]:
    outs: List[torch.Tensor] = []
    for proj_n, proj_chunks in chunk_groups:
        out_proj = torch.empty(
            (num_tokens, proj_n), dtype=torch.bfloat16, device=device
        )
        for g0, g1, l0, l1, s_chunk in proj_chunks:
            out_slice = out_proj if (l0 == 0 and l1 == proj_n) else out_proj[:, l0:l1]
            fp8_gemm_nt(
                (x_fp8, x_scales),
                (merged_weight[g0:g1], s_chunk),
                out_slice,
                c=None,
                disable_ue8m0_cast=False,
            )
        outs.append(out_proj)
    return tuple(outs)


def _canonical_device_key(device: torch.device) -> str:
    if device.type == "cuda" and device.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(device)


def _get_or_build_rope_freqs_ri(
    dim: int,
    target_len: int,
    original_seq_len: int,
    rope_theta: float,
    rope_factor: float,
    beta_fast: int,
    beta_slow: int,
    device: torch.device,
) -> torch.Tensor:
    key = (
        _canonical_device_key(device),
        int(dim),
        int(original_seq_len),
        float(rope_theta),
        float(rope_factor),
        int(beta_fast),
        int(beta_slow),
    )
    cached = _ROPE_FREQ_CACHE[key] if key in _ROPE_FREQ_CACHE else None
    if cached is not None and int(cached.shape[0]) >= int(target_len):
        return cached
    resolved_len = _rope_table_len(int(target_len))
    if cached is not None and int(cached.shape[0]) >= resolved_len:
        return cached
    freqs_cis = precompute_freqs_cis(
        int(dim),
        resolved_len,
        int(original_seq_len),
        float(rope_theta),
        float(rope_factor),
        int(beta_fast),
        int(beta_slow),
        device=device,
    )
    freqs_ri = torch.view_as_real(freqs_cis).contiguous()
    _ROPE_FREQ_CACHE[key] = freqs_ri
    return freqs_ri


def _get_or_build_hadamard_128_bf16(device: torch.device) -> torch.Tensor:
    key = _canonical_device_key(device)
    if key not in _HADAMARD_128_CACHE:
        _HADAMARD_128_CACHE[key] = build_hadamard_128_bf16(device)
    return _HADAMARD_128_CACHE[key]


def _linear_scale_ue8m0(lin: Any) -> bool:
    return bool(lin.scale_ue8m0)


def _linear_prequant_scale_dtype(lin: Any) -> Optional[torch.dtype]:
    if lin is None or not lin.is_deepgemm:
        return None
    return torch.int32 if _linear_scale_ue8m0(lin) else torch.float32


def _run_linear_maybe_prequant(
    lin: Any,
    scale_dtype: Optional[torch.dtype],
    x_2d: torch.Tensor,
    x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Any:
    if (
        x_prequant is not None
        and scale_dtype is not None
        and x_prequant[1].dtype == scale_dtype
    ):
        return lin.forward_quantized(x_prequant[0], x_prequant[1])
    return lin(x_2d)


def _make_weight_ops(
    mod: torch.nn.Module,
    layer_weights: Dict[str, torch.Tensor],
    device: torch.device,
    consume_weights: bool,
):
    try:
        is_mutable = callable(layer_weights.pop)
    except AttributeError:
        is_mutable = False
    can_pop = bool(consume_weights and is_mutable)

    def _pop(*keys: str) -> None:
        if can_pop:
            for key in keys:
                layer_weights.pop(key, None)

    def _opt(key: str) -> Optional[torch.Tensor]:
        return layer_weights[key] if key in layer_weights else None

    def _reg(name: str, key: str, dtype: torch.dtype) -> None:
        mod.register_buffer(
            name,
            layer_weights[key].to(device=device, dtype=dtype).contiguous(),
            persistent=False,
        )

    return _pop, _opt, _reg


def _init_vha_mix(
    mod: torch.nn.Module,
    layer_weights: Dict[str, torch.Tensor],
    device: torch.device,
    pop_fn: Any,
) -> None:
    u_w = layer_weights[ErnieW.ernie_vha_u].to(device=device)
    v_w = layer_weights[ErnieW.ernie_vha_v].to(device=device)
    mod.vha_is_identity = is_vha_identity(v_w)
    vha_mix = (
        None
        if mod.vha_is_identity
        else build_vha_matrix(u_w.float(), v_w.float(), dtype=torch.bfloat16)
    )
    mod.register_buffer("vha_mix", vha_mix, persistent=False)
    pop_fn(ErnieW.ernie_vha_u, ErnieW.ernie_vha_v)


def _can_reuse_prequant(
    lin: Any, x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]]
) -> bool:
    if x_prequant is None or not lin.is_deepgemm:
        return False
    expected_dtype = torch.int32 if _linear_scale_ue8m0(lin) else torch.float32
    return x_prequant[1].dtype == expected_dtype


def _layer_flags(args: Any) -> Tuple[bool, bool, bool]:
    n_layers = int(args.n_layers)
    has_h = any(args.is_h_layer(i) for i in range(n_layers))
    has_d = any(not args.is_h_layer(i) for i in range(n_layers))
    return has_h, bool(has_h and bool(args.has_compressor)), has_d


def _i32_list(t: torch.Tensor, limit: Optional[int] = None) -> List[int]:
    src = t.detach().to("cpu") if t.is_cuda else t
    vals = src.reshape(-1).tolist()
    if limit is not None:
        vals = vals[:limit]
    return [int(x) for x in vals]


def _e32(shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.int32, device=device)


def _alloc_step_base_i32(
    T: int, B: int, device: torch.device, *, seq_end_rows: Optional[int] = None
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    b_rows = max(B, 1)
    se_rows = b_rows if seq_end_rows is None else seq_end_rows
    return (
        _e32((T,), device),
        _e32((T,), device),
        _e32((b_rows,), device),
        _e32((b_rows,), device),
        _e32((b_rows,), device),
        _e32((se_rows,), device),
    )


def _compute_h_decode_layout(
    args: Any,
    kv_cache: Any,
    block_tables: Dict[str, torch.Tensor],
    has_h_comp: bool,
    q_len: int,
    hca_upper: int,
    device: torch.device,
) -> Tuple[int, int, int, int]:
    if has_h_comp and HCA_KV_TAG in block_tables:
        _, hca_eb = pool_geometry_for_tag(kv_cache, HCA_KV_TAG)
        hca_mb = int(block_tables[HCA_KV_TAG].shape[1])
        max_hca_blocks = min(hca_mb * hca_eb, hca_upper)
    else:
        max_hca_blocks = 0
    h_win_cap = (int(args.window_size) - 1) + q_len
    h_req_kv_stride = h_win_cap + max_hca_blocks
    k_h_pad64 = _align_sparse_k(int(args.window_size) + max_hca_blocks, device)
    h_max_new_blocks = max(1, (q_len + 127) // 128)
    return h_win_cap, h_req_kv_stride, k_h_pad64, h_max_new_blocks


def supports_ernie55_fused_attn(args: Any) -> bool:
    """Return True iff ``args`` matches the ERNIE-5.5 / MTP fused kernel geometry."""
    if int(args.dim) <= 0 or int(args.dim) % 128 != 0:
        return False
    has_h, _, has_d = _layer_flags(args)
    if has_h:
        if (
            int(args.h_heads) != 64
            or int(args.h_head_dim) != 512
            or int(args.h_rope_head_dim) != 64
            or int(args.window_size) != 128
            or int(args.h_q_lora_rank) % 128 != 0
            or int(args.o_groups) <= 0
            or (int(args.o_groups) * int(args.o_lora_rank)) % 128 != 0
            or ((int(args.h_heads) // int(args.o_groups)) * int(args.h_head_dim)) % 512
            != 0
        ):
            return False
    if has_d:
        if (
            int(args.d_heads) != 64
            or int(args.d_kv_lora_rank) != 512
            or int(args.d_qk_nope_head_dim) != 192
            or int(args.d_qk_rope_head_dim) != 64
            or int(args.d_v_head_dim) != 256
            or int(args.window_size) != 128
            or int(args.d_q_lora_rank) % 128 != 0
            or int(args.index_n_heads) not in (32, 64)
            or int(args.index_head_dim) != 128
        ):
            return False
    return True


@dataclass
class ErnieCpHCompPlan:
    """Precomputed compressed AllGather + online-softmax reduction plan for H-layers."""

    extra_cols: int
    payload_slots: int
    bsearch_steps_local: int
    bsearch_steps_all: int
    n_local_segs: int
    n_all_segs: int
    n_local_pool: int
    n_local_trail: int
    n_global_pool: int
    n_global_trail: int
    all_seg_cum: torch.Tensor
    all_seg_global_start: torch.Tensor
    local_seg_cum: torch.Tensor
    local_seg_local_start: torch.Tensor
    local_pool_items: torch.Tensor
    local_trail_items: torch.Tensor
    global_pool_items: torch.Tensor
    partial_slots: torch.Tensor
    global_trail_items: torch.Tensor


@dataclass
class ErnieAttnStepMeta:
    """Layer-shared attention step metadata & workspace buffers."""

    is_prefill: bool
    is_target_verify: bool
    is_cuda_graph: bool
    batch_size: int
    num_tokens: int
    q_len_per_req: int
    max_pos_hint: int

    positions_i32: torch.Tensor
    doc_ids_i32: torch.Tensor
    req_start_q_i32: torch.Tensor
    req_len_q_i32: torch.Tensor
    req_prefix_i32: torch.Tensor
    req_seq_end_i32: torch.Tensor
    block_tables: Dict[str, torch.Tensor] = field(default_factory=dict)

    # Shared H-layer sparse indices & KV layout:
    h_indices_i32: Optional[torch.Tensor] = None
    h_topk_len_i32: Optional[torch.Tensor] = None
    h_total_kv_rows: int = 0
    h_win_cap: int = 128
    h_req_kv_stride: int = 128
    h_max_gather_rows: int = 128
    h_max_new_blocks_per_req: int = 1
    req_h_tok_kv_base_i32: Optional[torch.Tensor] = None
    req_h_blk_kv_base_i32: Optional[torch.Tensor] = None
    h_kv_table_buf: Optional[torch.Tensor] = None

    # Shared D-layer indexer bounds & decode workspaces:
    d_remote_lens_i32: Optional[torch.Tensor] = None
    d_zero_offsets_i32: Optional[torch.Tensor] = None
    d_cu_kv_i32: Optional[torch.Tensor] = None
    d_ks_i32: Optional[torch.Tensor] = None
    d_ke_i32: Optional[torch.Tensor] = None
    d_total_kv: int = 0
    d_max_seqlen_k: int = 0
    d_max_ctx_len: int = 4096
    d_logits_buf: Optional[torch.Tensor] = None
    d_top_remote_buf: Optional[torch.Tensor] = None
    d_indices_buf: Optional[torch.Tensor] = None
    d_topk_len_buf: Optional[torch.Tensor] = None
    d_selected_kv_buf: Optional[torch.Tensor] = None
    is_draft_prefill: bool = False
    d_dg_bt_buf: Optional[torch.Tensor] = None
    d_dg_bt_active: Optional[torch.Tensor] = None
    d_dg_schedule: Optional[torch.Tensor] = None
    d_dg_next_n: int = 0
    d_mla_sched_cache: Optional[Dict[Tuple[int, ...], Any]] = None

    d_topk_workspace_buf: Optional[torch.Tensor] = None
    h_sm120_out_gmk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    h_sm120_z_gmr: Optional[torch.Tensor] = None

    # Shared H-layer compact ring persist plan (counts [2], swa_items, st_items, swa_tpb, swa_eb, st_tpb, st_eb):
    h_persist_plan: Optional[
        Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int, int, int]
    ] = None

    # Context Parallelism (CP+EP prefill):
    cp_ctx: Optional[Any] = None
    cp_kv_write_meta: Optional["ErnieAttnStepMeta"] = None
    cp_async_state: Optional[Any] = None
    cp_h_comp_plan: Optional[ErnieCpHCompPlan] = None
    all_prefix_zero: bool = False


@triton.jit
def _pick_scalar_8(b, v0, v1, v2, v3, v4, v5, v6, v7):
    out = tl.where(b == 0, v0, v1)
    out = tl.where(b == 2, v2, out)
    out = tl.where(b == 3, v3, out)
    out = tl.where(b == 4, v4, out)
    out = tl.where(b == 5, v5, out)
    out = tl.where(b == 6, v6, out)
    return tl.where(b == 7, v7, out)


@triton.jit
def _load_req_lp_jit(
    b,
    req_lp_ptr,
    il_dev_ptr,
    pl_dev_ptr,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    USE_SCALAR_LP: tl.constexpr,
    USE_DEV_LENS: tl.constexpr,
    HAS_DEV_PL: tl.constexpr,
):
    if USE_SCALAR_LP:
        lb = _pick_scalar_8(b, l0, l1, l2, l3, l4, l5, l6, l7)
        pb = _pick_scalar_8(b, p0, p1, p2, p3, p4, p5, p6, p7)
    elif USE_DEV_LENS:
        lb = tl.load(il_dev_ptr + b).to(tl.int32)
        pb = tl.load(pl_dev_ptr + b).to(tl.int32) if HAS_DEV_PL else 0
    else:
        lb = tl.load(req_lp_ptr + b * 2).to(tl.int32)
        pb = tl.load(req_lp_ptr + b * 2 + 1).to(tl.int32)
    return lb, pb


@triton.jit
def _write_h_sparse_indices_jit(
    h_indices_ptr,
    h_topk_len_ptr,
    t_idx,
    h_indices_stride_t,
    k_h_pad64,
    p,
    doc_p,
    doc_ht_base,
    doc_hb_base,
    max_doc_blk,
    HAS_H_COMP: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    kv_pos_lo = doc_p - tl.minimum(doc_p, 127)
    win_lo = tl.maximum(kv_pos_lo, tl.maximum(0, p - 127))
    n_win = tl.maximum(0, p - win_lo + 1)
    win_kv_start = doc_ht_base + (win_lo - kv_pos_lo)
    n_blk = (
        tl.minimum(tl.maximum(0, (p + 1) // 128), max_doc_blk)
        if HAS_H_COMP
        else tl.zeros((), dtype=tl.int32)
    )
    total_valid = n_win + n_blk
    tl.store(h_topk_len_ptr + t_idx, total_valid)
    row_ptr = h_indices_ptr + t_idx * h_indices_stride_t
    k_offs = tl.arange(0, BLOCK_K)
    for k_base in range(0, k_h_pad64, BLOCK_K):
        idx = k_base + k_offs
        val = tl.where(
            idx < n_win,
            win_kv_start + idx,
            tl.where(idx < total_valid, doc_hb_base + (idx - n_win), -1),
        )
        tl.store(row_ptr + idx, val.to(tl.int32), mask=idx < k_h_pad64)


@triton.jit
def _scan_bt_row_live_jit(primary_bt_ptr, row_idx, primary_bt_stride_b, primary_bt_mb):
    has_any_blk = tl.zeros((), dtype=tl.int32)
    if primary_bt_mb > 0:
        c64 = tl.arange(0, 64).to(tl.int64)
        for c0 in range(0, primary_bt_mb, 64):
            cols = c0 + c64
            bv = tl.load(
                primary_bt_ptr + row_idx * primary_bt_stride_b + cols,
                mask=cols < primary_bt_mb,
                other=0,
            ).to(tl.int32)
            has_any_blk = tl.maximum(has_any_blk, tl.max(bv, axis=0))
    return has_any_blk > 0


@triton.jit
def _copy_bt_row_jit(
    src_ptr,
    dst_ptr,
    b,
    src_bs,
    src_mb,
    dst_mb,
    src_stride,
    dst_stride,
    batch_size,
    ZERO_SENTINEL: tl.constexpr,
):
    c_offs = tl.arange(0, 128).to(tl.int64)
    for c0 in range(0, dst_mb, 128):
        cols = c0 + c_offs
        d_mask = cols < dst_mb
        vals = tl.load(
            src_ptr + b * src_stride + cols,
            mask=(b < src_bs) & (cols < src_mb),
            other=0,
        )
        tl.store(dst_ptr + b * dst_stride + cols, vals.to(tl.int32), mask=d_mask)
        if ZERO_SENTINEL and b == 0:
            tl.store(dst_ptr + batch_size * dst_stride + cols, 0, mask=d_mask)


@triton.jit
def _copy_5_bt_lanes_jit(
    lane,
    b,
    src_bs,
    batch_size,
    src_bt0_ptr,
    dst_bt0_ptr,
    src_bt1_ptr,
    dst_bt1_ptr,
    src_bt2_ptr,
    dst_bt2_ptr,
    src_bt3_ptr,
    dst_bt3_ptr,
    src_bt4_ptr,
    dst_bt4_ptr,
    src_bt0_stride_b,
    src_bt0_mb,
    dst_bt0_stride_b,
    dst_bt0_mb,
    src_bt1_stride_b,
    src_bt1_mb,
    dst_bt1_stride_b,
    dst_bt1_mb,
    src_bt2_stride_b,
    src_bt2_mb,
    dst_bt2_stride_b,
    dst_bt2_mb,
    src_bt3_stride_b,
    src_bt3_mb,
    dst_bt3_stride_b,
    dst_bt3_mb,
    src_bt4_stride_b,
    src_bt4_mb,
    dst_bt4_stride_b,
    dst_bt4_mb,
    ZERO_SENTINEL: tl.constexpr,
):
    if lane == 0 and dst_bt0_mb > 0:
        _copy_bt_row_jit(
            src_bt0_ptr,
            dst_bt0_ptr,
            b,
            src_bs,
            src_bt0_mb,
            dst_bt0_mb,
            src_bt0_stride_b,
            dst_bt0_stride_b,
            batch_size,
            ZERO_SENTINEL,
        )
    elif lane == 1 and dst_bt1_mb > 0:
        _copy_bt_row_jit(
            src_bt1_ptr,
            dst_bt1_ptr,
            b,
            src_bs,
            src_bt1_mb,
            dst_bt1_mb,
            src_bt1_stride_b,
            dst_bt1_stride_b,
            batch_size,
            ZERO_SENTINEL,
        )
    elif lane == 2 and dst_bt2_mb > 0:
        _copy_bt_row_jit(
            src_bt2_ptr,
            dst_bt2_ptr,
            b,
            src_bs,
            src_bt2_mb,
            dst_bt2_mb,
            src_bt2_stride_b,
            dst_bt2_stride_b,
            batch_size,
            ZERO_SENTINEL,
        )
    elif lane == 3 and dst_bt3_mb > 0:
        _copy_bt_row_jit(
            src_bt3_ptr,
            dst_bt3_ptr,
            b,
            src_bs,
            src_bt3_mb,
            dst_bt3_mb,
            src_bt3_stride_b,
            dst_bt3_stride_b,
            batch_size,
            ZERO_SENTINEL,
        )
    elif lane == 4 and dst_bt4_mb > 0:
        _copy_bt_row_jit(
            src_bt4_ptr,
            dst_bt4_ptr,
            b,
            src_bs,
            src_bt4_mb,
            dst_bt4_mb,
            src_bt4_stride_b,
            dst_bt4_stride_b,
            batch_size,
            ZERO_SENTINEL,
        )


_LP_8_DNS = [f"{p}{i}" for p in ("l", "p") for i in range(8)]
_PL_8_DNS = [f"{p}{i}" for p in ("p", "l") for i in range(8)]
_BT_5_DNS = [
    f"{d}_bt{i}_{k}"
    for i in range(5)
    for d in ("src", "dst")
    for k in ("stride_b", "mb")
]


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "batch_size",
        "total_h_tok_kv",
        "h_indices_stride_t",
        "k_h_pad64",
        *_LP_8_DNS,
    ]
)
def _ernie_attn_build_prefill_meta_kernel(
    req_lp_ptr,
    il_dev_ptr,
    pl_dev_ptr,
    positions_ptr,
    doc_ids_ptr,
    req_start_q_ptr,
    req_len_q_ptr,
    req_prefix_ptr,
    req_seq_end_ptr,
    req_h_tok_base_ptr,
    req_h_blk_base_ptr,
    h_indices_ptr,
    h_topk_len_ptr,
    d_cu_kv_ptr,
    d_ks_ptr,
    d_ke_ptr,
    d_remote_lens_ptr,
    d_zero_offsets_ptr,
    num_tokens,
    batch_size,
    total_h_tok_kv,
    h_indices_stride_t,
    k_h_pad64,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    USE_SCALAR_LP: tl.constexpr,
    USE_DEV_LENS: tl.constexpr,
    HAS_DEV_PL: tl.constexpr,
    ZERO_D_OFFSETS: tl.constexpr,
    HAS_H: tl.constexpr,
    HAS_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WRITE_Q_INDICES: tl.constexpr = True,
    HAS_H_COMP: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    cu_q = tl.zeros((), dtype=tl.int32)
    cu_d = tl.zeros((), dtype=tl.int32)
    cu_ht = tl.zeros((), dtype=tl.int32)
    cu_hb = tl.zeros((), dtype=tl.int32)
    doc_id = tl.zeros((), dtype=tl.int32)
    doc_q_start = tl.zeros((), dtype=tl.int32)
    doc_l = tl.zeros((), dtype=tl.int32)
    doc_p = tl.zeros((), dtype=tl.int32)
    doc_d_base = tl.zeros((), dtype=tl.int32)
    doc_ht_base = tl.zeros((), dtype=tl.int32)
    doc_hb_base = tl.zeros((), dtype=tl.int32)

    for b in range(0, batch_size):
        lb, pb = _load_req_lp_jit(
            b,
            req_lp_ptr,
            il_dev_ptr,
            pl_dev_ptr,
            l0,
            l1,
            l2,
            l3,
            l4,
            l5,
            l6,
            l7,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            USE_SCALAR_LP,
            USE_DEV_LENS,
            HAS_DEV_PL,
        )
        seq_end = tl.where(lb > 0, pb + lb, 0)
        if b == pid:
            tl.store(req_start_q_ptr + pid, cu_q)
            tl.store(req_len_q_ptr + pid, lb)
            tl.store(req_prefix_ptr + pid, pb)
            tl.store(req_seq_end_ptr + pid, seq_end)
            if HAS_H:
                tl.store(req_h_tok_base_ptr + pid, cu_ht)
                tl.store(req_h_blk_base_ptr + pid, total_h_tok_kv + cu_hb)
            if HAS_D:
                tl.store(d_cu_kv_ptr + pid, cu_d)

        next_q = cu_q + lb
        is_owner = (pid >= cu_q) & (pid < next_q)
        doc_id = tl.where(is_owner, b, doc_id)
        doc_q_start = tl.where(is_owner, cu_q, doc_q_start)
        doc_l = tl.where(is_owner, lb, doc_l)
        doc_p = tl.where(is_owner, pb, doc_p)
        doc_d_base = tl.where(is_owner, cu_d, doc_d_base)
        doc_ht_base = tl.where(is_owner, cu_ht, doc_ht_base)
        doc_hb_base = tl.where(is_owner, total_h_tok_kv + cu_hb, doc_hb_base)

        n_tail = tl.where(lb > 0, tl.minimum(pb, 127), 0)
        cu_q = next_q
        cu_d += seq_end
        cu_ht += n_tail + lb
        cu_hb += (seq_end // 128) if HAS_H_COMP else 0

    if pid == batch_size and HAS_D:
        tl.store(d_cu_kv_ptr + pid, cu_d)
    if pid >= num_tokens:
        return

    p = doc_p + (pid.to(tl.int32) - doc_q_start)
    seq_end_doc = doc_p + doc_l
    tl.store(positions_ptr + pid, p)
    tl.store(doc_ids_ptr + pid, doc_id)
    if WRITE_Q_INDICES and HAS_D:
        rem_len = tl.minimum(tl.maximum(0, p - 127), seq_end_doc)
        tl.store(d_ks_ptr + pid, doc_d_base)
        tl.store(d_ke_ptr + pid, doc_d_base + rem_len)
        tl.store(d_remote_lens_ptr + pid, rem_len)
        if ZERO_D_OFFSETS:
            tl.store(d_zero_offsets_ptr + pid, 0)
    if WRITE_Q_INDICES and HAS_H:
        _write_h_sparse_indices_jit(
            h_indices_ptr,
            h_topk_len_ptr,
            pid,
            h_indices_stride_t,
            k_h_pad64,
            p,
            doc_p,
            doc_ht_base,
            doc_hb_base,
            seq_end_doc // 128,
            HAS_H_COMP,
            BLOCK_K,
        )


@triton.jit(
    do_not_specialize=["num_q_tokens", "batch_size", "h_indices_stride_t", "k_h_pad64"]
)
def _ernie_attn_build_cp_q_indices_kernel(
    q_pos_ptr,
    q_doc_ids_ptr,
    req_prefix_ptr,
    req_seq_end_ptr,
    req_h_tok_base_ptr,
    req_h_blk_base_ptr,
    h_indices_ptr,
    h_topk_len_ptr,
    d_cu_kv_ptr,
    d_ks_ptr,
    d_ke_ptr,
    d_remote_lens_ptr,
    num_q_tokens,
    batch_size,
    h_indices_stride_t,
    k_h_pad64,
    HAS_H: tl.constexpr,
    HAS_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_H_COMP: tl.constexpr = True,
):
    """Build rank-local Q sparse H/D indices against full-sequence global KV layout."""
    pid = tl.program_id(0).to(tl.int64)
    if pid >= num_q_tokens:
        return
    p = tl.load(q_pos_ptr + pid).to(tl.int32)
    doc_id = tl.maximum(
        0, tl.minimum(tl.load(q_doc_ids_ptr + pid).to(tl.int32), batch_size - 1)
    )
    doc_p = tl.load(req_prefix_ptr + doc_id).to(tl.int32)
    seq_end_doc = tl.load(req_seq_end_ptr + doc_id).to(tl.int32)
    if HAS_D:
        doc_d_base = tl.load(d_cu_kv_ptr + doc_id).to(tl.int32)
        rem_len = tl.minimum(tl.maximum(0, p - 127), seq_end_doc)
        tl.store(d_ks_ptr + pid, doc_d_base)
        tl.store(d_ke_ptr + pid, doc_d_base + rem_len)
        tl.store(d_remote_lens_ptr + pid, rem_len)
    if HAS_H:
        _write_h_sparse_indices_jit(
            h_indices_ptr,
            h_topk_len_ptr,
            pid,
            h_indices_stride_t,
            k_h_pad64,
            p,
            doc_p,
            tl.load(req_h_tok_base_ptr + doc_id).to(tl.int32),
            tl.load(req_h_blk_base_ptr + doc_id).to(tl.int32),
            seq_end_doc // 128,
            HAS_H_COMP,
            BLOCK_K,
        )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "src_bs",
        "q_len",
        "h_win_cap",
        "h_req_kv_stride",
        "h_indices_stride_t",
        "k_h_pad64",
        *_BT_5_DNS,
        *_PL_8_DNS,
    ]
)
def _ernie_attn_update_decode_graph_meta_kernel(
    lengths_dev_ptr,
    primary_bt_ptr,
    primary_bt_stride_b,
    primary_bt_mb,
    positions_ptr,
    doc_ids_ptr,
    req_start_q_ptr,
    req_len_q_ptr,
    req_prefix_ptr,
    req_seq_end_ptr,
    h_indices_ptr,
    h_topk_len_ptr,
    d_remote_lens_ptr,
    d_zero_offsets_ptr,
    src_bt0_ptr,
    dst_bt0_ptr,
    src_bt1_ptr,
    dst_bt1_ptr,
    src_bt2_ptr,
    dst_bt2_ptr,
    src_bt3_ptr,
    dst_bt3_ptr,
    src_bt4_ptr,
    dst_bt4_ptr,
    batch_size,
    src_bs,
    q_len,
    h_win_cap,
    h_req_kv_stride,
    h_indices_stride_t,
    k_h_pad64,
    src_bt0_stride_b,
    src_bt0_mb,
    dst_bt0_stride_b,
    dst_bt0_mb,
    src_bt1_stride_b,
    src_bt1_mb,
    dst_bt1_stride_b,
    dst_bt1_mb,
    src_bt2_stride_b,
    src_bt2_mb,
    dst_bt2_stride_b,
    dst_bt2_mb,
    src_bt3_stride_b,
    src_bt3_mb,
    dst_bt3_stride_b,
    dst_bt3_mb,
    src_bt4_stride_b,
    src_bt4_mb,
    dst_bt4_stride_b,
    dst_bt4_mb,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    IS_TARGET_VERIFY: tl.constexpr,
    USE_SCALAR_HOST: tl.constexpr,
    COPY_BT: tl.constexpr,
    CHECK_PRIMARY_BT_LIVE: tl.constexpr,
    HAS_H: tl.constexpr,
    HAS_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1).to(tl.int64)
    if b >= batch_size:
        return
    if COPY_BT and lane < 5:
        _copy_5_bt_lanes_jit(
            lane,
            b,
            src_bs,
            batch_size,
            src_bt0_ptr,
            dst_bt0_ptr,
            src_bt1_ptr,
            dst_bt1_ptr,
            src_bt2_ptr,
            dst_bt2_ptr,
            src_bt3_ptr,
            dst_bt3_ptr,
            src_bt4_ptr,
            dst_bt4_ptr,
            src_bt0_stride_b,
            src_bt0_mb,
            dst_bt0_stride_b,
            dst_bt0_mb,
            src_bt1_stride_b,
            src_bt1_mb,
            dst_bt1_stride_b,
            dst_bt1_mb,
            src_bt2_stride_b,
            src_bt2_mb,
            dst_bt2_stride_b,
            dst_bt2_mb,
            src_bt3_stride_b,
            src_bt3_mb,
            dst_bt3_stride_b,
            dst_bt3_mb,
            src_bt4_stride_b,
            src_bt4_mb,
            dst_bt4_stride_b,
            dst_bt4_mb,
            False,
        )
    in_src = b < src_bs
    if CHECK_PRIMARY_BT_LIVE:
        is_live = (
            _scan_bt_row_live_jit(primary_bt_ptr, b, primary_bt_stride_b, primary_bt_mb)
            if in_src
            else False
        )
    else:
        is_live = in_src
    if USE_SCALAR_HOST:
        pb_raw = _pick_scalar_8(b, p0, p1, p2, p3, p4, p5, p6, p7)
        lb_raw = _pick_scalar_8(b, l0, l1, l2, l3, l4, l5, l6, l7)
    else:
        if is_live:
            raw_v = tl.load(lengths_dev_ptr + b).to(tl.int32)
            pb_raw = raw_v if IS_TARGET_VERIFY else (raw_v - 1)
            lb_raw = q_len.to(tl.int32)
        else:
            pb_raw = tl.zeros((), dtype=tl.int32)
            lb_raw = tl.zeros((), dtype=tl.int32)
    start_pos = tl.where(is_live, tl.maximum(0, pb_raw), 0)
    eff_len = tl.where(is_live, lb_raw, 0)
    seq_end = tl.where(is_live, start_pos + eff_len, 0)
    if lane == 0:
        tl.store(req_start_q_ptr + b, (b * q_len).to(tl.int32))
        tl.store(req_len_q_ptr + b, eff_len)
        tl.store(req_prefix_ptr + b, start_pos)
        tl.store(req_seq_end_ptr + b, seq_end)
    if lane >= q_len:
        return
    t = b * q_len + lane
    r = lane.to(tl.int32)
    p = tl.where(is_live & (r < eff_len), start_pos + r, 0)
    tl.store(positions_ptr + t, p)
    tl.store(doc_ids_ptr + t, b.to(tl.int32))
    if HAS_D:
        tl.store(
            d_remote_lens_ptr + t,
            tl.where(is_live & (r < eff_len), tl.maximum(0, p - 127), 0),
        )
        tl.store(d_zero_offsets_ptr + t, 0)
    if HAS_H:
        if not (is_live & (r < eff_len)):
            tl.store(h_topk_len_ptr + t, 0)
            row_ptr = h_indices_ptr + t * h_indices_stride_t
            k_offs = tl.arange(0, BLOCK_K)
            for k_base in range(0, k_h_pad64, BLOCK_K):
                idx = k_base + k_offs
                tl.store(row_ptr + idx, -1, mask=idx < k_h_pad64)
            return
        req_base = (b * h_req_kv_stride).to(tl.int32)
        _write_h_sparse_indices_jit(
            h_indices_ptr,
            h_topk_len_ptr,
            t,
            h_indices_stride_t,
            k_h_pad64,
            p,
            start_pos,
            req_base,
            req_base + h_win_cap.to(tl.int32),
            h_req_kv_stride.to(tl.int32) - h_win_cap.to(tl.int32),
            True,
            BLOCK_K,
        )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "src_bs",
        "q_len",
        "primary_bt_stride_b",
        "primary_bt_mb",
        *_BT_5_DNS,
    ]
)
def _ernie_attn_update_draft_prefill_graph_meta_kernel(
    prefix_lengths_dev_ptr,
    input_lengths_dev_ptr,
    primary_bt_ptr,
    primary_bt_stride_b,
    primary_bt_mb,
    positions_ptr,
    doc_ids_ptr,
    req_start_q_ptr,
    req_len_q_ptr,
    req_prefix_ptr,
    req_seq_end_ptr,
    d_remote_lens_ptr,
    d_zero_offsets_ptr,
    src_bt0_ptr,
    dst_bt0_ptr,
    src_bt1_ptr,
    dst_bt1_ptr,
    src_bt2_ptr,
    dst_bt2_ptr,
    src_bt3_ptr,
    dst_bt3_ptr,
    src_bt4_ptr,
    dst_bt4_ptr,
    batch_size,
    src_bs,
    q_len,
    src_bt0_stride_b,
    src_bt0_mb,
    dst_bt0_stride_b,
    dst_bt0_mb,
    src_bt1_stride_b,
    src_bt1_mb,
    dst_bt1_stride_b,
    dst_bt1_mb,
    src_bt2_stride_b,
    src_bt2_mb,
    dst_bt2_stride_b,
    dst_bt2_mb,
    src_bt3_stride_b,
    src_bt3_mb,
    dst_bt3_stride_b,
    dst_bt3_mb,
    src_bt4_stride_b,
    src_bt4_mb,
    dst_bt4_stride_b,
    dst_bt4_mb,
    HAS_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1).to(tl.int64)
    if b >= batch_size:
        return
    if lane < 5:
        _copy_5_bt_lanes_jit(
            lane,
            b,
            src_bs,
            batch_size,
            src_bt0_ptr,
            dst_bt0_ptr,
            src_bt1_ptr,
            dst_bt1_ptr,
            src_bt2_ptr,
            dst_bt2_ptr,
            src_bt3_ptr,
            dst_bt3_ptr,
            src_bt4_ptr,
            dst_bt4_ptr,
            src_bt0_stride_b,
            src_bt0_mb,
            dst_bt0_stride_b,
            dst_bt0_mb,
            src_bt1_stride_b,
            src_bt1_mb,
            dst_bt1_stride_b,
            dst_bt1_mb,
            src_bt2_stride_b,
            src_bt2_mb,
            dst_bt2_stride_b,
            dst_bt2_mb,
            src_bt3_stride_b,
            src_bt3_mb,
            dst_bt3_stride_b,
            dst_bt3_mb,
            src_bt4_stride_b,
            src_bt4_mb,
            dst_bt4_stride_b,
            dst_bt4_mb,
            True,
        )
    if lane == 0:
        if b == 0:
            tl.store(req_seq_end_ptr + batch_size, 0)
        is_live = (
            _scan_bt_row_live_jit(primary_bt_ptr, b, primary_bt_stride_b, primary_bt_mb)
            if (b < src_bs)
            else False
        )
        cu_b = tl.zeros((), dtype=tl.int32)
        for i in range(0, src_bs):
            li = tl.maximum(0, tl.load(input_lengths_dev_ptr + i).to(tl.int32))
            cu_b = tl.where(i < b, cu_b + li, cu_b)
        lb_raw = (
            tl.maximum(0, tl.load(input_lengths_dev_ptr + b).to(tl.int32))
            if is_live
            else tl.zeros((), dtype=tl.int32)
        )
        is_req_active = is_live & (lb_raw > 0)
        pb_raw = (
            tl.maximum(0, tl.load(prefix_lengths_dev_ptr + b).to(tl.int32))
            if is_req_active
            else tl.zeros((), dtype=tl.int32)
        )
        tl.store(req_start_q_ptr + b, tl.where(is_req_active, cu_b, 0))
        tl.store(req_len_q_ptr + b, tl.where(is_req_active, lb_raw, 0))
        tl.store(req_prefix_ptr + b, pb_raw)
        tl.store(req_seq_end_ptr + b, tl.where(is_req_active, pb_raw + lb_raw, 0))
    if lane >= q_len:
        return
    t = b * q_len + lane
    t_i32 = t.to(tl.int32)
    cu_scan = tl.zeros((), dtype=tl.int32)
    owner_b = tl.zeros((), dtype=tl.int32)
    owner_q_start = tl.zeros((), dtype=tl.int32)
    for ob in range(0, src_bs):
        next_cu = cu_scan + tl.maximum(
            0, tl.load(input_lengths_dev_ptr + ob).to(tl.int32)
        )
        is_owner = (t_i32 >= cu_scan) & (t_i32 < next_cu)
        owner_b = tl.where(is_owner, ob, owner_b)
        owner_q_start = tl.where(is_owner, cu_scan, owner_q_start)
        cu_scan = next_cu
    tok_active = (
        _scan_bt_row_live_jit(
            primary_bt_ptr, owner_b.to(tl.int64), primary_bt_stride_b, primary_bt_mb
        )
        if ((src_bs > 0) & (t_i32 < cu_scan))
        else False
    )
    if tok_active:
        p = tl.maximum(0, tl.load(prefix_lengths_dev_ptr + owner_b).to(tl.int32)) + (
            t_i32 - owner_q_start
        )
        doc_id = owner_b
        rem_len = tl.maximum(0, p - 127)
    else:
        p = tl.zeros((), dtype=tl.int32)
        doc_id = batch_size.to(tl.int32)
        rem_len = tl.zeros((), dtype=tl.int32)
    tl.store(positions_ptr + t, p)
    tl.store(doc_ids_ptr + t, doc_id)
    if HAS_D:
        tl.store(d_remote_lens_ptr + t, rem_len)
        tl.store(d_zero_offsets_ptr + t, 0)


def _copy_i32_to_device(vals: List[int], device: torch.device) -> torch.Tensor:
    """Copy a small integer length vector to device, using pinned memory on CUDA."""
    if not vals:
        return torch.empty((0,), dtype=torch.int32, device=device)
    cpu = torch.tensor(vals, dtype=torch.int32)
    if device.type == "cuda":
        return cpu.pin_memory().to(device, non_blocking=True)
    return cpu.to(device)


def _to_device_i32(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move a tensor to ``device`` as contiguous ``int32`` without pageable H2D."""
    if tensor.device == device and tensor.dtype == torch.int32:
        return tensor.contiguous()
    if int(tensor.numel()) == 0:
        return torch.empty(tuple(tensor.shape), dtype=torch.int32, device=device)
    if not tensor.is_cuda and device.type == "cuda":
        cpu_i32 = (
            tensor if tensor.dtype == torch.int32 else tensor.to(dtype=torch.int32)
        )
        if not cpu_i32.is_contiguous():
            cpu_i32 = cpu_i32.contiguous()
        if not cpu_i32.is_pinned():
            cpu_i32 = cpu_i32.pin_memory()
        return cpu_i32.to(device=device, non_blocking=True)
    return tensor.to(device=device, dtype=torch.int32).contiguous()


def _extract_device_block_tables(
    attention_inputs: Any, kv_cache: Any, device: torch.device, batch_size: int
) -> Dict[str, torch.Tensor]:
    by_tag = as_attention_inputs_by_tag(attention_inputs, kv_cache)
    tables: Dict[str, torch.Tensor] = {}
    for tag, tagged in by_tag.items():
        bt = tagged.kv_cache_kernel_block_id_device
        if bt is not None and bt.numel() > 0:
            tables[str(tag)] = bt
    if not tables and batch_size > 0:
        # Unallocated / dummy fallback when no device block tables were
        # attached.  Zeros (not empty): downstream kernels treat block-table
        # entries as physical pool block ids guarded by "> 0", so
        # uninitialized ids could drive out-of-bounds pool writes.
        dummy = torch.zeros((batch_size, 1), dtype=torch.int32, device=device)
        tags = kv_cache.group_tags if kv_cache is not None else ALL_ERNIE55_TAGS
        for tag in tags:
            tables[str(tag)] = dummy
    return tables


def _build_empty_step_meta(
    args: Any,
    device: torch.device,
    *,
    is_prefill: bool,
    is_target_verify: bool = False,
) -> ErnieAttnStepMeta:
    """Return a zero-token ``ErnieAttnStepMeta`` so idle DP ranks enter MoE collectives."""
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    has_h, _, has_d = _layer_flags(args)
    k_h_pad64 = _sparse_indices_pad_align(device)
    empty_h_idx = (
        torch.empty((0, 1, k_h_pad64), dtype=torch.int32, device=device)
        if has_h
        else None
    )
    return ErnieAttnStepMeta(
        is_prefill=is_prefill,
        is_target_verify=is_target_verify,
        is_cuda_graph=False,
        batch_size=0,
        num_tokens=0,
        q_len_per_req=0,
        max_pos_hint=1,
        positions_i32=empty_i32,
        doc_ids_i32=empty_i32,
        req_start_q_i32=empty_i32,
        req_len_q_i32=empty_i32,
        req_prefix_i32=empty_i32,
        req_seq_end_i32=empty_i32,
        block_tables={},
        h_indices_i32=empty_h_idx,
        h_topk_len_i32=empty_i32 if has_h else None,
        h_total_kv_rows=0,
        h_max_gather_rows=0,
        h_max_new_blocks_per_req=0,
        req_h_tok_kv_base_i32=empty_i32 if has_h else None,
        req_h_blk_kv_base_i32=empty_i32 if has_h else None,
        d_remote_lens_i32=empty_i32 if has_d else None,
        d_zero_offsets_i32=empty_i32 if (has_d and not is_prefill) else None,
        d_cu_kv_i32=(
            torch.zeros((1,), dtype=torch.int32, device=device)
            if (has_d and is_prefill)
            else None
        ),
        d_ks_i32=empty_i32 if (has_d and is_prefill) else None,
        d_ke_i32=empty_i32 if (has_d and is_prefill) else None,
        d_total_kv=0,
        d_max_seqlen_k=0,
    )


def _build_fused_prefill_meta_from_lengths(
    args: Any,
    kv_cache: Any,
    attention_inputs: Any,
    total_tokens: int,
    device: torch.device,
    il_list: List[int],
    pl_list: List[int],
    *,
    is_s_padded: bool = False,
    il_dev_gpu: Optional[torch.Tensor] = None,
    pl_dev_gpu: Optional[torch.Tensor] = None,
    write_q_indices: bool = True,
    is_prefill: bool = True,
    is_target_verify: bool = False,
    block_tables: Optional[Dict[str, torch.Tensor]] = None,
    max_pos_hint_override: Optional[int] = None,
) -> Tuple[ErnieAttnStepMeta, int]:
    B = len(il_list)
    if len(pl_list) != B:
        raise RuntimeError(f"{INPUTS_TAG}: prefix_lengths {len(pl_list)} != batch {B}")

    has_h, has_h_comp, has_d = _layer_flags(args)

    req_bounds: List[Tuple[int, int, int]] = []
    cu_q = 0
    total_h_tok_kv = 0
    total_h_blk_kv = 0
    max_h_blk = 0
    max_gather_rows = 1
    max_new_blk = 0
    total_d_kv = 0
    max_seqlen_k = 0
    max_pos_hint = 1

    for L_b, P_b in zip(il_list, pl_list):
        if L_b < 0 or P_b < 0:
            raise RuntimeError(
                f"{INPUTS_TAG}: negative prefill length={L_b} or prefix={P_b}"
            )
        req_bounds.append((cu_q, L_b, P_b))
        cu_q += L_b
        if L_b > 0:
            seq_end = P_b + L_b
            max_pos_hint = max(max_pos_hint, seq_end)
            n_tail = min(P_b, 127)
            n_blk = (seq_end // 128) if has_h_comp else 0
            j0 = (P_b // 128) if has_h_comp else 0
            total_h_tok_kv += n_tail + L_b
            total_h_blk_kv += n_blk
            max_h_blk = max(max_h_blk, n_blk)
            max_gather_rows = max(max_gather_rows, n_tail + L_b + n_blk)
            max_new_blk = max(max_new_blk, max(0, n_blk - j0))
            total_d_kv += seq_end
            max_seqlen_k = max(max_seqlen_k, seq_end)

    if cu_q != int(total_tokens):
        raise RuntimeError(
            f"{INPUTS_TAG}: input_lengths sum {cu_q} != tokens {total_tokens}"
        )

    if block_tables is None:
        validate_cpu_block_tables(
            attention_inputs, kv_cache, req_bounds, is_s_padded=is_s_padded
        )
        block_tables = _extract_device_block_tables(
            attention_inputs, kv_cache, device, B
        )

    T = int(total_tokens)
    (
        positions_i32,
        doc_ids_i32,
        req_start_q_i32,
        req_len_q_i32,
        req_prefix_i32,
        req_seq_end_i32,
    ) = _alloc_step_base_i32(T, B, device)
    k_h_pad64 = _align_sparse_k(int(args.window_size) + max_h_blk, device)
    h_indices_i32 = (
        _e32((T, 1, k_h_pad64), device)
        if (has_h and write_q_indices)
        else positions_i32
    )
    h_topk_len_i32 = (
        _e32((T,), device) if (has_h and write_q_indices) else positions_i32
    )
    req_h_tok_base_i32 = _e32((max(B, 1),), device) if has_h else req_start_q_i32
    req_h_blk_base_i32 = _e32((max(B, 1),), device) if has_h else req_start_q_i32
    d_cu_kv_i32 = _e32((B + 1,), device) if has_d else req_start_q_i32
    d_ks_i32, d_ke_i32, d_remote_lens_i32 = (
        (_e32((T,), device), _e32((T,), device), _e32((T,), device))
        if (has_d and write_q_indices)
        else (positions_i32, positions_i32, positions_i32)
    )
    d_zero_offsets_i32 = _e32((T,), device) if (has_d and not is_prefill) else None

    if B > 0 or T > 0:
        has_dev_il = (
            il_dev_gpu is not None
            and il_dev_gpu.is_cuda
            and int(il_dev_gpu.numel()) >= B
        )
        has_dev_pl = (
            has_dev_il
            and pl_dev_gpu is not None
            and pl_dev_gpu.is_cuda
            and int(pl_dev_gpu.numel()) >= B
        )
        use_dev_lens = has_dev_il and (has_dev_pl or not any(pl_list))
        use_scalar = (not use_dev_lens) and (B <= 8)
        l_pad, p_pad = [0] * 8, [0] * 8
        req_lp_dev = il_arg = pl_arg = req_start_q_i32
        if use_dev_lens:
            assert il_dev_gpu is not None
            il_arg = il_dev_gpu
            if has_dev_pl and pl_dev_gpu is not None:
                pl_arg = pl_dev_gpu
        elif use_scalar:
            l_pad, p_pad = il_list + [0] * (8 - B), pl_list + [0] * (8 - B)
        else:
            req_lp_dev = _copy_i32_to_device(
                [v for pair in zip(il_list, pl_list) for v in pair], device
            )

        _ernie_attn_build_prefill_meta_kernel[(max(T, B + 1),)](
            req_lp_dev,
            il_arg,
            pl_arg,
            positions_i32,
            doc_ids_i32,
            req_start_q_i32,
            req_len_q_i32,
            req_prefix_i32,
            req_seq_end_i32,
            req_h_tok_base_i32,
            req_h_blk_base_i32,
            h_indices_i32,
            h_topk_len_i32,
            d_cu_kv_i32,
            d_ks_i32,
            d_ke_i32,
            d_remote_lens_i32,
            d_zero_offsets_i32 if d_zero_offsets_i32 is not None else positions_i32,
            T,
            B,
            total_h_tok_kv,
            (
                h_indices_i32.stride(0)
                if (write_q_indices and has_h and T > 0)
                else k_h_pad64
            ),
            k_h_pad64,
            *l_pad,
            *p_pad,
            USE_SCALAR_LP=use_scalar,
            USE_DEV_LENS=use_dev_lens,
            HAS_DEV_PL=has_dev_pl,
            ZERO_D_OFFSETS=(has_d and not is_prefill),
            HAS_H=has_h,
            HAS_D=has_d,
            HAS_H_COMP=has_h_comp,
            BLOCK_K=128 if k_h_pad64 >= 128 else 64,
            WRITE_Q_INDICES=bool(write_q_indices),
            num_warps=4,
        )

    final_max_pos_hint = (
        max_pos_hint if max_pos_hint_override is None else max_pos_hint_override
    )
    h_persist_plan = (
        _build_h_persist_plan(
            kv_cache,
            block_tables,
            positions_i32,
            doc_ids_i32,
            req_seq_end_i32,
            T,
            B,
            has_h_comp,
            device,
        )
        if (is_prefill and has_h and T > 0 and B > 0)
        else None
    )
    meta = ErnieAttnStepMeta(
        is_prefill=is_prefill,
        is_target_verify=is_target_verify,
        is_cuda_graph=False,
        batch_size=B,
        num_tokens=T,
        q_len_per_req=0,
        max_pos_hint=final_max_pos_hint,
        positions_i32=positions_i32,
        doc_ids_i32=doc_ids_i32,
        req_start_q_i32=req_start_q_i32,
        req_len_q_i32=req_len_q_i32,
        req_prefix_i32=req_prefix_i32,
        req_seq_end_i32=req_seq_end_i32,
        block_tables=block_tables,
        h_indices_i32=h_indices_i32 if (has_h and write_q_indices) else None,
        h_topk_len_i32=h_topk_len_i32 if (has_h and write_q_indices) else None,
        h_total_kv_rows=total_h_tok_kv + total_h_blk_kv,
        h_max_gather_rows=max_gather_rows,
        h_max_new_blocks_per_req=max_new_blk,
        req_h_tok_kv_base_i32=req_h_tok_base_i32 if has_h else None,
        req_h_blk_kv_base_i32=req_h_blk_base_i32 if has_h else None,
        d_remote_lens_i32=d_remote_lens_i32 if (has_d and write_q_indices) else None,
        d_zero_offsets_i32=d_zero_offsets_i32,
        d_cu_kv_i32=d_cu_kv_i32 if (has_d and is_prefill) else None,
        d_ks_i32=d_ks_i32 if (has_d and write_q_indices and is_prefill) else None,
        d_ke_i32=d_ke_i32 if (has_d and write_q_indices and is_prefill) else None,
        d_total_kv=total_d_kv if is_prefill else 0,
        d_max_seqlen_k=max_seqlen_k if is_prefill else 0,
        d_max_ctx_len=(
            4096 if is_prefill else max(128, _align_up(final_max_pos_hint, 128))
        ),
        h_persist_plan=h_persist_plan,
        all_prefix_zero=is_prefill and (B > 0) and all(int(p) == 0 for p in pl_list),
    )
    return meta, k_h_pad64


def build_fused_prefill_meta(
    args: Any,
    kv_cache: Any,
    attention_inputs: Any,
    total_tokens: int,
    device: torch.device,
) -> ErnieAttnStepMeta:
    """Build layer-shared ``ErnieAttnStepMeta`` for fused paged prefill."""
    attn = primary_attention_inputs(attention_inputs, kv_cache)
    if attn is None:
        raise RuntimeError(f"{INPUTS_TAG}: PyModelInputs carries no attention inputs")
    if int(total_tokens) == 0:
        return _build_empty_step_meta(args, device, is_prefill=True)
    is_s_padded = bool(attn.is_s_padded)

    il_cpu = attn.input_lengths
    if il_cpu is None or il_cpu.is_cuda or il_cpu.numel() == 0:
        il_dev = attn.input_lengths_device
        if il_dev is None or il_dev.numel() == 0:
            raise RuntimeError(f"{INPUTS_TAG}: prefill without input_lengths")
        # Unpadded single-request prefill: the token count IS the length.
        il_list = (
            [int(total_tokens)]
            if (int(il_dev.numel()) == 1 and not is_s_padded)
            else _i32_list(il_dev)
        )
    else:
        il_list = _i32_list(il_cpu)

    B = len(il_list)
    pl_cpu = attn.prefix_lengths
    if pl_cpu is None or pl_cpu.is_cuda or pl_cpu.numel() == 0:
        pl_dev = attn.prefix_lengths_device
        if pl_dev is not None and pl_dev.numel() == B:
            try:
                ctx_kv = int(attn.context_total_kv_length)
            except AttributeError:
                ctx_kv = 0
            pl_list = (
                [ctx_kv - int(total_tokens)]
                if (B == 1 and not is_s_padded and ctx_kv >= int(total_tokens))
                else _i32_list(pl_dev)
            )
        else:
            pl_list = [0] * B
    else:
        pl_list = _i32_list(pl_cpu)

    il_dev_gpu = attn.input_lengths_device
    if il_dev_gpu is None and il_cpu is not None and il_cpu.is_cuda:
        il_dev_gpu = il_cpu
    pl_dev_gpu = attn.prefix_lengths_device
    if pl_dev_gpu is None and pl_cpu is not None and pl_cpu.is_cuda:
        pl_dev_gpu = pl_cpu

    meta, _ = _build_fused_prefill_meta_from_lengths(
        args,
        kv_cache,
        attention_inputs,
        total_tokens,
        device,
        il_list,
        pl_list,
        is_s_padded=is_s_padded,
        il_dev_gpu=il_dev_gpu,
        pl_dev_gpu=pl_dev_gpu,
        write_q_indices=True,
    )
    return meta


def build_fused_cp_prefill_meta(
    args: Any,
    kv_cache: Any,
    attention_inputs: Any,
    cp_ctx: Any,
    total_local_tokens: int,
    device: torch.device,
) -> ErnieAttnStepMeta:
    """Build dual Q-local + KV-global ``ErnieAttnStepMeta`` for CP+EP paged prefill."""
    attn = primary_attention_inputs(attention_inputs, kv_cache)
    if attn is None:
        raise RuntimeError(f"{INPUTS_TAG}: PyModelInputs carries no attention inputs")
    T_local = int(total_local_tokens)
    seq_len_full = int(cp_ctx.seq_len_full)
    if T_local == 0 or seq_len_full == 0:
        return _build_empty_step_meta(args, device, is_prefill=True)

    is_s_padded = bool(attn.is_s_padded)
    il_host = cp_ctx.input_lengths_global_host
    if il_host is not None:
        il_list = [int(x) for x in il_host]
    else:
        il_g = cp_ctx.input_lengths_global
        il_list = (
            _i32_list(il_g)
            if (il_g is not None and int(il_g.numel()) > 1)
            else [seq_len_full]
        )
    B = len(il_list)

    pl_host = cp_ctx.prefix_lengths_host
    if pl_host is not None:
        pl_list = [int(x) for x in pl_host]
    else:
        pl_g = cp_ctx.prefix_lengths
        if pl_g is not None and int(pl_g.numel()) >= B:
            pl_list = (
                [int(cp_ctx.prefix_length)]
                if (pl_g.is_cuda and B == 1)
                else _i32_list(pl_g, B)
            )
        else:
            pl_list = [int(cp_ctx.prefix_length)] * B

    kv_meta, k_h_pad64 = _build_fused_prefill_meta_from_lengths(
        args,
        kv_cache,
        attention_inputs,
        seq_len_full,
        device,
        il_list,
        pl_list,
        is_s_padded=is_s_padded,
        il_dev_gpu=cp_ctx.input_lengths_global,
        pl_dev_gpu=cp_ctx.prefix_lengths,
        write_q_indices=False,
    )

    q_positions_i32 = _to_device_i32(cp_ctx.global_positions, device)
    req_id_tok = cp_ctx.req_id_per_token
    if req_id_tok is not None and int(req_id_tok.numel()) == T_local:
        q_doc_ids_i32 = _to_device_i32(req_id_tok, device)
    else:
        q_doc_ids_i32 = torch.zeros((T_local,), dtype=torch.int32, device=device)

    has_h, has_h_comp, has_d = _layer_flags(args)
    h_indices_i32, h_topk_len_i32 = (
        (_e32((T_local, 1, k_h_pad64), device), _e32((T_local,), device))
        if has_h
        else (q_positions_i32, q_positions_i32)
    )
    d_ks_i32, d_ke_i32, d_remote_lens_i32 = (
        (_e32((T_local,), device), _e32((T_local,), device), _e32((T_local,), device))
        if has_d
        else (q_positions_i32, q_positions_i32, q_positions_i32)
    )

    if T_local > 0 and B > 0:
        _ernie_attn_build_cp_q_indices_kernel[(T_local,)](
            q_positions_i32,
            q_doc_ids_i32,
            kv_meta.req_prefix_i32,
            kv_meta.req_seq_end_i32,
            (
                kv_meta.req_h_tok_kv_base_i32
                if kv_meta.req_h_tok_kv_base_i32 is not None
                else q_positions_i32
            ),
            (
                kv_meta.req_h_blk_kv_base_i32
                if kv_meta.req_h_blk_kv_base_i32 is not None
                else q_positions_i32
            ),
            h_indices_i32,
            h_topk_len_i32,
            kv_meta.d_cu_kv_i32 if kv_meta.d_cu_kv_i32 is not None else q_positions_i32,
            d_ks_i32,
            d_ke_i32,
            d_remote_lens_i32,
            T_local,
            B,
            h_indices_i32.stride(0) if has_h else k_h_pad64,
            k_h_pad64,
            HAS_H=has_h,
            HAS_D=has_d,
            BLOCK_K=128 if k_h_pad64 >= 128 else 64,
            HAS_H_COMP=has_h_comp,
            num_warps=4,
        )

    cp_h_comp_plan = (
        _build_cp_h_comp_plan(cp_ctx, il_list, pl_list, T_local, device)
        if (has_h_comp and HCA_KV_TAG in kv_meta.block_tables)
        else None
    )
    return ErnieAttnStepMeta(
        is_prefill=True,
        is_target_verify=False,
        is_cuda_graph=False,
        batch_size=B,
        num_tokens=seq_len_full,
        q_len_per_req=0,
        max_pos_hint=kv_meta.max_pos_hint,
        positions_i32=q_positions_i32,
        doc_ids_i32=q_doc_ids_i32,
        req_start_q_i32=kv_meta.req_start_q_i32,
        req_len_q_i32=kv_meta.req_len_q_i32,
        req_prefix_i32=kv_meta.req_prefix_i32,
        req_seq_end_i32=kv_meta.req_seq_end_i32,
        block_tables=kv_meta.block_tables,
        h_indices_i32=h_indices_i32 if has_h else None,
        h_topk_len_i32=h_topk_len_i32 if has_h else None,
        h_total_kv_rows=kv_meta.h_total_kv_rows,
        h_max_gather_rows=kv_meta.h_max_gather_rows,
        h_max_new_blocks_per_req=kv_meta.h_max_new_blocks_per_req,
        req_h_tok_kv_base_i32=kv_meta.req_h_tok_kv_base_i32,
        req_h_blk_kv_base_i32=kv_meta.req_h_blk_kv_base_i32,
        d_remote_lens_i32=d_remote_lens_i32 if has_d else None,
        d_cu_kv_i32=kv_meta.d_cu_kv_i32,
        d_ks_i32=d_ks_i32 if has_d else None,
        d_ke_i32=d_ke_i32 if has_d else None,
        d_total_kv=kv_meta.d_total_kv,
        d_max_seqlen_k=kv_meta.d_max_seqlen_k,
        cp_ctx=cp_ctx,
        cp_kv_write_meta=kv_meta,
        cp_h_comp_plan=cp_h_comp_plan,
        all_prefix_zero=kv_meta.all_prefix_zero,
    )


def _get_cp_async_workspace(meta: ErnieAttnStepMeta) -> Any:
    if meta.cp_async_state is None:
        from rtp_llm.models_py.modules.ernie55.sparse_attn.cp_async import (
            CPVarlenAsyncWorkspace,
        )

        meta.cp_async_state = CPVarlenAsyncWorkspace()
    return meta.cp_async_state


def _probe_dg_paged_indexer_eb(
    args: Any, kv_cache: Any, device: torch.device
) -> Optional[int]:
    d_layer_id = next(
        (i for i in range(int(args.n_layers)) if not args.is_h_layer(i)), None
    )
    if d_layer_id is None:
        return None
    _, _, idx_block_stride_bytes, idx_entry_bytes, _, _, idx_eb = (
        fused_indexer_pool_views(kv_cache, d_layer_id, INDEXER_KV_TAG)
    )
    if can_use_dg_paged_indexer(
        int(args.index_n_heads), idx_eb, idx_entry_bytes, idx_block_stride_bytes, device
    ):
        return int(idx_eb)
    return None


def _launch_decode_graph_meta_kernel(
    grid: Tuple[int, int], *args: Any, k_h_pad64: int, **kwargs: Any
) -> None:
    _ernie_attn_update_decode_graph_meta_kernel[grid](
        *args, BLOCK_K=128 if k_h_pad64 >= 128 else 64, num_warps=4, **kwargs
    )


def allocate_decode_graph_meta(
    args: Any,
    kv_cache: Any,
    max_batch_size: int,
    q_len: int,
    is_target_verify: bool,
    device: torch.device,
    *,
    block_table_caps: Optional[Dict[str, int]] = None,
    is_draft_prefill: bool = False,
) -> ErnieAttnStepMeta:
    """Pre-allocate persistent fixed-address GPU buffers for ``Ernie55DecodeFmhaImpl``."""
    B = max(int(max_batch_size), 1)
    q_len = max(int(q_len), 1)
    T = B * q_len
    max_seq_len = max(int(args.max_seq_len), 256)
    has_h, has_h_comp, has_d = _layer_flags(args)

    group_tags = [str(t) for t in kv_cache.group_tags]
    block_tables: Dict[str, torch.Tensor] = {}
    for tag in group_tags:
        if tag not in ALL_ERNIE55_TAGS:
            continue
        tpb, _ = pool_geometry_for_tag(kv_cache, tag)
        default_cap = max((max_seq_len + 256 + tpb - 1) // tpb + 2, 8)
        cap_override = (
            int(block_table_caps[tag])
            if (block_table_caps is not None and tag in block_table_caps)
            else 0
        )
        mb_cap = max(default_cap, cap_override)
        block_tables[tag] = torch.empty(
            (B + 1, mb_cap), dtype=torch.int32, device=device
        )

    (
        positions_i32,
        doc_ids_i32,
        req_start_q_i32,
        req_len_q_i32,
        req_prefix_i32,
        req_seq_end_i32,
    ) = _alloc_step_base_i32(T, B, device, seq_end_rows=B + 1)

    if has_h:
        h_win_cap, h_req_kv_stride, k_h_pad64, h_max_new_blocks = (
            _compute_h_decode_layout(
                args,
                kv_cache,
                block_tables,
                has_h_comp,
                q_len,
                max(max_seq_len // 128 + 2, 4),
                device,
            )
        )
        h_indices_i32 = torch.empty((T, 1, k_h_pad64), dtype=torch.int32, device=device)
        h_topk_len_i32 = torch.empty((T,), dtype=torch.int32, device=device)
        h_kv_table_buf = torch.empty(
            (B * h_req_kv_stride, 1, int(args.h_head_dim)),
            dtype=torch.bfloat16,
            device=device,
        )
    else:
        h_win_cap, h_req_kv_stride, h_max_new_blocks = 128, 128, 1
        h_indices_i32 = h_topk_len_i32 = h_kv_table_buf = None

    if has_d:
        d_ctx_cap = max(128, _align_up(max_seq_len, 128))
        k_d_pad64 = _align_sparse_k(
            int(args.index_topk) + int(args.window_size), device
        )
        d_remote_lens_i32 = torch.empty((T,), dtype=torch.int32, device=device)
        d_zero_offsets_i32 = torch.empty((T,), dtype=torch.int32, device=device)
        d_top_remote_buf = torch.empty(
            (T, int(args.index_topk)), dtype=torch.int32, device=device
        )
        d_indices_buf = torch.empty((T, 1, k_d_pad64), dtype=torch.int32, device=device)
        d_topk_len_buf = torch.empty((T,), dtype=torch.int32, device=device)

        d_dg_bt_buf: Optional[torch.Tensor] = None
        d_logits_buf: Optional[torch.Tensor] = None
        dg_eb = (
            _probe_dg_paged_indexer_eb(args, kv_cache, device)
            if INDEXER_KV_TAG in block_tables
            else None
        )
        if dg_eb is not None:
            idx_mb = int(block_tables[INDEXER_KV_TAG].shape[1])
            dg_rows = B if ((not is_draft_prefill) and q_len > 1) else T
            d_dg_bt_buf = torch.empty(
                (dg_rows, idx_mb * (dg_eb // 64)), dtype=torch.int32, device=device
            )
        else:
            d_logits_buf = torch.empty(
                (T, d_ctx_cap), dtype=torch.float32, device=device
            )

        d_layer_id = next(
            i for i in range(int(args.n_layers)) if not args.is_h_layer(i)
        )
        d_pool_probe = kv_cache.get_layer_cache(int(d_layer_id), D_KV_TAG).kv_cache_base
        d_probe_eb = int(kv_cache.get_entries_per_block(D_KV_TAG))
        d_probe_entry = (
            int(d_pool_probe.shape[1])
            * int(d_pool_probe.element_size())
            // max(1, d_probe_eb)
        )
        if d_probe_entry == 656:
            d_selected_kv_buf = None
        elif d_probe_entry == 416 or (
            fused_typed_pool_2d(kv_cache, d_layer_id, D_KV_TAG, torch.bfloat16, 576)[1]
            % 576
            != 0
        ):
            d_selected_kv_buf = torch.empty(
                (T * k_d_pad64, 1, 576), dtype=torch.bfloat16, device=device
            )
        else:
            d_selected_kv_buf = None
    else:
        d_ctx_cap = 128
        d_remote_lens_i32 = d_zero_offsets_i32 = d_logits_buf = d_dg_bt_buf = None
        d_top_remote_buf = d_indices_buf = d_topk_len_buf = d_selected_kv_buf = None

    d_topk_workspace_buf: Optional[torch.Tensor] = None
    h_sm120_out_gmk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    h_sm120_z_gmr: Optional[torch.Tensor] = None
    if device.type == "cuda" and is_sm12x(device):
        if has_d:
            d_topk_workspace_buf = allocate_sm120_topk_workspace(device, max_rows=T)
        if has_h:
            m_buf = max(64, _align_up(T, 64))
            g_dim = int(args.o_groups)
            dg_dim = (int(args.h_heads) // g_dim) * int(args.h_head_dim)
            r_dim = int(args.o_lora_rank)
            h_sm120_out_gmk = (
                torch.empty(
                    (g_dim, m_buf, dg_dim), dtype=torch.float8_e4m3fn, device=device
                ),
                allocate_masked_fp8_scale(
                    g_dim, m_buf, dg_dim, device=device, scale_ue8m0=True
                ),
            )
            h_sm120_z_gmr = torch.empty(
                (g_dim, m_buf, r_dim), dtype=torch.bfloat16, device=device
            )

    elif device.type == "cuda" and has_d and get_sm(device)[0] >= 10:
        d_topk_workspace_buf = torch.empty((64,), dtype=torch.uint8, device=device)

    return ErnieAttnStepMeta(
        is_prefill=False,
        is_target_verify=bool(is_target_verify),
        is_cuda_graph=True,
        batch_size=B,
        num_tokens=T,
        q_len_per_req=q_len,
        max_pos_hint=max_seq_len,
        positions_i32=positions_i32,
        doc_ids_i32=doc_ids_i32,
        req_start_q_i32=req_start_q_i32,
        req_len_q_i32=req_len_q_i32,
        req_prefix_i32=req_prefix_i32,
        req_seq_end_i32=req_seq_end_i32,
        block_tables=block_tables,
        h_indices_i32=h_indices_i32,
        h_topk_len_i32=h_topk_len_i32,
        h_total_kv_rows=B * h_req_kv_stride,
        h_win_cap=h_win_cap,
        h_req_kv_stride=h_req_kv_stride,
        h_max_gather_rows=h_req_kv_stride,
        h_max_new_blocks_per_req=h_max_new_blocks,
        h_kv_table_buf=h_kv_table_buf,
        d_remote_lens_i32=d_remote_lens_i32,
        d_zero_offsets_i32=d_zero_offsets_i32,
        d_max_ctx_len=d_ctx_cap,
        d_logits_buf=d_logits_buf,
        d_top_remote_buf=d_top_remote_buf,
        d_indices_buf=d_indices_buf,
        d_topk_len_buf=d_topk_len_buf,
        d_selected_kv_buf=d_selected_kv_buf,
        is_draft_prefill=bool(is_draft_prefill),
        d_dg_bt_buf=d_dg_bt_buf,
        d_topk_workspace_buf=d_topk_workspace_buf,
        h_sm120_out_gmk=h_sm120_out_gmk,
        h_sm120_z_gmr=h_sm120_z_gmr,
    )


def prepare_d_indexer_step_meta(
    meta: ErnieAttnStepMeta, kv_cache: Any, args: Any
) -> None:
    """Hoist D-layer DeepGEMM paged indexer block-table & schedule metadata to 1x/step."""
    if (
        meta.is_prefill
        or meta.d_remote_lens_i32 is None
        or meta.num_tokens <= 0
        or INDEXER_KV_TAG not in meta.block_tables
    ):
        return
    idx_eb = _probe_dg_paged_indexer_eb(args, kv_cache, meta.d_remote_lens_i32.device)
    if idx_eb is None:
        return
    dg_bt, schedule, dg_next_n = prepare_d_indexer_dg_paged_step(
        meta.block_tables[INDEXER_KV_TAG],
        meta.doc_ids_i32,
        meta.d_remote_lens_i32,
        idx_eb,
        batch_size=meta.batch_size,
        q_len_per_req=meta.q_len_per_req,
        is_draft_prefill=meta.is_draft_prefill,
        dg_bt_buf=meta.d_dg_bt_buf,
    )
    meta.d_dg_bt_active = dg_bt
    meta.d_dg_schedule = schedule
    meta.d_dg_next_n = dg_next_n


def clear_d_indexer_step_meta(meta: ErnieAttnStepMeta) -> None:
    """Clear per-step DeepGEMM indexer metadata references after the layer loop."""
    meta.d_dg_bt_active = None
    meta.d_dg_schedule = None
    meta.d_dg_next_n = 0
    meta.d_mla_sched_cache = None


def update_decode_graph_meta_in_place(
    meta: ErnieAttnStepMeta,
    src_lengths_dev: torch.Tensor,
    src_block_tables: Dict[str, torch.Tensor],
    *,
    primary_live_tag: str,
    src_input_lengths_dev: Optional[torch.Tensor] = None,
    is_draft_prefill: bool = False,
) -> None:
    """Update persistent ``ErnieAttnStepMeta`` in-place in 1 CUDA launch (0 syncs, 0 ATen)."""
    meta.d_mla_sched_cache = None
    src_bs = int(src_lengths_dev.numel()) if src_lengths_dev is not None else 0
    if is_draft_prefill:
        src_il_bs = (
            int(src_input_lengths_dev.numel())
            if src_input_lengths_dev is not None
            else 0
        )
        src_bs = min(src_bs, src_il_bs)

    # Choose the live-detection block table (prefer a FULL pool when present so long SWA tails never look empty)
    primary_src_bt = (
        src_block_tables[primary_live_tag]
        if primary_live_tag in src_block_tables
        else None
    )
    if primary_src_bt is None or primary_src_bt.numel() == 0:
        primary_src_bt = next(iter(src_block_tables.values()), None)

    if meta.positions_i32.is_cuda:
        cpp_fn = (
            _CPP_UPDATE_DRAFT_PREFILL_GRAPH_META
            if is_draft_prefill
            else _CPP_UPDATE_DECODE_GRAPH_META
        )
        if cpp_fn is not None:
            src_bts_list = [
                src_block_tables[tag] if tag in src_block_tables else None
                for tag in ALL_ERNIE55_TAGS
            ]
            dst_bts_list = [
                meta.block_tables[tag] if tag in meta.block_tables else None
                for tag in ALL_ERNIE55_TAGS
            ]
            if is_draft_prefill:
                if cpp_fn(
                    src_lengths_dev,
                    src_input_lengths_dev,
                    primary_src_bt,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    meta.req_start_q_i32,
                    meta.req_len_q_i32,
                    meta.req_prefix_i32,
                    meta.req_seq_end_i32,
                    meta.d_remote_lens_i32,
                    meta.d_zero_offsets_i32,
                    src_bts_list,
                    dst_bts_list,
                    int(meta.batch_size),
                    src_bs,
                    int(meta.q_len_per_req),
                ):
                    return
            else:
                k_h_pad64 = (
                    int(meta.h_indices_i32.shape[-1])
                    if meta.h_indices_i32 is not None
                    else 0
                )
                if cpp_fn(
                    src_lengths_dev,
                    primary_src_bt,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    meta.req_start_q_i32,
                    meta.req_len_q_i32,
                    meta.req_prefix_i32,
                    meta.req_seq_end_i32,
                    meta.h_indices_i32,
                    meta.h_topk_len_i32,
                    meta.d_remote_lens_i32,
                    meta.d_zero_offsets_i32,
                    src_bts_list,
                    dst_bts_list,
                    int(meta.batch_size),
                    src_bs,
                    int(meta.q_len_per_req),
                    int(meta.h_win_cap),
                    int(meta.h_req_kv_stride),
                    k_h_pad64,
                    bool(meta.is_target_verify),
                    True,
                    True,
                ):
                    return

    dummy = meta.positions_i32
    if primary_src_bt is not None and primary_src_bt.numel() > 0:
        src_bs = min(src_bs, int(primary_src_bt.shape[0]))
        prim_ptr, prim_stride_b, prim_mb = (
            primary_src_bt,
            int(primary_src_bt.stride(0)),
            int(primary_src_bt.shape[1]),
        )
    else:
        src_bs, prim_ptr, prim_stride_b, prim_mb = 0, dummy, 0, 0

    bt_ptr_pairs: List[torch.Tensor] = []
    bt_dims_flat: List[int] = []
    for tag in ALL_ERNIE55_TAGS:
        dst_bt = meta.block_tables[tag] if tag in meta.block_tables else None
        src_bt = src_block_tables[tag] if tag in src_block_tables else None
        has_src = src_bt is not None and src_bt.numel() > 0
        bt_ptr_pairs.extend(
            (src_bt if has_src else dummy, dst_bt if dst_bt is not None else dummy)
        )
        bt_dims_flat.extend(
            (
                int(src_bt.stride(0)) if has_src else 0,
                int(src_bt.shape[1]) if has_src else 0,
                int(dst_bt.stride(0)) if dst_bt is not None else 0,
                int(dst_bt.shape[1]) if dst_bt is not None else 0,
            )
        )

    has_h = meta.h_indices_i32 is not None
    has_d = meta.d_remote_lens_i32 is not None
    default_pad = _sparse_indices_pad_align(dummy.device)
    k_h_pad64 = int(meta.h_indices_i32.shape[-1]) if has_h else default_pad
    h_stride_t = int(meta.h_indices_i32.stride(0)) if has_h else default_pad
    lanes = max(int(meta.q_len_per_req), 5)
    len_arg = (
        src_lengths_dev
        if (src_lengths_dev is not None and src_lengths_dev.numel() > 0)
        else dummy
    )

    if is_draft_prefill:
        il_arg = (
            src_input_lengths_dev
            if (src_input_lengths_dev is not None and src_input_lengths_dev.numel() > 0)
            else dummy
        )
        _ernie_attn_update_draft_prefill_graph_meta_kernel[
            (int(meta.batch_size), lanes)
        ](
            len_arg,
            il_arg,
            prim_ptr,
            prim_stride_b,
            prim_mb,
            meta.positions_i32,
            meta.doc_ids_i32,
            meta.req_start_q_i32,
            meta.req_len_q_i32,
            meta.req_prefix_i32,
            meta.req_seq_end_i32,
            meta.d_remote_lens_i32 if has_d else dummy,
            meta.d_zero_offsets_i32 if has_d else dummy,
            *bt_ptr_pairs,
            int(meta.batch_size),
            src_bs,
            int(meta.q_len_per_req),
            *bt_dims_flat,
            HAS_D=has_d,
            num_warps=4,
        )
        return

    _launch_decode_graph_meta_kernel(
        (int(meta.batch_size), lanes),
        len_arg,
        prim_ptr,
        prim_stride_b,
        prim_mb,
        meta.positions_i32,
        meta.doc_ids_i32,
        meta.req_start_q_i32,
        meta.req_len_q_i32,
        meta.req_prefix_i32,
        meta.req_seq_end_i32,
        meta.h_indices_i32 if has_h else dummy,
        meta.h_topk_len_i32 if has_h else dummy,
        meta.d_remote_lens_i32 if has_d else dummy,
        meta.d_zero_offsets_i32 if has_d else dummy,
        *bt_ptr_pairs,
        int(meta.batch_size),
        src_bs,
        int(meta.q_len_per_req),
        int(meta.h_win_cap),
        int(meta.h_req_kv_stride),
        h_stride_t,
        k_h_pad64,
        *bt_dims_flat,
        *([0] * 16),
        k_h_pad64=k_h_pad64,
        IS_TARGET_VERIFY=bool(meta.is_target_verify),
        USE_SCALAR_HOST=False,
        COPY_BT=True,
        CHECK_PRIMARY_BT_LIVE=True,
        HAS_H=has_h,
        HAS_D=has_d,
    )


def build_fused_decode_meta(
    args: Any,
    kv_cache: Any,
    attention_inputs: Any,
    total_tokens: int,
    device: torch.device,
) -> ErnieAttnStepMeta:
    """Build layer-shared ``ErnieAttnStepMeta`` for non-graph fused decode / target verify."""
    attn = primary_attention_inputs(attention_inputs, kv_cache)
    if attn is None:
        raise RuntimeError(f"{INPUTS_TAG}: PyModelInputs carries no attention inputs")
    is_target_verify = bool(attn.is_target_verify)
    is_s_padded = bool(attn.is_s_padded)
    T = int(total_tokens)
    if T == 0:
        return _build_empty_step_meta(
            args, device, is_prefill=False, is_target_verify=is_target_verify
        )

    block_tables = _extract_device_block_tables(
        attention_inputs, kv_cache, device, max(T, 1)
    )
    has_h, has_h_comp, has_d = _layer_flags(args)

    # Prefer device length tensors when populated (zero cudaMemcpy, zero D2H sync)
    dev_len_tensor = (
        attn.prefix_lengths_device
        if is_target_verify
        else attn.sequence_lengths_plus_1_device
    )
    has_dev_lens = (
        dev_len_tensor is not None
        and dev_len_tensor.is_cuda
        and dev_len_tensor.numel() > 0
    )

    # Host metadata inspection (when CPU mirrors exist on PyAttentionInputs)
    p_list: Optional[List[int]] = None
    l_list: Optional[List[int]] = None
    if is_target_verify:
        pl_cpu = attn.prefix_lengths
        if pl_cpu is None or pl_cpu.is_cuda or pl_cpu.numel() == 0:
            pl_cpu = attn.sequence_lengths
        il_cpu = attn.input_lengths
        if pl_cpu is not None and not pl_cpu.is_cuda and pl_cpu.numel() > 0:
            p_list = _i32_list(pl_cpu)
            B = len(p_list)
            if il_cpu is not None and not il_cpu.is_cuda and il_cpu.numel() == B:
                l_list = _i32_list(il_cpu)
            elif B > 0 and T % B == 0:
                l_list = [T // B] * B
    else:
        sl_cpu = attn.sequence_lengths
        if sl_cpu is not None and not sl_cpu.is_cuda and sl_cpu.numel() > 0:
            p_list = _i32_list(sl_cpu)
            B = len(p_list)
            if B == T:
                l_list = [1] * B
            else:
                il_cpu = attn.input_lengths
                if il_cpu is not None and not il_cpu.is_cuda and il_cpu.numel() == B:
                    l_list = _i32_list(il_cpu)

    def _check_decode_bounds(
        ls: List[int], ps: List[int], *, check_positive: bool
    ) -> int:
        if sum(ls) != T:
            raise RuntimeError(
                f"{INPUTS_TAG}: decode lengths sum {sum(ls)} != tokens {T}"
            )
        cu_check = 0
        req_bounds: List[Tuple[int, int, int]] = []
        for lb, pb in zip(ls, ps):
            if check_positive and (lb <= 0 or pb < 0):
                raise RuntimeError(
                    f"{INPUTS_TAG}: invalid decode length={lb} or start_pos={pb}"
                )
            req_bounds.append((cu_check, lb, pb))
            cu_check += lb
        validate_cpu_block_tables(
            attention_inputs, kv_cache, req_bounds, is_s_padded=is_s_padded
        )
        return max((pb + lb for _, lb, pb in req_bounds), default=1)

    if p_list is not None and l_list is not None:
        B = len(p_list)
        max_pos_hint = _check_decode_bounds(l_list, p_list, check_positive=True)
        q_len = l_list[0] if (B > 0 and len(set(l_list)) <= 1) else 0
    elif has_dev_lens:
        assert dev_len_tensor is not None
        B = int(dev_len_tensor.numel())
        if B <= 0:
            raise RuntimeError(
                f"{INPUTS_TAG}: cannot infer uniform q_len from tokens={T}, batch={B}"
            )
        il_dev_gpu = attn.input_lengths_device
        if T % B != 0:
            if (
                is_target_verify
                and il_dev_gpu is not None
                and int(il_dev_gpu.numel()) == B
            ):
                p_list, l_list = _i32_list(dev_len_tensor), _i32_list(il_dev_gpu)
                max_pos_hint = _check_decode_bounds(
                    l_list, p_list, check_positive=False
                )
                q_len = 0
            else:
                raise RuntimeError(
                    f"{INPUTS_TAG}: cannot infer uniform q_len from tokens={T}, batch={B}"
                )
        else:
            q_len = T // B
            max_pos_hint = max(int(args.max_seq_len), 256)
    else:
        raise RuntimeError(
            f"{INPUTS_TAG}: decode missing sequence_lengths / prefix_lengths"
        )

    # Ragged multi-token target verify (different q_len per request): route through prefill-style ragged builder
    if q_len == 0 and p_list is not None and l_list is not None:
        meta, _ = _build_fused_prefill_meta_from_lengths(
            args,
            kv_cache,
            attention_inputs,
            T,
            device,
            l_list,
            p_list,
            is_s_padded=is_s_padded,
            il_dev_gpu=attn.input_lengths_device,
            pl_dev_gpu=dev_len_tensor if is_target_verify else None,
            write_q_indices=True,
            is_prefill=False,
            is_target_verify=is_target_verify,
            block_tables=block_tables,
            max_pos_hint_override=max_pos_hint,
        )
        return meta

    # Uniform q_len >= 1 fast path (normal decode q_len=1 and uniform target verify)
    (
        positions_i32,
        doc_ids_i32,
        req_start_q_i32,
        req_len_q_i32,
        req_prefix_i32,
        req_seq_end_i32,
    ) = _alloc_step_base_i32(T, B, device)

    if has_h:
        h_win_cap, h_req_kv_stride, k_h_pad64, h_max_new_blocks = (
            _compute_h_decode_layout(
                args,
                kv_cache,
                block_tables,
                has_h_comp,
                q_len,
                max(max_pos_hint // 128 + 1, 1),
                device,
            )
        )
        h_indices_i32 = torch.empty((T, 1, k_h_pad64), dtype=torch.int32, device=device)
        h_topk_len_i32 = torch.empty((T,), dtype=torch.int32, device=device)
    else:
        h_win_cap, h_req_kv_stride, h_max_new_blocks = 128, 128, 1
        k_h_pad64 = _sparse_indices_pad_align(device)
        h_indices_i32 = h_topk_len_i32 = positions_i32

    d_remote_lens_i32, d_zero_offsets_i32 = (
        (
            torch.empty((T,), dtype=torch.int32, device=device),
            torch.empty((T,), dtype=torch.int32, device=device),
        )
        if has_d
        else (positions_i32, positions_i32)
    )

    if B > 0:
        prim_tag = (
            D_KV_TAG
            if D_KV_TAG in block_tables
            else (
                HCA_KV_TAG if HCA_KV_TAG in block_tables else next(iter(block_tables))
            )
        )
        prim_bt = block_tables[prim_tag]
        check_bt_live = bool(is_s_padded or has_dev_lens)
        use_scalar = (not has_dev_lens) and (B <= 8)
        p_pad, l_pad = [0] * 8, [0] * 8
        if has_dev_lens:
            assert dev_len_tensor is not None
            len_ptr = dev_len_tensor
        elif use_scalar:
            assert p_list is not None and l_list is not None
            len_ptr = positions_i32
            p_pad = p_list + [0] * (8 - B)
            l_pad = l_list + [0] * (8 - B)
        else:
            assert p_list is not None
            vals = p_list if is_target_verify else [p + 1 for p in p_list]
            len_ptr = _copy_i32_to_device(vals, device)

        _launch_decode_graph_meta_kernel(
            (B, max(q_len, 1)),
            len_ptr,
            prim_bt,
            int(prim_bt.stride(0)),
            int(prim_bt.shape[1]),
            positions_i32,
            doc_ids_i32,
            req_start_q_i32,
            req_len_q_i32,
            req_prefix_i32,
            req_seq_end_i32,
            h_indices_i32,
            h_topk_len_i32,
            d_remote_lens_i32,
            d_zero_offsets_i32,
            *([positions_i32] * 10),
            B,
            B,
            q_len,
            h_win_cap,
            h_req_kv_stride,
            h_indices_i32.stride(0) if (has_h and T > 0) else k_h_pad64,
            k_h_pad64,
            *([0] * 20),
            *(p_pad + l_pad),
            k_h_pad64=k_h_pad64,
            IS_TARGET_VERIFY=is_target_verify,
            USE_SCALAR_HOST=use_scalar,
            COPY_BT=False,
            CHECK_PRIMARY_BT_LIVE=check_bt_live,
            HAS_H=has_h,
            HAS_D=has_d,
        )

    return ErnieAttnStepMeta(
        is_prefill=False,
        is_target_verify=is_target_verify,
        is_cuda_graph=False,
        batch_size=B,
        num_tokens=T,
        q_len_per_req=q_len,
        max_pos_hint=max_pos_hint,
        positions_i32=positions_i32,
        doc_ids_i32=doc_ids_i32,
        req_start_q_i32=req_start_q_i32,
        req_len_q_i32=req_len_q_i32,
        req_prefix_i32=req_prefix_i32,
        req_seq_end_i32=req_seq_end_i32,
        block_tables=block_tables,
        h_indices_i32=h_indices_i32 if has_h else None,
        h_topk_len_i32=h_topk_len_i32 if has_h else None,
        h_total_kv_rows=B * h_req_kv_stride,
        h_win_cap=h_win_cap,
        h_req_kv_stride=h_req_kv_stride,
        h_max_gather_rows=h_req_kv_stride,
        h_max_new_blocks_per_req=h_max_new_blocks,
        d_remote_lens_i32=d_remote_lens_i32 if has_d else None,
        d_zero_offsets_i32=d_zero_offsets_i32 if has_d else None,
        d_max_ctx_len=max(128, _align_up(max_pos_hint, 128)),
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "max_st_items",
    ]
)
def _ernie_h_build_persist_plan_kernel(
    pos_ptr,
    doc_ids_ptr,
    req_seq_end_ptr,
    swa_bt_ptr,
    state_bt_ptr,
    counts_ptr,
    swa_items_ptr,
    st_items_ptr,
    num_tokens,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    max_st_items,
    BUILD_ST: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    grid_n = tl.num_programs(0).to(tl.int64)
    while pid_t < num_tokens:
        p = tl.load(pos_ptr + pid_t).to(tl.int64)
        if p >= 0:
            doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
            seq_end = tl.load(req_seq_end_ptr + doc_id).to(tl.int64)
            if seq_end > 0 and p < seq_end:
                swa_eff_end = tl.minimum(((p // swa_tpb) + 1) * swa_tpb, seq_end)
                swa_keep = (p >= (seq_end - 127)) | ((p + swa_eb) >= swa_eff_end)
                if swa_keep:
                    swa_col = p // swa_tpb
                    if swa_col < swa_mb:
                        swa_blk = tl.load(
                            swa_bt_ptr + doc_id * swa_bt_stride_b + swa_col
                        ).to(tl.int64)
                        if swa_blk > 0:
                            swa_ent = p % swa_eb
                            slot = tl.atomic_add(counts_ptr, 1).to(tl.int64)
                            if slot < num_tokens:
                                base = swa_items_ptr + slot * 3
                                tl.store(base, pid_t.to(tl.int32))
                                tl.store(base + 1, swa_blk.to(tl.int32))
                                tl.store(base + 2, swa_ent.to(tl.int32))
                if BUILD_ST:
                    st_need = p >= ((seq_end // 128) * 128)
                    if st_need and state_mb > 0:
                        st_col = (p // state_tpb) % state_mb
                        st_blk = tl.load(
                            state_bt_ptr + doc_id * state_bt_stride_b + st_col
                        ).to(tl.int64)
                        if st_blk > 0:
                            st_ent = p % state_eb
                            slot = tl.atomic_add(counts_ptr + 1, 1).to(tl.int64)
                            if slot < max_st_items:
                                base = st_items_ptr + slot * 3
                                tl.store(base, pid_t.to(tl.int32))
                                tl.store(base + 1, st_blk.to(tl.int32))
                                tl.store(base + 2, st_ent.to(tl.int32))
        pid_t += grid_n


def _bsearch_steps_bucket(num_segs: int) -> int:
    if num_segs <= 15:
        return 4
    if num_segs <= 255:
        return 8
    if num_segs <= 4095:
        return 12
    return 16


def _build_h_persist_plan(
    kv_cache: Any,
    block_tables: Dict[str, torch.Tensor],
    positions_i32: torch.Tensor,
    doc_ids_i32: torch.Tensor,
    req_seq_end_i32: torch.Tensor,
    T: int,
    B: int,
    has_h_comp: bool,
    device: torch.device,
) -> Optional[
    Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int, int, int]
]:
    if T <= 0 or B <= 0 or not device.type == "cuda" or SWA_KV_TAG not in block_tables:
        return None
    swa_bt = block_tables[SWA_KV_TAG]
    swa_tpb, swa_eb = pool_geometry_for_tag(kv_cache, SWA_KV_TAG)
    build_st = bool(has_h_comp and HCA_STATE_TAG in block_tables)
    if build_st:
        st_bt = block_tables[HCA_STATE_TAG]
        st_tpb, st_eb = pool_geometry_for_tag(kv_cache, HCA_STATE_TAG)
        max_st_items = max(min(T, max(B, 1) * 128), 1)
        st_items = torch.empty((max_st_items, 3), dtype=torch.int32, device=device)
    else:
        st_bt = swa_bt
        st_tpb, st_eb = 128, 128
        max_st_items = 0
        st_items = None
    counts = torch.zeros((2,), dtype=torch.int32, device=device)
    swa_items = torch.empty((T, 3), dtype=torch.int32, device=device)
    grid_n = min(T, 1024)
    _ernie_h_build_persist_plan_kernel[(grid_n,)](
        positions_i32,
        doc_ids_i32,
        req_seq_end_i32,
        swa_bt,
        st_bt,
        counts,
        swa_items,
        st_items if st_items is not None else swa_items,
        T,
        int(swa_bt.stride(0)),
        int(swa_bt.shape[1]),
        int(swa_tpb),
        int(swa_eb),
        int(st_bt.stride(0)) if build_st else 0,
        int(st_bt.shape[1]) if build_st else 0,
        int(st_tpb),
        int(st_eb),
        max_st_items,
        BUILD_ST=build_st,
        num_warps=1,
    )
    return (
        counts,
        swa_items,
        st_items,
        int(swa_tpb),
        int(swa_eb),
        int(st_tpb),
        int(st_eb),
    )


@functools.lru_cache(maxsize=512)
def _build_cp_h_comp_req_template(
    L_b: int,
    P_b: int,
    ch_b: int,
    cp_size: int,
    cp_rank: int,
) -> Tuple[
    Tuple[Tuple[Tuple[int, int, int], ...], ...],
    Tuple[int, ...],
    Tuple[int, ...],
    Tuple[Tuple[int, int, int, int, int, int, int], ...],
    Tuple[Tuple[int, int], ...],
    Tuple[Tuple[int, bool, Tuple[Tuple[int, int], ...]], ...],
    Tuple[Tuple[int, int, int], ...],
]:
    pair_b = ch_b // 2
    padded_b = ch_b * cp_size
    seq_end_b = P_b + L_b
    n_comp_blk = seq_end_b // 128
    j_first = P_b // 128
    trail_abs_start = max(P_b, n_comp_blk * 128)
    trail_rel_start = trail_abs_start - P_b

    rank_segs: List[Tuple[Tuple[int, int, int], ...]] = []
    rank_real: List[int] = [0] * cp_size
    rank_cursors: List[int] = [0] * cp_size
    local_pool_items: List[Tuple[int, int, int, int, int, int, int]] = []
    local_trail_items: List[Tuple[int, int]] = []
    per_blk: Dict[int, Tuple[bool, List[Tuple[int, int]]]] = {}
    trail_entries: List[Tuple[int, int, int]] = []

    for r in range(cp_size):
        f_start = r * pair_b
        f_end = min(L_b, (r + 1) * pair_b)
        f_real = max(0, f_end - f_start)
        b_raw_start = padded_b - (r + 1) * pair_b
        b_end = min(L_b, padded_b - r * pair_b)
        b_real = max(0, b_end - b_raw_start)
        segs_r: List[Tuple[int, int, int]] = []
        if f_real > 0:
            segs_r.append((0, f_start, f_real))
            rank_real[r] += f_real
        if b_real > 0:
            segs_r.append((pair_b, b_raw_start, b_real))
            rank_real[r] += b_real
        rank_segs.append(tuple(segs_r))

        j_ranges: List[Tuple[int, int]] = []
        if n_comp_blk > j_first:
            for seg_s, seg_e, seg_real in (
                (f_start, f_end, f_real),
                (b_raw_start, b_end, b_real),
            ):
                if seg_real <= 0:
                    continue
                j0 = max(j_first, (P_b + seg_s) // 128)
                j1 = min(n_comp_blk - 1, (P_b + seg_e - 1) // 128)
                if j0 > j1:
                    continue
                if j_ranges and j0 <= j_ranges[-1][1]:
                    j_ranges[-1] = (j_ranges[-1][0], max(j_ranges[-1][1], j1))
                else:
                    j_ranges.append((j0, j1))

        cur = 0
        for jr0, jr1 in j_ranges:
            for j in range(jr0, jr1 + 1):
                blk_abs_s = j * 128
                rel_s = max(blk_abs_s, P_b) - P_b
                rel_e = blk_abs_s + 128 - P_b
                f0, f1 = max(rel_s, f_start), min(rel_e, f_end)
                flen = max(0, f1 - f0)
                b0, b1 = max(rel_s, b_raw_start), min(rel_e, b_end)
                blen = max(0, b1 - b0)
                if flen + blen <= 0:
                    continue
                is_comp = (flen + blen) == 128
                slot_off = cur
                cur += 64 if is_comp else 384
                if r == cp_rank:
                    local_pool_items.append(
                        (
                            1 if is_comp else 0,
                            blk_abs_s,
                            (f0 - f_start) if flen > 0 else -1,
                            flen,
                            (b0 - b_raw_start) if blen > 0 else -1,
                            blen,
                            slot_off,
                        )
                    )
                if j in per_blk:
                    per_blk[j][1].append((r, slot_off))
                else:
                    per_blk[j] = (is_comp, [(r, slot_off)])

        if trail_rel_start < L_b:
            for seg_s, seg_e, loc_off in (
                (f_start, f_end, 0),
                (b_raw_start, b_end, pair_b),
            ):
                for rel in range(max(trail_rel_start, seg_s), seg_e):
                    slot_off = cur
                    cur += 128
                    if r == cp_rank:
                        local_trail_items.append((loc_off + (rel - seg_s), slot_off))
                    trail_entries.append((P_b + rel, r, slot_off))
        rank_cursors[r] = cur

    blk_contribs = tuple(
        (j, per_blk[j][0], tuple(per_blk[j][1])) for j in sorted(per_blk.keys())
    )
    return (
        tuple(rank_segs),
        tuple(rank_real),
        tuple(rank_cursors),
        tuple(local_pool_items),
        tuple(local_trail_items),
        blk_contribs,
        tuple(trail_entries),
    )


@functools.lru_cache(maxsize=64)
def _build_cp_h_comp_plan_cpu(
    cp_size: int,
    cp_rank: int,
    il_tuple: Tuple[int, ...],
    pl_tuple: Tuple[int, ...],
    chunk_tuple: Tuple[int, ...],
) -> Optional[
    Tuple[
        torch.Tensor,
        Tuple[Tuple[int, int], ...],
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
    ]
]:
    B = len(il_tuple)
    segs_per_rank: List[List[Tuple[int, int, int]]] = [[] for _ in range(cp_size)]
    real_per_rank: List[int] = [0] * cp_size
    cursors: List[int] = [0] * cp_size

    local_pool_flat: List[int] = []
    local_trail_flat: List[int] = []
    per_block_contribs: List[Tuple[int, int, bool, List[Tuple[int, int]]]] = []
    trail_global_entries: List[Tuple[int, int, int, int]] = []

    g_cu = 0
    l_cu = 0
    for b in range(B):
        L_b = il_tuple[b]
        P_b = pl_tuple[b]
        ch_b = chunk_tuple[b]
        g_base = g_cu
        l_base = l_cu
        g_cu += L_b
        l_cu += ch_b
        if L_b <= 0:
            continue
        pair_b = ch_b // 2
        (
            rank_segs,
            rank_real,
            rank_cursors,
            loc_pool,
            loc_trail,
            blk_contribs,
            tr_entries,
        ) = _build_cp_h_comp_req_template(L_b, P_b, ch_b, cp_size, cp_rank)

        cur_base_r = cursors[cp_rank]
        for r in range(cp_size):
            for rel_l, rel_g, seg_len in rank_segs[r]:
                segs_per_rank[r].append((l_base + rel_l, g_base + rel_g, seg_len))
            real_per_rank[r] += rank_real[r]

        for is_comp_i, blk_abs_s, rel_f, flen, rel_b, blen, rel_slot in loc_pool:
            f_loc = (l_base + rel_f) if flen > 0 else 0
            b_loc = (l_base + pair_b + rel_b) if blen > 0 else 0
            local_pool_flat.extend(
                (is_comp_i, blk_abs_s, f_loc, flen, b_loc, blen, cur_base_r + rel_slot)
            )
        for rel_loc, rel_slot in loc_trail:
            local_trail_flat.extend((l_base + rel_loc, cur_base_r + rel_slot))

        for j, is_comp, contribs in blk_contribs:
            per_block_contribs.append(
                (b, j, is_comp, [(rr, cursors[rr] + ss) for rr, ss in contribs])
            )
        for abs_pos, rr, rel_slot in tr_entries:
            trail_global_entries.append((b, abs_pos, rr, cursors[rr] + rel_slot))

        for r in range(cp_size):
            cursors[r] += rank_cursors[r]

    max_slots_per_tok = 0
    for r in range(cp_size):
        if cursors[r] > 0:
            if real_per_rank[r] <= 0:
                return None
            max_slots_per_tok = max(
                max_slots_per_tok,
                (cursors[r] + real_per_rank[r] - 1) // real_per_rank[r],
            )
    payload_slots = max(max_slots_per_tok, 1)
    extra_cols = payload_slots * 8
    if 512 + extra_cols >= 2560:
        return None

    all_seg_cum: List[int] = [0]
    all_seg_global_start: List[int] = []
    rank_slot_base: List[int] = [0] * cp_size
    cum_slots = 0
    for r in range(cp_size):
        rank_slot_base[r] = cum_slots
        for _, g_start, seg_len in segs_per_rank[r]:
            cum_slots += seg_len * payload_slots
            all_seg_cum.append(cum_slots)
            all_seg_global_start.append(g_start)

    local_seg_cum: List[int] = [0]
    local_seg_local_start: List[int] = []
    l_cum = 0
    for l_start, _, seg_len in segs_per_rank[cp_rank]:
        l_cum += seg_len * payload_slots
        local_seg_cum.append(l_cum)
        local_seg_local_start.append(l_start)

    global_pool_flat: List[int] = []
    partial_slots_flat: List[int] = []
    n_global_pool = 0
    for b, j, is_comp, contribs in per_block_contribs:
        blk_abs_s = j * 128
        if is_comp and len(contribs) == 1 and blk_abs_s >= pl_tuple[b]:
            r0, slot0 = contribs[0]
            global_pool_flat.extend((b, blk_abs_s, 0, rank_slot_base[r0] + slot0))
        else:
            p_off = len(partial_slots_flat)
            for rr, ss in contribs:
                partial_slots_flat.append(rank_slot_base[rr] + ss)
            global_pool_flat.extend((b, blk_abs_s, len(contribs), p_off))
        n_global_pool += 1

    global_trail_flat: List[int] = []
    for b, abs_pos, r, slot_off in trail_global_entries:
        global_trail_flat.extend((b, abs_pos, rank_slot_base[r] + slot_off))

    arrays: List[List[int]] = [
        all_seg_cum,
        all_seg_global_start,
        local_seg_cum,
        local_seg_local_start,
        local_pool_flat,
        local_trail_flat,
        global_pool_flat,
        partial_slots_flat,
        global_trail_flat,
    ]
    total_i32 = sum(len(a) for a in arrays)
    if total_i32 <= 0:
        return None
    merged_list: List[int] = []
    slices_meta: List[Tuple[int, int]] = []
    off = 0
    for a in arrays:
        ln = len(a)
        if ln > 0:
            merged_list.extend(a)
        slices_meta.append((off, off + ln))
        off += ln
    flat_cpu = torch.tensor(merged_list, dtype=torch.int32)
    return (
        flat_cpu,
        tuple(slices_meta),
        extra_cols,
        payload_slots,
        len(local_seg_local_start),
        len(all_seg_global_start),
        len(local_pool_flat) // 7,
        len(local_trail_flat) // 2,
        n_global_pool,
        len(trail_global_entries),
    )


def _build_cp_h_comp_plan(
    cp_ctx: Any,
    il_list: List[int],
    pl_list: List[int],
    T_local: int,
    device: torch.device,
) -> Optional[ErnieCpHCompPlan]:
    if not device.type == "cuda" or T_local <= 0:
        return None
    try:
        cp_size = int(cp_ctx.cp_size)
        cp_rank = int(cp_ctx.cp_rank)
        seq_len_full = int(cp_ctx.seq_len_full)
        chunk_lens = cp_ctx.chunk_lengths_per_req
    except (AttributeError, TypeError, ValueError):
        return None
    try:
        gather_restore_pos = cp_ctx.gather_restore_positions
    except AttributeError:
        gather_restore_pos = None
    if cp_size <= 1 or gather_restore_pos is not None:
        return None
    try:
        swa_replay_starts = cp_ctx.swa_replay_starts_host
    except AttributeError:
        swa_replay_starts = None
    if swa_replay_starts is not None:
        return None
    B = len(il_list)
    if B <= 0 or sum(il_list) != seq_len_full:
        return None
    if chunk_lens is None or len(chunk_lens) != B:
        chunk_tuple = tuple(
            2 * ((L_b + 2 * cp_size - 1) // (2 * cp_size)) if L_b > 0 else 0
            for L_b in il_list
        )
    else:
        chunk_tuple = tuple(int(c) for c in chunk_lens)
    if sum(chunk_tuple) != T_local:
        return None
    for L_b, ch_b in zip(il_list, chunk_tuple):
        if L_b > 0 and (ch_b <= 0 or ch_b % 2 != 0):
            return None

    cached = _build_cp_h_comp_plan_cpu(
        cp_size, cp_rank, tuple(il_list), tuple(pl_list), chunk_tuple
    )
    if cached is None:
        return None
    (
        flat_cpu,
        slices_meta,
        extra_cols,
        payload_slots,
        n_local_segs,
        n_all_segs,
        n_local_pool,
        n_local_trail,
        n_global_pool,
        n_global_trail,
    ) = cached
    flat_gpu = flat_cpu.to(device=device)

    def _sl(idx: int) -> torch.Tensor:
        s0, s1 = slices_meta[idx]
        return flat_gpu[s0:s1]

    return ErnieCpHCompPlan(
        extra_cols=extra_cols,
        payload_slots=payload_slots,
        bsearch_steps_local=_bsearch_steps_bucket(max(n_local_segs, 1)),
        bsearch_steps_all=_bsearch_steps_bucket(max(n_all_segs, 1)),
        n_local_segs=n_local_segs,
        n_all_segs=n_all_segs,
        n_local_pool=n_local_pool,
        n_local_trail=n_local_trail,
        n_global_pool=n_global_pool,
        n_global_trail=n_global_trail,
        all_seg_cum=_sl(0),
        all_seg_global_start=_sl(1),
        local_seg_cum=_sl(2),
        local_seg_local_start=_sl(3),
        local_pool_items=_sl(4),
        local_trail_items=_sl(5),
        global_pool_items=_sl(6),
        partial_slots=_sl(7),
        global_trail_items=_sl(8),
    )
