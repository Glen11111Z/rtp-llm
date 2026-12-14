"""ERNIE-5.5 eager paged prefill (M2b correctness bridge).

Input handling mirrors ``modules/dsv4/prefill/forward.py``: flat
``input_ids [T]``, per-request ``(input_lengths, prefix_lengths)`` →
absolute positions, per-tag block tables from
``PyModelInputs.attention_inputs``.  Each layer's attention runs the SAME
stage functions as the eager oracle (``ernie55/attention.py``) with keys
sourced from the paged pools:

* H: the request's prefix window tail (``swa_kv`` ring) and partial
  compressor block (``hca_state`` ring) are read BEFORE this chunk's ring
  writes (a later position in the same physical block may reuse the slot);
  every 128-token block completed inside the chunk is pooled from
  ``[prefix partial state | new state]`` and written to ``hca_kv``; ``swa_kv``
  gets the next query's window rows (must land) plus each completed block's
  last rows where that block is still allocated (prefix reuse at a block
  boundary reads them); ``hca_state`` keeps only the trailing partial
  compressor interval (the cache manager keeps only tail ring blocks;
  prefill chunks must be 128-aligned for ``hca_state``,
  StreamCacheResource.cc); keys = ``[window tail | new tokens | all complete blocks
  read back from hca_kv]``.
* D: the new latent ``[c_kv | k_pe]`` rows and rotated indexer keys go to
  ``d_kv`` / ``ernie_indexer_kv``; keys = every position ``0..P+L-1`` read
  back from the pools; remote top-k ∪ window as in the oracle.

Returns the final-norm hidden ``[T, dim]``; the engine applies lm_head
(``PyWrappedModel::forwardPostLayers`` with ``skip_final_layernorm=true``).
"""

from typing import Any, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs
from rtp_llm.models_py.modules.ernie55.attention import (
    _d_allowed,
    _d_attend,
    _d_idx_rope_table,
    _d_index_key,
    _d_index_query,
    _d_index_scores,
    _d_output,
    _d_project,
    _d_rope_table,
    _h_attend,
    _h_comp_reduce,
    _h_comp_state,
    _h_output,
    _h_project,
    _h_rope_table,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    D_KV_TAG,
    HCA_KV_TAG,
    HCA_STATE_TAG,
    INDEXER_KV_TAG,
    SWA_KV_TAG,
    ErniePagedPools,
    block_tables_for,
    parse_prefill_inputs,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_scoring import (
    flashindexer_select_heads_ref,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
    pack_d_kv_for_pool,
    unpack_d_kv_for_pool,
)
from rtp_llm.models_py.modules.ernie55.transformer import _run_fused_layers_and_head
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    synchronized_moe_chunk_plan,
)

Req = Tuple[int, int, int]  # (start row, new tokens L, prefix P)

_BUILD_CP_CTX_FN: Optional[Any] = None
_CREATE_TAGGED_CACHE_STORE_WRITER: Optional[Any] = None
_FUSED_PREFILL_OPS: Optional[Tuple[Any, ...]] = None


def _get_fused_prefill_ops() -> Tuple[Any, ...]:
    global _FUSED_PREFILL_OPS
    if _FUSED_PREFILL_OPS is None:
        from rtp_llm.models_py.modules.ernie55.hc_kernels.hc_aux_ops import (
            cast_f32_to_bf16_triton,
        )
        from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
            ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn.step_meta import (
            build_fused_cp_prefill_meta,
            build_fused_prefill_meta,
        )

        _FUSED_PREFILL_OPS = (
            ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope,
            build_fused_cp_prefill_meta,
            build_fused_prefill_meta,
            cast_f32_to_bf16_triton,
        )
    return _FUSED_PREFILL_OPS


def _to_device_long(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if t.device == device and t.dtype == torch.long:
        return t
    return t.to(device=device, dtype=torch.long)


def _maybe_dp_ep_hooks(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    try:
        return model.begin_dp_ep_step, model.end_dp_ep_step
    except AttributeError:
        return None, None


def _try_int_attr(obj: Any, default: int, getter: Any) -> int:
    try:
        return int(getter(obj) or default)
    except (AttributeError, TypeError, ValueError):
        return default


def _args_cp_size(args: Any) -> int:
    """Resolve ``args.cp_size``; an absent field means CP is inactive."""
    return _try_int_attr(args, 1, lambda a: a.cp_size)


def _pg_size(pg: Any) -> Optional[int]:
    if pg is None:
        return None
    try:
        return int(pg.size())
    except AttributeError:
        pass
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_world_size(pg))
    return None


def _resolve_cp_uniform_moe_plan(
    model_args: Any,
    layers: Any,
    cp_ctx: Optional[Any],
    T: int,
    *,
    expected_full_tokens: Optional[int] = None,
) -> Tuple[Optional[int], Optional[List[int]]]:
    if cp_ctx is None:
        return None, None
    dp_sz = _try_int_attr(model_args, 1, lambda a: a.dp_size)
    cp_sz = _args_cp_size(model_args)
    ep_sz = _try_int_attr(model_args, 1, lambda a: a.ep_size)
    tp_sz = _try_int_attr(model_args, 1, lambda a: a.tp_size)
    if not (dp_sz == 1 and cp_sz > 1 and cp_sz == ep_sz == tp_sz):
        return None, None
    if _try_int_attr(cp_ctx, 0, lambda c: c.cp_size) != cp_sz:
        return None, None
    try:
        chunk_len = int(cp_ctx.chunk_length)
        seq_len_full = int(cp_ctx.seq_len_full)
        padded_seq_len = int(cp_ctx.padded_seq_len)
    except (AttributeError, TypeError, ValueError):
        return None, None
    if T <= 0 or chunk_len != T or seq_len_full <= 0 or padded_seq_len != T * cp_sz:
        return None, None
    try:
        if cp_ctx.gather_restore_positions is not None:
            return None, None
    except AttributeError:
        pass
    if expected_full_tokens is not None and int(expected_full_tokens) != seq_len_full:
        return None, None
    dist_ok = dist.is_available() and dist.is_initialized()
    try:
        stage_gloo_group = collective_torch._stage_gloo_group
    except AttributeError:
        stage_gloo_group = None
    if stage_gloo_group is not None:
        try:
            has_pg_size = callable(stage_gloo_group.size)
        except AttributeError:
            has_pg_size = False
        if (dist_ok or has_pg_size) and _pg_size(stage_gloo_group) != cp_sz:
            return None, None
    if dist_ok:
        for layer in layers:
            try:
                ep_group = layer.moe.ep_group if layer.moe is not None else None
            except AttributeError:
                ep_group = None
            if ep_group is not None and _pg_size(ep_group) != cp_sz:
                return None, None
    return T, [T] * cp_sz


def build_ernie55_prefill_cp_ctx(
    args: Any,
    attention_inputs: Any,
    kv_cache: Any,
    num_tokens: int,
    device: torch.device,
) -> Optional[Any]:
    """Build ``CPContext`` for ERNIE-5.5 CP+EP prefill when CP is active."""
    global _BUILD_CP_CTX_FN
    cp_size = _args_cp_size(args)
    if cp_size <= 1:
        return None
    attn = primary_attention_inputs(attention_inputs, kv_cache)
    if attn is None:
        return None
    cp_info = attn.context_parallel_info
    if cp_info is None:
        return None
    if _BUILD_CP_CTX_FN is None:
        from rtp_llm.models_py.modules.dsv41.cp import build_cp_context_for_forward

        _BUILD_CP_CTX_FN = build_cp_context_for_forward

    pl_host = attn.prefix_lengths
    pl_dev = attn.prefix_lengths_device
    prefix_arg = pl_dev if (pl_dev is not None and pl_dev.numel() > 0) else pl_host
    chunk_dev = attn.input_lengths_device
    return _BUILD_CP_CTX_FN(
        cp_info,
        cp_size=cp_size,
        cp_rank=int(args.cp_rank or 0),
        num_tokens=int(num_tokens),
        device=device,
        prefix_lengths=prefix_arg,
        prefix_lengths_host=pl_host,
        chunk_lengths_device=chunk_dev,
        kv_cache_sharded=False,
    )


def _cp_all_gather(
    tensor: torch.Tensor, cp_ctx: Any, profile_name: str
) -> torch.Tensor:
    from rtp_llm.models_py.modules.ernie55.sparse_attn.cp_async import (
        cp_all_gather_full_varlen,
    )

    return cp_all_gather_full_varlen(
        tensor if tensor.is_contiguous() else tensor.contiguous(),
        cp_ctx,
        profile_name=profile_name,
    )


def _write_ring_with_survivors(
    pools: ErniePagedPools,
    layer_id: int,
    tag: str,
    b: int,
    new_pos: torch.Tensor,
    vals: torch.Tensor,
    seq_end: int,
    W: int,
    block: int,
    *,
    write_opt: bool,
    opt_first: bool = False,
) -> None:
    need = pools.retained(tag, new_pos, seq_end, W, block)
    if not write_opt:
        pools.write(layer_id, tag, b, new_pos[need], vals[need])
        return
    opt = (
        pools.ring_survivors(tag, new_pos, seq_end)
        & ~need
        & pools.allocated(tag, b, new_pos)
    )
    first, second = (opt, need) if opt_first else (need, opt)
    pools.write(layer_id, tag, b, new_pos[first], vals[first])
    pools.write(layer_id, tag, b, new_pos[second], vals[second])


def _h_paged_req_step(
    attn: Any,
    b: int,
    start: int,
    L: int,
    P: int,
    pos_full: torch.Tensor,
    kv_rot_full: torch.Tensor,
    state_full: Optional[torch.Tensor],
    q_rot: torch.Tensor,
    q_freqs_row: torch.Tensor,
    freqs_table: torch.Tensor,
    out: torch.Tensor,
    pools: ErniePagedPools,
    layer_id: int,
    x_dtype: torch.dtype,
    *,
    write_state_survivors: bool = False,
    opt_first: bool = False,
    cp_ctx: Optional[Any] = None,
    q_doc_ids: Optional[torch.Tensor] = None,
    pos_q: Optional[torch.Tensor] = None,
) -> None:
    device = kv_rot_full.device
    block, W = attn.block, attn.window
    rows = slice(start, start + L)
    seq_end = P + L
    new_pos = pos_full[rows]
    ar = lambda lo, hi: torch.arange(lo, hi, device=device, dtype=torch.long)
    # 1) prefix-owned ring entries, read before this chunk's ring writes
    n_tail = min(P, W - 1)
    tail_kv = pools.read(layer_id, SWA_KV_TAG, b, ar(P - n_tail, P))
    # 2) compressor: blocks completed inside this chunk
    j1 = 0
    if attn.has_compressor:
        assert state_full is not None
        n_part = P % block
        part_state = pools.read(layer_id, HCA_STATE_TAG, b, ar(P - n_part, P))
        j0, j1 = P // block, seq_end // block
        if j1 > j0:
            nb = j1 - j0
            st = torch.cat([part_state, state_full[rows]], dim=0)[: nb * block]
            starts = ar(j0, j1) * block
            new_blocks = _h_comp_reduce(
                attn, st.view(nb, block, -1), starts, freqs_table, x_dtype
            )
            pools.write(layer_id, HCA_KV_TAG, b, starts, new_blocks)
    # 3) ring writes
    kv_new = kv_rot_full[rows]
    _write_ring_with_survivors(
        pools,
        layer_id,
        SWA_KV_TAG,
        b,
        new_pos,
        kv_new,
        seq_end,
        W,
        block,
        write_opt=True,
        opt_first=opt_first,
    )
    if attn.has_compressor:
        assert state_full is not None
        _write_ring_with_survivors(
            pools,
            layer_id,
            HCA_STATE_TAG,
            b,
            new_pos,
            state_full[rows],
            seq_end,
            W,
            block,
            write_opt=write_state_survivors,
            opt_first=opt_first,
        )
    # 4) keys: [window tail | new tokens | complete blocks 0..j1-1]
    tok_keys = torch.cat([tail_kv.to(kv_rot_full.dtype), kv_new], dim=0)
    tok_pos = ar(P - n_tail, seq_end)
    if cp_ctx is not None:
        assert q_doc_ids is not None and pos_q is not None
        q_idx = (q_doc_ids == b).nonzero(as_tuple=False).reshape(-1)
        if q_idx.numel() == 0:
            return
        qp = pos_q[q_idx].view(-1, 1)
        q_slice, qf_slice, out_target = q_rot[q_idx], q_freqs_row[q_idx], q_idx
    else:
        qp = new_pos.view(L, 1)
        q_slice, qf_slice, out_target = q_rot[rows], q_freqs_row[rows], rows
    tok_ok = (qp - tok_pos.view(1, -1) < W) & (tok_pos.view(1, -1) <= qp)
    if j1 > 0:
        blk_keys = pools.read(layer_id, HCA_KV_TAG, b, ar(0, j1) * block)
        keys = torch.cat([tok_keys, blk_keys.to(kv_rot_full.dtype)], dim=0)
        blk_ok = ar(0, j1).view(1, -1) < ((qp + 1) // block)
        allowed = torch.cat([tok_ok, blk_ok], dim=1)
    else:
        keys, allowed = tok_keys, tok_ok
    out[out_target] = _h_attend(attn, q_slice, keys, allowed, qf_slice)


def h_prefill_attention(
    attn,
    x: torch.Tensor,
    pos: torch.Tensor,
    reqs: List[Req],
    pools: ErniePagedPools,
    layer_id: int,
    *,
    cp_ctx: Optional[Any] = None,
    q_doc_ids: Optional[torch.Tensor] = None,
    pos_full: Optional[torch.Tensor] = None,
    max_pos: Optional[int] = None,
) -> torch.Tensor:
    """H-layer paged prefill. ``x`` [T, C] (normed); ``pos`` [T] long."""
    T = x.shape[0]
    if T == 0:
        return torch.empty_like(x)
    device = x.device
    if max_pos is None:
        max_pos = max((P + max(L, 1) for _, L, P in reqs), default=1)
    freqs_table = _h_rope_table(attn, max_pos, device)
    q_freqs_row = freqs_table[pos]
    c_q, q_rot, kv_rot_full = _h_project(attn, x, q_freqs_row)
    state_full = _h_comp_state(attn, x, pos) if attn.has_compressor else None
    if cp_ctx is not None:
        assert pos_full is not None and q_doc_ids is not None
        kv_rot_full = _cp_all_gather(kv_rot_full, cp_ctx, "ernie55.eager.cp.h_kv")
        if state_full is not None:
            state_full = _cp_all_gather(state_full, cp_ctx, "ernie55.eager.cp.h_state")
    else:
        pos_full = pos
    out = torch.empty(T, attn.heads, attn.head_dim, dtype=torch.float32, device=device)
    assert pos_full is not None
    for b, (start, L, P) in enumerate(reqs):
        if L == 0:
            continue
        _h_paged_req_step(
            attn,
            b,
            start,
            L,
            P,
            pos_full,
            kv_rot_full,
            state_full,
            q_rot,
            q_freqs_row,
            freqs_table,
            out,
            pools,
            layer_id,
            x.dtype,
            cp_ctx=cp_ctx,
            q_doc_ids=q_doc_ids,
            pos_q=pos,
        )
    return _h_output(attn, out, c_q, x.dtype)


def d_prefill_attention(
    attn,
    x: torch.Tensor,
    pos: torch.Tensor,
    reqs: List[Req],
    pools: ErniePagedPools,
    layer_id: int,
    *,
    cp_ctx: Optional[Any] = None,
    q_doc_ids: Optional[torch.Tensor] = None,
    pos_full: Optional[torch.Tensor] = None,
    max_pos: Optional[int] = None,
) -> torch.Tensor:
    """D-layer paged prefill. ``x`` [T, C] (normed); ``pos`` [T] long."""
    T = x.shape[0]
    if T == 0:
        return torch.empty_like(x)
    device = x.device
    W = attn.window
    if max_pos is None:
        max_pos = max((P + max(L, 1) for _, L, P in reqs), default=1)
    freqs_row = _d_rope_table(attn, max_pos, device)[pos]
    idx_freqs_row = _d_idx_rope_table(attn, max_pos, device)[pos]
    c_q, q_abs, latent_full = _d_project(attn, x, freqs_row)
    q_idx_rot, w = _d_index_query(attn, x, c_q, idx_freqs_row)
    k_idx_full = _d_index_key(attn, x, idx_freqs_row)
    if cp_ctx is not None:
        assert pos_full is not None and q_doc_ids is not None
        latent_full = _cp_all_gather(latent_full, cp_ctx, "ernie55.eager.cp.d_kv")
        k_idx_full = _cp_all_gather(k_idx_full, cp_ctx, "ernie55.eager.cp.d_idx")
    else:
        pos_full = pos
    if (
        attn.args.has_flashindexer
        and attn.idx_gate_w is not None
        and attn.idx_gate_bias is not None
        and attn.flashindexer_topk_heads < attn.args.index_n_heads
    ):
        q_idx_rot, w = flashindexer_select_heads_ref(
            q_idx_rot,
            w,
            attn.idx_gate_w,
            attn.idx_gate_bias,
            x,
            topk_heads=attn.flashindexer_topk_heads,
        )
    latent_out = torch.empty(
        attn.heads, T, attn.c_kv, dtype=torch.float32, device=device
    )
    assert pos_full is not None
    for b, (start, L, P) in enumerate(reqs):
        if L == 0:
            continue
        rows = slice(start, start + L)
        new_pos = pos_full[rows]
        kv_rows, is_nvfp4_d = pack_d_kv_for_pool(
            pools.view(layer_id, D_KV_TAG), latent_full[rows]
        )
        pools.write(layer_id, D_KV_TAG, b, new_pos, kv_rows)
        pools.write(layer_id, INDEXER_KV_TAG, b, new_pos, k_idx_full[rows])
        all_pos = torch.arange(0, P + L, device=device, dtype=torch.long)
        keys = unpack_d_kv_for_pool(
            pools.read(layer_id, D_KV_TAG, b, all_pos), is_nvfp4_d
        )
        idx_keys = pools.read(layer_id, INDEXER_KV_TAG, b, all_pos)
        if cp_ctx is not None:
            assert q_doc_ids is not None
            q_idx = (q_doc_ids == b).nonzero(as_tuple=False).reshape(-1)
            if q_idx.numel() == 0:
                continue
            qp = pos[q_idx].view(-1, 1)
            q_sel = q_idx
        else:
            qp = new_pos.view(L, 1)
            q_sel = rows
        scores = _d_index_scores(attn, q_idx_rot[q_sel], w[q_sel], idx_keys)
        kp = all_pos.view(1, -1)
        remote_ok = kp <= qp - W
        window_ok = (kp <= qp) & (kp > qp - W)
        allowed = _d_allowed(attn, scores, remote_ok, window_ok)
        latent_out[:, q_sel] = _d_attend(attn, q_abs[q_sel], keys, allowed)
    return _d_output(attn, latent_out, c_q, x.dtype)


def embed_streams(model, input_ids: torch.Tensor) -> torch.Tensor:
    """embed → fp32 stream expansion ``[T, n*C]`` (same as the oracle)."""
    T = input_ids.shape[0]
    h = F.embedding(input_ids, model.embed)
    return (
        h.to(torch.float32)
        .unsqueeze(1)
        .expand(T, model.n, model.args.dim)
        .reshape(T, model.n * model.args.dim)
        .contiguous()
    )


def head_hidden(model, h: torch.Tensor) -> torch.Tensor:
    """hc_head contraction + final norm → ``[T, dim]`` (pre-lm_head)."""
    T = h.shape[0]
    h = model.hc_head.head(h.view(T, model.n, model.args.dim))
    return model.final_norm(h)


def _call_block_forward_with_attn(
    layer: Any,
    h: torch.Tensor,
    attn_fn: Any,
    *,
    is_decode: bool,
    attn_accepts_prequant: bool = False,
) -> torch.Tensor:
    return layer.forward_with_attn(
        h,
        attn_fn,
        is_decode=is_decode,
        attn_accepts_prequant=attn_accepts_prequant,
    )


def forward_prefill(
    model,
    kv_cache: Any,
    input_ids: torch.Tensor,
    attention_inputs: Any,
    prepare_streams_fn: Any = None,
    return_pre_hc: bool = False,
    *,
    cp_ctx: Optional[Any] = None,
    aux_hidden_buf: Optional[torch.Tensor] = None,
    moe_plan: Optional[Tuple[int, bool, Optional[Tuple[int, ...]]]] = None,
):
    """Paged prefill over a flat multi-request batch → final-norm hidden
    ``[T, dim]`` (or ``(hidden, pre_hc)`` when ``return_pre_hc=True``).
    ``model``: :class:`Ernie55Transformer` or :class:`Ernie55MtpTransformer`."""
    global _CREATE_TAGGED_CACHE_STORE_WRITER
    device = model.embed.device
    ids_flat = (
        input_ids
        if (input_ids.ndim == 1 and input_ids.is_contiguous())
        else input_ids.reshape(-1)
    )
    if cp_ctx is None:
        cp_ctx = build_ernie55_prefill_cp_ctx(
            model.args, attention_inputs, kv_cache, int(ids_flat.numel()), device
        )
    write_cache_store_impl = None
    if kv_cache is not None and attention_inputs is not None:
        if _CREATE_TAGGED_CACHE_STORE_WRITER is None:
            from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
                create_tagged_cache_store_writer,
            )

            _CREATE_TAGGED_CACHE_STORE_WRITER = create_tagged_cache_store_writer

        write_cache_store_impl = _CREATE_TAGGED_CACHE_STORE_WRITER(
            kv_cache, attention_inputs
        )

    def _make_prefill_moe_cm(layers, T_cur: int, expected_full: Optional[int] = None):
        sync_tokens, sync_counts = _resolve_cp_uniform_moe_plan(
            model.args,
            layers,
            cp_ctx,
            T_cur,
            expected_full_tokens=expected_full,
        )
        if sync_tokens is None and cp_ctx is None and moe_plan is not None:
            sync_tokens = int(moe_plan[0])
            sync_counts = list(moe_plan[2]) if moe_plan[2] is not None else None
        return synchronized_moe_chunk_plan(
            layers,
            T_cur,
            device,
            is_decode_forward=False,
            synchronized_tokens=sync_tokens,
            synchronized_rank_counts=sync_counts,
        )

    begin_fn, end_fn = _maybe_dp_ep_hooks(model)
    use_fused = (
        bool(model.use_fused)
        and model.embed.is_cuda
        and model.embed.dtype == torch.bfloat16
    )
    if use_fused:
        (
            ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope,
            build_fused_cp_prefill_meta,
            build_fused_prefill_meta,
            cast_f32_to_bf16_triton,
        ) = _get_fused_prefill_ops()[-5:]

        if ids_flat.is_cuda:
            ids = ids_flat
        elif int(ids_flat.numel()) == 0:
            ids = torch.empty((0,), dtype=ids_flat.dtype, device=device)
        elif device.type == "cuda" and not ids_flat.is_pinned():
            ids = ids_flat.pin_memory().to(device=device, non_blocking=True)
        else:
            ids = ids_flat.to(device=device, non_blocking=True)
        T = int(ids.numel())
        if cp_ctx is not None:
            meta = build_fused_cp_prefill_meta(
                model.args, kv_cache, attention_inputs, cp_ctx, T, device
            )
        else:
            meta = build_fused_prefill_meta(
                model.args, kv_cache, attention_inputs, T, device
            )
        h = (
            prepare_streams_fn(ids, meta.positions_i32)
            if prepare_streams_fn is not None
            else model.embed_streams_forward(ids)
        )
        expected_full = int(meta.num_tokens) if cp_ctx is not None else None
        return _run_fused_layers_and_head(
            model,
            h,
            kv_cache,
            meta,
            is_decode=False,
            return_pre_hc=return_pre_hc,
            aux_hidden_buf=aux_hidden_buf,
            ernie_mhc_head_rmsnorm=ernie_mhc_head_rmsnorm,
            mhc_aux_capture_scope=mhc_aux_capture_scope,
            cast_f32_to_bf16_triton=cast_f32_to_bf16_triton,
            loop_cm_fn=lambda layers: _make_prefill_moe_cm(layers, T, expected_full),
            enter_fn=(
                (
                    lambda _l, _n, _h: begin_fn(
                        T, is_cuda_graph=False, fixed_pad_tokens=None
                    )
                )
                if begin_fn is not None
                else None
            ),
            cleanup_fn=end_fn,
            post_layer_fn=(
                (lambda lid, _nl: write_cache_store_impl(lid))
                if write_cache_store_impl is not None
                else None
            ),
        )

    input_ids = _to_device_long(ids_flat, device)
    T = int(input_ids.numel())
    attn_primary = primary_attention_inputs(attention_inputs, kv_cache)
    is_s_padded = bool(attn_primary.is_s_padded) if attn_primary is not None else False
    pools = ErniePagedPools(
        kv_cache,
        block_tables_for(kv_cache, attention_inputs),
        model.args,
        kv_dtype=model.embed.dtype,
        is_s_padded=is_s_padded,
    )
    if cp_ctx is not None:

        def _host_ints(
            host_v,
            dev_v,
            fallback_list: List[int],
            min_n: int,
            take_n: Optional[int] = None,
        ) -> List[int]:
            if host_v is not None:
                return [int(x) for x in host_v]
            if dev_v is not None and int(dev_v.numel()) >= min_n:
                if dev_v.is_cuda and take_n == 1:
                    return fallback_list
                cpu_v = dev_v if not dev_v.is_cuda else dev_v.detach().to("cpu")
                vals = [int(x) for x in cpu_v.reshape(-1).tolist()]
                return vals[:take_n] if take_n is not None else vals
            return fallback_list

        il_list = _host_ints(
            cp_ctx.input_lengths_global_host,
            cp_ctx.input_lengths_global,
            [int(cp_ctx.seq_len_full)],
            min_n=2,
        )
        B = len(il_list)
        pl_list = _host_ints(
            cp_ctx.prefix_lengths_host,
            cp_ctx.prefix_lengths,
            [int(cp_ctx.prefix_length)] * B,
            min_n=B,
            take_n=B,
        )
        reqs: List[Req] = []
        pos_parts = []
        cu = 0
        for L_b, P_b in zip(il_list, pl_list):
            reqs.append((cu, L_b, P_b))
            cu += L_b
            pos_parts.append(
                torch.arange(P_b, P_b + L_b, device=device, dtype=torch.long)
            )
        pos_full: Optional[torch.Tensor] = (
            pos_parts[0]
            if len(pos_parts) == 1
            else (
                torch.cat(pos_parts)
                if pos_parts
                else torch.zeros(0, device=device, dtype=torch.long)
            )
        )
        pos = _to_device_long(cp_ctx.global_positions, device)
        req_id_tok = cp_ctx.req_id_per_token
        q_doc_ids: Optional[torch.Tensor] = (
            _to_device_long(req_id_tok, device)
            if req_id_tok is not None
            else torch.zeros(T, device=device, dtype=torch.long)
        )
    else:
        reqs, positions = parse_prefill_inputs(attention_inputs, kv_cache, T)
        pos = _to_device_long(positions, device)
        pos_full = None
        q_doc_ids = None
    eager_max_pos = max((P + max(L, 1) for _, L, P in reqs), default=1)
    h = (
        prepare_streams_fn(input_ids, pos)
        if prepare_streams_fn is not None
        else embed_streams(model, input_ids)
    )
    try:
        with _make_prefill_moe_cm(model.layers, T):
            if begin_fn is not None:
                begin_fn(T, is_cuda_graph=False, fixed_pad_tokens=None)
            for layer_id, layer in enumerate(model.layers):
                attn_impl = h_prefill_attention if layer.is_h else d_prefill_attention
                fn = lambda normed, _impl=attn_impl, _l=layer, _lid=layer_id: _impl(
                    _l.attn,
                    normed,
                    pos,
                    reqs,
                    pools,
                    _lid,
                    cp_ctx=cp_ctx,
                    q_doc_ids=q_doc_ids,
                    pos_full=pos_full,
                    max_pos=eager_max_pos,
                )
                h = _call_block_forward_with_attn(layer, h, fn, is_decode=False)
                if aux_hidden_buf is not None:
                    model.capture_aux_hidden(layer_id, h, aux_hidden_buf)
                if write_cache_store_impl is not None:
                    write_cache_store_impl(layer_id)
    finally:
        if end_fn is not None:
            end_fn()
    pre_hc = h.to(model.embed.dtype).contiguous() if return_pre_hc else None
    hidden = head_hidden(model, h)
    return (hidden, pre_hc) if return_pre_hc else hidden
