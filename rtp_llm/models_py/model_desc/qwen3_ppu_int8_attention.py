"""Qwen3 PPU INT8 adapter for eager and graph FlashInfer and FA3 prefill."""

import torch


def _prefill_backend(fmha):
    # Keep attention registration out of other model imports.
    from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha as fi

    paged = type(fmha) is fi.PyFlashinferPagedPrefillImpl
    if not paged and isinstance(fmha, fi.PyFlashinferPagedPrefillImpl):
        from rtp_llm.models_py.modules.factory.attention.ppu_impl.flashinfer_multislot_full_prefill import (
            PpuFlashinferPrefixEagerImpl,
        )

        paged = type(fmha) is PpuFlashinferPrefixEagerImpl
    if paged or type(fmha) is fi.PyFlashinferPrefillImpl:
        if "forward" not in fmha.__dict__ and not fmha.attn_inputs.is_cuda_graph:
            return "flashinfer"
        return None

    from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
        FA3PrefillPagedImpl,
    )

    if type(fmha) is not FA3PrefillPagedImpl or "forward" in fmha.__dict__:
        return None
    inputs = fmha.attn_inputs
    decode = getattr(inputs, "sequence_lengths", None)
    if (
        inputs.is_prefill
        and not inputs.is_cuda_graph
        and not getattr(inputs, "is_target_verify", False)
        and getattr(inputs, "prefill_cuda_graph_copy_params", None) is None
        and (decode is None or decode.numel() == 0)
        and fmha.need_rope_kv_cache
        and fi.attn_kv_dtype(fmha.attn_configs) == torch.bfloat16
    ):
        return "fa3"
    return None


def _supports_ppu_graph(fmha):
    # Graph implementations have their own validated metadata and no eager
    # attn_inputs. Never relax the eager FA3/FlashInfer checks above.
    if getattr(fmha, "_w8a8_pages", None) is None:
        return False
    from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill import (
        PpuFA3PagedFullPrefillGraphImpl,
    )
    from rtp_llm.models_py.modules.factory.attention.ppu_impl.flashinfer_multislot_full_prefill import (
        PpuFlashinferMultiSlotFullPrefillGraphImpl,
    )
    from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill import (
        PpuFlashinferFullPrefillGraphImpl,
    )

    if type(fmha) not in (
        PpuFA3PagedFullPrefillGraphImpl,
        PpuFlashinferMultiSlotFullPrefillGraphImpl,
        PpuFlashinferFullPrefillGraphImpl,
    ) or "forward" in fmha.__dict__:
        return False
    cfg = fmha.config
    return (
        (cfg.head_num, cfg.kv_head_num, cfg.size_per_head) == (16, 8, 128)
        and 0 < cfg.kernel_tokens_per_block == fmha._w8a8_pages.page_size
    )


def supports_prefill(fmha):
    return _supports_ppu_graph(fmha) or _prefill_backend(fmha) is not None


def _try_graph_qk_rope(fmha, qkv, norm, kv_cache):
    from rtp_llm.models_py.modules.factory.attention import common
    from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha as fi

    rope, writer, params = fmha.rope, fmha.cache_writer, fmha.params
    state = fmha._w8a8_pages
    raw = getattr(kv_cache, "kv_cache_base", None)
    append = getattr(fi.rtp_llm_ops, "try_qwen3_qk_norm_rope_kv_", None)
    if (
        append is None
        or not isinstance(raw, torch.Tensor)
        or raw.dtype != torch.bfloat16
        or qkv.shape != (fmha.token_capacity, 4096)
        or type(rope) is not fi.MhaRotaryEmbeddingOp
        or (rope.num_heads, rope.num_kv_heads, rope.head_size) != (16, 8, 128)
        or type(writer) is not fi.KVCacheWriteOp
        or "forward" in rope.__dict__
        or "forward" in writer.__dict__
        or "forward_from_written_kv" in fmha.__dict__
        or rope.params is not params
        or writer.params is not params
        or rope.is_neox_style
        or rope.cos_sin_cache is None
        or (norm.head_num, norm.kv_head_num, norm.size_per_head) != (16, 8, 128)
        or not state.matches(params)
    ):
        return None

    page = fmha.config.kernel_tokens_per_block
    paged = common.reshape_paged_kv_cache(raw, 8, page, 128)
    # A conversion must never write to a temporary copy of the KV cache.
    if paged.shape[1:] != (2, 8, page, 128) or paged.data_ptr() != raw.data_ptr():
        return None
    if not append(
        qkv, norm.q_weight, norm.k_weight, rope.cos_sin_cache, params.positions_d,
        norm.eps, paged, params.batch_indice_d, params.decode_page_indptr_d,
        state.indices,
    ):
        return None
    # Q/K and the cache have been modified. Never retry via forward().
    state.active = True
    return fmha.forward_from_written_kv(qkv, paged)


def try_qwen3_prefill_qk_rope(fmha, qkv, norm, kv_cache):
    """None is safe to retry only before the first in-place kernel launches."""
    if _supports_ppu_graph(fmha):
        return _try_graph_qk_rope(fmha, qkv, norm, kv_cache)
    backend = _prefill_backend(fmha)
    if backend is None or not fmha.need_rope_kv_cache:
        return None

    from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha as fi

    if backend == "fa3":
        pages = getattr(kv_cache, "kv_cache_base", None)
        if not isinstance(pages, torch.Tensor) or pages.dtype != torch.bfloat16:
            return None

    rope = fmha.rope_impl
    if (
        type(rope) is not fi.MhaRotaryEmbeddingOp
        or "forward" in rope.__dict__
        or rope.is_neox_style
        or rope.cos_sin_cache is None
        or (rope.num_heads, rope.num_kv_heads, rope.head_size) != (16, 8, 128)
        or (norm.head_num, norm.kv_head_num, norm.size_per_head) != (16, 8, 128)
    ):
        return None

    args = (qkv, norm.q_weight, norm.k_weight, rope.cos_sin_cache, rope.params.positions_d, norm.eps)
    dtype = fi.attn_kv_dtype(fmha.attn_configs)
    writer = fmha.kv_cache_write_op
    append = getattr(fi.rtp_llm_ops, "try_qwen3_qk_norm_rope_kv_", None)
    written = False
    if (
        kv_cache is not None
        and append is not None
        and dtype == torch.bfloat16
        and type(writer) is fi.KVCacheWriteOp
        and "forward" not in writer.__dict__
        and writer.params is fmha.rope_params
        and rope.params is fmha.rope_params
        and isinstance(kv_cache.kv_cache_base, torch.Tensor)
    ):
        params = fmha.rope_params
        written = append(
            *args, kv_cache.kv_cache_base, params.batch_indice_d,
            params.decode_page_indptr_d, params.page_indice_d,
        )
    if not written:
        rotate = getattr(fi.rtp_llm_ops, "try_qwen3_qk_norm_rope_", None)
        if rotate is None or not rotate(*args):
            return None

    # Do not re-enter either backend's RoPE/write path after mutating Q/K.
    query, key, value = qkv.view(-1, 32, 128).split((16, 8, 8), dim=1)
    key = fi.quantize_to_fp8_if_needed(key, dtype)
    value = fi.quantize_to_fp8_if_needed(value, dtype)
    if not written:
        writer.forward(key, value, kv_cache)
    # FA3 reads both K and V directly from the paged cache.
    inputs = (query,) if backend == "fa3" else fmha._prepare_fmha_input(query, key, value)
    fi.common.apply_write_cache_store(fmha.write_cache_store_impl, fmha.attn_inputs, kv_cache)
    return fmha.fmha_impl.forward(*inputs, kv_cache)
