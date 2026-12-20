"""Qwen3 PPU INT8 adapter for ordinary FlashInfer prefill only."""

import torch


def supports_prefill(fmha):
    # Keep the optional FlashInfer dependency out of other model imports.
    from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha as fi

    return (
        type(fmha) in (fi.PyFlashinferPrefillImpl, fi.PyFlashinferPagedPrefillImpl)
        and "forward" not in fmha.__dict__
        and not fmha.attn_inputs.is_cuda_graph
    )


def try_qwen3_prefill_qk_rope(fmha, qkv, norm, kv_cache):
    """None is safe to retry only before the first in-place kernel launches."""
    if not supports_prefill(fmha) or not fmha.need_rope_kv_cache:
        return None

    from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha as fi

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

    # Q/K are already rotated. Reuse FlashInfer's layout, cache-store and
    # attention implementations without re-entering its RoPE/write path.
    query, key, value = qkv.view(-1, 32, 128).split((16, 8, 8), dim=1)
    key = fi.quantize_to_fp8_if_needed(key, dtype)
    value = fi.quantize_to_fp8_if_needed(value, dtype)
    if not written:
        writer.forward(key, value, kv_cache)
    inputs = fmha._prepare_fmha_input(query, key, value)
    fi.common.apply_write_cache_store(fmha.write_cache_store_impl, fmha.attn_inputs, kv_cache)
    return fmha.fmha_impl.forward(*inputs, kv_cache)
