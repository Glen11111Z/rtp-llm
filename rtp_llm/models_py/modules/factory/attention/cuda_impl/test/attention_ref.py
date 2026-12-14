"""Reference implementations for attention testing.

Uses PyTorch native FP32 scaled_dot_product_attention as an independent,
zero-JIT numerical ground truth for custom attention implementations.
"""

from typing import List

import torch
import torch.nn.functional as F


def compute_flashinfer_prefill_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Compute reference prefill attention output via PyTorch SDPA (zero JIT).

    Args:
        q: Query tensor [total_tokens, num_heads, head_dim]
        k: Key tensor [total_tokens, num_kv_heads, head_dim]
        v: Value tensor [total_tokens, num_kv_heads, head_dim]
        cu_seqlens: Cumulative sequence lengths [batch_size + 1]
        causal: Whether to use causal attention

    Returns:
        Attention output [total_tokens, num_heads, head_dim]
    """
    cu_seqlens_list = cu_seqlens.tolist()
    num_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    enable_gqa = num_heads != num_kv_heads
    outputs = []

    for i in range(len(cu_seqlens_list) - 1):
        start_idx = int(cu_seqlens_list[i])
        end_idx = int(cu_seqlens_list[i + 1])
        if end_idx == start_idx:
            continue

        q_seq = q[start_idx:end_idx].transpose(0, 1).unsqueeze(0).float()
        k_seq = k[start_idx:end_idx].transpose(0, 1).unsqueeze(0).float()
        v_seq = v[start_idx:end_idx].transpose(0, 1).unsqueeze(0).float()

        output_seq = F.scaled_dot_product_attention(
            q_seq,
            k_seq,
            v_seq,
            is_causal=causal,
            enable_gqa=enable_gqa,
        )
        outputs.append(output_seq.squeeze(0).transpose(0, 1).to(q.dtype))

    if not outputs:
        return torch.empty_like(q)
    return torch.cat(outputs, dim=0)


def compute_flashinfer_decode_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sequence_lengths: List[int],
    block_id_list: List[List[int]],
    seq_size_per_block: int,
) -> torch.Tensor:
    """Compute reference decode attention outputs via PyTorch SDPA (zero JIT).

    Args:
        q: Query tensor [batch_size, num_heads, head_dim]
        k_cache: Key cache tensor [total_blocks, num_kv_heads, block_size, head_dim]
                 in HND (Head, Num_pages, Dim) layout
        v_cache: Value cache tensor [total_blocks, num_kv_heads, block_size, head_dim]
                 in HND (Head, Num_pages, Dim) layout
        sequence_lengths: List of sequence lengths for each batch element
        block_id_list: List of block ID lists for each sequence.
        seq_size_per_block: Size of each block/page in the KV cache

    Returns:
        Reference attention output [batch_size, num_heads, head_dim]
    """
    num_heads = q.shape[1]
    num_kv_heads = k_cache.shape[1]
    head_dim = q.shape[2]
    enable_gqa = num_heads != num_kv_heads

    ref_outputs = []

    for i, seq_len in enumerate(sequence_lengths):
        q_single = q[i].unsqueeze(1).unsqueeze(0).float()  # [1, num_heads, 1, head_dim]

        block_ids = block_id_list[i]
        k_blocks = k_cache[
            block_ids
        ]  # [num_blocks, num_kv_heads, block_size, head_dim]
        v_blocks = v_cache[
            block_ids
        ]  # [num_blocks, num_kv_heads, block_size, head_dim]

        # HND layout -> [1, num_kv_heads, seq_len, head_dim]
        k_seq = (
            k_blocks.permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :seq_len, :]
            .unsqueeze(0)
            .float()
        )
        v_seq = (
            v_blocks.permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :seq_len, :]
            .unsqueeze(0)
            .float()
        )

        ref_output = F.scaled_dot_product_attention(
            q_single,
            k_seq,
            v_seq,
            enable_gqa=enable_gqa,
        )
        ref_outputs.append(ref_output.squeeze(0).squeeze(1).to(q.dtype))

    return torch.stack(ref_outputs, dim=0)
