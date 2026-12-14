import logging
import unittest
from typing import List

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
    PyFlashinferPrefillPagedAttnOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.test.attention_ref import (
    compute_flashinfer_prefill_reference,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.test.base_attention_test import (
    BaseAttentionTest,
    fill_paged_kv_cache,
)
from rtp_llm.ops import KvCacheDataType
from rtp_llm.ops.compute_ops import LayerKVCache

logging.basicConfig(level=logging.INFO, format="%(message)s")


class _PagedPrefillTestBase(BaseAttentionTest):
    """Shared paged prefill helpers; concrete subclasses define test cases."""

    atol = 5e-3

    def setUp(self):
        """Set up test fixtures"""
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available - this test requires CUDA")

        # Call parent setUp for common initialization
        super().setUp()

    def _create_paged_kv_cache(
        self,
        k_ragged: torch.Tensor,
        v_ragged: torch.Tensor,
        sequence_lengths: List[int],
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        block_table: torch.Tensor,
        cache_dtype: torch.dtype,
    ) -> LayerKVCache:
        """
        Convert ragged K, V to paged KV cache format (HND layout)

        Args:
            k_ragged: [total_tokens, num_kv_heads, head_dim]
            v_ragged: [total_tokens, num_kv_heads, head_dim]
            sequence_lengths: List of sequence lengths
            page_size: Page size
            num_kv_heads: Number of KV heads
            head_dim: Head dimension
            block_table: [batch, max_pages] page ids the op will read

        Returns:
            paged_kv_cache: [num_pages, 2, num_kv_heads, page_size, head_dim] (HND layout)
        """
        offsets = [0]
        for seq_len in sequence_lengths:
            offsets.append(offsets[-1] + seq_len)
        per_batch = [
            (
                k_ragged[offsets[i] : offsets[i + 1]],
                v_ragged[offsets[i] : offsets[i + 1]],
            )
            for i in range(len(sequence_lengths))
        ]
        return fill_paged_kv_cache(
            [entry[0] for entry in per_batch],
            [entry[1] for entry in per_batch],
            sequence_lengths,
            block_table,
            page_size,
            num_kv_heads,
            head_dim,
            cache_dtype,
            self.device,
        )

    def _test_prefill_correctness(
        self,
        batch_size: int,
        sequence_lengths: List[int],
        head_num: int = 32,
        head_num_kv: int = 8,
        size_per_head: int = 128,
        page_size: int = 64,
        causal: bool = True,
    ):
        """Test prefill correctness by comparing with flashinfer reference implementation"""

        config = self._create_config(
            head_num=head_num,
            head_num_kv=head_num_kv,
            size_per_head=size_per_head,
            seq_size_per_block=page_size,
        )
        config.attn_configs.is_causal = causal

        attn_inputs = self._create_prefill_attention_inputs(
            batch_size, sequence_lengths, config.seq_size_per_block
        )

        # Create PyFlashinferPrefillPagedAttnOp instance
        attn_op = PyFlashinferPrefillPagedAttnOp(
            config.attn_configs,
            attn_inputs,
        )

        # Check support
        if not attn_op.support(attn_inputs):
            raise RuntimeError(
                "PyFlashinferPrefillPagedAttnOp does not support this configuration"
            )

        # Prepare params
        params = attn_op.prepare(attn_inputs)

        # Create Q input
        total_tokens = sum(sequence_lengths)
        hidden_size_q = config.size_per_head * config.head_num

        # Create Q tensor [total_tokens, hidden_size_q]
        q_flat = torch.randn(
            total_tokens,
            hidden_size_q,
            dtype=torch.float16,
            device=self.device,
        )
        q = q_flat.reshape(total_tokens, config.head_num, config.size_per_head)

        # Create K, V for paged cache
        hidden_size_k = config.size_per_head * config.head_num_kv
        hidden_size_v = config.size_per_head * config.head_num_kv

        k_flat = torch.randn(
            total_tokens,
            hidden_size_k,
            dtype=torch.float16,
            device=self.device,
        )
        v_flat = torch.randn(
            total_tokens,
            hidden_size_v,
            dtype=torch.float16,
            device=self.device,
        )
        k = k_flat.reshape(total_tokens, config.head_num_kv, config.size_per_head)
        v = v_flat.reshape(total_tokens, config.head_num_kv, config.size_per_head)

        cache_dtype = self.cache_dtype(config.attn_configs)
        k = k.to(cache_dtype)
        v = v.to(cache_dtype)

        # Create paged KV cache
        paged_kv_cache = self._create_paged_kv_cache(
            k,
            v,
            sequence_lengths,
            page_size,
            config.head_num_kv,
            config.size_per_head,
            attn_inputs.kv_cache_kernel_block_id,
            cache_dtype,
        )

        # Forward pass through PyFlashinferPrefillPagedAttnOp
        output = attn_op.forward(q, paged_kv_cache)  # Use layer 0

        # Compute reference outputs using flashinfer's reference (with round-trip)
        ref_output = compute_flashinfer_prefill_reference(
            q.to(attn_op.q_dtype).to(q.dtype),
            k.to(q.dtype),
            v.to(q.dtype),
            attn_inputs.cu_seqlens_device,
            causal=causal,
        )

        # Compare outputs
        print(
            f"Testing batch_size={batch_size}, seq_lens={sequence_lengths}, "
            f"head_num={head_num}, kv_head_num={head_num_kv}, "
            f"size_per_head={size_per_head}, page_size={page_size}"
        )

        # Assert closeness (with relaxed tolerance for FP16)
        try:
            self._assert_output_close(output, ref_output, name="Prefill output")
            print("✓ Test passed")
        except AssertionError as e:
            logging.error(f"✗ Test failed: {e}")
            raise

    def _run_chunked_prefill_single_batch(self):
        """Test chunked prefill with single batch (mimics your real scenario)

        Scenario:
        - Existing KV cache: 4884 tokens
        - New Q input: 5 tokens
        - Total KV: 4889 tokens
        """
        print("\n" + "=" * 70)
        print("Testing CHUNKED PREFILL scenario")
        print("  prefix_length: 4884 (existing KV cache)")
        print("  input_length: 5 (new Q tokens)")
        print("  Expected: Q[i] attends to KV[0:4884+i+1]")
        print("=" * 70)

        batch_size = 1
        prefix_lengths = [4884]
        input_lengths = [5]
        page_size = 64
        head_num = 40
        head_num_kv = 8
        size_per_head = 128

        config = self._create_config(
            head_num=head_num,
            head_num_kv=head_num_kv,
            size_per_head=size_per_head,
            seq_size_per_block=page_size,
        )

        # Create chunked prefill attention inputs
        attn_inputs = self._create_chunked_prefill_attention_inputs(
            batch_size, prefix_lengths, input_lengths, config.seq_size_per_block
        )

        # Create PyFlashinferPrefillPagedAttnOp instance
        attn_op = PyFlashinferPrefillPagedAttnOp(config.attn_configs, attn_inputs)

        # Check support
        if not attn_op.support(attn_inputs):
            raise RuntimeError(
                "PyFlashinferPrefillPagedAttnOp does not support chunked prefill"
            )

        # Prepare params
        params = attn_op.prepare(attn_inputs)

        # Create Q input (only for new tokens)
        total_q_tokens = sum(input_lengths)  # 5

        q = torch.randn(
            total_q_tokens,
            config.head_num,
            config.size_per_head,
            dtype=torch.float16,
            device=self.device,
        )

        # Create K, V for FULL sequence (prefix + input)
        total_kv_tokens = sum(
            [p + i for p, i in zip(prefix_lengths, input_lengths)]
        )  # 4889

        k = torch.randn(
            total_kv_tokens,
            config.head_num_kv,
            config.size_per_head,
            dtype=torch.float16,
            device=self.device,
        )
        v = torch.randn(
            total_kv_tokens,
            config.head_num_kv,
            config.size_per_head,
            dtype=torch.float16,
            device=self.device,
        )

        cache_dtype = self.cache_dtype(config.attn_configs)
        k = k.to(cache_dtype)
        v = v.to(cache_dtype)

        # Create paged KV cache
        sequence_lengths = [p + i for p, i in zip(prefix_lengths, input_lengths)]
        paged_kv_cache = self._create_paged_kv_cache(
            k,
            v,
            sequence_lengths,
            page_size,
            config.head_num_kv,
            config.size_per_head,
            attn_inputs.kv_cache_kernel_block_id,
            cache_dtype,
        )

        # Forward pass through PyFlashinferPrefillPagedAttnOp
        print("\nRunning FlashInfer forward pass...")
        output = attn_op.forward(q, paged_kv_cache)

        print(f"Output shape: {output.shape}")
        print(f"Output has NaN: {torch.isnan(output).any().item()}")
        print(f"Output has Inf: {torch.isinf(output).any().item()}")

        # Try to verify the output is not all NaN
        if torch.isnan(output).all():
            raise RuntimeError(
                "❌ All output is NaN! FlashInfer chunked prefill failed!"
            )

        print("✅ Test completed (output not all NaN)")

        # ========== Correctness Verification (Simplified) ==========
        print("\n" + "=" * 70)
        print("Computing reference output (simplified approach)...")
        print("=" * 70)

        # Compute reference directly for the input_len query tokens via PyTorch SDPA (zero JIT).
        prefix_len = prefix_lengths[0]
        input_len = input_lengths[0]
        seq_len = prefix_len + input_len

        q_ref = q.to(attn_op.q_dtype).float()
        k_ref = k.to(q.dtype).float()
        v_ref = v.to(q.dtype).float()
        q_pos = prefix_len + torch.arange(input_len, device=self.device)[:, None]
        k_pos = torch.arange(seq_len, device=self.device)[None, :]
        attn_mask = k_pos <= q_pos
        ref_output = (
            torch.nn.functional.scaled_dot_product_attention(
                q_ref.transpose(0, 1).unsqueeze(0),
                k_ref.transpose(0, 1).unsqueeze(0),
                v_ref.transpose(0, 1).unsqueeze(0),
                attn_mask=attn_mask,
                enable_gqa=(config.head_num != config.head_num_kv),
            )
            .squeeze(0)
            .transpose(0, 1)
            .to(q.dtype)
        )

        print(f"\n[Reference Output]")
        print(f"  Shape: {ref_output.shape}")
        print(f"  Has NaN: {torch.isnan(ref_output).any().item()}")
        print(
            f"  Range: [{ref_output.min().item():.4f}, {ref_output.max().item():.4f}]"
        )

        print(f"\n[Test Output]")
        print(f"  Shape: {output.shape}")
        print(f"  Has NaN: {torch.isnan(output).any().item()}")
        if not torch.isnan(output).any():
            print(f"  Range: [{output.min().item():.4f}, {output.max().item():.4f}]")

        # Compare outputs
        print(f"\n[Correctness Check]")
        try:
            self._assert_output_close(
                output,
                ref_output,
                rtol=max(self.rtol, 1e-2),
                atol=max(self.atol, 1e-2),
                name="Chunked prefill output",
            )
            print("✅ Correctness check PASSED!")
        except AssertionError as e:
            print(f"❌ Correctness check FAILED: {e}")

            # Detailed debugging
            diff = (output - ref_output).abs()
            print(f"\n[Debugging Info]")
            print(f"  Max absolute difference: {diff.max().item():.6f}")
            print(f"  Mean absolute difference: {diff.mean().item():.6f}")
            print(f"  Median absolute difference: {diff.median().item():.6f}")

            # Find tokens with largest errors
            max_diff_idx = int(diff.view(-1).argmax().item())
            token_idx = max_diff_idx // (config.head_num * config.size_per_head)
            print(f"  Token with max error: {token_idx}")
            print(f"    Test output: {output.view(-1)[max_diff_idx].item():.6f}")
            print(f"    Ref output: {ref_output.view(-1)[max_diff_idx].item():.6f}")

            raise

    def _run_multi_batch_small_lengths(self):
        self._test_prefill_correctness(
            batch_size=3,
            sequence_lengths=[8, 16, 24],
            head_num=8,
            head_num_kv=2,
            size_per_head=64,
            page_size=16,
        )

    def _run_large_page_size(self):
        self._test_prefill_correctness(
            batch_size=2,
            sequence_lengths=[128, 256],
            head_num=32,
            head_num_kv=8,
            size_per_head=128,
            page_size=128,
        )


class TestPyFlashinferPrefillPagedAttnOp(_PagedPrefillTestBase):
    """Test suite for PyFlashinferPrefillPagedAttnOp with paged KV cache."""

    def test_single_sequence_small(self):
        self._test_prefill_correctness(
            batch_size=1,
            sequence_lengths=[32],
            head_num=8,
            head_num_kv=2,
            size_per_head=64,
            page_size=16,
        )

    def test_non_causal_prefill(self):
        self._test_prefill_correctness(
            batch_size=2,
            sequence_lengths=[64, 96],
            head_num=8,
            head_num_kv=2,
            size_per_head=64,
            page_size=16,
            causal=False,
        )

    def test_single_sequence_medium(self):
        self._test_prefill_correctness(
            batch_size=1,
            sequence_lengths=[128],
            head_num=32,
            head_num_kv=8,
            size_per_head=128,
            page_size=64,
        )

    def test_single_sequence_large(self):
        self._test_prefill_correctness(
            batch_size=1,
            sequence_lengths=[512],
            head_num=32,
            head_num_kv=8,
            size_per_head=128,
            page_size=64,
        )

    def test_multi_batch_uniform(self):
        self._test_prefill_correctness(
            batch_size=4,
            sequence_lengths=[64, 64, 64, 64],
            head_num=32,
            head_num_kv=8,
            size_per_head=128,
            page_size=64,
        )

    def test_multi_batch_varied(self):
        self._test_prefill_correctness(
            batch_size=4,
            sequence_lengths=[32, 64, 128, 256],
            head_num=32,
            head_num_kv=8,
            size_per_head=128,
            page_size=64,
        )

    def test_chunked_prefill_varlen_rounds_match_dense_attention(self):
        """Prefix hits, mixed chunk lengths and short tails must mask future KV."""
        torch.manual_seed(44)
        lengths = (273, 401)
        config = self._create_config(
            head_num=4, head_num_kv=2, size_per_head=128, seq_size_per_block=64
        )
        config.attn_configs.is_causal = True
        dtype = torch.float16
        cache_dtype = self.cache_dtype(config.attn_configs)
        queries = [
            torch.randn(length, 4, 128, dtype=dtype, device=self.device)
            for length in lengths
        ]
        keys = [
            torch.randn(length, 2, 128, dtype=dtype, device=self.device)
            for length in lengths
        ]
        values = [torch.randn_like(key) for key in keys]
        full_inputs = self._create_chunked_prefill_attention_inputs(
            2, [0, 0], list(lengths), 64
        )
        block_table = full_inputs.kv_cache_kernel_block_id
        cache = self._create_paged_kv_cache(
            torch.cat(keys),
            torch.cat(values),
            list(lengths),
            64,
            2,
            128,
            block_table,
            cache_dtype,
        )
        for initial_prefixes in ((0, 0), (64, 128)):
            for chunk_tokens in (128, 256):
                with self.subTest(prefixes=initial_prefixes, chunk_tokens=chunk_tokens):
                    prefixes = list(initial_prefixes)
                    while any(
                        prefix < length for prefix, length in zip(prefixes, lengths)
                    ):
                        active = [
                            row for row in range(2) if prefixes[row] < lengths[row]
                        ]
                        grants = [
                            min(chunk_tokens, lengths[row] - prefixes[row])
                            for row in active
                        ]
                        inputs = self._create_chunked_prefill_attention_inputs(
                            len(active), [prefixes[row] for row in active], grants, 64
                        )
                        # Keep physical IDs stable while the logical lengths grow.
                        table = block_table[active].contiguous()
                        inputs.kv_cache_block_id = table
                        inputs.kv_cache_kernel_block_id = table
                        inputs.kv_cache_block_id_device = table.to(self.device)
                        inputs.kv_cache_kernel_block_id_device = table.to(self.device)
                        op = PyFlashinferPrefillPagedAttnOp(config.attn_configs, inputs)
                        self.assertTrue(op.support(inputs))
                        op.prepare(inputs)
                        q = torch.cat(
                            [
                                queries[row][prefixes[row] : prefixes[row] + grant]
                                for row, grant in zip(active, grants)
                            ]
                        )
                        output = op.forward(q, cache)
                        references = []
                        for row, grant in zip(active, grants):
                            prefix = prefixes[row]
                            end = prefix + grant
                            k = (
                                keys[row][:end]
                                .to(cache_dtype)
                                .float()
                                .repeat_interleave(2, dim=1)
                            )
                            v = (
                                values[row][:end]
                                .to(cache_dtype)
                                .float()
                                .repeat_interleave(2, dim=1)
                            )
                            scores = torch.einsum(
                                "qhd,khd->hqk",
                                queries[row][prefix:end].to(op.q_dtype).float(),
                                k,
                            ) / (128**0.5)
                            causal = (
                                torch.arange(end, device=self.device)[None, :]
                                > torch.arange(prefix, end, device=self.device)[:, None]
                            )
                            scores.masked_fill_(causal[None], float("-inf"))
                            references.append(
                                torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
                            )
                            prefixes[row] = end
                        reference = torch.cat(references)
                        self._assert_output_close(
                            output.reshape_as(reference).float(),
                            reference,
                            name="Chunked prefill output",
                        )

    def test_chunked_prefill_single_batch(self):
        self._run_chunked_prefill_single_batch()

    def test_multi_batch_small_lengths(self):
        self._run_multi_batch_small_lengths()

    def test_large_page_size(self):
        self._run_large_page_size()

    def test_many_heads(self):
        self._test_prefill_correctness(
            batch_size=2,
            sequence_lengths=[64, 128],
            head_num=64,
            head_num_kv=16,
            size_per_head=128,
            page_size=64,
        )


class TestPyFlashinferPrefillPagedAttnOpFP8(_PagedPrefillTestBase):
    kv_cache_dtype = KvCacheDataType.FP8
    rtol = 4e-2
    atol = 4e-2
    max_mismatch_rate = 1e-5

    def test_chunked_prefill_single_batch(self):
        self._run_chunked_prefill_single_batch()

    def test_multi_batch_small_lengths(self):
        self._run_multi_batch_small_lengths()

    def test_large_page_size(self):
        self._run_large_page_size()


if __name__ == "__main__":
    unittest.main()
