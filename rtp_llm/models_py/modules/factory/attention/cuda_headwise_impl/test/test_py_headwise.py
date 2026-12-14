import itertools
import logging
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.attention.cuda_headwise_impl import headwise_fp8
from rtp_llm.models_py.modules.factory.attention.cuda_headwise_impl.headwise import (
    HeadWisePrefillAttnOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_headwise_impl.headwise_fp8 import (
    HeadWiseFP8PrefillAttnOp,
)
from rtp_llm.ops import AttentionConfigs, ParallelismConfig
from rtp_llm.ops.compute_ops import PyAttentionInputs


class TestHeadwisePrefillOp(unittest.TestCase):
    """
    Test suite for HeadWisePrefillAttnOp with correctness verification
    using flex_attention as a reference.
    """

    # -----------------------------
    # Data structures (从原始代码移动)
    # -----------------------------
    @dataclass(frozen=True)
    class Case:
        batch_size: int
        kv_len: int
        qo_len: int
        window_left: int
        num_kv_heads: int
        num_qo_heads: int
        head_dim: int
        page_size: int

    class KVCache:
        def __init__(self, kv_cache_base: torch.Tensor):
            self.kv_cache_base = kv_cache_base

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        cls.dtype = torch.bfloat16
        cls.index_dtype = torch.int32
        cls.sink_token_num = 4
        cls.swa_token_num = 8192
        cls.seqlen_threshold = 16384
        # Cache the HeadWisePrefillAttnOp instance across test methods to avoid
        # repeatedly allocating 512MB workspaces.
        cls._cached_op_key: Optional[Tuple[int, int, int, int]] = None
        cls._op: Optional[HeadWisePrefillAttnOp] = None

    @classmethod
    def tearDownClass(cls):
        cls._op = None
        cls._cached_op_key = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def setUp(self):
        """在每个测试方法运行前执行"""
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    def _build_headwise_config(self, case: Case) -> dict:
        return {
            "sink_token_num": self.sink_token_num,
            "swa_token_num": self.swa_token_num,
            "seqlen_threshold": self.seqlen_threshold,
            "0": [0] * case.num_qo_heads,
        }

    def _build_attention_config(self, case: Case) -> AttentionConfigs:
        cfg = AttentionConfigs()
        cfg.head_num = case.num_qo_heads
        cfg.kv_head_num = case.num_kv_heads
        cfg.size_per_head = case.head_dim
        cfg.tokens_per_block = case.page_size
        return cfg

    @staticmethod
    def _build_parallelism_config() -> ParallelismConfig:
        pcfg = ParallelismConfig()
        pcfg.tp_rank = 0
        return pcfg

    def _get_or_create_op(self, case: Case) -> HeadWisePrefillAttnOp:
        cls = type(self)
        key = (case.num_qo_heads, case.num_kv_heads, case.head_dim, case.page_size)
        if cls._op is None or cls._cached_op_key != key:
            with self.subTest(msg=f"Rebuilding op for case: {case}"):
                attn_cfg = self._build_attention_config(case)
                par_cfg = self._build_parallelism_config()
                hw_cfg = self._build_headwise_config(case)
                cls._op = HeadWisePrefillAttnOp(attn_cfg, par_cfg, hw_cfg)
                cls._cached_op_key = key
        return cls._op

    def _make_attn_inputs(self, case: Case) -> PyAttentionInputs:
        attn_inputs = PyAttentionInputs()
        attn_inputs.input_lengths = torch.tensor(
            [case.qo_len] * case.batch_size, device=self.device, dtype=torch.int32
        )
        attn_inputs.prefix_lengths = torch.tensor(
            [case.kv_len - case.qo_len] * case.batch_size,
            device=self.device,
            dtype=torch.int32,
        )
        num_pages_per_seq = (case.kv_len + case.page_size - 1) // case.page_size
        total_num_pages = num_pages_per_seq * case.batch_size
        attn_inputs.kv_cache_block_id_device = torch.arange(
            0, total_num_pages, device=self.device, dtype=self.index_dtype
        ).view(case.batch_size, num_pages_per_seq)
        attn_inputs.headwise_config = self._build_headwise_config(case)
        return attn_inputs

    def _make_paged_kv_cache(
        self, k: torch.Tensor, v: torch.Tensor, case: Case
    ) -> KVCache:
        num_pages_per_seq = (case.kv_len + case.page_size - 1) // case.page_size
        total_num_pages = num_pages_per_seq * case.batch_size
        k_cache = k.view(
            total_num_pages, case.page_size, case.num_kv_heads, case.head_dim
        ).transpose(1, 2)
        v_cache = v.view(
            total_num_pages, case.page_size, case.num_kv_heads, case.head_dim
        ).transpose(1, 2)
        kv_cache_base = torch.stack([k_cache, v_cache], dim=1)
        return self.KVCache(kv_cache_base)

    def _make_qkv(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, case: Case
    ) -> torch.Tensor:
        return torch.cat(
            [q, k[: case.batch_size * case.qo_len], v[: case.batch_size * case.qo_len]],
            dim=1,
        )

    def forward_flex(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, case: Case
    ) -> torch.Tensor:
        """Exact chunked FP32 reference for causal + sink + sliding-window attention."""
        B, S_q, S_k = case.batch_size, case.qo_len, case.kv_len
        H_q, H_k, D = case.num_qo_heads, case.num_kv_heads, case.head_dim
        ret_len = S_k - S_q
        sink = self.sink_token_num
        window_left = case.window_left
        q_ = q.view(B, S_q, H_q, D).transpose(1, 2).float()
        k_ = k.view(B, S_k, H_k, D).transpose(1, 2).float()
        v_ = v.view(B, S_k, H_k, D).transpose(1, 2).float()
        if H_q != H_k:
            repeat = H_q // H_k
            k_ = k_.repeat_interleave(repeat, dim=1)
            v_ = v_.repeat_interleave(repeat, dim=1)

        out = torch.empty_like(q_, dtype=q.dtype)
        block_q = 256
        for qs in range(0, S_q, block_q):
            qe = min(qs + block_q, S_q)
            win_end = qe + ret_len
            sink_end = min(sink, win_end)
            win_start = max(sink_end, qs + ret_len - window_left)
            if win_start <= sink_end:
                k_act = k_[:, :, :win_end, :]
                v_act = v_[:, :, :win_end, :]
                kv_pos = torch.arange(0, win_end, device=self.device)
            else:
                k_act = torch.cat(
                    (k_[:, :, :sink_end, :], k_[:, :, win_start:win_end, :]), dim=2
                )
                v_act = torch.cat(
                    (v_[:, :, :sink_end, :], v_[:, :, win_start:win_end, :]), dim=2
                )
                kv_pos = torch.cat(
                    (
                        torch.arange(0, sink_end, device=self.device),
                        torch.arange(win_start, win_end, device=self.device),
                    )
                )
            q_pos = torch.arange(qs, qe, device=self.device)[:, None] + ret_len
            attn_mask = (
                ((q_pos - kv_pos[None, :]) <= window_left) | (kv_pos[None, :] < sink)
            ) & (q_pos >= kv_pos[None, :])
            out[:, :, qs:qe, :] = F.scaled_dot_product_attention(
                q_[:, :, qs:qe, :],
                k_act,
                v_act,
                attn_mask=attn_mask,
            ).to(q.dtype)
        return out.transpose(1, 2).reshape(B * S_q, H_q, D)

    def forward_headwise_op(
        self,
        case: Case,
        qkv: torch.Tensor,
        cache: KVCache,
        attn_inputs: PyAttentionInputs,
    ) -> torch.Tensor:
        op = self._get_or_create_op(case)
        if not op.support(attn_inputs):
            self.skipTest(
                "HeadWisePrefillAttnOp not supported (missing flashinfer/rtp_kernel)"
            )
        op.prepare(attn_inputs)
        op._get_headwise_config(0)
        return op.forward(qkv, cache, None)

    # -------------------------
    # Core Test Runner Logic
    # -------------------------
    def _run_correctness_check(self, case: Case, rtol=1e-2, atol=1e-2):
        """The core logic, similar to the original run_one."""
        logging.info(f"Running test for case: {case}")

        q = torch.randn(
            case.batch_size * case.qo_len,
            case.num_qo_heads,
            case.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        k = torch.randn(
            case.batch_size * case.kv_len,
            case.num_kv_heads,
            case.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        v = torch.randn(
            case.batch_size * case.kv_len,
            case.num_kv_heads,
            case.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        cache = self._make_paged_kv_cache(k, v, case)
        qkv = self._make_qkv(q, k, v, case)
        attn_inputs = self._make_attn_inputs(case)

        out_op = self.forward_headwise_op(case, qkv, cache, attn_inputs)
        out_ref = self.forward_flex(q, k, v, case)

        out_op_flat = out_op.reshape(case.batch_size * case.qo_len, -1)
        out_ref_flat = out_ref.reshape(case.batch_size * case.qo_len, -1)

        torch.testing.assert_close(out_ref_flat, out_op_flat, rtol=rtol, atol=atol)
        logging.info(f"✓ Test passed for case: {case}")

    # -------------------------
    # Test Cases (replaces the old main loop)
    # -------------------------
    def test_chunk_with_cached_prefix(self):
        case = self.Case(
            batch_size=1,
            kv_len=16384,
            qo_len=128,
            window_left=8192,
            num_kv_heads=1,
            num_qo_heads=8,
            head_dim=128,
            page_size=128,
        )
        self._run_correctness_check(case)

    def test_long_context_prefill(self):
        """Tests prefill with multi-batch and long context lengths above seqlen_threshold."""
        logging.info("\n=== Testing Long Context Prefill ===")

        cases = [
            (2, 16384, 16384),
            (1, 32768, 32768),
        ]

        for batch_size, kv_len, qo_len in cases:
            case = self.Case(
                batch_size=batch_size,
                kv_len=kv_len,
                qo_len=qo_len,
                window_left=8192,
                num_kv_heads=1,
                num_qo_heads=8,
                head_dim=128,
                page_size=128,
            )

            with self.subTest(case=case):
                self._run_correctness_check(case)

    def test_various_page_sizes(self):
        """Tests different page sizes for memory layout (128 covered by long_context_prefill)."""
        logging.info("\n=== Testing Various Page Sizes ===")

        page_sizes = [256, 512]
        for ps in page_sizes:
            case = self.Case(
                batch_size=1,
                kv_len=16384,
                qo_len=16384,
                window_left=8192,
                num_kv_heads=1,
                num_qo_heads=8,
                head_dim=128,
                page_size=ps,
            )
            with self.subTest(page_size=ps, case=case):
                self._run_correctness_check(case)

    def test_various_head(self):
        """Tests different GQA head ratios (8:1 covered by long_context_prefill)."""
        logging.info("\n=== Testing Various Head Ratios ===")

        qo_head = [8, 8]
        kv_head = [4, 8]
        for i in range(len(qo_head)):
            case = self.Case(
                batch_size=1,
                kv_len=16384,
                qo_len=16384,
                window_left=8192,
                num_kv_heads=kv_head[i],
                num_qo_heads=qo_head[i],
                head_dim=128,
                page_size=128,
            )
            with self.subTest(case=case):
                self._run_correctness_check(case)


class TestHeadwiseFP8Chunk(unittest.TestCase):
    def test_cached_prefix_fp8_forward_matches_reference(self):
        if not (headwise_fp8._HAS_FLASH_ATTN_3 and headwise_fp8._HAS_RTP_KERNEL_FP8):
            self.skipTest("FP8 HeadWise kernels are unavailable")

        torch.manual_seed(42)
        prefix_len, chunk_len, page_size, head_dim = 64, 16, 64, 128
        kv_len = prefix_len + chunk_len
        config = AttentionConfigs()
        config.head_num = config.kv_head_num = 1
        config.size_per_head = head_dim
        config.tokens_per_block = page_size
        parallel = ParallelismConfig()
        parallel.tp_rank = 0
        op = HeadWiseFP8PrefillAttnOp(
            config,
            parallel,
            {
                "sink_token_num": 4,
                "swa_token_num": 64,
                "seqlen_threshold": 64,
                "0": [1],
            },
        )
        inputs = PyAttentionInputs()
        inputs.input_lengths = torch.tensor(
            [chunk_len], device="cuda", dtype=torch.int32
        )
        inputs.prefix_lengths = torch.tensor(
            [prefix_len], device="cuda", dtype=torch.int32
        )
        inputs.kv_cache_block_id_device = torch.tensor(
            [[0, 1]], device="cuda", dtype=torch.int32
        )
        op.prepare(inputs)
        op._get_headwise_config(0)
        self.assertFalse(op.batch_items[0].use_headwise)

        q = (
            torch.randn((chunk_len, 1, head_dim), device="cuda", dtype=torch.bfloat16)
            / 4
        )
        k = (
            torch.randn((kv_len, 1, head_dim), device="cuda", dtype=torch.bfloat16) / 4
        ).to(torch.float8_e4m3fn)
        v = (torch.randn_like(k.float()) / 4).to(torch.float8_e4m3fn)
        cache = torch.zeros(
            (2, 2, 1, page_size, head_dim), device="cuda", dtype=torch.float8_e4m3fn
        )
        for page in range(2):
            start, end = page * page_size, min((page + 1) * page_size, kv_len)
            cache[page, 0, 0, : end - start] = k[start:end, 0]
            cache[page, 1, 0, : end - start] = v[start:end, 0]
        qkv = torch.cat((q, torch.zeros_like(q), torch.zeros_like(q)), dim=1).flatten(1)
        output = op.forward(qkv, SimpleNamespace(kv_cache_base=cache), None)

        mask = torch.arange(kv_len, device="cuda")[None, :] <= (
            prefix_len + torch.arange(chunk_len, device="cuda")[:, None]
        )
        reference = (
            torch.nn.functional.scaled_dot_product_attention(
                q.to(torch.float8_e4m3fn).float().transpose(0, 1),
                k.float().transpose(0, 1),
                v.float().transpose(0, 1),
                attn_mask=mask,
            )
            .transpose(0, 1)
            .flatten(1)
        )
        torch.testing.assert_close(output.float(), reference, rtol=0.1, atol=0.05)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    unittest.main()
