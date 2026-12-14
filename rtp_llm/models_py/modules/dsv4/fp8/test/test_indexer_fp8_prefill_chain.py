"""UT: IndexerFP8 prefill kernel chain — gather + score + top-K + legacy MQA dispatch."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as _indexer_score_mod
from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
    indexer_q_fp8_quant_fold,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES as EB,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_HEAD_DIM as D,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import fp8_mqa_indexer_score
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.ops.compute_ops import rtp_llm_ops

_OPS = (
    "cp_gather_indexer_k_quant_cache",
    "indexer_k_quant_and_cache",
    "dsv4_top_k_per_row_prefill",
)


class LegacyMQADispatchTest(unittest.TestCase):
    def test_restored_wheel_is_enabled_only_for_sm100_and_sm103(self):
        from rtp_llm.models_py.utils import legacy_mqa

        score = _indexer_score_mod
        wheel = SimpleNamespace(get_paged_mqa_logits_metadata=Mock())
        restored = Mock()
        for cc, has_restored, old_ok, native in (
            ((10, 0), True, False, True),
            ((10, 0), False, False, False),
            ((10, 3), True, False, True),
            ((9, 0), True, False, False),
            ((12, 0), True, False, False),
            ((10, 3), False, True, True),
        ):
            wheel.get_legacy_paged_mqa_logits_metadata = (
                restored if has_restored else None
            )
            with (
                self.subTest(cc=cc, has_restored=has_restored),
                patch.object(torch.cuda, "get_device_capability", return_value=cc),
                patch.multiple(
                    score,
                    _deep_gemm=wheel,
                    _HAS_DEEP_GEMM=True,
                    _HAS_DEEP_GEMM_MQA=True,
                    _DEEP_GEMM_SM100_LEGACY_OK=old_ok,
                ),
            ):
                self.assertEqual(score.supports_mqa_logits("cuda", 64), native)
                self.assertEqual(
                    score.supports_paged_mqa_logits("cuda", 64, 64), native
                )
                getter = legacy_mqa.group128_metadata(wheel, "cuda", 64)
                if cc in ((10, 0), (10, 3)) and has_restored:
                    self.assertIs(getter, restored)
                    self.assertFalse(score.supports_mqa_logits("cuda", 6))
                    self.assertFalse(score.supports_paged_mqa_logits("cuda", 16, 64))
                elif has_restored:
                    self.assertIsNone(getter)
                    self.assertIs(legacy_mqa.restored_support(wheel, "cuda", 64), False)
                else:
                    self.assertIs(getter, wheel.get_paged_mqa_logits_metadata)
                    if old_ok:
                        self.assertTrue(score.supports_mqa_logits("cuda", 6))

    def test_shared_indexer_keeps_triton_on_other_gpus(self):
        from rtp_llm.models_py.modules.base.cuda import indexer_op

        wheel = SimpleNamespace(
            get_legacy_paged_mqa_logits_metadata=Mock(),
            fp8_mqa_logits=Mock(),
            fp8_paged_mqa_logits=Mock(),
        )
        q = Mock(device=torch.device("cuda"))
        q.size.return_value = 64
        for cc in ((9, 0), (12, 0)):
            with (
                self.subTest(cc=cc),
                patch.object(torch.cuda, "get_device_capability", return_value=cc),
                patch.object(indexer_op, "deep_gemm", wheel),
                patch.object(indexer_op, "legacy_fp8_mqa_logits") as prefill,
                patch.object(indexer_op, "legacy_fp8_paged_mqa_logits") as paged,
            ):
                self.assertIs(
                    indexer_op._fp8_mqa_logits_compat(q), prefill.return_value
                )
                self.assertIs(
                    indexer_op._fp8_paged_mqa_logits_compat(
                        q, None, None, None, None, 64, 128
                    ),
                    paged.return_value,
                )
                self.assertIsNone(
                    indexer_op._get_paged_mqa_logits_metadata_compat(q, 64, 128)
                )
                wheel.fp8_mqa_logits.assert_not_called()
                wheel.fp8_paged_mqa_logits.assert_not_called()
                wheel.get_legacy_paged_mqa_logits_metadata.assert_not_called()

    def test_shared_indexer_accepts_rank_one_placeholder_q_and_none_deepgemm(self):
        from rtp_llm.models_py.modules.base.cuda import indexer_op
        from rtp_llm.models_py.utils import legacy_mqa

        self.assertIsNone(legacy_mqa.group128_metadata(None, "cuda", 64))
        restored_wheel = SimpleNamespace(
            get_legacy_paged_mqa_logits_metadata=Mock(),
        )
        with patch.object(
            torch.cuda,
            "get_device_capability",
            side_effect=RuntimeError("no CUDA device"),
        ):
            self.assertIs(
                legacy_mqa.restored_support(restored_wheel, "cuda", 64, 64), False
            )
            self.assertIs(
                legacy_mqa.restored_support(restored_wheel, "cpu", 64, 64), False
            )

        placeholder_q = torch.empty(0)
        metadata = torch.tensor([2, 64, 80], dtype=torch.int32)
        expected_logits = torch.zeros(2, 64)
        vendor = SimpleNamespace(
            get_num_sms=lambda: 80,
            get_paged_mqa_logits_metadata=Mock(return_value=metadata),
            fp8_paged_mqa_logits=Mock(return_value=expected_logits),
            fp8_mqa_logits=Mock(return_value=expected_logits),
        )
        with (
            patch.object(indexer_op, "deep_gemm", vendor),
            patch.object(indexer_op, "_paged_mqa_context_lens_dim", None),
        ):
            self.assertIs(
                indexer_op._fp8_mqa_logits_compat(placeholder_q),
                expected_logits,
            )
            self.assertIs(
                indexer_op._fp8_paged_mqa_logits_compat(
                    q=placeholder_q,
                    kv_cache=torch.empty(0),
                    weights=torch.empty(0),
                    context_lens=torch.tensor([7, 11], dtype=torch.int32),
                    block_table=torch.empty(0),
                    block_kv=64,
                    max_context_len=64,
                ),
                expected_logits,
            )

    def test_sparse_mla_schedule_refresh_supports_restored_wheel_and_unsupported_skip(
        self,
    ):
        from rtp_llm.models_py.modules.base.cuda import indexer_op
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_impl as sparse,
        )

        schedule = torch.tensor([[0, 0], [2, 0]], dtype=torch.int32)
        restored_only = SimpleNamespace(
            get_num_sms=lambda: 148,
            get_legacy_paged_mqa_logits_metadata=Mock(return_value=schedule),
        )
        lengths = Mock(spec=torch.Tensor)
        lengths.device = torch.device("cuda")
        lengths.ndim = 1
        lengths.numel.return_value = 2
        lengths.reshape.return_value.contiguous.return_value.view.return_value = (
            torch.tensor([[8], [16]], dtype=torch.int32)
        )
        inputs = SimpleNamespace(
            input_lengths=torch.empty(0, dtype=torch.int32),
            is_prefill=False,
            is_target_verify=False,
            is_draft_extend=False,
        )

        for cc in ((10, 0), (10, 3)):
            impl = sparse.SparseMlaImpl.__new__(sparse.SparseMlaImpl)
            impl.seq_size_per_block = 64
            impl.fmha_params = SimpleNamespace(
                kvlen_d=lengths, expanded_seq_lens=lengths, schedule_metadata=None
            )
            with (
                self.subTest(cc=cc),
                patch.dict("sys.modules", {"deep_gemm": restored_only}),
                patch.object(indexer_op, "deep_gemm", restored_only),
                patch.object(indexer_op, "_paged_mqa_context_lens_dim", None),
                patch.object(sparse, "is_sm10x", return_value=True),
                patch.object(torch.cuda, "get_device_capability", return_value=cc),
            ):
                impl._refresh_paged_mqa_schedule_metadata(inputs, False)
                self.assertIs(impl.fmha_params.schedule_metadata, schedule)

        impl_unsupported = sparse.SparseMlaImpl.__new__(sparse.SparseMlaImpl)
        impl_unsupported.seq_size_per_block = 64
        impl_unsupported.fmha_params = SimpleNamespace(
            kvlen_d=lengths,
            expanded_seq_lens=lengths,
            schedule_metadata=None,
            schedule_next_n=1,
        )
        with (
            patch.dict("sys.modules", {"deep_gemm": restored_only}),
            patch.object(indexer_op, "deep_gemm", restored_only),
            patch.object(sparse, "is_sm10x", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
        ):
            # Must skip cleanly on unsupported GPUs even during graph replay (forbid_realloc=True).
            impl_unsupported._refresh_paged_mqa_schedule_metadata(inputs, True)
            self.assertIsNone(impl_unsupported.fmha_params.schedule_metadata)


class IndexerFP8PrefillChainTest(unittest.TestCase):
    def setUp(self) -> None:
        if not (torch.cuda.is_available() and all(fu.has_rtp_op(op) for op in _OPS)):
            self.skipTest("CUDA + gather/quant/topk ops required")
        self.device, self.n_heads, self.q_bs, self.k_bs = (
            torch.device("cuda"),
            32,
            128,
            64,
        )
        torch.manual_seed(42)

    def _run_chain(self, N: int, nkv: int, topk: int, *, rev=False, causal=True):
        dev, nb = self.device, (nkv + self.k_bs - 1) // self.k_bs
        pool = torch.empty(nb, self.k_bs, EB, dtype=torch.uint8, device=dev)
        kb = torch.randn(nkv, D, dtype=torch.bfloat16, device=dev)
        rtp_llm_ops.indexer_k_quant_and_cache(
            kb,
            pool,
            torch.arange(nkv, dtype=torch.int64, device=dev),
            self.q_bs,
            "ue8m0",
        )
        ar = (
            torch.arange(nb - 1, -1, -1, dtype=torch.int32, device=dev)
            if rev
            else torch.arange(nb, dtype=torch.int32, device=dev)
        )
        kq = torch.empty((nkv, D), dtype=torch.float8_e4m3fn, device=dev)
        ksu = torch.empty((nkv, 4), dtype=torch.uint8, device=dev)
        rtp_llm_ops.cp_gather_indexer_k_quant_cache(
            pool, kq, ksu, ar.view(1, nb), fu.t32([0, nkv], dev)
        )
        ksc = ksu.view(torch.float32).squeeze(-1)
        self.assertEqual((ksc.dim(), ksc.dtype), (1, torch.float32))

        qb = torch.randn(N, self.n_heads, D, dtype=torch.bfloat16, device=dev)
        wb = torch.rand(N, self.n_heads, dtype=torch.bfloat16, device=dev)
        qf, wf = indexer_q_fp8_quant_fold(
            qb.view(1, N, self.n_heads, D), wb.view(1, N, self.n_heads)
        )
        ks = torch.zeros(N, dtype=torch.int32, device=dev)
        ke = (
            torch.arange(1, N + 1, dtype=torch.int32, device=dev).clamp(max=nkv)
            if causal
            else torch.full((N,), nkv, dtype=torch.int32, device=dev)
        )
        with fu.count_indexer_dispatch("mqa") as (cnt, fbk):
            lg = fp8_mqa_indexer_score(
                qf.view(N, self.n_heads, D),
                wf.view(N, self.n_heads),
                kq,
                ksc,
                ks,
                ke,
                clean_logits=False,
            )
        fu.assert_indexer_dispatch(
            cnt, fbk, mode="mqa", expected_calls=1, num_heads=self.n_heads
        )
        self.assertEqual((lg.shape, lg.dtype), ((N, nkv), torch.float32))
        out = torch.empty((N, topk), dtype=torch.int32, device=dev)
        rtp_llm_ops.dsv4_top_k_per_row_prefill(
            lg, ks, ke, out, N, lg.stride(0), lg.stride(1), topk
        )
        return out

    def test_chain_causal_k_scale_glue_and_multi_block_indirection(self) -> None:
        tk = self._run_chain(32, 64, 2048, causal=True)
        self.assertEqual((tk.shape, tk.dtype), ((32, 2048), torch.int32))
        for r in range(32):
            vc = min(r + 1, 64)
            self.assertTrue(
                ((tk[r, :vc] >= 0) & (tk[r, :vc] < 64)).all().item()
                and (tk[r, vc:] == -1).all().item()
            )
        self.assertEqual(self._run_chain(8, 8, 64, causal=False).shape, (8, 64))
        mb = self._run_chain(16, 192, 128, rev=True, causal=False)
        self.assertTrue(((mb >= 0) & (mb < 192)).all().item())


if __name__ == "__main__":
    unittest.main()
