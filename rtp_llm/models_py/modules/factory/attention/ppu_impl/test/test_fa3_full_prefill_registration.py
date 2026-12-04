"""Exercise the PPU registration hook and factory backend selection."""

import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

from rtp_llm.config.cuda_graph import (
    CudaGraphSelectionMode,
    GenerationPrefillCudaGraphUnsupportedBackend,
)
from rtp_llm.models_py.modules.factory.attention import attn_factory, register
from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill import (
    PpuFA3PagedFullPrefillGraphImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
    FA3DecodeImpl,
    FA3PrefillPagedImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill import (
    PpuFlashinferFullPrefillGraphImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.test.test_fa3_full_prefill_graph import (
    ENV,
    make_config,
    make_inputs,
)
from rtp_llm.ops.compute_ops import PyPrefillCudaGaphCopyParams


class Fa3FullPrefillRegistrationTest(unittest.TestCase):
    def test_registration_prepends_generation_backend_and_keeps_decode(self):
        prefill, decode = [], []
        register._register_impls(prefill_mha_imps=prefill, decode_mha_imps=decode)
        self.assertEqual(
            prefill, [PpuFA3PagedFullPrefillGraphImpl, FA3PrefillPagedImpl]
        )
        self.assertEqual(decode, [FA3DecodeImpl])


class Fa3FullPrefillRoutingTest(unittest.TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        env = {**ENV, "PPU_USE_FA3_DECODE": "1", "PPU_USE_FA3_VERIFY": "1"}
        patches.enter_context(patch.dict(os.environ, env))
        prefill, decode = [PpuFlashinferFullPrefillGraphImpl], []
        register._register_impls(prefill_mha_imps=prefill, decode_mha_imps=decode)
        patches.enter_context(patch.object(attn_factory, "PREFILL_MHA_IMPS", prefill))
        patches.enter_context(patch.object(attn_factory, "DECODE_MHA_IMPS", decode))
        self.graph_init = patches.enter_context(
            patch.object(PpuFA3PagedFullPrefillGraphImpl, "__init__", return_value=None)
        )
        for impl in (
            FA3DecodeImpl,
            FA3PrefillPagedImpl,
            PpuFlashinferFullPrefillGraphImpl,
        ):
            patches.enter_context(patch.object(impl, "__init__", return_value=None))

    def _capture_inputs(self, real_requests):
        lengths = [0] * real_requests + [128]
        table = torch.zeros(len(lengths), 2, dtype=torch.int32)
        inputs = make_inputs(lengths, table)
        # The legacy FA3 support predicate only checks that this mirror exists.
        inputs.kv_cache_kernel_block_id_device = table
        inputs.prefill_cuda_graph_copy_params = PyPrefillCudaGaphCopyParams()
        return inputs

    def _select(
        self,
        inputs,
        mode=CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
        *,
        config=None
    ):
        return attn_factory.get_fmha_impl(
            make_config(128) if config is None else config,
            None,
            inputs,
            is_cuda_graph=mode != CudaGraphSelectionMode.EAGER,
            cuda_graph_selection_mode=mode,
        )

    def test_opt_in_selects_fa3_for_four_requests_plus_scratch(self):
        self.assertIsInstance(
            self._select(self._capture_inputs(4)), PpuFA3PagedFullPrefillGraphImpl
        )

    def test_four_request_graph_rejects_sliding_window(self):
        config = make_config(128)
        config.sliding_window = 64
        with self.assertRaises(GenerationPrefillCudaGraphUnsupportedBackend):
            self._select(self._capture_inputs(4), config=config)
        self.graph_init.assert_not_called()

    def test_four_request_graph_rejects_headwise_mask(self):
        for headwise in (
            {},
            {
                "sink_token_num": 4,
                "swa_token_num": 64,
                "seqlen_threshold": 64,
                "0": [0] * 16,
            },
        ):
            with self.subTest(headwise=headwise):
                inputs = self._capture_inputs(4)
                inputs.headwise_config = headwise
                with self.assertRaises(GenerationPrefillCudaGraphUnsupportedBackend):
                    self._select(inputs)
        self.graph_init.assert_not_called()

    def test_default_and_explicit_disable_keep_fa2_single_request_fallback(self):
        with patch.dict(os.environ):
            del os.environ["PPU_USE_FA3_FULL_PREFILL_GRAPH"]
            self.assertIsInstance(
                self._select(self._capture_inputs(1)), PpuFlashinferFullPrefillGraphImpl
            )
        with patch.dict(os.environ, {"PPU_USE_FA3_FULL_PREFILL_GRAPH": "0"}):
            self.assertIsInstance(
                self._select(self._capture_inputs(1)), PpuFlashinferFullPrefillGraphImpl
            )
            with self.assertRaises(GenerationPrefillCudaGraphUnsupportedBackend):
                self._select(self._capture_inputs(4))
        self.graph_init.assert_not_called()

    def test_disabling_fa3_prefill_disables_generation_backend(self):
        with patch.dict(os.environ, {"PPU_USE_FA3_PREFILL": "0"}):
            self.assertIsInstance(
                self._select(self._capture_inputs(1)), PpuFlashinferFullPrefillGraphImpl
            )
        self.graph_init.assert_not_called()

    def test_eager_and_draft_prefill_keep_regular_fa3(self):
        for mode in (CudaGraphSelectionMode.EAGER, CudaGraphSelectionMode.DECODE_GRAPH):
            with self.subTest(mode=mode):
                self.assertIsInstance(
                    self._select(self._capture_inputs(4), mode), FA3PrefillPagedImpl
                )
        self.graph_init.assert_not_called()

    def test_target_verify_keeps_regular_fa3(self):
        inputs = self._capture_inputs(4)
        inputs.is_target_verify = True
        self.assertIsInstance(
            self._select(inputs, CudaGraphSelectionMode.DECODE_GRAPH),
            FA3PrefillPagedImpl,
        )
        self.graph_init.assert_not_called()

    def test_decode_graph_keeps_fa3_decode(self):
        inputs = self._capture_inputs(4)
        inputs.is_prefill = False
        self.assertIsInstance(
            self._select(inputs, CudaGraphSelectionMode.DECODE_GRAPH), FA3DecodeImpl
        )
        self.graph_init.assert_not_called()

    def test_generation_backend_constructor_failure_propagates(self):
        self.graph_init.side_effect = RuntimeError("injected FA3 constructor failure")
        with self.assertRaisesRegex(RuntimeError, "injected FA3 constructor failure"):
            self._select(self._capture_inputs(1))


if __name__ == "__main__":
    unittest.main()
