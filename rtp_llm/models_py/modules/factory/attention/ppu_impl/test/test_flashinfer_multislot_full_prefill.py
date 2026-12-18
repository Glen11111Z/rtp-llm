"""PPU multi-slot FlashInfer selection, resident planning and graph replay."""

import os
import unittest
from unittest.mock import Mock, patch

import torch

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.models_py.modules.factory.attention import attn_factory, register
from rtp_llm.models_py.modules.factory.attention.ppu_impl.flashinfer_multislot_full_prefill import (
    PpuFlashinferMultiSlotFullPrefillGraphImpl as Backend,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.test.test_fa3_full_prefill_graph import (
    MultiSlotReplayChecks,
    make_config,
    make_inputs,
)

SWITCH = "PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH"
LEGACY_MODE = "PPU_FLASHINFER_FULL_PREFILL_MODE"
ENV = {
    SWITCH: "1",
    "PPU_USE_FA3_FULL_PREFILL_GRAPH": "0",
    "PPU_FA3_FULL_PREFILL_GRAPH_PROFILES": "",
}


class FlashinferGraphTest(MultiSlotReplayChecks, unittest.TestCase):
    backend = Backend

    def setUp(self):
        self.enterContext(patch.dict(os.environ, ENV))
        os.environ.pop(LEGACY_MODE, None)
        torch.manual_seed(20261218)
        self.table = torch.zeros(6, 4, dtype=torch.int32)
        self.capture = make_inputs([0] * 5 + [256], self.table)

    def test_factory(self):
        prefill, decode = [], []
        register._register_impls(prefill, decode)
        self.assertIs(prefill[0], Backend)
        self.assertNotIn(Backend, decode)
        for mode in CudaGraphSelectionMode:
            self.assertEqual(
                attn_factory._implementation_allows_cuda_graph_selection_mode(
                    Backend, mode
                ),
                mode == CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
            )
        with patch.object(attn_factory, "PREFILL_MHA_IMPS", prefill):
            with patch.object(Backend, "__init__", return_value=None):
                self.assertIsInstance(
                    attn_factory.get_fmha_impl(
                        make_config(),
                        None,
                        self.capture,
                        is_cuda_graph=True,
                        cuda_graph_selection_mode=CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
                    ),
                    Backend,
                )
        with patch.dict(os.environ, {SWITCH: "0"}):
            original, original_decode = [], []
            register._register_impls(original, original_decode)
            self.assertEqual((original, original_decode), (prefill[1:], decode))
            self.assertFalse(Backend.support(make_config(), self.capture))
        for key, value in (
            (SWITCH, "ragged"),
            (LEGACY_MODE, "off"),
            (LEGACY_MODE, "direct"),
            ("PPU_USE_FA3_FULL_PREFILL_GRAPH", "1"),
            ("PPU_FA3_FULL_PREFILL_GRAPH_PROFILES", "256:5:64"),
        ):
            with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                register._register_impls([], [])

    def test_switch_and_legacy_mode_agree_on_capture(self):
        os.environ["PPU_FA3_FULL_PREFILL_GRAPH_PROFILES"] = "off"
        for switch, legacy, enabled in (
            (None, None, False),
            ("1", None, True),
            ("0", None, False),
            (None, "ragged", True),
            (None, "off", False),
            ("1", "ragged", True),
            ("0", "off", False),
        ):
            with self.subTest(switch=switch, legacy=legacy):
                for key, value in ((SWITCH, switch), (LEGACY_MODE, legacy)):
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                prefill, decode = [], []
                register._register_impls(prefill, decode)
                self.assertEqual(Backend in prefill, enabled)
                self.assertEqual(Backend.support(make_config(), self.capture), enabled)
                self.assertNotIn(Backend, decode)

    def test_profiles_require_fa3_and_conflicts_fail_before_registration(self):
        for switch, legacy, fa3, profiles in (
            ("0", "ragged", "0", ""),
            ("0", "off", "0", "256:5:64"),
            ("1", "ragged", "1", "off"),
            ("1", "ragged", "0", "auto"),
        ):
            with self.subTest(switch=switch, legacy=legacy, fa3=fa3, profiles=profiles):
                os.environ.update(
                    {
                        SWITCH: switch,
                        LEGACY_MODE: legacy,
                        "PPU_USE_FA3_FULL_PREFILL_GRAPH": fa3,
                        "PPU_FA3_FULL_PREFILL_GRAPH_PROFILES": profiles,
                    }
                )
                prefill, decode = [], []
                with self.assertRaises(ValueError):
                    register._register_impls(prefill, decode)
                self.assertFalse(prefill or decode)

    def test_plan_hit_still_refreshes_pages(self):
        impl = object.__new__(Backend)
        impl.config = make_config()
        impl.slots, impl.token_capacity, impl.table_shape = 6, 256, (6, 4)
        impl.params = Mock()
        impl.empty_sequence_lengths = torch.empty(0, dtype=torch.int32)
        impl.indptr_host = torch.empty(7, dtype=torch.int32)
        impl.wrapper = Mock(_plan_info=[1, 2, 3])
        impl._resident_lengths = impl._plan_info = None
        a, b = [48] * 5 + [16], [48, 47, 49, 48, 48, 16]
        for step, layout in enumerate([a, a, b, a]):
            inputs = make_inputs(layout, self.table + step, graph=False)
            impl.prepare_cuda_graph(inputs)
            self.assertEqual(impl.wrapper.plan.call_count, [1, 1, 2, 3][step])
            self.assertEqual(impl.params.fill_params.call_count, step + 1)
            args = impl.params.fill_params.call_args.args
            self.assertIs(args[3], inputs.kv_cache_kernel_block_id)
            self.assertTrue(args[-1])
            torch.testing.assert_close(impl.indptr_host, inputs.cu_seqlens)
        for lengths, table in (
            ([1, 255], self.table[:2]),
            ([48] * 5 + [15], self.table),
            (a, torch.zeros(6, 5, dtype=torch.int32)),
        ):
            with self.assertRaises(ValueError):
                impl.prepare_cuda_graph(make_inputs(lengths, table))
        inputs.prefix_lengths[0] = 1
        with self.assertRaises(ValueError):
            impl.prepare_cuda_graph(inputs)
        impl.wrapper._plan_info[0] += 1
        with self.assertRaisesRegex(RuntimeError, "launch parameters"):
            impl.prepare_cuda_graph(make_inputs(b, self.table))
        self.assertIsNone(impl._resident_lengths)

    def pointers(self, impl):
        return [
            t.data_ptr()
            for t in (
                impl.qo_indptr,
                impl.kv_indptr,
                impl.workspace,
                impl.wrapper._int_workspace_buffer,
                impl.output,
                impl.params.positions_d,
                impl.params.batch_indice_d,
                impl.params.page_indice_d,
                impl.params.decode_page_indptr_d,
            )
        ]

    @torch.inference_mode()
    def test_real_graph(self):
        self.replay_layouts(5, 128, [(1, 63, 64), (128,), (32,) * 4, (1,)])
        self.replay_layouts(
            6,
            256,
            [
                (48,) * 5,
                (47, 49, 48, 46, 50),
                (63, 64, 65),
                (1, 1, 1, 1, 1),
                (127, 129),
                (48,) * 5,
                (48,) * 5,
            ],
        )
        self.replay_layouts(33, 1536, [(48,) * 32, (65,), (48,) * 32])


if __name__ == "__main__":
    unittest.main()
