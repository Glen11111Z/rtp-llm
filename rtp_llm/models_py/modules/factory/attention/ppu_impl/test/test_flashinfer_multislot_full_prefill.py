"""PPU multi-slot FlashInfer selection, resident planning and graph replay."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.models_py.modules.factory.attention import attn_factory, register
from rtp_llm.models_py.modules.factory.attention.ppu_impl.flashinfer_multislot_full_prefill import (
    PpuFlashinferMultiSlotFullPrefillGraphImpl as Backend,
    PpuFlashinferPrefixEagerImpl as Eager,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill_metadata import (
    PpuPagedCaptureModel,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.test.test_fa3_full_prefill_graph import (
    MultiSlotReplayChecks,
    make_config,
    make_inputs,
)
from rtp_llm.ops.compute_ops import LayerKVCache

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
            self.assertIs(prefill[1], Eager)
            self.assertEqual((original, original_decode), (prefill[2:], decode))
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

    def test_eager_prefix_routing(self):
        from rtp_llm.models_py.model_desc import qwen3_ppu_int8_attention as adapter

        cfg = make_config(2048)
        env = dict(
            ENABLE_CUDA_GRAPH="1",
            GENERATION_PREFILL_CAPTURE_CONFIG="64,2048",
            REUSE_CACHE="1",
            ENABLE_REUSE_CACHE_IN_BATCH="0",
            PPU_QWEN3_W8A8_KERNEL_FUSION="all",
        )
        table = torch.arange(1, 67, dtype=torch.int32).reshape(33, 2)
        inputs = make_inputs([16] * 33, table, graph=False, device_mirrors=True)
        prefill, decode = [], []
        register._register_impls(prefill, decode)
        self.assertNotIn(Eager, decode)
        self.assertEqual(Eager.cuda_graph_selection_modes, {CudaGraphSelectionMode.EAGER})
        with patch.dict(os.environ, env), patch.object(
            attn_factory, "PREFILL_MHA_IMPS", prefill
        ):
            self.assertTrue(Eager.support(cfg, inputs))
            inputs.prefix_lengths[0] = 64
            impl = attn_factory.get_fmha_impl(cfg, None, inputs)
            self.assertIs(type(impl), Eager)
            self.assertTrue(adapter.supports_prefill(impl))
            self.assertFalse(impl.support_cuda_graph())
            self.assertFalse(Eager.support(cfg, self.capture))
            for key in ("REUSE_CACHE", "ENABLE_CUDA_GRAPH", SWITCH):
                with patch.dict(os.environ, {key: "0"}):
                    self.assertFalse(Eager.support(cfg, inputs))
            with patch.dict(os.environ, REUSE_CACHE="0", ENABLE_REUSE_CACHE_IN_BATCH="1"):
                self.assertTrue(Eager.support(cfg, inputs))
            inputs.is_target_verify = True
            self.assertFalse(Eager.support(cfg, inputs))
            inputs.is_target_verify = False
            inputs.sequence_lengths = torch.ones(1, dtype=torch.int32)
            self.assertFalse(Eager.support(cfg, inputs))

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
    def test_paged_suffix_matches_full_context(self):
        # The default planner can partition the same long KV differently at
        # T=64 and T=1024. Compare identical post-RoPE queries and physical KV.
        with torch.cuda.stream(torch.cuda.Stream()):
            pages = torch.randn(33, 2, 8, 64, 128, device="cuda", dtype=torch.bfloat16)
            qkv = torch.randn(2048, 4096, device="cuda", dtype=pages.dtype)
            model = PpuPagedCaptureModel(
                SimpleNamespace(prepare_fmha_impl=Backend), "flashinfer", 2048
            )

            def suffix(total, q):
                table = torch.zeros(33, 32, dtype=torch.int32)
                capture = make_inputs([0] * 32 + [q], table)
                impl = model.prepare_fmha_impl(make_config(), capture)
                self.assertGreater(impl._plan_info[12], 0)
                self.assertEqual(impl._plan_info[13:], (1, 1))
                x = qkv[total - q : total]
                impl.forward_from_written_kv(x, pages)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = impl.forward_from_written_kv(x, pages)
                table[0, : total // 64] = torch.arange(1, total // 64 + 1)
                inputs = make_inputs([q] + [0] * 32, table, graph=False)
                inputs.prefix_lengths[0] = total - q
                inputs.context_total_kv_length = total
                impl.prepare_cuda_graph(inputs)
                graph.replay()
                result = out[-64:].clone()
                torch.cuda.synchronize()
                return result

            for total in (1024, 2048):
                expected = suffix(total, total)
                self.assertTrue(torch.equal(expected, suffix(total, 64)))
                # Compare graph output with an eager reader of the same physical KV.
                table = torch.arange(1, 33, dtype=torch.int32).reshape(1, 32)
                inputs = make_inputs([64], table, graph=False, device_mirrors=True)
                inputs.prefix_lengths[0] = total - 64
                inputs.context_total_kv_length = total
                eager = Eager(make_config(2048), inputs)
                cache = LayerKVCache()
                cache.kv_cache_base = pages
                query = qkv[total - 64 : total].view(64, 32, 128)[:, :16]
                actual = eager.fmha_impl.forward(query, cache)
                self.assertTrue(torch.equal(expected, actual))

    @torch.inference_mode()
    def test_paged_history_against_causal_reference(self):
        # Inject the post-RoPE Q and written KV independently of the writer.
        # A ragged implementation reading only this step cannot pass this check.
        with torch.cuda.stream(torch.cuda.Stream()):
            table = torch.zeros(6, 32, dtype=torch.int32)
            capture = make_inputs([0] * 5 + [256], table)
            model = SimpleNamespace(prepare_fmha_impl=Backend)
            impl = PpuPagedCaptureModel(model, "flashinfer", 2048).prepare_fmha_impl(
                make_config(), capture
            )
            qkv = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
            pages = torch.randn(20, 2, 8, 64, 128, device="cuda", dtype=qkv.dtype)
            impl.forward_from_written_kv(qkv, pages)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = impl.forward_from_written_kv(qkv, pages)
            for base, prefix in [(1, 64), (8, 64), (8, 128), (1, 0)]:
                # The second request consumes the first request's shared page.
                table.zero_()
                history = prefix // 64
                for row in range(2):
                    table[row, : history + 1] = torch.arange(base, base + history + 1)
                    table[row, history + 1] = base + 4 + row
                x = make_inputs([80, 31, 0, 0, 0, 145], table, graph=False)
                x.prefix_lengths[:2] = torch.tensor([prefix, prefix + 64])
                x.context_total_kv_length = 256 + 2 * prefix + 64
                impl.prepare_cuda_graph(x)
                graph.replay()
                for row, (start, length, p) in enumerate(
                    [(0, 80, prefix), (80, 31, prefix + 64)]
                ):
                    q = qkv.view(-1, 32, 128)[start : start + length, :16]
                    kv = pages[table[row, : history + 2].long()]
                    kv = kv.permute(1, 2, 0, 3, 4).reshape(2, 8, -1, 128)
                    k, v = kv[:, :, : p + length].float().repeat_interleave(2, dim=1)
                    scores = q.transpose(0, 1).float() @ k.transpose(1, 2)
                    masked = torch.ones_like(scores, dtype=torch.bool).triu(p + 1)
                    scores.masked_fill_(masked, -torch.inf)
                    ref = ((scores / 128**0.5).softmax(-1) @ v).transpose(0, 1)
                    torch.testing.assert_close(
                        out[start : start + length].float(), ref, atol=0.02, rtol=0.02
                    )
                torch.cuda.synchronize()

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
