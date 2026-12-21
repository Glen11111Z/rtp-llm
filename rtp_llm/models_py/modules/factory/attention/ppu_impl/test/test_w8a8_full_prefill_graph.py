"""PPU Qwen3 W8A8 graph parity against the original per-backend attention."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.model_desc import qwen3_ppu_int8_attention as adapter
from rtp_llm.models_py.modules.base.cuda.norm import FusedQKRMSNorm
from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill import (
    PpuFA3PagedFullPrefillGraphImpl,
    PpuFa3CaptureModel,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.flashinfer_multislot_full_prefill import (
    PpuFlashinferMultiSlotFullPrefillGraphImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill import (
    PpuFlashinferFullPrefillGraphImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill_metadata import (
    _FusedPageIndices,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.test.test_fa3_full_prefill_graph import (
    make_config,
    make_inputs,
)
from rtp_llm.ops.compute_ops import LayerKVCache


class FusedPageIndicesTest(unittest.TestCase):
    def test_independent_extent_and_pointer_guard(self):
        def buf(n):
            return torch.arange(n, dtype=torch.int32)

        params = SimpleNamespace(
            page_indice_d=buf(293),
            positions_d=buf(320),
            batch_indice_d=buf(320),
            decode_page_indptr_d=buf(11),
        )
        state = _FusedPageIndices(params, 10, 320, 64, 2048)
        state.active = True
        for n in (5, 16, 21, 293, 5):
            params.page_indice_d.resize_(n).fill_(n)
            state.check_replay(params)
            self.assertEqual(state.indices.numel(), 293)
            self.assertTrue((state.indices[:n] == n).all())
        for key in vars(params):
            with self.subTest(key=key), patch.object(
                params, key, getattr(params, key).clone()
            ):
                with self.assertRaises(RuntimeError):
                    state.check_replay(params)


class W8a8GraphTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261221)
        self.enterContext(torch.inference_mode())
        self.enterContext(torch.cuda.stream(torch.cuda.Stream()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "PPU_USE_FA3_PREFILL": "1",
                    "PPU_USE_FA3_FULL_PREFILL_GRAPH": "0",
                    "PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH": "0",
                    "PPU_FA3_FULL_PREFILL_GRAPH_PROFILES": "",
                },
            )
        )
        os.environ.pop("PPU_FLASHINFER_FULL_PREFILL_MODE", None)

    def test_fa3_shared_prefix(self):
        os.environ["PPU_USE_FA3_FULL_PREFILL_GRAPH"] = "1"
        model = SimpleNamespace(prepare_fmha_impl=PpuFA3PagedFullPrefillGraphImpl)
        self.check_layouts(
            PpuFa3CaptureModel(model, 320, 2048).prepare_fmha_impl,
            10,
            320,
            293,
            [
                (64, 64, [48] * 5),
                (128, 64, [48] * 5),
                (0, 64, [48] * 5),
                (1984, 0, [64]),
                (64, 64, [48] * 5),
            ],
        )

    def test_fa3_short_profile(self):
        os.environ["PPU_USE_FA3_FULL_PREFILL_GRAPH"] = "1"
        model = SimpleNamespace(prepare_fmha_impl=PpuFA3PagedFullPrefillGraphImpl)
        self.check_layouts(
            PpuFa3CaptureModel(model, 64, 2048).prepare_fmha_impl,
            4,
            128,
            98,
            [(64, 0, [1, 63, 64]), (960, 0, [64, 64])],
        )

    def test_flashinfer_plan_hit_and_page_rounding(self):
        os.environ["PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH"] = "1"
        self.check_layouts(
            PpuFlashinferMultiSlotFullPrefillGraphImpl,
            5,
            256,
            8,
            [(0, 0, [63, 64, 65]), (0, 0, [63, 64, 65]), (0, 0, [1] * 4)],
        )

    def test_flashinfer_single_request(self):
        self.check_layouts(
            PpuFlashinferFullPrefillGraphImpl,
            2,
            192,
            4,
            [(0, 0, [65]), (0, 0, [192]), (0, 0, [1])],
        )

    def check_layouts(self, make, slots, tokens, capacity, layouts):
        table = torch.zeros(slots, 32, dtype=torch.int32)
        impl = make(make_config(), make_inputs([0] * (slots - 1) + [tokens], table))
        self.assertTrue(adapter.supports_prefill(impl))
        state = impl._w8a8_pages
        self.assertEqual(state.indices.numel(), capacity)
        args = dict(device="cuda", dtype=torch.bfloat16)
        norm = FusedQKRMSNorm(torch.randn(128, **args), torch.randn(128, **args), 16, 8)
        src = torch.randn(tokens, 4096, **args)
        work = torch.empty_like(src)
        # Page zero belongs to scratch. Real slots use arbitrary nonzero pages.
        pages = torch.empty(1 + (slots - 1) * 32, 2, 8, 64, 128, **args)
        cache = LayerKVCache()
        cache.kv_cache_base = pages
        fused = adapter.try_qwen3_prefill_qk_rope
        pages.zero_()
        work.copy_(src)
        with patch.object(impl.cache_writer, "forward"):
            self.assertIsNone(fused(impl, work, norm, cache))
        self.assertTrue(torch.equal(src, work))
        self.assertFalse(state.active)
        for _ in range(2):
            self.assertIsNotNone(fused(impl, work.copy_(src), norm, cache))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fused(impl, work.copy_(src), norm, cache)
        self.assertIsNotNone(output)
        self.assertTrue(state.active)

        for history, shared, tails in layouts:
            n = len(tails)
            q = [shared + tails[0], *tails[1:]]
            prefix = [history] + [history + shared] * (n - 1)
            real = sum(q)
            table.zero_()
            table[:-1] = (torch.randperm(pages.size(0) - 1) + 1).view(-1, 32)
            count = (history + shared) // 64
            table[1:n, :count] = table[0, :count].clone()
            inputs = make_inputs(
                q + [0] * (slots - n - 1) + [tokens - real], table, graph=False
            )
            inputs.prefix_lengths[:n] = torch.tensor(prefix, dtype=torch.int32)
            inputs.context_total_kv_length = tokens + sum(prefix)
            impl.prepare_cuda_graph(inputs)
            self.assertEqual(state.indices.numel(), capacity)
            src.normal_()
            pages.fill_(0.125)
            expected = impl.forward(norm(src.clone()), cache).clone()
            expected_kv = pages[1:].clone()
            for _ in range(2):
                pages.fill_(0.125)
                src[real:].normal_()
                graph.replay()
                self.assertTrue(torch.equal(output[:real], expected[:real]))
                self.assertTrue(torch.equal(pages[1:], expected_kv))
            torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
