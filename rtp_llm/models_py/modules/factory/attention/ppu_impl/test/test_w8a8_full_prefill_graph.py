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
    PpuPagedCaptureModel,
    _FusedPageIndices,
    _prefix_capture_limit,
    _validate_metadata,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.test.test_fa3_full_prefill_graph import (
    make_config,
    make_inputs,
)
from rtp_llm.ops.compute_ops import LayerKVCache


class FusedPageIndicesTest(unittest.TestCase):

    def test_capture_context_is_scoped_and_backend_specific(self):
        config = make_config()

        def prepare():
            return SimpleNamespace(
                ppu_prefix_backend="flashinfer",
                config=config,
                prefix_limit=_prefix_capture_limit.get(),
            )

        model = SimpleNamespace(prepare_fmha_impl=prepare)
        fi = PpuPagedCaptureModel(model, "flashinfer", 2048)
        self.assertEqual(fi.prepare_fmha_impl().prefix_limit, 2048)
        self.assertEqual(fi.kernel_page_size, 64)
        config.kernel_tokens_per_block = 16
        with self.assertRaises(RuntimeError):
            fi.prepare_fmha_impl()
        self.assertEqual(_prefix_capture_limit.get(), 0)
        with self.assertRaises(RuntimeError):
            PpuPagedCaptureModel(model, "fa3", 2048).prepare_fmha_impl()
        model.prepare_fmha_impl = lambda: {"a": prepare(), "b": prepare()}
        with self.assertRaises(RuntimeError):
            fi.prepare_fmha_impl()
        self.assertEqual(_prefix_capture_limit.get(), 0)

    def test_page_alignment_and_width(self):
        config = make_config()
        config.tokens_per_block = config.kernel_tokens_per_block = 16
        inputs = make_inputs([32, 16, 16], torch.zeros(3, 128, dtype=torch.int32))
        inputs.prefix_lengths[:2] = torch.tensor([16, 48])
        self.assertEqual(
            _validate_metadata(config, inputs, prefix_context_limit=2048)[1], 64
        )
        for p in (15, 17, 2032):
            inputs.prefix_lengths[0] = p
            with self.assertRaises(ValueError):
                _validate_metadata(config, inputs, prefix_context_limit=2048)
        inputs.prefix_lengths[0] = 16
        inputs.kv_cache_kernel_block_id = torch.zeros(3, 127, dtype=torch.int32)
        with self.assertRaises(ValueError):
            _validate_metadata(config, inputs, prefix_context_limit=2048)
        config.tokens_per_block = config.kernel_tokens_per_block = 64
        with self.assertRaises(ValueError):
            _validate_metadata(config, inputs, prefix_context_limit=2048)

    def test_page_geometry_is_derived_from_cache_layout(self):
        config = make_config()
        for page in (32, 48, 128):
            with self.subTest(page=page):
                block = 2 * page
                config.tokens_per_block = block
                config.kernel_tokens_per_block = page
                table = torch.zeros(2, (2048 + page - 1) // page, dtype=torch.int32)
                inputs = make_inputs([17, 47], table)
                inputs.prefix_lengths[0] = block
                _validate_metadata(config, inputs, prefix_context_limit=2048)
                # A kernel page is not a reusable physical block.
                inputs.prefix_lengths[0] = page
                with self.assertRaises(ValueError):
                    _validate_metadata(config, inputs, prefix_context_limit=2048)
        for block, page in ((64, 0), (0, 16), (16, 32), (64, 48)):
            with self.subTest(block=block, page=page):
                config.tokens_per_block = block
                config.kernel_tokens_per_block = page
                with self.assertRaises(ValueError):
                    _validate_metadata(config, make_inputs([0, 64], table))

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

    def test_unified_paged_replay(self):
        self.check_unified_replay(
            64,
            [
                (0, 0, [48] * 5),
                (64, 64, [16] * 5),
                (64, 64, [16] * 5),  # same schedule, different pages
                (128, 64, [16] * 5),  # same Q, different KV lengths
                (0, 64, [1, 63, 64, 65]),
                (1984, 0, [64]),
                (0, 0, [320]),
                (0, 0, [1]),
            ],
        )

    def test_page16_unified_paged_replay(self):
        self.check_unified_replay(
            16,
            [
                (0, 0, [48] * 5),
                (0, 48, [1, 15, 16, 17]),
                (16, 32, [16] * 5),
                (16, 32, [16] * 5),  # same lengths, new page IDs
                (32, 48, [1, 15, 16, 17]),
                (2032, 0, [16]),
                (0, 0, [320]),
                (0, 0, [1]),
            ],
        )

    def test_other_page_sizes(self):
        for page in (17, 32, 48, 128):
            last = (2047 // page) * page
            self.check_unified_replay(
                page,
                [
                    (0, page, [1, 15, 16, 17]),
                    (page, page, [16] * 5),
                    (page, page, [16] * 5),
                    (last, 0, [2048 - last]),
                ],
            )

    def test_multiple_pages_per_block(self):
        for block, page in ((32, 16), (128, 64)):
            self.check_unified_replay(
                page,
                [(block, block, [1, 15, 16, 17]), (block, 0, [45] * 5)],
                block=block,
            )

    def test_page16_full_batch(self):
        # Keep the same 48-token prefix and vary its owner across replays.
        self.check_unified_replay(
            16,
            [(history, 48 - history, [45] * 20) for history in (0, 16, 32, 48)],
            requests=20,
            tokens=960,
        )

    def check_unified_replay(self, page, layouts, requests=9, tokens=320, block=None):
        for name, backend in (
            ("fa3", PpuFA3PagedFullPrefillGraphImpl),
            ("flashinfer", PpuFlashinferMultiSlotFullPrefillGraphImpl),
        ):
            with self.subTest(backend=name, page=page, block=block):
                os.environ["PPU_USE_FA3_FULL_PREFILL_GRAPH"] = str(int(name == "fa3"))
                os.environ["PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH"] = str(
                    int(name == "flashinfer")
                )
                model = SimpleNamespace(prepare_fmha_impl=backend)
                self.check_layouts(
                    PpuPagedCaptureModel(model, name, 2048).prepare_fmha_impl,
                    requests + 1,
                    tokens,
                    requests * ((2048 + page - 1) // page) + (tokens + page - 1) // page,
                    layouts,
                    page=page,
                    block=block,
                )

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

    def test_page16_without_reuse(self):
        # Short FA3 profiles keep their Q bound even across several KV pages.
        model = SimpleNamespace(prepare_fmha_impl=PpuFA3PagedFullPrefillGraphImpl)
        for name, make in (
            ("fa3", PpuFa3CaptureModel(model, 64).prepare_fmha_impl),
            ("flashinfer", PpuFlashinferMultiSlotFullPrefillGraphImpl),
        ):
            with self.subTest(backend=name):
                os.environ["PPU_USE_FA3_FULL_PREFILL_GRAPH"] = str(int(name == "fa3"))
                os.environ["PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH"] = str(
                    int(name == "flashinfer")
                )
                self.check_layouts(
                    make, 4, 128, 11, [(0, 0, [48, 48]), (0, 0, [64, 64])], page=16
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

    def check_layouts(self, make, slots, tokens, capacity, layouts, page=64, block=None):
        config = make_config()
        config.tokens_per_block = page if block is None else block
        config.kernel_tokens_per_block = page
        width = (2048 + page - 1) // page
        table = torch.zeros(slots, width, dtype=torch.int32)
        impl = make(config, make_inputs([0] * (slots - 1) + [tokens], table))
        self.assertTrue(adapter.supports_prefill(impl))
        state = impl._w8a8_pages
        self.assertEqual(state.indices.numel(), capacity)
        args = dict(device="cuda", dtype=torch.bfloat16)
        norm = FusedQKRMSNorm(torch.randn(128, **args), torch.randn(128, **args), 16, 8)
        src = torch.randn(tokens, 4096, **args)
        work = torch.empty_like(src)
        # Page zero belongs to scratch. Real slots use arbitrary nonzero pages.
        # Reserve only the pages touched by the data. The graph table still
        # spans the entire configured context for every slot.
        def page_counts(history, shared, tails):
            return [(history + shared + t + page - 1) // page for t in tails]

        used = max(sum(page_counts(*layout)) for layout in layouts)
        pages = torch.empty(1 + used, 2, 8, page, 128, **args)
        cache = LayerKVCache()
        cache.kv_cache_base = pages.flatten(1) if page == 16 else pages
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
            counts = page_counts(history, shared, tails)
            ids = torch.randperm(used) + 1
            for row, row_ids in enumerate(ids[: sum(counts)].split(counts)):
                table[row, : len(row_ids)] = row_ids
            count = (history + shared) // page
            table[1:n, :count] = table[0, :count].clone()
            inputs = make_inputs(
                q + [0] * (slots - n - 1) + [tokens - real], table, graph=False
            )
            inputs.prefix_lengths[:n] = torch.tensor(prefix, dtype=torch.int32)
            inputs.context_total_kv_length = tokens + sum(prefix)
            impl.prepare_cuda_graph(inputs)
            self.assertEqual(state.indices.numel(), capacity)
            src.normal_()
            # Distinct historical pages expose stale page mappings on plan hits.
            initial = torch.randn_like(pages)
            pages.copy_(initial)
            expected = impl.forward(norm(src.clone()), cache).clone()
            expected_kv = pages[1:].clone()
            for _ in range(2):
                pages.copy_(initial)
                src[real:].normal_()
                graph.replay()
                self.assertTrue(torch.equal(output[:real], expected[:real]))
                self.assertTrue(torch.equal(pages[1:], expected_kv))
            # Both paths above share the paged attention reader. Verify it
            # independently against dense causal attention after the last replay.
            if getattr(impl, "prefix_limit", 0):
                self.check_dense(work, pages, table, q, prefix, output)
            torch.cuda.synchronize()

    def check_dense(self, work, pages, table, lengths, prefixes, output):
        page = pages.size(3)
        start = 0
        for row, (length, prefix) in enumerate(zip(lengths, prefixes)):
            end = start + length
            q = work[start:end].view(length, 32, 128)[:, :16].float()
            total = prefix + length
            ids = table[row, : (total + page - 1) // page].long()
            kv = pages[ids].permute(1, 2, 0, 3, 4).reshape(2, 8, -1, 128)
            k, v = kv[:, :, :total].float().repeat_interleave(2, dim=1)
            scores = q.transpose(0, 1) @ k.transpose(1, 2)
            mask = torch.ones_like(scores, dtype=torch.bool).triu(prefix + 1)
            scores.masked_fill_(mask, -torch.inf)
            ref = ((scores / 128**0.5).softmax(-1) @ v).transpose(0, 1)
            torch.testing.assert_close(
                output[start:end].float(), ref, atol=0.02, rtol=0.02
            )
            start = end


if __name__ == "__main__":
    unittest.main()
