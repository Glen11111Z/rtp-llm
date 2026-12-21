"""Fixed-slot PPU FA3 graph metadata and real prefill/decode replay tests."""

import itertools
import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.factory.attention.ppu_impl import fa3_full_prefill
from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill import (
    PpuFA3PagedFullPrefillGraphImpl,
)
from rtp_llm.ops import AttentionConfigs, KvCacheDataType, RopeStyle
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyPrefillCudaGaphCopyParams,
    get_typemeta,
)

HEADS, KV_HEADS, DIM, PAGE = 16, 8, 128, 64
MODEL_MAX_SEQ_LEN = 2050
ENV = {"PPU_USE_FA3_FULL_PREFILL_GRAPH": "1", "PPU_USE_FA3_PREFILL": "1"}


def make_config(max_seq_len=MODEL_MAX_SEQ_LEN):
    config = AttentionConfigs()
    config.head_num, config.kv_head_num, config.size_per_head = HEADS, KV_HEADS, DIM
    config.tokens_per_block = config.kernel_tokens_per_block = PAGE
    config.dtype = torch.bfloat16
    config.kv_cache_dtype = KvCacheDataType.BASE
    config.need_rope_kv_cache = config.is_causal = True
    config.max_seq_len = max_seq_len
    config.rope_config.style = RopeStyle.Base
    config.rope_config.dim = DIM
    config.rope_config.base = 10000
    config.rope_config.max_pos = max_seq_len
    return config


def make_inputs(lengths, table, *, graph=True, device_mirrors=False):
    inputs = PyAttentionInputs()
    inputs.is_prefill = True
    inputs.is_cuda_graph = graph
    inputs.input_lengths = torch.tensor(lengths, dtype=torch.int32)
    inputs.prefix_lengths = torch.zeros_like(inputs.input_lengths)
    inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
    inputs.cu_seqlens = torch.tensor(
        [0, *itertools.accumulate(lengths)], dtype=torch.int32
    )
    inputs.kv_cache_kernel_block_id = table.clone()
    inputs.context_total_kv_length = sum(lengths)
    if device_mirrors:
        for field in (
            "input_lengths",
            "prefix_lengths",
            "cu_seqlens",
            "kv_cache_kernel_block_id",
        ):
            setattr(inputs, field, getattr(inputs, field).pin_memory())
        inputs.cu_seqlens_device = inputs.cu_seqlens.cuda()
        inputs.cu_kv_seqlens_device = inputs.cu_seqlens.cuda()
        inputs.kv_cache_kernel_block_id_device = table.cuda()
        inputs.dtype = get_typemeta(torch.zeros(1, dtype=torch.bfloat16))
    return inputs


class PpuFa3CaptureModelTest(unittest.TestCase):
    def test_prefix_is_instance_scoped(self):
        limit = fa3_full_prefill._prefix_capture_limit

        def build():
            self.assertEqual(limit.get(), 2048)
            return SimpleNamespace(supports_ppu_fa3_profiles=True, prefix_limit=2048)

        adapter = fa3_full_prefill.PpuFa3CaptureModel(
            SimpleNamespace(prepare_fmha_impl=build), prefix_limit=2048
        )
        self.assertEqual(adapter.prepare_fmha_impl().prefix_limit, 2048)
        self.assertEqual(limit.get(), 0)
        adapter._model.prepare_fmha_impl = Mock(side_effect=ValueError("failed"))
        with self.assertRaises(ValueError):
            adapter.prepare_fmha_impl()
        self.assertEqual(limit.get(), 0)

    def test_prefix_metadata_requires_explicit_limit(self):
        config = make_config()
        inputs = make_inputs([96, 32, 0], torch.zeros((3, 32), dtype=torch.int32))
        inputs.prefix_lengths = torch.tensor([64, 128, 0], dtype=torch.int32)
        check = fa3_full_prefill._validate_metadata
        with self.assertRaises(ValueError):
            check(config, inputs)
        self.assertEqual(check(config, inputs, prefix_context_limit=160)[1], 128)
        for invalid in ([64, 192, 0], [64, 128, 64], [-64, 128, 0], [1, 128, 0]):
            inputs.prefix_lengths = torch.tensor(invalid, dtype=torch.int32)
            with self.assertRaises(ValueError):
                check(config, inputs, prefix_context_limit=160)

    def test_original_capture_only_observes(self):
        model = Mock()
        backend = Mock(supports_ppu_fa3_profiles=True)
        model.prepare_fmha_impl.return_value = backend
        original = fa3_full_prefill.PpuFa3CaptureModel(model)
        self.assertIsNone(original.supported)
        self.assertIs(original.forward, model.forward)
        self.assertIs(original.prepare_fmha_impl(1, is_cuda_graph=True), backend)
        model.prepare_fmha_impl.assert_called_once_with(1, is_cuda_graph=True)
        self.assertTrue(original.supported)
        backend.configure_ppu_fa3_profile.assert_not_called()

    def test_incompatible_bucket_disables_profiles_permanently(self):
        model = Mock()
        good = Mock(supports_ppu_fa3_profiles=True)
        for bad in (object(), {}, {"a": good, "b": object()}):
            original = fa3_full_prefill.PpuFa3CaptureModel(model)
            model.prepare_fmha_impl.side_effect = [bad, good]
            self.assertIs(original.prepare_fmha_impl(), bad)
            self.assertIs(original.prepare_fmha_impl(), good)
            self.assertFalse(original.supported)
        good.configure_ppu_fa3_profile.assert_not_called()

    def test_profiles_remain_independent(self):
        model = Mock()
        short = fa3_full_prefill.PpuFa3CaptureModel(model, 48)
        long = fa3_full_prefill.PpuFa3CaptureModel(model, 64)
        a, b, c = (Mock(supports_ppu_fa3_profiles=True) for _ in range(3))
        tagged = {"a": a, "b": b}
        model.prepare_fmha_impl.side_effect = [tagged, c, {"a": a, "b": object()}]
        self.assertIs(short.prepare_fmha_impl(), tagged)
        self.assertIs(long.prepare_fmha_impl(), c)
        with self.assertRaises(RuntimeError):
            short.prepare_fmha_impl()
        a.configure_ppu_fa3_profile.assert_called_once_with(48)
        b.configure_ppu_fa3_profile.assert_called_once_with(48)
        c.configure_ppu_fa3_profile.assert_called_once_with(64)


class Fa3GraphEligibilityTest(unittest.TestCase):
    """Only availability boundaries are patched. All metadata stays on real CPU tensors."""

    def setUp(self):
        for context in (
            patch.dict(os.environ, ENV),
            patch.object(
                fa3_full_prefill,
                "get_device_type",
                return_value=fa3_full_prefill.DeviceType.Ppu,
            ),
            patch.object(fa3_full_prefill, "_check_fa3_available", return_value=True),
            patch.object(torch.cuda, "is_available", return_value=True),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.config = make_config()
        self.table = torch.zeros((5, 2), dtype=torch.int32)

    def inputs(self):
        return make_inputs([0, 0, 0, 0, 128], self.table)

    def test_capture_selection_requires_opt_in_and_available_ppu(self):
        support = PpuFA3PagedFullPrefillGraphImpl.support
        inputs = self.inputs()
        self.assertTrue(support(self.config, inputs))
        for name in ENV:
            with self.subTest(env=name), patch.dict(os.environ, {name: "0"}):
                self.assertFalse(support(self.config, inputs))
        with patch.dict(os.environ):
            os.environ.pop("PPU_USE_FA3_FULL_PREFILL_GRAPH")
            self.assertFalse(support(self.config, inputs))
        with patch.object(fa3_full_prefill, "_check_fa3_available", return_value=False):
            self.assertFalse(support(self.config, inputs))
        with patch.object(
            fa3_full_prefill,
            "get_device_type",
            return_value=fa3_full_prefill.DeviceType.Cuda,
        ):
            self.assertFalse(support(self.config, inputs))
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertFalse(support(self.config, inputs))
        inputs.is_cuda_graph = False
        self.assertFalse(support(self.config, inputs))
        self.assertFalse(support(self.config, None))
        self.assertFalse(support(None, self.inputs()))

    def test_invalid_configuration(self):
        for field, value in (
            ("dtype", torch.float16),
            ("kv_cache_dtype", KvCacheDataType.FP8),
            ("is_causal", False),
            ("use_mla", True),
            ("is_sparse", True),
            ("use_sparse_gqa_fmha", True),
            ("use_logn_attn", True),
            ("need_rope_kv_cache", False),
            ("q_scaling", 0.5),
            ("softmax_extra_scale", 2.0),
            ("size_per_head", 64),
            ("head_num", 15),
            ("kv_head_num", 0),
            ("kernel_tokens_per_block", 32),
            ("max_seq_len", 100),
        ):
            with self.subTest(field=field):
                config = make_config()
                setattr(config, field, value)
                self.assertFalse(
                    PpuFA3PagedFullPrefillGraphImpl.support(config, self.inputs())
                )
        for field, value in (("dim", 64), ("style", RopeStyle.No)):
            config = make_config()
            setattr(config.rope_config, field, value)
            self.assertFalse(
                PpuFA3PagedFullPrefillGraphImpl.support(config, self.inputs())
            )

    def test_invalid_host_metadata(self):
        empty = torch.empty(0, dtype=torch.int32)
        for field, value in (
            ("input_lengths", None),
            ("cache_store_inputs", object()),
            ("input_lengths", torch.tensor([0, 0, 0, 0, 128])),
            (
                "input_lengths",
                torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 128, 0], dtype=torch.int32)[::2],
            ),
            ("input_lengths", torch.tensor([0, 0, -1, 0, 129], dtype=torch.int32)),
            ("prefix_lengths", empty),
            ("prefix_lengths", torch.ones(5, dtype=torch.int32)),
            ("sequence_lengths", torch.ones(1, dtype=torch.int32)),
            ("cu_seqlens", torch.tensor([0, 0, 0, 0, 1, 128], dtype=torch.int32)),
            ("kv_cache_kernel_block_id", self.table.long()),
            ("kv_cache_kernel_block_id", torch.zeros(2, 5, dtype=torch.int32).T),
            ("kv_cache_kernel_block_id", torch.full_like(self.table, -1)),
            ("kv_cache_kernel_block_id", self.table[:, :1].contiguous()),
            ("combo_position_ids", torch.ones(1, dtype=torch.int32)),
            ("is_target_verify", True),
            ("is_prefill", False),
        ):
            with self.subTest(field=field, value=value):
                inputs = self.inputs()
                # Use a Python carrier for None. Some pybind setters accept tensors only.
                if value is None or field == "cache_store_inputs":
                    inputs = SimpleNamespace(
                        **{
                            key: getattr(inputs, key)
                            for key in (
                                "input_lengths",
                                "cu_seqlens",
                                "kv_cache_kernel_block_id",
                                "is_cuda_graph",
                                "is_target_verify",
                                "is_prefill",
                                "cache_store_inputs",
                                "prefix_lengths",
                                "combo_position_ids",
                                "sequence_lengths",
                            )
                        }
                    )
                setattr(inputs, field, value)
                self.assertFalse(
                    PpuFA3PagedFullPrefillGraphImpl.support(self.config, inputs)
                )

    def test_runner_prefill_owns_decode_placeholders(self):
        support = PpuFA3PagedFullPrefillGraphImpl.support
        inputs = self.inputs()
        inputs.sequence_lengths = torch.full((5,), 4094, dtype=torch.int32)
        self.assertFalse(support(self.config, inputs))
        inputs.is_s_padded = True
        self.assertTrue(support(self.config, inputs))  # initial dtype probe
        inputs.prefill_cuda_graph_copy_params = PyPrefillCudaGaphCopyParams()
        self.assertTrue(support(self.config, inputs))  # bucket capture
        inputs.sequence_lengths = inputs.sequence_lengths[:1]
        self.assertFalse(support(self.config, inputs))

    def test_parallelism(self):
        support = PpuFA3PagedFullPrefillGraphImpl.support_parallelism_config
        for tp, attn_tp, cp, expected in (
            (1, 1, False, True),
            (2, 1, False, False),
            (1, 2, False, False),
            (1, 1, True, False),
        ):
            parallel = SimpleNamespace(
                tp_size=tp,
                get_attn_tp_size=lambda: attn_tp,
                prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp),
            )
            self.assertEqual(support(parallel), expected)


class Fa3GraphPlannerPolicyTest(unittest.TestCase):
    def setUp(self):
        # Exercise prepare's storage policy with CPU tensors. The native planner
        # and vendor scheduler are boundary doubles; no attention kernel runs.
        self.inputs = make_inputs(
            [0, 0, 0, 0, 128], torch.zeros(5, 2, dtype=torch.int32)
        )
        impl = object.__new__(PpuFA3PagedFullPrefillGraphImpl)
        impl.config = make_config()
        impl.slots, impl.token_capacity, impl.table_shape = 5, 128, (5, 2)
        impl.page_table_host = torch.empty_like(self.inputs.kv_cache_kernel_block_id)
        impl.page_table = torch.empty_like(impl.page_table_host)
        impl.cu_seqlens = self.inputs.cu_seqlens.clone()
        impl.empty_sequence_lengths = self.inputs.sequence_lengths
        impl.params = SimpleNamespace(
            fill_params=Mock(), kvlen_d=self.inputs.input_lengths.clone()
        )
        impl.fa3 = SimpleNamespace(get_scheduler_metadata=Mock())
        impl.launch_options = {"max_seqlen_q": impl.token_capacity}
        impl.fa3_lengths = impl.params.kvlen_d
        impl.scheduler_metadata = None
        impl._scheduler_initialized = False
        self.impl = impl

    def prepare(self, vendor_result):
        self.impl.fa3.get_scheduler_metadata.return_value = vendor_result
        self.impl.prepare_cuda_graph(self.inputs)

    def test_vendor_without_scheduler_keeps_none_and_rejects_tensor_transition(self):
        self.prepare(None)
        self.prepare(None)
        self.assertIsNone(self.impl.scheduler_metadata)
        with self.assertRaises(RuntimeError):
            self.prepare(torch.zeros(1, dtype=torch.int32))

    def test_tensor_scheduler_refreshes_capture_storage_and_rejects_incompatible_results(
        self,
    ):
        source = torch.tensor([1, 3, 0], dtype=torch.int32)
        self.prepare(source)
        captured = self.impl.scheduler_metadata
        self.assertNotEqual(captured.data_ptr(), source.data_ptr())
        captured.fill_(99)  # Include a semaphore value dirtied by a previous launch.
        self.prepare(torch.tensor([2, 4, 0], dtype=torch.int32))
        self.assertEqual(self.impl.scheduler_metadata.data_ptr(), captured.data_ptr())
        self.assertEqual(captured.tolist(), [2, 4, 0])
        for invalid in (None, source.half(), source[:2], source.to("meta"), []):
            with self.subTest(result=invalid), self.assertRaises(RuntimeError):
                self.prepare(invalid)
        self.assertEqual(self.impl.scheduler_metadata.data_ptr(), captured.data_ptr())

    def test_bounded_profile_keeps_read_buffers_and_checks_scratch(self):
        impl = self.impl
        self.prepare(None)
        impl.configure_ppu_fa3_profile(64)
        self.assertEqual(impl.fa3_lengths.tolist(), [32, 32, 32, 32, 0])
        self.assertEqual(impl.params.kvlen_d.tolist(), [0, 0, 0, 0, 128])
        ptr = (impl.fa3_lengths.data_ptr(), impl.cu_seqlens.data_ptr())
        for lengths in ([64, 32, 0, 0, 32], [16, 16, 16, 16, 64]):
            self.inputs = make_inputs(lengths, self.inputs.kv_cache_kernel_block_id)
            impl.params.kvlen_d.copy_(self.inputs.input_lengths)
            impl.params.qo_indptr_d = self.inputs.cu_seqlens
            self.prepare(None)
            self.assertEqual(impl.fa3_lengths.tolist(), lengths)
            self.assertTrue(torch.equal(impl.cu_seqlens, self.inputs.cu_seqlens))
            self.assertEqual(
                ptr, (impl.fa3_lengths.data_ptr(), impl.cu_seqlens.data_ptr())
            )
        for lengths in ([65, 63, 0, 0, 0], [63, 0, 0, 0, 65]):
            self.inputs = make_inputs(lengths, self.inputs.kv_cache_kernel_block_id)
            with self.assertRaises(ValueError):
                self.prepare(None)

    def test_reservation_covers_page_rounding_and_empty_slots(self):
        for slots, capacity, expected, pages in (
            (5, 128, [1, 1, 1, 1, 124], 6),
            (5, 3, [1, 1, 1, 0, 0], 3),
        ):
            with self.subTest(slots=slots, capacity=capacity):
                inputs = make_inputs(
                    [0] * (slots - 1) + [capacity],
                    torch.zeros(slots, math.ceil(capacity / PAGE), dtype=torch.int32),
                )
                planner = SimpleNamespace(fill_params=Mock())
                with patch.object(torch.cuda, "current_stream"):
                    fa3_full_prefill._reserve_cache_params(
                        planner, inputs, slots, capacity, PAGE, inputs.sequence_lengths
                    )
                prefix, seq, lengths, table, page_size, forbid_realloc = (
                    planner.fill_params.call_args.args
                )
                self.assertEqual(prefix.tolist(), [0] * slots)
                self.assertEqual(seq.numel(), 0)
                self.assertEqual(lengths.tolist(), expected)
                self.assertEqual(
                    sum(math.ceil(n / page_size) for n in lengths.tolist()), pages
                )
                torch.testing.assert_close(table, inputs.kv_cache_kernel_block_id)
                self.assertFalse(forbid_realloc)


class Fa3ConstructionTest(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, ENV)
        environment.start()
        self.addCleanup(environment.stop)
        self.assertTrue(torch.cuda.is_available(), "requires PPU graph runtime")
        torch.manual_seed(20261204)

    def test_constructor_rejects_short_cached_rope_before_capture(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_impl import (
            base_rotary_embedding_op,
        )

        config = make_config()
        table = torch.zeros(5, 4, dtype=torch.int32)
        initial = make_inputs([0, 0, 0, 0, 256], table)
        # Model a 131-row process cache left by a shorter previous model. Only
        # construct the adapter: no attention or rotary kernel may see it.
        short_cache = SimpleNamespace(data=torch.empty(131, DIM, device="cuda"))
        with patch.object(
            base_rotary_embedding_op, "get_rope_cache_once", return_value=short_cache
        ):
            with self.assertRaisesRegex(ValueError, "RoPE cache"):
                PpuFA3PagedFullPrefillGraphImpl(config, initial)

    def test_constructor_and_replay_capacity(self):
        config = make_config()
        table = torch.zeros((5, 2), dtype=torch.int32)
        initial = make_inputs([0, 0, 0, 0, 128], table)
        initial.is_s_padded = True
        initial.sequence_lengths = torch.full((5,), 4094, dtype=torch.int32)
        impl = PpuFA3PagedFullPrefillGraphImpl(config, initial)
        self.assertTrue(impl.support_cuda_graph())
        self.assertTrue(impl.supports_generation_prefill_cuda_graph())
        torch.cuda.synchronize()
        runtime = make_inputs([45, 45, 0, 0, 38], table, graph=False)
        runtime.is_s_padded = True
        runtime.sequence_lengths = initial.sequence_lengths.clone()
        runtime.prefill_cuda_graph_copy_params = PyPrefillCudaGaphCopyParams()
        self.assertFalse(impl.support(config, runtime))
        impl.prepare_cuda_graph(runtime)
        torch.cuda.synchronize()
        self.assertEqual(impl.params.kvlen_d.cpu().tolist(), [45, 45, 0, 0, 38])
        self.assertEqual(impl.cu_seqlens.cpu().tolist(), [0, 45, 90, 90, 90, 128])
        qkv = torch.empty(
            128, (HEADS + 2 * KV_HEADS) * DIM, dtype=torch.bfloat16, device="cuda"
        )
        cache = LayerKVCache(
            torch.empty(1, 2, KV_HEADS, PAGE, DIM, dtype=qkv.dtype, device=qkv.device),
            PAGE,
        )
        with self.assertRaises(ValueError):
            impl.forward(qkv, None)
        for invalid in (qkv[:127], qkv.half(), qkv.cpu()):
            with self.assertRaises(ValueError):
                impl.forward(invalid, cache)
        for lengths, changed_table in (
            ([45, 45, 0, 38], table[:4]),
            ([45, 45, 0, 0, 37], table),
            ([45, 45, 0, 0, 38], torch.zeros(5, 3, dtype=torch.int32)),
        ):
            with self.subTest(
                lengths=lengths, columns=changed_table.size(1)
            ), self.assertRaises(ValueError):
                impl.prepare_cuda_graph(
                    make_inputs(lengths, changed_table, graph=False)
                )
        with self.assertRaises(ValueError):
            PpuFA3PagedFullPrefillGraphImpl(
                config, make_inputs([1, 0, 0, 0, 127], table)
            )
        with self.assertRaises(ValueError):
            PpuFA3PagedFullPrefillGraphImpl(config, runtime)


class MultiSlotReplayChecks:
    @staticmethod
    def reference(raw, layout):
        """Per-sequence CPU FP32 Base RoPE and causal attention on real input rows."""
        packed = raw[: sum(layout)].cpu().float().reshape(-1, HEADS + 2 * KV_HEADS, DIM)
        q, k, v = packed.split([HEADS, KV_HEADS, KV_HEADS], dim=1)
        positions = torch.cat([torch.arange(length) for length in layout])
        frequency = 10000 ** (-torch.arange(0, DIM, 2).float() / DIM)
        angles = positions[:, None, None] * frequency
        cos, sin = angles.cos(), angles.sin()

        def rotate(x):
            first, second = x.chunk(2, -1)
            return torch.cat(
                (first * cos - second * sin, second * cos + first * sin), -1
            )

        q, k = rotate(q), rotate(k)
        outputs = []
        for qs, ks, vs in zip(q.split(layout), k.split(layout), v.split(layout)):
            qs = qs.transpose(0, 1)
            ks = ks.repeat_interleave(HEADS // KV_HEADS, 1).permute(1, 2, 0)
            vs = vs.repeat_interleave(HEADS // KV_HEADS, 1).transpose(0, 1)
            # Bound CPU score storage even for the [2048] replay.
            indices = torch.arange(qs.size(1))
            for start in range(0, qs.size(1), 64):
                batch = qs[:, start : start + 64]
                scores = (batch @ ks) * DIM**-0.5
                future = indices[None, :] > indices[start : start + batch.size(1), None]
                scores.masked_fill_(future, float("-inf"))
                outputs.append((scores.softmax(-1) @ vs).transpose(0, 1))
        return torch.cat(outputs), k, v

    def assert_cache(self, cache, eager_cache, table, layout, expected_k, expected_v):
        untouched = torch.ones(cache.size(0), PAGE, dtype=torch.bool)
        untouched[0] = False  # Scratch pages alias block zero.
        start = 0
        for row, length in enumerate(layout):
            pos = torch.arange(length)
            pages, offsets = table[row, pos // PAGE].long(), pos % PAGE
            untouched[pages, offsets] = False
            for cache_data in (cache, eager_cache):
                actual = (
                    cache_data.permute(0, 3, 1, 2, 4)[pages.cuda(), offsets.cuda()]
                    .cpu()
                    .float()
                )
                torch.testing.assert_close(
                    actual[:, 0],
                    expected_k[start : start + length],
                    atol=0.02,
                    rtol=0.02,
                )
                torch.testing.assert_close(
                    actual[:, 1], expected_v[start : start + length], atol=0, rtol=0
                )
            start += length
        for data in (cache, eager_cache):
            clean = (data == 19).all(dim=(1, 2, 4)).cpu()
            self.assertTrue(
                clean[untouched].all().item(), "overwrote an unused location"
            )

    def assert_two_decode_steps(self, config, graph_cache, eager_cache, table, layout):
        from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
            FA3DecodeImpl,
        )

        for step in range(2):
            inputs = PyAttentionInputs()
            inputs.is_prefill = inputs.is_cuda_graph = False
            inputs.input_lengths = torch.ones(len(layout), dtype=torch.int32)
            inputs.prefix_lengths = torch.empty(0, dtype=torch.int32)
            inputs.sequence_lengths = (
                torch.tensor(layout, dtype=torch.int32) + step
            ).pin_memory()
            inputs.sequence_lengths_plus_1_device = (inputs.sequence_lengths + 1).cuda()
            inputs.cu_seqlens_device = torch.arange(
                len(layout) + 1, dtype=torch.int32, device="cuda"
            )
            inputs.kv_cache_kernel_block_id = table[: len(layout)].clone()
            inputs.kv_cache_kernel_block_id_device = (
                inputs.kv_cache_kernel_block_id.cuda()
            )
            inputs.dtype = get_typemeta(torch.zeros(1, dtype=torch.bfloat16))
            raw = torch.randn(
                len(layout),
                (HEADS + 2 * KV_HEADS) * DIM,
                dtype=torch.bfloat16,
                device="cuda",
            )
            # Separate eager consumers also give each FA3 invocation fresh scheduler state.
            outputs = []
            for cache in (graph_cache, eager_cache):
                decode = FA3DecodeImpl(config, inputs)
                outputs.append(decode.forward(raw.clone(), cache))
            torch.testing.assert_close(*outputs, atol=0.02, rtol=0.02)

    def replay_layouts(self, slots, capacity, layouts, query_limit=None):
        from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
            FA3PrefillPagedImpl,
        )

        config = make_config()
        width = math.ceil(
            (capacity + 2) / PAGE
        )  # include pages for the decode consumers
        num_pages = 1 + (slots - 1) * width
        blank = torch.zeros(slots, width, dtype=torch.int32)
        capture = make_inputs([0] * (slots - 1) + [capacity], blank)
        if query_limit is None:
            impl = self.backend(config, capture)
        else:
            model = SimpleNamespace(prepare_fmha_impl=PpuFA3PagedFullPrefillGraphImpl)
            adapter = fa3_full_prefill.PpuFa3CaptureModel(model, query_limit)
            impl = adapter.prepare_fmha_impl(config, capture)
            self.assertTrue(adapter.supported)
            self.assertEqual(impl.launch_options["max_seqlen_q"], query_limit)
        source = torch.randn(
            capacity, (HEADS + 2 * KV_HEADS) * DIM, device="cuda", dtype=torch.bfloat16
        )
        work = torch.empty_like(source)
        graph_cache = LayerKVCache()
        graph_cache.kv_cache_base = torch.empty(
            num_pages, 2, KV_HEADS, PAGE, DIM, device="cuda", dtype=source.dtype
        )
        eager_cache = LayerKVCache()
        eager_cache.kv_cache_base = torch.empty_like(graph_cache.kv_cache_base)
        # Match the runner: two warmups before capture without another prepare.
        for _ in range(2):
            work.copy_(source)
            impl.forward(work, graph_cache)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        second_cache = None
        if capacity == 128:
            second_cache = LayerKVCache(
                torch.empty_like(graph_cache.kv_cache_base).flatten(1), PAGE
            )
        with torch.cuda.graph(graph):
            work.copy_(source)  # RoPE updates Q/K in place.
            output = impl.forward(work, graph_cache)
            if second_cache is not None:
                # Preserve the first result for backends with a reusable output.
                output = output.clone()
                # Layers share an FMHA instance and schedule. Flipping Q/K/V
                # preserves scores and negates the independently predicted output.
                work.copy_(source).neg_()
                second_output = impl.forward(work, second_cache)
        pointers = self.pointers(impl)
        for step, layout in enumerate(layouts):
            with self.subTest(slots=slots, capacity=capacity, step=step, layout=layout):
                torch.cuda.synchronize()
                count = sum(layout)
                lengths = [
                    *layout,
                    *([0] * (slots - len(layout) - 1)),
                    capacity - count,
                ]
                table = blank.clone()
                table[: len(layout)] = (
                    torch.arange(1, num_pages, dtype=torch.int32)
                    .roll(step)
                    .reshape(slots - 1, width)[: len(layout)]
                )
                inputs = make_inputs(lengths, table, graph=False, device_mirrors=True)
                eager_inputs = make_inputs(
                    layout, table[: len(layout)], graph=False, device_mirrors=True
                )
                source.normal_()
                graph_cache.kv_cache_base.fill_(19)
                eager_cache.kv_cache_base.fill_(19)
                impl.prepare_cuda_graph(inputs)
                self.assertEqual(pointers, self.pointers(impl))
                # The caller may change even pinned CPU sources as soon as prepare returns.
                for tensor in (
                    inputs.input_lengths,
                    inputs.prefix_lengths,
                    inputs.cu_seqlens,
                    inputs.kv_cache_kernel_block_id,
                    inputs.cu_seqlens_device,
                    inputs.kv_cache_kernel_block_id_device,
                ):
                    tensor.fill_(0)
                graph.replay()
                torch.cuda.synchronize()
                eager = FA3PrefillPagedImpl(config, eager_inputs)
                eager_output = eager.forward(source[:count].clone(), eager_cache)
                expected, k, v = self.reference(source, layout)
                actual = output[:count].cpu().float()
                torch.testing.assert_close(
                    actual, eager_output.cpu().float(), atol=0.02, rtol=0.02
                )
                torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
                if second_cache is not None:
                    torch.testing.assert_close(
                        second_output[:count].cpu().float(),
                        -expected,
                        atol=0.02,
                        rtol=0.02,
                    )
                self.assert_cache(
                    graph_cache.kv_cache_base,
                    eager_cache.kv_cache_base,
                    table,
                    layout,
                    k,
                    v,
                )
                if step == 0:
                    # Repeat identical real inputs with different stale and newly written scratch KV.
                    graph_cache.kv_cache_base[0].fill_(-27)
                    source[count:].fill_(11)
                    torch.cuda.synchronize()
                    impl.prepare_cuda_graph(make_inputs(lengths, table, graph=False))
                    graph.replay()
                    torch.testing.assert_close(
                        output[:count].cpu().float(), actual, atol=0, rtol=0
                    )
                    self.assert_two_decode_steps(
                        config, graph_cache, eager_cache, table, layout
                    )


class PpuFa3GraphReplayTest(MultiSlotReplayChecks, unittest.TestCase):
    backend = PpuFA3PagedFullPrefillGraphImpl

    def setUp(self):
        self.enterContext(patch.dict(os.environ, ENV))
        self.assertTrue(torch.cuda.is_available(), "requires PPU graph runtime")
        torch.manual_seed(20261204)

    def pointers(self, impl):
        params = impl.params
        tensors = (
            impl.cu_seqlens,
            impl.fa3_lengths,
            impl.page_table,
            params.kvlen_d,
            params.positions_d,
            params.batch_indice_d,
            params.decode_page_indptr_d,
            params.paged_kv_last_page_len_d,
        )
        for tensor in (*tensors, params.page_indice_d):
            self.assertIsInstance(tensor, torch.Tensor)
        scheduler = impl.scheduler_metadata
        if scheduler is not None:
            self.assertIsInstance(scheduler, torch.Tensor)
        return (
            None if scheduler is None else (scheduler.data_ptr(), scheduler.shape),
            [(tensor.data_ptr(), tensor.shape) for tensor in tensors],
            params.page_indice_d.data_ptr(),
        )

    @torch.inference_mode()
    def test_short_profile_replay(self):
        self.replay_layouts(5, 192, [(48,) * 3, (64, 64), (48,) * 4, (48,) * 3], 64)

    @torch.inference_mode()
    def test_replay_changes_lengths_page_mapping_and_scratch(self):
        self.replay_layouts(
            5, 128, [(45, 45), (128,), (32,) * 4, (1, 63, 64), (45, 45)]
        )
        self.replay_layouts(
            5, 256, [(63,), (63, 64, 65), (64,) * 4, (256,), (65,), (63,)]
        )
        self.replay_layouts(9, 2048, [(65,), (63, 64, 65), (256,) * 8, (2048,), (65,)])

    @torch.inference_mode()
    def test_prefix_pages_and_same_batch_producer(self):
        # Three real slots and a sentinel, compact prefix profile at T=128.
        self._check_prefix_layouts(
            128,
            128,
            [
                (0, 64, [32, 32]),
                (64, 64, [32, 32]),
                (128, 0, [1, 63, 64]),
                (1984, 0, [64]),
                (960, 0, [65]),
                (0, 64, [1, 63]),
            ],
        )
        self._check_prefix_layouts(
            128,
            64,
            [
                (960, 0, [64, 64]),
                (64, 0, [1, 63, 64]),
                (1984, 0, [64]),
                (128, 0, [32, 32, 32]),
            ],
        )

    def _check_prefix_layouts(self, t, limit, cases):
        slots = 4
        cfg = make_config()
        table = torch.zeros(slots, 32, dtype=torch.int32)
        blank = make_inputs([0] * (slots - 1) + [t], table)
        adapter = fa3_full_prefill.PpuFa3CaptureModel(
            SimpleNamespace(prepare_fmha_impl=PpuFA3PagedFullPrefillGraphImpl),
            limit,
            2048,
        )
        impl = adapter.prepare_fmha_impl(cfg, blank)
        src = torch.randn(
            t, (HEADS + 2 * KV_HEADS) * DIM, device="cuda", dtype=torch.bfloat16
        )
        work = torch.empty_like(src)
        cache = LayerKVCache()
        kv = cache.kv_cache_base = torch.zeros(
            129, 2, KV_HEADS, PAGE, DIM, dtype=src.dtype, device="cuda"
        )
        for _ in range(2):
            work.copy_(src)
            impl.forward(work, cache)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            work.copy_(src)
            out = impl.forward(work, cache)
        ptr = self.pointers(impl)
        for step, (g, d, tails) in enumerate(cases):
            n = len(tails)
            q = [x + (0 if i else d) for i, x in enumerate(tails)]
            p = [g] + [g + d] * (n - 1)
            count = sum(q)
            table.zero_()
            table[:n] = (
                torch.randperm(128, dtype=torch.int32).add_(1).reshape(4, 32)[:n]
            )
            for i in range(1, n):
                table[i, : (g + d) // 64] = table[0, : (g + d) // 64]
            src.normal_()
            history = torch.randn(g, src.size(1), dtype=src.dtype)
            shared = src[:d].cpu()
            full = [
                torch.cat([history, shared, x]) for x in src[d:count].cpu().split(tails)
            ]
            lengths = [len(x) for x in full]
            ref, k, v = MultiSlotReplayChecks.reference(torch.cat(full), lengths)
            expected = torch.cat([x[y:] for x, y in zip(ref.split(lengths), p)])
            kv.fill_(19)
            view = kv.permute(0, 3, 1, 2, 4)
            if g:
                idx = torch.arange(g)
                view[table[0, idx // 64].long().cuda(), (idx % 64).cuda()] = (
                    torch.stack([k[:g], v[:g]], 1).to(kv)
                )
            # Producers write only the new suffix. Consumers must also see
            # the producer's shared writes in the same layer.
            before = kv.cpu()
            unused = torch.ones(129, 64, dtype=torch.bool)
            unused[0] = False
            inp = make_inputs(
                q + [0] * (slots - n - 1) + [t - count], table, graph=False
            )
            inp.prefix_lengths[:n] = torch.tensor(p, dtype=torch.int32)
            inp.context_total_kv_length = t + sum(p)
            impl.prepare_cuda_graph(inp)
            self.assertEqual(ptr, self.pointers(impl))
            graph.replay()
            torch.cuda.synchronize()
            actual = out[:count].cpu().float()
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
            for i, (ki, vi) in enumerate(zip(k.split(lengths), v.split(lengths))):
                pos = torch.arange(p[i], lengths[i])
                pages, offset = table[i, pos // 64].long(), pos % 64
                unused[pages, offset] = False
                written = view[pages.cuda(), offset.cuda()].cpu().float()
                torch.testing.assert_close(
                    written[:, 0], ki[p[i] :], atol=0.02, rtol=0.02
                )
                torch.testing.assert_close(written[:, 1], vi[p[i] :], atol=0, rtol=0)
            self.assertTrue(
                (before == kv.cpu()).all(dim=(1, 2, 4))[unused].all().item()
            )


if __name__ == "__main__":
    unittest.main()
