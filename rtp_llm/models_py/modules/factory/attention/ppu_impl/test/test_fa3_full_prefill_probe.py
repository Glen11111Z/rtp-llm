"""Probe vendor FA3 paged full-prefill graph replay with PyTorch and FA3 alone."""

import importlib
import importlib.metadata
import inspect
import itertools
import json
import math
import random
import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE = 16, 8, 128, 64
ATOL = RTOL = 0.02
CASES = (
    (4, 128, ((45, 45), (128,), (32, 32, 32, 32), (1, 63, 64), (45, 45))),
    (4, 256, ((63,), (63, 64, 65), (64, 64, 64, 64), (256,), (65,))),
    (8, 2048, ((65,), (63, 64, 65), (256,) * 8, (2048,), (63,), (65,))),
)


def log_event(event, **fields):
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


def signature(func):
    try:
        return str(inspect.signature(func))
    except (TypeError, ValueError) as exc:
        return f"unavailable ({exc})"


def reference_sdpa(query, kv, lengths, sample_positions):
    """Evaluate FP32 CPU SDPA over the dense input before it was written to pages."""
    expected, positions = [], []
    start = 0
    with sdpa_kernel(SDPBackend.MATH):
        for q_seq, kv_seq in zip(
            query.cpu().float().split(lengths), kv.cpu().float().split(lengths)
        ):
            q = q_seq.transpose(0, 1).unsqueeze(0)
            k, v = (
                plane.transpose(0, 1)
                .repeat_interleave(HEADS // KV_HEADS, dim=0)
                .unsqueeze(0)
                for plane in kv_seq.unbind(dim=1)
            )
            length = q_seq.size(0)
            if sample_positions:
                # Use the causal prefix for each sampled query. A causal mask
                # with one query would align that query to the first key.
                for pos in sorted({0, length // 2, length - 1}):
                    result = scaled_dot_product_attention(
                        q[:, :, pos : pos + 1], k[:, :, : pos + 1], v[:, :, : pos + 1]
                    )
                    expected.append(result[0].transpose(0, 1))
                    positions.append(start + pos)
            else:
                result = scaled_dot_product_attention(q, k, v, is_causal=True)
                expected.append(result[0].transpose(0, 1))
                positions.extend(range(start, start + length))
            start += length
    return torch.cat(expected), positions


class PpuFa3FullPrefillProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("FA3 graph probe requires a CUDA-visible PPU device")
        try:
            importlib.import_module("flash_attn_3._C")
            cls.fa3 = importlib.import_module("flash_attn_interface")
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "FA3 graph probe requires the PPU flash_attn_3 wheel"
            ) from exc
        try:
            vendor_version = importlib.metadata.version("flash-attn-3")
        except importlib.metadata.PackageNotFoundError:
            vendor_version = "distribution metadata unavailable"
        log_event(
            "environment",
            device_name=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
            torch_cuda_version=torch.version.cuda,
            vendor_version=vendor_version,
            get_scheduler_metadata=signature(cls.fa3.get_scheduler_metadata),
            flash_attn_with_kvcache=signature(cls.fa3.flash_attn_with_kvcache),
        )

    def _probe(self, real_slots, capacity, layouts, num_splits):
        slots = real_slots + 1
        table_width = math.ceil(capacity / PAGE_SIZE)
        context = {"B": real_slots, "S": slots, "T": capacity, "num_splits": num_splits}
        seed = 20261204 + real_slots + capacity
        generator = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.empty(capacity, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        cache = torch.empty(
            1 + real_slots * table_width,
            2,
            KV_HEADS,
            PAGE_SIZE,
            HEAD_DIM,
            dtype=q.dtype,
            device=q.device,
        )
        k_cache, v_cache = (cache[:, plane].transpose(1, 2) for plane in (0, 1))
        lengths = torch.empty(slots, dtype=torch.int32, device=q.device)
        cu_q = torch.empty(slots + 1, dtype=torch.int32, device=q.device)
        page_table = torch.zeros(slots, table_width, dtype=torch.int32, device=q.device)
        page_ids = list(range(1, cache.size(0)))
        random.Random(seed).shuffle(page_ids)

        def set_lengths(layout):
            padding = [0] * (real_slots - len(layout))
            padded = list(layout) + padding + [capacity - sum(layout)]
            lengths.copy_(torch.tensor(padded, dtype=torch.int32))
            offsets = [0, *itertools.accumulate(padded)]
            cu_q.copy_(torch.tensor(offsets, dtype=torch.int32))

        def options(max_length):
            return dict(
                max_seqlen_q=max_length,
                max_seqlen_k=max_length,
                causal=True,
                pack_gqa=False,
                num_splits=num_splits,
            )

        graph_options = options(capacity)

        def schedule(cache_lengths, query_offsets, attention_options):
            return self.fa3.get_scheduler_metadata(
                batch_size=cache_lengths.numel(),
                num_heads_q=HEADS,
                num_heads_kv=KV_HEADS,
                headdim=HEAD_DIM,
                qkv_dtype=q.dtype,
                page_size=PAGE_SIZE,
                cache_seqlens=cache_lengths,
                cu_seqlens_q=query_offsets,
                **attention_options,
            )

        def forward(
            query, table, cache_lengths, query_offsets, metadata, attention_options
        ):
            return self.fa3.flash_attn_with_kvcache(
                q=query,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_seqlens=cache_lengths,
                page_table=table,
                cu_seqlens_q=query_offsets,
                scheduler_metadata=metadata,
                softmax_scale=HEAD_DIM**-0.5,
                **attention_options,
            )

        set_lengths(())
        q.normal_(generator=generator)
        cache.fill_(17)
        log_event("warmup_start", lengths=[0] * real_slots + [capacity], **context)
        initial_metadata = schedule(lengths, cu_q, graph_options)
        self.assertIsInstance(
            initial_metadata, torch.Tensor, "expected scheduler tensor"
        )
        scheduler = initial_metadata.clone()

        def refresh_scheduler():
            fresh = schedule(lengths, cu_q, graph_options)
            self.assertIsInstance(fresh, torch.Tensor, "expected scheduler tensor")
            self.assertEqual(fresh.shape, scheduler.shape, "scheduler shape changed")
            self.assertEqual(fresh.dtype, scheduler.dtype, "scheduler dtype changed")
            scheduler.copy_(fresh)

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                refresh_scheduler()
                forward(q, page_table, lengths, cu_q, scheduler, graph_options)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        refresh_scheduler()
        torch.cuda.synchronize()

        log_event("capture_start", **context)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup_stream):
            captured = forward(q, page_table, lengths, cu_q, scheduler, graph_options)
        self.assertEqual(captured.shape, q.shape)

        def pointers():
            tensors = dict(
                q=q,
                kv_cache=cache,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_seqlens=lengths,
                cu_seqlens_q=cu_q,
                page_table=page_table,
                scheduler=scheduler,
                output=captured,
            )
            return {name: hex(tensor.data_ptr()) for name, tensor in tensors.items()}

        captured_ptrs = pointers()
        log_event(
            "capture_complete",
            pointers=captured_ptrs,
            scheduler_shape=list(scheduler.shape),
            scheduler_dtype=str(scheduler.dtype),
            **context,
        )

        def replay(real_tokens):
            refresh_scheduler()
            self.assertEqual(pointers(), captured_ptrs)
            graph.replay()
            return captured[:real_tokens].cpu().float()

        stress_inputs = []
        for index, layout in enumerate(layouts):
            with self.subTest(layout=layout, replay=index):
                log_event("replay_start", layout=layout, replay=index, **context)
                tokens = sum(layout)
                set_lengths(layout)
                q.normal_(generator=generator)
                kv = torch.randn(
                    tokens,
                    2,
                    KV_HEADS,
                    HEAD_DIM,
                    dtype=q.dtype,
                    device=q.device,
                    generator=generator,
                )
                # Rotate page allocation each replay. Block 0, unused physical
                # pages and unwritten tails of real pages retain the poison.
                cache.fill_(17 if index % 2 == 0 else -29)
                table_cpu = torch.zeros(page_table.shape, dtype=torch.int32)
                pages = iter(page_ids[index:] + page_ids[:index])
                for slot, seq in enumerate(kv.split(layout)):
                    for col, part in enumerate(seq.split(PAGE_SIZE)):
                        page_id = next(pages)
                        table_cpu[slot, col] = page_id
                        cache[page_id, :, :, : part.size(0)].copy_(
                            part.permute(1, 2, 0, 3)
                        )
                page_table.copy_(table_cpu)

                eager_lengths = lengths[: len(layout)]
                eager_cu_q = cu_q[: len(layout) + 1]
                eager_options = options(max(layout))
                eager = forward(
                    q[:tokens],
                    page_table[: len(layout)],
                    eager_lengths,
                    eager_cu_q,
                    schedule(eager_lengths, eager_cu_q, eager_options),
                    eager_options,
                ).cpu().float()
                # All real rows are compared with eager. At T=2048 the CPU
                # reference checks the first, middle and last token per slot.
                expected, positions = reference_sdpa(
                    q[:tokens], kv, layout, sample_positions=capacity >= 2048
                )
                actual = replay(tokens)
                sampled = actual[positions]
                log_event(
                    "replay_result",
                    layout=layout,
                    replay=index,
                    eager_max_error=(actual - eager).abs().max().item(),
                    sdpa_max_error=(sampled - expected).abs().max().item(),
                    sdpa_rows=len(positions),
                    pointers_stable=True,
                    **context,
                )
                self.assertTrue(
                    torch.isfinite(actual).all().item(), "nonfinite real output"
                )
                torch.testing.assert_close(actual, eager, atol=ATOL, rtol=RTOL)
                torch.testing.assert_close(sampled, expected, atol=ATOL, rtol=RTOL)

                if capacity == 128 and layout == layouts[0]:
                    stress_inputs.append(
                        (q.clone(), cache.clone(), page_table.clone(), eager)
                    )

        if len(stress_inputs) == 2:
            # Alternate the two verified [45, 45] fixtures so a replay that
            # leaves stale output behind fails even if it returns successfully.
            layout = layouts[0]
            set_lengths(layout)
            max_error = 0.0
            for repeat in range(100):
                with self.subTest(layout=layout, semaphore_repeat=repeat):
                    new_q, new_cache, new_table, eager = stress_inputs[repeat % 2]
                    q.copy_(new_q)
                    cache.copy_(new_cache)
                    page_table.copy_(new_table)
                    actual = replay(sum(layout))
                    self.assertTrue(
                        torch.isfinite(actual).all().item(), "nonfinite real output"
                    )
                    torch.testing.assert_close(actual, eager, atol=ATOL, rtol=RTOL)
                    max_error = max(
                        max_error, (actual - eager).abs().max().item()
                    )
            log_event(
                "semaphore_replays_checked",
                layout=layout,
                replays=100,
                eager_max_error=max_error,
                **context,
            )

    def _check_split_mode(self, num_splits):
        with torch.inference_mode():
            for real_slots, capacity, layouts in CASES:
                with self.subTest(B=real_slots, T=capacity, num_splits=num_splits):
                    self._probe(real_slots, capacity, layouts, num_splits)

    def test_fixed_num_splits(self):
        self._check_split_mode(1)

    def test_vendor_auto_num_splits(self):
        self._check_split_mode(0)


if __name__ == "__main__":
    unittest.main()
