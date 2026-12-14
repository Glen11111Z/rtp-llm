# SPDX-License-Identifier: Apache-2.0

import os
import socket
import sys
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.models_py.distributed import collective_torch as collective


class CpuTpBroadcasterPathTest(unittest.TestCase):
    def test_long_tmpdir_produces_bindable_isolated_paths(self):
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as root,
            patch.dict(
                os.environ,
                {
                    "TMPDIR": os.path.join(root, "worker-" + "x" * 180),
                    "RTP_LLM_CPU_TP_BROADCASTER_DIR": "",
                    "RTP_LLM_CPU_TP_BROADCASTER_ID": "path-test",
                },
            ),
        ):
            config = SimpleNamespace(dp_rank=0, pp_rank=0)
            make_path = collective._make_cpu_tp_broadcaster_base_path
            path = make_path(config, 12345)
            self.assertEqual(path, make_path(config, 12345))
            self.assertNotEqual(
                path, make_path(SimpleNamespace(dp_rank=0, pp_rank=1), 12345)
            )
            self.assertNotEqual(
                path, make_path(SimpleNamespace(dp_rank=1, pp_rank=0), 12345)
            )
            with patch.dict(os.environ, {"TMPDIR": os.environ["TMPDIR"] + "-other"}):
                self.assertNotEqual(path, make_path(config, 12345))
            socket_path = path + "_0.sock"
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(socket_path)
                self.addCleanup(os.unlink, socket_path)

    def test_explicit_directory_is_preserved(self):
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as root,
            patch.dict(
                os.environ,
                {
                    "TMPDIR": "/unused/" + "x" * 180,
                    "RTP_LLM_CPU_TP_BROADCASTER_DIR": root,
                    "RTP_LLM_CPU_TP_BROADCASTER_ID": "path-test",
                },
            ),
        ):
            path = collective._make_cpu_tp_broadcaster_base_path(
                SimpleNamespace(dp_rank=0, pp_rank=0), 12345
            )
            self.assertEqual(os.path.dirname(path), root)

    def test_explicit_overlong_directory_still_raises(self):
        with (
            patch.dict(
                os.environ,
                {"RTP_LLM_CPU_TP_BROADCASTER_DIR": "/tmp/" + "x" * 180},
            ),
            patch.object(collective.os, "makedirs") as makedirs,
        ):
            with self.assertRaisesRegex(ValueError, "UDS path too long"):
                collective._make_cpu_tp_broadcaster_base_path(
                    SimpleNamespace(dp_rank=0, pp_rank=0), 12345
                )
            makedirs.assert_not_called()


class CollectiveTorchCommOpsUnitTest(unittest.TestCase):
    def _registered_callbacks(self, config=None, process_group=None, stage_group=None):
        if process_group is None:
            process_group = MagicMock()
            process_group.size.return_value = 1
        if stage_group is None:
            stage_group = process_group
        if config is None:
            config = SimpleNamespace(
                tp_size=1,
                dp_size=1,
                pp_size=1,
                world_size=1,
                local_world_size=1,
                tp_rank=0,
            )
        compute_ops = SimpleNamespace(register_comm_ops=MagicMock())

        with (
            patch.dict(sys.modules, {"librtp_compute_ops": compute_ops}),
            patch.object(
                collective,
                "_group_map",
                {
                    collective.Group.WORLD: process_group,
                    collective.Group.STAGE: stage_group,
                },
            ),
            patch.object(collective, "_parallelism_config", config),
            patch.object(collective, "_get_group", return_value=process_group),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            collective._register_process_groups_to_cpp()

        compute_ops.register_comm_ops.assert_called_once()
        return compute_ops.register_comm_ops.call_args.args

    def _registered_allreduce(self):
        return self._registered_callbacks()[1]

    def test_single_rank_allreduce_returns_input_without_dest(self):
        allreduce = self._registered_allreduce()
        tensor = torch.tensor([1.0, 2.0])

        for mode in (
            collective._CPP_PARALLEL_MODE_STAGE,
            collective._CPP_PARALLEL_MODE_WORLD,
        ):
            with self.subTest(mode=mode):
                result = allreduce(tensor, 0, mode, None)
                self.assertIs(result, tensor)

    def test_single_rank_allreduce_copies_into_dest(self):
        allreduce = self._registered_allreduce()
        tensor = torch.tensor([1.0, 2.0])
        for mode in (
            collective._CPP_PARALLEL_MODE_STAGE,
            collective._CPP_PARALLEL_MODE_WORLD,
        ):
            with self.subTest(mode=mode):
                dest = torch.full_like(tensor, -1)
                result = allreduce(tensor, 0, mode, dest)
                self.assertIs(result, dest)
                torch.testing.assert_close(dest, tensor)

    def test_single_rank_allgather_copies_explicit_send_buffer(self):
        allgather = self._registered_callbacks()[2]
        send = torch.tensor([1.0, 2.0])
        for mode in (
            collective._CPP_PARALLEL_MODE_STAGE,
            collective._CPP_PARALLEL_MODE_WORLD,
        ):
            with self.subTest(mode=mode):
                recv = torch.full((1, 2), -1.0)
                allgather([recv], mode, [send], False)
                torch.testing.assert_close(recv, send.reshape_as(recv))

    def test_allreduce_uses_registered_stage_and_world_groups(self):
        world_group = MagicMock()
        world_group.size.return_value = 4
        stage_group = MagicMock()
        stage_group.size.return_value = 2
        config = SimpleNamespace(
            tp_size=1,
            dp_size=2,
            pp_size=2,
            world_size=4,
            local_world_size=4,
            tp_rank=0,
            dp_rank=0,
        )
        allreduce = self._registered_callbacks(config, world_group, stage_group)[1]
        tensor = MagicMock(spec=torch.Tensor)
        tensor.is_cuda = True

        for mode, process_group in (
            (collective._CPP_PARALLEL_MODE_STAGE, stage_group),
            (collective._CPP_PARALLEL_MODE_WORLD, world_group),
        ):
            with (
                self.subTest(mode=mode),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.distributed, "all_reduce") as all_reduce,
            ):
                result = allreduce(tensor, 0, mode, None)
                self.assertIs(result, tensor)
                all_reduce.assert_called_once_with(
                    tensor,
                    op=torch.distributed.ReduceOp.SUM,
                    group=process_group,
                )

    def test_pure_dp_registers_world_group_for_cpp_callback(self):
        process_group = MagicMock()
        process_group.size.return_value = 2
        config = SimpleNamespace(
            tp_size=1,
            dp_size=2,
            pp_size=1,
            world_size=2,
            local_world_size=2,
            tp_rank=0,
        )

        broadcast = self._registered_callbacks(config, process_group)[0]
        with (
            patch.object(
                torch.distributed, "get_global_rank", return_value=0
            ) as get_global_rank,
            patch.object(torch.cuda, "current_device", return_value=0),
        ):
            broadcast([], 0, collective._CPP_PARALLEL_MODE_DP)

        get_global_rank.assert_called_once_with(process_group, 0)

    def test_regular_allreduce_supports_explicit_out_of_place(self):
        tensor = torch.tensor([1.0, 2.0])

        def reduce_in_place(target, **_kwargs):
            target.add_(10)

        with (
            patch.object(collective, "_get_rocm_rccl", return_value=None),
            patch.object(collective, "_get_all_reduce_module") as flashinfer,
            patch.object(collective, "_get_symm_mem") as symm_mem,
            patch.object(collective, "_get_group", return_value=object()),
            patch.object(torch.distributed, "all_reduce", side_effect=reduce_in_place),
        ):
            flashinfer.return_value.get_all_reduce.return_value = None
            symm_mem.return_value.get_symm_mem_communicator.return_value = None
            result = collective.all_reduce(tensor, collective.Group.TP, inplace=False)

        self.assertIsNot(result, tensor)
        torch.testing.assert_close(tensor, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(result, torch.tensor([11.0, 12.0]))

    def test_capture_allreduce_supports_explicit_out_of_place(self):
        tensor = torch.tensor([1.0, 2.0])
        capture = MagicMock()
        capture.ensure_capture_comm_ready.return_value = None
        capture.should_use_capture_collectives.return_value = True
        capture.capture_all_reduce.side_effect = lambda target, _group: target.add_(10)

        with (
            patch.object(collective, "_get_rocm_rccl", return_value=capture),
            patch.object(collective, "_get_group", return_value=object()),
        ):
            result = collective.all_reduce(tensor, collective.Group.TP, inplace=False)

        self.assertIsNot(result, tensor)
        torch.testing.assert_close(tensor, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(result, torch.tensor([11.0, 12.0]))

    def test_tp_locality_controls_uds_and_collective_policy(self):
        # Include TP3 and TP2 groups that cross node boundaries inside PP stages.
        # The middle PP stages cross nodes even though TP <= local world size.
        for world_size, pp_size, tp_size, local_size, local_ranks in (
            (12, 4, 3, 4, {0, 1, 2, 9, 10, 11}),
            (6, 3, 2, 3, {0, 1, 4, 5}),
            (8, 1, 8, 4, set()),
            (4, 1, 1, 4, set()),  # DP4 keeps the TP1 shortcut.
        ):
            for rank in range(world_size):
                with self.subTest(world=world_size, pp=pp_size, tp=tp_size, rank=rank):
                    config = SimpleNamespace(
                        world_size=world_size,
                        world_rank=rank,
                        pp_size=pp_size,
                        dp_size=world_size // (pp_size * tp_size),
                        tp_size=tp_size,
                        dp_rank=(rank % (world_size // pp_size)) // tp_size,
                        tp_rank=rank % tp_size,
                        local_world_size=local_size,
                        local_rank=rank % local_size,
                    )
                    compute_ops = SimpleNamespace(
                        register_comm_ops=MagicMock(),
                        init_cpu_tp_broadcaster=MagicMock(),
                    )
                    module = MagicMock()
                    module.get_canonical_p2p.return_value = None
                    policy = CollectiveConfig("nccl")
                    group = object()
                    with (
                        patch.dict(sys.modules, {"librtp_compute_ops": compute_ops}),
                        patch.object(collective, "_parallelism_config", config),
                        patch.object(collective, "_group_map", {}),
                        patch.object(
                            collective, "_cpu_tp_broadcaster_base_path", "/tmp/tp_test"
                        ),
                        patch.object(collective, "_get_group", return_value=group),
                        patch.object(torch.distributed, "get_rank", return_value=rank),
                        patch.object(
                            collective,
                            "_get_all_reduce_module",
                            return_value=module,
                        ),
                    ):
                        collective._register_process_groups_to_cpp()
                        collective._init_all_reduce(config, policy)

                    compute_ops.register_comm_ops.assert_called_once()
                    if rank in local_ranks:
                        compute_ops.init_cpu_tp_broadcaster.assert_called_once_with(
                            config.tp_rank, tp_size, "/tmp/tp_test"
                        )
                    else:
                        compute_ops.init_cpu_tp_broadcaster.assert_not_called()

                    if tp_size > 1:
                        module.init_all_reduce.assert_called_once_with(
                            group,
                            torch.device("cuda", config.local_rank),
                            config,
                            policy,
                        )
                    else:
                        module.init_all_reduce.assert_not_called()

    def test_grow_only_buffer_stream_isolation_capture_gens_cap_and_growth(self):
        collective.clear_grow_only_buffers()
        self.addCleanup(collective.clear_grow_only_buffers)

        # 1) Stream isolation: different stream_ids map to distinct holders on same device/slot.
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                torch,
                "empty",
                side_effect=lambda *a, **kw: torch.zeros(a[0], dtype=kw["dtype"]),
            ),
        ):
            s1 = SimpleNamespace(cuda_stream=1001)
            s2 = SimpleNamespace(cuda_stream=2002)
            with patch.object(torch.cuda, "current_stream", return_value=s1):
                b1, h1, g1 = collective.acquire_grow_only_u8_holder(
                    "cuda", "slot.s", 32
                )
            with patch.object(torch.cuda, "current_stream", return_value=s2):
                b2, h2, g2 = collective.acquire_grow_only_u8_holder(
                    "cuda", "slot.s", 32
                )
            self.assertIsNot(h1, h2)
            self.assertEqual((g1, g2, len(collective._GROW_ONLY_BUFFERS)), (1, 1, 2))

            # 2) Distinct generation numbers for invalidation (cur_gen + 1) vs update (cur_gen + 2).
            seen_gens: list[tuple[int, int]] = []
            orig_cls_update = collective._GrowOnlyHolder.update

            def _track_update(holder, buf, gen):
                if holder is h1:
                    seen_gens.append((int(buf.numel()), int(gen)))
                return orig_cls_update(holder, buf, gen)

            with (
                patch.object(torch.cuda, "current_stream", return_value=s1),
                patch.object(
                    collective._GrowOnlyHolder,
                    "update",
                    new=_track_update,
                ),
            ):
                _, h1_new, g1_new = collective.acquire_grow_only_u8_holder(
                    "cuda", "slot.s", 128
                )
            self.assertIs(h1_new, h1)
            self.assertEqual(g1_new, 3)
            self.assertEqual(seen_gens, [(0, 2), (128, 3)])

            # 3) Capture with check_capture=False & insufficient capacity preserves existing holder.
            with (
                patch.object(torch.cuda, "current_stream", return_value=s1),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ),
            ):
                b_cap, h_cap, g_cap = collective.acquire_grow_only_u8_holder(
                    "cuda", "slot.s", 4096, check_capture=False
                )
            self.assertIsNone(h_cap)
            self.assertEqual(
                (g_cap, int(b_cap.numel()), h1.snapshot()[1]), (-1, 4096, 3)
            )

        # 4) 1.25x growth above 64 MiB and eviction of old holder when exceeding max_cap.
        collective.clear_grow_only_buffers()
        big_thresh = collective._GROW_ONLY_SLOW_GROWTH_THRESHOLD
        _, hg, gg = collective.acquire_grow_only_u8_holder(
            "cpu", "slot.big", big_thresh + 1024, check_capture=False
        )
        self.assertEqual(gg, 1)
        cap_before = int(hg.snapshot()[0].numel())
        _, hg2, gg2 = collective.acquire_grow_only_u8_holder(
            "cpu", "slot.big", cap_before + 16, check_capture=False
        )
        self.assertIs(hg2, hg)
        self.assertEqual(gg2, 3)
        expected_125x = (cap_before + (cap_before >> 2) + 15) & ~15
        self.assertEqual(int(hg2.snapshot()[0].numel()), expected_125x)

        # Fill other slots up to 800 MiB and verify old 400 MiB slot is evicted on overflow.
        collective.clear_grow_only_buffers()
        _, h_a, _ = collective.acquire_grow_only_u8_holder(
            "cpu", "slot.a", 400 << 20, check_capture=False
        )
        _, h_b, _ = collective.acquire_grow_only_u8_holder(
            "cpu", "slot.b", 400 << 20, check_capture=False
        )
        _, h_c, _ = collective.acquire_grow_only_u8_holder(
            "cpu", "slot.c", 200 << 20, check_capture=False
        )
        self.assertEqual(len(collective._GROW_ONLY_BUFFERS), 3)
        # Request 250 MiB on slot.c -> max_cap = 1024 - 800 = 224 MiB < 250 MiB -> evict slot.c.
        buf_ov, h_ov, g_ov = collective.acquire_grow_only_u8_holder(
            "cpu", "slot.c", 250 << 20, check_capture=False
        )
        self.assertIsNone(h_ov)
        self.assertEqual((g_ov, int(buf_ov.numel())), (-1, 250 << 20))
        self.assertEqual(int(h_c.snapshot()[0].numel()), 0)
        self.assertEqual(len(collective._GROW_ONLY_BUFFERS), 2)
        del buf_ov, h_a, h_b

    def test_record_stream_called_on_eviction_and_clear(self):
        collective.clear_grow_only_buffers()
        self.addCleanup(collective.clear_grow_only_buffers)
        fake_stream = SimpleNamespace(cuda_stream=42)
        created: list[MagicMock] = []

        def _fake_cuda_empty(size, **kw):
            t = MagicMock(spec=torch.Tensor)
            t.numel.return_value = int(size)
            t.is_cuda = int(size) > 0
            t.device = torch.device("cuda", 0)
            created.append(t)
            return t

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "current_stream", return_value=fake_stream),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch, "empty", side_effect=_fake_cuda_empty),
        ):
            collective.acquire_grow_only_u8_holder("cuda", "slot.rec", 64)
            first_buf = created[0]
            collective.acquire_grow_only_u8_holder("cuda", "slot.rec", 256)
            first_buf.record_stream.assert_called_once_with(fake_stream)
            second_buf = created[-1]
            collective.clear_grow_only_buffers()
            second_buf.record_stream.assert_called_once_with(fake_stream)

    def test_all_gather_impl_validation_and_zero_copy_contract(self):
        pg = MagicMock()
        pg.size.return_value = 2
        scalar = torch.tensor(1.0)
        with self.assertRaisesRegex(ValueError, "dim >= 1"):
            collective.all_gather(scalar, collective.Group.TP)

        inp = torch.tensor([[1.0, 2.0]])
        bad_outputs = (
            torch.empty((2, 2), dtype=torch.float16),
            torch.empty((2, 2), device="meta"),
            torch.empty((2, 4))[:, ::2],
            torch.empty((2, 3)),
        )
        with (
            patch.object(collective, "_get_rocm_rccl", return_value=None),
            patch.object(collective, "_get_symm_mem") as symm,
            patch.object(collective, "_get_group", return_value=pg),
            patch.object(torch.distributed, "get_world_size", return_value=2),
        ):
            symm.return_value.get_symm_mem_communicator.return_value = None
            for bad in bad_outputs:
                with self.assertRaises(ValueError):
                    collective.all_gather_into(bad, inp, collective.Group.TP)
            with self.assertRaisesRegex(ValueError, "expected shape"):
                collective.all_gather_into(
                    torch.empty((3, 2)), inp, collective.Group.TP
                )
            good = torch.empty((2, 2))
            with patch.object(torch.distributed, "all_gather_into_tensor") as ag_into:
                res = collective.all_gather_into(good, inp, collective.Group.TP)
            self.assertIs(res, good)
            ag_into.assert_called_once_with(good, inp, group=pg)

            non_contig_inp = torch.empty((1, 4))[:, ::2]
            with self.assertRaisesRegex(ValueError, "contiguous"):
                collective.all_gather_into(good, non_contig_inp, collective.Group.TP)

            scratch = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            with patch.object(collective, "_all_gather_impl", return_value=scratch):
                res = collective.all_gather_into(good, inp, collective.Group.TP)
            self.assertIs(res, good)
            self.assertTrue(torch.equal(good, scratch))

    def test_reduce_scatter_edge_cases(self):
        pg = MagicMock()
        with (
            patch.object(collective, "_get_group", return_value=pg),
            patch.object(torch.distributed, "get_world_size", return_value=2),
        ):
            with self.assertRaises(ValueError):
                collective.reduce_scatter(torch.tensor(1.0), collective.Group.TP)
            with self.assertRaises(ValueError):
                collective.reduce_scatter(torch.empty((3, 2)), collective.Group.TP)

            empty = torch.empty((0, 4), dtype=torch.bfloat16)
            with patch.object(torch.distributed, "reduce_scatter_tensor") as rs_op:
                res = collective.reduce_scatter(empty, collective.Group.TP)
            self.assertEqual(tuple(res.shape), (0, 4))
            self.assertEqual(res.dtype, torch.bfloat16)
            rs_op.assert_not_called()

            non_contig = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)[:, ::2]
            with patch.object(torch.distributed, "reduce_scatter_tensor") as rs_op:
                res = collective.reduce_scatter(non_contig, collective.Group.TP)
            self.assertEqual(tuple(res.shape), (2, 2))
            rs_op.assert_called_once()
            self.assertTrue(rs_op.call_args.args[1].is_contiguous())

        with (
            patch.object(collective, "_get_group", return_value=pg),
            patch.object(torch.distributed, "get_world_size", return_value=1),
            patch.object(torch.distributed, "reduce_scatter_tensor") as rs_op,
        ):
            inp = torch.ones((2, 4), dtype=torch.bfloat16)
            res = collective.reduce_scatter(inp, collective.Group.TP)
            self.assertIs(res, inp)
            rs_op.assert_not_called()

    def test_normalize_buffer_device_key_generalized_accelerators(self):
        self.assertEqual(
            collective._normalize_buffer_device_key("cpu"),
            (torch.device("cpu"), ("cpu", None)),
        )
        self.assertEqual(
            collective._normalize_buffer_device_key("meta"),
            (torch.device("meta"), ("meta", None)),
        )
        with patch.object(torch.cuda, "current_device", return_value=3):
            self.assertEqual(
                collective._normalize_buffer_device_key("cuda"),
                (torch.device("cuda", 3), ("cuda", 3)),
            )
        fake_mod = SimpleNamespace(current_device=lambda: 1)
        with patch.object(
            torch, "get_device_module", return_value=fake_mod, create=True
        ):
            self.assertEqual(
                collective._normalize_buffer_device_key("xpu"),
                (torch.device("xpu", 1), ("xpu", 1)),
            )

    def test_destroy_distributed_environment_clears_pre_capture_hooks(self):
        from rtp_llm.config import cuda_graph as cg_cfg
        from rtp_llm.models_py.distributed import collective_utils

        called = []
        collective_utils._exchange_epochs[("tp", "probe")] = 3
        with cg_cfg._PRE_CAPTURE_HOOKS_LOCK:
            saved = list(cg_cfg._PRE_CAPTURE_HOOKS)
            cg_cfg._PRE_CAPTURE_HOOKS.clear()
        saved_state = (
            dict(collective._group_map),
            collective._parallelism_config,
            collective._initialized,
            collective._cpu_tp_broadcaster_base_path,
            collective._canonical_p2p,
        )
        try:

            def _hook():
                called.append(1)

            cg_cfg.register_pre_capture_hook(_hook)
            fake_ar = SimpleNamespace(destroy_all_reduce=lambda: None)
            fake_pynccl = SimpleNamespace(destroy=lambda: None)
            with (
                patch.object(torch.distributed, "get_rank", return_value=0),
                patch.object(torch.distributed, "is_initialized", return_value=False),
                patch("rtp_llm.models_py.utils.arch.is_cuda", return_value=False),
                patch.object(
                    collective, "_get_all_reduce_module", return_value=fake_ar
                ),
                patch.object(collective, "_get_rocm_rccl", return_value=None),
                patch.dict(
                    sys.modules,
                    {
                        "librtp_compute_ops": SimpleNamespace(),
                        "rtp_llm.models_py.distributed.pynccl_cp": fake_pynccl,
                    },
                ),
            ):
                collective.destroy_distributed_environment()
            cg_cfg.run_pre_capture_hooks()
            self.assertEqual(called, [])
            self.assertEqual(collective_utils._exchange_epochs, {})
        finally:
            with cg_cfg._PRE_CAPTURE_HOOKS_LOCK:
                cg_cfg._PRE_CAPTURE_HOOKS[:] = saved
            collective._group_map.clear()
            collective._group_map.update(saved_state[0])
            (
                collective._parallelism_config,
                collective._initialized,
                collective._cpu_tp_broadcaster_base_path,
                collective._canonical_p2p,
            ) = saved_state[1:]

    def test_cpu_stage_allreduce_uses_stage_gloo_group_without_cuda_staging(self):
        stage_group = MagicMock()
        stage_group.size.return_value = 8
        stage_gloo_group = MagicMock()
        config = SimpleNamespace(
            tp_size=1,
            dp_size=8,
            pp_size=1,
            world_size=8,
            local_world_size=8,
            tp_rank=0,
            dp_rank=0,
        )
        with patch.object(collective, "_stage_gloo_group", stage_gloo_group):
            allreduce = self._registered_callbacks(config, stage_group, stage_group)[1]
            flag = torch.tensor([0], dtype=torch.int32)
            with (
                patch.object(
                    torch.cuda,
                    "current_device",
                    side_effect=AssertionError(
                        "CPU stage allreduce must not touch CUDA"
                    ),
                ),
                patch.object(
                    torch.distributed,
                    "all_reduce",
                    side_effect=lambda t, **_kw: t.fill_(1),
                ) as dist_all_reduce,
            ):
                out = allreduce(flag, 2, collective._CPP_PARALLEL_MODE_STAGE, None)
                self.assertIs(out, flag)
                self.assertEqual(int(out.item()), 1)
                dist_all_reduce.assert_called_once_with(
                    flag,
                    op=torch.distributed.ReduceOp.MAX,
                    group=stage_gloo_group,
                )

    def test_init_nvlink_comms_runs_only_on_sm10x(self):
        from rtp_llm.models_py.distributed import nvlink_comm

        config = SimpleNamespace(
            world_rank=0,
            world_size=2,
            local_world_size=2,
        )
        shared_pg = MagicMock()
        self.addCleanup(collective._destroy_nvlink_comms)

        for cap in ((8, 9), (9, 0), (12, 0)):
            with (
                patch("rtp_llm.models_py.utils.arch.is_cuda", return_value=True),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(collective, "_get_group", return_value=shared_pg),
                patch.object(torch.distributed, "get_world_size", return_value=2),
                patch.object(collective, "_group_is_single_node", return_value=True),
                patch.object(
                    nvlink_comm, "NvlinkCommunicator", side_effect=MagicMock
                ) as ctor,
            ):
                collective._init_nvlink_comms(config, "nccl")
                ctor.assert_not_called()
                self.assertIsNone(collective.get_nvlink_comm(collective.Group.TP))

        for cap in ((10, 0), (10, 3)):
            with (
                patch("rtp_llm.models_py.utils.arch.is_cuda", return_value=True),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(collective, "_get_group", return_value=shared_pg),
                patch.object(torch.distributed, "get_world_size", return_value=2),
                patch.object(collective, "_group_is_single_node", return_value=True),
                patch.object(
                    nvlink_comm, "NvlinkCommunicator", side_effect=MagicMock
                ) as ctor,
            ):
                collective._init_nvlink_comms(config, "nccl")
                ctor.assert_called_once_with(shared_pg, device=0)
                self.assertIsNotNone(collective.get_nvlink_comm(collective.Group.TP))

    def test_find_loaded_cudart_paths_parses_proc_maps(self):
        from pathlib import Path

        from rtp_llm.models_py.distributed import nvlink_comm

        with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
            real_lib = Path(tmpdir) / "libcudart.so.13.0.48"
            real_lib.write_text("")
            link_lib = Path(tmpdir) / "libcudart.so.13"
            os.symlink(real_lib, link_lib)
            maps_text = "\n".join(
                [
                    "7f0000-7f1000 r-xp 00000000 00:00 1 /usr/lib/x86_64-linux-gnu/libc.so.6",
                    f"7f1000-7f2000 r-xp 00000000 00:00 2 {real_lib}",
                    f"7f2000-7f3000 r--p 00001000 00:00 2 {link_lib}",
                ]
            )
            orig_read_text = Path.read_text

            def _fake_read_text(path_obj: Path, *args, **kwargs) -> str:
                if str(path_obj) == "/proc/self/maps":
                    return maps_text
                return orig_read_text(path_obj, *args, **kwargs)

            with patch.object(
                Path, "read_text", autospec=True, side_effect=_fake_read_text
            ):
                self.assertEqual(
                    nvlink_comm._find_loaded_cudart_paths(),
                    [str(real_lib.resolve())],
                )


class CollectiveTorchCrossHostWorkspaceUnitTest(unittest.TestCase):
    """Exercise workspace admission without initializing CUDA or native kernels."""

    def _workspace(
        self,
        kind,
        *,
        world_size=8,
        same_host=False,
        peer_fabric="matching",
        bad_allocation=None,
        bad_allocation_dtype=None,
        peer_allocation_failure=False,
        missing_multicast=False,
        mapping_failure=False,
    ):
        group = MagicMock()
        group.size.return_value = world_size
        group.rank.return_value = 0
        fabric = (b"shared-nvlink-cluster", 7)
        props = SimpleNamespace(
            major=10,
            minor=3,
            uuid="rank-0",
            multi_processor_count=148,
        )
        symm = MagicMock()
        symm.get_backend.return_value = "CUDA"
        allocations, mappings, votes = [], [], []

        def allocate(size, **kwargs):
            tensor = MagicMock()
            elements = size if type(size) is int else size[0] * size[1]
            tensor.numel.return_value = elements
            tensor.dtype = kwargs["dtype"]
            tensor.element_size.return_value = {
                torch.uint8: 1,
                torch.bfloat16: 2,
                torch.int32: 4,
            }[tensor.dtype]
            allocations.append(tensor)
            return tensor

        def rendezvous(tensor, **_kwargs):
            mappings.append(tensor)
            if mapping_failure:
                raise RuntimeError("peer mapping failed")
            handle = MagicMock()
            handle.multicast_ptr = 0 if missing_multicast else 4096
            return handle

        def gather_metadata(output, local, **_kwargs):
            for rank in range(world_size):
                item = list(local)
                item[0] = "host-a" if same_host or rank < world_size // 2 else "host-b"
                item[1] = f"rank-{rank}"
                if rank == world_size - 1 and peer_fabric != "matching":
                    item[-1] = (
                        None if peer_fabric == "missing" else (b"other-cluster", 7)
                    )
                output[rank] = tuple(item)

        def agree(local_ok, *_args):
            votes.append(local_ok)
            return local_ok and not (peer_allocation_failure and len(votes) == 3)

        probe_count = 0

        def is_fabric(tensor):
            nonlocal probe_count
            index = probe_count
            probe_count += 1
            return index != bad_allocation and tensor.dtype != bad_allocation_dtype

        symm.empty.side_effect = allocate
        symm.rendezvous.side_effect = rendezvous
        nvml = MagicMock()
        nvml.NVML_P2P_STATUS_OK = 0
        nvml.nvmlDeviceGetP2PStatus.return_value = 0
        from rtp_llm.models_py.distributed import custom_tp_collectives

        with ExitStack() as stack:
            stack.enter_context(
                patch.dict(
                    sys.modules,
                    {
                        "torch.distributed._symmetric_memory": symm,
                        "pynvml": nvml,
                    },
                )
            )
            stack.enter_context(
                patch.object(
                    torch.distributed,
                    "_symmetric_memory",
                    symm,
                    create=True,
                )
            )
            for target, name, value in [
                (torch.cuda, "is_current_stream_capturing", False),
                (torch.cuda, "get_device_properties", props),
                (torch.cuda, "synchronize", None),
                (torch, "zeros", MagicMock()),
                (torch.distributed, "barrier", None),
                (custom_tp_collectives, "_nvlink_fabric", fabric),
                (custom_tp_collectives, "_load_push_rs_kernel", MagicMock()),
                (
                    custom_tp_collectives,
                    "_load_custom_ag_kernels",
                    (MagicMock(), MagicMock()),
                ),
            ]:
                stack.enter_context(patch.object(target, name, return_value=value))
            stack.enter_context(
                patch.object(
                    torch.distributed,
                    "all_gather_object",
                    side_effect=gather_metadata,
                )
            )
            stack.enter_context(
                patch.object(custom_tp_collectives, "_all_ready", side_effect=agree)
            )
            probe = stack.enter_context(
                patch.object(
                    custom_tp_collectives,
                    "_is_fabric_allocation",
                    side_effect=is_fabric,
                )
            )
            if kind == "rs":
                state = custom_tp_collectives.create_push_reduce_scatter(
                    group,
                    "cuda:0",
                    max_m=64,
                    n=7168,
                )
            else:
                state = custom_tp_collectives.create_custom_all_gather(
                    group,
                    "cuda:0",
                    max_m=64,
                    k=7168,
                    fp8=kind == "fp8_ag",
                )
        return SimpleNamespace(
            state=state,
            symm=symm,
            probe=probe,
            allocations=allocations,
            mappings=mappings,
            votes=votes,
        )

    def test_cross_host_nvlink_initializes_all_collectives(self):
        for kind in ("bf16_ag", "fp8_ag", "rs"):
            for world_size in (4, 8):
                with self.subTest(kind=kind, world_size=world_size):
                    result = self._workspace(kind, world_size=world_size)
                    self.assertIsNotNone(result.state)
                    expected = {"fp8_ag": 4, "bf16_ag": 3, "rs": 1}[kind]
                    self.assertEqual(result.probe.call_count, expected)
                    self.assertEqual(len(result.mappings), expected)
                    self.assertTrue(all(result.votes))

    def test_same_host_does_not_require_fabric_allocations(self):
        for kind in ("bf16_ag", "fp8_ag", "rs"):
            with self.subTest(kind=kind):
                result = self._workspace(
                    kind,
                    world_size=4,
                    same_host=True,
                    bad_allocation=0,
                )
                self.assertIsNotNone(result.state)
                result.probe.assert_not_called()

    def test_cross_host_rejects_missing_or_different_nvlink_domain(self):
        for kind in ("bf16_ag", "fp8_ag", "rs"):
            for fabric in ("missing", "different"):
                with self.subTest(kind=kind, fabric=fabric):
                    result = self._workspace(kind, peer_fabric=fabric)
                    self.assertIsNone(result.state)
                    result.symm.empty.assert_not_called()
                    result.symm.rendezvous.assert_not_called()

    def test_cross_host_rejects_non_fabric_allocation_before_rendezvous(self):
        for kind in ("bf16_ag", "fp8_ag", "rs"):
            with self.subTest(kind=kind):
                result = self._workspace(kind, bad_allocation=0)
                self.assertIsNone(result.state)
                result.probe.assert_called_once()
                result.symm.rendezvous.assert_not_called()
                self.assertFalse(result.votes[-1])

    def test_cross_host_fp8_checks_scale_allocation(self):
        result = self._workspace("fp8_ag", bad_allocation_dtype=torch.int32)
        self.assertIsNone(result.state)
        self.assertEqual(result.probe.call_count, 4)
        self.assertEqual(result.probe.call_args.args[0].dtype, torch.int32)
        result.symm.rendezvous.assert_not_called()

    def test_peer_allocation_failure_prevents_local_rendezvous(self):
        for kind in ("bf16_ag", "fp8_ag", "rs"):
            with self.subTest(kind=kind):
                result = self._workspace(kind, peer_allocation_failure=True)
                self.assertIsNone(result.state)
                result.symm.rendezvous.assert_not_called()

    def test_cross_host_allgather_requires_multicast_mapping(self):
        for kind in ("bf16_ag", "fp8_ag"):
            with self.subTest(kind=kind):
                result = self._workspace(kind, missing_multicast=True)
                self.assertIsNone(result.state)
                self.assertFalse(result.votes[-1])

    def test_cross_host_mapping_failure_does_not_enable_collective(self):
        for kind in ("bf16_ag", "fp8_ag", "rs"):
            with self.subTest(kind=kind):
                result = self._workspace(kind, mapping_failure=True)
                self.assertIsNone(result.state)
                self.assertFalse(result.votes[-1])


if __name__ == "__main__":
    unittest.main()
