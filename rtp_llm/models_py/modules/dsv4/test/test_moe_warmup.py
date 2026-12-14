import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    MegaMoeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_se import (
    MegaMoeSEExecutor,
)


class MoeWarmupTest(unittest.TestCase):
    def test_direct_executor_contract_and_collective_order(self):
        for strategy, executor_type in (
            ("mega_moe", MegaMoeExecutor),
            ("mega_moe_se", MegaMoeSEExecutor),
        ):
            for distributed in (False, True):
                with self.subTest(strategy=strategy, distributed=distributed):
                    executor = executor_type.__new__(executor_type)
                    torch.nn.Module.__init__(executor)
                    executor.cfg = SimpleNamespace(
                        dim=8,
                        n_activated_experts=4,
                        n_routed_experts=4,
                        physical_expert_num=6,
                        local_expert_start=3,
                        local_expert_end=6,
                    )
                    model = DeepSeekV4Model.__new__(DeepSeekV4Model)
                    torch.nn.Module.__init__(model)
                    model.v4 = SimpleNamespace(
                        layers=[
                            SimpleNamespace(
                                ffn=SimpleNamespace(
                                    strategy_name=strategy,
                                    fused_moe=SimpleNamespace(fused_experts=executor),
                                )
                            )
                        ]
                    )
                    events = []
                    with (
                        mock.patch.object(dist, "is_available", return_value=True),
                        mock.patch.object(
                            dist, "is_initialized", return_value=distributed
                        ),
                        mock.patch.object(
                            dist,
                            "barrier",
                            side_effect=lambda: events.append("barrier"),
                        ),
                        mock.patch.object(
                            torch.cuda,
                            "synchronize",
                            side_effect=lambda: events.append("synchronize"),
                        ),
                        mock.patch.object(
                            executor, "forward", autospec=True
                        ) as forward,
                    ):
                        forward.side_effect = lambda *args, **kwargs: events.append(
                            "launch"
                        )
                        model._warmup_mega_moe("cpu")

                    forward.assert_called_once()
                    x, weights, indices = forward.call_args.args
                    self.assertEqual(forward.call_args.kwargs, {"expert_load": None})
                    self.assertEqual(x.shape, (1, 8))
                    self.assertEqual(x.dtype, torch.bfloat16)
                    self.assertEqual(x.count_nonzero().item(), 0)
                    self.assertEqual(weights.dtype, torch.float32)
                    self.assertEqual(weights.tolist(), [[1.0, 0.0, 0.0, 0.0]])
                    self.assertEqual(indices.dtype, torch.int64)
                    self.assertTrue(indices.is_contiguous())
                    self.assertEqual(indices.tolist(), [[3, 4, 5, 3]])
                    self.assertEqual(
                        events,
                        (
                            ["barrier", "launch", "synchronize", "barrier"]
                            if distributed
                            else ["launch", "synchronize"]
                        ),
                    )

    def test_other_strategies_skip_executor_and_synchronization(self):
        model = DeepSeekV4Model.__new__(DeepSeekV4Model)
        torch.nn.Module.__init__(model)
        model.v4 = SimpleNamespace(
            layers=[SimpleNamespace(ffn=SimpleNamespace(strategy_name="local_loop"))]
        )
        with (
            mock.patch.object(dist, "barrier") as barrier,
            mock.patch.object(torch.cuda, "synchronize") as synchronize,
        ):
            model._warmup_mega_moe("cpu")
        barrier.assert_not_called()
        synchronize.assert_not_called()


class Dsv4Fp8MqaLogitsWarmupTest(unittest.TestCase):
    def test_fp8_mqa_logits_warmup_respects_runtime_support_predicate(self):
        from rtp_llm.models_py.modules.dsv4 import (
            dsv4_kernel_jit_warmup as warmup_module,
        )
        from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as score_mod

        shapes = {
            (6, 128): {"name": "unsupported_heads"},
            (64, 128): {"name": "supported_heads"},
        }
        launched = []

        with (
            mock.patch.object(
                warmup_module, "model_warm_up_enabled", return_value=True
            ),
            mock.patch.object(warmup_module, "_is_cuda_device", return_value=True),
            mock.patch.object(warmup_module, "_assert_not_capturing"),
            mock.patch.object(warmup_module, "_dist_rank", return_value=0),
            mock.patch.object(warmup_module, "_sync_cuda"),
            mock.patch.object(warmup_module, "_release_cuda_cache"),
            mock.patch.object(
                warmup_module,
                "_run_deepgemm_warmup_launches_serialized",
                side_effect=lambda _label, fn: fn(),
            ),
            mock.patch.object(
                warmup_module,
                "_step_warmup",
                side_effect=lambda kind, k, *_a, **_kw: launched.append((kind, k)),
            ),
        ):
            try:
                # Non-restored >=2.8.1 wheel on SM100 uses Triton fallback at runtime,
                # so JIT warmup must not launch DeepGEMM fp8_mqa_logits.
                non_restored = SimpleNamespace(fp8_mqa_logits=mock.Mock())
                warmup_module._WARMED_KEYS["fp8_mqa_logits"].clear()
                with (
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 0)
                    ),
                    mock.patch.multiple(
                        score_mod,
                        _deep_gemm=non_restored,
                        _HAS_DEEP_GEMM_MQA=True,
                        _DEEP_GEMM_SM100_LEGACY_OK=False,
                    ),
                ):
                    warmup_module._run_warmup_entry(
                        "fp8_mqa_logits", shapes, device=torch.device("cuda")
                    )
                self.assertEqual(launched, [])

                # Restored wheel on SM100 and SM103 warms only valid group-128 head counts.
                restored = SimpleNamespace(
                    fp8_mqa_logits=mock.Mock(),
                    get_legacy_paged_mqa_logits_metadata=mock.Mock(),
                )
                for cc in ((10, 0), (10, 3)):
                    launched.clear()
                    warmup_module._WARMED_KEYS["fp8_mqa_logits"].clear()
                    with (
                        self.subTest(cc=cc),
                        mock.patch.object(
                            torch.cuda, "get_device_capability", return_value=cc
                        ),
                        mock.patch.multiple(
                            score_mod,
                            _deep_gemm=restored,
                            _HAS_DEEP_GEMM_MQA=True,
                            _DEEP_GEMM_SM100_LEGACY_OK=False,
                        ),
                    ):
                        warmup_module._run_warmup_entry(
                            "fp8_mqa_logits", shapes, device=torch.device("cuda")
                        )
                    self.assertEqual(launched, [("fp8_mqa_logits", (64, 128))])

                # Restored wheel on unsupported GPUs falls back to Triton at runtime and skips warmup.
                launched.clear()
                warmup_module._WARMED_KEYS["fp8_mqa_logits"].clear()
                with (
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(12, 0)
                    ),
                    mock.patch.multiple(
                        score_mod,
                        _deep_gemm=restored,
                        _HAS_DEEP_GEMM_MQA=True,
                        _DEEP_GEMM_SM100_LEGACY_OK=False,
                    ),
                ):
                    warmup_module._run_warmup_entry(
                        "fp8_mqa_logits", shapes, device=torch.device("cuda")
                    )
                self.assertEqual(launched, [])

                # Invalid head counts alone must also skip warmup without launching.
                launched.clear()
                warmup_module._WARMED_KEYS["fp8_mqa_logits"].clear()
                with (
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 0)
                    ),
                    mock.patch.multiple(
                        score_mod,
                        _deep_gemm=restored,
                        _HAS_DEEP_GEMM_MQA=True,
                        _DEEP_GEMM_SM100_LEGACY_OK=False,
                    ),
                ):
                    warmup_module._run_warmup_entry(
                        "fp8_mqa_logits",
                        {(6, 128): {"name": "unsupported_heads"}},
                        device=torch.device("cuda"),
                    )
                self.assertEqual(launched, [])
            finally:
                warmup_module._WARMED_KEYS["fp8_mqa_logits"].clear()


if __name__ == "__main__":
    unittest.main()
