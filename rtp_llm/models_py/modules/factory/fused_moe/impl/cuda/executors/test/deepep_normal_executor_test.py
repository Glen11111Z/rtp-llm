import random
import unittest
from typing import Dict, Tuple

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
    per_block_cast_to_fp8,
    per_token_cast_to_fp8,
    requant_weight_ue8m0,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    ExpertForwardPayload,
    ExpertTokensMetadata,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor import (
    DeepGemmHybridExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.test.fused_moe_executor_test_util import (
    generate_payload_and_weights,
    generate_ref_output,
)
from rtp_llm.ops import MoeConfig, ParallelismConfig
from rtp_llm.test.utils.numeric_util import calc_diff
from rtp_llm.utils.model_weight import W


class DeepGemmHybridExecutorTestBase:
    DP_SIZE = 4
    TP_SIZE = 1
    EP_SIZE = 4
    NUM_EXPERTS = 128
    MAX_GENERATE_BATCH_SIZE = 128
    HIDDEN_SIZE = 2048
    MOE_INTERMEDIATE_SIZE = 768
    DIFF_THRESHOLD = 0.003

    M = (MAX_GENERATE_BATCH_SIZE + TP_SIZE - 1) // TP_SIZE * EP_SIZE
    K = HIDDEN_SIZE
    N = MOE_INTERMEDIATE_SIZE * 2

    @classmethod
    def setUpClass(cls):
        cls._fixture_cache = {}

    @classmethod
    def tearDownClass(cls):
        cls._fixture_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def setUp(self):
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        random.seed(42)

    def _get_or_build_fixture(self, use_fp8: bool):
        cls = type(self)
        cached = cls._fixture_cache.get(use_fp8)
        if cached is not None:
            return cached

        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        random.seed(42)

        config = self._generate_config()
        payload, weights = generate_payload_and_weights(config)
        ref_output = generate_ref_output(config, payload, weights)
        num_local_experts = config.expert_num // config.ep_size
        torch_dtype = torch.float8_e4m3fn if use_fp8 else torch.bfloat16

        if use_fp8:
            if is_deep_gemm_e8m0_used():
                payload.expert_x_scale = torch.empty(
                    (num_local_experts, self.M, self.K // 128 // 4),
                    device="cuda",
                    dtype=torch.int,
                )
            else:
                payload.expert_x_scale = torch.empty(
                    (num_local_experts, self.M, self.K // 128),
                    device="cuda",
                    dtype=torch.float32,
                )
            weights[W.moe_s1] = torch.empty(
                (num_local_experts, self.N // 128, self.K // 128),
                device="cuda",
                dtype=torch.float32,
            )
            weights[W.moe_s2] = torch.empty(
                (num_local_experts, self.K // 128, self.N // 2 // 128),
                device="cuda",
                dtype=torch.float32,
            )
            new_expert_x = torch.zeros(
                (num_local_experts, self.M, self.K), device="cuda", dtype=torch_dtype
            )
            new_w1 = torch.zeros(
                (num_local_experts, self.N, self.K), device="cuda", dtype=torch_dtype
            )
            new_w2 = torch.zeros(
                (num_local_experts, self.K, self.N // 2),
                device="cuda",
                dtype=torch_dtype,
            )

            for i in range(num_local_experts):
                new_expert_x[i], payload.expert_x_scale[i] = (
                    sgl_per_token_group_quant_fp8(
                        payload.expert_x[i],
                        128,
                        column_major_scales=True,
                        scale_tma_aligned=True,
                        scale_ue8m0=is_deep_gemm_e8m0_used(),
                    )
                )
                new_w1[i], weights[W.moe_s1][i] = per_block_cast_to_fp8(
                    weights[W.moe_w1][i], use_ue8m0=False
                )
                new_w2[i], weights[W.moe_s2][i] = per_block_cast_to_fp8(
                    weights[W.moe_w2][i], use_ue8m0=False
                )
            if is_deep_gemm_e8m0_used():
                new_w1, weights[W.moe_s1] = requant_weight_ue8m0(
                    new_w1, weights[W.moe_s1]
                )
                new_w2, weights[W.moe_s2] = requant_weight_ue8m0(
                    new_w2, weights[W.moe_s2]
                )

            payload.expert_x = new_expert_x
            weights[W.moe_w1] = new_w1
            weights[W.moe_w2] = new_w2

        cached = (payload, weights, ref_output)
        cls._fixture_cache[use_fp8] = cached
        return cached

    def _generate_config(
        self, enable_cuda_graph: bool = False, force_contiguous: bool = False
    ) -> MoEConfigAdapter:
        model_config = ModelConfig()
        model_config.attn_config.head_num = 2
        model_config.attn_config.size_per_head = 128
        model_config.num_layers = 2
        model_config.max_seq_len = 2048
        model_config.vocab_size = 500000
        model_config.expert_num = self.NUM_EXPERTS
        model_config.moe_k = 8
        model_config.hidden_size = self.HIDDEN_SIZE
        model_config.moe_inter_size = self.MOE_INTERMEDIATE_SIZE

        parallelism_config = ParallelismConfig()
        parallelism_config.world_size = self.DP_SIZE * self.EP_SIZE
        parallelism_config.dp_size = self.DP_SIZE
        parallelism_config.tp_size = self.TP_SIZE
        parallelism_config.ep_size = self.EP_SIZE
        parallelism_config.dp_rank = 0
        parallelism_config.tp_rank = 0
        parallelism_config.ep_rank = 0
        parallelism_config.world_rank = 0
        parallelism_config.local_world_size = 1

        moe_config = MoeConfig()
        moe_config.ll_num_max_token = self.MAX_GENERATE_BATCH_SIZE
        if force_contiguous:
            moe_config.masked_max_token_num = 0
        return MoEConfigAdapter(
            model_config=model_config,
            parallelism_config=parallelism_config,
            moe_config=moe_config,
            enable_cuda_graph=enable_cuda_graph,
        )

    def _run_deepep_normal_executor(
        self,
        use_fp8: bool = True,
        empty_local_experts: bool = False,
        enable_cuda_graph: bool = False,
        cpu_only_expert_num_tokens: bool = False,
    ):
        # generate config and reuse read-only class-level payload/weights/ref
        config = self._generate_config(
            enable_cuda_graph=enable_cuda_graph,
            # CPU-only counts are a contiguous-path contract; the masked
            # path has always required the device-side count tensor.
            force_contiguous=empty_local_experts or cpu_only_expert_num_tokens,
        )
        base_payload, base_weights, ref_output = self._get_or_build_fixture(use_fp8)
        weights = dict(base_weights)
        base_counts = base_payload.expert_tokens_meta.expert_num_tokens
        base_counts_cpu = list(base_payload.expert_tokens_meta.expert_num_tokens_cpu)

        executor = DeepGemmHybridExecutor(
            config,
            FusedMoEQuantConfig(
                quant_dtype=torch.float8_e4m3fn if use_fp8 else None,
                per_act_token_quant=False,
                per_out_ch_quant=False,
                block_shape=[128, 128] if use_fp8 else None,
            ),
            weights,
        )
        if empty_local_experts:
            assert base_counts is not None
            empty_counts = torch.zeros_like(base_counts)
            payload = ExpertForwardPayload(
                expert_x=base_payload.expert_x.flatten(0, 1).clone(),
                expert_x_scale=(
                    base_payload.expert_x_scale.flatten(0, 1).clone()
                    if base_payload.expert_x_scale is not None
                    else None
                ),
                expert_x_origin_dtype=base_payload.expert_x_origin_dtype,
                expert_topk_ids=torch.full_like(
                    base_payload.expert_topk_ids.flatten(0, 1), -1
                ),
                expert_topk_weights=torch.zeros_like(
                    base_payload.expert_topk_weights.flatten(0, 1)
                ),
                expert_tokens_meta=ExpertTokensMetadata(
                    expert_num_tokens=empty_counts,
                    expert_num_tokens_cpu=[0] * empty_counts.numel(),
                ),
            )

            combine_payload = self._execute(
                executor, payload, enable_cuda_graph=enable_cuda_graph
            )
            self.assertEqual(
                combine_payload.fused_expert_output.shape, payload.expert_x.shape
            )
            self.assertEqual(
                torch.count_nonzero(combine_payload.fused_expert_output).item(), 0
            )
            return

        expert_num_tokens = base_counts.clone()
        payload = ExpertForwardPayload(
            expert_x=torch.cat(
                [
                    base_payload.expert_x[i, :num_token]
                    for i, num_token in enumerate(base_counts_cpu)
                ],
                dim=0,
            ),
            expert_x_scale=(
                torch.cat(
                    [
                        base_payload.expert_x_scale[i, :num_token]
                        for i, num_token in enumerate(base_counts_cpu)
                    ],
                    dim=0,
                )
                if use_fp8
                else None
            ),
            expert_x_origin_dtype=base_payload.expert_x_origin_dtype,
            expert_topk_ids=torch.cat(
                [
                    base_payload.expert_topk_ids[i, :num_token]
                    for i, num_token in enumerate(base_counts_cpu)
                ],
                dim=0,
            ),
            expert_topk_weights=torch.cat(
                [
                    base_payload.expert_topk_weights[i, :num_token]
                    for i, num_token in enumerate(base_counts_cpu)
                ],
                dim=0,
            ),
            expert_tokens_meta=ExpertTokensMetadata(
                expert_num_tokens=(
                    None if cpu_only_expert_num_tokens else expert_num_tokens
                ),
                expert_num_tokens_cpu=base_counts_cpu,
            ),
        )
        if cpu_only_expert_num_tokens:
            self.assertIsNotNone(payload.expert_tokens_meta.expert_num_tokens_cpu)
        combine_payload = self._execute(
            executor, payload, enable_cuda_graph=enable_cuda_graph
        )
        token_idx = 0
        for i, num_token in enumerate(base_counts_cpu):
            diff = calc_diff(
                combine_payload.fused_expert_output[token_idx : token_idx + num_token],
                ref_output[i, :num_token],
            )
            token_idx += num_token
            assert diff < self.DIFF_THRESHOLD

    def _execute(
        self,
        executor: DeepGemmHybridExecutor,
        payload,
        enable_cuda_graph: bool,
    ):
        if not enable_cuda_graph:
            return executor.execute(payload, "silu", None, None, False, None)

        # Warm every JIT path before capture, then validate the exact executor
        # path used by CUDA Graph serving can be captured and replayed.
        executor.execute(payload, "silu", None, None, False, None)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            combine_payload = executor.execute(payload, "silu", None, None, False, None)
        graph.replay()
        torch.cuda.synchronize()
        return combine_payload

    def test_deepep_normal_executor(self):
        self._run_deepep_normal_executor()

    def test_empty_local_experts_eager(self):
        self._run_deepep_normal_executor(empty_local_experts=True)

    def test_cpu_only_expert_num_tokens_eager(self):
        self._run_deepep_normal_executor(cpu_only_expert_num_tokens=True)


class DeepGemmHybridExecutorQwen35ShapeTestBase(DeepGemmHybridExecutorTestBase):
    TP_SIZE = 1
    EP_SIZE = 4
    NUM_EXPERTS = 256
    MAX_GENERATE_BATCH_SIZE = 1
    HIDDEN_SIZE = 3072
    MOE_INTERMEDIATE_SIZE = 1024
    DIFF_THRESHOLD = 0.005

    M = (MAX_GENERATE_BATCH_SIZE + TP_SIZE - 1) // TP_SIZE * EP_SIZE
    K = HIDDEN_SIZE
    N = MOE_INTERMEDIATE_SIZE * 2


class DeepGemmHybridExecutorTest(DeepGemmHybridExecutorTestBase, unittest.TestCase):
    pass


class DeepGemmHybridExecutorQwen35ShapeTest(
    DeepGemmHybridExecutorQwen35ShapeTestBase, unittest.TestCase
):
    pass


if __name__ == "__main__":
    unittest.main()
