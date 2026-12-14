# type: ignore
import logging
import os

import torch
import torch.distributed
import torch.multiprocessing as mp

from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.models_py.distributed.collective_torch import (
    destroy_distributed_environment,
    init_distributed_environment,
)
from rtp_llm.models_py.distributed.deepep_wrapper import (
    DeepEPWrapper,
    init_deepep_wrapper,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.deepep_low_latency_router import (
    DeepEpLowLatencyRouter,
)
from rtp_llm.ops import MoeConfig, NcclCommConfig, ParallelismConfig, RuntimeConfig
from rtp_llm.test.utils.numeric_util import per_token_cast_back
from rtp_llm.test.utils.port_util import PortManager

NUM_TOKEN_PER_RANK = 64
HIDDEN_SIZE = 7168
TOPK = 8
NUM_EXPERTS = 128


def _init_distributed_and_wrapper(
    parallelism_config: ParallelismConfig, nccl_port: int
):
    # set env
    world_size = parallelism_config.world_size
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world_size))
    # init params
    model_config = ModelConfig()
    model_config.attn_config.head_num = 2
    model_config.attn_config.size_per_head = 128
    model_config.num_layers = 2
    model_config.max_seq_len = 2048
    model_config.vocab_size = 500000
    model_config.moe_k = TOPK
    model_config.expert_num = NUM_EXPERTS
    model_config.hidden_size = HIDDEN_SIZE

    base_port = nccl_port + 11
    nccl_comm_config = NcclCommConfig(
        nccl_ip="127.0.0.1",
        tp_nccl_port=base_port - 2,
        dp_tp_nccl_port=base_port - 10,
        ffn_tp_nccl_port=base_port - 5,
    )

    moe_config = MoeConfig()
    moe_config.use_deepep_low_latency = True
    moe_config.use_deepep_internode = False

    runtime_config = RuntimeConfig()
    runtime_config.max_generate_batch_size = NUM_TOKEN_PER_RANK
    moe_config.ll_num_max_token = NUM_TOKEN_PER_RANK
    config = MoEConfigAdapter(
        model_config=model_config,
        parallelism_config=parallelism_config,
        moe_config=moe_config,
    )

    torch.cuda.set_device(parallelism_config.local_rank)
    torch.set_default_device(f"cuda:{parallelism_config.local_rank}")
    init_distributed_environment(
        parallelism_config=parallelism_config,
        nccl_comm_config=nccl_comm_config,
        nccl_init_port=base_port - 11,
        backend="nccl",
        timeout=60,
    )

    py_env = PyEnvConfigs()
    py_env.parallelism_config = parallelism_config
    py_env.moe_config = moe_config
    py_env.runtime_config = runtime_config
    py_env.concurrency_config.concurrency_limit = NUM_TOKEN_PER_RANK
    engine_config = EngineConfig(
        parallelism_config=py_env.parallelism_config,
        runtime_config=py_env.runtime_config,
        nccl_comm_config=nccl_comm_config,
        server_config=py_env.server_config,
        pd_sep_config=py_env.pd_separation_config,
        concurrency_config=py_env.concurrency_config,
        fmha_config=py_env.fmha_config,
        kv_cache_config=py_env.kv_cache_config,
        profiling_debug_logging_config=py_env.profiling_debug_logging_config,
        hw_kernel_config=py_env.py_hw_kernel_config,
        moe_config=py_env.moe_config,
        sp_config=py_env.sp_config,
        cache_store_config=py_env.cache_store_config,
        misc_config=py_env.misc_config.misc_config,
        arpc_config=py_env.arpc_config,
        grpc_config=py_env.grpc_config,
        dash_sc_grpc_config=py_env.dash_sc_grpc_config,
        grammar_config=py_env.grammar_config,
        load_config=py_env.load_config,
    )
    init_deepep_wrapper(engine_config, model_config)

    return config


def _create_router(config: MoEConfigAdapter, use_fp8: bool) -> DeepEpLowLatencyRouter:
    return DeepEpLowLatencyRouter(
        config,
        FusedMoEQuantConfig(
            quant_dtype=torch.float8_e4m3fn if use_fp8 else None,
            per_act_token_quant=False,
            per_out_ch_quant=False,
            block_shape=[128, 128] if use_fp8 else None,
        ),
    )


def _destroy_distributed_and_wrapper():
    DeepEPWrapper.reset()
    destroy_distributed_environment()


def _run_deepep_low_latency_router_test(
    rank: int, parallelism_config: ParallelismConfig, nccl_port: int
):
    config = _init_distributed_and_wrapper(parallelism_config, nccl_port)
    try:
        # construct shared read-only test inputs and reference outputs once per tp_size
        torch.manual_seed(42 + parallelism_config.pp_rank)
        torch.cuda.manual_seed(42 + parallelism_config.pp_rank)
        ep_size = config.ep_size
        ep_rank = config.ep_rank
        dp_size = config.dp_size
        dp_rank = config.dp_rank
        num_experts = config.expert_num
        hidden_size = config.hidden_size
        num_topk = config.moe_k
        num_token_per_rank = config.ll_num_max_token
        int_mask = (2**32) - 1

        hidden_states = torch.randn((dp_size, num_token_per_rank, hidden_size)).to(
            torch.bfloat16
        )
        hidden_states[:, :, :128] = (
            torch.arange(dp_size * num_token_per_rank, dtype=torch.bfloat16)
            .view(dp_size, num_token_per_rank, 1)
            .repeat(1, 1, 128)
            .cuda()
        )
        if parallelism_config.pp_size > 1:
            hidden_states[:, :, :128] += parallelism_config.pp_rank * 128
        topk_ids = torch.rand(dp_size, num_token_per_rank, num_experts).topk(
            num_topk, dim=-1, largest=True
        )[1]
        topk_weights = (
            torch.ones((dp_size, num_token_per_rank, num_topk)).to(torch.float32)
            / num_topk
        )

        assert num_experts % ep_size == 0
        num_local_experts = num_experts // ep_size

        ref_recv_x = None
        ref_recv_count = None

        for use_fp8 in (True, False):
            router = _create_router(config, use_fp8)
            if ref_recv_x is None:
                num_max_tokens = router._ll_num_max_token_per_rank * ep_size
                ref_recv_x = (
                    torch.zeros((num_local_experts, num_max_tokens, hidden_size))
                    .to(torch.bfloat16)
                    .cuda()
                )
                ref_recv_count = torch.zeros(
                    (num_local_experts), dtype=torch.int32
                ).cuda()
                for local_expert_id in range(num_local_experts):
                    expert_id = ep_rank * num_local_experts + local_expert_id
                    expert_mask = (topk_ids == expert_id).any(dim=-1)
                    num_selected_tokens = expert_mask.sum()
                    ref_recv_x[local_expert_id, :num_selected_tokens] = hidden_states[
                        expert_mask
                    ]
                    ref_recv_count[local_expert_id] = num_selected_tokens

            # router prepare
            payload = router.prepare(
                hidden_states[dp_rank],
                None,
                None,
                topk_weights[dp_rank],
                topk_ids[dp_rank],
            )
            # quant back to bfloat16 if use_fp8
            num_expert_recv_tokens = payload.expert_tokens_meta.expert_num_tokens
            if use_fp8 and payload.expert_x_scale is not None:
                recv_x = torch.zeros(
                    payload.expert_x.size(), dtype=torch.bfloat16
                ).cuda()
                for local_expert_id in range(num_local_experts):
                    recv_x[local_expert_id] = per_token_cast_back(
                        payload.expert_x[local_expert_id],
                        payload.expert_x_scale[local_expert_id].contiguous(),
                    )
            else:
                recv_x = payload.expert_x

            # permute recv_x (batch D2H layout range transfer once instead of per-rank .item())
            permuted_recv_x = torch.zeros_like(recv_x)
            layout_ranges = router.handle[1].cpu().tolist()
            for local_expert_id in range(num_local_experts):
                current_start_idx = 0
                recv_src_info = router.handle[0][local_expert_id]
                recv_layout_range = layout_ranges[local_expert_id]
                for j in range(ep_size):
                    packed = recv_layout_range[j]
                    begin_idx = packed >> 32
                    count = packed & int_mask
                    sorted_indices_per_rank = torch.argsort(
                        recv_src_info[begin_idx : begin_idx + count]
                    )
                    permuted_recv_x[
                        local_expert_id, current_start_idx : current_start_idx + count
                    ] = recv_x[local_expert_id, begin_idx + sorted_indices_per_rank]
                    current_start_idx += count

            torch.testing.assert_close(
                ref_recv_x[:, :, :128],
                permuted_recv_x[:, :, :128],
                atol=1e-2,
                rtol=1e-1,
            )
            torch.testing.assert_close(
                ref_recv_count, num_expert_recv_tokens, atol=1e-8, rtol=1e-8
            )
            # pass num_token_per_rank to finalize for gather
            extra_finalize_args = {"original_num_tokens": num_token_per_rank}
            # router finalize
            combined_x = router.finalize(
                CombineForwardPayload(fused_expert_output=recv_x),
                payload.expert_topk_weights,
                payload.expert_topk_ids,
                False,
                extra_finalize_args,
            )
            torch.testing.assert_close(
                hidden_states[dp_rank, :, :128],
                combined_x[:, :128],
                atol=1e-2,
                rtol=1e-1,
            )
            del router
    finally:
        _destroy_distributed_and_wrapper()


def _spawn_wrapper(
    rank: int,
    world_size: int,
    test_tp_size: int,
    nccl_port: int,
    pp_size: int = 1,
):
    """Wrapper function for mp.spawn that calculates parallelism config."""
    ep_size = world_size // pp_size
    dp_size = ep_size // test_tp_size

    # Calculate parallelism config for this rank
    parallelism_config = ParallelismConfig()
    parallelism_config.pp_size = pp_size
    parallelism_config.pp_rank = rank // ep_size
    parallelism_config.tp_size = test_tp_size
    parallelism_config.tp_rank = rank % test_tp_size
    parallelism_config.ep_size = ep_size
    parallelism_config.ep_rank = rank % ep_size
    parallelism_config.dp_size = dp_size
    parallelism_config.dp_rank = (rank // test_tp_size) % dp_size
    parallelism_config.local_rank = rank
    parallelism_config.world_size = world_size
    parallelism_config.world_rank = rank
    parallelism_config.local_world_size = world_size
    _run_deepep_low_latency_router_test(rank, parallelism_config, nccl_port)


def test_deepep_low_latency_router():
    world_size = int(os.environ.get("GPU_COUNT", "2"))
    pp_size = int(os.environ.get("TEST_PP_SIZE", "1"))
    test_tp_sizes = [1, 2]

    port_manager = PortManager()
    ports, locks = port_manager.get_consecutive_ports(12 * len(test_tp_sizes))
    try:
        for idx, test_tp_size in enumerate(test_tp_sizes):
            nccl_port = ports[idx * 12]
            logging.info(
                f"test_deepep_low_latency_router: test_tp_size: {test_tp_size}, world_size: {world_size}"
            )
            mp.spawn(  # pyright: ignore[reportPrivateImportUsage]
                _spawn_wrapper,
                args=(world_size, test_tp_size, nccl_port, pp_size),
                nprocs=world_size,
                join=True,
            )
    finally:
        # Release locks after all tests complete
        for lock in locks:
            lock.__exit__(None, None, None)


if __name__ == "__main__":
    test_deepep_low_latency_router()
