load("//rtp_llm/test/smoke:defs.bzl", "custom_smoke_test", "smoke_test")

def h20_oss_suites():
    # H20 (SM9x) — Architecture-grouped suites
    # ============================================================================

    # H20 MLA (GLM-5)
    #
    # The deleted DeepSeek V2/V3.2 cases were the only MLA carriers of the flags
    # below. Coverage after this PR:
    #   --enable_cuda_graph 1 / --decode_capture_config   still covered on H20 by
    #   --reuse_cache 1                                   the dense/MoE suites in
    #                                                     this file; lost only for
    #                                                     the MLA kernel path.
    #   --absorb_opt_len 1       MLA absorb path          no carrier left
    #   --redundant_expert 24    non-zero EPLB redundancy no carrier left
    #   --hack_layer_num 1       truncated-layer load     no carrier left
    # The internal cuda13 DSv4 suites exercise graph capture and cache reuse on
    # SM100, but that is not an equivalent substitute for the MLA gap: SM100 and
    # SM9x take different MLA/DeepGEMM kernel paths.
    #
    # Follow-up: issue #1342 (owner: wangyin.yx). Fold these flags onto the
    # retained glm5 task_info, same DeepSeekV2 implementation.
    native.test_suite(
        name = "smoke_h20_mla",
        tests = [
            # Cold start (--warm_up 0) plus DeepEP init can exceed the default
            # 5s KV load deadline (load_cache_timeout_ms); the first PD request
            # then fails with CACHE_STORE_LOAD_BUFFER_TIMEOUT. Use the same 120s
            # deadline as other PD smokes instead of hiding the cold start via warm-up.
            smoke_test(
                name = "mla_cp_pd",
                task_info = "data/model/glm5/glm_5_fp8_q_r_h20_cp.json",
                smoke_args = {
                    "prefill": "--fp8_kv_cache 1 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --role_type PREFILL --seq_size_per_block 64 --dp_size 1 --tp_size 2 --ep_size 2 --world_size 2 --warm_up 0 --use_deepep_moe 1 --use_deepep_low_latency 0 --cp_rotate_method ALL_GATHER --use_all_gather=0",
                    "decode": "--fp8_kv_cache 1 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --role_type DECODE --seq_size_per_block 64 --ep_size 2 --dp_size 2 --world_size 2 --warm_up 0 --use_deepep_moe 1 --use_deepep_low_latency 1 --cp_rotate_method PREFILL_CP --use_all_gather=0",
                },
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "mla_pure_cp_pd",
                task_info = "data/model/glm5/glm_5_fp8_q_r_h20_cp.json",
                smoke_args = {
                    "prefill": "--fp8_kv_cache 1 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --role_type PREFILL --seq_size_per_block 64 --dp_size 1 --tp_size 2 --ep_size 2 --world_size 2 --warm_up 0 --use_deepep_moe 0 --use_all_gather 1 --moe_strategy fp8_per_block_pure_cp --cp_rotate_method ALL_GATHER",
                    "decode": "--fp8_kv_cache 1 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --role_type DECODE --seq_size_per_block 64 --ep_size 2 --dp_size 2 --world_size 2 --warm_up 0 --use_deepep_moe 1 --use_deepep_low_latency 1 --cp_rotate_method PREFILL_CP --use_all_gather 0",
                },
                gpu_type = ["H20_CU13"],
            ),
        ],
    )

    # H20 MoE (Qwen3-30B-A3B)
    native.test_suite(
        name = "smoke_h20_moe",
        tests = [
            # Single-request and two-request layouts both require graph replay;
            # their 32-token golden generations also exercise prompt-KV writes.
            smoke_test(
                name = "moe_generation_prefill_cuda_graph",
                task_info = "data/model/qwen3_moe/q_r_30b_generation_prefill_cuda_graph.json",
                smoke_args = "--moe_strategy fp8_per_block_no_dp_masked --quantization FP8_PER_BLOCK --warm_up 0 --act_type BF16 --tp_size 1 --dp_size 1 --ep_size 1 --world_size 1 --use_all_gather 1 --use_deepep_moe 0 --reserver_runtime_mem_mb 16005 --seq_size_per_block 64 --test_block_num 1000 --concurrency_limit 2 --max_context_batch_size 2 --reuse_cache 0 --enable_cuda_graph 1 --decode_capture_config '1,2' --generation_prefill_cuda_graph_max_requests 2 --generation_prefill_capture_config '64'",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "moe_masked_fp8_tp2",
                task_info = "data/model/qwen3_moe/q_r_30b_py_masked_without_deepep_tp2.json",
                smoke_args = "--moe_strategy fp8_per_block_no_dp_masked --quantization FP8_PER_BLOCK --warm_up 0 --act_type BF16 --tp_size 2 --world_size 2 --reserver_runtime_mem_mb 16005 --seq_size_per_block 64 --concurrency_limit 64",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "moe_pure_dp_fp8_dp2",
                task_info = "data/model/qwen3_moe/q_r_30b_py_pure_dp_tp1_dp2.json",
                smoke_args = "--moe_strategy fp8_per_block_pure_dp --quantization FP8_PER_BLOCK --warm_up 0 --act_type BF16 --tp_size 1 --dp_size 2 --ep_size 2 --world_size 2 --use_deepep_moe 0 --use_all_gather 1 --reserver_runtime_mem_mb 16005 --seq_size_per_block 64 --concurrency_limit 64",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "moe_w4a8_int4",
                task_info = "data/model/qwen3_moe/q_r_30b_py_w4a8_int4_ptpc.json",
                smoke_args = "--quantization W4A8_INT4_PER_CHANNEL --warm_up 0 --act_type BF16 --reserver_runtime_mem_mb 16005 --seq_size_per_block 64 --concurrency_limit 64",
                gpu_type = ["H20_CU13"],
            ),
# REMOVED: moe_deepep_continuous_dp2 (DeepEP-dedicated H20 smoke)
# Reason: DeepEP dispatch is covered by the unit tests instead of a standing
# smoke case: //rtp_llm/models_py/distributed/test:deepep_test (normal /
# low-latency / expert alignment on 2xH20) plus the DeepEP auto-configuration
# matrix in rtp_llm/test/auto_configure_deepep_test.py.
# REMOVED: moe_deepep_ll_tp2 (DeepEP-dedicated H20 smoke)
# Reason: DeepEP dispatch is covered by the unit tests instead of a standing
# smoke case: //rtp_llm/models_py/distributed/test:deepep_test (normal /
# low-latency / expert alignment on 2xH20) plus the DeepEP auto-configuration
# matrix in rtp_llm/test/auto_configure_deepep_test.py.
# REMOVED: moe_deepep_normal_tp2 (DeepEP-dedicated H20 smoke)
# Reason: DeepEP dispatch is covered by the unit tests instead of a standing
# smoke case: //rtp_llm/models_py/distributed/test:deepep_test (normal /
# low-latency / expert alignment on 2xH20) plus the DeepEP auto-configuration
# matrix in rtp_llm/test/auto_configure_deepep_test.py.
            smoke_test(
                name = "moe_cp_pd",
                task_info = "data/model/qwen3_moe/q_r_30b_fp8_py_cp2.json",
                smoke_args = {
                    "prefill": "--act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --role_type PREFILL --seq_size_per_block 64 --dp_size 1 --tp_size 2 --ep_size 2 --world_size 2 --warm_up 0 --use_deepep_moe 1 --use_deepep_low_latency 0 --cp_rotate_method ALL_GATHER",
                    "decode": "--act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --role_type DECODE --seq_size_per_block 64 --ep_size 2 --dp_size 2 --world_size 2 --warm_up 0 --use_deepep_moe 1 --use_deepep_low_latency 1 --cp_rotate_method PREFILL_CP",
                },
                gpu_type = ["H20_CU13"],
            ),
        ],
    )

    # H20 Dense (Qwen2.5/Qwen3 dense)
    native.test_suite(
        name = "smoke_h20_dense",
        tests = [
            smoke_test(
                name = "dense_generation_prefill_cuda_graph",
                task_info = "data/model/qwen25/q_r_generation_prefill_cuda_graph.json",
                smoke_args = "--act_type BF16 --warm_up 0 --seq_size_per_block 64 --test_block_num 1000 --concurrency_limit 5 --max_context_batch_size 5 --reuse_cache 0 --enable_cuda_graph 1 --decode_capture_config '1' --generation_prefill_cuda_graph_max_requests 5 --generation_prefill_capture_config '64,256'",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "dense_fp8kv_cudagraph",
                task_info = "data/model/qwen25/q_r_new_model_py_fp8_kv_cache_cudagraph.json",
                smoke_args = "--warm_up 0 --seq_size_per_block 64 --act_type BF16 --test_block_num 1000 --fp8_kv_cache 1 --enable_cuda_graph 1  --disable_flashinfer_native 1",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "dense_fp8_prequant_tp2",
                task_info = "data/model/qwen3/q_r_block_fp8.json",
                smoke_args = "--disable_flashinfer_native 1 --act_type BF16 --reserver_runtime_mem_mb 8192 --tp_size 2 --warm_up 0",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "dense_fp8pb_dynamic",
                task_info = "data/model/qwen3/q_r_h20.json",
                # The existing 497-token prompt exercises eight 64-token prefill chunks.
                smoke_args = "--disable_flashinfer_native 1 --quantization FP8_PER_BLOCK --act_type BF16 --warm_up 0 --seq_size_per_block 64 --prefill_chunk_size 64",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "dense_pdfusion_ratio_prompt_batch_alternation",
                task_info = "data/model/qwen25/q_r_pdfusion_ratio_prompt_batch.json",
                smoke_args = "--warm_up 0 --seq_size_per_block 64 --act_type BF16 --disable_flashinfer_native 1 --tp_size 1 --dp_size 2 --world_size 2 --pdfusion_scheduler_mode ratio --decode_prefill_ratio 3",
                gpu_type = ["H20_CU13"],
                concurrency_test = True,
            ),
        ],
    )

    # H20 Grammar heavy suite — 35B-MoE MTP/PD/reasoning.
    native.test_suite(
        name = "smoke_h20_grammar_heavy",
        tests = [
            # PD + MTP + grammar + reasoning — highest-risk axis stack.
            smoke_test(
                name = "qwen35_grammar_pd_mtp_reasoning",
                task_info = "data/model/qwen35/q_r_mtp_grammar_reasoning.json",
                smoke_args = {
                    "prefill": "--act_type BF16 --warm_up 0 --seq_size_per_block 2048 --role_type PREFILL --cache_store_rdma_mode 0 --use_local 1 --tp_size 1 --max_seq_len 12800 --reserver_runtime_mem_mb 10000 --sp_model_type qwen35_moe_mtp --gen_num_per_cycle 4 --sp_type eagle --sp_checkpoint_path /mnt/nas1/hf/Qwen3.5-35B-A3B-FP8 --sp_act_type bf16 --think_mode 1",
                    "decode": "--load_cache_timeout_ms 120000 --act_type BF16 --warm_up 0 --seq_size_per_block 2048 --role_type DECODE --cache_store_rdma_mode 0 --use_local 1 --tp_size 1 --max_seq_len 12800 --reserver_runtime_mem_mb 10000 --sp_model_type qwen35_moe_mtp --gen_num_per_cycle 4 --sp_type eagle --sp_checkpoint_path /mnt/nas1/hf/Qwen3.5-35B-A3B-FP8 --sp_act_type bf16 --think_mode 1",
                },
                gpu_type = ["H20_CU13"],
            ),
        ],
    )

    # H20 Qwen3.5/Next
    native.test_suite(
        name = "smoke_h20_next",
        tests = [
            # Sentinel: the only H20 smoke case that still exercises the DeepEP
            # low-latency dispatch end-to-end (with MTP + CUDA graph on top),
            # so an EP dispatch/combine regression is caught while standing.
            smoke_test(
                name = "next_mtp_cudagraph_deepep",
                task_info = "data/model/qwen3_next/q_r_next_fp8_tp2_mtp_cudagraph.json",
                smoke_args = "--act_type BF16 --seq_size_per_block 2048 --tp_size 2 --max_seq_len 12800 --reserver_runtime_mem_mb 10000 --warm_up 0 --sp_model_type qwen35_moe_mtp --gen_num_per_cycle 4 --sp_type eagle --sp_checkpoint_path /mnt/nas1/hf/Qwen3.5-35B-A3B-FP8 --sp_act_type bf16 --concurrency_limit 4 --enable_cuda_graph 1 --decode_capture_config '1,2,3,4' --use_deepep_moe 1 --use_deepep_low_latency 1",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "next_fp8_basic",
                task_info = "data/model/qwen3_next/q_r_next_fp8_tp2.json",
                smoke_args = "--act_type BF16 --seq_size_per_block 2048 --tp_size 2",
                gpu_type = ["H20_CU13"],
            ),
# REMOVED: next_cudagraph_deepep (DeepEP-dedicated H20 smoke)
# Reason: DeepEP dispatch is covered by the unit tests instead of a standing
# smoke case: //rtp_llm/models_py/distributed/test:deepep_test (normal /
# low-latency / expert alignment on 2xH20) plus the DeepEP auto-configuration
# matrix in rtp_llm/test/auto_configure_deepep_test.py.
            smoke_test(
                name = "next_bf16_mrope_cuda_graph",
                task_info = "data/model/qwen35/qwen35_bf16_tp2.json",
                smoke_args = "--warm_up 0 --tp_size 2 --act_type BF16 --seq_size_per_block 2048 --enable_cuda_graph 1 --enable_cuda_graph_debug_mode 1 --decode_capture_config '1,2,3'",
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "next_load_quant_tp2",
                task_info = "data/model/qwen35/qwen35_bf16_tp2_load_quant.json",
                smoke_args = "--tp_size 2 --act_type BF16 --seq_size_per_block 2048 --quantization fp8_per_block",
                gpu_type = ["H20_CU13"],
            ),
            # DashSc gRPC frontend smoke. Tokenizes client-side, sends INT32
            # input_ids via predict_v2.proto ModelStreamInfer to port (START_PORT+8),
            # accumulates generated_ids, detokenizes, then compares against the
            # golden response. Sharing the qwen35 fp8 model with next_fp8_basic
            # so we don't double the load cost.
            smoke_test(
                name = "next_dash_basic",
                task_info = "data/model/qwen3_next/dash_basic.json",
                smoke_args = "--act_type BF16 --seq_size_per_block 2048 --tp_size 2 --think_mode 1",
                gpu_type = ["H20_CU13"],
            ),
        ],
    )

    # H20 Kimi Linear (KDA hybrid linear attention)
    native.test_suite(
        name = "smoke_h20_kimi_linear",
        tests = [
            smoke_test(
                name = "kimi_bf16_basic",
                task_info = "data/model/kimi_linear/q_r_bf16_tp2.json",
                smoke_args = "--act_type BF16 --seq_size_per_block 2048 --tp_size 2 --ssm_state_dtype fp32 --reserver_runtime_mem_mb 8192",
                envs = ["TRITON_AUTOTUNE_CACHE_MODE=cached"],
                gpu_type = ["H20_CU13"],
            ),
        ],
    )

    # H20 Eagle (Qwen2-14B + draft model)
    native.test_suite(
        name = "smoke_h20_eagle",
        tests = [
            smoke_test(
                name = "eagle_mtp_cudagraph_concurrent",
                # H20 concurrent runs have produced 44 through 46 iterations for
                # query 7 with identical output tokens. Keep a bounded ±2
                # assertion so a collapse toward output_len=50 still fails.
                task_info = "data/model/qwen2_14b/q_r_mtp_cuda_graph_concurrent.json",
                # Force FlashInfer native paged prefill for the existing MTP
                # graph owner: 16 decode buckets and prefill share its C++ pool.
                # This does not enable generation-prefill graphs for MTP.
                smoke_args = "--max_seq_len 16384 --eplb_mode NONE --redundant_expert 0 --act_type FP16 --concurrency_limit 16 --frontend_server_count 1 --warm_up 0 --reserver_runtime_mem_mb 42000 --seq_size_per_block 64 --enable_xqa 1 --disable_flashinfer_native 0 --disable_flashinfer_hybrid_prefill 1 --enable_flashinfer_trt_fmha_v2 0 --enable_paged_flashinfer_trt_fmha_v2 0 --enable_flashinfer_trtllm_gen 0 --sp_type eagle --gen_num_per_cycle 4 --sp_model_type qwen_2-mtp --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --sp_act_type FP16 --decode_capture_config '1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16' --prefill_capture_config '80:1' --enable_cuda_graph 1 --tp_size 2",
                envs = ["NCCL_DISABLE_ABORT=1", "NCCL_DEBUG=INFO"],
                gpu_type = ["H20_CU13"],
                concurrency_test = True,
            ),
        ],
    )

    # H20 VL / Multimodal (Qwen3-VL, Qwen3.5-MoE-VL)
    native.test_suite(
        name = "smoke_h20_vl",
        tests = [
            custom_smoke_test(
                name = "chunked_multimodal",
                main = "chunked_multimodal_test.py",
                args = ["ChunkedMultimodalTest"],
                smoke_args = "--world_size 2",
                gpu_type = ["H20_CU13"],
                data = [
                    "//rtp_llm:sdk",
                    "data/model/qwen_vl/q_r_3.json",
                    "data/model/qwen_vl/1.jpeg",
                ],
            ),
            custom_smoke_test(
                name = "chunked_multimodal_fp16",
                main = "chunked_multimodal_test.py",
                args = ["ChunkedMultimodalFP16Test"],
                smoke_args = "--world_size 1",
                gpu_type = ["H20_CU13"],
                data = [
                    "//rtp_llm:sdk",
                    "data/model/qwen_vl/q_r_3.json",
                    "data/model/qwen_vl/1.jpeg",
                ],
            ),
            # Golden regression for common RoPE position_id == 0 semantics:
            # Qwen3-VL image position ids contain zero-valued spatial axes.
            smoke_test(
                name = "qwen3_vl",
                task_info = "data/model/qwen_vl/q_r_3.json",
                smoke_args = {
                    "llm": "--act_type BF16 --use_local 1 --tp_size 2 --reuse_cache 1",
                    "vit": "--act_type BF16 --use_local 1 --use_local_preprocess 1",
                },
                gpu_type = ["H20_CU13"],
                data = native.glob(["data/model/llava/*.jpg"]),
            ),
            smoke_test(
                name = "qwen3_vl_gpu_batch",
                task_info = "data/model/qwen_vl/q_r_3_gpu_batch.json",
                smoke_args = {
                    "llm": "--act_type BF16 --use_local 1 --tp_size 1 --reuse_cache 0",
                    "vit": "--act_type BF16 --use_local 1 --use_local_preprocess 1 --gpu_batch_wait_ms 500 --gpu_max_batch_size 8 --mm_cache_item_num 0",
                },
                concurrency_test = True,
                gpu_type = ["H20_CU13"],
                data = native.glob(["data/model/llava/*.jpg"]),
            ),
            smoke_test(
                name = "qwen35_moe_vl_fp8",
                task_info = "data/model/qwen35/q_r_35b_moe_vl_fp8.json",
                smoke_args = {
                    "frontend": "--use_local 1 --role_type FRONTEND --warm_up 0",
                    "prefill": "--use_local 1 --use_local_preprocess 1 --load_cache_timeout_ms 120000 --role_type PREFILL --tp_size 2 --act_type BF16 --seq_size_per_block 2048 --max_seq_len 8192 --enable_cuda_graph 0 --warm_up 0 --concurrency_limit 8 --reserver_runtime_mem_mb 8192",
                    "decode": "--use_local 1 --load_cache_timeout_ms 120000 --role_type DECODE  --tp_size 2 --act_type BF16 --seq_size_per_block 2048 --max_seq_len 8192 --enable_cuda_graph 1 --warm_up 0 --concurrency_limit 8 --reserver_runtime_mem_mb 8192 --use_deepep_moe 1 --use_deepep_low_latency 1",
                },
                gpu_type = ["H20_CU13"],
                data = native.glob(["data/model/qwen_vl/*.jpeg"]),
            ),
        ],
    )

    # Supply QWEN4_EXP_CHECKPOINT for an expert-only ModelOpt NVFP4 checkpoint.
    # These profiles reuse the generation, golden, QSA and cache assertions.
    [
        custom_smoke_test(
            name = name,
            main = "qwen4_exp_smoke_test.py",
            smoke_args = "--load_method scratch --act_type BF16 --tp_size 2 --ep_size 2 --world_size 2 --moe_strategy nvfp4_marlin --fp4_moe_op marlin --use_deepep_moe 0 --enable_fp32_lm_head 0 --reserver_runtime_mem_mb 4096 --max_seq_len 32768 --seq_size_per_block 128 --kernel_seq_size_per_block 128 --enable_cuda_graph 0 --reuse_cache 1" + speculative_args,
            gpu_type = ["H20_CU13"],
            test_envs = {"QWEN4_REQUIRE_NVFP4": "1"},
            data = ["//rtp_llm:sdk", ":smoke_framework_srcs", "data/model/qwen4_exp/q_r_qwen4_exp_fp8_full.json"],
            deps = ["//rtp_llm:transformers"],
        )
        for name, speculative_args in [
            ("qwen4_exp_nvfp4_source_tp2", ""),
            ("qwen4_exp_nvfp4_source_tp2_mtp", " --sp_type mtp --sp_model_type qwen4_exp_mtp --sp_act_type BF16 --gen_num_per_cycle 3"),
        ]
    ]
