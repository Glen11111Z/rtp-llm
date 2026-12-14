load("//rtp_llm/test/smoke:defs.bzl", "smoke_test")

def sm100_suites():
    # SM100 / GB200 (SM100_ARM)
    # ============================================================================
    # NOTE: The 12 legacy Qwen3/Qwen3-MoE/Qwen3.5 dense & MoE smoke tests
    # (smoke_sm100_dense and smoke_sm100_moe) were retired in favor of
    # SM100_ARM_CU13 unit-test coverage (see ut-sm10x-arm).

    # SM100 Eval (end-to-end benchmark-based smokes, standalone CI job due to long runtime)
    # Not aggregated into maga_model_smoke; triggered directly by its own .aoneci job.
    native.test_suite(
        name = "smoke_sm100_eval",
        tests = [
            smoke_test(
                name = "qwen3_moe_tau2_bench_sm100",
                task_info = "data/model/qwen3_moe/q_r_30b_tau2_bench_tp2_sm100.json",
                smoke_args = "--warm_up 0 --act_type BF16 --max_seq_len 16384 --reserver_runtime_mem_mb 8192 --fp8_kv_cache 1 --seq_size_per_block 64 --reuse_cache 1 --concurrency_limit 64 --quantization FP8_PER_BLOCK --blockwise_use_fp8_kv_cache 1 --use_deepep_moe 1 --use_deepep_low_latency 0 --tp_size 2 --world_size 2",
                gpu_type = ["SM100_ARM_CU13"],
                data = [
                    "data/model/qwen3_moe/passing_tasks.json",
                    "data/model/qwen3_moe/run_tau2_bench.py",
                ],
                # The final multi-turn task can still generate requests after
                # the suite reaches the default 30-minute GPU watchdog budget.
                test_envs = {"RTP_TEST_WATCHDOG_SECONDS": "3600"},
            ),
        ],
    )
