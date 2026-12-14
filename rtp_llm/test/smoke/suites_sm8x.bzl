load("//rtp_llm/test/smoke:defs.bzl", "custom_smoke_test", "smoke_test")

def sm8x_suites():
    # SM8x (L20)
    # ============================================================================

    # SM8x basic framework features (L20, includes dense qwen2.5/qwen7b + embedding)
    native.test_suite(
        name = "smoke_sm8x_basic",
        tests = [
            smoke_test(
                name = "fp16",
                task_info = "data/model/qwen25/q_r_s.json",
                smoke_args = "--act_type FP16 --warm_up 0",
                gpu_type = ["L20_CU13"],
            ),
            smoke_test(
                name = "bf16",
                task_info = "data/model/qwen25/q_r_s_bf16.json",
                smoke_args = "--act_type BF16 --warm_up 0",
                gpu_type = ["L20_CU13"],
            ),
            smoke_test(
                name = "tp2",
                task_info = "data/model/qwen25/q_r_s_fp16.json",
                smoke_args = "--warm_up 0 --act_type FP16 --tp_size 2",
                gpu_type = ["L20_CU13"],
            ),
            smoke_test(
                name = "frontend_app",
                task_info = "data/model/qwen25/q_r_3_front_app.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "frontend": "--max_seq_len 2048 --role_type FRONTEND --warm_up 0",
                    "pd_fusion": "--reuse_cache 1 --seq_size_per_block 8 --act_type FP16 --warm_up 0",
                },
            ),
            # Simplified from qwen_7b → qwen2.5-0.5B; result/logits placeholders need rewrite_smoke regen
            smoke_test(
                name = "logits_index",
                task_info = "data/model/qwen25/logits_index_q_r.json",
                smoke_args = "--act_type FP16 --warm_up 0",
                gpu_type = ["L20_CU13"],
            ),
            # Migrated from smoke_sm8x_embedding (RTX_3090 → L20); golden needs rewrite_smoke regen
            smoke_test(
                name = "embedding_qwen_gte_7b_cudagraph",
                task_info = "data/model/qwen2/q_r_embedding.json",
                smoke_args = "--seq_size_per_block 64 --embedding_model 1 --act_type BF16 --concurrency_limit 2 --enable_cuda_graph 1  --enable_cuda_graph_debug_mode 1 --prefill_capture_config '150,155,160,380,400' --task_type DENSE_EMBEDDING --reserver_runtime_mem_mb 3072",
                gpu_type = ["L20_CU13"],
            ),
            smoke_test(
                name = "dense_grammar_concurrent",
                task_info = "data/model/qwen25/q_r_grammar_concurrent.json",
                smoke_args = "--act_type BF16 --warm_up 0 --think_mode 0 --concurrency_limit 8",
                gpu_type = ["L20_CU13"],
                concurrency_test = True,
            ),
        ],
    )

    native.test_suite(
        name = "smoke_sm8x_vl",
        tests = [
            smoke_test(
                name = "qwen3_vl_cp2",
                task_info = "data/model/qwen_vl/q_r_3_cp2.json",
                smoke_args = {
                    "frontend": "--use_local 1 --role_type FRONTEND --warm_up 0",
                    "vit": "--act_type BF16 --use_local 1 --use_local_preprocess 1",
                    "prefill": "--warm_up 0 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --use_local_preprocess 1 --role_type PREFILL --tp_size 2 --world_size 2 --dp_size 1 --reuse_cache 1 --enable_cuda_graph 0 --cp_rotate_method ALL_GATHER",
                    "decode": "--warm_up 0 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 1 --world_size 1 --dp_size 1 --reuse_cache 1 --enable_cuda_graph 0 --cp_rotate_method PREFILL_CP",
                },
                gpu_type = ["L20_CU13"],
                data = native.glob(["data/model/llava/*.jpg"]),
            ),
        ],
    )

    custom_smoke_test(
        name = "scr_checkpoint_steady_state_test",
        main = "scr_checkpoint_steady_state_test.py",
        smoke_args = "--tp_size 4 --dp_size 1 --world_size 4 --act_type FP16 --warm_up 0 --max_seq_len 1024 --kv_cache_mem_mb 64",
        gpu_type = ["L20_CU13"],
        tags = ["scr_checkpoint"],
        data = [
            "//rtp_llm:sdk",
            ":libscr_pinned_probe.so",
            "@local_config_cuda//cuda:cupti_dsos",
        ],
        deps = [":scr_checkpoint_worker"],
    )
