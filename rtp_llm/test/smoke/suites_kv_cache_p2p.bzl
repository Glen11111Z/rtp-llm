load("//rtp_llm/test/smoke:cache_tier_args.bzl", "HOST_REUSE_AFTER_DEMOTION_ARGS")
load("//rtp_llm/test/smoke:defs.bzl", "shared_smoke_test", "smoke_test")

# Remote uploads originate from DEVICE inserts. With no lower local tier, drop
# every DEVICE tree entry after insertion so later queries must read the backend.
# 500 physical blocks leave 499 usable: ceil(499 * 0.002) = 1 triggers eviction,
# and floor(499 * 0.001) = 0 retains no local entries. Request/storage references
# keep the physical payload alive while the remote upload completes.
REMOTE_CACHE_DEVICE_STORE_ARGS = (
    " --enable_device_cache 1 --enable_memory_cache 0 --enable_disk_cache 0" +
    " --block_tree_last_tier_evict_strategy watermark --test_block_num 500" +
    " --block_tree_device_evict_low_watermark_ratio 0.001" +
    " --block_tree_device_evict_high_watermark_ratio 0.002"
)


def _pace_smoke(name, task_info, smoke_args, gpu_type="L20_CU13",
                kvcm_envs=[], kill_remote=False, sleep_time_qr=10):
    return smoke_test(
        name = name,
        task_info = task_info,
        smoke_args = smoke_args,
        gpu_type = [gpu_type],
        tags = ["requires-pace", "no-remote"],
        data = [
            "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin",
        ],
        kvcm_envs = ["PACE_REQUIRED=true"] + kvcm_envs,
        kill_remote = kill_remote,
        sleep_time_qr = sleep_time_qr,
    )


def _pace_suites():
    base = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS
    tests = []
    for suffix, task, args, config in [
        ("basic", "q_r_l20_remote_cache.json", "", []),
        ("tp2", "q_r_l20_remote_cache_tpsize_2.json", " --tp_size 2", []),
        ("edge", "q_r_l20_cache_edge_case_1_remote_cache.json", " --seq_size_per_block 4", []),
        ("match_fail", "q_r_l20_remote_cache_match_failure.json", "", ["ENABLE_DEBUG_SERVICE=true", "TEST_MATCH_FAILURE=1"]),
        ("write_start_fail", "q_r_l20_remote_cache_start_and_finish_failure.json", "", ["ENABLE_DEBUG_SERVICE=true", "TEST_START_WRITE_FAILURE=1"]),
        ("write_finish_fail", "q_r_l20_remote_cache_start_and_finish_failure.json", "", ["ENABLE_DEBUG_SERVICE=true", "TEST_FINISH_WRITE_FAILURE=1"]),
    ]:
        tests.append(_pace_smoke(
            "remote_cache_pace_" + suffix, "data/model/qwen25/" + task,
            base + args, kvcm_envs = config, sleep_time_qr = 20,
        ))
    tests.append(_pace_smoke(
        "remote_cache_pace_kill", "data/model/qwen25/q_r_l20_remote_cache_kill_remote.json",
        base, kill_remote = True,
    ))
    tests.append(_pace_smoke(
        "remote_cache_pace_pd", "data/model/qwen25/q_r_l20_remote_cache_pd_sep.json",
        {
            "prefill": base + " --role_type PREFILL",
            "decode": base + " --role_type DECODE",
        }, sleep_time_qr = 20,
    ))
    tests.append(_pace_smoke(
        "remote_cache_pace_hybrid_tp2",
        "data/model/qwen3_next/q_r_next_fp8_tp2_long_input_reuse_remote_only.json",
        "--tp_size 2 --act_type BF16 --seq_size_per_block 2048 --linear_step 2 --reuse_cache 1 --enable_remote_cache 1 --kvcm_put_timeout_ms 17000 --kvcm_get_timeout_ms 17000 --kvcm_get_broadcast_timeout 20000 --kvcm_put_broadcast_timeout 20000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
        gpu_type = "H20_CU13", sleep_time_qr = 20,
    ))
    native.test_suite(name = "smoke_cuda_remote_cache_pace", tests = tests)
    native.test_suite(
        name = "smoke_kvcm_p1_gpu",
        tests = [":smoke_cuda_remote_cache_pace"],
    )


def kv_cache_p2p_suites():
    _pace_suites()

    # Prefill/Decode P2P TransferPlan & asymmetric topology suite (L20_CU13).
    native.test_suite(
        name = "smoke_p2p",
        tests = [
            smoke_test(
                name = "p2p_cp2_to_tp2_decode_entrance",
                task_info = "data/model/qwen25/q_r_dp_sep_p2p_reuse_cp2.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 8 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 2 --dp_size 1 --world_size 2 --cp_rotate_method ALL_GATHER --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                    "decode": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 8 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 2 --dp_size 1 --world_size 2 --cp_rotate_method PREFILL_CP --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                },
            ),
            smoke_test(
                name = "p2p_tp2_to_dp2_decode_entrance",
                task_info = "data/model/qwen25/q_r_dp_sep_p2p_reuse_dp2.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 8 --act_type FP16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 2 --dp_size 1 --world_size 2 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                    "decode": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 8 --act_type FP16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 1 --dp_size 2 --world_size 2 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                },
            ),
            smoke_test(
                name = "p2p_tp2_to_tp2_bf16_decode_writeback",
                task_info = "data/model/qwen25/q_r_dp_sep_p2p_writeback.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 2 --dp_size 1 --world_size 2 --p2p_writeback_enable 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --kv_cache_mem_mb 1024",
                    "decode": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 2 --dp_size 1 --world_size 2 --p2p_writeback_enable 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --kv_cache_mem_mb 1024",
                },
            ),
            smoke_test(
                name = "p2p_tp1_to_tp2_bf16_decode_writeback",
                task_info = "data/model/qwen25/q_r_dp_sep_p2p_writeback.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 1 --dp_size 1 --world_size 1 --p2p_writeback_enable 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --kv_cache_mem_mb 1024",
                    "decode": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 2 --dp_size 1 --world_size 2 --p2p_writeback_enable 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --kv_cache_mem_mb 1024",
                },
            ),
            smoke_test(
                name = "p2p_tp2_to_tp1_bf16_decode_writeback",
                task_info = "data/model/qwen25/q_r_dp_sep_p2p_writeback.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 2 --dp_size 1 --world_size 2 --p2p_writeback_enable 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --kv_cache_mem_mb 1024",
                    "decode": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 1 --dp_size 1 --world_size 1 --p2p_writeback_enable 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192 --kv_cache_mem_mb 1024",
                },
            ),
            smoke_test(
                name = "dense_dp_sep_tp2_to_tp1",
                task_info = "data/model/qwen25/q_r_dp_sep_tp2.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --seq_size_per_block 8 --act_type FP16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 2 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                    "decode": "--warm_up 0 --seq_size_per_block 8 --act_type FP16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                },
            ),
            shared_smoke_test(
                name = "dense_dp_sep_tp2_to_tp1_decode_entrance",
                test = "dense_dp_sep_tp2_to_tp1",
            ),
            smoke_test(
                name = "p2p_tp1_to_dp2_tp2_decode_entrance",
                task_info = "data/model/qwen25/q_r_dp_sep_p2p_reuse_dp2.json",
                gpu_type = ["L20_CU13"],
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 8 --act_type FP16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL --tp_size 1 --dp_size 1 --world_size 1 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                    "decode": "--warm_up 0 --reuse_cache 1 --seq_size_per_block 8 --act_type FP16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --tp_size 2 --dp_size 2 --world_size 4 --load_cache_timeout_ms 120000 --reserver_runtime_mem_mb 8192",
                },
            ),
        ],
    )

    # Light-gate KV Cache suite (L20_CU13: local HOST tier & remote KVCM with speculative Eagle).
    native.test_suite(
        name = "smoke_kv_cache_light",
        tests = [
            smoke_test(
                name = "eagle_mtp_reuse_host",
                task_info = "data/model/qwen2_14b/q_r_mtp_reuse_host_cache.json",
                smoke_args = ("--reuse_cache 1 --enable_disk_cache 0 --enable_remote_cache 0 --memory_cache_size_mb 1024 --max_seq_len 16384 --sp_type eagle --gen_num_per_cycle 4 --act_type FP16 --sp_model_type qwen_2-mtp --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --warm_up 0 --reserver_runtime_mem_mb 21954 --tp_size 2" + HOST_REUSE_AFTER_DEMOTION_ARGS),
                sleep_time_qr = 10,
                gpu_type = ["L20_CU13"],
            ),
            smoke_test(
                name = "eagle_remote_cache_tp2",
                task_info = "data/model/qwen_sp/q_r_remote_cache_sp_tpsize2.json",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                sleep_time_qr = 20,
                smoke_args = "--warm_up 0 --sp_type eagle --gen_num_per_cycle 4 --sp_model_type qwen_2-mtp --tp_size 2 --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --act_type FP16 --reuse_cache 1 --seq_size_per_block 8 --max_seq_len 16384 --reserver_runtime_mem_mb 21954 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_task_timeout_ms 20000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                gpu_type = ["L20_CU13"],
            ),
            # Exercise the Decode entry with separate Prefill/Decode engines and frontend routing.
            smoke_test(
                name = "eagle_remote_cache_tp2_decode_entrance",
                task_info = "data/model/qwen_sp/q_r_remote_cache_sp_tpsize2_decode_entrance.json",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                sleep_time_qr = 20,
                smoke_args = {
                    "frontend": "--role_type FRONTEND --use_local 1 --warm_up 0",
                    "prefill": "--warm_up 0 --sp_type eagle --gen_num_per_cycle 4 --sp_model_type qwen_2-mtp --tp_size 2 --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --act_type FP16 --reuse_cache 1 --seq_size_per_block 8 --max_seq_len 16384 --all_reduce_backend nccl --reserver_runtime_mem_mb 21954 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_get_broadcast_timeout 15000 --kvcm_put_broadcast_timeout 15000" + REMOTE_CACHE_DEVICE_STORE_ARGS + " --role_type PREFILL --cache_store_rdma_mode 0",
                    "decode": "--warm_up 0 --sp_type eagle --gen_num_per_cycle 4 --sp_model_type qwen_2-mtp --tp_size 2 --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --act_type FP16 --reuse_cache 1 --seq_size_per_block 8 --max_seq_len 16384 --all_reduce_backend nccl --reserver_runtime_mem_mb 21954 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_get_broadcast_timeout 15000 --kvcm_put_broadcast_timeout 15000" + REMOTE_CACHE_DEVICE_STORE_ARGS + " --role_type DECODE --cache_store_rdma_mode 0",
                },
                gpu_type = ["L20_CU13"],
            ),
        ],
    )

    # Hybrid linear-attention KV Cache suite (H20_CU13: Qwen3.5/Next MEM/REMOTE reuse).
    native.test_suite(
        name = "smoke_kv_cache_hybrid",
        tests = [
            smoke_test(
                name = "next_long_reuse_memcache",
                task_info = "data/model/qwen3_next/q_r_next_fp8_tp2_long_input_reuse_memory.json",
                sleep_time_qr = 10,
                smoke_args = ("--tp_size 2 --act_type BF16 --seq_size_per_block 2048 --reuse_cache_tail_blocks 8 --reuse_cache 1 --memory_cache_size_mb 1024" + HOST_REUSE_AFTER_DEMOTION_ARGS),
                gpu_type = ["H20_CU13"],
            ),
            smoke_test(
                name = "next_long_reuse_remote",
                task_info = "data/model/qwen3_next/q_r_next_fp8_tp2_long_input_reuse_remote_only.json",
                sleep_time_qr = 10,
                smoke_args = "--tp_size 2 --act_type BF16 --seq_size_per_block 2048 --reuse_cache_tail_blocks 8 --reuse_cache 1 --enable_remote_cache 1 --kvcm_put_timeout_ms 17000 --kvcm_get_timeout_ms 17000 --kvcm_task_timeout_ms 20000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                gpu_type = ["H20_CU13"],
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
            ),
        ],
    )

    # CUDA Remote KV Cache (with KVCM server)
    native.test_suite(
        name = "smoke_cuda_remote_cache",
        tests = [
            smoke_test(
                name = "remote_cache_basic",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = ["SEQ_SIZE_PER_BLOCK=8"],
                # Exact reuse counts require the previous asynchronous upload to be published.
                sleep_time_qr = 10,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_remote_cache.json",
            ),
            smoke_test(
                name = "remote_cache_kill",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kill_remote = True,
                kvcm_envs = ["SEQ_SIZE_PER_BLOCK=8"],
                sleep_time_qr = 10,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_remote_cache_kill_remote.json",
            ),
            smoke_test(
                name = "remote_cache_tp2",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = ["SEQ_SIZE_PER_BLOCK=8"],
                sleep_time_qr = 20,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --tp_size 2 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_task_timeout_ms 20000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_remote_cache_tpsize_2.json",
            ),
            smoke_test(
                name = "remote_cache_pd",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = ["SEQ_SIZE_PER_BLOCK=8"],
                sleep_time_qr = 20,
                smoke_args = {
                    "frontend": "--max_seq_len 2048 --role_type FRONTEND --warm_up 0",
                    "prefill": "--warm_up 0 --reuse_cache 1 --role_type PREFILL --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_task_timeout_ms 20000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                    "decode": "--warm_up 0 --reuse_cache 1 --role_type DECODE --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true --load_cache_timeout_ms 120000 --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_task_timeout_ms 20000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                },
                task_info = "data/model/qwen25/q_r_l20_remote_cache_pd_sep.json",
            ),
            smoke_test(
                name = "remote_cache_pd_decode_entrance",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = ["SEQ_SIZE_PER_BLOCK=8"],
                sleep_time_qr = 20,
                smoke_args = {
                    "prefill": "--warm_up 0 --reuse_cache 1 --role_type PREFILL --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_get_broadcast_timeout 15000 --kvcm_put_broadcast_timeout 15000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                    "decode": "--warm_up 0 --reuse_cache 1 --role_type DECODE --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true --kvcm_put_timeout_ms 12000 --kvcm_get_timeout_ms 12000 --kvcm_get_broadcast_timeout 15000 --kvcm_put_broadcast_timeout 15000" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                },
                task_info = "data/model/qwen25/q_r_l20_remote_cache_pd_sep_decode_entrance.json",
            ),
            smoke_test(
                name = "remote_cache_match_fail",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = [
                    "SEQ_SIZE_PER_BLOCK=8",
                    "ENABLE_DEBUG_SERVICE=TRUE",
                    "TEST_MATCH_FAILURE=1",
                ],
                sleep_time_qr = 10,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_remote_cache_match_failure.json",
            ),
            smoke_test(
                name = "remote_cache_write_start_fail",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = [
                    "SEQ_SIZE_PER_BLOCK=8",
                    "ENABLE_DEBUG_SERVICE=TRUE",
                    "TEST_START_WRITE_FAILURE=1",
                ],
                sleep_time_qr = 10,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_remote_cache_start_and_finish_failure.json",
            ),
            smoke_test(
                name = "remote_cache_write_finish_fail",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = [
                    "SEQ_SIZE_PER_BLOCK=8",
                    "ENABLE_DEBUG_SERVICE=TRUE",
                    "TEST_FINISH_WRITE_FAILURE=1",
                ],
                sleep_time_qr = 10,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 8 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_remote_cache_start_and_finish_failure.json",
            ),
            smoke_test(
                name = "remote_cache_edge",
                data = ["//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin"],
                gpu_type = ["L20_CU13"],
                kvcm_envs = ["SEQ_SIZE_PER_BLOCK=4"],
                sleep_time_qr = 10,
                smoke_args = "--warm_up 0 --reuse_cache 1 --act_type FP16 --seq_size_per_block 4 --enable_remote_cache true" + REMOTE_CACHE_DEVICE_STORE_ARGS,
                task_info = "data/model/qwen25/q_r_l20_cache_edge_case_1_remote_cache.json",
            ),
        ],
    )
