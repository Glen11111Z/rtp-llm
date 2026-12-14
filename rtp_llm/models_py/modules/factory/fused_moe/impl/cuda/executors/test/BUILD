load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test", "models_py_test")

load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test", "cuda13_sm100_py_test_group")

exports_files(["mega_moe_routed_only_execution_test.py"])

py_test(
    name = "mega_moe_situ_test",
    srcs = ["mega_moe_situ_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
)

py_library(
    name = "fused_moe_executor_test_util",
    srcs = ["fused_moe_executor_test_util.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm/models_py:modules",
    ],
)

py_library(
    name = "executors_base_tests",
    testonly = True,
    srcs = [
        "deepgemm_masked_executor_test.py",
        "deepep_normal_executor_test.py",
    ],
    deps = [
        ":fused_moe_executor_test_util",
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
)

models_py_merged_test(
    name = "fused_moe_executors_h20_test",
    srcs = [
        "deepgemm_masked_executor_test.py",
        "deepep_normal_executor_test.py",
    ],
    gpu = "H20_CU13",
    tags = ["open_skip"],
    deps = [
        ":fused_moe_executor_test_util",
        "//rtp_llm:config",
        "//rtp_llm/models_py:modules",
    ],
)

py_test (
    name = "deepgemm_masked_executor_v2_cuda_graph_test",
    srcs = ["deepgemm_masked_executor_v2_cuda_graph_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["H20_CU13"],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "1",
    },
)

py_test (
    name = "deepgemm_masked_executor_sm100_test",
    srcs = [
        "deepgemm_masked_executor_sm100_test.py",
        "deepgemm_masked_executor_test.py",
    ],
    deps = [
        ":fused_moe_executor_test_util",
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "GPU_COUNT": "1",
    },
    tags = [
        "SM100_ARM_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
)

models_py_merged_test(
    name = "fused_moe_executors_sm120_test",
    srcs = [
        "deepgemm_masked_executor_sm120_test.py",
        "deepep_normal_executor_sm120_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    tags = ["open_skip"],
    deps = [
        ":executors_base_tests",
        ":fused_moe_executor_test_util",
        "//rtp_llm:config",
        "//rtp_llm/models_py:modules",
    ],
)

# Intentionally runs in open-source CI: groups the non-open_skip SM120 MoE
# executor correctness gates (Triton FP8/UE8M0 + CUDA Graph, small MoE GEMV,
# CUTLASS NVFP4) into one RTX_5000_PRO_CU13 process to avoid redundant startup.
models_py_merged_test(
    name = "fused_moe_sm120_open_test",
    srcs = [
        "triton_fp8_block_moe_sm120_test.py",
        "small_moe_gemv_test.py",
        "cutlass_nvfp4_executor_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        "//rtp_llm:config",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/triton_kernels/moe/test:small_moe_test_support",
    ],
)

test_suite(
    name = "triton_fp8_block_moe_sm120_test",
    tests = [":fused_moe_sm120_open_test"],
    visibility = ["//visibility:public"],
)

py_test (
    name = "triton_fp8_block_moe_sm120_benchmark",
    srcs = ["triton_fp8_block_moe_sm120_benchmark.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {"GPU_COUNT": "1"},
    tags = [
        "RTX_5000_PRO_CU13",
        "manual",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "RTX_5000_PRO_CU13",
        "gpu_count": "1",
    },
)

# Merged into fused_moe_executors_h20_test above.

py_test (
    name = "deepep_normal_executor_sm100_test",
    srcs = [
        "deepep_normal_executor_sm100_test.py",
        "deepep_normal_executor_test.py",
    ],
    deps = [
        ":fused_moe_executor_test_util",
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "GPU_COUNT": "1",
    },
    tags = [
        "SM100_ARM_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
)

# Merged into fused_moe_executors_sm120_test above.

py_test (
    name = "trtllm_fp4_executor_test",
    timeout = "long",
    srcs = ["trtllm_fp4_executor_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:flashinfer-python",
        "//rtp_llm:nvidia-cutlass-dsl",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "GPU_COUNT": "1",
    },
    tags = [
        "SM103_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM103_CU13",
        "gpu_count": "1",
    },
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "trtllm_fp4_executor_test_arm",
    timeout = "long",
    srcs = ["trtllm_fp4_executor_test.py"],
    main = "trtllm_fp4_executor_test.py",
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:flashinfer-python",
        "//rtp_llm:nvidia-cutlass-dsl",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "GPU_COUNT": "1",
    },
    tags = [
        "SM100_ARM_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
    target_compatible_with = select({
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test (
    name = "cutedsl_fp4_executor_test",
    srcs = ["cutedsl_fp4_executor_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:flashinfer-python",
        "//rtp_llm:nvidia-cutlass-dsl",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "GPU_COUNT": "1",
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
    },
    tags = [
        "SM103_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM103_CU13",
        "gpu_count": "1",
    },
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "cutedsl_fp4_executor_test_arm",
    srcs = ["cutedsl_fp4_executor_test.py"],
    main = "cutedsl_fp4_executor_test.py",
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:flashinfer-python",
        "//rtp_llm:nvidia-cutlass-dsl",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "GPU_COUNT": "1",
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
    },
    tags = [
        "SM100_ARM_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
    target_compatible_with = select({
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "local_loop_test",
    srcs = ["local_loop_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
)

cuda13_sm100_py_test_group(
    name = "executors_sm103_group_0",
    srcs = [
        "local_loop_cuda_test.py",
        "grouped_moe_equivalence_test.py",
        "mega_moe_input_pack_policy_test.py",
    ],
    # DeepGEMM defaults to $HOME/.deep_gemm; Bazel otherwise clears HOME.
    env_inherit = ["HOME"],
    timeout = "long",
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
)

cuda13_sm100_py_test(
    name = "mega_moe_routed_only_execution_test",
    srcs = ["mega_moe_routed_only_execution_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    timeout = "long",
    gpu_count = 2,
    only_x86 = True,
)

cuda13_sm100_py_test(
    name = "mega_moe_end_to_end_perf_test",
    srcs = [
        "mega_moe_end_to_end_perf_test.py",
        "mega_moe_routed_only_execution_test.py",
    ],
    env_inherit = ["HOME"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    timeout = "long",
    tags = ["manual"],
    gpu_count = 2,
)

cuda13_sm100_py_test(
    name = "test_grouped_fp4_strategy_perf",
    srcs = ["test_grouped_fp4_strategy_perf.py"],
    env_inherit = ["HOME"],
    args = [
        "GroupedFP4StrategyPerfTest.test_decode_and_cuda_graph_ab_performance",
        "GroupedFP4StrategyPerfTest.test_grouped_fp4_beats_local_loop",
    ],
    only_arm = True,
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    # Included by smoke_cuda13_arm in the regular Aone pipeline. Keep the
    # decode graph (1.10x) and prefill (0.90x) baseline ratio assertions active.
    visibility = ["//visibility:public"],
)

cuda13_sm100_py_test(
    name = "test_grouped_fp4_strategy_perf_x86",
    main = "test_grouped_fp4_strategy_perf.py",
    srcs = ["test_grouped_fp4_strategy_perf.py"],
    env_inherit = ["HOME"],
    only_x86 = True,
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_grouped_fp4_strategy_cuda_graph",
    tests = [":test_grouped_fp4_strategy_perf_x86"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "cutlass_nvfp4_executor_test",
    tests = [":fused_moe_sm120_open_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "small_moe_gemv_test",
    tests = [":fused_moe_sm120_open_test"],
    visibility = ["//visibility:public"],
)

# These tests resolve mock.patch targets on the real deep_gemm module, whose
# import (_C.init -> cudaGetDevice) requires a working CUDA driver, so they
# must be routed to a GPU pool: on CPU-only remote workers they fail with
# cudaErrorInsufficientDriver before the first test runs.
py_test(
    name = "mega_moe_backend_lifecycle_test",
    srcs = ["mega_moe_backend_lifecycle_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["manual", "SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "mega_moe_common_execution_test",
    srcs = ["mega_moe_common_execution_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["manual", "SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

cuda13_sm100_py_test(
    name = "mega_gate_sm100_test",
    srcs = ["mega_gate_sm100_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
)

# Constructor synchronization is a CPU-only contract; exercise it in normal UT.
py_test(
    name = "trtllm_fp4_initialization_test",
    srcs = ["trtllm_fp4_initialization_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    target_compatible_with = select({
        "//:using_cuda13_x86": [],
        "//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

cuda13_sm100_py_test(
    name = "resident_moe_executors_test",
    srcs = [
        "grouped_moe_equivalence_test.py",
        "resident_moe_executors_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/resident_weights",
    ],
    timeout = "long",
    only_x86 = True,
)
