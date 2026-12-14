load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test_group")

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

cuda13_sm100_py_test_group(
    name = "base_cuda_sm103_group_0",
    srcs = [
        "glm5_fused_quant_test.py",
        "glm5_indexer_fusion_test.py",
    ],
    deps = py_test_deps,
)

models_py_merged_test(
    name = "base_cuda_norm_l20_test",
    srcs = [
        "norm_test.py",
        "rmsresnorm_test.py",
        "fusedqkrmsnorm_test.py",
        "layernorm_test.py",
        "fused_add_layernorm_test.py",
        "fused_bias_gelu_test.py",
    ],
    gpu = "L20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
)

models_py_merged_test(
    name = "base_cuda_topk_l20_test",
    srcs = [
        "select_topk_op_test.py",
        "group_topk_test.py",
    ],
    gpu = "L20_CU13",
    tags = ["open_skip"],
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
)

py_test (
    name = "torch_symm_mem_test",
    srcs = ["torch_symm_mem_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/test/utils:test_util",
    ],
    env = {
        "GPU_COUNT": "4",
        "TP_SIZE": "4",
        "WORLD_SIZE": "4",
    },
    # Must stay on H20: symm_mem.py:81 hard-gates on device_capability < 9, so on
    # sm86 every rank disables the communicator (24 skip hits, zero coverage) and
    # the SkipTest raised inside mp.spawn surfaces as an error rather than a skip.
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "4",
    },
)

py_test (
    name = "get_topk_ragged_cp_test",
    srcs = ["get_topk_ragged_cp_test.py"],
    deps = py_test_deps,
    env = {"GPU_COUNT": "2"},
    tags = ["H20_CU13"],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "2",
    },
)

models_py_merged_test(
    name = "base_cuda_h20_test",
    srcs = [
        "indexer_op_test.py",
        "indexer_fused_rope_quant_test.py",
        "activation_test.py",
    ],
    gpu = "H20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
        "//rtp_llm:triton",
    ],
)
