load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

py_test (
    name = "silu_mul_masked_test",
    srcs = ["silu_mul_masked_test.py"],
    deps = [
        "//rtp_llm:matplotlib",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {
        "GPU_COUNT": "1",
    },
    # Not sm90-bound: the only hard constraint is Triton's fp8e4nv storage type,
    # which needs compute capability >= 89. A10 (sm86) would hard-fail with
    # "type fp8e4nv not supported in this architecture", so this runs on L20
    # (sm89) instead of H20. The H20 latency benchmark in this file is not
    # collected as a unit test.
    tags = ["L20_CU13"],
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "1",
    },
)

py_test(
    name = "silu_mul_masked_heuristic_test",
    srcs = ["silu_mul_masked_heuristic_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "0"},
)

models_py_merged_test(
    name = "triton_common_l20_test",
    srcs = [
        "test_moe_gating.py",
        "scatter_qkv_test.py",
        "vocab_lookup_test.py",
        "dflash_attention_test.py",
    ],
    gpu = "L20_CU13",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

test_suite(
    name = "test_moe_gating",
    tests = [":triton_common_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "scatter_qkv_test",
    tests = [":triton_common_l20_test"],
    visibility = ["//visibility:public"],
)

py_library(
    testonly = True,
    name = "vocab_gather_test_support",
    srcs = ["vocab_gather_fixture.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

py_library(
    name = "triton_common_sm120_test_lib",
    testonly = True,
    srcs = [
        "fp8_small_quant_test.py",
        "silu_fp8_quant_test.py",
        "vocab_byte_gather_test.py",
        "zero_centered_compile_test.py",
        "grouped_qk_norm_test.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":vocab_gather_test_support",
        "//rtp_llm:testlib",
    ],
)

test_suite(
    name = "triton_common_sm120_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_components_sm120_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "vocab_lookup_test",
    tests = [":triton_common_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "aiter_verify_attention_test",
    srcs = ["test_aiter_verify_attention.py"],
    main = "test_aiter_verify_attention.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7", "gpu_count": "1"},
)

test_suite(
    name = "dflash_attention_cuda_test",
    tests = [":triton_common_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "dflash_attention_rocm_test",
    srcs = ["dflash_attention_test.py"],
    main = "dflash_attention_test.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7", "gpu_count": "1"},
)

py_test(
    name = "dflash_attention_contract_test",
    srcs = ["dflash_attention_test.py"],
    main = "dflash_attention_test.py",
    args = ["DFlashAttentionContractTest"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "0"},
)
