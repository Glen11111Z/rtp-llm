load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

models_py_merged_test(
    name = "kernels_cuda_quant_l20_test",
    srcs = [
        "per_token_group_quant_8bit_test.py",
        "per_tensor_scaled_fp8_quant_test.py",
        "per_token_scaled_fp8_quant_test.py",
    ],
    # Not sm90-bound: the ops use Triton fp8e4nv / CUDA13 AOT sm89, so run on L20 instead of H20.
    gpu = "L20_CU13",
    tags = ["open_skip"],
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
)

models_py_merged_test(
    name = "kernels_cuda_h20_test",
    srcs = [
        "cutlass_fp8_grouped_gemm_test.py",
        "cutlass_w4a8_group_gemm_test.py",
        "pack_ue8m0_kernel_test.py",
        "test_xqa_batch_decode.py",
    ],
    gpu = "H20_CU13",
    tags = ["open_skip"],
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = select({
        "@//:using_cuda12_9_x86": ["//rtp_llm:flashinfer-python"],
        "@//:using_cuda13_x86": ["//rtp_llm:flashinfer-python"],
        "@//:cuda_pre_12_9": ["//rtp_llm:flashinfer-python"],
        "//conditions:default": [],
    }),
)

py_test (
    name = "cutlass_fp4_scaled_mm_test",
    srcs = ["cutlass_fp4_scaled_mm_test.py"],
    deps = py_test_deps,
    tags = ["manual"],
)

# Merged into kernels_cuda_h20_test above.

py_test (
    name = "fp8_quant_gemm_microbench",
    srcs = ["fp8_quant_gemm_microbench.py"],
    deps = py_test_deps,
    tags = ["manual"],
)

test_suite(
    name = "test_xqa_batch_decode",
    tests = [":kernels_cuda_h20_test"],
    visibility = ["//visibility:public"],
)

cuda13_sm100_py_test(
    name = "fused_silu_mul_token_quant_batched_test",
    srcs = ["fused_silu_mul_token_quant_batched_test.py"],
    deps = py_test_deps,
    only_x86 = True,
)

py_library(
    name = "qwen4_mtp_norm_test_lib",
    testonly = True,
    srcs = ["qwen4_mtp_norm_test.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

test_suite(
    name = "qwen4_mtp_norm_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_components_sm120_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "auto_legacy_quant_dispatch_test",
    srcs = ["auto_legacy_quant_dispatch_test.py"],
    deps = py_test_deps,
)

cuda13_sm100_py_test(
    name = "fused_activation_index_test",
    srcs = ["fused_activation_index_test.py"],
    deps = py_test_deps,
)
