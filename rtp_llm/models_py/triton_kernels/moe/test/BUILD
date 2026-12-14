load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test", "cuda13_sm100_py_test_group")
load("@arch_config//:arch_select.bzl", "requirement")

requirement([
    "triton",
    "torch",
    "numpy",
])

py_test(
    name = "test_k31_decode_topk",
    srcs = ["test_k31_decode_topk.py"],
    deps = [
        "//rtp_llm:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_remap_local_ids",
    srcs = ["test_remap_local_ids.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
    ] + [
        ":torch",
        ":triton",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {
        "gpu": "MI308X-ROCM7",
        "gpu_count": "1",
    },
)

py_test(
    name = "test_fixed_order_route_reduce",
    srcs = ["test_fixed_order_route_reduce.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
    ] + [":triton", ":torch"],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {'gpu': 'MI308X-ROCM7', 'gpu_count': '1'},
)

models_py_merged_test(
    name = "triton_moe_l20_test",
    srcs = [
        "test_ep_kernels.py",
        "test_ep_scatter.py",
        "test_mega_moe_gate_pack.py",
        "qwen4_topk_test.py",
    ],
    gpu = "L20_CU13",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/triton_kernels:moe",
        ":numpy",
        ":torch",
        ":triton",
    ],
)

test_suite(
    name = "test_ep_kernels",
    tests = [":triton_moe_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_ep_scatter",
    tests = [":triton_moe_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_mega_moe_gate_pack",
    tests = [":triton_moe_l20_test"],
    visibility = ["//visibility:public"],
)

cuda13_sm100_py_test_group(
    name = "triton_moe_sm103_group_0",
    srcs = [
        "test_gate_fused.py",
        "test_silu_mul_split.py",
        "test_silu_mul_fp8_quant.py",
        "test_mega_moe_se_input_pack.py",
        "test_mega_moe_gate_pack.py",
    ],
    tags = ["dsv4_cuda13"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
)

test_suite(
    name = "test_mega_moe_se_input_pack",
    tests = [":triton_moe_sm103_group_0"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_mega_moe_gate_pack_cuda13",
    tests = [":triton_moe_sm103_group_0"],
    visibility = ["//visibility:public"],
)

cuda13_sm100_py_test(
    name = "test_mega_moe_input_packer_perf",
    srcs = ["test_mega_moe_input_packer_perf.py"],
    deps = ["//rtp_llm/models_py/triton_kernels:moe"],
)

cuda13_sm100_py_test(
    name = "test_mega_moe_output_add_index_width",
    srcs = ["test_mega_moe_output_add_index_width.py"],
    deps = [
        ":torch",
        ":triton",
        "//rtp_llm/models_py/triton_kernels:moe",
    ],
)

test_suite(
    name = "qwen4_topk_test",
    tests = [":triton_moe_l20_test"],
    visibility = ["//visibility:public"],
)

py_library(
    testonly = True,
    name = "small_moe_test_support",
    srcs = ["small_moe_fixture.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

py_library(
    name = "triton_moe_sm120_test_lib",
    testonly = True,
    srcs = [
        "decode_alignment_test.py",
        "small_moe_gemv_test.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":small_moe_test_support",
        "//rtp_llm:testlib",
    ],
)

test_suite(
    name = "triton_moe_sm120_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_components_sm120_test"],
    visibility = ["//visibility:public"],
)
