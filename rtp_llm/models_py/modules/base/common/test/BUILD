load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test", "models_py_test")

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

# zero_centered_norm_test.py runs first before embeding_test /
# multimodal_embedding_test call torch.set_default_device("cuda").
models_py_merged_test(
    name = "base_common_l20_test",
    srcs = [
        "zero_centered_norm_test.py",
        "embeding_test.py",
        "multimodal_embedding_test.py",
    ],
    gpu = "L20_CU13",
    deps = py_test_deps,
)

test_suite(
    name = "embeding_test",
    tests = [":base_common_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "multimodal_embedding_test",
    tests = [":base_common_l20_test"],
    visibility = ["//visibility:public"],
)

models_py_test(
    name = "common_components_test",
    src = "common_components_test.py",
)

test_suite(
    name = "zero_centered_norm_test",
    tests = [":base_common_l20_test"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "base_common_sm120_test_lib",
    testonly = True,
    srcs = [
        "vocab_embedding_test.py",
        "grouped_qk_norm_test.py",
        "vocab_byte_gather_test.py",
        "fp8_quantization_contract_test.py",
        "fp8_dense_gemv_test.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/triton_kernels/common/test:vocab_gather_test_support",
    ],
)

test_suite(
    name = "base_common_sm120_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_components_sm120_test"],
    visibility = ["//visibility:public"],
)
