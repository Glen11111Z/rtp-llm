load("//rtp_llm/models_py/test:defs.bzl", "models_py_test")

package(default_visibility = ["//visibility:public"])

models_py_test(
    name = "ple_gather_triton_test",
    src = "ple_gather_triton_test.py",
    gpu = "L20_CU13",
)

py_library(
    name = "qwen4_ple_sm120_test_lib",
    testonly = True,
    srcs = [
        "ple_outer_residual_test.py",
        "ple_hash_triton_test.py",
        "gate_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/modules/qwen4_exp/test:math_references",
        "//rtp_llm/models_py/modules/qwen4_exp/test:test_support",
    ],
)

test_suite(
    name = "qwen4_ple_sm120_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_qsa_gdn_moe_sm120_test"],
)

models_py_test(
    name = "ple_read_blocks_test",
    src = "ple_read_blocks_test.py",
    gpu = "L20_CU13",
)
