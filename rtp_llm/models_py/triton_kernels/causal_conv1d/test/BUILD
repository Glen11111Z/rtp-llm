load("@arch_config//:arch_select.bzl", "requirement")
load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

requirement([
    "triton",
    "torch",
    "numpy",
])

models_py_merged_test(
    name = "causal_conv1d_l20_test",
    srcs = [
        "test_casual_conv1d_prefill.py",
        "test_casual_conv1d_decode.py",
    ],
    gpu = "L20_CU13",
    testlib = "//rtp_llm/test/utils:test_util",
    deps = [
        "//rtp_llm/models_py/triton_kernels:causal_conv1d",
        ":numpy",
        ":torch",
        ":triton",
    ],
)

[
    test_suite(
        name = alias,
        tags = ["manual"],
        tests = [":causal_conv1d_l20_test"],
    )
    for alias in [
        "test_casual_conv1d_prefill",
        "test_casual_conv1d_decode",
    ]
]
