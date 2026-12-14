load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test_group")

cuda13_sm100_py_test_group(
    name = "triton_kernels_sm103_group_0",
    srcs = [
        "fast_launch_test.py",
        "legacy_fp8_indexer_score_test.py",
    ],
    deps = [
        "//rtp_llm/models_py/triton_kernels:fast_launch",
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "linear_replay_test",
    srcs = ["linear_replay_test.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:triton_kernels",
        "//rtp_llm:torch",
        "//rtp_llm:triton",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
)
