load("//rtp_llm/models_py/modules/dsv4/test:defs.bzl", "dsv4_sm100_py_test")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test_group")

package(default_visibility = ["//visibility:public"])

dsv4_sm100_py_test(
    name = "test_decode_smallops_fusion",
    args = ["-s"],
    only_arm = True,
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:testlib",
        "//rtp_llm:deep_gemm",
        "//rtp_llm/models_py/modules/dsv4/test:dsv4_test_utils",
        "//rtp_llm/models_py/modules/dsv4/fp8/test:fp8_test_utils",
        "//rtp_llm/models_py/modules/dsv4/fp8/test:mega_attention_test_utils",
    ],
    timeout = "long",
)

dsv4_sm100_py_test(
    name = "test_dspark_decode_smallops",
    args = ["-s"],
    only_arm = True,
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
        "//rtp_llm:deep_gemm",
        "//rtp_llm/models_py/modules/dsv4/test:dsv4_test_utils",
    ],
    timeout = "long",
)

cuda13_sm100_py_test_group(
    name = "dsv4_decode_smallops_sm103_group_0",
    srcs = [
        "test_decode_smallops_fusion.py",
        "test_dspark_decode_smallops.py",
    ],
    args = ["-s"],
    tags = ["dsv4_cuda13"],
    timeout = "long",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:testlib",
        "//rtp_llm:deep_gemm",
        "//rtp_llm/models_py/modules/dsv4/test:dsv4_test_utils",
        "//rtp_llm/models_py/modules/dsv4/fp8/test:fp8_test_utils",
        "//rtp_llm/models_py/modules/dsv4/fp8/test:mega_attention_test_utils",
    ],
)
