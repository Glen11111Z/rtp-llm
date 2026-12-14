load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

package(default_visibility = ["//visibility:public"])

py_library(
    testonly = True,
    name = "prefill_reference",
    srcs = ["reference.py"],
    deps = ["//rtp_llm:testlib"],
)

models_py_merged_test(
    name = "gdn_sm120_test",
    srcs = [
        "norm_test.py",
        "norm_quant_test.py",
        "prefill_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        ":prefill_reference",
    ],
)
