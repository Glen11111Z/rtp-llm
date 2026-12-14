package(default_visibility = ["//visibility:public"])

py_library(
    name = "gated_residual_sm120_test_lib",
    testonly = True,
    srcs = [
        "residual_up_mix_test.py",
        "residual_norm_fp8_test.py",
        "residual_medium_up_mix_test.py",
        "residual_prefill_inject_norm_test.py",
        "residual_inject_projection_test.py",
        "residual_splitk_inject_test.py",
        "residual_prefill_up_mix_test.py",
        "epilogue_mix_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/modules/hybrid/test:residual_fixtures",
    ],
)

test_suite(
    name = "gated_residual_sm120_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_qsa_gdn_moe_sm120_test"],
)
