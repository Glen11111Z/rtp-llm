load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test", "models_py_test")

package(default_visibility = ["//visibility:public"])

_FIXTURE_DEPS = [
    ":fixtures",
    ":qsa_fixtures",
]

py_library(
    name = "fixtures",
    srcs = ["fixtures.py"] + ["ple_page_reference.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
    ],
)

py_library(
    name = "qsa_fixtures",
    srcs = ["qsa_fixtures.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
    ],
)

models_py_merged_test(
    name = "qwen4_runtime_ple_l20_test",
    srcs = [
        "mtp_test.py",
        "ple_cache_test.py",
        "ple_graph_test.py",
        "ple_host_test.py",
        "ple_prefetch_test.py",
        "pp_test.py",
    ],
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_merged_test(
    name = "qwen4_runtime_qsa_l20_test",
    srcs = [
        "qsa_cache_test.py",
        "qsa_graph_test.py",
        "qsa_mtp_test.py",
        "qsa_wiring_test.py",
        "wiring_test.py",
    ],
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

test_suite(
    name = "mtp_test",
    tests = [":qwen4_runtime_ple_l20_test"],
)

test_suite(
    name = "ple_cache_test",
    tests = [":qwen4_runtime_ple_l20_test"],
)

test_suite(
    name = "ple_graph_test",
    tests = [":qwen4_runtime_ple_l20_test"],
)

models_py_merged_test(
    name = "qwen4_runtime_sm120_test",
    srcs = [
        "ple_graph_test.py",
        "qsa_mtp_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = _FIXTURE_DEPS,
)

test_suite(
    name = "ple_graph_test_sm120",
    tests = [":qwen4_runtime_sm120_test"],
)

test_suite(
    name = "ple_host_test",
    tests = [":qwen4_runtime_ple_l20_test"],
)

test_suite(
    name = "ple_prefetch_test",
    tests = [":qwen4_runtime_ple_l20_test"],
)

test_suite(
    name = "pp_test",
    tests = [":qwen4_runtime_ple_l20_test"],
)

test_suite(
    name = "qsa_cache_test",
    tests = [":qwen4_runtime_qsa_l20_test"],
)

test_suite(
    name = "qsa_graph_test",
    tests = [":qwen4_runtime_qsa_l20_test"],
)

test_suite(
    name = "qsa_mtp_test",
    tests = [":qwen4_runtime_qsa_l20_test"],
)

test_suite(
    name = "qsa_mtp_sm120_test",
    tests = [":qwen4_runtime_sm120_test"],
)

test_suite(
    name = "qsa_wiring_test",
    tests = [":qwen4_runtime_qsa_l20_test"],
)

test_suite(
    name = "wiring_test",
    tests = [":qwen4_runtime_qsa_l20_test"],
)

test_suite(
    name = "qwen4_runtime",
    tests = [
        ":qwen4_runtime_ple_l20_test",
        ":qwen4_runtime_qsa_l20_test",
    ],
)
