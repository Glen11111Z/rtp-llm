load(":defs.bzl", "SMOKE_FRAMEWORK_DEPS")
package(default_visibility = ["//visibility:public"])

# Framework source files for cross-package smoke tests.
# Used as data dep (not srcs/deps) so internal smoke targets can merge their
# own smoke/ children through smoke.__path__ without duplicating runner srcs.
filegroup(
    name = "smoke_framework_srcs",
    srcs = glob(
        ["*.py"],
        exclude = ["*_test.py"],
    ),
)

py_test(
    name = "disk_path_preparation_test",
    srcs = glob(
        ["*.py"],
        exclude = ["entry.py"],
    ),
    main = "disk_path_preparation_test.py",
    imports = [".."],
    env = {"GPU_COUNT": "0"},
    deps = SMOKE_FRAMEWORK_DEPS,
)


py_test(
    name = "openai_comparer_test",
    srcs = glob(
        ["*.py", "test/openai_comparer_test.py"],
        exclude = ["entry.py"],
    ),
    main = "test/openai_comparer_test.py",
    imports = [".."],
    env = {"GPU_COUNT": "0"},
    deps = SMOKE_FRAMEWORK_DEPS,
)

py_test(
    name = "anthropic_comparer_test",
    srcs = glob(
        ["*.py", "test/anthropic_comparer_test.py"],
        exclude = ["entry.py"],
    ),
    main = "test/anthropic_comparer_test.py",
    imports = [".."],
    env = {"GPU_COUNT": "0"},
    deps = SMOKE_FRAMEWORK_DEPS,
)

py_test(
    name = "remote_cache_cleanup_test",
    srcs = glob(["*.py"], exclude = ["entry.py"]),
    main = "remote_cache_cleanup_test.py",
    imports = [".."],
    env = {"GPU_COUNT": "0"},
    deps = SMOKE_FRAMEWORK_DEPS,
)

py_test(
    name = "dash_cancel_state_test",
    srcs = [
        "dash_cancel_state.py",
        "dash_cancel_state_test.py",
    ],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "comparison_utils_test",
    srcs = [
        "comparison_utils.py",
        "comparison_utils_test.py",
    ],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "writeback_acceptance_test",
    srcs = [
        "writeback_acceptance.py",
        "writeback_acceptance_test.py",
    ],
    env = {"GPU_COUNT": "0"},
)

exports_files([
    "entry.py",
    "data/prompt_candidates.json",
])

py_test(
    name = "writeback_smoke_test",
    srcs = glob(["*.py"], exclude = ["entry.py"]),
    main = "writeback_smoke_test.py",
    imports = [".."],
    data = ["data/model/qwen25/q_r_dp_sep_p2p_writeback.json"],
    env = {"GPU_COUNT": "0"},
    deps = SMOKE_FRAMEWORK_DEPS,
)

filegroup(
    name = "smoke_model_configs",
    srcs = glob(["data/model/**/*.json"]),
)

filegroup(
    name = "qwen3_8b_task_info",
    srcs = ["data/model/qwen3/q_r_new_model_py.json"],
)

# ============================================================================
# Open-source smoke test suites (platform-grouped)
# ============================================================================

load("//rtp_llm/test/smoke:suites_h20_oss.bzl", "h20_oss_suites")
load("//rtp_llm/test/smoke:suites_cuda13.bzl", "cuda13_suites")
load("//rtp_llm/test/smoke:suites_sm8x.bzl", "sm8x_suites")
load("//rtp_llm/test/smoke:suites_sm100.bzl", "sm100_suites")
load("//rtp_llm/test/smoke:suites_sm120.bzl", "sm120_suites")
load("//rtp_llm/test/smoke:suites_rocm_oss.bzl", "rocm_oss_suites")
load("//rtp_llm/test/smoke:suites_kv_cache_p2p.bzl", "kv_cache_p2p_suites")
load("//rtp_llm/test/smoke:suites_pp.bzl", "pp_suites")
load("//rtp_llm/test/smoke:suites_ppu.bzl", "ppu_suites")
load("//rtp_llm/test/smoke:suites_community.bzl", "community_smoke_suites")


h20_oss_suites()
cuda13_suites()
sm8x_suites()
sm100_suites()
sm120_suites()
rocm_oss_suites()
kv_cache_p2p_suites()
pp_suites(gpu_type = ["PPU-ZW810E"])
ppu_suites()
community_smoke_suites()

# ============================================================================
# Top-level CI suites (OSS plus public PPU tests)
# ============================================================================

test_suite(
    name = "maga_model_smoke_light",
    tests = [
        ":smoke_h20_dense",
        ":smoke_h20_eagle",
        ":smoke_sm8x_basic",
        ":smoke_kv_cache_light",
        ":smoke_sm120_basic",
        ":smoke_ppu_basic",
    ],
)

test_suite(
    name = "maga_model_smoke",
    tests = [
        ":scr_checkpoint_steady_state_test",
        ":smoke_h20_mla",
        ":smoke_h20_moe",
        ":smoke_h20_next",
        ":smoke_h20_kimi_linear",
        ":smoke_p2p",
        ":smoke_pp",
        ":smoke_h20_grammar_heavy",
        ":smoke_kv_cache_hybrid",
        ":smoke_cuda_remote_cache",
        ":smoke_sm8x_vl",
        ":smoke_rocm_basic",
        ":smoke_rocm_dense",
        ":smoke_rocm_moe",
        ":smoke_rocm_qwen35_mrope_cg",
        ":smoke_rocm_eagle",
        ":smoke_rocm_pd",
        ":smoke_rocm_embedding",
        ":smoke_rocm_jit_remote_cache",
        ":smoke_sm120_dense",
        ":smoke_sm120_moe",
        ":smoke_sm120_qwen4_exp",
        ":smoke_ppu_pd",
        ":smoke_ppu_qwen35_basic",
        ":smoke_ppu_qwen35_func",
    ],
)

test_suite(
    name = "smoke_sm10x_arm",
    tags = ["manual"],
    tests = [
        ":smoke_cuda13_arm",
        ":smoke_flexlb_arm",
    ],
)

test_suite(
    name = "smoke_ppu_light",
    tags = ["manual"],
    tests = [
        ":maga_model_smoke_light",
        "//rtp_llm/models_py/modules/factory/attention/ppu_impl/test:test_fa3_decode_padding",
        "//rtp_llm/models_py/kernels/ppu/int8_kernel/test:test_int8_quant",
        "//rtp_llm/models_py/kernels/ppu/test:test_deepgemm_wrapper",
        "//rtp_llm/models_py/kernels/ppu/test:test_deepgemm_masked_graph",
    ],
)

py_library(
    name = "scr_checkpoint_probe",
    srcs = ["scr_checkpoint_probe.py"],
    deps = ["//rtp_llm:psutil"],
)

py_library(
    name = "scr_checkpoint_worker",
    srcs = ["scr_checkpoint_worker.py"],
    deps = [":scr_checkpoint_probe"],
)

py_test(
    name = "scr_checkpoint_probe_test",
    srcs = ["scr_checkpoint_probe_test.py"],
    env = {"GPU_COUNT": "0", "PYTHONNOUSERSITE": "1"},
    deps = [":scr_checkpoint_probe"],
)

cc_binary(
    name = "libscr_pinned_probe.so",
    srcs = ["scr_pinned_probe.cc"],
    linkshared = True,
    linkopts = ["-ldl", "-pthread"],
    tags = ["manual"],
    deps = ["@local_config_cuda//cuda:cupti_headers"],
)

py_test(
    name = "scr_pinned_probe_test",
    srcs = ["scr_pinned_probe_test.py"],
    data = [
        ":libscr_pinned_probe.so",
        "@local_config_cuda//cuda:cupti_dsos",
        "@local_config_cuda//cuda:cudart",
    ],
    env = {"GPU_COUNT": "1", "PYTHONNOUSERSITE": "1"},
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
    deps = [":scr_checkpoint_probe"],
)
