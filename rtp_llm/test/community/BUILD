load("//rtp_llm/test/community:defs.bzl", "community_py_test")

package(default_visibility = ["//visibility:public"])

# Community / opt-in model unit test suites (default-not-run, manual-only).

_MOD_DEPS = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"]
_ERNIE_MOD_DEPS = [":ernie55_test_helpers"] + _MOD_DEPS
_ERNIE_MODEL_DEPS = _ERNIE_MOD_DEPS + ["//rtp_llm:models", "//rtp_llm/models_py:models"]
_HY4_MOD_DEPS = [":hy4flash_test_helpers"] + _MOD_DEPS
_HY4_MODEL_DEPS = _HY4_MOD_DEPS + ["//rtp_llm:config", "//rtp_llm/models_py:models"]
_INK_MOD_DEPS = [":inkling2_test_helpers"] + _MOD_DEPS
_INK_MODEL_DEPS = _INK_MOD_DEPS + ["//rtp_llm:config", "//rtp_llm:models", "//rtp_llm/models_py:models"]

py_library(
    name = "community_pkg",
    srcs = ["__init__.py"],
    testonly = True,
)

# ----------------------------------------------------------------------------
# ERNIE-5.5-Flash & ECHO MTP
# ----------------------------------------------------------------------------

py_library(
    name = "ernie55_test_helpers",
    srcs = ["ernie55/__init__.py", "ernie55/fake_kv_cache.py", "ernie55/synth_fixtures.py"],
    testonly = True,
    deps = [":community_pkg"] + _MOD_DEPS,
)

community_py_test(
    name = "ernie55_config_weight_test",
    srcs = ["ernie55/ernie55_config_weight_test.py"],
    deps = ["//rtp_llm:safetensors", "//rtp_llm:testlib"],
)
community_py_test(
    name = "ernie55_modules_oracle_test",
    srcs = ["ernie55/ernie55_modules_oracle_test.py"],
    size = "small",
    env = {"GPU_COUNT": "0"},
    deps = _ERNIE_MOD_DEPS,
)
community_py_test(
    name = "ernie55_renderer_test",
    srcs = ["ernie55/ernie55_renderer_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "ernie55_fp8_linear_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_fp8_linear_test.py"],
    deps = _ERNIE_MOD_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_fused_moe_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_fused_moe_test.py"],
    deps = _ERNIE_MOD_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_mhc_kernels_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_mhc_kernels_test.py"],
    deps = _ERNIE_MOD_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_sparse_attn_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_sparse_attn_test.py"],
    deps = _ERNIE_MOD_DEPS + ["//rtp_llm:models"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_w2_attn_graph_test",
    runner = "multi_arch",
    size = "large",
    srcs = ["ernie55/ernie55_w2_attn_graph_test.py"],
    deps = _ERNIE_MODEL_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_paged_forward_test",
    runner = "multi_arch",
    size = "small",
    srcs = ["ernie55/ernie55_paged_forward_test.py"],
    deps = _ERNIE_MODEL_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_mtp_paged_test",
    runner = "multi_arch",
    size = "medium",
    srcs = ["ernie55/ernie55_mtp_paged_test.py"],
    deps = _ERNIE_MODEL_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_preview_dspark_test",
    runner = "multi_arch",
    size = "medium",
    srcs = ["ernie55/ernie55_preview_dspark_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config", "//rtp_llm:safetensors"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_megamoe_prefill_parity_test",
    runner = "multi_arch",
    size = "large",
    timeout = "long",
    gpu_count = 4,
    srcs = ["ernie55/ernie55_megamoe_prefill_parity_test.py"],
    deps = _ERNIE_MOD_DEPS + [
        "//rtp_llm:config",
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/models_py/distributed:deepep_wrapper",
    ],
    register_arm = False,
)
community_py_test(
    name = "ernie55_prefill_zero_sync_test",
    runner = "multi_arch",
    size = "large",
    srcs = ["ernie55/ernie55_prefill_zero_sync_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_nvfp4_test",
    runner = "multi_arch",
    size = "large",
    srcs = ["ernie55/ernie55_nvfp4_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config", "//rtp_llm/model_loader:loader", "//rtp_llm:safetensors"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_cp_ep_test",
    runner = "multi_arch",
    size = "large",
    gpu_count = 2,
    env = {"RTP_TEST_WATCHDOG_SECONDS": "900"},
    srcs = ["ernie55/ernie55_cp_ep_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config", "//rtp_llm:safetensors"],
    register_arm = False,
)

test_suite(
    name = "ernie55_ut_suite",
    tags = ["manual", "community"],
    tests = [
        ":ernie55_config_weight_test",
        ":ernie55_cp_ep_test_x86",
        ":ernie55_fp8_linear_test_x86",
        ":ernie55_fused_moe_test_x86",
        ":ernie55_mhc_kernels_test_x86",
        ":ernie55_megamoe_prefill_parity_test_x86",
        ":ernie55_modules_oracle_test",
        ":ernie55_mtp_paged_test_x86",
        ":ernie55_nvfp4_test_x86",
        ":ernie55_paged_forward_test_x86",
        ":ernie55_prefill_zero_sync_test_x86",
        ":ernie55_preview_dspark_test_x86",
        ":ernie55_renderer_test",
        ":ernie55_sparse_attn_test_x86",
        ":ernie55_w2_attn_graph_test_x86",
    ],
)

# ----------------------------------------------------------------------------
# LongCat-2.5 & VL
# ----------------------------------------------------------------------------

community_py_test(
    name = "longcat_config_weight_test",
    srcs = ["longcat/longcat_config_weight_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "longcat_renderer_test",
    srcs = ["longcat/longcat_renderer_test.py"],
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "longcat_triton_kernels_test",
    runner = "sm100",
    timeout = "moderate",
    srcs = ["longcat/longcat_triton_kernels_test.py"],
    deps = _MOD_DEPS,
)
community_py_test(
    name = "longcat_fp8_quant_test",
    runner = "sm100",
    timeout = "moderate",
    srcs = ["longcat/longcat_fp8_quant_test.py"],
    deps = _MOD_DEPS,
)
community_py_test(
    name = "longcat_dp_ep_cudagraph_test",
    runner = "sm100",
    timeout = "long",
    gpu_count = 2,
    srcs = ["longcat/longcat_dp_ep_cudagraph_test.py"],
    deps = _MOD_DEPS + ["//rtp_llm:config", "//rtp_llm:models"],
)

test_suite(
    name = "longcat_ut_suite",
    tags = ["manual", "community"],
    tests = [
        ":longcat_config_weight_test",
        ":longcat_dp_ep_cudagraph_test_x86",
        ":longcat_fp8_quant_test_x86",
        ":longcat_renderer_test",
        ":longcat_triton_kernels_test_x86",
    ],
)

# ----------------------------------------------------------------------------
# Hy4-Flash & Hy4-FP8 (with DFly & Engram)
# ----------------------------------------------------------------------------

py_library(
    name = "hy4flash_test_helpers",
    srcs = ["hy4flash/__init__.py", "hy4flash/hy4flash_test_helpers.py"],
    testonly = True,
    deps = [":community_pkg", "//rtp_llm/models_py:modules", "//rtp_llm:torch"],
)

community_py_test(
    name = "hy4flash_config_weight_test",
    srcs = ["hy4flash/hy4flash_config_weight_test.py"],
    deps = [":hy4flash_test_helpers", "//rtp_llm:testlib"],
)
community_py_test(
    name = "hy4flash_mm_test",
    srcs = ["hy4flash/hy4flash_mm_test.py"],
    deps = ["//rtp_llm:multimodal", "//rtp_llm:testlib"],
)
community_py_test(
    name = "hy4flash_mm_vit_sep_test",
    srcs = ["hy4flash/hy4flash_mm_vit_sep_test.py"],
    env = {"GPU_COUNT": "1"},
    deps = ["//rtp_llm:multimodal", "//rtp_llm:testlib"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    tags = ["manual", "SM103_CU13"],
)
community_py_test(
    name = "hy4flash_modules_oracle_test",
    srcs = ["hy4flash/hy4flash_modules_oracle_test.py"],
    deps = _HY4_MOD_DEPS,
)
community_py_test(
    name = "hy4flash_dfly_test",
    srcs = ["hy4flash/hy4flash_dfly_test.py"],
    deps = _HY4_MOD_DEPS,
)
community_py_test(
    name = "hy4flash_renderer_test",
    srcs = ["hy4flash/hy4flash_renderer_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "hy4flash_model_desc_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_model_desc_test.py"],
    deps = _HY4_MOD_DEPS + ["//rtp_llm/models_py:models"],
)
community_py_test(
    name = "hy4flash_paged_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_paged_test.py"],
    deps = _HY4_MODEL_DEPS,
)
community_py_test(
    name = "hy4flash_flash_mla_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_flash_mla_test.py"],
    deps = _HY4_MOD_DEPS,
)
community_py_test(
    name = "hy4flash_ihc_kernels_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_ihc_kernels_test.py"],
    deps = _HY4_MOD_DEPS,
)
community_py_test(
    name = "hy4flash_attn_kernels_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_attn_kernels_test.py"],
    deps = _HY4_MOD_DEPS + ["//rtp_llm:config"],
)
community_py_test(
    name = "hy4flash_indexer_kernels_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_indexer_kernels_test.py"],
    deps = _HY4_MOD_DEPS + ["//rtp_llm:config"],
)
community_py_test(
    name = "hy4flash_moe_kernels_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_moe_kernels_test.py"],
    deps = _HY4_MOD_DEPS + ["//rtp_llm:config"],
)
community_py_test(
    name = "hy4flash_engram_uva_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_engram_uva_test.py"],
    deps = _HY4_MOD_DEPS,
)
community_py_test(
    name = "hy4flash_dfly_kernels_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_dfly_kernels_test.py"],
    deps = _HY4_MOD_DEPS,
)
community_py_test(
    name = "hy4flash_1m_chunked_prefill_test",
    runner = "sm100",
    srcs = ["hy4flash/hy4flash_1m_chunked_prefill_test.py"],
    deps = _HY4_MODEL_DEPS,
)
community_py_test(
    name = "hy4flash_nvfp4_test",
    runner = "sm100",
    timeout = "moderate",
    srcs = ["hy4flash/hy4flash_nvfp4_test.py"],
    deps = _HY4_MODEL_DEPS,
)

test_suite(
    name = "hy4flash_ut_suite",
    tags = ["manual", "community"],
    tests = [
        ":hy4flash_1m_chunked_prefill_test_x86",
        ":hy4flash_attn_kernels_test_x86",
        ":hy4flash_config_weight_test",
        ":hy4flash_dfly_kernels_test_x86",
        ":hy4flash_dfly_test",
        ":hy4flash_engram_uva_test_x86",
        ":hy4flash_flash_mla_test_x86",
        ":hy4flash_ihc_kernels_test_x86",
        ":hy4flash_indexer_kernels_test_x86",
        ":hy4flash_mm_test",
        ":hy4flash_model_desc_test_x86",
        ":hy4flash_modules_oracle_test",
        ":hy4flash_moe_kernels_test_x86",
        ":hy4flash_nvfp4_test_x86",
        ":hy4flash_paged_test_x86",
        ":hy4flash_renderer_test",
    ],
)

# ----------------------------------------------------------------------------
# Inkling-2-Small & Inkling-2-Mini (Loop)
# ----------------------------------------------------------------------------

py_library(
    name = "inkling2_test_helpers",
    srcs = ["inkling2/__init__.py", "inkling2/inkling2_test_helpers.py"],
    testonly = True,
    deps = [":community_pkg"] + _MOD_DEPS,
)

community_py_test(
    name = "inkling2_config_weight_test",
    srcs = ["inkling2/inkling2_config_weight_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "inkling2_renderer_test",
    srcs = ["inkling2/inkling2_renderer_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "inkling2_mm_test",
    runner = "sm100",
    srcs = ["inkling2/inkling2_mm_test.py"],
    deps = ["//rtp_llm:multimodal", "//rtp_llm:testlib"],
)
community_py_test(
    name = "test_inkling2_model",
    runner = "sm100",
    size = "medium",
    timeout = "moderate",
    srcs = ["inkling2/test_inkling2_model.py"],
    deps = _INK_MODEL_DEPS,
)
community_py_test(
    name = "test_attn_res",
    runner = "sm100",
    timeout = "moderate",
    srcs = ["inkling2/test_attn_res.py"],
    deps = _INK_MOD_DEPS,
)
community_py_test(
    name = "test_sconv",
    runner = "sm100",
    timeout = "moderate",
    srcs = ["inkling2/test_sconv.py"],
    deps = _INK_MOD_DEPS,
)
community_py_test(
    name = "test_attention",
    runner = "sm100",
    timeout = "long",
    srcs = ["inkling2/test_attention.py"],
    deps = _INK_MOD_DEPS,
)
community_py_test(
    name = "test_moe",
    runner = "sm100",
    timeout = "moderate",
    srcs = ["inkling2/test_moe.py"],
    deps = _INK_MOD_DEPS,
)
community_py_test(
    name = "test_inkling2_mtp",
    runner = "sm100",
    size = "large",
    timeout = "long",
    gpu_count = 2,
    srcs = [
        "inkling2/__init__.py",
        "inkling2/test_inkling2_model.py",
        "inkling2/test_inkling2_mtp.py",
    ],
    main = "inkling2/test_inkling2_mtp.py",
    deps = [":community_pkg"] + _INK_MODEL_DEPS,
)

test_suite(
    name = "inkling2_ut_suite",
    tags = ["manual", "community"],
    tests = [
        ":inkling2_config_weight_test",
        ":inkling2_mm_test_x86",
        ":inkling2_renderer_test",
        ":test_attention_x86",
        ":test_attn_res_x86",
        ":test_inkling2_model_x86",
        ":test_inkling2_mtp_x86",
        ":test_moe_x86",
        ":test_sconv_x86",
    ],
)

# ----------------------------------------------------------------------------
# Top-level opt-in community aggregates
# ----------------------------------------------------------------------------

test_suite(
    name = "community_ut_suite",
    tags = ["manual", "community"],
    tests = [
        ":ernie55_ut_suite",
        ":hy4flash_ut_suite",
        ":inkling2_ut_suite",
        ":longcat_ut_suite",
    ],
)

test_suite(
    name = "community_smoke_suite",
    tags = ["manual", "community"],
    tests = ["//rtp_llm/test/smoke:smoke_community"],
)
