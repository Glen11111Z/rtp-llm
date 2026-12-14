load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")
load("@arch_config//:arch_select.bzl", "requirement")

requirement(["numpy"])

test_envs = {}

cuda13_sm100_py_test(
    name = "stable_topk_test",
    srcs = ["stable_topk_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    only_x86 = True,
)

models_py_merged_test(
    name = "hybrid_l20_test",
    srcs = [
        "dense_mlp_parallelism_test.py",
        "decode_metadata_contract_test.py",
        "indexer_paged_contract_test.py",
        "residual_inject_projection_test.py",
    ],
    gpu = "L20_CU13",
    deps = [
        ":residual_fixtures",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

test_suite(
    name = "dense_mlp_parallelism_test",
    tests = [":hybrid_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "decode_metadata_contract_test",
    tests = [":hybrid_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "indexer_paged_contract_test",
    tests = [":hybrid_l20_test"],
    visibility = ["//visibility:public"],
)

flashinfer_test_envs = {
    "FLASHINFER_JIT_VERBOSE": "1",  # Enable verbose JIT compilation logs
}

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

# FlashInfer dependencies (包括 apache-tvm-ffi 用于 JIT 编译)
flashinfer_deps = [
    "//rtp_llm:apache-tvm-ffi",
    "//rtp_llm:flashinfer-python",
]

py_test (
    name = "mla_attention_test",
    srcs = [
        "mla_attention_ref.py",
        "mla_attention_test.py",
    ],
    deps = py_test_deps + [
        "//rtp_llm:testlib",
    ] + select({
        "@//:using_cuda12_9_x86": flashinfer_deps,
        "@//:cuda_pre_12_9": flashinfer_deps,
        "//conditions:default": [],
    }),
    # Verified on L20_CU13 (sm89): 4/4 pass, 0 skips.
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "mla_reuse_cache_test",
    srcs = [
        "mla_attention_ref.py",
        "mla_reuse_cache_test.py",
    ],
    args = [
        "MLATest.test_mlp",
        "MLATest.test_chunked_forward",
        "MLATest.test_chunked_batched_forward",
    ],
    deps = py_test_deps + [
        "//rtp_llm:testlib",
    ] + select({
        "@//:using_cuda12_9_x86": flashinfer_deps,
        "@//:cuda_pre_12_9": flashinfer_deps,
        "//conditions:default": [],
    }),
    # Verified on L20_CU13 (sm89): 4/4 pass, 0 skips.
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "mla_reuse_cache_fp8_test",
    main = "mla_reuse_cache_test.py",
    srcs = [
        "mla_attention_ref.py",
        "mla_reuse_cache_test.py",
    ],
    args = [
        "MLATest.test_fp8_weight_prefill_keeps_quantized_kv_projection",
        "MLATest.test_fp8_kv_chunked_batched_gather",
    ],
    # Run FP8 KV-B projection on H20 with the per-user DeepGEMM JIT cache.
    deps = py_test_deps + [
        "//rtp_llm:testlib",
    ] + select({
        "@//:using_cuda12_9_x86": flashinfer_deps,
        "@//:cuda_pre_12_9": flashinfer_deps,
        "//conditions:default": [],
    }),
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test (
    name = "mla_perf_test",
    srcs = [
        "mla_attention_ref.py",
        "mla_perf_test.py",
    ],
    deps = py_test_deps + [
    ],
    tags = [
        "H20_CU13",
        "manual",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_library(
    name = "dense_mlp_ref_lib",
    testonly = True,
    srcs = ["dense_mlp_ref.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm:utils",
        "//rtp_llm/models_py:models",
    ],
)

models_py_merged_test(
    name = "hybrid_h20_test",
    srcs = [
        "mlp_test.py",
        "flashinfer_jit_test.py",
    ],
    gpu = "H20_CU13",
    env = flashinfer_test_envs,
    # Both tests stay on H20:
    # - mlp_test: (num_tokens=83, hidden_size=8192, bfloat16) fails allclose on sm86
    #   due to bf16 accumulation order but passes on H20.
    # - flashinfer_jit_test: flashinfer_mla.py skips fa3 warmup when is_sm90a_supported()
    #   is false, which would silently drop 2 of 4 warmed modules off H20.
    tags = ["open_skip"],
    deps = [
        ":dense_mlp_ref_lib",
        "//rtp_llm:config",
        "//rtp_llm:utils",
        "//rtp_llm/models_py:models",
        "//rtp_llm/test/model_test/test_util",
    ],
)

test_suite(
    name = "mlp_test",
    tests = [":hybrid_h20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "flashinfer_jit_test",
    tests = [":hybrid_h20_test"],
    visibility = ["//visibility:public"],
)

# Zero-CUDA mock contract test (CUDA_VERSION_OK = False); keeps H20 host image
# solely for librtp_compute_ops import while reserving zero GPUs.
py_test(
    name = "indexer_test",
    srcs = [
        "indexer_ref.py",
        "indexer_test.py",
    ],
    deps = py_test_deps + [
        "//rtp_llm:testlib",
    ],
    env = {"GPU_COUNT": "0"},
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "0",
    },
)

py_library(
    name = "hybrid_residual_sm120_test_lib",
    testonly = True,
    srcs = [
        "gated_residual_test.py",
        "residual_pending_test.py",
        "residual_up_mix_test.py",
        "residual_norm_fp8_test.py",
        "residual_prefill_up_mix_test.py",
        "residual_prefill_inject_norm_test.py",
        "residual_splitk_inject_test.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":residual_fixtures",
        "//rtp_llm:testlib",
    ],
)

test_suite(
    name = "hybrid_residual_sm120_test",
    tests = ["//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_components_sm120_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "residual_inject_projection_test",
    tests = [":hybrid_l20_test"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "residual_fixtures",
    testonly = True,
    srcs = ["residual_fixtures.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

_ppu_int8_fusion_deps = [
    "//rtp_llm/models_py:models",
    "//rtp_llm/models_py:ppu_modules",
    "//rtp_llm:torch",
]

py_library(
    name = "ppu_int8_fusion_fixtures",
    testonly = True,
    srcs = ["ppu_int8_fusion_fixtures.py"],
    visibility = ["//visibility:public"],
    deps = _ppu_int8_fusion_deps,
)

py_test(
    name = "test_qwen3_ppu_int8_fusion",
    srcs = ["test_qwen3_ppu_int8_fusion.py"],
    tags = ["manual"],
    deps = _ppu_int8_fusion_deps + [":ppu_int8_fusion_fixtures"],
)

py_test(
    name = "test_qwen3_ppu_int8_fusion_semantics",
    srcs = ["test_qwen3_ppu_int8_fusion_semantics.py"],
    tags = ["manual"],
    deps = _ppu_int8_fusion_deps + [":ppu_int8_fusion_fixtures"],
)

py_test(
    name = "test_dense_mlp_legacy_compat",
    srcs = ["test_dense_mlp_legacy_compat.py"],
    tags = ["manual"],
    deps = _ppu_int8_fusion_deps,
)

py_test(
    name = "test_qwen3_ppu_int8_fusion_baseline_consistency",
    srcs = ["test_qwen3_ppu_int8_fusion_baseline_consistency.py"],
    tags = ["manual"],
    deps = ["//rtp_llm:torch", ":numpy"],
)

py_binary(
    name = "dump_qwen3_ppu_int8_baseline",
    srcs = ["dump_qwen3_ppu_int8_baseline.py"],
    tags = ["manual"],
    deps = _ppu_int8_fusion_deps + [
        "//rtp_llm/models_py/standalone:auto_model",
        ":numpy",
    ],
)
