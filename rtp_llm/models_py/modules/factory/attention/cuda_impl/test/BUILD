# Test configuration for PyFlashinferDecodeAttnOp

load("@arch_config//:arch_select.bzl", "requirement")
load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

requirement(["filelock"])

CUDA13_X86_ONLY = select({
    "@//:using_cuda13_x86": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

py_test(
    name = "generation_prefill_rope_cache_test",
    srcs = ["generation_prefill_rope_cache_test.py"],
    data = ["//:th_transformer"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
        "//rtp_llm:flashinfer-python",
    ],
    target_compatible_with = CUDA13_X86_ONLY,
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test(
    name = "test_beam_search_cascade",
    srcs = ["test_beam_search_cascade.py"],
    data = ["//:th_transformer"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
        "//rtp_llm:flashinfer-python",
    ],
    target_compatible_with = CUDA13_X86_ONLY,
    tags = ["RTX_5000_PRO_CU13"],
    exec_properties = {"gpu": "RTX_5000_PRO_CU13"},
)

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

# FlashInfer dependencies (包括 apache-tvm-ffi 用于 JIT 编译)
flashinfer_deps = [
    "//rtp_llm:apache-tvm-ffi",
    "//rtp_llm:flashinfer-python",
    "//rtp_llm:flashinfer-cubin",
]

# Library for attention reference implementation
py_library(
    name = "atten_test_util",
    srcs = ["atten_test_util.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm/models_py:modules",
    ],
)

py_test (
    name = "trtllm_gen_test",
    srcs = ["trtllm_gen_test.py"],
    deps = [
        ":atten_test_util",
        "//rtp_llm:testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = [
        "SM103_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM103_CU13",
        "gpu_count": "1",
    },
    target_compatible_with = CUDA13_X86_ONLY,
)

py_test(
    name = "trtllm_gen_test_arm",
    srcs = ["trtllm_gen_test.py"],
    main = "trtllm_gen_test.py",
    deps = [
        ":atten_test_util",
        "//rtp_llm:testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = [
        "SM100_ARM_CU13",
        "open_skip",
    ],
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
    target_compatible_with = select({
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

flashinfer_test_deps = py_test_deps + select({
    "@//:using_cuda13_x86": flashinfer_deps,
    "//conditions:default": [],
})

py_test(
    name = "dynamic_decode_replay_test",
    srcs = ["dynamic_decode_replay_test.py", "base_attention_test.py"],
    main = "dynamic_decode_replay_test.py",
    deps = flashinfer_test_deps,
    env = {"GPU_COUNT": "1"},
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cu12_9_or_13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_library(
    name = "attention_test_support",
    testonly = True,
    srcs = [
        "attention_ref.py",
        "base_attention_test.py",
    ],
    imports = ["."],
    deps = flashinfer_test_deps,
)

py_library(
    name = "trt_test_support",
    testonly = True,
    srcs = [
        "trt_tests/test_trt_base.py",
        "trt_tests/trt_test_utils.py",
    ],
    deps = [
        ":attention_test_support",
        "//rtp_llm/test/utils:test_util",
    ],
)

# Consolidated same-arch FlashInfer/FA3/XQA/TRTLLM suites (preserving legacy
# test_suite aliases for direct invocation while amortizing process startup and
# JIT warmup within each GPU architecture).
models_py_merged_test(
    name = "flashinfer_mha_prefill_sm90_test",
    srcs = [
        "test_flashinfer_prefill/test_py_flashinfer_hybrid_mha_prefill.py",
        "test_flashinfer_prefill/test_py_flashinfer_paged_mha_prefill.py",
        "test_flashinfer_prefill/test_py_flashinfer_ragged_mha_prefill.py",
    ],
    gpu = "H20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [":attention_test_support"],
    target_compatible_with = CUDA13_X86_ONLY,
)

# Includes test_py_flashinfer_paged_prefill_cuda_graph (must stay on H20: FA3
# FP8-Q path gates on is_sm90()) and dynamic_decode_xqa_test + FA3 graph geometry.
models_py_merged_test(
    name = "flashinfer_decode_and_xqa_sm90_test",
    srcs = [
        "test_py_flashinfer_mha_decode.py",
        "test_flashinfer_prefill/test_py_flashinfer_paged_prefill_cuda_graph.py",
        "test_flash_attn_3.py",
        "dynamic_decode_xqa_test.py",
    ],
    gpu = "H20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [":attention_test_support"],
    target_compatible_with = CUDA13_X86_ONLY,
)

models_py_merged_test(
    name = "trtllm_fmha_v2_sm90_test",
    srcs = [
        "test_trtllm_fmha_v2_prefill.py",
        "test_trtllm_fmha_v2_paged_prefill.py",
    ],
    gpu = "H20_CU13",
    tags = ["cuda13"],
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [
        ":attention_test_support",
        ":trt_test_support",
    ],
    target_compatible_with = CUDA13_X86_ONLY,
)

models_py_merged_test(
    name = "flashinfer_mha_sm8x_test",
    srcs = [
        "test_py_flashinfer_mha_decode.py",
        "test_flashinfer_prefill/test_py_flashinfer_ragged_mha_prefill.py",
        "test_flashinfer_prefill/test_py_flashinfer_paged_mha_prefill.py",
        "test_flashinfer_prefill/test_py_flashinfer_hybrid_mha_prefill.py",
    ],
    gpu = "L20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [":attention_test_support"],
    target_compatible_with = CUDA13_X86_ONLY,
)

models_py_merged_test(
    name = "flashinfer_and_trtllm_sm12x_test",
    srcs = [
        "test_py_flashinfer_mha_decode.py",
        "test_flashinfer_prefill/test_py_flashinfer_ragged_mha_prefill.py",
        "test_flashinfer_prefill/test_py_flashinfer_paged_mha_prefill.py",
        "test_flashinfer_prefill/test_py_flashinfer_hybrid_mha_prefill.py",
        "test_trtllm_fmha_v2_prefill.py",
        "test_trtllm_fmha_v2_paged_prefill.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [
        ":attention_test_support",
        ":trt_test_support",
    ],
    target_compatible_with = CUDA13_X86_ONLY,
)

[
    test_suite(
        name = alias_name,
        tests = [merged_target],
        visibility = ["//visibility:public"],
    )
    for alias_name, merged_target in [
        ("test_py_flashinfer_hybrid_mha_prefill_sm90", ":flashinfer_mha_prefill_sm90_test"),
        ("test_py_flashinfer_paged_mha_prefill_sm90", ":flashinfer_mha_prefill_sm90_test"),
        ("test_py_flashinfer_ragged_mha_prefill_sm90", ":flashinfer_mha_prefill_sm90_test"),
        ("test_py_flashinfer_mha_decode_sm90", ":flashinfer_decode_and_xqa_sm90_test"),
        ("test_py_flashinfer_paged_prefill_cuda_graph", ":flashinfer_decode_and_xqa_sm90_test"),
        ("test_flash_attn_3_graph_geometry", ":flashinfer_decode_and_xqa_sm90_test"),
        ("dynamic_decode_xqa_test", ":flashinfer_decode_and_xqa_sm90_test"),
        ("test_trtllm_fmha_v2_prefill_sm90", ":trtllm_fmha_v2_sm90_test"),
        ("test_trtllm_fmha_v2_paged_prefill_sm90", ":trtllm_fmha_v2_sm90_test"),
        ("test_py_flashinfer_mha_decode_sm8x", ":flashinfer_mha_sm8x_test"),
        ("test_py_flashinfer_ragged_mha_prefill_sm8x", ":flashinfer_mha_sm8x_test"),
        ("test_py_flashinfer_paged_mha_prefill_sm8x", ":flashinfer_mha_sm8x_test"),
        ("test_py_flashinfer_hybrid_mha_prefill_sm8x", ":flashinfer_mha_sm8x_test"),
        ("test_py_flashinfer_mha_decode_sm12x", ":flashinfer_and_trtllm_sm12x_test"),
        ("test_py_flashinfer_ragged_mha_prefill_sm12x", ":flashinfer_and_trtllm_sm12x_test"),
        ("test_py_flashinfer_paged_mha_prefill_sm12x", ":flashinfer_and_trtllm_sm12x_test"),
        ("test_py_flashinfer_hybrid_mha_prefill_sm12x", ":flashinfer_and_trtllm_sm12x_test"),
        ("test_trtllm_fmha_v2_prefill_sm12x", ":flashinfer_and_trtllm_sm12x_test"),
        ("test_trtllm_fmha_v2_paged_prefill_sm12x", ":flashinfer_and_trtllm_sm12x_test"),
    ]
]

py_test(
    name = "test_xqa",
    srcs = [
        "attention_ref.py",
        "base_attention_test.py",
        "test_xqa.py",
    ],
    deps = py_test_deps + [
        "//rtp_llm/test/utils:test_util",
    ] + select({
        "@//:using_cuda13_x86": ["//rtp_llm:rtp-kernel"],
        "//conditions:default": [],
    }),
    tags = [
        "H20_CU13",
        "cuda13",
    ],
    # DeepJIT (rtp-kernel's C++ disk cache) keys its directory off $HOME and
    # hard-fails when HOME is empty ("HOME environment variable must not be
    # empty", cache/disk.hpp); the python layer exposes no cache-dir override,
    # so DG_JIT_CACHE_DIR (deep_gemm) is not the knob for this test. Inherit the
    # real HOME to reuse the per-user cache; test_xqa.py keeps a writable
    # fallback for direct runs outside Bazel.
    env_inherit = ["HOME"],
    target_compatible_with = CUDA13_X86_ONLY,
    exec_properties = {
        "gpu": "H20_CU13",
    },
)

# Benchmark for FlashInfer tensor cores performance comparison
py_test(
    name = "bench_flashinfer_tensor_cores",
    srcs = [
        "bench_flashinfer_tensor_cores.py",
        "bench_utils.py",
    ],
    deps = py_test_deps,
    tags = [
        "H20_CU13",
        "manual",
    ],  # manual tag for benchmark tests
    exec_properties = {
        "gpu": "H20_CU13",
    },
    target_compatible_with = CUDA13_X86_ONLY,
)

# Test for MhaRotaryEmbeddingOp - RoPE implementation for MHA
# Verified on sm86: 1 test, 1 pass, 0 skips. RoPE is arch-agnostic and the
# FlashInfer fa2 fallback works, so this runs on the default A10 worker.
py_test(
    name = "test_mha_rotary_emb",
    srcs = [
        "test_flashinfer_prefill/test_mha_rotary_emb.py",
    ],
    deps = flashinfer_test_deps,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
    target_compatible_with = CUDA13_X86_ONLY,
)

# PrefillImpl BenchTest
# Manual developer benchmark; correctness is covered by the test matrix above.
py_test(
    name = "bench_prefill_impls",
    main = "bench/bench_prefill_impls.py",
    srcs = [
        "base_attention_test.py",
        "bench/bench_prefill_impls.py",
        "bench/core.py",
        "bench/prefill_benches.py",
        "bench/scheduler.py",
        "bench_utils.py",
    ],
    args = [
        "--q-dtype=bf16",
        "--kv-cache-dtype=bf16,fp8",
        "--input-len=4096,8192,16384,65536,131072",
        "--reuse-cache-ratio=0,0.3,0.7,0.9",
        "--batch-size=1",
        "--preset=qwen3-8b",
        "--page-size=64",
        "--repeat=15",
    ],
    env = {"GPU_COUNT": "1"},
    deps = py_test_deps + [
        ":filelock",
        "//rtp_llm/test/utils:test_util",
    ] + select({
        "@//:using_cuda13_x86": flashinfer_deps + ["//rtp_llm:rtp-kernel"],
        "//conditions:default": [],
    }),
    tags = [
        "H20_CU13",
        "cuda13",
        "manual",
    ],
    target_compatible_with = CUDA13_X86_ONLY,
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "1",
    },
)
