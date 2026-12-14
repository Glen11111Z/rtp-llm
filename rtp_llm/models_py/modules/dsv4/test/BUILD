load(":defs.bzl", "dsv4_py_test", "dsv4_py_test_group")

package(default_visibility = ["//visibility:public"])

_DSV4_TEST_DEPS = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
    "//rtp_llm:testlib",
    ":dsv4_test_utils",
]

_MODEL_TEST_DEPS = [
    "//rtp_llm/models_py:modules",
    "//rtp_llm:testlib",
    ":dsv4_test_utils",
]

# CPU math and mocked transport tests still need the CUDA13 Python import
# closure. Group related files to share Python startup and JIT cache setup.
_CP_HELPER_TESTS = [
    "test_cp_context_build",
    "test_pool_reader",
    "test_cp_kv_allgather_restore",
    "test_cp_slot_mapping",
    "test_cp_attention_merge",
    "test_cp_attention_shard",
    "test_prefill_workspace",
]

_MODEL_CONTRACT_TESTS = [
    "test_mtp_hidden_buffer",
    "test_dspark_cuda_graph_contract",
    "test_dspark_runtime_config",
    "test_prefill_fast_path",
    "test_hc_impl",
    "test_layer_profiler_ranges",
]

# test_prefill_workspace and test_mtp_hidden_buffer hung silently in CI for
# 1.5-2h+ while holding four cards each, starving the pool; their normal
# runtimes are 11.5s and 16.6s. They stay in the lists above so the test_suites
# keep covering them, and are generated outside the grouped targets below so
# they carry an explicit "moderate" (300s) bound. The gpu_lock wrapper's runtime
# watchdog is the independent enforcement, and it also reports the node and
# cards and exits with a distinctive code.

_GPU_TESTS = [
    "test_cp_metadata_triton",
    "test_indexer_topk_backend",
    "test_fused_inv_rope_fp8_quant",
    "test_fused_rmsnorm_rope",
    "test_fused_rmsnorm_fp8_quant",
    "test_rope_only",
]

_CP_INDIVIDUAL_TESTS = ["test_prefill_workspace"]
_CP_GROUP_TESTS = [name for name in _CP_HELPER_TESTS if name not in _CP_INDIVIDUAL_TESTS]
_MODEL_INDIVIDUAL_TESTS = [
    "test_mtp_hidden_buffer",
    "test_hc_impl",
    "test_layer_profiler_ranges",
]
_MODEL_GROUP_TESTS = [name for name in _MODEL_CONTRACT_TESTS if name not in _MODEL_INDIVIDUAL_TESTS]

_DSV4_GROUP_SPECS = [
    (
        "dsv4_cp_group_0",
        _CP_GROUP_TESTS,
        [],
        _DSV4_TEST_DEPS,
    ),
    (
        "dsv4_gpu_group_0",
        _GPU_TESTS,
        [],
        _MODEL_TEST_DEPS,
    ),
    (
        "dsv4_gpu_group_1",
        [
            "test_mega_inv_rope_fp8_quant",
            "test_layer_profiler_ranges",
            "test_prefill_fast_path_cuda",
            "test_dsv4_mhc_post",
        ] + _MODEL_GROUP_TESTS,
        ["//rtp_llm/models_py:ppu_sources"],
        _DSV4_TEST_DEPS + [
            "//rtp_llm/models_py:modules",
            "//rtp_llm/models_py:models",
            "//rtp_llm/models_py:tile_kernels_mhc",
        ],
    ),
    (
        "dsv4_gpu_group_2",
        [
            "test_dsv4_mega_mhc",
            "test_dsv4_block_mega_mhc",
            "test_hc_impl",
        ],
        [],
        _MODEL_TEST_DEPS + [
            "//rtp_llm/models_py:models",
            "//rtp_llm/models_py:tile_kernels_mhc",
        ],
    ),
]
_DSV4_GROUP_NAMES = [name for name, _, _, _ in _DSV4_GROUP_SPECS]

[
    dsv4_py_test(name = name, deps = _DSV4_TEST_DEPS)
    for name in _CP_INDIVIDUAL_TESTS
    if name != "test_prefill_workspace"
]

[
    dsv4_py_test_group(
        name = group_name,
        sources = sources,
        data = data,
        deps = deps,
    )
    for group_name, sources, data, deps in _DSV4_GROUP_SPECS
]

dsv4_py_test(
    name = "test_prefill_workspace",
    deps = _DSV4_TEST_DEPS,
    timeout = "moderate",
    env = {"RTP_TEST_WATCHDOG_SECONDS": "300"},
)

dsv4_py_test(
    name = "test_mtp_hidden_buffer",
    deps = _MODEL_TEST_DEPS,
    timeout = "moderate",
    env = {"RTP_TEST_WATCHDOG_SECONDS": "300"},
)

dsv4_py_test(
    name = "test_moe_warmup",
    gpu_count = 0,
    deps = _MODEL_TEST_DEPS + ["//rtp_llm/models_py:models"],
)

[
    py_test(
        name = name + "_cpu",
        srcs = [name + ".py"],
        main = name + ".py",
        env = {"GPU_COUNT": "0"},
        deps = _MODEL_TEST_DEPS + [
            "//rtp_llm/models_py:models",
            "//rtp_llm:jit_cache_env",
        ],
        target_compatible_with = select({
            "@//:using_cuda13_x86": [],
            "@//:using_cuda13_arm": [],
            "//conditions:default": ["@platforms//:incompatible"],
        }),
    )
    for name in [
        "test_dsv4_mega_mhc",
        "test_dsv4_block_mega_mhc",
    ]
]

py_library(
    name = "dsv4_test_utils",
    srcs = ["dsv4_test_utils.py"],
    imports = ["."],
    deps = ["//rtp_llm:torch"],
)

# MoE coverage follows the production modules moved into the shared factory.
_MOVED_CONTRACT_TESTS = [
    "//rtp_llm/models_py/modules/factory/fused_moe/tests:test_strategy_select",
    "//rtp_llm/models_py/modules/factory/fused_moe/utils/test:test_chunked_moe",
]

_PAIRED_GPU_TESTS = [
    "//rtp_llm/models_py/modules/factory/fused_moe/utils/test:test_fused_moe_utils_gpu_group",
    "//rtp_llm/models_py/modules/factory/fused_moe/impl/cuda/executors/test:test_grouped_fp4_strategy_cuda_graph",
    "//rtp_llm/models_py/triton_kernels/moe/test:test_mega_moe_se_input_pack",
    "//rtp_llm/models_py/triton_kernels/moe/test:test_mega_moe_gate_pack_cuda13",
]

test_suite(
    name = "dsv4_cuda13_unit",
    tests = [":" + name for name in _CP_INDIVIDUAL_TESTS + _DSV4_GROUP_NAMES] + [
        ":test_mtp_hidden_buffer",
        ":test_moe_warmup",
        ":test_cp_coalesce_distributed",
        "//rtp_llm/models_py/model_desc/test:kimi_k31_cuda13_x86_unit",
    ] + _MOVED_CONTRACT_TESTS + _PAIRED_GPU_TESTS,
)

# Keep the smaller historical selection for callers that request it explicitly;
# dsv4_cuda13_unit now covers the complete x86 CUDA13 suite.
test_suite(
    name = "dsv4_cuda13_cross_arch",
    tests = [
        ":dsv4_gpu_group_0",
        ":dsv4_gpu_group_1",
        ":dsv4_gpu_group_2",
        ":test_cp_coalesce_distributed",
        ":test_moe_warmup",
    ] + _PAIRED_GPU_TESTS,
)

dsv4_py_test(
    name = "test_cp_coalesce_distributed",
    args = ["-s"],
    gpu_count = 2,
    tags = ["multi_device"],
    deps = _MODEL_TEST_DEPS,
)
