load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test", "models_py_test")

package(default_visibility = ["//visibility:public"])

models_py_test(
    name = "target_reduce_test",
    src = "target_reduce_test.py",
)

_REFERENCE_DEPS = [
    ":math_references",
    ":test_support",
]

models_py_merged_test(
    name = "qwen4_ple_gdn_moe_l20_test",
    srcs = [
        "state_cache_inputs_test.py",
        "ple/ple_test.py",
        "ple/ple_prefetch_test.py",
        "ple/ple_inline_uva_graph_test.py",
        "ple/ple_decode_test.py",
        "ple/ple_gate_test.py",
        "gdn/gdn_composition_test.py",
        "gdn/gdn_prefill_norm_test.py",
        "moe/moe_topk_triton_test.py",
        "moe/factory_isolation_test.py",
        "parity/gdn_upstream_parity_test.py",
    ],
    gpu = "L20_CU13",
    deps = _REFERENCE_DEPS + [
        ":upstream_fixture",
    ],
)

# Keep the standalone grouped-FP8 kernel test free of the native-engine testlib.

py_library(
    name = "math_references",
    srcs = glob(["reference/*.py"]),
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm/models_py/kernels/cuda/qsa/test/reference:math_references"],
)

py_library(
    name = "test_support",
    srcs = glob(
        ["support/*.py"],
        exclude = ["support/test_runner.py"],
    ),
    visibility = ["//visibility:public"],
    deps = [
        ":math_references",
        "//rtp_llm:testlib",
    ],
)

py_library(
    name = "upstream_fixture",
    srcs = ["parity/upstream_fixture.py"],
    data = [
        "reference/upstream/manifest.json",
        "reference/upstream/modeling_qwen4_exp.py",
    ],
)

# Merged into qwen4_ple_gdn_moe_l20_test above.

models_py_test(
    name = "upstream_parity_test",
    src = "parity/upstream_parity_test.py",
    env = {"QWEN4_EXP_REQUIRE_PARITY": "1"},
    deps = [
        ":math_references",
        ":test_support",
        ":upstream_fixture",
    ],
)

test_suite(
    name = "gdn_upstream_parity_test",
    tests = [":qwen4_ple_gdn_moe_l20_test"],
)

models_py_test(
    name = "indexer_compressor_test",
    src = "qsa/indexer_compressor_test.py",
    deps = _REFERENCE_DEPS,
)

models_py_merged_test(
    name = "qwen4_qsa_l20_test",
    srcs = [
        "qsa/indexer_decode_triton_test.py",
        "qsa/indexer_prefill_triton_test.py",
        "qsa/qsa_topk_triton_test.py",
        "qsa/qsa_decode_graph_test.py",
        "qsa/sparse_gqa_impl_test.py",
        "qsa/draft_prefill_graph_test.py",
        "qsa/pd_cache_store_test.py",
        "qsa/prefetch_order_test.py",
        "qsa/decode_rope_stride_test.py",
        "qsa/draft_qsa_fused_test.py",
        "qsa/indexer_cuda_contract_test.py",
        "qsa/prefill_preflight_test.py",
        "qsa/rope_cache_policy_test.py",
    ],
    gpu = "L20_CU13",
    deps = _REFERENCE_DEPS + [
        "//rtp_llm/models_py/standalone:auto_model",
    ],
)

models_py_test(
    name = "marlin_admission_test",
    src = "moe/marlin_admission_test.py",
    data = [
        "//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_large_decode_test.py",
        "//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_nvfp4_test.py",
    ],
    deps = ["//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_test_support"],
)

models_py_test(
    name = "marlin_nvfp4_test",
    src = "moe/marlin_nvfp4_test.py",
    args = [
        "MarlinNvfp4Test.test_repack_rebinds_final_storage_and_executor_contract",
        "MarlinNvfp4Test.test_resident_source_mtp_restart",
        "MarlinNvfp4Test.test_checkpoint_experts_against_dequantized_reference",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = _REFERENCE_DEPS + ["//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_test_support"],
)

models_py_test(
    name = "marlin_nvfp4_hopper_test",
    src = "moe/marlin_nvfp4_test.py",
    args = [
        "MarlinNvfp4Test.test_explicit_strategy_uses_prepared_weights",
        "MarlinNvfp4Test.test_resident_source_mtp_restart",
        "MarlinNvfp4Test.test_checkpoint_experts_against_dequantized_reference",
    ],
    gpu = "H20_CU13",
    deps = _REFERENCE_DEPS + ["//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_test_support"],
)

# Merged RTX_5000_PRO_CU13 QSA/GDN/MoE/PLE/gated-residual component tests (single GPU process).
models_py_merged_test(
    name = "qwen4_qsa_gdn_moe_sm120_test",
    srcs = [
        "qsa/target_writer_fusion_test.py",
        "qsa/indexer_rope_triton_test.py",
        "qsa/sparse_paged_fmha_test.py",
        "qsa/prefill_silu_quant_test.py",
        "qsa/fp8_kv_test.py",
        "qsa/qsa_projection_pair_test.py",
        "qsa/mtp_embedding_norm_test.py",
        "qsa/qsa_target_prepare_test.py",
        "qsa/decode_snapshot_test.py",
        "qsa/qsa_main_metadata_test.py",
        "qsa/main_qk_norm_rope_test.py",
        "qsa/main_qk_cache_test.py",
        "gdn/gdn_norm_quant_test.py",
        "moe/shared_expert_overlap_test.py",
        "parity/gated_residual_bf16_test.py",
        "parity/hc_prefill_mix_test.py",
    ],
    extra_modules = [
        "rtp_llm.models_py.kernels.cuda.qwen4_ple.test.ple_outer_residual_test",
        "rtp_llm.models_py.kernels.cuda.qwen4_ple.test.ple_hash_triton_test",
        "rtp_llm.models_py.kernels.cuda.qwen4_ple.test.gate_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_up_mix_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_norm_fp8_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_medium_up_mix_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_prefill_inject_norm_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_inject_projection_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_splitk_inject_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.residual_prefill_up_mix_test",
        "rtp_llm.models_py.triton_kernels.gated_residual.test.epilogue_mix_test",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = _REFERENCE_DEPS + [
        "//rtp_llm/models_py/kernels/cuda/qsa/test:fp8_kv_test_support",
        "//rtp_llm/models_py/kernels/cuda/qwen4_ple/test:qwen4_ple_sm120_test_lib",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:qsa_fixtures",
        "//rtp_llm/models_py/triton_kernels/gated_residual/test:gated_residual_sm120_test_lib",
    ],
)

test_suite(
    name = "qwen4_parity_sm120_test",
    tests = [":qwen4_qsa_gdn_moe_sm120_test"],
)

# Merged RTX_5000_PRO_CU13 Triton common/MoE + base common + hybrid residual + MTP norm component tests (single GPU process).
models_py_merged_test(
    name = "qwen4_components_sm120_test",
    srcs = [],
    extra_modules = [
        "rtp_llm.models_py.triton_kernels.common.test.fp8_small_quant_test",
        "rtp_llm.models_py.triton_kernels.common.test.silu_fp8_quant_test",
        "rtp_llm.models_py.triton_kernels.common.test.vocab_byte_gather_test",
        "rtp_llm.models_py.triton_kernels.common.test.zero_centered_compile_test",
        "rtp_llm.models_py.triton_kernels.common.test.grouped_qk_norm_test",
        "rtp_llm.models_py.triton_kernels.moe.test.decode_alignment_test",
        "rtp_llm.models_py.triton_kernels.moe.test.small_moe_gemv_test",
        "rtp_llm.models_py.modules.base.common.test.vocab_embedding_test",
        "rtp_llm.models_py.modules.base.common.test.grouped_qk_norm_test",
        "rtp_llm.models_py.modules.base.common.test.vocab_byte_gather_test",
        "rtp_llm.models_py.modules.base.common.test.fp8_quantization_contract_test",
        "rtp_llm.models_py.modules.base.common.test.fp8_dense_gemv_test",
        "rtp_llm.models_py.modules.hybrid.test.gated_residual_test",
        "rtp_llm.models_py.modules.hybrid.test.residual_pending_test",
        "rtp_llm.models_py.modules.hybrid.test.residual_up_mix_test",
        "rtp_llm.models_py.modules.hybrid.test.residual_norm_fp8_test",
        "rtp_llm.models_py.modules.hybrid.test.residual_prefill_up_mix_test",
        "rtp_llm.models_py.modules.hybrid.test.residual_prefill_inject_norm_test",
        "rtp_llm.models_py.modules.hybrid.test.residual_splitk_inject_test",
        "rtp_llm.models_py.kernels.cuda.test.qwen4_mtp_norm_test",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        "//rtp_llm/models_py/kernels/cuda/test:qwen4_mtp_norm_test_lib",
        "//rtp_llm/models_py/modules/base/common/test:base_common_sm120_test_lib",
        "//rtp_llm/models_py/modules/hybrid/test:hybrid_residual_sm120_test_lib",
        "//rtp_llm/models_py/triton_kernels/common/test:triton_common_sm120_test_lib",
        "//rtp_llm/models_py/triton_kernels/moe/test:triton_moe_sm120_test_lib",
    ],
)

# Merged into qwen4_qsa_l20_test above.

test_suite(
    name = "prefill_preflight_test",
    tests = [":qwen4_qsa_l20_test"],
)

models_py_test(
    name = "compute_weight_view_test",
    src = "parity/compute_weight_view_test.py",
    testlib = "//rtp_llm/models_py/standalone:auto_model",
)

models_py_test(
    name = "upstream_parity_qualification",
    src = "parity/real_weight_parity_test.py",
    env = {"QWEN4_EXP_REQUIRE_PARITY": "1"},
    gpu = "RTX_5000_PRO_CU13",
    tags = ["manual"],
    deps = [
        ":math_references",
        ":test_support",
        ":upstream_fixture",
    ],
)

models_py_test(
    name = "gdn_upstream_parity_qualification",
    src = "parity/gdn_upstream_parity_test.py",
    env = {"QWEN4_EXP_REQUIRE_PARITY": "1"},
    gpu = "RTX_5000_PRO_CU13",
    tags = ["manual"],
    deps = [
        ":math_references",
        ":test_support",
        ":upstream_fixture",
    ],
)

# Merged into qwen4_ple_gdn_moe_l20_test above.

models_py_test(
    name = "tp_registered_input_test",
    src = "distributed/tp_registered_input_test.py",
    deps = _REFERENCE_DEPS,
)

# prefetch_order_test merged into qwen4_qsa_l20_test above.

test_suite(
    name = "main_qk_cache_test",
    tests = [":qwen4_qsa_gdn_moe_sm120_test"],
)

# decode_rope_stride_test merged into qwen4_qsa_l20_test above.

test_suite(
    name = "rope_cache_policy_test",
    tests = [":qwen4_qsa_l20_test"],
)

# draft_qsa_fused_test merged into qwen4_qsa_l20_test above.

models_py_test(
    name = "eager_validation_test",
    src = "qsa/eager_validation_test.py",
)

models_py_test(
    name = "indexer_cpu_contract_test",
    src = "qsa/indexer_cpu_contract_test.py",
    deps = _REFERENCE_DEPS,
)

# indexer_cuda_contract_test merged into qwen4_qsa_l20_test above.

# Preserve the existing CI entrypoint while sharing component parity coverage.
test_suite(
    name = "upstream_fixture_test",
    tests = [":upstream_parity_test"],
)

test_suite(
    name = "qwen4_parity",
    tests = [
        ":gdn_upstream_parity_test",
        ":qwen4_parity_sm120_test",
        ":compute_weight_view_test",
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_standalone_sm120_test",
        ":upstream_parity_test",
    ],
)

test_suite(
    name = "qwen4_ple",
    tests = [
        ":qwen4_ple_gdn_moe_l20_test",
        "//rtp_llm/models_py/kernels/cuda/qwen4_ple/test:ple_gather_triton_test",
        "//rtp_llm/models_py/kernels/cuda/qwen4_ple/test:ple_read_blocks_test",
        "//rtp_llm/models_py/kernels/cuda/qwen4_ple/test:qwen4_ple_sm120_test",
    ],
)

test_suite(
    name = "qwen4_qsa",
    tests = [
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_kernels_l20_test",
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_kernels_sm120_test",
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_standalone_sm120_test",
        "//rtp_llm/models_py/triton_kernels/common/test:triton_common_sm120_test",
        ":prefill_preflight_test",
        ":indexer_compressor_test",
        ":indexer_cpu_contract_test",
        ":main_qk_cache_test",
        "//rtp_llm/models_py/kernels/cuda/test:qwen4_mtp_norm_test",
        ":rope_cache_policy_test",
        ":qwen4_qsa_l20_test",
        ":qwen4_qsa_gdn_moe_sm120_test",
    ],
)

test_suite(
    name = "qwen4_moe",
    tests = [
        "//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_nvfp4_hopper_test",
        "//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_nvfp4_test",
        "//rtp_llm/models_py/triton_kernels/moe/test:triton_moe_sm120_test",
        ":factory_isolation_test",
        "//rtp_llm/models_py/kernels/cuda/marlin_nvfp4/test:marlin_nvfp4_standalone_sm120_test",
        ":marlin_nvfp4_hopper_test",
        ":marlin_nvfp4_test",
        ":qwen4_ple_gdn_moe_l20_test",
        "//rtp_llm/models_py/triton_kernels/moe/test:qwen4_topk_test",
        ":qwen4_qsa_gdn_moe_sm120_test",
        "//rtp_llm/models_py/modules/factory/fused_moe/impl/cuda/executors/test:small_moe_gemv_test",
    ],
)

test_suite(
    name = "qwen4_gdn",
    tests = [
        ":qwen4_ple_gdn_moe_l20_test",
        ":qwen4_qsa_gdn_moe_sm120_test",
        "//rtp_llm/models_py/kernels/cuda/gdn_sm120/test:gdn_sm120_test",
    ],
)

test_suite(
    name = "qwen4_distributed",
    tests = [
        ":tp_registered_input_test",
    ],
)

test_suite(
    name = "qwen4_components",
    tests = [
        "//rtp_llm/models_py/modules/hybrid/test:hybrid_residual_sm120_test",
        "//rtp_llm/models_py/modules/hybrid/test:residual_inject_projection_test",
        "//rtp_llm/models_py/modules/base/common/test:base_common_sm120_test",
        "//rtp_llm/models_py/triton_kernels/gated_residual/test:gated_residual_sm120_test",
        "//rtp_llm/models_py/triton_kernels/common/test:triton_common_sm120_test",
        "//rtp_llm/models_py/triton_kernels/common/test:vocab_lookup_test",
        ":qwen4_gdn",
        ":qwen4_moe",
        ":qwen4_parity",
        ":qwen4_ple",
        ":qwen4_qsa",
    ],
)

test_suite(
    name = "factory_isolation_test",
    tests = [":qwen4_ple_gdn_moe_l20_test"],
)
