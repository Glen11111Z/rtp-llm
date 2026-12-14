# Semantic ownership is kept in component packages. These explicit resource
# suites are the developer/CI entrypoints; hardware tags still select each pool.

test_suite(
    name = "qwen4_cpu",
    tests = [
        "//rtp_llm/cpp/cache/test:tp_cache_transfer_layout_test",
        "//rtp_llm/model_loader/test:nvfp4_cache_test",
        "//rtp_llm/models/qwen4_exp/test:qwen4_config",
        "//rtp_llm/models_py/modules/qwen4_exp/test:indexer_compressor_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:indexer_cpu_contract_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:tp_registered_input_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:upstream_parity_test",
        "//rtp_llm/models_py/test:kernel_layout_test",
        "//rtp_llm/test:qwen4_request_admission_test",
    ],
)

test_suite(
    name = "qwen4_single_gpu",
    tests = [
        "//rtp_llm/models_py/bindings/cuda/ops/tests:cuda_sampler_test",
        "//rtp_llm/models_py/bindings/cuda/ops/tests:cuda_sampler_sm120_test",
        "//rtp_llm/models_py/bindings/cuda/kernels/sampling/tests:split_softmax_test",
        "//rtp_llm/models_py/bindings/common/kernels/test:tiled_temperature_test",
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_kernels_l20_test",
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_kernels_sm120_test",
        "//rtp_llm/models_py/kernels/cuda/qsa/test:qsa_standalone_sm120_test",
        "//rtp_llm/models_py/triton_kernels/common/test:triton_common_sm120_test",
        "//rtp_llm/cpp/models/test:native_lm_head_test",
        "//rtp_llm/models/qwen4_exp/test:full_fp8_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:qwen4_runtime",
        "//rtp_llm/models_py/modules/qwen4_exp/test:gdn_upstream_parity_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:main_qk_cache_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_ple",
        "//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_moe",
        "//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_gdn",
        "//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_qsa_l20_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:rope_cache_policy_test",
        "//rtp_llm/models_py/modules/qwen4_exp/test:qwen4_qsa_gdn_moe_sm120_test",
    ],
)

test_suite(
    name = "qwen4_distributed",
    tests = ["//rtp_llm/cpp/models/test:native_lm_head_tp_test"],
)

test_suite(
    name = "qwen4_smoke",
    tests = ["//rtp_llm/test/smoke:smoke_sm120_qwen4_exp"],
)

test_suite(
    name = "qwen4_qualification",
    tags = ["manual"],
    tests = [
        "//rtp_llm/models_py/modules/qwen4_exp/test:gdn_upstream_parity_qualification",
        "//rtp_llm/models_py/modules/qwen4_exp/test:upstream_parity_qualification",
    ],
)

test_suite(
    name = "qwen4_regression",
    tests = [
        ":qwen4_cpu",
        ":qwen4_distributed",
        ":qwen4_single_gpu",
    ],
)
