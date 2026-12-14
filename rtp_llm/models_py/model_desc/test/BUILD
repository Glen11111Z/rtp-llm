load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

k31_review_test_deps = py_test_deps + [
    "//rtp_llm:models",
    "//rtp_llm:testlib",
    "//rtp_llm/models_py:models",
]

py_test(
    name = "kimi_k3_startup_integration_test",
    srcs = ["kimi_k3_startup_integration_test.py"],
    deps = k31_review_test_deps,
    env = {"GPU_COUNT": "1"},
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

py_test(
    name = "kimi_k31_review_regression_test",
    srcs = ["kimi_k31_review_regression_test.py"],
    deps = k31_review_test_deps,
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

py_test(
    name = "kimi_k31_norm_contract_test",
    srcs = ["kimi_k31_norm_contract_test.py"],
    deps = k31_review_test_deps,
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

py_test(
    name = "kimi_k31_device_input_test",
    srcs = ["kimi_k31_device_input_test.py"],
    deps = k31_review_test_deps,
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

py_test(
    name = "kimi_k31_capacity_contract_test",
    srcs = ["kimi_k31_capacity_contract_test.py"],
    deps = k31_review_test_deps,
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

py_test(
    name = "kimi_k31_cpu_weight_conversion_test",
    srcs = ["kimi_k31_cpu_weight_conversion_test.py"],
    deps = k31_review_test_deps,
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    tags = ["SM103_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "kimi_k31_prefill_layout_test",
    srcs = ["kimi_k31_prefill_layout_test.py"],
    deps = k31_review_test_deps,
    env = {"GPU_COUNT": "2"},
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "2"},
    tags = ["L20_CU13", "multi_device"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

# Dynamic decode gate + scheduler contract tests (GateRecorder allocates a CUDA
# buffer and queries get_sm(), so this merged target needs 1 H20 GPU).
models_py_merged_test(
    name = "dynamic_decode_h20_test",
    srcs = [
        "dynamic_decode_gate_test.py",
        "dynamic_decode_scheduler_test.py",
    ],
    gpu = "H20_CU13",
    gpus = 1,
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    target_compatible_with = select({
        "@//:using_cu12_9_or_13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

test_suite(
    name = "dynamic_decode_gate_test",
    tests = [":dynamic_decode_h20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "dynamic_decode_scheduler_test",
    tests = [":dynamic_decode_h20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "qwen_gdn_graph_replay_test_rocm",
    srcs = ["qwen_gdn_graph_replay_test.py"],
    main = "qwen_gdn_graph_replay_test.py",
    data = ["//rtp_llm/cpp/cuda_graph/tests:test_cuda_graph_runner"],
    deps = py_test_deps,
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {
        "gpu": "MI308X-ROCM7",
        "gpu_count": "1",
    },
)

models_py_merged_test(
    name = "model_desc_qwen_l20_test",
    srcs = [
        "qwen_gdn_graph_replay_test.py",
        "qwen3_next_moe_test.py",
        "qwen3_next_qkvz_ba_fusion_test.py",
        "pp_stage_construction_test.py",
        "embedding_lookup_op_test.py",
    ],
    data = ["//rtp_llm/cpp/cuda_graph/tests:test_cuda_graph_runner"],
    gpu = "L20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
    ],
)

py_test(
    name = "qwen_gdn_graph_replay_test_arm",
    srcs = ["qwen_gdn_graph_replay_test.py"],
    main = "qwen_gdn_graph_replay_test.py",
    data = ["//rtp_llm/cpp/cuda_graph/tests:test_cuda_graph_runner"],
    deps = py_test_deps,
    env = {"GPU_COUNT": "1"},
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
    tags = ["SM100_ARM_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

models_py_merged_test(
    name = "model_desc_routing_glm_l20_test",
    srcs = [
        "attention_input_routing_test.py",
        "forward_post_layers_test.py",
        "generic_moe_allreduce_test.py",
        "glm5_fmha_dispatch_test.py",
        "glm5_mtp_indexer_state_test.py",
    ],
    gpu = "L20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
    ],
)

test_suite(
    name = "qwen_gdn_graph_replay_test",
    tests = [":model_desc_qwen_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "qwen3_next_moe_test",
    tests = [":model_desc_qwen_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "qwen3_next_moe_test_arm",
    srcs = ["qwen3_next_moe_test.py"],
    main = "qwen3_next_moe_test.py",
    deps = py_test_deps + [
        "//rtp_llm:config",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
    ],
    env = {"GPU_COUNT": "1"},
    exec_properties = {
        "gpu": "SM100_ARM_CU13",
        "gpu_count": "1",
    },
    tags = ["SM100_ARM_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_arm": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "hidden_state_capture_test",
    srcs = ["hidden_state_capture_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm:config",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["L20_CU13"],
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "1",
    },
)

test_suite(
    name = "generic_moe_allreduce_test",
    tests = [":model_desc_routing_glm_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "generic_moe_allreduce_test_rocm",
    srcs = ["generic_moe_allreduce_test.py"],
    main = "generic_moe_allreduce_test.py",
    deps = py_test_deps + [
        "//rtp_llm:config",
        "//rtp_llm/models_py:models",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {
        "gpu": "MI308X-ROCM7",
        "gpu_count": "1",
    },
)

test_suite(
    name = "attention_input_routing_test",
    tests = [":model_desc_routing_glm_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "qwen3_next_qkvz_ba_fusion_test",
    tests = [":model_desc_qwen_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "qwen3_next_qkvz_ba_fusion_test_rocm",
    srcs = ["qwen3_next_qkvz_ba_fusion_test.py"],
    main = "qwen3_next_qkvz_ba_fusion_test.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {
        "gpu": "MI308X-ROCM7",
        "gpu_count": "1",
    },
)

test_suite(
    name = "qwen4_exp_layer_test",
    tests = [
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:ple_cache_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:ple_graph_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:ple_host_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:ple_prefetch_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:pp_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:qsa_wiring_test",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:wiring_test",
    ],
)

alias(
    name = "qwen4_exp_mtp_test",
    actual = "//rtp_llm/models_py/model_desc/test/qwen4_exp:mtp_test",
)

test_suite(
    name = "pp_stage_construction_test",
    tests = [":model_desc_qwen_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "cp_mtp_hidden_handoff_test",
    srcs = ["cp_mtp_hidden_handoff_test.py"],
    data = ["//rtp_llm/models_py:model_desc/cp_mtp_hidden_handoff.py"],
    deps = ["//rtp_llm:torch"],
)

test_suite(
    name = "glm5_fmha_dispatch_test",
    tests = [":model_desc_routing_glm_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "glm5_mtp_indexer_state_test",
    tests = [":model_desc_routing_glm_l20_test"],
    visibility = ["//visibility:public"],
)

# Keep the broader Bert model integration suite on H20. The focused operator
# contract is exercised by the CUDA target below.
py_test(
    name = "bert_multimodal_embedding_test",
    srcs = ["bert_multimodal_embedding_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "1"},
    timeout = "long",
    tags = ["H20_CU13"],
    exec_properties = {'gpu': 'H20_CU13', 'gpu_count': '1'},
)

test_suite(
    name = "embedding_lookup_op_cuda_test",
    tests = [":model_desc_qwen_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "forward_post_layers_test",
    tests = [":model_desc_routing_glm_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "kimi_k3_fp8_attn_res_test",
    srcs = ["kimi_k3_fp8_attn_res_test.py"],
    deps = py_test_deps + [
        "//rtp_llm:models",
        "//rtp_llm/models_py:models",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
)

py_test(
    name = "kimi_k3_mtp_local_projection_test",
    srcs = ["kimi_k3_mtp_local_projection_test.py"],
    deps = py_test_deps + [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py:models",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
)

py_test(
    name = "kimi_k3_multimodal_embedding_test",
    srcs = ["kimi_k3_multimodal_embedding_test.py"],
    deps = py_test_deps + [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py:models",
    ],
    env = {"GPU_COUNT": "1"},
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

cuda13_sm100_py_test(
    name = "kimi_k31_mega_query_cp_integration_test",
    srcs = ["kimi_k31_mega_query_cp_integration_test.py"],
    deps = k31_review_test_deps,
    gpu_count = 2,
    tags = ["multi_device"],
    timeout = "long",
)

test_suite(
    name = "kimi_k31_cuda13_x86_unit",
    tests = [
        ":kimi_k31_mega_query_cp_integration_test_x86",
        ":kimi_k31_prefill_layout_test",
        "//rtp_llm/models_py/modules/kimi_k3/test:k31_verify_all_gather_test",
        "//rtp_llm/models_py/triton_kernels/moe/test:test_k31_decode_topk",
    ],
    visibility = ["//visibility:public"],
)
