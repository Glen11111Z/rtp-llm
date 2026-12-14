load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

package(default_visibility = ["//visibility:public"])

py_library(
    testonly = True,
    name = "fp8_kv_test_support",
    srcs = ["fp8_kv_fixture.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

models_py_merged_test(
    name = "qsa_kernels_sm120_test",
    srcs = [
        "target_metadata_test.py",
        "sparse_fmha_test.py",
        "tma_prefill_test.py",
        "sparse_prefill_bitmap_test.py",
        "indexer_prefill_score_test.py",
        "indexer_norm_rope_test.py",
        "qsa_packed_count_test.py",
        "qsa_cub_topk_test.py",
        "draft_qsa_layout_test.py",
        "draft_paged_fmha_test.py",
        "draft_qsa_metadata_test.py",
        "sparse_paged_fmha_test.py",
        "fp8_kv_test.py",
        "topk_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        ":fp8_kv_test_support",
        "//rtp_llm/models_py/kernels/cuda/qsa/test/reference:math_references",
        "//rtp_llm/models_py/kernels/cuda/qsa/test/reference:sparse_paged_reference",
    ],
)

models_py_merged_test(
    name = "qsa_standalone_sm120_test",
    srcs = [
        "indexer_tensorcore_test.py",
        "histogram_topk_test.py",
        "chunk_paged_gqa_test.py",
        "grouped_fp8_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    testlib = "//rtp_llm/models_py/standalone:auto_model",
    deps = [
        "//rtp_llm/models_py/kernels/cuda/qsa/test/reference:sparse_paged_reference",
    ],
)

models_py_merged_test(
    name = "qsa_kernels_l20_test",
    srcs = [
        "indexer_paged_score_test.py",
        "draft_metadata_test.py",
    ],
    gpu = "L20_CU13",
)
