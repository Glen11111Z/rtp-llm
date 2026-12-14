load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

flashinfer_deps = [
    "//rtp_llm:apache-tvm-ffi",
    "//rtp_llm:flashinfer-python",
]

flashinfer_deps_with_cubin = flashinfer_deps + ["//rtp_llm:flashinfer-cubin"]

py_library(
    name = "cp_test_utils",
    srcs = ["cp_test_utils.py"],
    deps = py_test_deps + select({
        "@//:using_cuda13_x86": flashinfer_deps_with_cubin,
        "@//:using_cuda12_9_x86": flashinfer_deps_with_cubin,
        "@//:cuda_pre_12_9": flashinfer_deps,
        "//conditions:default": [],
    }),
)

models_py_merged_test(
    name = "cuda_cp_impl_l20_test",
    srcs = [
        "test_cp_utils.py",
        "test_allgather_cp_impl.py",
        "test_fused_allgather_cp_impl.py",
        "test_alltoall_cp_impl.py",
        "test_allgather_overlap_impl.py",
    ],
    gpu = "L20_CU13",
    testlib = "//rtp_llm/models_py/standalone:py_standalone_testlib",
    deps = [":cp_test_utils"] + select({
        "@//:using_cuda13_x86": flashinfer_deps_with_cubin,
        "@//:using_cuda12_9_x86": flashinfer_deps_with_cubin,
        "@//:cuda_pre_12_9": flashinfer_deps,
        "//conditions:default": [],
    }),
)

test_suite(
    name = "test_cp_utils",
    tests = [":cuda_cp_impl_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_allgather_cp_impl",
    tests = [":cuda_cp_impl_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_fused_allgather_cp_impl",
    tests = [":cuda_cp_impl_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_alltoall_cp_impl",
    tests = [":cuda_cp_impl_l20_test"],
    visibility = ["//visibility:public"],
)

test_suite(
    name = "test_allgather_overlap_impl",
    tests = [":cuda_cp_impl_l20_test"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "test_cp_linear_attn",
    srcs = ["test_cp_linear_attn.py"],
    deps = py_test_deps + [":cp_test_utils"] + select({
        "@//:using_cuda13_x86": flashinfer_deps_with_cubin,
        "@//:using_cuda12_9_x86": flashinfer_deps_with_cubin,
        "@//:cuda_pre_12_9": flashinfer_deps,
        "//conditions:default": [],
    }),
    tags = [
        "H20_CU13",
        "manual",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)
