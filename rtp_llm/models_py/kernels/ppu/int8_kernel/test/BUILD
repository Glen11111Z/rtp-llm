load("@arch_config//:arch_select.bzl", "requirement")

requirement(["triton", "torch"])

py_test(
    name = "test_int8_quant",
    srcs = ["test_int8_quant.py"],
    exec_properties = {"gpu": "PPU-ZW810E"},
    tags = [
        "PPU-ZW810E",
        "manual",
    ],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:internal_kernels",
        "//rtp_llm/models_py:ppu_modules",
    ] + [":torch"],
    visibility = ["//visibility:public"],
)

_dense_int8_fusion_deps = [
    "//rtp_llm:flashinfer-python",
    "//rtp_llm/models_py:internal_kernels",
    "//rtp_llm/models_py:ppu_modules",
    ":torch",
]

py_test(
    name = "test_dense_int8_fusion",
    srcs = ["test_dense_int8_fusion.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = _dense_int8_fusion_deps,
)

py_binary(
    name = "benchmark_dense_int8_fusion",
    srcs = ["benchmark_dense_int8_fusion.py", "test_dense_int8_fusion.py"],
    tags = ["manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = _dense_int8_fusion_deps,
)
