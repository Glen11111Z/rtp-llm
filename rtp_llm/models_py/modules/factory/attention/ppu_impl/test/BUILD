load("@arch_config//:arch_select.bzl", "requirement")

requirement([
    "triton",
    "torch",
    "numpy",
])

py_test(
    name = "test_fa3_decode_padding",
    srcs = ["test_fa3_decode_padding.py"],
    exec_properties = {"gpu": "PPU-ZW810E"},
    tags = [
        "PPU-ZW810E",
        "manual",
    ],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/models_py:ppu_modules",
    ] + [":torch"],
)

py_test(
    name = "test_fa3_prefill_repeatability",
    srcs = ["test_fa3_prefill_repeatability.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_fa3_full_prefill_probe",
    srcs = ["test_fa3_full_prefill_probe.py"],
    deps = [
        ":torch",
        "//rtp_llm:flash-attn-3",
    ],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_beam_search_cascade",
    srcs = ["test_beam_search_cascade.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_full_prefill_graph",
    srcs = ["test_full_prefill_graph.py"],
    deps = [
        "//rtp_llm/models_py:ppu_entrypoint",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_fa3_full_prefill_graph",
    srcs = ["test_fa3_full_prefill_graph.py"],
    deps = [
        "//rtp_llm/models_py:ppu_entrypoint",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:flash-attn-3",
    ],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_fa3_full_prefill_registration",
    srcs = [
        "test_fa3_full_prefill_graph.py",
        "test_fa3_full_prefill_registration.py",
    ],
    deps = [
        "//rtp_llm/models_py:ppu_entrypoint",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:flash-attn-3",
    ],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_flashinfer_multislot_full_prefill",
    srcs = [
        "test_fa3_full_prefill_graph.py",
        "test_flashinfer_multislot_full_prefill.py",
    ],
    deps = [
        "//rtp_llm/models_py:ppu_entrypoint",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:flash-attn-3",
    ],
    tags = ["manual", "PPU-ZW810E"],
    exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_w8a8_full_prefill_graph",
    srcs = [
        "test_fa3_full_prefill_graph.py",
        "test_w8a8_full_prefill_graph.py",
    ],
    deps = [
        "//rtp_llm/models_py:ppu_entrypoint",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:flash-attn-3",
    ],
    tags = ["manual", "PPU-ZW610E"],
    exec_properties = {"gpu": "PPU-ZW610E", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
