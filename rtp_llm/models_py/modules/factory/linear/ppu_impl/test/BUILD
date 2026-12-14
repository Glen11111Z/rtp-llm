py_test(
    name = "test_int8_fusion",
    srcs = ["test_int8_fusion.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "test_acblaslt_backend",
    srcs = ["test_acblaslt_backend.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "test_acblaslt_tuning",
    srcs = ["test_acblaslt_tuning.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "test_fast_linear_equivalence",
    srcs = ["test_fast_linear_equivalence.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "test_acblaslt_stress",
    srcs = ["test_acblaslt_stress.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "test_acblaslt_mix_stress",
    srcs = ["test_acblaslt_mix_stress.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "test_acblaslt_large_m_bench",
    srcs = ["test_acblaslt_large_m_bench.py"],
    exec_properties = {"gpu": "PPU-ZW610E"},
    tags = ["PPU-ZW610E", "manual"],
    target_compatible_with = select({
        "//:using_ppu": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//rtp_llm/models_py:ppu_modules",
        "//rtp_llm:torch",
    ],
)
