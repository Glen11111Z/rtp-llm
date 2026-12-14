"""CUDA 13 multi-arch and community Python test macros."""

load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

_COMMUNITY_TAGS = ["manual", "community"]


def cuda13_multi_arch_py_test(
    name,
    srcs,
    main = None,
    gpu_count = 1,
    tags = [],
    env = {},
    register_arm = True,
    **kwargs
):
    test_env = dict(env)
    test_env["GPU_COUNT"] = str(gpu_count)
    variants = [
        ("_x86", "@//:using_cuda13_x86", cuda13_x86_test_gpu()),
        ("_h20", "@//:using_cuda13_x86", "H20_CU13"),
        ("_sm120", "@//:using_cuda13_x86", "RTX_5000_PRO_CU13"),
    ]
    if register_arm:
        variants.insert(0, ("", "@//:using_cuda13_arm", "SM100_ARM_CU13"))
    for suffix, config, gpu in variants:
        native.py_test(
            name = name + suffix,
            srcs = srcs,
            main = main or name + ".py",
            env = test_env,
            tags = tags + [gpu],
            exec_properties = {"gpu": gpu, "gpu_count": str(gpu_count)},
            target_compatible_with = select({
                config: [],
                "//conditions:default": ["@platforms//:incompatible"],
            }),
            **kwargs
        )


def community_py_test(
    name,
    srcs,
    runner = "cpu",
    deps = [],
    tags = None,
    main = None,
    **kwargs
):
    resolved_tags = _COMMUNITY_TAGS if tags == None else tags
    resolved_main = main or srcs[0]
    if runner == "cpu":
        native.py_test(
            name = name,
            srcs = srcs,
            main = resolved_main,
            deps = deps,
            tags = resolved_tags,
            **kwargs
        )
    elif runner == "multi_arch":
        cuda13_multi_arch_py_test(
            name = name,
            srcs = srcs,
            main = resolved_main,
            deps = deps,
            tags = resolved_tags,
            **kwargs
        )
    elif runner == "sm100":
        cuda13_sm100_py_test(
            name = name,
            srcs = srcs,
            main = resolved_main,
            deps = deps,
            tags = resolved_tags,
            **kwargs
        )
    else:
        fail("Unknown community_py_test runner: " + runner)
