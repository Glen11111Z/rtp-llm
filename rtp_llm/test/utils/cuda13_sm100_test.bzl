"""CUDA 13 GPU tests with optional ARM and x86 execution targets."""

load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")
load("@pip_dsv4_test//:requirements.bzl", _pytest_requirement = "requirement")

def cuda13_sm100_py_test(
        name,
        srcs,
        main = None,
        gpu_count = 1,
        cpu_pool = False,
        tags = [],
        env = {},
        only_x86 = False,
        only_arm = False,
        **kwargs):
    if only_x86 and only_arm:
        fail("only_x86 and only_arm cannot both be True")
    test_env = dict(env)
    test_env["GPU_COUNT"] = str(gpu_count)
    # x86 tests run on the SM103 pool (SM 10.3); SM100_ARM_CU13 is the
    # separate CUDA13 GB200 pool.
    pools = [
        ("", "@//:using_cuda13_arm", "SM100_ARM_CU13"),
        ("_x86", "@//:using_cuda13_x86", cuda13_x86_test_gpu()),
    ]
    if only_x86:
        pools = [("", "@//:using_cuda13_x86", cuda13_x86_test_gpu())]
    elif only_arm:
        pools = [("", "@//:using_cuda13_arm", "SM100_ARM_CU13")]
    for suffix, config, gpu in pools:
        exec_props = {} if (gpu_count == 0 and cpu_pool) else {"gpu": gpu, "gpu_count": str(gpu_count)}
        native.py_test(
            name = name + suffix,
            srcs = srcs,
            main = main or name + ".py",
            env = test_env,
            tags = tags + [gpu],
            exec_properties = exec_props,
            target_compatible_with = select({
                config: [],
                "//conditions:default": ["@platforms//:incompatible"],
            }),
            **kwargs
        )

def cuda13_sm100_py_test_group(
        name,
        srcs,
        deps,
        gpu_count = 1,
        tags = [],
        args = [],
        only_x86 = True,
        **kwargs):
    """Run multiple compatible SM100/SM103 pytest/unittest modules in one process."""
    runner = "//rtp_llm/test/pytest:pytest_main.py"
    cuda13_sm100_py_test(
        name = name,
        srcs = srcs + [runner],
        main = runner,
        args = ["--cuda-devices", str(gpu_count)] + ["$(location :" + src + ")" for src in srcs] + args,
        deps = deps + ["//rtp_llm:jit_cache_env", _pytest_requirement("pytest")],
        gpu_count = gpu_count,
        tags = tags,
        legacy_create_init = 0,
        only_x86 = only_x86,
        **kwargs
    )
