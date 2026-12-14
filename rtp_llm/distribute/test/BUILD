filegroup(
    name = "testdata",
    srcs = glob([
        "testdata/*",
        "testdata/**",
        "testdata/tokenizer",
        "testdata/cpt",
    ]),
)

# Pure CPU: stubs torch.cuda.set_device out (distributed_server_test.py:18)
# and registers FakeModel, exercising gang/world-info registration over
# localhost sockets with zero GPU compute.
py_test(
    name = "distributed_server_test",
    srcs = [
        "distributed_server_test.py",
        "fake_model.py",
    ],
    data = [
        ":testdata",
        "//rtp_llm:sdk",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
    timeout = 'short',
    flaky = True,
    imports = ["aios/kmonitor/python_client"],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "frontend_routing_test",
    srcs = ["frontend_routing_test.py"],
    data = ["//:th_transformer_config"],
    env = {"GPU_COUNT": "0"},
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm:sdk",
        "//rtp_llm:config_ops",
        "//rtp_llm:utils",
        "//rtp_llm/distribute:distribute",
    ],
)
