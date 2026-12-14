py_test(
    name = "native_batch_decode_test",
    srcs = ["native_batch_decode_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)

filegroup(
    name = "testdata",
    srcs = glob([
        "testdata/**/*",
    ]),
    visibility = ["//visibility:public"],
)

py_test(
    name = "chatglm3_tokenizer_test",
    srcs = [
        "chatglm3_tokenizer_test.py",
    ],
    data = [
        ":testdata",
    ],
    env = {"GPU_COUNT": "0"},
    deps = [
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "qwen2_tokenizer_test",
    srcs = [
        "qwen2_tokenizer_test.py",
    ],
    data = [
        ":testdata",
    ],
    env = {"GPU_COUNT": "0"},
    deps = [
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "base_tokenizer_lock_test",
    srcs = ["base_tokenizer_lock_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
