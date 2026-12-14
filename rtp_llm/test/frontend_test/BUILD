package(default_visibility = ["//visibility:public"])

py_test(
    name = "vip_server_test",
    srcs = [
        "vip_server_test.py",
    ],
    deps = [
        "//rtp_llm:ops",
        "//rtp_llm:testlib",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    env = {"GPU_COUNT": "0"},
    tags = [
        "L20_CU13",
        "frontend",
    ],
)

py_test(
    name = "frontend_start_test",
    srcs = [
        "frontend_app_test.py",
    ],
    main = "frontend_app_test.py",
    deps = [
        "//rtp_llm:ops",
        "//rtp_llm:testlib",
    ],
    env = {
        "CHECKPOINT_PATH": "/mnt/nas1/hf/Qwen2-1.5B-Instruct/",
        "MODEL_TYPE": "qwen_2",
        "ACT_TYPE": "bf16",
        "CONCURRENCY_LIMIT": "128",
    },
    tags = ["frontend"],
)

test_suite(
    name = "frontend_test_suite",
    tags = ["manual"],
    tests = [
        ":vip_server_test",
        ":frontend_start_test",
        "//rtp_llm/frontend/test:custom_output_response_test",
        "//rtp_llm/frontend/test:incremental_decode_test",
        "//rtp_llm/frontend/test:frontend_server_test",
        "//rtp_llm/frontend/test:frontend_shutdown_test",
        "//rtp_llm/frontend/test:frontend_graceful_shutdown_business_test",
        "//rtp_llm/frontend/test:request_id_generator_test",
        "//rtp_llm/frontend/test:frontend_request_metrics_test",
    ],
)