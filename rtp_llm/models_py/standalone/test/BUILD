test_envs = {}

py_test (
    name = "qwen3_test",
    srcs = ["qwen3_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:auto_model",
    ],
    env = test_envs,
    tags = ["L20_CU13"],
    # Pinned to L20_CU13 for deterministic SM-count reduction order. This test
    # asserts the generated text equals a hardcoded expected string, so it is
    # sensitive to SM count / reduction order across different GPU SKUs (on A10
    # in run 69714248 it produced different coherent Chinese vs 8x3090/H20).
    # Pinning to a single authentic CUDA 13 pool (L20_CU13, SM89) keeps the
    # reduction order deterministic without consuming H20 capacity.
    exec_properties = {"gpu": "L20_CU13"},
)
