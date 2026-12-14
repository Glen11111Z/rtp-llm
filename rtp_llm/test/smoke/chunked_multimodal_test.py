"""Compare real Qwen3-VL inference with images split across prefill chunks."""

import base64
import json
import math
import os
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import requests

from rtp_llm.test.utils.device_resource import get_gpu_ids
from rtp_llm.test.utils.maga_server_manager import MagaServerManager
from rtp_llm.test.utils.port_util import PortManager

BLOCK_SIZE = 64
CHUNK_SIZE = 256
OUTPUT_TOKENS = 8
DATA_DIR = Path(__file__).parent / "data/model/qwen_vl"
SERVER_ARGS = (
    "--dp_size 1 "
    "--role_type PDFUSION --warm_up 0 --enable_cuda_graph 0 "
    f"--max_seq_len 8192 --seq_size_per_block {BLOCK_SIZE} --reuse_cache 1 "
    "--kv_cache_mem_mb 2048 --use_local 1 --use_local_preprocess 1 "
    "--concurrency_limit 4 --max_context_batch_size 4 --enable_detail_log 1"
)


class ChunkedMultimodalTest(unittest.TestCase):
    act_type = "BF16"
    tp_size = 2
    single_image_only = False

    def setUp(self):
        fixture = json.loads((DATA_DIR / "q_r_3.json").read_text())
        self.model_path = os.environ.get("VL_SMOKE_CHECKPOINT", fixture["model_path"])
        config = json.loads((Path(self.model_path) / "config.json").read_text())
        self.assertEqual(config["model_type"], "qwen3_vl")
        self.assertTrue(config["text_config"]["rope_scaling"]["mrope_section"])
        self.assertTrue(config["vision_config"]["deepstack_visual_indexes"])
        self.output_dir = (
            Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"]) / self.act_type.lower()
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.port_locks = ExitStack()
        self.addCleanup(self.port_locks.close)
        self.session = requests.Session()
        self.session.trust_env = False
        self.addCleanup(self.session.close)
        encoded_image = base64.b64encode((DATA_DIR / "1.jpeg").read_bytes()).decode()
        self.image = {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + encoded_image},
        }
        self.save(
            "model_features.json",
            {
                "checkpoint": self.model_path,
                "act_type": self.act_type,
                "tp_size": self.tp_size,
                "mrope": config["text_config"]["rope_scaling"],
                "deepstack_visual_indexes": config["vision_config"][
                    "deepstack_visual_indexes"
                ],
            },
        )

    def save(self, name, value):
        (self.output_dir / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2)
        )

    def start_server(self, chunk_size, stack):
        devices = get_gpu_ids()
        self.assertGreaterEqual(
            len(devices),
            self.tp_size,
            f"the smoke test needs {self.tp_size} reserved GPU(s)",
        )
        ports, locks = PortManager().get_consecutive_ports(200)
        for lock in locks:
            self.port_locks.callback(lock.__exit__, None, None, None)
        manager = MagaServerManager(
            env_args={
                "LOAD_PYTHON_MODEL": "1",
                "FRONTEND_SERVER_COUNT": "1",
                "WORLD_SIZE": str(self.tp_size),
                "LOG_LEVEL": "INFO",
                "FT_SERVER_TEST": "1",
            },
            device_ids=devices[: self.tp_size],
            port=str(ports[0] + 100),
            role_name=(
                f"multimodal_{self.act_type.lower()}_tp{self.tp_size}_chunk{chunk_size}"
            ),
            smoke_args_str=(
                f"--tp_size {self.tp_size} --world_size {self.tp_size} "
                + SERVER_ARGS
                + f" --act_type {self.act_type} --prefill_chunk_size {chunk_size}"
            ),
        )
        stack.callback(manager.stop_server)
        self.assertTrue(
            manager.start_server(
                model_type="qwen3_vl", model_path=self.model_path, timeout=600
            ),
            "Qwen3-VL server failed to start",
        )
        self.server_log = Path(manager.log_file_path)
        url = f"http://127.0.0.1:{manager.port}"
        response = self.session.post(
            url + "/set_log_level", json={"log_level": "DEBUG"}, timeout=10
        )
        response.raise_for_status()
        return url

    def _parse_events(self, response, streaming, artifact_prefix):
        if not streaming:
            return [response.json()]
        events, raw, done = [], [], False
        for line in response.iter_lines(decode_unicode=True):
            raw.append(line)
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload.lower() == "[done]":
                done = True
            else:
                events.append(json.loads(payload))
        self.save(artifact_prefix + ".sse.json", raw)
        self.assertTrue(events, "missing OpenAI SSE events")
        # The current OpenAI endpoint closes after finish_reason; the
        # native endpoint additionally emits a [done] sentinel.
        self.assertTrue(
            done
            or any(
                choice.get("finish_reason")
                for event in events
                for choice in event.get("choices", [])
            ),
            "stream ended without a terminal completion",
        )
        return events

    def _validate_logprobs(self, rows):
        for row in rows:
            self.assertTrue(math.isfinite(row["logprob"]))
            self.assertLessEqual(row["logprob"], 1e-6)
            self.assertEqual(len(row["top_logprobs"]), 5)
            for candidate in row["top_logprobs"]:
                self.assertTrue(math.isfinite(candidate["logprob"]))
                self.assertLessEqual(candidate["logprob"], 1e-6)

    def _extract_stream_prefixes(self, log_offset):
        with self.server_log.open("rb") as log:
            log.seek(log_offset)
            request_log = log.read().decode(errors="replace")
        context_rows = re.findall(r"context stream:[^\n]*", request_log)
        stream_prefixes = {}
        for row in context_rows:
            reuse_match = re.search(r"reuse_length:\s*(\d+)", row)
            if not reuse_match:
                continue
            req_match = re.search(r"request_id:\s*(\d+)", row)
            req_id = req_match.group(1) if req_match else "unknown"
            stream_prefixes.setdefault(req_id, set()).add(int(reuse_match.group(1)))
        sorted_streams = {
            req_id: sorted(values) for req_id, values in stream_prefixes.items()
        }
        all_prefixes = sorted({p for values in sorted_streams.values() for p in values})
        return context_rows, sorted_streams, all_prefixes

    def _collect_response_metrics(self, events):
        rows, text, usages, metadata = [], [], [], []
        for event in events:
            self.assertNotIn("error", event, event)
            if event.get("usage"):
                usages.append(event["usage"])
            if event.get("aux_info"):
                metadata.append(event["aux_info"])
            for choice in event.get("choices", []):
                self.assertEqual(choice["index"], 0)
                rows.extend((choice.get("logprobs") or {}).get("content") or [])
                content = (choice.get("delta") or choice.get("message") or {}).get(
                    "content"
                )
                text.append(content or "")
        return rows, "".join(text), usages, metadata

    def _validate_usage_and_reuse(self, usage, metadata, image_count, expect_reuse):
        self.assertEqual(usage["completion_tokens"], OUTPUT_TOKENS)
        image_tokens = usage.get("prompt_tokens_details", {}).get("image_tokens", 0)
        if image_count:
            # Each image is longer than two windows, so an intermediate window must
            # start inside its visual tokens regardless of the text-prefix length.
            self.assertGreater(image_tokens, image_count * 2 * CHUNK_SIZE)
        else:
            self.assertEqual(image_tokens, 0)
            self.assertGreater(usage["prompt_tokens"], 2 * CHUNK_SIZE)
        self.assertGreater(usage["prompt_tokens"], image_tokens)
        self.assertTrue(metadata, "missing execution metadata")
        reuse_len = metadata[-1]["reuse_len"]
        if expect_reuse:
            self.assertGreater(reuse_len, CHUNK_SIZE)
            self.assertEqual(reuse_len % BLOCK_SIZE, 0)
        else:
            self.assertEqual(reuse_len, 0)
        return reuse_len

    def _send_request(
        self,
        session,
        url,
        case,
        content,
        streaming,
        image_count,
        prefix_case=None,
        expect_reuse=False,
    ):
        # Chunked prefill needs reuse_cache enabled. Distinct early prefixes keep
        # unrelated cases from supplying KV cache unless prefix_case shares one.
        prefix_label = prefix_case or case
        content = [{"type": "text", "text": f"Fixture {prefix_label}. "}] + content
        query = {
            "model": "qwen3_vl",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": OUTPUT_TOKENS,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": streaming,
            "logprobs": True,
            "top_logprobs": 5,
            "logprobs_mode": "original",
            "extra_configs": {
                "do_sample": False,
                "min_new_tokens": OUTPUT_TOKENS,
                "reuse_cache": True,
                "aux_info": True,
                "add_vision_id": False,
            },
        }
        if streaming:
            query["stream_options"] = {"include_usage": True}
        artifact_prefix = f"chunk{self.chunk_size}_{case}"
        with session.post(
            url + "/v1/chat/completions", json=query, stream=streaming, timeout=180
        ) as response:
            if not response.ok:
                self.save(
                    artifact_prefix + ".error.json",
                    {"status": response.status_code, "body": response.text},
                )
            response.raise_for_status()
            events = self._parse_events(response, streaming, artifact_prefix)
        self.save(artifact_prefix + ".http.json", events)
        rows, joined_text, usages, metadata = self._collect_response_metrics(events)
        self.assertEqual(len(rows), OUTPUT_TOKENS)
        self.assertTrue(usages, "missing token usage")
        usage = usages[-1]
        reuse_len = self._validate_usage_and_reuse(
            usage, metadata, image_count, expect_reuse
        )
        self.assertEqual(joined_text, "".join(row["token"] for row in rows))
        self._validate_logprobs(rows)
        return {
            "rows": rows,
            "text": joined_text,
            "usage": usage,
            "reuse_len": reuse_len,
        }

    def request(
        self,
        url,
        case,
        content,
        streaming,
        image_count,
        prefix_case=None,
        expect_reuse=False,
    ):
        log_offset = self.server_log.stat().st_size
        result = self._send_request(
            self.session,
            url,
            case,
            content,
            streaming,
            image_count,
            prefix_case=prefix_case,
            expect_reuse=expect_reuse,
        )
        context_rows, stream_prefixes, prefixes = self._extract_stream_prefixes(
            log_offset
        )
        self.save(
            f"chunk{self.chunk_size}_{case}.chunk_evidence.json",
            {
                "context_rows": context_rows,
                "stream_prefixes": stream_prefixes,
                "prefixes": prefixes,
                "reuse_len": result["reuse_len"],
            },
        )
        base = result["reuse_len"]
        if self.chunk_size:
            self.assertIn(base, prefixes, "initial chunk missing")
            self.assertIn(
                base + CHUNK_SIZE, prefixes, "first intermediate chunk missing"
            )
            self.assertIn(
                base + 2 * CHUNK_SIZE, prefixes, "second intermediate chunk missing"
            )
        else:
            self.assertEqual(prefixes, [base], "reference unexpectedly used chunking")
        return result

    def request_concurrent_pair(self, url, pair_specs):
        log_offset = self.server_log.stat().st_size

        def run_one(spec):
            case, content, streaming, image_count = spec
            with requests.Session() as session:
                session.trust_env = False
                return case, self._send_request(
                    session, url, case, content, streaming, image_count
                )

        with ThreadPoolExecutor(max_workers=len(pair_specs)) as pool:
            results = dict(pool.map(run_one, pair_specs))

        context_rows, stream_prefixes, prefixes = self._extract_stream_prefixes(
            log_offset
        )
        self.save(
            f"chunk{self.chunk_size}_concurrent_pair.chunk_evidence.json",
            {
                "context_rows": context_rows,
                "stream_prefixes": stream_prefixes,
                "prefixes": prefixes,
            },
        )
        self.assertEqual(
            len(stream_prefixes),
            len(pair_specs),
            f"expected {len(pair_specs)} distinct streams, got {stream_prefixes}",
        )
        for req_id, req_prefixes in stream_prefixes.items():
            self.assertEqual(req_prefixes[0], 0, f"stream {req_id} initial prefix")
            self.assertGreaterEqual(
                len(req_prefixes), 3, f"stream {req_id} missing intermediate chunks"
            )
            for prev, curr in zip(req_prefixes, req_prefixes[1:]):
                step = curr - prev
                self.assertGreater(step, 0)
                self.assertEqual(step % BLOCK_SIZE, 0)
                self.assertLessEqual(step, CHUNK_SIZE)
        return results

    def compare(self, reference, actual):
        self.assertEqual(actual["reuse_len"], reference["reuse_len"])
        self.assertEqual(actual["usage"], reference["usage"])
        self.assertEqual(actual["text"], reference["text"])
        for step, (expected, observed) in enumerate(
            zip(reference["rows"], actual["rows"])
        ):
            self.assertEqual(observed["bytes"], expected["bytes"], f"token {step}")
            # BF16 covers image chunking and exact greedy output. FP16 also
            # checks scores; BF16 scores are more sensitive to the prefill shape.
            if self.act_type == "FP16":
                self.assertAlmostEqual(
                    observed["logprob"],
                    expected["logprob"],
                    delta=0.03,
                    msg=f"sampled token {step}",
                )
                expected_top = {
                    tuple(candidate["bytes"]): candidate["logprob"]
                    for candidate in expected["top_logprobs"]
                }
                observed_top = {
                    tuple(candidate["bytes"]): candidate["logprob"]
                    for candidate in observed["top_logprobs"]
                }
                # Candidates near the fifth-place boundary can swap after rounding.
                self.assertGreaterEqual(
                    len(expected_top.keys() & observed_top.keys()), 4
                )
                for token in expected_top.keys() & observed_top.keys():
                    # A log-space delta amplifies tiny tail-probability changes
                    # between FP16 prefill shapes and norm implementations.
                    self.assertTrue(
                        math.isclose(
                            math.exp(observed_top[token]),
                            math.exp(expected_top[token]),
                            rel_tol=0.03,
                            abs_tol=1e-4,
                        ),
                        msg=f"candidate at token {step}",
                    )

    def _run_concurrent_cases(self, url, chunk_size, concurrent_pair, references):
        if not concurrent_pair:
            return
        if chunk_size == 0:
            for case, content, streaming, image_count in concurrent_pair:
                with self.subTest(chunk_size=0, case=case):
                    actual = self.request(url, case, content, streaming, image_count)
                    self.save(f"chunk0_{case}.json", actual)
                    references[case] = actual
            return
        with self.subTest(chunk_size=chunk_size, case="concurrent_pair"):
            actuals = self.request_concurrent_pair(url, concurrent_pair)
            for case, actual in actuals.items():
                self.save(f"chunk{chunk_size}_{case}.json", actual)
                self.compare(references[case], actual)

    def test_image_crosses_chunks_with_mrope_and_deepstack(self):
        describe = {"type": "text", "text": "Describe this image briefly."}
        # (case, content, streaming, image_count, prefix_case, expect_reuse)
        cases = [
            ("one_image", [self.image, describe], False, 1, None, False),
            (
                # Immediately reuses one_image's KV blocks (~2752 tokens, mid-image 1),
                # then crosses image 1's tail + text + image 2 across multiple chunks.
                "prefix_reuse_mid_image",
                [
                    self.image,
                    {"type": "text", "text": "Now compare it with a second copy."},
                    self.image,
                    {"type": "text", "text": "Describe what both images show."},
                ],
                False,
                2,
                "one_image",
                True,
            ),
            (
                "text_then_image_stream",
                [
                    {"type": "text", "text": "Look carefully. " * 40},
                    self.image,
                    describe,
                ],
                True,
                1,
                None,
                False,
            ),
            (
                # Leading and trailing text each exceed CHUNK_SIZE, so chunk 0 skips
                # the future image (feature_loc >= window_end) and final chunks skip
                # the completed image (feature_end <= window_start).
                "long_text_around_image",
                [
                    {"type": "text", "text": "Look carefully at every detail. " * 50},
                    self.image,
                    {
                        "type": "text",
                        "text": (
                            "Wait before answering and review everything carefully. "
                            * 35
                            + "Describe this image briefly."
                        ),
                    },
                ],
                False,
                1,
                None,
                False,
            ),
            (
                "text_only_chunked",
                [
                    {
                        "type": "text",
                        "text": (
                            "Read this reference note carefully. " * 80
                            + "Repeat the exact sequence: 1, 2, 3, 4, 5, 6, 7, 8."
                        ),
                    }
                ],
                False,
                0,
                None,
                False,
            ),
        ]
        concurrent_pair = [
            (
                "concurrent_mm_a",
                [
                    self.image,
                    {
                        "type": "text",
                        "text": (
                            "Review carefully. " * 25 + "Describe this image briefly."
                        ),
                    },
                ],
                False,
                1,
            ),
            (
                "concurrent_mm_b",
                [
                    self.image,
                    {"type": "text", "text": "Summarize the scene briefly."},
                ],
                False,
                1,
            ),
        ]
        if self.single_image_only:
            cases = cases[:1]
            concurrent_pair = []
        references = {}
        for chunk_size in (0, CHUNK_SIZE):
            self.chunk_size = chunk_size
            with ExitStack() as stack:
                url = self.start_server(chunk_size, stack)
                for (
                    case,
                    content,
                    streaming,
                    image_count,
                    prefix_case,
                    expect_reuse,
                ) in cases:
                    with self.subTest(chunk_size=chunk_size, case=case):
                        actual = self.request(
                            url,
                            case,
                            content,
                            streaming,
                            image_count,
                            prefix_case=prefix_case,
                            expect_reuse=expect_reuse,
                        )
                        self.save(f"chunk{chunk_size}_{case}.json", actual)
                        if chunk_size == 0:
                            references[case] = actual
                        else:
                            self.compare(references[case], actual)
                self._run_concurrent_cases(url, chunk_size, concurrent_pair, references)


class ChunkedMultimodalFP16Test(ChunkedMultimodalTest):
    act_type = "FP16"
    tp_size = 1
    single_image_only = True


if __name__ == "__main__":
    unittest.main()
