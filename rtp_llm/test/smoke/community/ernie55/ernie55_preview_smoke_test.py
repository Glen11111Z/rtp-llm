"""ERNIE-5.5-Flash-Preview real-checkpoint SM103 smoke & semantic golden contract.

Covers DP4+EP4 colocated (PDFUSION) with MXFP4 routed experts, FP8 attention/MLP,
FlashIndexer, MultiMax LM head, FP8 KV cache, DSpARK bundled draft (gamma=7),
CUDA Graph replay, greedy determinism, prefix reuse Scenarios (1)/(3), and
OpenAI /v1/chat/completions semantic & golden checks via Ernie55Renderer.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests
from rtp_llm.test.utils.maga_server_manager import MagaServerManager
from transformers import AutoTokenizer

_PREVIEW_CKPT_CANDIDATES = (
    "/mnt/fuse/smoke-test/hf/baidu--ERNIE-5.5-Flash-Preview--ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe",
    "/mnt/local/models/ERNIE-5.5-Flash-Preview",
)
_PREVIEW_CKPT_ALIASES = _PREVIEW_CKPT_CANDIDATES + ("baidu/ERNIE-5.5-Flash-Preview",)
_DEFAULT_SMOKE_ARGS = (
    "--tp_size 1 --dp_size 4 --ep_size 4 --world_size 4 "
    "--use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
    "--act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --max_seq_len 8192 "
    "--load_method fastsafetensors --fake_balance_expert 0 --reuse_cache 1 "
    "--enable_device_cache 1 --enable_memory_cache 1 --memory_cache_size_mb 4096 "
    "--frontend_server_count 1 --max_context_batch_size 4 --concurrency_limit 8 "
    "--enable_cuda_graph 1 --decode_capture_config 1,2,4 --warm_up 0 "
    "--sp_type dspark --sp_model_type ernie5_5_dspark --sp_act_type BF16 "
    "--gen_num_per_cycle 7 --kv_cache_mem_mb 32768 --reserver_runtime_mem_mb 32768"
)


def _env(name: str, default: str = "") -> str:
    return os.environ[name] if name in os.environ else default


def _opt(mapping: Any, key: Any, default: Any = None) -> Any:
    return mapping[key] if mapping is not None and key in mapping else default


def _resolve_preview_ckpt(raw_path: str) -> str:
    if raw_path and (Path(raw_path) / "config.json").is_file():
        return raw_path
    norm = raw_path.rstrip("/")
    if not norm or norm in _PREVIEW_CKPT_ALIASES:
        for candidate in _PREVIEW_CKPT_CANDIDATES:
            if (Path(candidate) / "config.json").is_file():
                return candidate
    return raw_path


def _parse_flags(args_str: str) -> Dict[str, str]:
    flags: Dict[str, str] = {}
    tokens = shlex.split(args_str)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok[2:].split("=", 1)
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                k, v = tok[2:], tokens[i + 1]
                i += 1
            else:
                k, v = tok[2:], "1"
            flags[k] = v
        i += 1
    return flags


def _drop_flag(args_str: str, flag_name: str) -> List[str]:
    tokens, out, i = shlex.split(args_str), [], 0
    while i < len(tokens):
        if tokens[i] == flag_name:
            i += (
                2 if (i + 1 < len(tokens) and not tokens[i + 1].startswith("--")) else 1
            )
        elif tokens[i].startswith(flag_name + "="):
            i += 1
        else:
            out.append(tokens[i])
            i += 1
    return out


def _visible_gpus(default_ws: int) -> List[str]:
    raw = _env("CUDA_VISIBLE_DEVICES").strip()
    return (
        [x.strip() for x in raw.split(",") if x.strip()]
        if raw
        else [str(i) for i in range(default_ws)]
    )


def _base_env(gpus: Sequence[str], ws: int) -> Dict[str, str]:
    return {
        "LOAD_PYTHON_MODEL": "1",
        "LOG_LEVEL": _env("LOG_LEVEL", "DEBUG"),
        "FT_SERVER_TEST": "1",
        "ROLE_TYPE": "PDFUSION",
        "CUDA_VISIBLE_DEVICES": ",".join(gpus),
        "WORLD_SIZE": str(ws),
        "RTP_LLM_STREAM_ASYNC": "1",
    }


def _canonical_openai_result(resp: Dict[str, Any]) -> Dict[str, Any]:
    choices = _opt(resp, "choices") or []
    first = choices[0] if choices else {}
    msg = _opt(first, "message") or {}
    canonical_msg: Dict[str, Any] = {
        "role": _opt(msg, "role", "assistant"),
        "content": _opt(msg, "content"),
        "reasoning_content": _opt(msg, "reasoning_content"),
    }
    tool_calls = _opt(msg, "tool_calls")
    if tool_calls is not None:
        canonical_msg["tool_calls"] = [
            {
                "index": _opt(tc, "index", idx),
                "type": _opt(tc, "type", "function"),
                "function": {
                    "name": _opt(_opt(tc, "function") or {}, "name"),
                    "arguments": _opt(_opt(tc, "function") or {}, "arguments"),
                },
            }
            for idx, tc in enumerate(tool_calls)
        ]
    return {
        "choices": [
            {
                "index": 0,
                "message": canonical_msg,
                "finish_reason": _opt(first, "finish_reason"),
            }
        ]
    }


def _golden_view(result: Dict[str, Any], strip_reasoning: bool) -> Dict[str, Any]:
    if not strip_reasoning:
        return result
    return {
        "choices": [
            {
                "index": _opt(c, "index", 0),
                "message": {
                    k: v
                    for k, v in (_opt(c, "message") or {}).items()
                    if k != "reasoning_content"
                },
                "finish_reason": _opt(c, "finish_reason"),
            }
            for c in (_opt(result, "choices") or [])
        ]
    }


class Ernie55PreviewSmokeTest(unittest.TestCase):
    smoke_mode: str = "dp"
    fixture_rel: str = "data/model/ernie55/preview_dp4_ep4_dspark_sm103.json"

    @classmethod
    def setUpClass(cls) -> None:
        cls.ckpt = _resolve_preview_ckpt(_env("CHECKPOINT_PATH"))
        if (
            not cls.ckpt
            or not (Path(cls.ckpt) / "model.safetensors.index.json").is_file()
        ):
            raise unittest.SkipTest(
                f"ERNIE-5.5-Flash-Preview checkpoint not visible: {cls.ckpt!r}"
            )
        cls.fixture_path = Path(__file__).resolve().parents[2] / cls.fixture_rel
        cls.fixture = json.loads(cls.fixture_path.read_text(encoding="utf-8"))
        cls.tokenizer = AutoTokenizer.from_pretrained(
            cls.ckpt, trust_remote_code=True, local_files_only=True
        )
        cls.out_dir = Path(_env("TEST_UNDECLARED_OUTPUTS_DIR", "."))
        cls.out_dir.mkdir(parents=True, exist_ok=True)

        raw_smoke = _env("SMOKE_ARGS", _DEFAULT_SMOKE_ARGS)
        flags = _parse_flags(raw_smoke)
        cls.dp_size = int(_opt(flags, "dp_size", "1"))
        cls.cuda_graph_enabled = _opt(flags, "enable_cuda_graph", "1") == "1"
        cls.gamma = int(_opt(flags, "gen_num_per_cycle", "7"))

        cls.session = requests.Session()
        cls.session.trust_env = False
        cls.addClassCleanup(cls.session.close)
        cls.server: Optional[MagaServerManager] = None

        t0 = time.monotonic()
        cls._start_server(raw_smoke, flags)
        cls.load_seconds = time.monotonic() - t0
        assert cls.server is not None
        for _ in range(max(1, cls.dp_size)):
            cls.session.post(
                f"http://127.0.0.1:{cls.server.port}/set_log_level",
                json={"log_level": "DEBUG"},
                timeout=30,
            ).raise_for_status()
        cls.log_offset = Path(cls.server.log_file_path).stat().st_size
        cls.dspark_stats: List[Dict[str, Any]] = []

        slog = Path(cls.server.log_file_path).read_text(errors="replace")
        for marker in ("Ernie55Model initialized:", "Ernie55DSparkModel configured:"):
            if marker not in slog:
                raise AssertionError(
                    f"Missing {marker!r} in {cls.server.log_file_path}"
                )

    @classmethod
    def _start_server(cls, raw_smoke: str, flags: Dict[str, str]) -> None:
        ws = int(_opt(flags, "world_size", "4"))
        gpus = _visible_gpus(ws)[:ws]
        tokens = _drop_flag(raw_smoke, "--pd_sep")
        for flag, val in (
            ("--sp_checkpoint_path", cls.ckpt),
            ("--sp_model_type", "ernie5_5_dspark"),
            ("--gen_num_per_cycle", str(cls.gamma)),
        ):
            if flag not in tokens:
                tokens.extend([flag, val])
        cls.server = MagaServerManager(
            env_args=_base_env(gpus, ws),
            role_name="ernie55_preview_dp",
            smoke_args_str=" ".join(shlex.quote(t) for t in tokens),
        )
        cls.addClassCleanup(cls.server.stop_server)
        if not cls.server.start_server(
            model_path=cls.ckpt, model_type="ernie5_5_moe", timeout=3600
        ):
            raise AssertionError(
                f"DP server failed to start; log={cls.server.log_file_path}"
            )

    def _post_raw(
        self,
        label: str,
        payload_key: str,
        prompts: Any,
        *,
        reuse: bool,
        max_new: int = 28,
    ) -> Dict[str, Any]:
        assert self.server is not None
        body = {
            payload_key: prompts,
            "generate_config": {
                "max_new_tokens": max_new,
                "top_k": 1,
                "top_p": 1.0,
                "random_seed": 42,
                "reuse_cache": reuse,
                "can_use_pd_separation": False,
                "return_input_ids": True,
                "return_output_ids": True,
                "aux_info": True,
            },
        }
        resp = self.session.post(
            f"http://127.0.0.1:{self.server.port}/", json=body, timeout=900
        )
        (self.out_dir / f"{label}.http.txt").write_text(resp.text, encoding="utf-8")
        resp.raise_for_status()
        actual = resp.json()
        self.assertNotIn("error_code", actual, f"{label}: {actual}")
        if payload_key == "prompt":
            aux = actual["aux_info"]
            self.assertEqual(aux["pd_sep"], False, label)
            self._record_dspark(label, aux)
        return actual

    def _record_dspark(self, label: str, aux: Dict[str, Any]) -> None:
        rounds = int(_opt(aux, "speculative_draft_rounds", 0) or 0)
        accepted = list(_opt(aux, "speculative_accepted_tokens_per_pos") or [])
        out_len = int(_opt(aux, "output_len", 0) or 0)
        entry = {
            "label": label,
            "rounds": rounds,
            "output_len": out_len,
            "accepted_per_pos": accepted,
            "total_spec_accepted": sum(int(x) for x in accepted),
            "avg_tokens_per_cycle": (
                round(float(out_len) / rounds, 4) if rounds > 0 else 0.0
            ),
            "per_pos_accept_rate": (
                [round(float(x) / rounds, 4) for x in accepted] if rounds > 0 else []
            ),
        }
        self.dspark_stats.append(entry)
        logging.info("[dspark-stat] %s: %s", label, entry)

    def _seed_prefix(self, label: str, prompt: str) -> None:
        for i in range(self.dp_size):
            r = self._post_raw(
                f"{label}_seed_{i}", "prompt", prompt, reuse=True, max_new=8
            )
            self.assertEqual(int(r["aux_info"]["reuse_len"]), 0)

    def _assert_semantic_contract(
        self, name: str, contract: Dict[str, Any], canonical: Dict[str, Any]
    ) -> None:
        choice = canonical["choices"][0]
        msg = choice["message"]
        content = _opt(msg, "content") or ""
        reasoning = _opt(msg, "reasoning_content")
        expected_reason = _opt(contract, "finish_reason")
        if expected_reason is not None:
            self.assertEqual(
                _opt(choice, "finish_reason"),
                expected_reason,
                f"{name}: finish_reason mismatch in {canonical}",
            )
        req_think = _opt(contract, "require_thinking")
        if req_think is True:
            self.assertTrue(
                reasoning and reasoning.strip(),
                f"{name}: expected non-empty reasoning_content in {canonical}",
            )
            for tag in ("<ernie:think>", "</ernie:think>"):
                self.assertNotIn(tag, reasoning)
        elif req_think is False:
            self.assertIsNone(
                reasoning,
                f"{name}: unexpected reasoning_content when thinking disabled",
            )
        for tag in ("<ernie:think>", "</ernie:think>", "<|ernie:im_end|>"):
            self.assertNotIn(tag, content)
        for substr in _opt(contract, "content_contains") or ():
            self.assertIn(substr, content, f"{name}: missing {substr!r} in {content!r}")
        min_chars = int(_opt(contract, "min_content_chars", 0))
        if min_chars > 0:
            self.assertGreaterEqual(
                len(content.strip()),
                min_chars,
                f"{name}: content too short: {content!r}",
            )
        expected_tool = _opt(contract, "tool_name")
        if expected_tool is not None:
            calls = _opt(msg, "tool_calls") or []
            self.assertGreaterEqual(
                len(calls), 1, f"{name}: missing tool_calls in {canonical}"
            )
            self.assertEqual(calls[0]["function"]["name"], expected_tool)
            parsed_args = json.loads(calls[0]["function"]["arguments"])
            arg_substr = _opt(contract, "tool_arg_contains")
            if arg_substr is not None:
                self.assertIn(arg_substr, json.dumps(parsed_args, ensure_ascii=False))

    def _assert_cuda_graph_replayed(self) -> None:
        assert self.server is not None
        log_path = Path(self.server.log_file_path)
        full_log = log_path.read_text(errors="replace")
        self.assertIn("CUDA graph capture is enabled", full_log)
        captured = re.findall(
            r"\[CudaGraph Memory\] captured batch size (\d+)", full_log
        )
        self.assertTrue(captured, "No CUDA Graph bucket completed capture")
        rank0_runners = len(
            re.findall(r"\[RANK 0\].*Initialize CudaGraphRunner", full_log)
        )
        self.assertGreaterEqual(
            rank0_runners, 3, f"Expected >=3 CudaGraphRunners, got {rank0_runners}"
        )
        rank0_cap_b1 = len(re.findall(r"\[RANK 0\].*captured batch size 1\b", full_log))
        self.assertGreaterEqual(
            rank0_cap_b1, 3, f"Expected >=3 captured bs=1 graphs, got {rank0_cap_b1}"
        )
        with log_path.open("rb") as reader:
            reader.seek(self.log_offset)
            runtime_log = reader.read().decode(errors="replace")
        replayed = re.findall(
            r"\[PyWrappedModel\] using CUDA graph forward, "
            r"is_target_verify=(?:0|1), is_prefill=(?:0|1), graph_bs=(\d+)",
            runtime_log,
        )
        self.assertTrue(
            replayed,
            f"No runtime CUDA Graph replay in {log_path} (captured={sorted(set(captured))})",
        )
        replayed_bs = sorted({int(bs) for bs in replayed})
        self.assertIn(1, replayed_bs, f"Expected graph_bs=1 replay, got {replayed_bs}")
        self.assertTrue(
            any(bs >= 2 for bs in replayed_bs),
            f"Expected graph_bs>=2 replay, got {replayed_bs}",
        )

    def test_preview_e2e_dspark_reuse_graph_and_openai_golden(self) -> None:
        # 1. Raw greedy determinism + DSpARK acceptance verification
        prompt = "The capital of France is"
        r0 = self._post_raw("greedy_0", "prompt", prompt, reuse=False, max_new=28)
        r1 = self._post_raw("greedy_1", "prompt", prompt, reuse=False, max_new=28)
        self.assertEqual(r0["output_ids"], r1["output_ids"])
        self.assertEqual(r0["response"], r1["response"])
        self.assertGreaterEqual(int(r0["aux_info"]["speculative_draft_rounds"]), 2)
        acc = r0["aux_info"]["speculative_accepted_tokens_per_pos"]
        self.assertEqual(len(acc), self.gamma)
        self.assertGreater(sum(acc), 0)

        # 2. Prefix cache reuse Scenarios (1) & (3)
        chunks = [
            f"Entry {i:03d}: ERNIE 5.5 Flash Preview combines HCA compression, DSA sparse attention, MXFP4 experts, and DSpARK.\n"
            for i in range(64)
        ]
        long_prefix = "Technical summary archive:\n" + "".join(chunks)
        while len(self.tokenizer.encode(long_prefix)) < 600:
            long_prefix += chunks[0]

        follow_1 = long_prefix + "Count upward strictly by ten: 10, 20, 30, 40, 50, 60,"
        uncached_1 = self._post_raw(
            "reuse1_uncached", "prompt", follow_1, reuse=False, max_new=16
        )
        self._seed_prefix("reuse1", long_prefix + "Seed completion.")
        cached_1 = self._post_raw(
            "reuse1_cached", "prompt", follow_1, reuse=True, max_new=16
        )
        reuse_1 = int(cached_1["aux_info"]["reuse_len"])
        self.assertGreaterEqual(reuse_1, 512)
        self.assertEqual(reuse_1 % 256, 0)
        u1_ids = [int(t) for t in uncached_1["output_ids"][0]]
        c1_ids = [int(t) for t in cached_1["output_ids"][0]]
        self.assertEqual(
            c1_ids[:6], u1_ids[:6], f"reuse1 mismatch: {c1_ids} vs {u1_ids}"
        )

        cold_a = "Arithmetic sequence: 10 + 10 = 20, 20 + 20 = 40, 30 + 30 ="
        hit_b = long_prefix + "Summarize the core model components in one sentence:"
        cold_c = "Powers of two: 2, 4, 8, 16, 32, 64,"
        bases = [
            self._post_raw(f"reuse3_base_{tag}", "prompt", p, reuse=False, max_new=16)
            for tag, p in (("a", cold_a), ("b", hit_b), ("c", cold_c))
        ]
        rows = self._post_raw(
            "mixed_batch",
            "prompt_batch",
            [cold_a, hit_b, cold_c],
            reuse=True,
            max_new=16,
        )["response_batch"]
        self.assertEqual(len(rows), 3)
        reuses = [int(row["aux_info"]["reuse_len"]) for row in rows]
        self.assertEqual(reuses[0], 0, f"cold_A hit cache: {reuses}")
        self.assertGreaterEqual(reuses[1], 512, f"hit_B reuse too small: {reuses}")
        self.assertEqual(reuses[1] % 256, 0)
        self.assertEqual(reuses[2], 0, f"cold_C hit cache: {reuses}")
        reuse3_exact: List[bool] = []
        for idx, base in enumerate(bases):
            row_ids = [int(t) for t in rows[idx]["output_ids"][0]]
            base_ids = [int(t) for t in base["output_ids"][0]]
            reuse3_exact.append(row_ids == base_ids)
            if idx == 1:
                self.assertEqual(
                    row_ids[:6], base_ids[:6], f"batch[{idx}] prefix mismatch"
                )
            else:
                self.assertEqual(row_ids, base_ids, f"batch[{idx}] mismatch")

        # 3. OpenAI /v1/chat/completions semantic & golden checks
        assert self.server is not None
        save_mode = _env("SAVE_RESPONSE", "False") == "True"
        fixture_stem = Path(self.fixture_rel).stem
        actual_dir = self.out_dir / "smoke_actual" / "data" / "model" / "ernie55"
        actual_dir.mkdir(parents=True, exist_ok=True)
        recorded_queries: List[Dict[str, Any]] = []
        for idx, case in enumerate(self.fixture["query_result"]):
            name = case["name"]
            payload = {**case["query"], "model": "ernie55", "stream": False}
            resp = self.session.post(
                f"http://127.0.0.1:{self.server.port}/v1/chat/completions",
                json=payload,
                timeout=900,
            )
            (self.out_dir / f"openai_{idx}_{name}.http.txt").write_text(
                resp.text, encoding="utf-8"
            )
            resp.raise_for_status()
            body = resp.json()
            canonical = _canonical_openai_result(body)
            (actual_dir / f"{fixture_stem}.query_{idx}.json").write_text(
                json.dumps(canonical, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            contract = _opt(case, "expect_contract") or {}
            self._assert_semantic_contract(name, contract, canonical)
            if not save_mode:
                expected = _opt(case, "result") or {}
                self.assertTrue(
                    expected, f"{name}: golden result empty and SAVE_RESPONSE off"
                )
                strip = _opt(contract, "require_thinking") is True
                actual_cmp = _golden_view(canonical, strip)
                expected_cmp = _golden_view(expected, strip)
                alt_cmps = [
                    _golden_view(alt, strip)
                    for alt in (_opt(case, "result_alternatives") or [])
                ]
                if actual_cmp != expected_cmp and actual_cmp not in alt_cmps:
                    self.assertEqual(
                        actual_cmp, expected_cmp, f"{name}: diverged from golden"
                    )
            recorded_queries.append(
                {
                    "idx": idx,
                    "name": name,
                    "canonical": canonical,
                    "usage": _opt(body, "usage"),
                }
            )

        # 4. Concurrent multi-request decode batch (exercises graph_bs >= 2)
        graph_prompts = [
            "Explain in thorough technical detail how modern CPU branch predictors, instruction pipelines, out-of-order execution, and cache hierarchies interact:",
            "Write a step-by-step mathematical guide covering eigenvalues, eigenvectors, singular value decomposition, and principal component analysis:",
            "Describe in detail how distributed consensus protocols handle leader election, log replication, network partitions, and dynamic membership changes:",
            "Walk through how relational database storage engines combine B-tree indexing, write-ahead logging, MVCC snapshots, and cost-based query optimization:",
        ]
        graph_rows = self._post_raw(
            "concurrent_graph_batch",
            "prompt_batch",
            graph_prompts,
            reuse=False,
            max_new=160,
        )["response_batch"]
        self.assertEqual(len(graph_rows), len(graph_prompts))
        graph_batch_stats = []
        for idx, row in enumerate(graph_rows):
            self.assertTrue(
                _opt(row, "finished"), f"concurrent_graph_batch[{idx}] unfinished"
            )
            out_ids = [int(t) for t in row["output_ids"][0]]
            self.assertGreaterEqual(
                len(out_ids), 64, f"concurrent_graph_batch[{idx}] len={len(out_ids)}"
            )
            aux = row["aux_info"]
            rounds = int(aux["speculative_draft_rounds"])
            acc_g = [int(x) for x in aux["speculative_accepted_tokens_per_pos"]]
            self.assertGreaterEqual(rounds, 2)
            self.assertGreater(sum(acc_g), 0)
            graph_batch_stats.append(
                {
                    "idx": idx,
                    "output_len": len(out_ids),
                    "rounds": rounds,
                    "accepted": sum(acc_g),
                }
            )

        if self.cuda_graph_enabled:
            self._assert_cuda_graph_replayed()

        summary = {
            "ckpt": self.ckpt,
            "pd_separation": False,
            "load_seconds": round(self.load_seconds, 2),
            "gamma": self.gamma,
            "dspark_stats": self.dspark_stats,
            "reuse_1": reuse_1,
            "reuse_1_ids": {
                "uncached": u1_ids,
                "cached": c1_ids,
                "exact": c1_ids == u1_ids,
            },
            "reuse_3": reuses,
            "reuse_3_exact": reuse3_exact,
            "openai_queries": recorded_queries,
            "concurrent_graph_batch": graph_batch_stats,
        }
        (self.out_dir / f"{fixture_stem}_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dp", choices=("dp",))
    parser.add_argument(
        "--fixture", default="data/model/ernie55/preview_dp4_ep4_dspark_sm103.json"
    )
    args, remaining = parser.parse_known_args()
    Ernie55PreviewSmokeTest.smoke_mode = args.mode
    Ernie55PreviewSmokeTest.fixture_rel = args.fixture
    sys.argv = [sys.argv[0]] + remaining
    unittest.main()
