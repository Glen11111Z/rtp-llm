"""GB200 CP2/DP2 P/D smoke with CED, DSpark, Engram, verify graph and resident weights."""

import io
import json
import logging
import math
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from rtp_llm.resident_weights import store
from rtp_llm.test.smoke import deepseek_v41_dspark_contract_test as dspark
from rtp_llm.test.smoke import deepseek_v41_pd_contract_test as pd

EXPECTED_SLOTS = 8  # 4 GPUs (2 prefill + 2 decode) x 2 roles (target + draft)
_FLEXLB_QUEUE_TIMEOUT_MS = 180000
_FLEXLB_GRPC_PORT_OFFSET = 2


def _read_flexlb_pv_records(log_dir: Path) -> List[Dict[str, Any]]:
    pv_path = Path(log_dir) / "pv.log"
    if not pv_path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for raw_line in pv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        brace_idx = raw_line.find("{")
        if brace_idx < 0:
            continue
        try:
            parsed = json.loads(raw_line[brace_idx:].strip())
        except json.JSONDecodeError:
            continue
        if type(parsed) is dict and "event" not in parsed:
            records.append(parsed)
    return records


def _is_vit_round_record(record: Mapping[str, Any]) -> bool:
    if record.get("vitRouteOnly") is True:
        return True
    response = record.get("response")
    if type(response) is dict and record.get("success") is True:
        statuses = response.get("server_status") or []
        roles = {
            str(status.get("role", "")).upper()
            for status in statuses
            if type(status) is dict and status.get("role")
        }
        if roles == {"VIT"}:
            return True
    return False


def _make_flexlb_smoke_png_bytes() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (64, 64), (24, 96, 200))
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 12, 52, 52), fill=(240, 180, 40))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _start_flexlb_media_server(
    png_bytes: bytes,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path != "/test.png":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png_bytes)))
            self.end_headers()
            self.wfile.write(png_bytes)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}/test.png"


def _wait_tcp_port_ready(host: str, port: int, timeout_s: float, label: str) -> None:
    deadline = time.monotonic() + timeout_s
    last_error = None
    while True:
        try:
            with socket.create_connection((host, int(port)), timeout=2.0):
                logging.info("%s %s:%s ready", label, host, port)
                return
        except OSError as exc:
            last_error = exc
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{label} {host}:{port} not ready in {timeout_s:.0f}s"
                ) from last_error
            time.sleep(1.0)


def _infer_param_value(param: Any) -> Any:
    choice = param.WhichOneof("parameter_choice")
    if choice == "string_param":
        return param.string_param
    if choice == "int64_param":
        return param.int64_param
    if choice == "bool_param":
        return param.bool_param
    if choice == "double_param":
        return param.double_param
    if choice == "uint64_param":
        return param.uint64_param
    return None


def _response_status_code(parameters: Dict[str, Any]) -> Optional[int]:
    val = parameters.get("status_code")
    if val is None and "__messages__" in parameters:
        try:
            msg = json.loads(parameters["__messages__"])
            if type(msg) is dict and type(msg.get("header")) is dict:
                val = msg["header"].get("status_code")
        except (TypeError, ValueError):
            val = None
    try:
        return int(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _parse_generated_ids(infer_response: Any) -> tuple[List[int], Optional[int]]:
    generated: List[int] = []
    prompt_token_num: Optional[int] = None
    for idx, out in enumerate(infer_response.outputs):
        if idx >= len(infer_response.raw_output_contents):
            break
        raw = infer_response.raw_output_contents[idx]
        if out.name == "generated_ids" and out.datatype == "INT32":
            count = len(raw) // 4
            if count > 0 and list(out.shape)[-1:] != [0]:
                generated.extend(struct.unpack("<%di" % count, raw))
        elif out.name == "prompt_token_num" and out.datatype == "INT32" and len(raw) >= 4:
            prompt_token_num = struct.unpack("<i", raw[:4])[0]
    return generated, prompt_token_num


class DeepSeekV41FullContractTest(
    dspark.DeepSeekV41DSparkContractTest, pd.DeepSeekV41PDContractTest
):
    prefill_cp_size = 2
    decode_dp_size = 2
    short_prompt = (
        "Write the numbers from one to twenty, separated by commas: one, two,"
    )
    # Main's speculative output reports acceptance, not generation scores.
    # Keep the PD token/text repeatability and CED checks, and the DSpark
    # acceptance and verify-graph checks inherited from the two runners.
    compare_generation_logits = False
    golden_filename = "full_feature_cp2_dp2.json"

    def _flexlb_two_round_ttl_enabled(self) -> bool:
        return os.environ.get("SMOKE_ASSERT_FLEXLB_TWO_ROUND_TTL", "0") == "1"

    def _role_extra_env(self, role: str) -> dict:
        extra = super()._role_extra_env(role)
        if self._flexlb_two_round_ttl_enabled():
            extra["VIT_SEPARATION"] = "2"
        return extra

    def setUp(self):
        self.store_name = f"ci_dsv41_{uuid.uuid4().hex}"
        previous = os.environ.get("RTP_LLM_RESIDENT_STORE")
        os.environ["RTP_LLM_RESIDENT_STORE"] = self.store_name

        def restore_store_name():
            if previous is None:
                os.environ.pop("RTP_LLM_RESIDENT_STORE", None)
            else:
                os.environ["RTP_LLM_RESIDENT_STORE"] = previous

        self.addCleanup(restore_store_name)
        # Keep the store outside both server process trees. It outlives server restarts,
        # but its owner PID bounds its lifetime if the test is killed before cleanup.
        self.addCleanup(self._stop_store)
        store.ensure_running(self.store_name, owner_pid=os.getpid())
        super().setUp()

    def _stop_store(self):
        try:
            store.stop_store(self.store_name)
        except (OSError, store.StoreError):
            pass

    def _all_role_logs(self) -> str:
        chunks = []
        for manager in (self.server, self.graph_server):
            log_dir = Path(manager.log_file_path).parent
            chunks.extend(
                path.read_text(errors="replace")
                for path in sorted(log_dir.glob("*.log"))
            )
        return "\n".join(chunks)

    def _assert_resident_weights_restart(self, cold_short: dict) -> None:
        slots = dict(store.list_store(self.store_name).slots or {})
        self.assertEqual(len(slots), EXPECTED_SLOTS, sorted(slots))
        for key, summary in slots.items():
            self.assertGreater(summary.total_bytes, 0, key)
            self.assertGreater(summary.allocations, 0, key)

        self.server.stop_server()
        self.graph_server.stop_server()
        self.assertEqual(set(store.list_store(self.store_name).slots or {}), set(slots))

        self.start_servers(role_suffix="_warm")
        for manager in (self.server, self.graph_server):
            level = self.session.post(
                f"http://127.0.0.1:{manager.port}/set_log_level",
                json={"log_level": "DEBUG"},
                timeout=10,
            )
            level.raise_for_status()
        warm_log_offset = Path(self.graph_server.log_file_path).stat().st_size

        warm_logs = self._all_role_logs()
        attached = set(re.findall(r"attached resident weights (\S+):", warm_logs))
        self.assertEqual(
            attached, set(slots), "Not every rank/role attached from store"
        )
        self.assertNotIn("load weights took", warm_logs)
        self.assertIn("DeepSeek V4.1 Engram initialized on layers", warm_logs)
        self.assertIn("capture success for batch size", warm_logs)

        warm_short = self.request("warm_short_uncached", self.short_prompt, False)
        self.assertEqual(warm_short["output_ids"], cold_short["output_ids"])
        self.assertEqual(warm_short["response"], cold_short["response"])
        with Path(self.graph_server.log_file_path).open("rb") as reader:
            reader.seek(warm_log_offset)
            runtime = reader.read().decode(errors="replace")
        self.assertRegex(
            runtime,
            r"\[PyWrappedModel\] using CUDA graph forward, is_target_verify=1, is_prefill=1, graph_bs=1",
        )

        self.server.stop_server()
        self.graph_server.stop_server()
        store.stop_store(self.store_name)
        with self.assertRaises((OSError, store.StoreError)):
            store.list_store(self.store_name)

    def test_graph_engram_and_prefix_reuse(self):
        super().test_graph_engram_and_prefix_reuse()
        actual = {}
        for record in self.observed:
            label = record["label"]
            result = json.loads((self.output_dir / f"{label}.json").read_text())
            actual[label] = {
                "query": result["query"],
                "output_ids": result["actual"]["output_ids"],
                "response": result["actual"]["response"],
                "input_len": record["input_len"],
                "prefill_reuse_len": record["measured_reuse_len"],
            }
        (self.output_dir / "full_feature_golden_actual.json").write_text(
            json.dumps(actual, ensure_ascii=False, indent=2) + "\n"
        )
        if os.environ.get("SAVE_RESPONSE", "False") != "True":
            golden = (
                Path(__file__).parent / "data/model/deepseek_v41" / self.golden_filename
            )
            self.assertEqual(actual, json.loads(golden.read_text()))
        self.assert_openai_logprobs()
        if self._flexlb_two_round_ttl_enabled():
            self._assert_flexlb_two_round_and_ttl()
        self._assert_resident_weights_restart(actual["short_uncached"])

    def assert_openai_logprobs(self):
        """Exercise token-aligned target logprobs through CP2/DP2 and DSpARK."""
        query = {
            "messages": [
                {"role": "user", "content": "Count from one to ten in English."}
            ],
            "max_tokens": 24,
            "temperature": 0,
            "enable_thinking": False,
            "logprobs": True,
            "top_logprobs": 2,
            "extra_configs": {
                "top_k": 1,
                "random_seed": 42,
                "reuse_cache": False,
                "can_use_pd_separation": True,
            },
        }
        for streaming in (False, True):
            query["stream"] = streaming
            response = self.session.post(
                f"http://127.0.0.1:{self.server.port}/v1/chat/completions",
                json=query,
                stream=streaming,
                timeout=600,
            )
            self.assertEqual(
                response.status_code,
                200,
                response.text if not streaming else response.reason,
            )
            if streaming:
                chunks = []
                for line in response.iter_lines():
                    if not line.startswith(b"data: "):
                        continue
                    payload = line[6:]
                    if payload == b"[DONE]":
                        break
                    chunks.append(json.loads(payload))
                choices = [
                    chunk["choices"][0] for chunk in chunks if chunk.get("choices")
                ]
                content = "".join(
                    choice.get("delta", {}).get("content") or "" for choice in choices
                )
                actual = chunks
            else:
                actual = response.json()
                choices = actual["choices"]
                self.assertEqual(len(choices), 1)
                self.assertTrue(choices[0]["finish_reason"])
                content = choices[0]["message"]["content"]
            records = [
                record
                for choice in choices
                for record in (choice.get("logprobs") or {}).get("content", [])
            ]
            (self.output_dir / f"openai_logprobs_stream_{streaming}.json").write_text(
                json.dumps(
                    {"query": query, "actual": actual}, ensure_ascii=False, indent=2
                )
                + "\n"
            )
            # The frontend terminates OpenAI streams with finish_reason and EOF.
            self.assertTrue(choices)
            self.assertTrue(choices[-1].get("finish_reason"))
            self.assertTrue(content.strip())
            self.assertGreater(
                len(records), 1, "must cover prefill and speculative decode"
            )
            self.assertEqual(
                b"".join(bytes(record["bytes"]) for record in records).decode("utf-8"),
                content,
                "every emitted content token must have exactly one logprob",
            )
            for record in records:
                self.assertTrue(math.isfinite(record["logprob"]))
                self.assertLessEqual(record["logprob"], 1e-5)
                top = record["top_logprobs"]
                self.assertEqual(len(top), query["top_logprobs"])
                scores = [item["logprob"] for item in top]
                self.assertTrue(
                    all(math.isfinite(value) and value <= 1e-5 for value in scores)
                )
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertLessEqual(sum(math.exp(value) for value in scores), 1.00001)
                # Equal-score tokens may use different top-k tie ordering.
                self.assertAlmostEqual(record["logprob"], scores[0], places=4)
                self.assertLessEqual(record["logprob"], scores[0] + 1e-5)
                for candidate in top:
                    if candidate["bytes"] == record["bytes"]:
                        self.assertAlmostEqual(
                            candidate["logprob"], record["logprob"], places=4
                        )
            response.close()

    @staticmethod
    def _flexlb_backend_pythonpath() -> Optional[str]:
        from rtp_llm.utils import jit_cache_env

        test_srcdir = os.environ.get("TEST_SRCDIR")
        if not test_srcdir:
            return None
        stable_prefix = jit_cache_env.backend_pythonpath_prefix()
        flashinfer_packages = [
            Path(test_srcdir) / f"pip_gpu_cuda13_torch_{package}/site-packages"
            for package in ("flashinfer_python", "flashinfer_cubin")
        ]
        if not all(path.is_dir() for path in flashinfer_packages):
            return None
        inherited = os.environ.get("PYTHONPATH", "")
        leading = stable_prefix + [str(path) for path in flashinfer_packages]
        return os.pathsep.join([*leading, inherited] if inherited else leading)

    @staticmethod
    def _flexlb_pv_delta_after(
        master_log_dir: Path, initial_count: int, min_records: int
    ) -> List[Dict[str, Any]]:
        deadline = time.monotonic() + 10.0
        while True:
            all_records = _read_flexlb_pv_records(master_log_dir)
            delta = all_records[initial_count:]
            if len(delta) >= min_records or time.monotonic() >= deadline:
                return delta
            time.sleep(0.05)

    def _flexlb_failure_diagnostics(
        self,
        master_log_dir: Path,
        frontend_mgr: Any,
        vit_mgr: Any,
    ) -> str:
        """Collect and log trailing lines from FlexLB smoke role logs."""
        candidates = [
            ("v41_frontend", frontend_mgr.log_file_path if frontend_mgr is not None else None),
            ("v41_vit", vit_mgr.log_file_path if vit_mgr is not None else None),
            ("flexlb_master", master_log_dir / "flexlb-master.log"),
            ("prefill", self.server.log_file_path if self.server is not None else None),
            ("decode", self.graph_server.log_file_path if self.graph_server is not None else None),
        ]
        summaries: List[str] = []
        for label, raw_path in candidates:
            if not raw_path:
                continue
            path = Path(raw_path)
            if not path.is_file():
                continue
            try:
                lines = path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()[-80:]
            except OSError:
                continue
            tail = "\n".join(lines)
            logging.error("[FlexLB Diagnostic %s (%s)]:\n%s", label, path, tail)
            non_empty = [line for line in lines if line.strip()]
            summaries.append(f"{label} tail: {non_empty[-5:] if non_empty else []}")
        return " | ".join(summaries)

    def _run_flexlb_dash_sc_grpc(
        self,
        *,
        dash_sc_grpc_addr: str,
        master_log_dir: Path,
        case_name: str,
        input_ids: List[int],
        ds_headers: Dict[str, Any],
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: float = 120.0,
    ) -> tuple[Dict[str, Any], float, List[Dict[str, Any]]]:
        import grpc

        from rtp_llm.dash_sc import (
            SamplingParams,
            build_model_infer_request,
            dash_sc_grpc_client_channel_options,
        )
        from rtp_llm.dash_sc.proto import predict_v2_pb2_grpc

        before_count = len(_read_flexlb_pv_records(master_log_dir))
        request = build_model_infer_request(
            request_id=f"smoke_v41_{case_name}",
            model_name="default",
            input_ids=input_ids,
            sampling=SamplingParams(
                max_new_tokens=16, top_k=1, top_p=1.0, temperature=0.0
            ),
            enable_thinking=False,
        )
        request.parameters["ds_header_attributes"].string_param = json.dumps(ds_headers)
        if payload is not None:
            request.parameters["payload"].string_param = json.dumps(payload)

        accumulated: List[int] = []
        parameters: Dict[str, Any] = {}
        error_message: Optional[str] = None
        prompt_token_num: Optional[int] = None

        channel = grpc.insecure_channel(
            dash_sc_grpc_addr, options=dash_sc_grpc_client_channel_options()
        )
        started_at = time.monotonic()
        try:
            stub = predict_v2_pb2_grpc.GRPCInferenceServiceStub(channel)
            for resp in stub.ModelStreamInfer(iter([request]), timeout=timeout_s):
                if resp.error_message:
                    error_message = resp.error_message
                    break
                if not resp.HasField("infer_response"):
                    continue
                parameters.update(
                    {
                        k: _infer_param_value(v)
                        for k, v in resp.infer_response.parameters.items()
                    }
                )
                code = _response_status_code(parameters)
                msg = parameters.get("status_message")
                if msg or (code is not None and code >= 400):
                    error_message = str(msg or code)
                    break
                chunk_ids, ptn = _parse_generated_ids(resp.infer_response)
                if chunk_ids:
                    accumulated.extend(chunk_ids)
                if ptn is not None:
                    prompt_token_num = ptn
        finally:
            elapsed_s = time.monotonic() - started_at
            channel.close()

        delta = self._flexlb_pv_delta_after(master_log_dir, before_count, 1)
        return (
            {
                "generated_ids": accumulated,
                "parameters": parameters,
                "status_code": _response_status_code(parameters),
                "status_name": parameters.get("status_name"),
                "error_message": error_message,
                "prompt_token_num": prompt_token_num,
            },
            elapsed_s,
            delta,
        )

    def _assert_flexlb_two_round_and_ttl(self) -> None:
        import grpc

        from rtp_llm.config.dsv41_config import V41Config
        from rtp_llm.config.py_config_modules import (
            MIN_WORKER_INFO_PORT_NUM,
            ServerConfig,
        )
        from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2 import (
            FlexlbScheduleRequestPB,
            RESOURCE_EXHAUSTED as PROTO_RESOURCE_EXHAUSTED,
        )
        from rtp_llm.cpp.model_rpc.proto.flexlb_schedule_service_pb2_grpc import (
            FlexlbServiceStub,
        )
        from rtp_llm.server.host_service import EndPoint, GroupEndPoint, ServiceRoute
        from rtp_llm.test.utils.maga_server_manager import MagaServerManager
        from rtp_llm.test.utils.port_util import PortManager

        smoke_root = str(Path(__file__).parent.parent)
        if smoke_root not in sys.path:
            sys.path.insert(0, smoke_root)
        from smoke.multi_inst_case_runner import SMOKE_SERVICE_ID, SeparatedCaseRunner

        v41_config = V41Config.from_path(self.model_path)
        master_log_dir = self.output_dir / "flexlb_master"
        master_log_dir.mkdir(parents=True, exist_ok=True)

        vit_port = int(MagaServerManager.get_free_port())
        frontend_port = int(MagaServerManager.get_free_port())
        master_ports, master_locks = PortManager().get_consecutive_ports(3)
        master_port = int(master_ports[0])
        master_grpc_port = master_port + _FLEXLB_GRPC_PORT_OFFSET
        master_addr = f"127.0.0.1:{master_port}"

        decode_tp = max(1, self.prefill_cp_size // self.decode_dp_size)
        decode_addrs = [
            f"127.0.0.1:{int(self.decode_port) + rank * MIN_WORKER_INFO_PORT_NUM}"
            for rank in range(0, self.prefill_cp_size, decode_tp)
        ]
        group = GroupEndPoint(
            group="default",
            prefill_endpoint=EndPoint(
                type="Vipserver",
                address=f"127.0.0.1:{self.prefill_port}",
                protocol="http",
                path="/",
            ),
            decode_endpoint=EndPoint(
                type="Vipserver",
                address=",".join(decode_addrs),
                protocol="http",
                path="/",
            ),
            vit_endpoint=EndPoint(
                type="Vipserver",
                address=f"127.0.0.1:{vit_port}",
                protocol="http",
                path="/",
            ),
        )
        route = ServiceRoute(
            service_id=SMOKE_SERVICE_ID,
            role_endpoints=[group],
            use_local=True,
            master_endpoint=EndPoint(
                type="Vipserver", address=master_addr, protocol="http", path="/"
            ),
        )
        route_json = route.model_dump_json()
        extra_pythonpath = self._flexlb_backend_pythonpath()

        media_server = None
        vit_mgr = None
        frontend_mgr = None
        master_process = None
        master_stream = None
        try:
            media_server, _, image_url = _start_flexlb_media_server(
                _make_flexlb_smoke_png_bytes()
            )

            # cutlass.py creates the CuTe 4.8 Bazel overlay in TMPDIR; quack's
            # _is_extern_function() checks for '/site-packages/' so it treats
            # cutlass as an external library instead of hashing _LOC_TRANSFORMS.
            vit_tmp_dir = self.output_dir / "site-packages" / "vit_tmp"
            vit_tmp_dir.mkdir(parents=True, exist_ok=True)
            vit_env: Dict[str, str] = {
                "WORLD_SIZE": "1",
                "ROLE_TYPE": "VIT",
                "VIT_SEPARATION": "1",
                "USE_LOCAL_PREPROCESS": "1",
                "MM_CACHE_GPU_MAX_BYTES": "0",
                "MM_CACHE_CPU_MAX_BYTES": "0",
                "TMPDIR": str(vit_tmp_dir),
                "MODEL_SERVICE_CONFIG": route_json,
                "RTP_LLM_RESIDENT_STORE": "",
                "LOG_LEVEL": "INFO",
            }
            if extra_pythonpath:
                vit_env["PYTHONPATH"] = extra_pythonpath
            vit_mgr = MagaServerManager(
                env_args=vit_env,
                device_ids=[str(self.gpu_ids[0])],
                port=str(vit_port),
                role_name="v41_vit",
                smoke_args_str=(
                    "--act_type BF16 --tp_size 1 --world_size 1 --use_local 1 "
                    "--warm_up 0 --role_type VIT --vit_separation 1 "
                    "--use_local_preprocess 1"
                ),
            )
            if not vit_mgr.start_server(
                model_path=self.model_path, model_type="deepseek_v41", timeout=600
            ):
                raise RuntimeError("V4.1 temporary ViT failed to start")

            master_process, master_stream = SeparatedCaseRunner._start_master(
                group,
                master_port,
                scheduler_type="QUEUE",
                queue_timeout_ms=_FLEXLB_QUEUE_TIMEOUT_MS,
                log_dir=master_log_dir,
            )

            frontend_env: Dict[str, str] = {
                "WORLD_SIZE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "ROLE_TYPE": "FRONTEND",
                "VIT_SEPARATION": "2",
                "MODEL_SERVICE_CONFIG": route_json,
                "RTP_LLM_RESIDENT_STORE": "",
                "LOG_LEVEL": "INFO",
            }
            if extra_pythonpath:
                frontend_env["PYTHONPATH"] = extra_pythonpath
            frontend_mgr = MagaServerManager(
                env_args=frontend_env,
                device_ids=[],
                port=str(frontend_port),
                role_name="v41_frontend",
                smoke_args_str=(
                    "--role_type FRONTEND --use_local 1 --warm_up 0 --act_type BF16 "
                    "--max_seq_len 4096 --seq_size_per_block 256 --prefill_cp_size 2 "
                    "--prefill_cp_kv_cache_sharded 1 --cp_rotate_method PREFILL_CP "
                    "--vit_separation 2"
                ),
                health_check_path="/frontend_health",
            )
            if not frontend_mgr.start_server(
                model_path=self.model_path, model_type="deepseek_v41", timeout=600
            ):
                raise RuntimeError("V4.1 temporary frontend failed to start")

            for rank in range(self.prefill_cp_size):
                _wait_tcp_port_ready(
                    "127.0.0.1",
                    self.prefill_port + rank * MIN_WORKER_INFO_PORT_NUM + 1,
                    120.0,
                    f"prefill rank {rank} model rpc",
                )
                _wait_tcp_port_ready(
                    "127.0.0.1",
                    self.decode_port + rank * MIN_WORKER_INFO_PORT_NUM + 1,
                    120.0,
                    f"decode rank {rank} model rpc",
                )
            _wait_tcp_port_ready("127.0.0.1", vit_port + 1, 120.0, "vit model rpc")

            server_cfg = ServerConfig()
            server_cfg.start_port = frontend_port
            server_cfg.rank_id = 0
            dash_sc_grpc_addr = f"127.0.0.1:{server_cfg.dash_sc_grpc_server_port}"
            frontend_http_url = f"http://127.0.0.1:{frontend_port}"

            text_ids = list(self.tokenizer.encode("The capital of France is"))
            mm_ids = list(self.tokenizer.encode("Describe briefly: ")) + [
                v41_config.image_token_id
            ]
            mm_payload = {
                "input": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"image": image_url}],
                        }
                    ]
                }
            }

            with self.subTest("1_text_normal_no_ttl"):
                outcome, _, delta = self._run_flexlb_dash_sc_grpc(
                    dash_sc_grpc_addr=dash_sc_grpc_addr,
                    master_log_dir=master_log_dir,
                    case_name="text_normal",
                    input_ids=text_ids,
                    ds_headers={"x-dashscope-inner-qos-level": "50"},
                )
                if outcome["error_message"] is not None:
                    diag = self._flexlb_failure_diagnostics(
                        master_log_dir, frontend_mgr, vit_mgr
                    )
                    self.assertIsNone(
                        outcome["error_message"], f"{outcome} | {diag}"
                    )
                self.assertGreater(len(outcome["generated_ids"]), 0)
                self.assertEqual(1, len(delta), delta)
                self.assertFalse(_is_vit_round_record(delta[0]))
                self.assertTrue(delta[0]["success"])
                self.assertEqual(200, delta[0]["code"])

            with self.subTest("2_text_extreme_ttl_early_reject"):
                now_ms = int(time.time() * 1000)
                outcome, elapsed_s, delta = self._run_flexlb_dash_sc_grpc(
                    dash_sc_grpc_addr=dash_sc_grpc_addr,
                    master_log_dir=master_log_dir,
                    case_name="text_extreme_ttl",
                    input_ids=text_ids,
                    ds_headers={
                        "x-dashscope-inner-qos-level": "49",
                        "x-dashscope-inner-expected-max-ttl": "1",
                        "x-dashscope-inner-requestreadytime": str(now_ms - 5000),
                    },
                )
                self.assertLess(elapsed_s, 10.0)
                self.assertEqual(429, outcome["status_code"])
                self.assertEqual(
                    "Throttling.ServiceOverloaded", outcome["status_name"]
                )
                self.assertEqual([], outcome["generated_ids"])
                self.assertEqual(1, len(delta), delta)
                self.assertFalse(_is_vit_round_record(delta[0]))
                self.assertFalse(delta[0]["success"])
                self.assertEqual(8431, delta[0]["code"])
                self.assertEqual(
                    "RESOURCE_EXHAUSTED", delta[0]["admissionRejectReason"]
                )
                self.assertEqual(1, delta[0]["expectedMaxTtlMs"])

            with self.subTest("3_v41_multimodal_normal_two_round"):
                before_count = len(_read_flexlb_pv_records(master_log_dir))
                now_ms = int(time.time() * 1000)
                outcome, _, _ = self._run_flexlb_dash_sc_grpc(
                    dash_sc_grpc_addr=dash_sc_grpc_addr,
                    master_log_dir=master_log_dir,
                    case_name="mm_normal_2round",
                    input_ids=mm_ids,
                    payload=mm_payload,
                    ds_headers={
                        "x-dashscope-inner-qos-level": "50",
                        "x-dashscope-inner-expected-max-ttl": "60000",
                        "x-dashscope-inner-requestreadytime": str(now_ms),
                    },
                )
                if outcome["error_message"] is not None:
                    diag = self._flexlb_failure_diagnostics(
                        master_log_dir, frontend_mgr, vit_mgr
                    )
                    self.assertIsNone(
                        outcome["error_message"], f"{outcome} | {diag}"
                    )
                self.assertGreater(len(outcome["generated_ids"]), 0)
                if outcome["prompt_token_num"] is not None:
                    self.assertGreater(outcome["prompt_token_num"], len(mm_ids))
                delta = self._flexlb_pv_delta_after(master_log_dir, before_count, 2)
                self.assertEqual(2, len(delta), delta)
                self.assertEqual(delta[0]["requestId"], delta[1]["requestId"])
                self.assertTrue(_is_vit_round_record(delta[0]))
                self.assertTrue(delta[0]["success"])
                self.assertEqual(200, delta[0]["code"])
                self.assertFalse(_is_vit_round_record(delta[1]))
                self.assertTrue(delta[1]["success"])
                self.assertEqual(200, delta[1]["code"])
                self.assertEqual(60000, delta[1]["expectedMaxTtlMs"])
                roles_r2 = {
                    s.get("role")
                    for s in (delta[1].get("response") or {}).get("server_status", [])
                }
                self.assertTrue({"PREFILL", "DECODE"}.issubset(roles_r2), roles_r2)

            with self.subTest("4_v41_multimodal_extreme_ttl_early_stop_round1"):
                now_ms = int(time.time() * 1000)
                outcome, elapsed_s, delta = self._run_flexlb_dash_sc_grpc(
                    dash_sc_grpc_addr=dash_sc_grpc_addr,
                    master_log_dir=master_log_dir,
                    case_name="mm_extreme_ttl_round1",
                    input_ids=mm_ids,
                    payload=mm_payload,
                    ds_headers={
                        "x-dashscope-inner-qos-level": "50",
                        "x-dashscope-inner-expected-max-ttl": "1",
                        "x-dashscope-inner-requestreadytime": str(now_ms - 5000),
                    },
                )
                self.assertLess(elapsed_s, 10.0)
                self.assertEqual(429, outcome["status_code"])
                self.assertEqual(
                    "Throttling.ResourceExhausted", outcome["status_name"]
                )
                self.assertEqual([], outcome["generated_ids"])
                self.assertEqual(1, len(delta), delta)
                self.assertTrue(_is_vit_round_record(delta[0]))
                self.assertFalse(delta[0]["success"])
                self.assertEqual(8431, delta[0]["code"])
                self.assertEqual(
                    "RESOURCE_EXHAUSTED", delta[0]["admissionRejectReason"]
                )

            with self.subTest("5_v41_two_round_round1_pass_round2_early_stop"):
                before_count = len(_read_flexlb_pv_records(master_log_dir))
                req_id = int(time.time() * 1000)
                now_ms = int(time.time() * 1000)
                channel = grpc.insecure_channel(f"127.0.0.1:{master_grpc_port}")
                try:
                    stub = FlexlbServiceStub(channel)
                    r1_req = FlexlbScheduleRequestPB(
                        request_id=req_id,
                        vit_route_only=True,
                        seq_len=len(mm_ids),
                        generate_timeout=_FLEXLB_QUEUE_TIMEOUT_MS,
                        request_time_ms=now_ms,
                        expected_max_ttl_ms=60000,
                        request_ready_time_ms=now_ms,
                        model="engine_service",
                        priority=50,
                    )
                    r1_resp = stub.Schedule(r1_req, timeout=5.0)
                    self.assertTrue(r1_resp.success, r1_resp.error_message)
                    self.assertEqual(200, r1_resp.code)
                    self.assertEqual(1, len(r1_resp.server_status))
                    selected_vit = r1_resp.server_status[0]

                    r2_started = time.monotonic()
                    r2_req = FlexlbScheduleRequestPB(
                        request_id=req_id,
                        vit_route_only=False,
                        selected_vit=selected_vit,
                        seq_len=len(mm_ids) + 64,
                        generate_timeout=_FLEXLB_QUEUE_TIMEOUT_MS,
                        request_time_ms=now_ms,
                        expected_max_ttl_ms=1,
                        request_ready_time_ms=now_ms - 5000,
                        model="engine_service",
                        priority=50,
                    )
                    r2_resp = stub.Schedule(r2_req, timeout=5.0)
                    r2_elapsed = time.monotonic() - r2_started
                    self.assertLess(r2_elapsed, 5.0)
                    self.assertFalse(r2_resp.success)
                    self.assertEqual(8431, r2_resp.code)
                    self.assertEqual(
                        PROTO_RESOURCE_EXHAUSTED, r2_resp.admission_reject_reason
                    )
                finally:
                    channel.close()

                delta = self._flexlb_pv_delta_after(master_log_dir, before_count, 2)
                self.assertEqual(2, len(delta), delta)
                self.assertTrue(_is_vit_round_record(delta[0]))
                self.assertEqual(200, delta[0]["code"])
                self.assertFalse(_is_vit_round_record(delta[1]))
                self.assertEqual(8431, delta[1]["code"])
                self.assertEqual(
                    "RESOURCE_EXHAUSTED", delta[1]["admissionRejectReason"]
                )

            with self.subTest("6_openai_http_extreme_ttl_early_stop"):
                before_count = len(_read_flexlb_pv_records(master_log_dir))
                now_ms = int(time.time() * 1000)
                started_at = time.monotonic()
                resp = self.session.post(
                    f"{frontend_http_url}/v1/chat/completions",
                    headers={
                        "x-dashscope-inner-qos-level": "50",
                        "x-dashscope-inner-expected-max-ttl": "1",
                        "x-dashscope-inner-requestreadytime": str(now_ms - 5000),
                    },
                    json={
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                    },
                    timeout=15,
                )
                elapsed_s = time.monotonic() - started_at
                self.assertLess(elapsed_s, 10.0)
                self.assertGreaterEqual(resp.status_code, 400, resp.text)
                delta = self._flexlb_pv_delta_after(master_log_dir, before_count, 1)
                self.assertEqual(1, len(delta), delta)
                self.assertEqual(8431, delta[0]["code"])
                self.assertEqual(
                    "RESOURCE_EXHAUSTED", delta[0]["admissionRejectReason"]
                )
        finally:
            for mgr in (frontend_mgr, vit_mgr):
                if mgr is not None:
                    try:
                        mgr.stop_server()
                    except Exception:  # noqa: BLE001
                        logging.warning(
                            "Failed to stop temporary server cleanly", exc_info=True
                        )
            if master_process is not None:
                master_process.terminate()
                try:
                    master_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    master_process.kill()
                    master_process.wait(timeout=10)
            if master_stream is not None:
                master_stream.close()
            for lock in master_locks:
                lock.__exit__(None, None, None)
            if media_server is not None:
                media_server.shutdown()
                media_server.server_close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
