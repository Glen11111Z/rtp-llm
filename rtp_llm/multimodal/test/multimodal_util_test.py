import base64
import io
import logging
import os
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

import requests
from PIL import Image
from urllib3.exceptions import ReadTimeoutError

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MMPreprocessConfigPB
from rtp_llm.multimodal.mm_error_messages import MMErr, format_mm_rpc_error
from rtp_llm.multimodal.multimodal_util import (
    collect_download_timing,
    get_bytes_io_from_url,
    request_get,
    trans_config,
    url_data_cache_,
)


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code=200,
        headers=None,
        content=b"payload",
        url=None,
    ):
        self.status_code = status_code
        self.headers = headers or {}
        self._content = content
        self.url = url
        self.content_accessed = False
        self.closed = False

    @property
    def content(self):
        self.content_accessed = True
        return self._content

    def iter_content(self, chunk_size):
        self.content_accessed = True
        for offset in range(0, len(self._content), chunk_size):
            yield self._content[offset : offset + chunk_size]

    def close(self):
        self.closed = True


class TestMultiModalUtil(unittest.TestCase):
    def assert_mm_error(self, exception_type, message, callable_):
        with self.assertRaises(FtRuntimeException) as context:
            callable_()
        self.assertEqual(context.exception.exception_type, exception_type)
        self.assertEqual(context.exception.message, message)

    def test_format_mm_rpc_error(self):
        error = FtRuntimeException(ExceptionType.MM_WRONG_FORMAT_ERROR, "invalid image")
        self.assertEqual(
            format_mm_rpc_error(error), "[MM_WRONG_FORMAT_ERROR] invalid image"
        )

    def test_get_bytes(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp_file:
            temp_path = tmp_file.name

            image = Image.new("RGB", (200, 200), "white")
            image.save(temp_path, format="PNG")

            self.assertTrue(
                Image.open(get_bytes_io_from_url(temp_path)).size == image.size
            )

    def test_trans_config_preserves_fps_and_long_side_limit(self):
        config = trans_config(MMPreprocessConfigPB(fps=2, max_long_side_pixel=1008))

        self.assertEqual(config.fps, 2)
        self.assertEqual(config.max_long_side_pixel, 1008)

    def test_base64(self):
        buffer = io.BytesIO()

        image = Image.new("RGB", (200, 200), "white")
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        base64_str = "data:image/png;base64," + base64.b64encode(image_bytes).decode(
            "utf-8"
        )

        self.assertTrue(
            Image.open(get_bytes_io_from_url(base64_str)).size == image.size
        )

    def test_http_checks_content_length_before_body(self):
        response = _FakeResponse(headers={"Content-Length": str(2 * 1024)})
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(
                    "https://example.com/too-large", max_file_size_kb=1
                ),
            )
        self.assertFalse(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_checks_streamed_body_size(self):
        response = _FakeResponse(
            headers={"Content-Length": "1"},
            content=b"x" * (2 * 1024),
        )
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(
                    "https://example.com/incorrect-content-length",
                    max_file_size_kb=1,
                ),
            )
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_allows_missing_content_length(self):
        response = _FakeResponse()
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/no-content-length", max_file_size_kb=1
            )
        self.assertEqual(result.read(), b"payload")
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_checks_streamed_body_without_content_length(self):
        response = _FakeResponse(content=b"x" * (2 * 1024))
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                MMErr.FILE_TOO_LARGE,
                lambda: get_bytes_io_from_url(
                    "https://example.com/chunked-too-large", max_file_size_kb=1
                ),
            )
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_allows_invalid_content_length(self):
        response = _FakeResponse(
            headers={"Content-Length": "invalid"}, content=b"payload"
        )
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/invalid-content-length", max_file_size_kb=1
            )
        self.assertEqual(result.read(), b"payload")
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_non_positive_limit_disables_size_check(self):
        response = _FakeResponse(content=b"x" * (2 * 1024))
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/no-size-limit", max_file_size_kb=0
            )
        self.assertEqual(result.read(), b"x" * (2 * 1024))
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_success(self):
        response = _FakeResponse(headers={"Content-Length": "7"}, content=b"payload")
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            result = get_bytes_io_from_url(
                "https://example.com/success", max_file_size_kb=1
            )
        self.assertEqual(result.read(), b"payload")
        self.assertTrue(response.content_accessed)
        self.assertTrue(response.closed)

    def test_http_cache_returns_independent_streams(self):
        response = _FakeResponse(content=b"payload")
        url = "https://example.com/cache-isolation"
        with patch(
            "rtp_llm.multimodal.multimodal_util.REQUEST_GET", return_value=response
        ), patch(
            "rtp_llm.multimodal.multimodal_util.record_http_response"
        ) as record_response, patch(
            "rtp_llm.multimodal.multimodal_util.record_http_payload"
        ) as record_payload:
            first = get_bytes_io_from_url(url, max_file_size_kb=1)
        first.read(1)
        second = get_bytes_io_from_url(url, max_file_size_kb=1)

        self.assertIsNot(first, second)
        self.assertEqual(second.read(), b"payload")
        self.assertEqual(first.tell(), 1)
        self.assertTrue(response.closed)
        record_response.assert_called_once_with(response)
        record_payload.assert_called_once_with(len(b"payload"), response)

    def test_http_records_failed_response_without_payload(self):
        response = _FakeResponse(status_code=503)
        with patch(
            "rtp_llm.multimodal.multimodal_util.REQUEST_GET", return_value=response
        ), patch(
            "rtp_llm.multimodal.multimodal_util.record_http_response"
        ) as record_response, patch(
            "rtp_llm.multimodal.multimodal_util.record_http_payload"
        ) as record_payload:
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                MMErr.DL_FAILED,
                lambda: get_bytes_io_from_url("https://example.com/unavailable"),
            )
        record_response.assert_called_once_with(response)
        record_payload.assert_not_called()
        self.assertFalse(response.content_accessed)
        self.assertTrue(response.closed)

    def test_media_download_metrics_buckets_response_fields(self):
        from rtp_llm.utils import media_download_metrics as metrics

        response_metric = Mock()
        payload_metric = Mock()
        fake_metrics = {
            metrics._HTTP_RESPONSES: response_metric,
            metrics._PAYLOAD_BYTES: payload_metric,
        }
        with patch.object(
            metrics, "_KNOWN_HOSTS", frozenset({"img.alicdn.com"})
        ), patch.object(metrics, "_get_metrics", return_value=fake_metrics):
            metrics.record_http_response(
                _FakeResponse(status_code=503, url="https://img.alicdn.com/item.jpg")
            )
            metrics.record_http_response(requests.Response())
            metrics.record_http_payload(
                64, _FakeResponse(url="https://example.com/item.jpg")
            )

        self.assertEqual(
            response_metric.report.call_args_list,
            [
                unittest.mock.call(
                    1, {"storage_domain": "img.alicdn.com", "status": "503"}
                ),
                unittest.mock.call(
                    1, {"storage_domain": "unknown", "status": "unknown"}
                ),
            ],
        )
        payload_metric.report.assert_called_once_with(
            64, {"storage_domain": "other", "transport": "http"}
        )

    def test_media_download_metrics_resolves_cluster_from_env(self):
        from rtp_llm.utils import media_download_metrics as metrics

        registered = {}

        class _FakeMonitor:
            def __init__(self, default_tags):
                self.default_tags = dict(default_tags)

            def register_acc_metric(self, name, tags):
                registered[name] = dict(tags)
                return Mock()

        with patch.dict(
            os.environ, {"SHENNONG_TAG_CLUSTER": "ASI_ZJK_HHPAI_NA61_03"}, clear=True
        ):
            recorder = metrics.MediaDownloadMetrics(
                monitor_factory=lambda: _FakeMonitor({})
            )
            recorder.get_metrics()

        self.assertEqual(
            registered[metrics._HTTP_RESPONSES]["cluster"], "ASI_ZJK_HHPAI_NA61_03"
        )
        self.assertEqual(
            registered[metrics._PAYLOAD_BYTES]["cluster"], "ASI_ZJK_HHPAI_NA61_03"
        )

        registered.clear()
        with patch.dict(
            os.environ, {"SHENNONG_TAG_CLUSTER": "ASI_ZJK_HHPAI_NA61_03"}, clear=True
        ):
            recorder = metrics.MediaDownloadMetrics(
                monitor_factory=lambda: _FakeMonitor({"cluster": "explicit_cluster"})
            )
            recorder.get_metrics()
        self.assertEqual(
            registered[metrics._HTTP_RESPONSES]["cluster"], "explicit_cluster"
        )

    def test_use_worker_media_metrics_preserves_global_before_report(self):
        from rtp_llm.aios.kmonitor.python_client.kmonitor import (
            kmonitor as kmonitor_mod,
        )
        from rtp_llm.aios.kmonitor.python_client.kmonitor import (
            report_worker as worker_mod,
        )
        from rtp_llm.utils import media_download_metrics as metrics

        sentinel = lambda: {"is_serving": "true"}  # noqa: E731
        orig_before_report = worker_mod.report_worker.before_report
        worker_mod.report_worker.before_report = sentinel
        created_workers = []

        class _FakeWorker:
            def __init__(self, *, lifecycle_name="python-kmonitor"):
                self.lifecycle_name = lifecycle_name
                self.init_tags = {}
                self.before_report = None
                self.metrics = {}
                created_workers.append(self)

            def register_metric(self, metric):
                self.metrics[metric.name] = metric

        try:
            with patch.object(worker_mod, "ReportWorker", _FakeWorker):
                recorder = metrics.MediaDownloadMetrics()
                recorder.use_isolated_worker()
                recorder.use_isolated_worker()
                metric_map = recorder.get_metrics()
            self.assertIs(worker_mod.report_worker.before_report, sentinel)
            self.assertEqual(len(created_workers), 1)
            self.assertEqual(
                created_workers[0].lifecycle_name, "python-kmonitor-media-worker"
            )
            self.assertIn(metrics._HTTP_RESPONSES, metric_map)
            self.assertIn(metrics._PAYLOAD_BYTES, metric_map)
            self.assertIsNot(created_workers[0], kmonitor_mod.report_worker)
        finally:
            worker_mod.report_worker.before_report = orig_before_report

    def test_oss_util_removeprefix_closing_and_bounded_reads(self):
        captured = {}

        class _FakeResp:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        class _FakeOssObject:
            def __init__(self, chunks, content_length=None, fail_on_read=False):
                self._chunks = iter(chunks)
                self.content_length = content_length
                self._fail_on_read = fail_on_read
                self.resp = _FakeResp()
                self.read_calls = 0

            def read(self, amt=None):
                self.read_calls += 1
                if self._fail_on_read:
                    raise RuntimeError("broken OSS stream")
                return next(self._chunks, b"")

        fake_oss2 = types.ModuleType("oss2")
        fake_creds = types.ModuleType("oss2.credentials")
        fake_creds.EnvironmentVariableCredentialsProvider = Mock()
        fake_oss2.ProviderAuth = Mock(return_value="auth")

        def _make_bucket(auth, endpoint, bucket_name, connect_timeout=100):
            captured["endpoint"] = endpoint
            captured["bucket_name"] = bucket_name
            captured["connect_timeout"] = connect_timeout
            bucket = Mock()

            def _get_object(key):
                captured["object_key"] = key
                return captured["next_obj"]

            bucket.get_object.side_effect = _get_object
            return bucket

        fake_oss2.Bucket = _make_bucket

        with patch.dict(
            sys.modules, {"oss2": fake_oss2, "oss2.credentials": fake_creds}
        ):
            sys.modules.pop("rtp_llm.utils.oss_util", None)
            from rtp_llm.utils import oss_util

            with patch.object(oss_util, "record_oss_payload") as record_oss:
                # 1) Normal read preserves nested "oss://" in object key and closes resp.
                ok_obj = _FakeOssObject([b"abc", b"def", b""], content_length=6)
                captured["next_obj"] = ok_obj
                result = oss_util.get_bytes_io_from_oss_path(
                    "oss://my-bucket/dir/oss://nested.png",
                    "oss-cn-shanghai-internal.aliyuncs.com",
                    max_bytes=16,
                    connect_timeout=12.5,
                )
                self.assertEqual(result.read(), b"abcdef")
                self.assertEqual(captured["bucket_name"], "my-bucket")
                self.assertEqual(captured["object_key"], "dir/oss://nested.png")
                self.assertEqual(captured["connect_timeout"], 12.5)
                self.assertTrue(ok_obj.resp.closed)
                record_oss.assert_called_once_with(6)

                # 2) Oversized content_length aborts before reading body and closes resp.
                record_oss.reset_mock()
                too_big_header = _FakeOssObject([b"data"], content_length=100)
                captured["next_obj"] = too_big_header
                with self.assertRaises(oss_util.OssObjectTooLargeError):
                    oss_util.get_bytes_io_from_oss_path(
                        "oss://my-bucket/huge.bin", "ep", max_bytes=16
                    )
                self.assertEqual(too_big_header.read_calls, 0)
                self.assertTrue(too_big_header.resp.closed)
                record_oss.assert_not_called()

                # 3) Stream exceeding max_bytes without content_length aborts & closes resp.
                too_big_stream = _FakeOssObject([b"x" * 10, b"y" * 10], content_length=None)
                captured["next_obj"] = too_big_stream
                with self.assertRaises(oss_util.OssObjectTooLargeError):
                    oss_util.get_bytes_io_from_oss_path(
                        "oss://my-bucket/stream.bin", "ep", max_bytes=16
                    )
                self.assertTrue(too_big_stream.resp.closed)
                record_oss.assert_not_called()

                # 4) Read error still closes resp and skips metric report.
                err_obj = _FakeOssObject([], fail_on_read=True)
                captured["next_obj"] = err_obj
                with self.assertRaises(RuntimeError):
                    oss_util.get_bytes_io_from_oss_path(
                        "oss://my-bucket/err.bin", "ep", max_bytes=16
                    )
                self.assertTrue(err_obj.resp.closed)
                record_oss.assert_not_called()

                # 5) get_bytes_io_from_url maps OssObjectTooLargeError -> FILE_TOO_LARGE
                #    and forwards deadline-derived timeout.
                url_too_big = _FakeOssObject([b"z" * 2048], content_length=2048)
                captured["next_obj"] = url_too_big
                self.assert_mm_error(
                    ExceptionType.MM_WRONG_FORMAT_ERROR,
                    MMErr.FILE_TOO_LARGE,
                    lambda: get_bytes_io_from_url(
                        "oss://my-bucket/too-large-url.bin",
                        max_file_size_kb=1,
                        deadline=time.monotonic() + 5.0,
                    ),
                )
                self.assertTrue(url_too_big.resp.closed)
                self.assertLessEqual(captured["connect_timeout"], 5.0)

    def test_request_get_preserves_explicit_timeout_and_passes_default(self):
        response = _FakeResponse()
        request_impl = Mock(return_value=response)
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            request_get("https://example.com/default-timeout", {})
        self.assertEqual(request_impl.call_args.kwargs["timeout"], 10)

        retry_impl = Mock(
            side_effect=[requests.exceptions.ConnectTimeout(), response]
        )
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", retry_impl):
            request_get(
                "https://example.com/scalar-timeout",
                {},
                timeout=3,
                deadline=time.monotonic() + 30,
            )
        self.assertEqual(
            [call.kwargs["timeout"] for call in retry_impl.call_args_list], [3.0, 3.0]
        )

        tuple_impl = Mock(return_value=response)
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", tuple_impl):
            request_get(
                "https://example.com/tuple-timeout",
                {},
                timeout=(3, 20),
                deadline=time.monotonic() + 30,
            )
        self.assertEqual(tuple_impl.call_args.kwargs["timeout"], (3, 20))

        clamped_impl = Mock(return_value=response)
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", clamped_impl):
            request_get(
                "https://example.com/clamped-tuple",
                {},
                timeout=(3, 20),
                deadline=time.monotonic() + 5,
            )
        conn_t, read_t = clamped_impl.call_args.kwargs["timeout"]
        self.assertEqual(conn_t, 3)
        self.assertGreater(read_t, 0)
        self.assertLessEqual(read_t, 5.0)

    def test_request_get_retries_connect_timeout_twice(self):
        response = _FakeResponse()
        request_impl = Mock(
            side_effect=[
                requests.exceptions.ConnectTimeout(),
                requests.exceptions.ConnectTimeout(),
                response,
            ]
        )
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            self.assertIs(request_get("https://example.com/image", {}), response)

        self.assertEqual(request_impl.call_count, 3)

    def test_request_get_stops_after_two_connect_timeout_retries(self):
        request_impl = Mock(side_effect=requests.exceptions.ConnectTimeout())
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            with self.assertRaises(requests.exceptions.ConnectTimeout):
                request_get("https://example.com/image", {})

        self.assertEqual(request_impl.call_count, 3)

    def test_request_get_does_not_retry_read_timeout(self):
        request_impl = Mock(side_effect=requests.exceptions.ReadTimeout())
        with patch("rtp_llm.multimodal.multimodal_util.REQUEST_GET", request_impl):
            with self.assertRaises(requests.exceptions.ReadTimeout):
                request_get("https://example.com/image", {})

        self.assertEqual(request_impl.call_count, 1)

    def test_http_timeout(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.Timeout,
        ):
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                MMErr.DL_TIMEOUT,
                lambda: get_bytes_io_from_url("https://example.com/timeout"),
            )

    def test_http_stream_read_timeout(self):
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Length"] = "7"
        response.raw = Mock()
        response.raw.stream.side_effect = ReadTimeoutError(
            None, "https://example.com/stream-timeout", "Read timed out."
        )

        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ) as request_impl:
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                MMErr.DL_TIMEOUT,
                lambda: get_bytes_io_from_url("https://example.com/stream-timeout"),
            )

        request_impl.assert_called_once()
        response.raw.close.assert_called_once()

    def test_http_invalid_url(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.exceptions.InvalidURL,
        ):
            self.assert_mm_error(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                MMErr.URL_INVALID,
                lambda: get_bytes_io_from_url("https://example.com/invalid-url"),
            )

    def test_http_connection_error(self):
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get",
            side_effect=requests.ConnectionError,
        ):
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                MMErr.DL_FAILED,
                lambda: get_bytes_io_from_url("https://example.com/image"),
            )

    def test_http_failure_status(self):
        response = _FakeResponse(status_code=404)
        with patch(
            "rtp_llm.multimodal.multimodal_util.request_get", return_value=response
        ):
            self.assert_mm_error(
                ExceptionType.MM_DOWNLOAD_FAILED,
                MMErr.DL_FAILED,
                lambda: get_bytes_io_from_url("https://example.com/not-found"),
            )
        self.assertFalse(response.content_accessed)
        self.assertTrue(response.closed)

    def test_download_timing_excludes_cache_hits(self):
        """The preprocess timing context records misses and leaves hits at zero."""

        def slow_download(*args):
            time.sleep(0.01)
            return io.BytesIO(b"payload")

        with patch.object(
            url_data_cache_, "check_cache", return_value=None
        ), patch.object(url_data_cache_, "insert_cache"), patch(
            "rtp_llm.multimodal.multimodal_util._download_http_content",
            side_effect=slow_download,
        ):
            with collect_download_timing() as timing:
                get_bytes_io_from_url("https://example.com/timing")
        self.assertGreaterEqual(timing.elapsed_ms, 5.0)

        with patch.object(
            url_data_cache_, "check_cache", return_value=io.BytesIO(b"payload")
        ):
            with collect_download_timing() as cache_timing:
                get_bytes_io_from_url("https://example.com/cached")
        self.assertEqual(cache_timing.elapsed_ms, 0.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
