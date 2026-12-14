"""Remote media download observations reported as requests/s and bytes/s.

Set RTP_LLM_MEDIA_METRICS_HOSTS to at most 16 comma-separated host names
to split those final HTTP response hosts into individual series.
"""

import logging
import operator
import os
from threading import Lock
from typing import Any, Callable, Dict, Mapping, Optional, Protocol
from urllib.parse import urlsplit


class HttpResponse(Protocol):
    status_code: Optional[int]
    url: Optional[str]


_HTTP_RESPONSES = "py_rtp_media_download_http_response_qps"
_PAYLOAD_BYTES = "py_rtp_media_download_payload_bytes_per_second"
_KNOWN_HOSTS = frozenset(
    host.strip().lower().rstrip(".")
    for host in os.getenv("RTP_LLM_MEDIA_METRICS_HOSTS", "").split(",")[:16]
)

_logger = logging.getLogger(__name__)


def _resolve_cluster_tag(default_tags: Mapping[str, str]) -> str:
    from rtp_llm.aios.kmonitor.python_client.kmonitor.utils.hippo_helper import (
        HippoHelper,
    )

    for key in ("cluster", "hippo_cluster"):
        raw = default_tags.get(key)
        value = raw.strip() if raw else ""
        if value and value.lower() != "unknown":
            return value
    cluster = HippoHelper.get_cluster()
    return cluster if cluster else "unknown"


def _create_default_monitor() -> Any:
    from rtp_llm.aios.kmonitor.python_client.kmonitor.kmonitor import KMonitor

    return KMonitor()


def _create_isolated_worker_monitor() -> Any:
    from rtp_llm.aios.kmonitor.python_client.kmonitor.kmonitor import KMonitor
    from rtp_llm.aios.kmonitor.python_client.kmonitor.report_worker import ReportWorker

    # Spawned preprocessing workers import the service reporter but never enter
    # its serving state. Inject a dedicated ReportWorker instead of mutating
    # the process-global report_worker singleton.
    worker = ReportWorker(lifecycle_name="python-kmonitor-media-worker")
    return KMonitor(worker=worker)


class MediaDownloadMetrics:
    """Thread-safe media download metric recorder with injectable KMonitor."""

    def __init__(self, monitor_factory: Optional[Callable[[], Any]] = None) -> None:
        self._lock = Lock()
        self._monitor_factory = monitor_factory or _create_default_monitor
        self._metrics: Optional[Dict[str, Any]] = None
        self._isolated_worker_enabled = False

    def use_isolated_worker(self) -> None:
        """Bind this recorder to an isolated ReportWorker (idempotent)."""
        with self._lock:
            if self._isolated_worker_enabled:
                return
            self._isolated_worker_enabled = True
            self._monitor_factory = _create_isolated_worker_monitor
            self._metrics = None

    def _initialize_metrics(self) -> Dict[str, Any]:
        monitor = self._monitor_factory()
        cluster = _resolve_cluster_tag(monitor.default_tags)
        base_tags = {"cluster": cluster}
        return {
            _HTTP_RESPONSES: monitor.register_acc_metric(
                _HTTP_RESPONSES,
                {**base_tags, "status": "unknown", "storage_domain": "unknown"},
            ),
            _PAYLOAD_BYTES: monitor.register_acc_metric(
                _PAYLOAD_BYTES,
                {**base_tags, "transport": "unknown", "storage_domain": "unknown"},
            ),
        }

    def get_metrics(self) -> Dict[str, Any]:
        if self._metrics is not None:
            return self._metrics
        with self._lock:
            if self._metrics is None:
                try:
                    self._metrics = self._initialize_metrics()
                except Exception:
                    _logger.warning(
                        "Could not initialize media download metrics", exc_info=True
                    )
                    self._metrics = {}
            return self._metrics


_default_metrics = MediaDownloadMetrics()


def use_worker_media_metrics() -> None:
    """Enable an isolated reporter in a spawned preprocessing worker."""
    _default_metrics.use_isolated_worker()


def _get_metrics() -> Dict[str, Any]:
    return _default_metrics.get_metrics()


def _record(name, domain, label, value) -> None:
    metric = _get_metrics().get(name)
    if metric is not None:
        label_name = "status" if name == _HTTP_RESPONSES else "transport"
        try:
            metric.report(value, {"storage_domain": domain, label_name: label})
        except Exception:
            # Monitoring must not change the result of a download.
            _logger.debug("Could not record media download metrics", exc_info=True)


def _storage_domain(url: Optional[str]) -> str:
    if not url:
        return "unknown"
    try:
        host = (urlsplit(url).hostname or "").rstrip(".")
    except (TypeError, ValueError):
        return "unknown"
    if not host:
        return "unknown"
    return host if host in _KNOWN_HOSTS else "other"


def _status_bucket(status_code: Optional[int]) -> str:
    if status_code is None:
        return "unknown"
    try:
        code = operator.index(status_code)
    except TypeError:
        return "unknown"
    if 100 <= code <= 599:
        return "503" if code == 503 else f"{code // 100}xx"
    return "unknown"


def record_http_response(response: HttpResponse) -> None:
    """Count one final HTTP GET response, including unsuccessful statuses."""
    _record(
        _HTTP_RESPONSES,
        _storage_domain(response.url),
        _status_bucket(response.status_code),
        1,
    )


def record_http_payload(size: int, response: HttpResponse) -> None:
    """Count bytes already consumed from a successful HTTP body."""
    _record(_PAYLOAD_BYTES, _storage_domain(response.url), "http", size)


def record_oss_payload(size: int) -> None:
    """Count bytes already consumed by the OSS SDK."""
    _record(_PAYLOAD_BYTES, "unknown", "oss", size)
