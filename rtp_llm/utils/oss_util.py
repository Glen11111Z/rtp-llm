import contextlib
from io import BytesIO
from typing import Optional

import oss2
from oss2.credentials import EnvironmentVariableCredentialsProvider

from rtp_llm.utils.media_download_metrics import record_oss_payload

_CHUNK_SIZE_BYTES = 1024 * 1024
DEFAULT_MAX_OSS_OBJECT_BYTES = 100 * 1024 * 1024
HARD_MAX_OSS_OBJECT_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_OSS_CONNECT_TIMEOUT_S = 100


class OssObjectTooLargeError(ValueError):
    """Raised when an OSS object exceeds the configured byte read limit."""


def _resolve_oss_max_bytes(max_bytes: Optional[int]) -> int:
    if max_bytes is None or max_bytes <= 0:
        return HARD_MAX_OSS_OBJECT_BYTES
    return max_bytes


def get_bytes_io_from_oss_path(
    url: str,
    oss_endpoint: str,
    max_bytes: Optional[int] = DEFAULT_MAX_OSS_OBJECT_BYTES,
    *,
    connect_timeout: Optional[float] = None,
) -> BytesIO:
    """Get BytesIO from OSS path with stream closing and bounded memory reads.

    Args:
        url: OSS URL path (e.g., "oss://bucket-name/path/to/file")
        oss_endpoint: OSS endpoint.
        max_bytes: Maximum allowed payload size in bytes. Non-positive or None
            values fall back to HARD_MAX_OSS_OBJECT_BYTES to prevent OOM.
        connect_timeout: Optional OSS client connect timeout in seconds.
    """
    if not url.startswith("oss://"):
        raise ValueError(f"oss path format expect start with oss://, actual: {url}")
    oss_path = url.removeprefix("oss://")
    bucket_name, sep, path = oss_path.partition("/")
    if not sep or not bucket_name or not path:
        raise ValueError(f"oss path format expect oss://<bucket>/<key>, actual: {url}")
    limit_bytes = _resolve_oss_max_bytes(max_bytes)
    effective_timeout = (
        DEFAULT_OSS_CONNECT_TIMEOUT_S
        if connect_timeout is None
        else max(0.001, connect_timeout)
    )
    # Prefer a scoped RAM user over an Alibaba Cloud account AccessKey pair.
    auth = oss2.ProviderAuth(EnvironmentVariableCredentialsProvider())
    bucket = oss2.Bucket(
        auth, oss_endpoint, bucket_name, connect_timeout=effective_timeout
    )
    oss_obj = bucket.get_object(path)
    content = BytesIO()
    downloaded_bytes = 0
    with contextlib.closing(oss_obj.resp):
        if oss_obj.content_length is not None and oss_obj.content_length > limit_bytes:
            raise OssObjectTooLargeError(
                f"OSS object size {oss_obj.content_length} exceeds limit {limit_bytes}"
            )
        while True:
            chunk = oss_obj.read(_CHUNK_SIZE_BYTES)
            if not chunk:
                break
            downloaded_bytes += len(chunk)
            if downloaded_bytes > limit_bytes:
                raise OssObjectTooLargeError(
                    f"OSS object stream exceeds limit {limit_bytes}"
                )
            content.write(chunk)
    content.seek(0)
    record_oss_payload(downloaded_bytes)
    return content
