import enum
import json
import logging
import os
import struct
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import rtp_llm.utils.meta_pickler as meta_pickler
import torch
from rtp_llm.utils.time_util import Timer
from safetensors import safe_open

# ROCm DMA pinning COWs MAP_PRIVATE pages; copying out keeps them file-backed.
ROCM_COPY_OUT = torch.version.hip is not None

# Scratch-mode loads mmap every shard and fault the checkpoint into page
# cache, which stays charged to the pod/job memcg until reclaim; under
# shared-worker memory pressure that OOM-kills ranks mid-load (v4_pro smoke
# case, ~865GB checkpoint, 2026-10). Shed clean file pages once a shard has
# supplied this many bytes of reads. POSIX_FADV_DONTNEED is advisory and only
# evicts clean pages, so a co-located rank that still needs a page simply
# re-faults it from backing store; correctness is unaffected. The switches
# are configured through LoadConfig (--loader_drop_page_cache /
# --loader_drop_page_cache_threshold_mb, env_name wire: LOADER_DROP_PAGE_CACHE*)
# and published here by configure_loader_page_cache() at setup_args time;
# the env read below is the direct-import fallback for paths that never parse
# server args.
_FADVISE_AVAILABLE = (
    getattr(os, "posix_fadvise", None) is not None
    and getattr(os, "POSIX_FADV_DONTNEED", None) is not None
)


def _default_drop_page_cache() -> bool:
    return os.environ.get("LOADER_DROP_PAGE_CACHE", "1") == "1" and _FADVISE_AVAILABLE


def _default_drop_page_cache_threshold() -> int:
    try:
        value = int(os.environ.get("LOADER_DROP_PAGE_CACHE_THRESHOLD_MB", "2048"))
        return max(0, value) * 1024 * 1024
    except ValueError:
        return 2048 * 1024 * 1024


_DROP_PAGE_CACHE: bool = _default_drop_page_cache()
_DROP_PAGE_CACHE_THRESHOLD: int = _default_drop_page_cache_threshold()


def configure_loader_page_cache(enabled: bool, threshold_mb: int) -> None:
    """Publish parsed loader switches (setup_args-time; env write-back keeps
    child processes consistent, mirroring rtp_llm.utils.warmup.configure_warmup)."""
    global _DROP_PAGE_CACHE, _DROP_PAGE_CACHE_THRESHOLD
    _DROP_PAGE_CACHE = bool(enabled) and _FADVISE_AVAILABLE
    _DROP_PAGE_CACHE_THRESHOLD = max(0, int(threshold_mb)) * 1024 * 1024
    os.environ["LOADER_DROP_PAGE_CACHE"] = "1" if bool(enabled) else "0"
    os.environ["LOADER_DROP_PAGE_CACHE_THRESHOLD_MB"] = str(max(0, int(threshold_mb)))


class CkptMetaCache:
    """Process-wide checkpoint metadata cache keyed by file path.

    Caches the parsed header metadata (and other small path-scoped parses
    such as index.json) so repeated ``CkptDatabase(path)`` constructions on
    the same directory skip re-opening every shard: target + eplb + draft
    loaders each used to cold-scan all shards of a shared checkpoint dir
    (4 full scans measured on the dspark smoke, ~91s per role).

    Interface contract:
      * ``get``/``put``/``get_or_load`` take the internal lock; callers
        never lock manually.
      * entries are validated against ``(st_mtime_ns, st_size)`` on every
        ``get``; a rewritten file re-parses on the next miss.
      * values are treated as immutable shared objects (read-only by
        convention). ``CkptDatabase.cleanup_database`` rebinds
        ``CkptFileInfo.metadata = None`` per instance, which never touches
        the cached dict, so a cleaned target database does not poison a
        draft database built afterwards.
      * ``get_or_load`` does NOT hold the lock while calling ``loader``
        (NAS header parses take seconds). Concurrent misses may duplicate
        the parse and both store the same result; benign.

    Values must not be ``None``; ``put`` silently skips ``None`` so a
    miss stays a miss instead of caching a poisoned entry.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, Tuple[int, int, Any]] = {}
        self._hits = 0
        self._misses = 0

    def get(self, path: str) -> Optional[Any]:
        """Return the cached value when the entry exists and (mtime, size)
        still matches; ``None`` on miss, path failure, or stat change."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = os.path.abspath(path)
        with self._lock:
            entry = self._entries.get(key)
            if (
                entry is not None
                and entry[0] == st.st_mtime_ns
                and entry[1] == st.st_size
            ):
                self._hits += 1
                return entry[2]
        return None

    def put(self, path: str, value: Any, st: Optional[os.stat_result] = None) -> None:
        """Cache ``value`` under ``st`` (defaults to the current stat of
        ``path``). Unstatable paths and ``None`` values are skipped silently.

        Passing the stat captured BEFORE the value was parsed makes the entry
        store the pre-parse identity: a rewrite landing inside the parse
        window then fails the next ``get`` validation and re-parses, instead
        of pinning old content under the new file's stat forever.
        """
        if value is None:
            return
        if st is None:
            try:
                st = os.stat(path)
            except OSError:
                return
        key = os.path.abspath(path)
        with self._lock:
            self._entries[key] = (st.st_mtime_ns, st.st_size, value)
            self._misses += 1

    def get_or_load(self, path: str, loader: Callable[[str], Any]) -> Any:
        """Cache-first load: return the hit, else parse via ``loader(path)``,
        store, and return. The lock is released while ``loader`` runs.

        The entry is keyed by the stat taken BEFORE the parse: a file
        rewritten during the parse window is recorded under its old stat, so
        the next ``get`` fails validation and re-parses — stale content can
        never stick to the new file's identity.
        """
        value = self.get(path)
        if value is not None:
            return value
        try:
            st = os.stat(path)
        except OSError:
            st = None
        value = loader(path)
        self.put(path, value, st)
        return value

    def stats(self) -> Tuple[int, int]:
        """Return ``(hits, misses)`` for observability logs."""
        with self._lock:
            return (self._hits, self._misses)

    def clear(self) -> None:
        """Drop all entries and reset counters (test isolation)."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0


# Per-file header metadata cache shared by every CkptFileInfo construction.
_FILE_META_CACHE = CkptMetaCache()


def _parse_file_meta(file: str) -> Dict[str, Any]:
    """Uncached header parse for one checkpoint file.

    https://huggingface.co/docs/safetensors/metadata_parsing
    """
    if file.endswith(".safetensors"):
        meta = {}
        with safe_open(file, framework="pt") as f_:
            with open(file, "rb") as f:
                length_of_header = struct.unpack("<Q", f.read(8))[0]
                header = f.read(length_of_header)
                metadata = json.loads(header)
            for key in f_.keys():
                meta[key] = metadata[key]["data_offsets"][0]
        return meta
    return torch.load(file, pickle_module=meta_pickler)


class CkptFileReader:
    """Polymorphic checkpoint file reader interface used by CkptFileInfo."""

    get_handle = lambda self: None
    set_handle = lambda self, h: None
    close = lambda self, fn: None


class LocalSafetensorsReader(CkptFileReader):
    """Direct local safetensors reader with mmap handle reuse and page-cache shedding."""

    def parse_meta(self, fn):
        return _parse_file_meta(fn)

    get_handle = lambda self: self._handle

    def __init__(self, owner):
        self._owner, self._handle = owner, None

    def set_handle(self, handle):
        self._handle = handle

    def get_safetensor_handle(self, fn):
        if self._handle is None:
            self._handle = safe_open(fn, framework="pt")
        return self._handle

    def get_tensor_type(self, fn, name):
        with safe_open(fn, framework="pt") as f:
            if name not in f.keys():
                raise KeyError(f"Tensor '{name}' not found in the file")
            return f.get_tensor(name).dtype

    def get_tensor_shape(self, fn, name):
        return torch.Size(self.get_safetensor_handle(fn).get_slice(name).get_shape())

    def _finish(self, t, dt):
        self._owner._note_bytes_read(t.numel() * t.element_size())
        return t.to(dt, copy=ROCM_COPY_OUT)

    def load_tensor_slice(self, fn, name, sl, dt):
        return self._finish(self.get_safetensor_handle(fn).get_slice(name)[sl], dt)

    def load_tensor(self, fn, name, dt, metadata):
        del metadata
        return self._finish(self.get_safetensor_handle(fn).get_tensor(name), dt)

    def load_tensors(self, fn, device="cuda", direct_io=True):
        try:
            from fast_safetensors import load_safetensors_to_device as _fst

            logging.info("use fast_safetensors to %s direct_io:%s", device, direct_io)
            return _fst(
                fn,
                max_buf_size=2 << 30,
                direct_io=direct_io,
                use_shm=True,
                device=device,
            )
        except (ModuleNotFoundError, RuntimeError) as e:
            logging.info("use safetensors to %s (fast load skipped: %s)", device, e)
            from safetensors.torch import load_file

            return load_file(fn, device=device)

    def close(self, fn):
        del fn
        if self._handle is not None:
            self._handle.__exit__(None, None, None)
            self._handle = None
            if _DROP_PAGE_CACHE and not self._owner._fadvise_broken:
                self._owner._unadvised_read_bytes = 0
                self._owner._drop_page_cache()


class CachedSafetensorsReader(LocalSafetensorsReader):
    """Host-RAM cache safetensors reader with transparent local fail-open."""

    def __init__(self, owner, shard_reader, owns_shard_reader=False):
        super().__init__(owner)
        self._shard_reader, self._owns_shard_reader = shard_reader, owns_shard_reader

    def __del__(self):
        if self._owns_shard_reader:
            try:
                self._shard_reader.close_all()
            except Exception:
                pass

    def parse_meta(self, fn):
        h = self._shard_reader.get_header(fn)
        if h is None:
            return super().parse_meta(fn)
        return {
            k: int(v["data_offsets"][0]) for k, v in h.items() if k != "__metadata__"
        }

    def get_tensor_type(self, fn, name):
        h = self._shard_reader.get_header(fn)
        if h is not None and name in h:
            from rtp_llm.resident_weights import ckpt_reader

            return ckpt_reader._resolve_st_dtype(h[name]["dtype"])
        return super().get_tensor_type(fn, name)

    def get_tensor_shape(self, fn, name):
        h = self._shard_reader.get_header(fn)
        if h is not None and name in h:
            return torch.Size(h[name]["shape"])
        return super().get_tensor_shape(fn, name)

    def load_tensor_slice(self, fn, name, sl, dt):
        out = self._shard_reader.load_tensor(fn, name, dt, ROCM_COPY_OUT, sl)
        return super().load_tensor_slice(fn, name, sl, dt) if out is None else out

    def load_tensor(self, fn, name, dt, metadata):
        out = self._shard_reader.load_tensor(fn, name, dt, ROCM_COPY_OUT)
        return super().load_tensor(fn, name, dt, metadata) if out is None else out

    def load_tensors(self, fn, device="cuda", direct_io=True):
        out = self._shard_reader.load_file_tensors(fn, device)
        return super().load_tensors(fn, device, direct_io) if out is None else out

    def close(self, fn):
        super().close(fn)
        self._shard_reader.close_file(fn)


class TorchCheckpointReader(CkptFileReader):
    """Reader for legacy PyTorch .pt/.bin/.pth checkpoint files."""

    def parse_meta(self, fn):
        return _parse_file_meta(fn)

    def get_tensor_type(self, fn, name):
        data = torch.load(fn, map_location="meta")
        if name not in data:
            raise KeyError(f"Tensor '{name}' not found in the file")
        return data[name].dtype

    def load_tensor(self, fn, name, dt_out, metadata):
        meta, ps = metadata[name], os.fspath(fn)
        with open(ps, "rb") as f:
            ov = torch.UntypedStorage.from_file(ps, False, os.path.getsize(ps))
            with torch.serialization._open_zipfile_reader(f) as zr:
                sa = meta[0]
                dt, es = sa[1].dtype, torch._utils._element_size(sa[1].dtype)
                so = zr.get_record_offset("data/" + sa[2])
                ts = torch.storage.TypedStorage(
                    wrap_storage=ov[so : so + sa[4] * es], dtype=dt, _internal=True
                )
                t = torch._utils._rebuild_tensor_v2(ts, *meta[1:])
                with Timer() as _t, open(ps, "rb") as pf:
                    pf.seek(so + meta[1] * es)
                    pf.read(t.numel() * es)
                return t.contiguous().to(dt_out)

    def load_tensors(self, fn, device="cuda", direct_io=True):
        del direct_io
        return torch.load(fn, map_location=torch.device(device))


def _create_file_reader(owner, shard_reader):
    if owner.ckpt_type == CkptType.torch:
        return TorchCheckpointReader()
    owns = shard_reader is None
    if owns:
        from rtp_llm.resident_weights import ckpt_reader

        shard_reader = ckpt_reader.create_shard_reader()
    if shard_reader.is_cache_backed():
        return CachedSafetensorsReader(owner, shard_reader, owns)
    return LocalSafetensorsReader(owner)


class CkptType(enum.Enum):
    torch = "torch"
    safetensors = "safetensors"


class FinetuneType(enum.Enum):
    pretrain = "pretrain"
    lora = "lora"
    ptuning = "ptuning"


class CkptFileInfo:
    """The abstract file for any type checkpoint file."""

    file_name: str
    metadata: Dict[str, Any]

    ckpt_type: CkptType
    finetune_type: FinetuneType

    def __init__(
        self,
        file_name: str,
        finetune_type: FinetuneType = FinetuneType.pretrain,
        tensor_names: Optional[Sequence[str]] = None,
        shard_reader: Optional[Any] = None,
    ) -> None:

        if file_name.endswith((".safetensors")):
            self.ckpt_type = CkptType.safetensors
        elif file_name.endswith((".pth", ".bin", ".pt")):
            self.ckpt_type = CkptType.torch
        else:
            raise Exception(f"unsupport file type : {file_name}")

        self.file_name = file_name
        self.finetune_type = finetune_type
        self._unadvised_read_bytes = 0
        self._fadvise_broken = False
        self._metadata_loaded = False
        self._reader = _create_file_reader(self, shard_reader)
        if tensor_names is not None and self.is_safetensor():
            # A HuggingFace index already provides every tensor name. Keep a
            # lightweight key-only mapping and defer the remote shard header
            # read until physical read order is explicitly requested.
            self.metadata = dict.fromkeys(tensor_names)
        else:
            self._load_meta(self.file_name)

    def get_tensor_names(self) -> List[str]:
        return [name for name in self.metadata.keys()]

    @property
    def tensor_num(self) -> int:
        return len(self.metadata.keys())

    @property
    def file_size(self) -> int:
        return os.path.getsize(self.file_name)

    def is_safetensor(self) -> bool:
        if self.ckpt_type == CkptType.safetensors:
            return True
        return False

    def get_metadata(self) -> Dict[str, Any]:
        return self.metadata

    def get_tensor_read_order(self, name: str) -> List[str]:
        """
        获取推荐的张量读取顺序，基于物理存储位置优化I/O效率

        返回:
            List[str]: 按实际存储位置排序的张量名称列表

        抛出:
            RuntimeError: 如果文件元数据未正确加载
        """
        if self.is_safetensor() and not self._metadata_loaded:
            self._load_meta(self.file_name)
        if not hasattr(self, "_sorted_tensor_cache"):
            # 延迟初始化排序缓存
            self._sorted_tensor_cache = self._build_sorted_tensor_list()

        return self._sorted_tensor_cache.index(name)

    def _build_sorted_tensor_list(self) -> List[str]:
        """构建按物理存储位置排序的张量列表"""
        if not self.metadata:
            raise RuntimeError("元数据未加载，请先调用 _load_meta")

        if self.is_safetensor():
            # 对safetensors按文件偏移量排序
            return self._safetensors_read_order()
        else:
            # 对其他格式使用文件中的自然顺序
            return self.get_tensor_names()

    def _safetensors_read_order(self) -> List[str]:
        """处理safetensors的物理存储顺序"""
        # 提取带偏移量的元组列表 (tensor_name, offset)
        tensor_offsets = [
            (name, self.metadata[name])
            for name in self.metadata
            if isinstance(self.metadata[name], int)
        ]

        # 按偏移量升序排列
        sorted_tensors = sorted(tensor_offsets, key=lambda x: x[1])

        return [name for name, _ in sorted_tensors]

    def _load_meta(self, file: str) -> None:
        # Header parse goes through the process-wide cache: repeated
        # CkptDatabase constructions on the same directory (target + eplb +
        # draft loaders) reuse the parsed metadata instead of cold-reading
        # every shard header again.
        self.metadata = _FILE_META_CACHE.get_or_load(file, self._reader.parse_meta)
        self._metadata_loaded = True
        if hasattr(self, "_sorted_tensor_cache"):
            del self._sorted_tensor_cache

    @property
    def _st_handle(self) -> Any:
        return self._reader.get_handle()

    @_st_handle.setter
    def _st_handle(self, handle: Any) -> None:
        self._reader.set_handle(handle)

    def get_tensor_type(self, tensor_name: str) -> torch.dtype:
        return self._reader.get_tensor_type(self.file_name, tensor_name)

    def _get_safetensor_handle(self):
        return self._reader.get_safetensor_handle(self.file_name)

    def _drop_page_cache(self) -> None:
        # fadvise acts on the file's page cache; a throwaway read-only fd is
        # enough (safetensors does not expose its internal fd).
        try:
            fd = os.open(self.file_name, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError as e:
            # e.g. a filesystem that rejects fadvise; disable rather than spam.
            self._fadvise_broken = True
            logging.warning(
                f"drop page cache failed for {self.file_name}: {e}; disabled for this shard"
            )

    def _note_bytes_read(self, nbytes: int) -> None:
        if not _DROP_PAGE_CACHE or self._fadvise_broken or nbytes <= 0:
            return
        self._unadvised_read_bytes += nbytes
        if self._unadvised_read_bytes >= _DROP_PAGE_CACHE_THRESHOLD:
            self._unadvised_read_bytes = 0
            self._drop_page_cache()

    def close_safetensor_handle(self):
        self._reader.close(self.file_name)

    def get_tensor_shape(self, name: str) -> torch.Size:
        return self._reader.get_tensor_shape(self.file_name, name)

    def load_tensor_slice(
        self,
        name: str,
        tensor_slice: Tuple[Union[int, slice], ...],
        datatype: torch.dtype,
    ) -> torch.Tensor:
        return self._reader.load_tensor_slice(
            self.file_name, name, tensor_slice, datatype
        )

    def load_tensor(self, name: str, datatype: str = torch.float16) -> torch.Tensor:
        """Load a single tensor by name.

        Note: this method is NOT thread-safe — the cached safetensor handle
        is shared across calls and has no internal locking.
        """
        return self._reader.load_tensor(self.file_name, name, datatype, self.metadata)

    def load_tensors(self, device: str = "cuda", direct_io=True):
        file_path = os.path.abspath(self.file_name)
        if file_path.startswith(("/dev/shm", "/run/shm", "/sys/fs/cgroup")):
            logging.info(f"abs path : {file_path} cannot use direct_io")
            direct_io = False

        return self._reader.load_tensors(self.file_name, device, direct_io)

    def __lt__(self, other):
        if not isinstance(other, CkptFileInfo):
            raise NotImplemented(f"other's type : {type(other)} is not CkptFileInfo")
        if (
            self.finetune_type == FinetuneType.PRETRAIN
            and other.finetune_type != FinetuneType.PRETRAIN
        ):
            return True
        if (
            self.finetune_type != FinetuneType.PRETRAIN
            and other.finetune_type == FinetuneType.PRETRAIN
        ):
            return False
        # 暂时不支持LoRA 和 PTuning 共存
        assert self.finetune_type == other.finetune_type
        return self.file_name < other.file_name
