"""ShardReader abstraction, LocalFileSource, and CachedShardSource (Host-RAM cache)."""

import collections
import ctypes
import errno
import json
import logging
import mmap
import os
import struct
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures

import torch
from rtp_llm.resident_weights import ckpt_rdma
from rtp_llm.resident_weights.ckpt_store import (
    DEFAULT_RPC_TIMEOUT_S,
    DEFAULT_SOCKET,
    DIGEST_BLOCK_BYTES,
    UNAVAILABLE_COOLDOWN_S,
    _DIRECT_ALIGN,
    _DIRECT_FALLBACK_ERRNOS,
    CkptCacheClient,
    _aligned_span,
    _drop_range_cache,
    _open_direct_or_buffered,
    _pread_exact,
    stat_file_identity,
)
from safetensors import safe_open

_BOUNCE_COUNT = 3
_CUDA_BOUNCE_BYTES = 128 << 20
_COALESCE_GAP_BYTES = 16 << 20
_WIN_BYTES = 32 << 20
_MAX_WIN_CACHE = 4
_DIRECT_RDMA_THRESHOLD = 32 << 20
_FB_PREAD_THRESHOLD = 4 << 20
_FB_SPAN_BYTES = 64 << 20
_FB_GAP_BYTES = 4 << 20
_FB_WORKERS = 8
_PAIR = (
    "F64:float64 F32:float32 F16:float16 BF16:bfloat16 I64:int64 I32:int32"
    " I16:int16 I8:int8 U64:uint64 U32:uint32 U16:uint16 U8:uint8 BOOL:bool"
    " F8_E4M3:float8_e4m3fn F8_E5M2:float8_e5m2 F8_E8M0:float8_e8m0fnu"
)
_DT = {
    k: vars(torch)[v]
    for kv in _PAIR.split()
    for k, v in [kv.split(":")]
    if v in vars(torch)
}
_u8 = lambda t: (t.reshape(1) if t.dim() == 0 else t).view(torch.uint8).reshape(-1)
_noop = lambda *_a, **_kw: None


def _gpu_numa_node(dev):
    if dev.type != "cuda" or not torch.cuda.is_available():
        return -1
    try:
        prop = torch.cuda.get_device_properties(dev)
        bdf = (
            f"{prop.pci_domain_id:04x}:{prop.pci_bus_id:02x}:{prop.pci_device_id:02x}.0"
        )
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node", encoding="utf-8") as f:
            val = int(f.read().strip())
        return val if val >= 0 else -1
    except (AttributeError, OSError, RuntimeError, ValueError):
        return -1


def create_shard_reader(
    ckpt_cache_config=None,
    *,
    socket_name=None,
    timeout_s=DEFAULT_RPC_TIMEOUT_S,
    unavailable_cooldown_s=UNAVAILABLE_COOLDOWN_S,
):
    """Create a ShardReader from explicit config or CKPT_CACHE_SOCKET default."""
    if socket_name is not None:
        sock = socket_name.strip()
    elif ckpt_cache_config is not None:
        sock = (ckpt_cache_config.socket or "").strip()
    elif "CKPT_CACHE_SOCKET" in os.environ:
        sock = os.environ["CKPT_CACHE_SOCKET"].strip()
    else:
        sock = DEFAULT_SOCKET
    if not sock:
        return LocalFileSource()
    tmo, cd = max(0.2, float(timeout_s)), max(0.0, float(unavailable_cooldown_s))
    return CachedShardSource(CkptCacheClient(sock, tmo, unavailable_cooldown_s=cd))


def _resolve_st_dtype(name):
    if name not in _DT:
        raise ValueError(f"unsupported safetensors dtype: {name!r}")
    return _DT[name]


def _contiguous_dim0_slice(shape, dt, tensor_slice):
    """Return ``(byte_off_delta, sub_nbytes, sub_shape)`` for contiguous dim0 slices, else ``None``."""
    if not shape:
        return None
    if type(tensor_slice) is slice:
        s0 = tensor_slice
    elif type(tensor_slice) is tuple and 1 <= len(tensor_slice) <= len(shape):
        s0 = tensor_slice[0]
        if type(s0) is not slice:
            return None
        for rest in tensor_slice[1:]:
            if not (
                type(rest) is slice
                and rest.start is None
                and rest.stop is None
                and rest.step is None
            ):
                return None
    else:
        return None
    if s0.step not in (None, 1):
        return None
    dim0 = int(shape[0])
    start, stop, _ = s0.indices(dim0)
    sub_dim0 = max(0, stop - start)
    sub_shape = [sub_dim0] + [int(d) for d in shape[1:]]
    row_elems = 1
    for d in shape[1:]:
        row_elems *= int(d)
    row_bytes = row_elems * dt.itemsize
    return start * row_bytes, sub_dim0 * row_bytes, sub_shape


def parse_safetensors_header(raw):
    hlen = struct.unpack("<Q", raw[:8])[0] if len(raw) >= 8 else 0
    if not hlen or len(raw) < 8 + hlen:
        raise ValueError("invalid safetensors header")
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    if type(hdr) is not dict:
        raise ValueError("safetensors header must be a JSON object")
    return 8 + hlen, hdr


def _pread_subspan_buffered(
    fd, path, dst_ptr, aligned_start, sub_off, req_start, req_end, span_end
):
    req_len = req_end - req_start
    got = _pread_exact(fd, dst_ptr + req_start, req_len, aligned_start + req_start)
    if got < req_len:
        raise EOFError(
            f"unexpected EOF in {path} at offset {aligned_start + req_start + got}"
        )
    _drop_range_cache(fd, aligned_start + sub_off, span_end - sub_off)


def _pread_span_parallel(
    pool, fd, direct, path, dst_ptr, file_off, length, workers=_FB_WORKERS
):
    """Read ``length`` bytes from ``file_off`` into aligned ``dst_ptr + lead``."""
    if length <= 0:
        return 0, direct
    aligned_start, lead, total_aligned = _aligned_span(file_off, length, _DIRECT_ALIGN)
    w = max(1, min(workers, total_aligned // (4 << 20) or 1))
    per = (
        (-(-total_aligned // w) + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN
    ) * _DIRECT_ALIGN
    spans = []
    cur = 0
    while cur < total_aligned:
        span_end = min(cur + per, total_aligned)
        req_start = max(lead, cur)
        req_end = min(lead + length, span_end)
        if req_end > req_start:
            spans.append((cur, req_start, req_end, span_end))
        cur = span_end

    def _run_sub(sub_off, req_start, req_end, span_end):
        req_len = req_end - req_start
        if direct:
            sub_len = span_end - sub_off
            try:
                got = _pread_exact(
                    fd, dst_ptr + sub_off, sub_len, aligned_start + sub_off
                )
                if got < req_end - sub_off:
                    raise EOFError(
                        f"unexpected EOF in {path} at offset {aligned_start + sub_off + got}"
                    )
                return True, req_len
            except OSError as exc:
                if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
                    raise
            fb_fd = os.open(path, os.O_RDONLY)
            try:
                st_s, st_fb = os.fstat(fd), os.fstat(fb_fd)
                if (st_fb.st_dev, st_fb.st_ino) != (
                    st_s.st_dev,
                    st_s.st_ino,
                ) or st_fb.st_size < aligned_start + req_end:
                    raise EOFError(f"unexpected EOF in {path}")
                _pread_subspan_buffered(
                    fb_fd,
                    path,
                    dst_ptr,
                    aligned_start,
                    sub_off,
                    req_start,
                    req_end,
                    span_end,
                )
            finally:
                os.close(fb_fd)
            return False, req_len
        _pread_subspan_buffered(
            fd, path, dst_ptr, aligned_start, sub_off, req_start, req_end, span_end
        )
        return False, req_len

    if len(spans) == 1 or pool is None:
        results = [_run_sub(*sp) for sp in spans]
    else:
        futs = []
        try:
            for sp in spans:
                futs.append(pool.submit(_run_sub, *sp))
        finally:
            if futs:
                wait_futures(futs)
        results = [f.result() for f in futs]
    all_direct = all(d for d, _w in results)
    total_written = sum(w for _d, w in results)
    if total_written != length:
        raise EOFError(
            f"short span read in {path}: expected {length}, got {total_written}"
        )
    return lead, all_direct


def _read_local_header(path):
    with open(path, "rb") as raw_f:
        pfx = raw_f.read(8)
        hlen = struct.unpack("<Q", pfx)[0] if len(pfx) == 8 else 0
        if not hlen or hlen > (64 << 20):
            raise ValueError("invalid safetensors header size")
        raw = pfx + raw_f.read(hlen)
    return parse_safetensors_header(raw)


def _plan_shard_targets(hdr, base_off, filt, stacked, skip=None):
    its = ((k, v) for k, v in hdr.items() if k != "__metadata__")
    tgs = []
    for k, m in sorted(its, key=lambda kv: int(kv[1]["data_offsets"][0])):
        dt, shp = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
        b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
        if k in stacked and shp and shp[0] > 0:
            eb = (e - b) // shp[0]
            raw = (
                (stacked[k].format(expert_id=i), base_off + b + i * eb, eb, shp[1:])
                for i in range(shp[0])
            )
        else:
            raw = () if k in stacked else ((k, base_off + b, e - b, shp),)
        [
            tgs.append((nm, off, sz, dt, oshp))
            for nm, off, sz, oshp in raw
            if (skip is None or nm not in skip) and (filt is None or filt(nm))
        ]
    return tgs


def _overlapping_chunks(chunks, off, nbytes):
    end, out = off + nbytes, []
    for c in chunks:
        if c.offset + c.length <= off:
            continue
        if c.offset >= end:
            break
        s0, s1 = max(off, c.offset), min(end, c.offset + c.length)
        if s1 > s0:
            out.append((c, s0 - c.offset, s1 - s0, s0 - off))
    return out


def _containing_chunk(chunks, off, nbytes):
    end = off + nbytes
    for c in chunks:
        if c.offset + c.length <= off:
            continue
        if c.offset > off:
            return None
        return c if end <= c.offset + c.length else None
    return None


class LocalFileSource:
    """Default no-op ShardReader; empty socket disables cache lookup."""

    is_cache_backed = staticmethod(lambda: False)
    set_model_total_bytes = _noop
    should_bypass_oversized_cold = staticmethod(lambda *_a, **_kw: False)
    get_header = load_tensor = load_file_tensors = iter_safetensors = _noop
    close_file = close_all = _noop


class _StreamPool:
    """Reusable pinned bounce buffers (with optional multi-NIC RDMA MRs) + CUDA events."""

    def __init__(self, device, ctx_ptrs=()):
        dev = torch.device(device)
        self.is_cuda = dev.type == "cuda" and torch.cuda.is_available()
        if self.is_cuda and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        ptrs = (
            [ctx_ptrs]
            if (type(ctx_ptrs) is int and ctx_ptrs)
            else [int(p) for p in (ctx_ptrs or ()) if p]
        )
        b_bytes = _CUDA_BOUNCE_BYTES if self.is_cuda else (32 << 20)
        cnt = _BOUNCE_COUNT if self.is_cuda else 1
        self.bufs = [
            torch.empty(b_bytes, dtype=torch.uint8, pin_memory=self.is_cuda)
            for _ in range(cnt)
        ]
        self.mvs = [memoryview(b.numpy()) for b in self.bufs]
        self.evs = [torch.cuda.Event() if self.is_cuda else None for _ in range(cnt)]
        self._mr_ptrs, self._lkey_maps = [], [{} for _ in range(cnt)]
        for cp in ptrs:
            tmp = []
            for b in self.bufs:
                mp, lk, _rk, _e = ckpt_rdma.reg_mr(cp, b.data_ptr(), b_bytes, lw=True)
                if not mp:
                    [ckpt_rdma.dereg_mr(m) for m, _ in tmp]
                    tmp = []
                    break
                tmp.append((mp, lk))
            for bi, (mp, lk) in enumerate(tmp):
                self._mr_ptrs.append(mp)
                self._lkey_maps[bi][cp] = lk
        self._idx, self._dirty = -1, False

    has_rdma = property(lambda s: bool(s._lkey_maps) and bool(s._lkey_maps[0]))
    acquire = lambda s: s.mvs[s._next()]
    slot_mv = lambda s, i: s.mvs[i]
    slot_mr = lambda s, i: (s.bufs[i].data_ptr(), s._lkey_maps[i], s.mvs[i])
    acquire_mr = lambda s: s.slot_mr(s._next())

    def _next(self):
        self._idx = (self._idx + 1) % len(self.bufs)
        if self.evs[self._idx] is not None:
            self.evs[self._idx].synchronize()
        return self._idx

    def sync_slot(self, slot):
        if self.evs[slot] is not None:
            self.evs[slot].synchronize()

    def mark_slot(self, slot):
        if self.is_cuda:
            self._dirty = True
            self.evs[slot].record()

    def copy_from_slot(self, slot, dst, bo, n):
        dst.copy_(self.bufs[slot][bo : bo + n], non_blocking=self.is_cuda)

    def sync_all(self):
        if self.is_cuda and self._dirty:
            torch.cuda.current_stream(self.device).synchronize()
            self._dirty = False

    def close(self):
        [ckpt_rdma.dereg_mr(mp) for mp in self._mr_ptrs]
        self._mr_ptrs.clear()
        [m.clear() for m in self._lkey_maps]


class _SlotPipe:
    def __init__(self, n_slots):
        self._cond = threading.Condition()
        self._free = collections.deque(range(n_slots))
        self._ready = collections.deque()
        self._closed = False

    def acquire_free(self):
        with self._cond:
            while not self._free and not self._closed:
                self._cond.wait()
            return None if self._closed else self._free.popleft()

    def release_free(self, slot):
        with self._cond:
            self._free.append(slot)
            self._cond.notify_all()

    def put_ready(self, item):
        with self._cond:
            if not self._closed:
                self._ready.append(item)
                self._cond.notify_all()

    def get_ready(self):
        with self._cond:
            while not self._ready and not self._closed:
                self._cond.wait()
            return self._ready.popleft() if self._ready else None

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()


def _close_shard(entry, client=None):
    if client is not None:
        client.release_shard_leases(entry[0])
    for mm in entry[3].values():
        try:
            mm.close()
        except (OSError, BufferError):
            pass
    entry[3].clear()
    entry[0].close()


class CachedShardSource(LocalFileSource):
    """Fail-open ShardReader backed by memfds, 1-sided RDMA Read, and TCP fallback."""

    def __init__(
        self,
        client,
        hot_only=False,
        prewarm_on_miss=False,
        oversize_ratio=0.85,
    ):
        self._client, self._lock, self._open = client, threading.Lock(), {}
        self._open_inflight = {}
        self._win_cache, self._win_inflight = collections.OrderedDict(), {}
        self._rdma_sp_lock, self._cpu_sp = threading.Lock(), None
        self._tls = threading.local()
        self._direct_lock = threading.Lock()
        self._direct_stats = self._empty_direct_stats()
        self._hot_only = bool(hot_only)
        self._prewarm_on_miss = bool(prewarm_on_miss)
        self._oversize_ratio = max(0.1, min(1.0, float(oversize_ratio)))
        self._model_total_bytes = 0

    is_cache_backed = staticmethod(lambda: True)

    def _need_digest(self):
        try:
            return bool(self._client.verify_rdma_digests)
        except AttributeError:
            return True

    def _bind_gpu_numa(self, dev_obj):
        # Narrowing to NUMA-local NICs only pays off when several ranks share the
        # host; a single/dual-rank load should use every NIC on the machine.
        try:
            ranks = (
                torch.distributed.get_world_size()
                if torch.distributed.is_initialized()
                else 1
            )
        except (RuntimeError, ValueError):
            ranks = 1
        if ranks < 4:
            return
        n = _gpu_numa_node(dev_obj)
        if n >= 0:
            try:
                self._client.set_preferred_numa(n)
            except AttributeError:
                pass

    def set_model_total_bytes(self, nbytes):
        self._model_total_bytes = max(0, int(nbytes or 0))

    def _resolve_model_bytes(self, files, model_total_bytes=0):
        tot = 0
        for p in files:
            ident = stat_file_identity(p)
            if ident is not None:
                tot += ident[2]
        return max(int(model_total_bytes or 0), self._model_total_bytes, tot)

    def _lookup_plan(self, path, hot_only, prewarm):
        if not hot_only and not prewarm:
            return self._client.lookup_shard(path)
        try:
            return self._client.lookup_shard(path, hot_only=hot_only, prewarm=prewarm)
        except TypeError:
            if hot_only:
                return None
            return self._client.lookup_shard(path)

    def should_bypass_oversized_cold(self, files, model_total_bytes=0):
        file_list = list(files)
        if not file_list:
            return False
        try:
            cluster_cap, _cfree, _cnodes, _lmax = self._client.cluster_capacity()
        except AttributeError:
            cluster_cap = 0
        if cluster_cap <= 0:
            return False
        sized = [
            (p, ident[2])
            for p in file_list
            for ident in (stat_file_identity(p),)
            if ident is not None
        ]
        tot = sum(sz for _p, sz in sized)
        model_b = max(int(model_total_bytes or 0), self._model_total_bytes, tot)
        if model_b <= int(cluster_cap * self._oversize_ratio):
            return False
        if not sized:
            return True
        if len(sized) > 16:
            step = len(sized) / 16.0
            sample_idx = {int(i * step) for i in range(16)}
            order = [sized[i] for i in sorted(sample_idx)] + [
                sized[i] for i in range(len(sized)) if i not in sample_idx
            ]
        else:
            sample_idx, order = set(range(len(sized))), sized
        hot_bytes, rem_bytes, sample_done = 0, tot, 0
        for p, sz in order:
            rem_bytes -= sz
            try:
                pl = self._client.lookup_shard(p, hot_only=True, prewarm=False)
            except TypeError:
                return True
            if pl is not None:
                hot_bytes += max(0, int(pl.size_bytes))
                pl.close()
                if hot_bytes * 2 >= model_b:
                    return False
            sample_done += 1
            if len(sized) > 16 and sample_done == len(sample_idx) and hot_bytes == 0:
                return True
            if (hot_bytes + rem_bytes) * 2 < model_b:
                return True
        return True

    @staticmethod
    def _empty_direct_stats():
        return {
            "calls": 0,
            "local": 0,
            "rdma": 0,
            "tcp": 0,
            "cold": 0,
            "tmo": 0,
            "bypass": 0,
            "unavail": 0,
            "bytes": 0,
            "elapsed_s": 0.0,
            "lookup_s": 0.0,
            "hdr_s": 0.0,
            "io_local_s": 0.0,
            "io_rdma_s": 0.0,
            "io_tcp_s": 0.0,
            "b_local": 0,
            "b_rdma": 0,
            "b_tcp": 0,
        }

    def _record_direct(self, kind, nbytes=0, elapsed=0.0, rm=None):
        lk, hd = 0.0, 0.0
        try:
            lk, hd = float(self._tls.lookup_s), float(self._tls.hdr_s)
        except AttributeError:
            pass
        self._tls.lookup_s = 0.0
        self._tls.hdr_s = 0.0
        with self._direct_lock:
            st = self._direct_stats
            st["calls"] += 1
            if kind in st:
                st[kind] += 1
            st["bytes"] += nbytes
            st["elapsed_s"] += elapsed
            st["lookup_s"] += lk
            st["hdr_s"] += hd
            if rm is not None:
                for k in ("local", "rdma", "tcp"):
                    st["b_" + k] += rm["b_" + k] if ("b_" + k) in rm else 0
                if "local_s" in rm or "rdma_s" in rm or "tcp_s" in rm:
                    for k in ("local", "rdma", "tcp"):
                        st["io_" + k + "_s"] += (
                            rm[k + "_s"] if (k + "_s") in rm else 0.0
                        )
                else:
                    io = rm["io_s"] if "io_s" in rm else 0.0
                    src = rm["src"] if "src" in rm else "tcp"
                    if "io_" + src + "_s" in st:
                        st["io_" + src + "_s"] += io

    def _rdma_skip_tcp(self):
        try:
            return self._client.last_rdma_status() in ("timeout", "bypass", "cooldown")
        except AttributeError:
            return False

    def _client_bypass_reason(self):
        try:
            return self._client.last_bypass_reason()
        except AttributeError:
            return ""

    def _lookup_miss_bucket(self):
        try:
            st = self._client.last_lookup_status()
        except AttributeError:
            return "bypass"
        if st == "cold_miss":
            return "cold"
        if st == "timeout":
            return "tmo"
        if st == "unavail":
            return "unavail"
        return "bypass"

    def _evict_chunk_windows_locked(self, entry):
        cks = {ch.chunk_key for ch in entry[0].chunks}
        for wk in [k for k in self._win_cache if k[0] in cks]:
            self._win_cache.pop(wk, None)

    def _open_shard(self, path, hot_only=None, prewarm=None, sp_ref=None):
        key = os.path.abspath(path)
        self._tls.lookup_s = 0.0
        self._tls.hdr_s = 0.0
        with self._lock:
            hot = self._open[key] if key in self._open else None
        if hot is not None:
            try:
                st_fast = os.stat(path)
            except OSError:
                st_fast = None
            if st_fast is not None and (st_fast.st_mtime_ns, st_fast.st_size) == (
                hot[0].mtime_ns,
                hot[0].size_bytes,
            ):
                return hot
        ident = stat_file_identity(path)
        if ident is None:
            return None
        _r, mt, sz = ident
        eff_hot = self._hot_only if hot_only is None else bool(hot_only)
        eff_pw = self._prewarm_on_miss if prewarm is None else bool(prewarm)
        while True:
            leader, st, stale_old = False, None, None
            with self._lock:
                cur = self._open[key] if key in self._open else None
                if cur is not None and (cur[0].mtime_ns, cur[0].size_bytes) == (
                    mt,
                    sz,
                ):
                    return cur
                if cur is not None:
                    stale_old = self._open.pop(key)
                    self._evict_chunk_windows_locked(stale_old)
                st = self._open_inflight[key] if key in self._open_inflight else None
                if st is None:
                    st = [threading.Event(), None, eff_hot]
                    self._open_inflight[key] = st
                    leader = True
            if stale_old is not None:
                _close_shard(stale_old, self._client)
            if not leader:
                st[0].wait()
                if st[1] is not None:
                    return st[1]
                if not eff_hot and st[2]:
                    continue
                return None
            tl0 = time.monotonic()
            plan, hdr_res, lookup_s, hdr_s, entry, to_close = (
                None,
                None,
                0.0,
                0.0,
                None,
                [],
            )
            try:
                plan = self._lookup_plan(path, eff_hot, eff_pw)
                lookup_s = time.monotonic() - tl0
                if plan is not None:
                    th0 = time.monotonic()
                    try:
                        db, hdr = self._load_header(plan, sp_ref)
                        hdr_res = (db, hdr)
                    except Exception:
                        plan.close()
                        plan = None
                    hdr_s = time.monotonic() - th0
                if plan is not None and hdr_res is not None:
                    new_ent = [plan, hdr_res[0], hdr_res[1], {}]
                    with self._lock:
                        cur = self._open[key] if key in self._open else None
                        if cur is not None and (
                            cur[0].mtime_ns,
                            cur[0].size_bytes,
                        ) == (mt, sz):
                            to_close.append(new_ent)
                            entry = cur
                        else:
                            if cur is not None:
                                stale = self._open.pop(key)
                                self._evict_chunk_windows_locked(stale)
                                to_close.append(stale)
                            self._open[key] = new_ent
                            entry = new_ent
                self._tls.lookup_s = lookup_s
                self._tls.hdr_s = hdr_s
                return entry
            finally:
                with self._lock:
                    if key in self._open_inflight and self._open_inflight[key] is st:
                        self._open_inflight.pop(key, None)
                    st[1] = entry
                    st[0].set()
                for dead in to_close:
                    _close_shard(dead, self._client)

    def _read_hdr_via(self, sp, c0, plan):
        if not sp.has_rdma:
            return None
        sp.sync_slot(0)
        mv = sp.slot_mv(0)
        probe = min(c0.length, 256 << 10, len(mv))
        if probe < 8:
            return None
        rd = self._client.read_remote_range_rdma
        if not rd(c0, plan, 0, probe, lambda: sp.slot_mr(0), _noop):
            return None
        hlen = struct.unpack("<Q", bytes(mv[:8]))[0]
        if hlen <= 0 or hlen > (64 << 20) or 8 + hlen > min(c0.length, len(mv)):
            return None
        if 8 + hlen > probe and not rd(
            c0, plan, 0, 8 + hlen, lambda: sp.slot_mr(0), _noop
        ):
            return None
        return bytes(mv[: 8 + hlen])

    def _remote_header(self, c0, plan, sp_ref):
        try:
            ptrs = self._client.rdma_context_ptrs()
            if not ptrs:
                return None
            if sp_ref is not None:
                if sp_ref[0] is None:
                    sp_ref[0] = _StreamPool(sp_ref[1], ptrs)
                return self._read_hdr_via(sp_ref[0], c0, plan)
            with self._rdma_sp_lock:
                if self._cpu_sp is None:
                    return None
                return self._read_hdr_via(self._cpu_sp, c0, plan)
        except Exception:
            return None

    def _load_header(self, plan, sp_ref=None):
        c0, raw = plan.chunks[0] if plan.chunks else None, None
        if c0 is not None and c0.is_local and c0.offset == 0 and c0.length >= 8:
            with mmap.mmap(c0.fd, c0.length, mmap.MAP_SHARED, mmap.PROT_READ) as mm:
                hlen = struct.unpack("<Q", mm[:8])[0]
                raw = bytes(mm[: 8 + hlen]) if 8 + hlen <= c0.length else None
        elif c0 is not None and not c0.is_local and c0.offset == 0 and c0.length >= 8:
            raw = self._remote_header(c0, plan, sp_ref)
        if raw is None:
            with open(plan.path, "rb") as f:
                pfx = f.read(8)
                hlen = struct.unpack("<Q", pfx)[0] if len(pfx) == 8 else 0
                raw = (pfx + f.read(hlen)) if hlen else b""
        return parse_safetensors_header(raw)

    def close_file(self, file_path):
        with self._lock:
            entry = self._open.pop(os.path.abspath(file_path), None)
            if entry is not None:
                self._evict_chunk_windows_locked(entry)
        if entry is not None:
            _close_shard(entry, self._client)

    def close_all(self):
        with self._direct_lock:
            ds = dict(self._direct_stats)
            self._direct_stats = self._empty_direct_stats()
        if ds["calls"] > 0:
            hits = ds["local"] + ds["rdma"] + ds["tcp"]
            misses = ds["cold"] + ds["tmo"] + ds["bypass"] + ds["unavail"]
            logging.info(
                "ckpt_cache direct summary: calls=%d hits=%d (local=%d rdma=%d tcp=%d) misses=%d[cold=%d,tmo=%d,bypass=%d,unavail=%d] bytes=%.2fGiB (local=%.2f rdma=%.2f tcp=%.2f) elapsed=%.2fs (lookup=%.2f hdr=%.2f local=%.2f rdma=%.2f tcp=%.2f)",
                ds["calls"],
                hits,
                ds["local"],
                ds["rdma"],
                ds["tcp"],
                misses,
                ds["cold"],
                ds["tmo"],
                ds["bypass"],
                ds["unavail"],
                ds["bytes"] / (1 << 30),
                ds["b_local"] / (1 << 30),
                ds["b_rdma"] / (1 << 30),
                ds["b_tcp"] / (1 << 30),
                ds["elapsed_s"],
                ds["lookup_s"],
                ds["hdr_s"],
                ds["io_local_s"],
                ds["io_rdma_s"],
                ds["io_tcp_s"],
            )
        with self._lock:
            entries = list(self._open.values())
            self._open.clear()
            self._win_cache.clear()
        [_close_shard(e, self._client) for e in entries]
        with self._rdma_sp_lock:
            sp, self._cpu_sp = self._cpu_sp, None
        if sp is not None:
            sp.close()
        self._client.close()

    def _fetch_remote_window(self, o, c, wi):
        wk = (c.chunk_key, wi)
        with self._lock:
            hit = self._win_cache[wk] if wk in self._win_cache else None
            if hit is not None:
                self._win_cache.move_to_end(wk)
                return hit
            st = self._win_inflight[wk] if wk in self._win_inflight else None
            if st is None:
                st = [threading.Event(), None]
                self._win_inflight[wk] = st
                leader = True
            else:
                leader = False
        if not leader:
            st[0].wait()
            return st[1]
        ok, buf, src = False, None, "tcp"
        try:
            w0 = wi * _WIN_BYTES
            wlen = min(_WIN_BYTES, c.length - w0)
            if wlen > 0:
                buf = torch.empty(wlen, dtype=torch.uint8)
                if self._client.rdma_context_ptrs():
                    with self._rdma_sp_lock:
                        if self._cpu_sp is None:
                            self._cpu_sp = _StreamPool(
                                "cpu", self._client.rdma_context_ptrs()
                            )
                        if self._cpu_sp.has_rdma:
                            ok = self._client.read_remote_range_rdma(
                                c,
                                o[0],
                                w0,
                                wlen,
                                lambda: self._cpu_sp.slot_mr(0),
                                _noop,
                            )
                            if ok:
                                src = "rdma"
                                buf.copy_(self._cpu_sp.bufs[0][:wlen])
                if not ok and not self._rdma_skip_tcp():
                    mv = memoryview(buf.numpy())
                    try:
                        ok = self._client.stream_remote_range(
                            c, o[0], w0, wlen, lambda: mv, _noop
                        )
                    finally:
                        mv.release()
                    if ok:
                        src = "tcp"
            self._tls.win_src = src
        finally:
            with self._lock:
                if ok and buf is not None:
                    self._win_cache[wk] = buf
                    self._win_cache.move_to_end(wk)
                    while len(self._win_cache) > _MAX_WIN_CACHE:
                        self._win_cache.popitem(last=False)
                self._win_inflight.pop(wk, None)
                st[1] = buf if ok else None
                st[0].set()
        return buf if ok else None

    def get_header(self, path):
        try:
            o = self._open_shard(path, hot_only=True, prewarm=False)
            return o[2] if o is not None else None
        except Exception:
            return None

    def _read_remote_cpu_direct_rdma(self, c, plan, rel, take, seg_dst, rdma_ptrs):
        need_align = self._need_digest()
        if (
            not rdma_ptrs
            or not self._client._auth_token
            or take < _DIRECT_RDMA_THRESHOLD
            or not seg_dst.is_contiguous()
            or (
                need_align
                and (
                    rel % DIGEST_BLOCK_BYTES != 0
                    or (take % DIGEST_BLOCK_BYTES != 0 and rel + take != c.length)
                )
            )
        ):
            return False
        ptr, mrs, lks = seg_dst.data_ptr(), [], {}
        if not ptr:
            return False
        nb = max(1, (take + DIGEST_BLOCK_BYTES - 1) // DIGEST_BLOCK_BYTES)
        use_ptrs = rdma_ptrs[: min(len(rdma_ptrs), nb)]
        try:
            for cp in use_ptrs:
                mp, lk, _rk, _e = ckpt_rdma.reg_mr(cp, ptr, take, lw=True)
                if not mp:
                    return False
                mrs.append(mp)
                lks[cp] = lk
            mv = memoryview(seg_dst.numpy())
            try:
                return self._client.read_remote_range_rdma(
                    c, plan, rel, take, lambda: (ptr, lks, mv), _noop
                )
            finally:
                mv.release()
        finally:
            [ckpt_rdma.dereg_mr(mp) for mp in mrs]

    def _read_tensor(self, o, off, nbytes, shape, dt, dev, sp=None, metrics=None):
        rt0 = time.monotonic()
        out = torch.empty(shape, dtype=dt, device=dev)
        if nbytes == 0:
            if metrics is not None:
                src = "local" if (o[0].chunks and o[0].chunks[0].is_local) else "rdma"
                metrics["src"] = src
                metrics["elapsed"] = time.monotonic() - rt0
            return out
        spans = _overlapping_chunks(o[0].chunks, off, nbytes)
        if not spans or sum(sp_item[2] for sp_item in spans) != nbytes:
            return None
        dst = _u8(out)
        dev_obj = torch.device(dev)
        self._bind_gpu_numa(dev_obj)
        is_cpu = dev_obj.type == "cpu"
        rdma_ptrs = self._client.rdma_context_ptrs()
        need_pool = sp is None and any(
            not c.is_local and not is_cpu for c, _rel, _take, _doff in spans
        )
        pool = sp or (_StreamPool(dev, rdma_ptrs) if need_pool else None)
        srcs, sb = set(), {"local": 0, "rdma": 0, "tcp": 0}
        try:
            for c, rel, take, dst_off in spans:
                if c.is_local:
                    if c.fd not in o[3]:
                        o[3][c.fd] = mmap.mmap(
                            c.fd, c.length, mmap.MAP_SHARED, mmap.PROT_READ
                        )
                    mv = memoryview(o[3][c.fd])
                    sub, src = mv[rel : rel + take], None
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            src = torch.frombuffer(sub, dtype=torch.uint8, count=take)
                        dst[dst_off : dst_off + take].copy_(src)
                    finally:
                        del src
                        sub.release()
                        mv.release()
                    srcs.add("local")
                    sb["local"] += take
                    continue
                seg_dst = dst[dst_off : dst_off + take]
                if sp is None and is_cpu:
                    if rdma_ptrs:
                        if self._read_remote_cpu_direct_rdma(
                            c, o[0], rel, take, seg_dst, rdma_ptrs
                        ):
                            srcs.add("rdma")
                            sb["rdma"] += take
                            continue
                        with self._rdma_sp_lock:
                            if self._cpu_sp is None:
                                self._cpu_sp = _StreamPool("cpu", rdma_ptrs)
                            cp_sp = self._cpu_sp

                            def cpu_cb(bo, wr, n, _dst=seg_dst, _b=cp_sp.bufs[0]):
                                _dst[wr : wr + n].copy_(_b[bo : bo + n])

                            ok = cp_sp.has_rdma and self._client.read_remote_range_rdma(
                                c, o[0], rel, take, lambda: cp_sp.slot_mr(0), cpu_cb
                            )
                            src_used = "rdma"
                            if not ok and not self._rdma_skip_tcp():
                                src_used = "tcp"
                                ok = self._client.stream_remote_range(
                                    c, o[0], rel, take, lambda: cp_sp.slot_mv(0), cpu_cb
                                )
                        if not ok:
                            return None
                        srcs.add(src_used)
                        sb[src_used] += take
                        continue
                    if take <= _WIN_BYTES * 2:
                        pos, end, wr = rel, rel + take, dst_off
                        while pos < end:
                            wi = pos // _WIN_BYTES
                            win = self._fetch_remote_window(o, c, wi)
                            if win is None:
                                return None
                            woff = pos - wi * _WIN_BYTES
                            part = min(len(win) - woff, end - pos)
                            dst[wr : wr + part].copy_(win[woff : woff + part])
                            pos, wr = pos + part, wr + part
                        try:
                            win_src = str(self._tls.win_src)
                        except AttributeError:
                            win_src = "tcp"
                        srcs.add(win_src)
                        sb[win_src] += take
                        continue
                    if self._cpu_sp is None:
                        cp_pool = _StreamPool("cpu", ())
                    else:
                        cp_pool = None
                    use_pool = cp_pool or self._cpu_sp

                    def tcp_cb(bo, wr, n, _dst=seg_dst, _p=use_pool):
                        _p.copy_from_slot(_p._idx, _dst[wr : wr + n], bo, n)

                    try:
                        ok = (
                            not self._rdma_skip_tcp()
                            and self._client.stream_remote_range(
                                c, o[0], rel, take, use_pool.acquire, tcp_cb
                            )
                        )
                    finally:
                        if cp_pool is not None:
                            cp_pool.close()
                    if not ok:
                        return None
                    srcs.add("tcp")
                    sb["tcp"] += take
                    continue

                def cb(bo, wr, n, _dst=seg_dst):
                    pool.copy_from_slot(pool._idx, _dst[wr : wr + n], bo, n)
                    pool.mark_slot(pool._idx)

                rd_rdma = self._client.read_remote_range_rdma
                ok = pool.has_rdma and rd_rdma(c, o[0], rel, take, pool.acquire_mr, cb)
                src_used = "rdma"
                if not ok and not self._rdma_skip_tcp():
                    src_used = "tcp"
                    ok = self._client.stream_remote_range(
                        c, o[0], rel, take, pool.acquire, cb
                    )
                if not ok:
                    return None
                srcs.add(src_used)
                sb[src_used] += take
            if sp is None and pool is not None:
                pool.sync_all()
            if metrics is not None:
                metrics["src"] = (
                    "rdma" if "rdma" in srcs else ("tcp" if "tcp" in srcs else "local")
                )
                metrics["elapsed"] = time.monotonic() - rt0
                metrics["io_s"] = metrics["elapsed"]
                metrics["b_local"], metrics["b_rdma"], metrics["b_tcp"] = (
                    sb["local"],
                    sb["rdma"],
                    sb["tcp"],
                )
            return out
        finally:
            if sp is None and pool is not None:
                pool.close()

    def load_tensor(self, path, name, dt_out, copy_out=False, tensor_slice=None):
        dt0 = time.monotonic()
        try:
            o = self._open_shard(path)
            if o is None or name not in o[2]:
                if o is None:
                    self._record_direct(
                        self._lookup_miss_bucket(), 0, time.monotonic() - dt0
                    )
                return None
            m = o[2][name]
            dt, shape = _resolve_st_dtype(m["dtype"]), [int(d) for d in m["shape"]]
            b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
            contig = (
                _contiguous_dim0_slice(shape, dt, tensor_slice)
                if tensor_slice is not None
                else None
            )
            rm = {}
            if contig is not None:
                delta_b, sub_nbytes, sub_shape = contig
                if sub_nbytes == 0:
                    out = torch.empty(sub_shape, dtype=dt)
                    src_used = (
                        "local" if (o[0].chunks and o[0].chunks[0].is_local) else "rdma"
                    )
                    self._record_direct(src_used, 0, time.monotonic() - dt0)
                else:
                    out = self._read_tensor(
                        o,
                        o[1] + b + delta_b,
                        sub_nbytes,
                        sub_shape,
                        dt,
                        "cpu",
                        metrics=rm,
                    )
                    if out is None:
                        self._record_direct("bypass", 0, time.monotonic() - dt0)
                        return None
                    self._record_direct(
                        rm["src"] if "src" in rm else "tcp",
                        sub_nbytes,
                        time.monotonic() - dt0,
                        rm,
                    )
            else:
                out = self._read_tensor(
                    o, o[1] + b, e - b, shape, dt, "cpu", metrics=rm
                )
                if out is None:
                    self._record_direct("bypass", 0, time.monotonic() - dt0)
                    return None
                self._record_direct(
                    rm["src"] if "src" in rm else "tcp",
                    e - b,
                    time.monotonic() - dt0,
                    rm,
                )
                if tensor_slice is not None:
                    out = out[tensor_slice].clone()
            if dt_out is not None and dt_out != dt:
                return out.to(dt_out)
            return out.clone() if copy_out else out
        except Exception as exc:
            self._record_direct("bypass", 0, time.monotonic() - dt0)
            logging.warning("ckpt_cache load fallback (%s:%s): %s", path, name, exc)
            return None

    def _iter_shard(self, o, dev, sp, filt, stacked, metrics=None):
        tgs = _plan_shard_targets(o[2], o[1], filt, stacked)
        chunks = o[0].chunks
        wcap, blk, need_align = len(sp.bufs[0]), DIGEST_BLOCK_BYTES, self._need_digest()
        align_plan = need_align or not sp.has_rdma
        srcs, shard_bytes, shard_tens, local_s, rdma_s, tcp_s, last_err = (
            set(),
            0,
            0,
            0.0,
            0.0,
            0.0,
            "",
        )
        src_b = {"local": 0, "rdma": 0, "tcp": 0}

        def _fits_batch(chunk, s0, s1):
            if s1 - s0 > wcap:
                return False
            if not align_plan and wcap >= 2 * blk:
                ta0 = (s0 // blk) * blk
                ta1 = min(chunk.length, ((s1 + blk - 1) // blk) * blk)
                return ta1 - ta0 <= wcap
            return True

        ops, idx = [], 0
        while idx < len(tgs):
            off0, sz0 = tgs[idx][1], tgs[idx][2]
            c = _containing_chunk(chunks, off0, sz0) if sz0 > 0 else None
            if c is not None and not c.is_local and sz0 > 0:
                r0 = off0 - c.offset
                if align_plan:
                    a0 = (r0 // blk) * blk
                    a1 = min(c.length, ((r0 + sz0 + blk - 1) // blk) * blk)
                else:
                    a0, a1 = r0, r0 + sz0
                if 0 <= r0 and _fits_batch(c, a0, a1):
                    ce, ei = r0 + sz0, idx + 1
                    while ei < len(tgs):
                        no, ns = tgs[ei][1], tgs[ei][2]
                        nr = no - c.offset
                        na1 = (
                            min(c.length, ((nr + ns + blk - 1) // blk) * blk)
                            if align_plan
                            else (nr + ns)
                        )
                        if ns > 0 and (
                            nr < a0
                            or no + ns > c.offset + c.length
                            or nr - ce > _COALESCE_GAP_BYTES
                            or not _fits_batch(c, a0, na1)
                        ):
                            break
                        if ns > 0:
                            a1, ce = max(a1, na1), max(ce, nr + ns)
                        ei += 1
                    ops.append(("batch", c, a0, a1, tgs[idx:ei]))
                    idx = ei
                    continue
            ops.append(("single", tgs[idx]))
            idx += 1

        def _fetch_batch(c, a0, a1, slot):
            rs, ts = 0.0, 0.0
            if sp.has_rdma:
                tr0 = time.monotonic()
                ok = self._client.read_remote_range_rdma(
                    c, o[0], a0, a1 - a0, lambda _s=slot: sp.slot_mr(_s), _noop
                )
                rs = time.monotonic() - tr0
                if ok:
                    return True, a0, "rdma", rs, 0.0, ""
            if not self._rdma_skip_tcp():
                ta0 = (a0 // blk) * blk
                ta1 = min(c.length, ((a1 + blk - 1) // blk) * blk)
                if ta1 - ta0 <= wcap:
                    tt0 = time.monotonic()
                    ok = self._client.stream_remote_range(
                        c, o[0], ta0, ta1 - ta0, lambda _s=slot: sp.slot_mv(_s), _noop
                    )
                    ts = time.monotonic() - tt0
                    if ok:
                        return True, ta0, "tcp", rs, ts, ""
            try:
                st = self._client.last_rdma_status()
            except AttributeError:
                st = ""
            return False, a0, "", rs, ts, st or "tcp_fail"

        def _consume_run(run):
            nonlocal rdma_s, tcp_s, shard_bytes, shard_tens, last_err
            if not (sp.has_rdma and len(sp.bufs) >= 2 and len(run) >= 2):
                for _tag, c, a0, a1, batch in run:
                    slot = sp._next()
                    ok, base_off, src_u, rs, ts, err = _fetch_batch(c, a0, a1, slot)
                    rdma_s += rs
                    tcp_s += ts
                    if not ok:
                        sp.mark_slot(slot)
                        last_err = err
                        raise RuntimeError(
                            f"remote coalesced read failed ({err}) for {batch[0][0]}"
                        )
                    srcs.add(src_u)
                    src_b[src_u] += sum(t[2] for t in batch)
                    try:
                        for nm, off, sz, dt, oshp in batch:
                            out = torch.empty(oshp, dtype=dt, device=dev)
                            if sz > 0:
                                sp.copy_from_slot(
                                    slot, _u8(out), (off - c.offset) - base_off, sz
                                )
                            shard_bytes += sz
                            shard_tens += 1
                            yield nm, out
                    finally:
                        sp.mark_slot(slot)
                return
            pipe = _SlotPipe(len(sp.bufs))

            def _produce():
                slot = None
                cur_batch = run[0][4]
                try:
                    if sp.is_cuda and sp.device.index is not None:
                        torch.cuda.set_device(sp.device)
                    for _tag, c, a0, a1, batch in run:
                        cur_batch = batch
                        slot = pipe.acquire_free()
                        if slot is None:
                            return
                        if sp.is_cuda:
                            sp.sync_slot(slot)
                        ok, base_off, src_u, rs, ts, err = _fetch_batch(c, a0, a1, slot)
                        if not ok:
                            pipe.release_free(slot)
                            slot = None
                            pipe.put_ready((False, -1, 0, 0, "", rs, ts, batch, err))
                            return
                        s, slot = slot, None
                        pipe.put_ready(
                            (True, s, c.offset, base_off, src_u, rs, ts, batch, "")
                        )
                except BaseException as exc:
                    if slot is not None:
                        pipe.release_free(slot)
                        slot = None
                    pipe.put_ready((False, -1, 0, 0, "", 0.0, 0.0, cur_batch, str(exc)))
                finally:
                    pipe.put_ready(None)

            pf = threading.Thread(target=_produce, name="ckpt_prefetch", daemon=True)
            pf.start()
            done = 0
            try:
                while True:
                    item = pipe.get_ready()
                    if item is None:
                        break
                    ok, slot, chunk_off, base_off, src_u, rs, ts, batch, err = item
                    rdma_s += rs
                    tcp_s += ts
                    if not ok:
                        last_err = err
                        raise RuntimeError(
                            f"remote coalesced read failed ({err}) for {batch[0][0]}"
                        )
                    srcs.add(src_u)
                    src_b[src_u] += sum(t[2] for t in batch)
                    try:
                        for nm, off, sz, dt, oshp in batch:
                            out = torch.empty(oshp, dtype=dt, device=dev)
                            if sz > 0:
                                sp.copy_from_slot(
                                    slot, _u8(out), (off - chunk_off) - base_off, sz
                                )
                            shard_bytes += sz
                            shard_tens += 1
                            yield nm, out
                    finally:
                        sp.mark_slot(slot)
                        pipe.release_free(slot)
                    done += 1
                if done != len(run):
                    last_err = "prefetch_truncated"
                    raise RuntimeError(
                        f"remote coalesced prefetch exited early ({done}/{len(run)})"
                    )
            finally:
                pipe.close()
                pf.join()

        try:
            oi = 0
            while oi < len(ops):
                if ops[oi][0] == "batch":
                    oe = oi + 1
                    while oe < len(ops) and ops[oe][0] == "batch":
                        oe += 1
                    yield from _consume_run(ops[oi:oe])
                    oi = oe
                    continue
                nm, off, sz, dt, oshp = ops[oi][1]
                rm = {}
                out = self._read_tensor(o, off, sz, oshp, dt, dev, sp, metrics=rm)
                if out is None:
                    raise RuntimeError(f"range read failed for {nm}")
                src_used = rm["src"] if "src" in rm else "local"
                el = rm["elapsed"] if "elapsed" in rm else 0.0
                srcs.add(src_used)
                for k in ("local", "rdma", "tcp"):
                    src_b[k] += rm["b_" + k] if ("b_" + k) in rm else 0
                if src_used == "local":
                    local_s += el
                elif src_used == "rdma":
                    rdma_s += el
                else:
                    tcp_s += el
                shard_bytes += sz
                shard_tens += 1
                yield nm, out
                oi += 1
        finally:
            if metrics is not None:
                metrics["srcs"] = srcs
                metrics["bytes"] = shard_bytes
                metrics["tensors"] = shard_tens
                metrics["local_s"] = local_s
                metrics["rdma_s"] = rdma_s
                metrics["tcp_s"] = tcp_s
                metrics["b_local"] = src_b["local"]
                metrics["b_rdma"] = src_b["rdma"]
                metrics["b_tcp"] = src_b["tcp"]
                metrics["empty"] = len(tgs) == 0
                metrics["last_err"] = last_err

    def load_file_tensors(self, path, device):
        dt0 = time.monotonic()
        try:
            self._bind_gpu_numa(torch.device(device))
            sp_ref = [None, device]
            try:
                o = self._open_shard(path, sp_ref=sp_ref)
            except BaseException:
                if sp_ref[0] is not None:
                    sp_ref[0].close()
                raise
            if o is None:
                self._record_direct(
                    self._lookup_miss_bucket(), 0, time.monotonic() - dt0
                )
                if sp_ref[0] is not None:
                    sp_ref[0].close()
                return None
            sp = (
                sp_ref[0]
                if sp_ref[0] is not None
                else _StreamPool(device, self._client.rdma_context_ptrs())
            )
            sm = {}
            try:
                res = dict(self._iter_shard(o, device, sp, None, {}, metrics=sm))
                srcs = sm["srcs"] if "srcs" in sm else set()
                kind = (
                    "rdma" if "rdma" in srcs else ("tcp" if "tcp" in srcs else "local")
                )
                self._record_direct(
                    kind,
                    sm["bytes"] if "bytes" in sm else 0,
                    time.monotonic() - dt0,
                    {
                        "src": kind,
                        "local_s": sm["local_s"] if "local_s" in sm else 0.0,
                        "rdma_s": sm["rdma_s"] if "rdma_s" in sm else 0.0,
                        "tcp_s": sm["tcp_s"] if "tcp_s" in sm else 0.0,
                        "b_local": sm["b_local"] if "b_local" in sm else 0,
                        "b_rdma": sm["b_rdma"] if "b_rdma" in sm else 0,
                        "b_tcp": sm["b_tcp"] if "b_tcp" in sm else 0,
                    },
                )
                return res
            finally:
                sp.sync_all()
                sp.close()
        except Exception as exc:
            self._record_direct("bypass", 0, time.monotonic() - dt0)
            logging.warning("ckpt_cache load_file_tensors fail (%s): %s", path, exc)
            return None

    def iter_safetensors(
        self, files, device, local_copyout_filter=None, stacked_key_config=None
    ):
        dev, stacked, filt, file_list = (
            torch.device(device),
            stacked_key_config or {},
            local_copyout_filter,
            list(files),
        )
        self._bind_gpu_numa(dev)
        stats = {
            "files_total": len(file_list),
            "local": 0,
            "rdma": 0,
            "tcp": 0,
            "fallback": 0,
            "fb_cd": 0,
            "miss_cold": 0,
            "miss_tmo": 0,
            "miss_bypass": 0,
            "miss_unavail": 0,
            "empty": 0,
            "tensors": 0,
            "b_local": 0,
            "b_rdma": 0,
            "b_tcp": 0,
            "b_fb": 0,
            "lookup_s": 0.0,
            "hdr_s": 0.0,
            "local_s": 0.0,
            "rdma_s": 0.0,
            "tcp_s": 0.0,
            "fb_s": 0.0,
            "slowest": [],
        }
        fb_state = [None, None, None]
        eff_hot, eff_pw = self._hot_only, self._prewarm_on_miss
        try:
            cluster_cap, _cfree, _cnodes, _lmax = self._client.cluster_capacity()
        except AttributeError:
            cluster_cap = 0
        eff_model_b = self._resolve_model_bytes(file_list)
        if cluster_cap > 0 and eff_model_b > int(cluster_cap * self._oversize_ratio):
            eff_hot, eff_pw = True, False
            logging.info(
                "ckpt_cache oversized model guard: model=%.2fGiB > %.0f%% of cluster=%.2fGiB; hot_only=True",
                eff_model_b / (1 << 30),
                self._oversize_ratio * 100.0,
                cluster_cap / (1 << 30),
            )

        def _fb_io():
            if fb_state[0] is None:
                fb_state[0] = ThreadPoolExecutor(
                    _FB_WORKERS, thread_name_prefix="ckpt_fb_io"
                )
                mm = mmap.mmap(-1, _FB_SPAN_BYTES + 2 * _DIRECT_ALIGN)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    buf = torch.frombuffer(mm, dtype=torch.uint8)
                assert buf.data_ptr() % _DIRECT_ALIGN == 0
                fb_state[1], fb_state[2] = mm, buf
            return fb_state[0], fb_state[2]

        def _record_slow(path, source, elapsed_s, nbytes, ntensors):
            bn = os.path.basename(path)
            if elapsed_s > 30.0:
                logging.warning(
                    "ckpt_cache slow shard=%s source=%s elapsed=%.1fs size=%.1fMiB tensors=%d",
                    bn,
                    source,
                    elapsed_s,
                    nbytes / (1 << 20),
                    ntensors,
                )
            stats["slowest"].append((elapsed_s, bn, source, nbytes / (1 << 20)))
            stats["slowest"].sort(key=lambda x: x[0], reverse=True)
            if len(stats["slowest"]) > 3:
                del stats["slowest"][3:]

        def _fallback_pread(path, tgs, yielded, fb_tot):
            pool, fb_buf = _fb_io()
            fb_ptr, fd, direct = fb_buf.data_ptr(), -1, False
            all_direct, idx = True, 0
            fd, direct = _open_direct_or_buffered(path)
            all_direct = direct
            try:
                while idx < len(tgs):
                    nm0, off0, sz0, dt0, oshp0 = tgs[idx]
                    if nm0 in yielded:
                        idx += 1
                        continue
                    if sz0 == 0:
                        fb_tot[1] += 1
                        yielded.add(nm0)
                        yield nm0, torch.empty(oshp0, dtype=dt0, device=dev)
                        idx += 1
                        continue
                    if sz0 > _FB_SPAN_BYTES:
                        out = torch.empty(oshp0, dtype=dt0, device=dev)
                        dst, pos = _u8(out), 0
                        while pos < sz0:
                            take = min(_FB_SPAN_BYTES, sz0 - pos)
                            lead, used_d = _pread_span_parallel(
                                pool, fd, direct, path, fb_ptr, off0 + pos, take
                            )
                            all_direct = all_direct and used_d
                            dst[pos : pos + take].copy_(fb_buf[lead : lead + take])
                            pos += take
                        fb_tot[0] += sz0
                        fb_tot[1] += 1
                        yielded.add(nm0)
                        yield nm0, out
                        idx += 1
                        continue
                    span_end, ei = off0 + sz0, idx + 1
                    while ei < len(tgs):
                        _nm, no, ns, _dt, _shp = tgs[ei]
                        if ns == 0:
                            ei += 1
                            continue
                        if (
                            no < off0
                            or no - span_end > _FB_GAP_BYTES
                            or (no + ns) - off0 > _FB_SPAN_BYTES
                        ):
                            break
                        span_end = max(span_end, no + ns)
                        ei += 1
                    lead, used_d = _pread_span_parallel(
                        pool, fd, direct, path, fb_ptr, off0, span_end - off0
                    )
                    all_direct = all_direct and used_d
                    for nm, off, sz, dt, oshp in tgs[idx:ei]:
                        if nm in yielded:
                            continue
                        out = torch.empty(oshp, dtype=dt, device=dev)
                        if sz > 0:
                            rel_off = lead + (off - off0)
                            _u8(out).copy_(fb_buf[rel_off : rel_off + sz])
                        fb_tot[0] += sz
                        fb_tot[1] += 1
                        yielded.add(nm)
                        yield nm, out
                    idx = ei
            finally:
                if fd >= 0:
                    os.close(fd)
            return "fallback_pread(direct)" if all_direct else "fallback_pread(buf)"

        def _fallback(path, yielded, hdr_info=None):
            fb0, fb_tot, fb_src = time.monotonic(), [0, 0], "fallback"
            tgs, keys = None, None
            if hdr_info is None:
                try:
                    hdr_info = _read_local_header(path)
                except Exception:
                    hdr_info = None
            if hdr_info is not None:
                data_base, hdr = hdr_info
                tgs = _plan_shard_targets(hdr, data_base, filt, stacked, skip=yielded)
                if not tgs:
                    return
                total_sz = sum(t[2] for t in tgs)
                if total_sz >= _FB_PREAD_THRESHOLD:
                    try:
                        fb_src = yield from _fallback_pread(path, tgs, yielded, fb_tot)
                        el = time.monotonic() - fb0
                        stats["fallback"] += 1
                        stats["b_fb"] += fb_tot[0]
                        stats["fb_s"] += el
                        stats["tensors"] += fb_tot[1]
                        _record_slow(path, fb_src, el, fb_tot[0], fb_tot[1])
                        return
                    except (OSError, EOFError, ValueError) as exc:
                        logging.warning(
                            "ckpt_cache fallback_pread err (%s), falling back to safe_open: %s",
                            os.path.basename(path),
                            exc,
                        )
                keys = [
                    k
                    for k, _ in sorted(
                        ((k, v) for k, v in hdr.items() if k != "__metadata__"),
                        key=lambda kv: int(kv[1]["data_offsets"][0]),
                    )
                ]
            with safe_open(path, framework="pt", device="cpu") as f:
                if keys is None:
                    keys = list(f.keys())
                for k in keys:
                    if k in stacked:
                        sl = f.get_slice(k)
                        for i in range(sl.get_shape()[0]):
                            nm = stacked[k].format(expert_id=i)
                            if nm not in yielded and (filt is None or filt(nm)):
                                t = sl[i].to(dev)
                                fb_tot[0] += t.numel() * t.element_size()
                                fb_tot[1] += 1
                                yielded.add(nm)
                                yield nm, t
                    elif k not in yielded and (filt is None or filt(k)):
                        t = f.get_tensor(k).to(dev)
                        fb_tot[0] += t.numel() * t.element_size()
                        fb_tot[1] += 1
                        yielded.add(k)
                        yield k, t
            el = time.monotonic() - fb0
            stats["fallback"] += 1
            stats["b_fb"] += fb_tot[0]
            stats["fb_s"] += el
            stats["tensors"] += fb_tot[1]
            _record_slow(path, fb_src, el, fb_tot[0], fb_tot[1])

        def _it():
            nonlocal eff_hot, eff_pw
            sp = None
            sp_ref = [None, dev]
            it0 = time.monotonic()
            try:
                for path in file_list:
                    yielded = set()
                    t_open = time.monotonic()
                    o = self._open_shard(
                        path, hot_only=eff_hot, prewarm=eff_pw, sp_ref=sp_ref
                    )
                    try:
                        l_s = float(self._tls.lookup_s)
                        h_s = float(self._tls.hdr_s)
                    except AttributeError:
                        l_s, h_s = time.monotonic() - t_open, 0.0
                    stats["lookup_s"] += l_s
                    stats["hdr_s"] += h_s
                    if o is None:
                        mb = self._lookup_miss_bucket()
                        stats[f"miss_{mb}"] += 1
                        if not eff_hot and (
                            mb == "tmo"
                            or (
                                mb == "bypass"
                                and self._client_bypass_reason()
                                == "host_mem_high_watermark"
                            )
                        ):
                            eff_hot, eff_pw = True, False
                            logging.warning(
                                "ckpt_cache congestion escalation: switching remaining shards to hot_only=True (reason=%s)",
                                self._client_bypass_reason() or mb,
                            )
                        yield from _fallback(path, yielded)
                        continue
                    sp = (
                        sp_ref[0]
                        if sp_ref[0] is not None
                        else (sp or _StreamPool(dev, self._client.rdma_context_ptrs()))
                    )
                    sp_ref[0] = sp
                    failed, hdr_info = False, (o[1], o[2])
                    sm = {}
                    sh0 = time.monotonic()
                    try:
                        for nm, t in self._iter_shard(
                            o, dev, sp, filt, stacked, metrics=sm
                        ):
                            yielded.add(nm)
                            yield nm, t
                    except Exception as exc:
                        logging.warning(
                            "ckpt_cache iter fallback on %s (elapsed=%.2fs): %s",
                            path,
                            time.monotonic() - sh0,
                            exc,
                        )
                        failed = True
                    finally:
                        sp.sync_all()
                        self.close_file(path)
                    sh_el = time.monotonic() - sh0
                    sh_b = sm["bytes"] if "bytes" in sm else 0
                    sh_t = sm["tensors"] if "tensors" in sm else 0
                    srcs = sm["srcs"] if "srcs" in sm else set()
                    stats["local_s"] += sm["local_s"] if "local_s" in sm else 0.0
                    stats["rdma_s"] += sm["rdma_s"] if "rdma_s" in sm else 0.0
                    stats["tcp_s"] += sm["tcp_s"] if "tcp_s" in sm else 0.0
                    if not failed:
                        stats["tensors"] += sh_t
                        if sm["empty"] if "empty" in sm else False:
                            stats["empty"] += 1
                            src_lbl = "empty"
                        elif "rdma" in srcs:
                            stats["rdma"] += 1
                            src_lbl = "rdma"
                        elif "tcp" in srcs:
                            stats["tcp"] += 1
                            src_lbl = "tcp"
                        else:
                            stats["local"] += 1
                            src_lbl = "local"
                        stats["b_local"] += sm["b_local"] if "b_local" in sm else 0
                        stats["b_rdma"] += sm["b_rdma"] if "b_rdma" in sm else 0
                        stats["b_tcp"] += sm["b_tcp"] if "b_tcp" in sm else 0
                        _record_slow(path, src_lbl, sh_el, sh_b, sh_t)
                    if failed:
                        cd_hit = (
                            sm["last_err"] if "last_err" in sm else ""
                        ) == "cooldown"
                        if not cd_hit:
                            try:
                                cd_hit = self._client.last_rdma_status() == "cooldown"
                            except AttributeError:
                                cd_hit = False
                        if cd_hit:
                            stats["fb_cd"] += 1
                        yield from _fallback(path, yielded, hdr_info=hdr_info)
            finally:
                if sp_ref[0] is not None:
                    sp_ref[0].close()
                elif sp is not None:
                    sp.close()
                if fb_state[0] is not None:
                    fb_state[0].shutdown(wait=True)
                    fb_state[0] = None
                if fb_state[2] is not None:
                    buf = fb_state[2]
                    fb_state[2] = None
                    del buf
                if fb_state[1] is not None:
                    fb_state[1].close()
                    fb_state[1] = None
                total_el = time.monotonic() - it0
                total_b = (
                    stats["b_local"] + stats["b_rdma"] + stats["b_tcp"] + stats["b_fb"]
                )
                misses = (
                    stats["miss_cold"]
                    + stats["miss_tmo"]
                    + stats["miss_bypass"]
                    + stats["miss_unavail"]
                )
                slow_str = ", ".join(
                    f"{bn}:{el:.1f}s({src},{mib:.0f}MiB)"
                    for el, bn, src, mib in stats["slowest"]
                )
                logging.info(
                    "ckpt_cache iter summary: files=%d (local=%d rdma=%d tcp=%d fallback=%d[cd=%d] miss=%d[cold=%d,tmo=%d,bypass=%d,unavail=%d] empty=%d) tensors=%d bytes=%.2fGiB (local=%.2f rdma=%.2f tcp=%.2f fb=%.2f) elapsed=%.2fs (lookup=%.2f hdr=%.2f local=%.2f rdma=%.2f tcp=%.2f fb=%.2f) slowest=[%s]",
                    stats["files_total"],
                    stats["local"],
                    stats["rdma"],
                    stats["tcp"],
                    stats["fallback"],
                    stats["fb_cd"],
                    misses,
                    stats["miss_cold"],
                    stats["miss_tmo"],
                    stats["miss_bypass"],
                    stats["miss_unavail"],
                    stats["empty"],
                    stats["tensors"],
                    total_b / (1 << 30),
                    stats["b_local"] / (1 << 30),
                    stats["b_rdma"] / (1 << 30),
                    stats["b_tcp"] / (1 << 30),
                    stats["b_fb"] / (1 << 30),
                    total_el,
                    stats["lookup_s"],
                    stats["hdr_s"],
                    stats["local_s"],
                    stats["rdma_s"],
                    stats["tcp_s"],
                    stats["fb_s"],
                    slow_str,
                )

        return _it()
