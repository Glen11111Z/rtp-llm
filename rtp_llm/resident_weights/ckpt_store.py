"""Pure-stdlib Host-RAM memfd pool, HRW sharding daemon, and fail-open client."""

import argparse
import base64
import ctypes
import errno
import fcntl
import hashlib
import hmac
import json
import logging
import math
import mmap
import os
import secrets
import signal
import socket
import stat
import struct
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from . import ckpt_rdma, store

PROTOCOL_VERSION, FRAME_MAGIC = 2, b"RCPC"
_HDR = struct.Struct("!4sI")
DEFAULT_SOCKET, DEFAULT_PORT = "rtp_llm_ckpt_cache", 61234
DIGEST_BLOCK_BYTES, MAX_HEADER_BYTES = 1 << 20, 16 << 20
DEFAULT_SUBCHUNK_BYTES, _MAX_CHUNKS_PER_FILE = 512 << 20, 128
CONNECT_TIMEOUT_S, DEFAULT_RPC_TIMEOUT_S, UNAVAILABLE_COOLDOWN_S = 0.1, 60.0, 60.0
PEER_TIMEOUT_COOLDOWN_S, PEER_TIMEOUT_MAX_COOLDOWN_S = 180.0, 600.0
PEER_PROBE_TIMEOUT_S, LOCAL_LOOKUP_FAST_TIMEOUT_S = 15.0, 10.0
_PARALLEL_FILL_THRESHOLD, _PARALLEL_FILL_STRIPE = 64 << 20, 16 << 20
HEARTBEAT_INTERVAL_S, PEER_DEAD_TIMEOUT_S = 5.0, 15.0
_MAX_LIVE_PEERS, _AUTH_MAX_SKEW_S, _STATS_INTERVAL_S = 1024, 60.0, 60.0
_INV_LOG_MAX, _PREWARM_WORKERS, _PREWARM_MAX_PENDING = 4096, 4, 64
_MAX_CONCURRENT_FILLS, _FILL_WAIT_S, _MEM_SAMPLE_TTL_S = 16, 5.0, 0.5
_RDMA_TEMP_FALLBACK_S = 30.0
_REDIS_PREFIX, _SEALS = "ckpt_cache:pool:", 0x000F
_STAT_KEYS = (
    "local_hits remote_hits rdma_hits rdma_bytes cold_fills"
    " bypasses evictions dedup_evictions prewarms"
)
_DIRECT_ALIGN = 4096
_O_DIRECT = os.O_DIRECT if "O_DIRECT" in os.__dict__ else 0o40000
_DIRECT_FALLBACK_ERRNOS = frozenset(
    {
        errno.EINVAL,
        errno.EOPNOTSUPP,
        errno.EPERM,
        errno.ENOTSUP,
        errno.ENOSYS,
        errno.ENXIO,
        errno.EFAULT,
    }
)
_FADVISE_OK = "posix_fadvise" in os.__dict__ and "POSIX_FADV_DONTNEED" in os.__dict__
_MEMFD = ctypes.CDLL(None, use_errno=True).memfd_create
_MEMFD.argtypes, _MEMFD.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
_LIBC_PREAD, _LIBC_LOCK = None, threading.Lock()
_FILL_POOL_LOCK, _FILL_POOL_REF = threading.Lock(), [None]
_FILL_TLS = threading.local()

_opt = lambda m, k, d=None: m[k] if k in m else d
_norm_ip = lambda a: a.strip()[7:] if a.strip().startswith("::ffff:") else a.strip()


def _destroy_qps(qps):
    for q in dict.fromkeys(q for q in qps if q):
        ckpt_rdma.qp_destroy(q)


close_fds = lambda fds: store._close([fd for fd in fds if fd >= 0])


def _qclose(obj):
    if obj is not None:
        try:
            obj.close()
        except Exception:
            pass


def _lazy_pool(lock, cur, div, pfx, cap=16):
    with lock:
        if cur[0] is None:
            w = min(cap, max(4, (os.cpu_count() or 4) // div))
            cur[0] = ThreadPoolExecutor(w, thread_name_prefix=pfx)
        return cur[0]


def _shutdown_pool(lock, ref):
    with lock:
        pool, ref[0] = ref[0], None
    if pool is not None:
        pool.shutdown(wait=True)


class CkptCacheError(RuntimeError):
    """Protocol or framing error inside ckpt_store."""


def make_peer(
    pid, host, port, max_b, used_b, free_b, epoch=0, inv_ver=0, caps=(), avail_cap=None
):
    mb = max(0, int(max_b))
    ac = mb if avail_cap is None else max(0, int(avail_cap))
    return {
        "peer_id": str(pid),
        "host": str(host),
        "port": int(port),
        "max_bytes": mb,
        "used_bytes": max(0, int(used_b)),
        "free_bytes": max(0, int(free_b)),
        "avail_cap": ac,
        "epoch": int(epoch),
        "inv_ver": max(0, int(inv_ver)),
        "caps": list(caps),
    }


@dataclass
class ChunkRef:
    chunk_key: str
    offset: int
    length: int
    fd: int = -1
    host: str = ""
    port: int = 0
    index: int = 0
    is_local = property(lambda s: s.fd >= 0)


@dataclass
class ShardPlan:
    file_key: str
    path: str
    mtime_ns: int
    size_bytes: int
    chunks: list
    hot_only: bool = False
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self):
        if not self._closed:
            self._closed = True
            close_fds([c.fd for c in self.chunks if c.is_local])
            for c in self.chunks:
                c.fd = -1

    __enter__ = lambda s: s
    __exit__ = lambda s, *_a: s.close()
    __del__ = close


def _destroy_mr(rec):
    [ckpt_rdma.dereg_mr(mp) for mp, _ in rec[3].values()]
    rec[3].clear()
    if rec[1]:
        ckpt_rdma.munmap(rec[1], rec[2])
        rec[1] = 0
    close_fds((rec[0],))
    rec[0] = -1


def recv_into_exact(sock, mv):
    pos = 0
    while pos < len(mv):
        n = sock.recv_into(mv[pos:])
        if n <= 0:
            raise EOFError(f"unexpected EOF after {pos}/{len(mv)} bytes")
        pos += n


def _frame_mac(hdr, tok):
    b = {k: hdr[k] for k in hdr if k != "auth"}
    raw = json.dumps(b, separators=(",", ":"), sort_keys=True).encode()
    return hmac.new(tok.encode(), raw, hashlib.sha256).hexdigest()


def _sign_frame(hdr, tok):
    if not tok:
        return hdr
    s = {**hdr, "protocol": PROTOCOL_VERSION, "auth_ts": time.time()}
    s["auth_nonce"] = secrets.token_hex(16)
    s["auth"] = _frame_mac(s, tok)
    return s


def _verify_frame(hdr, tok):
    if not tok or type(hdr) is not dict or _opt(hdr, "protocol") != PROTOCOL_VERSION:
        return False
    if not all(k in hdr for k in ("auth", "auth_ts", "auth_nonce")):
        return False
    try:
        skew = abs(time.time() - float(hdr["auth_ts"]))
    except (TypeError, ValueError):
        return False
    return skew <= _AUTH_MAX_SKEW_S and hmac.compare_digest(
        _frame_mac(hdr, tok), str(hdr["auth"])
    )


def write_tcp_frame(sock, hdr, payload=b"", token=""):
    plen = len(payload) if payload else int(_opt(hdr, "payload_len", 0))
    out = _sign_frame({**hdr, "payload_len": plen}, token)
    body = json.dumps(out, separators=(",", ":"), sort_keys=True).encode()
    if len(body) > MAX_HEADER_BYTES:
        raise CkptCacheError(f"header too large: {len(body)}")
    pkt = _HDR.pack(FRAME_MAGIC, len(body)) + body
    sock.sendall(pkt + payload if payload else pkt)


def read_tcp_header(sock, token=""):
    magic, hlen = _HDR.unpack(store._recv_exact(sock, _HDR.size))
    if magic != FRAME_MAGIC or not (0 < hlen <= MAX_HEADER_BYTES):
        raise CkptCacheError(f"invalid frame: {magic!r}, {hlen}")
    hdr = json.loads(store._recv_exact(sock, hlen).decode())
    plen = int(_opt(hdr, "payload_len", 0)) if type(hdr) is dict else -1
    if plen < 0:
        raise CkptCacheError(f"invalid payload_len: {plen}")
    if token and not _verify_frame(hdr, token):
        raise CkptCacheError("invalid frame authentication")
    return hdr, plen


def read_tcp_frame(sock, token=""):
    hdr, plen = read_tcp_header(sock, token=token)
    return hdr, (store._recv_exact(sock, plen) if plen else b"")


def _validate_path_in_roots(path, roots):
    if not path or not roots:
        return None
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return None
    if not real.endswith(".safetensors"):
        return None
    for root in roots:
        try:
            if os.path.commonpath([root, real]) == root:
                return real
        except ValueError:
            pass
    return None


def _hash_blocks(mv, total, blk, fkey, pool=None):
    if total <= 0 or blk <= 0 or not fkey:
        return b""
    key, nb = hashlib.sha256(fkey.encode()).digest(), (total + blk - 1) // blk

    def _sl(b0, b1):
        out = bytearray()
        for i in range(b0, b1):
            c = mv[i * blk : min((i + 1) * blk, total)]
            out.extend(hashlib.blake2b(c, digest_size=16, key=key).digest())
        return bytes(out)

    w = 1 if (pool is None or nb < 4) else max(1, min(pool._max_workers, nb))
    if w <= 1:
        return _sl(0, nb)
    q, r, futs, cur = *divmod(nb, w), [], 0
    for i in range(w):
        step = q + (1 if i < r else 0)
        futs.append(pool.submit(_sl, cur, cur + step))
        cur += step
    return b"".join(f.result() for f in futs)


def _align_blocks(rel, ln, rlen, blk, digs):
    cnt = (rlen + blk - 1) // blk if rlen and blk > 0 else 0
    if rel < 0 or ln < 0 or rel + ln > rlen or blk <= 0 or len(digs) != cnt * 16:
        return None
    if not ln:
        return 0, 0
    return (rel // blk) * blk, min(rlen, ((rel + ln + blk - 1) // blk) * blk)


def stat_file_identity(path):
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        ok = stat.S_ISREG(st.st_mode)
        return (real, st.st_mtime_ns, st.st_size) if ok else None
    except OSError:
        return None


def make_file_key(realpath, mtime_ns, size_bytes):
    return hashlib.sha256(f"{realpath}:{mtime_ns}:{size_bytes}".encode()).hexdigest()


def make_chunk_key(fkey, idx, off, ln, total_sz):
    if idx == 0 and off == 0 and ln == total_sz:
        return f"{fkey}:0"
    return f"{fkey}:{idx}:{off}:{ln}"


def compute_chunk_layout(sz, subchunk_bytes=DEFAULT_SUBCHUNK_BYTES):
    if sz <= 0:
        return []
    sub = int(subchunk_bytes or 0)
    if sub <= 0 or sz <= sub:
        return [(0, 0, sz)]
    blk = DIGEST_BLOCK_BYTES
    csz = max(blk, (sub // blk) * blk)
    if (sz + csz - 1) // csz > _MAX_CHUNKS_PER_FILE:
        min_csz = (sz + _MAX_CHUNKS_PER_FILE - 1) // _MAX_CHUNKS_PER_FILE
        csz = ((min_csz + blk - 1) // blk) * blk
    out, off, idx = [], 0, 0
    while off < sz:
        ln = min(csz, sz - off)
        out.append((idx, off, ln))
        off += ln
        idx += 1
    return out


def select_owner(key, peers, target_free):
    denom, best = max(1, target_free), None
    for p in peers:
        pid = str(p["peer_id"])
        dig = hashlib.blake2b(f"{pid}:{key}".encode(), digest_size=8).digest()
        h64 = struct.unpack("!Q", dig)[0]
        if target_free <= 0:
            w = 1.0
        else:
            mb = max(1, int(_opt(p, "max_bytes", 0)) or denom)
            ac = int(_opt(p, "avail_cap", -1))
            if ac < 0:
                ub = max(0, int(_opt(p, "used_bytes", 0)))
                fb = max(0, int(_opt(p, "free_bytes", 0)))
                ac = mb if (mb > 0 and ub >= mb) else min(mb, ub + fb)
            if ac <= 0:
                w = 0.01
            else:
                cap_f = min(1.0, max(0.0, ac) / mb)
                free_f = min(1.0, max(0, int(p["free_bytes"])) / denom)
                w = max(0.05, cap_f * (0.5 + 0.5 * free_f))
        rank = (w / -math.log(min((h64 + 1) / 2**64, 0.9999999999999999)), h64, pid)
        if best is None or rank > best[0]:
            best = (rank, p)
    return best[1] if best is not None else None


def _get_libc_pread():
    global _LIBC_PREAD
    with _LIBC_LOCK:
        if _LIBC_PREAD is None:
            lib = ctypes.CDLL("libc.so.6", use_errno=True)
            lib.pread.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_longlong,
            ]
            lib.pread.restype = ctypes.c_ssize_t
            _LIBC_PREAD = lib.pread
        return _LIBC_PREAD


def _drop_range_cache(fd, off, length):
    if not _FADVISE_OK or length <= 0:
        return
    try:
        os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _aligned_span(off, length, align=_DIRECT_ALIGN):
    start = off & ~(align - 1)
    lead = off - start
    return start, lead, ((lead + length + align - 1) // align) * align


def _pread_exact(fd, ptr, length, offset):
    pread = _get_libc_pread()
    got = 0
    while got < length:
        n = pread(fd, ptr + got, length - got, offset + got)
        if n == 0:
            break
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        got += int(n)
    return got


def _open_direct_or_buffered(path, extra_flags=0):
    try:
        return os.open(path, os.O_RDONLY | extra_flags | _O_DIRECT), True
    except OSError as exc:
        if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
            raise
        return os.open(path, os.O_RDONLY | extra_flags), False


def _fill_memfd_direct(sfd, direct, path, wfd, off, length):
    if length <= 0:
        _FILL_TLS.last_direct = False
        return
    aligned_len = ((length + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN) * _DIRECT_ALIGN
    os.ftruncate(wfd, aligned_len)
    mm = mmap.mmap(wfd, aligned_len, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    c_buf = None
    all_direct = False
    try:
        c_buf = ctypes.c_char.from_buffer(mm)
        base_ptr = ctypes.addressof(c_buf)
        can_direct = bool(
            direct and (off % _DIRECT_ALIGN == 0) and (base_ptr % _DIRECT_ALIGN == 0)
        )
        stripes = [
            (pos, min(_PARALLEL_FILL_STRIPE, length - pos))
            for pos in range(0, length, _PARALLEL_FILL_STRIPE)
        ]

        def _fill_stripe(item):
            pos, req_len = item
            if can_direct:
                rd_len = (
                    (req_len + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN
                ) * _DIRECT_ALIGN
                try:
                    got = _pread_exact(sfd, base_ptr + pos, rd_len, off + pos)
                    if got < req_len:
                        raise EOFError(f"unexpected EOF in {path}")
                    return True, req_len
                except OSError as exc:
                    if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
                        raise
                fb_fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
                try:
                    st_s, st_fb = os.fstat(sfd), os.fstat(fb_fd)
                    if (st_fb.st_dev, st_fb.st_ino) != (
                        st_s.st_dev,
                        st_s.st_ino,
                    ) or st_fb.st_size < off + pos + req_len:
                        raise EOFError(f"unexpected EOF in {path}")
                    got = _pread_exact(fb_fd, base_ptr + pos, req_len, off + pos)
                    if got != req_len:
                        raise EOFError(f"unexpected EOF in {path}")
                    _drop_range_cache(fb_fd, off + pos, req_len)
                finally:
                    os.close(fb_fd)
                return False, got
            got = _pread_exact(sfd, base_ptr + pos, req_len, off + pos)
            if got != req_len:
                raise EOFError(f"unexpected EOF in {path}")
            _drop_range_cache(sfd, off + pos, req_len)
            return False, got

        if len(stripes) > 1:
            pool = _lazy_pool(_FILL_POOL_LOCK, _FILL_POOL_REF, 2, "ckpt_fill", cap=32)
            futs = []
            try:
                for sp in stripes:
                    futs.append(pool.submit(_fill_stripe, sp))
            finally:
                if futs:
                    wait_futures(futs)
            results = [f.result() for f in futs]
        else:
            results = [_fill_stripe(stripes[0])]
        all_direct = all(d for d, _w in results)
        total_written = sum(w for _d, w in results)
        if total_written != length:
            raise EOFError(
                f"short memfd fill in {path}: expected {length}, got {total_written}"
            )
    finally:
        if c_buf is not None:
            del c_buf
        mm.close()
    if aligned_len != length:
        os.ftruncate(wfd, length)
    _FILL_TLS.last_direct = bool(all_direct)


def create_sealed_memfd_from_file(path, mt, sz, off, length):
    if off < 0 or length < 0 or off + length > sz:
        return None
    sfd = wfd = rfd = -1
    same = lambda: (lambda s: (s.st_mtime_ns, s.st_size) == (mt, sz))(os.fstat(sfd))
    try:
        sfd, direct = _open_direct_or_buffered(path, os.O_CLOEXEC)
        if not same():
            return None
        wfd = _MEMFD(b"rtp-ckpt-cache", 3)
        if wfd < 0:
            raise OSError(ctypes.get_errno(), "memfd_create")
        _fill_memfd_direct(sfd, direct, path, wfd, off, length)
        if not same():
            return None
        fcntl.fcntl(wfd, 1033, _SEALS)  # F_ADD_SEALS
        rfd = os.open(f"/proc/self/fd/{wfd}", os.O_RDONLY | os.O_CLOEXEC)
        ret, rfd = rfd, -1
        return ret
    except (OSError, EOFError) as exc:
        logging.warning("ckpt_store fill failed for %s: %s", path, exc)
        return None
    finally:
        close_fds((rfd, wfd, sfd))


def sample_host_memory(pool_used, pod_limit=0):
    pod_lim = max(0, int(pod_limit))
    try:
        total, avail = store._host_memory()
        if total > 0:
            lim = min(total, pod_lim) if pod_lim > 0 else total
            used = max(pool_used, lim - avail)
            if lim < total <= lim * 2:
                used = max(used, int(max(0, total - avail) * lim / total))
            return used, lim
    except Exception:
        pass
    return (pool_used, pod_lim) if pod_lim > 0 else (0, 0)


class MemfdPool:
    """Thread-safe Host-RAM LRU cache backed by sealed memfds and refcounted MRs."""

    def __init__(
        self,
        max_bytes,
        hi=0.80,
        lo=0.68,
        pod_lim=0,
        sample_fn=None,
        max_concurrent_fills=_MAX_CONCURRENT_FILLS,
        fill_wait_s=_FILL_WAIT_S,
    ):
        self._max_bytes = max(0, int(max_bytes))
        self._high_wm = max(0.1, min(0.99, float(hi)))
        self._low_wm = max(0.05, min(self._high_wm, float(lo)))
        self._sample = sample_fn or (lambda u: sample_host_memory(u, pod_lim))
        self._has_custom_sample = sample_fn is not None
        self._lock = threading.Lock()
        self._entries, self._rdma_mrs, self._mr_by_id = OrderedDict(), {}, {}
        self._deferred_mrs, self._inflight, self._reg_inflight = {}, {}, {}
        self._hp_ref, self._rp_ref = [None], [None]
        self._next_mr_id = 0
        self._evicted_bytes = 0
        self._deferred_bytes = 0
        self._inflight_bytes = 0
        self._mem_cache = None
        self._fill_sem = threading.Semaphore(max(1, int(max_concurrent_fills)))
        self._fill_wait_s = max(0.05, float(fill_wait_s))
        self._inv_ver, self._inv_log = 0, deque(maxlen=_INV_LOG_MAX)
        self._tls = threading.local()
        self._used, self._stats = 0, {k: 0 for k in _STAT_KEYS.split()}

    max_cache_bytes = property(lambda s: s._max_bytes)
    _hash_pool = property(lambda s: s._hp_ref[0])
    inventory_version = property(lambda s: s._inv_ver)

    def last_bypass_reason(self):
        try:
            return str(self._tls.last_bypass_reason)
        except AttributeError:
            return ""

    def has_key(self, key):
        with self._lock:
            return key in self._entries

    def list_keys(self):
        with self._lock:
            return list(self._entries.keys())

    def add_prewarm_stat(self):
        with self._lock:
            self._stats["prewarms"] += 1

    def _record_inv_locked(self, op, key):
        self._inv_ver += 1
        self._inv_log.append((self._inv_ver, op, key))

    def inventory_diff(self, since_ver=0):
        with self._lock:
            cur = self._inv_ver
            if since_ver == cur:
                return cur, cur, None, [], []
            if (
                not self._inv_log
                or since_ver is None
                or since_ver < 0
                or since_ver > cur
            ):
                return cur, cur, list(self._entries.keys()), [], []
            first_v = self._inv_log[0][0]
            if since_ver < first_v - 1:
                return cur, cur, list(self._entries.keys()), [], []
            state = {}
            for v, op, k in self._inv_log:
                if v > since_ver:
                    state[k] = op
            added = [k for k, op in state.items() if op == "+"]
            removed = [k for k, op in state.items() if op == "-"]
            return cur, since_ver, None, added, removed

    def _sample_cached(self, used):
        if self._has_custom_sample:
            return self._sample(used)
        now = time.monotonic()
        with self._lock:
            if self._mem_cache is not None:
                ts, c_used, c_hu, c_hl = self._mem_cache
                if now - ts <= _MEM_SAMPLE_TTL_S and abs(used - c_used) < (16 << 20):
                    return c_hu, c_hl
        hu, hl = self._sample(used)
        with self._lock:
            self._mem_cache = (time.monotonic(), used, hu, hl)
        return hu, hl

    def budget_snapshot(self):
        with self._lock:
            cap, used = self._max_bytes, self._used
            def_b, inf_b = self._deferred_bytes, self._inflight_bytes
        hu, hl = self._sample_cached(used + def_b)
        fc = max(0, cap - used - def_b - inf_b)
        if hl <= 0:
            return cap, used, fc
        return cap, used, min(fc, max(0, int(self._high_wm * hl) - hu - inf_b))

    def reclaimable_capacity(self):
        with self._lock:
            cap, used = self._max_bytes, self._used
            def_b, inf_b = self._deferred_bytes, self._inflight_bytes
        hu, hl = self._sample_cached(used + def_b)
        if hl <= 0:
            return max(0, cap - def_b - inf_b)
        non_cache = max(0, hu - used - def_b)
        return max(0, min(cap, int(self._high_wm * hl) - non_cache) - def_b - inf_b)

    def dup_for_read(self, key, is_remote=True, count_hit=True):
        with self._lock:
            ent = _opt(self._entries, key)
            if ent is None:
                return None
            self._entries.move_to_end(key)
            if count_hit:
                self._stats["remote_hits" if is_remote else "local_hits"] += 1
            return os.dup(ent[0]), ent[1]

    def get_block_digests(self, key):
        with self._lock:
            ent = _opt(self._entries, key)
            if ent is None:
                return None
            if ent[2] is not None:
                return (DIGEST_BLOCK_BYTES, ent[2], int(ent[1]))
            ln, fk = int(ent[1]), str(ent[3])
            try:
                dup_fd = os.dup(ent[0])
            except OSError:
                return None
        hp = (
            _lazy_pool(self._lock, self._hp_ref, 4, "ckpt_hash")
            if ln >= DIGEST_BLOCK_BYTES * 4
            else None
        )
        digs = b""
        try:
            if ln > 0:
                with mmap.mmap(
                    dup_fd, ln, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ
                ) as mm, memoryview(mm) as mv:
                    digs = _hash_blocks(mv, ln, DIGEST_BLOCK_BYTES, fk, hp)
        finally:
            close_fds((dup_fd,))
        with self._lock:
            cur = _opt(self._entries, key)
            if cur is ent and cur[2] is None:
                cur[2] = digs
            return (DIGEST_BLOCK_BYTES, cur[2] if cur is ent else digs, ln)

    def _retire_mr_locked(self, rec, garbage):
        if rec is None:
            return
        if rec[4] > 0:
            rec[5] = True
            if rec[7] not in self._deferred_mrs:
                self._deferred_bytes += int(rec[2])
            self._deferred_mrs[rec[7]] = rec
        else:
            self._mr_by_id.pop(rec[7], None)
            if rec[7] in self._deferred_mrs:
                self._deferred_bytes = max(0, self._deferred_bytes - int(rec[2]))
                self._deferred_mrs.pop(rec[7], None)
            garbage.append(rec)

    def _drop_entry_locked(self, key, ent, garbage):
        self._used -= ent[1]
        close_fds((ent[0],))
        self._record_inv_locked("-", key)
        self._retire_mr_locked(self._rdma_mrs.pop(key, None), garbage)

    def drop_if_unpinned(self, key):
        garbage = []
        with self._lock:
            ent = _opt(self._entries, key)
            if ent is None or key in self._inflight or key in self._reg_inflight:
                return False
            rec = _opt(self._rdma_mrs, key)
            if rec is not None and rec[4] > 0:
                return False
            self._entries.pop(key, None)
            self._drop_entry_locked(key, ent, garbage)
            self._stats["dedup_evictions"] += 1
            self._evicted_bytes += ent[1]
        [_destroy_mr(r) for r in garbage]
        return True

    def _unpin_locked(self, rec):
        rec[4] = max(0, rec[4] - 1)
        if rec[5] and rec[4] == 0:
            self._mr_by_id.pop(rec[7], None)
            dead = self._deferred_mrs.pop(rec[7], None)
            if dead is not None:
                self._deferred_bytes = max(0, self._deferred_bytes - int(dead[2]))
            return dead
        return None

    def _lease_hit_locked(self, key, ptrs):
        rec = _opt(self._rdma_mrs, key)
        if rec is None or key not in self._entries:
            return None
        if not all(p in rec[3] for p in ptrs):
            return None
        self._entries.move_to_end(key)
        rec[4] += 1
        self._stats["rdma_hits"] += 1
        self._stats["rdma_bytes"] += rec[2]
        return rec[1], [rec[3][p][1] for p in ptrs], rec[2], rec[7]

    @staticmethod
    def _reg_ctx_list(ptrs, addr, length, lw, reg_pool=None):
        def _reg_one(cp):
            mp, _lk, rk, err = ckpt_rdma.reg_mr(cp, addr, length, lw=lw, rr=True)
            return cp, mp, rk, err

        if len(ptrs) > 1 and length >= _PARALLEL_FILL_THRESHOLD:
            if reg_pool is not None:
                results = list(reg_pool.map(_reg_one, ptrs))
            else:
                with ThreadPoolExecutor(len(ptrs), thread_name_prefix="ckpt_reg") as ex:
                    results = list(ex.map(_reg_one, ptrs))
        else:
            results = [_reg_one(cp) for cp in ptrs]
        mrs, first_err = {}, 0
        for cp, mp, rk, err in results:
            if mp:
                mrs[cp] = (mp, rk)
            elif not first_err:
                first_err = err
        if first_err or len(mrs) != len(ptrs):
            [ckpt_rdma.dereg_mr(m) for m, _ in mrs.values()]
            return False, {}, first_err or 12
        return True, mrs, 0

    def _mmap_and_reg(self, uniq, dup_fd, ln, reg_pool=None):
        err = 12
        for fn, lw in ((ckpt_rdma.mmap_ro, False), (ckpt_rdma.mmap_priv_rw, True)):
            addr = fn(dup_fd, ln)
            if addr:
                ok, mrs, err = self._reg_ctx_list(uniq, addr, ln, lw, reg_pool)
                if ok:
                    return True, addr, mrs, lw, 0
                ckpt_rdma.munmap(addr, ln)
        return False, 0, {}, False, err

    def acquire_rdma_lease(self, key, ctx_ptrs):
        ptrs = [ctx_ptrs] if type(ctx_ptrs) is int else list(ctx_ptrs)
        if not ptrs or any(p <= 0 for p in ptrs):
            return None
        uniq = list(dict.fromkeys(ptrs))
        while True:
            dup_fd, own_addr, ln, new_mrs, pinned, stale_mrs = -1, 0, 0, {}, None, []
            reg_ev, ent, miss, raddr, is_rw = None, None, [], 0, False
            with self._lock:
                hit = self._lease_hit_locked(key, ptrs)
                if hit is not None or key not in self._entries:
                    return hit
                wait_ev = _opt(self._reg_inflight, key)
                if wait_ev is None:
                    ent = _opt(self._entries, key)
                    if ent is None or ent[1] <= 0:
                        return None
                    rec = _opt(self._rdma_mrs, key)
                    if rec is not None:
                        rec[4] += 1
                        pinned, raddr, ln, is_rw = rec, rec[1], rec[2], bool(rec[6])
                        miss = [p for p in uniq if p not in rec[3]]
                    else:
                        try:
                            dup_fd, ln = os.dup(ent[0]), int(ent[1])
                        except OSError as exc:
                            logging.warning("RDMA dup fd fail %s: %s", key, exc)
                            return None
                    reg_ev = threading.Event()
                    self._reg_inflight[key] = reg_ev
            if wait_ev is not None:
                if not wait_ev.wait(timeout=30.0):
                    return None
                continue
            try:
                reg_pool = (
                    _lazy_pool(self._lock, self._rp_ref, 4, "ckpt_reg", cap=8)
                    if len(uniq) > 1 and ln >= _PARALLEL_FILL_THRESHOLD
                    else None
                )
                if pinned is not None:
                    ok, new_mrs, err = self._reg_ctx_list(
                        miss, raddr, ln, is_rw, reg_pool
                    )
                else:
                    ok, own_addr, new_mrs, is_rw, err = self._mmap_and_reg(
                        uniq, dup_fd, ln, reg_pool
                    )
                if not ok:
                    logging.warning("RDMA reg_mr fail %s len=%d err=%d", key, ln, err)
                    return None
                with self._lock:
                    if _opt(self._entries, key) is not ent:
                        return None
                    if pinned is not None:
                        if _opt(self._rdma_mrs, key) is not pinned:
                            return None
                        pinned[3].update(new_mrs)
                        pinned[4] = max(0, pinned[4] - 1)
                        pinned = None
                    else:
                        self._retire_mr_locked(self._rdma_mrs.pop(key, None), stale_mrs)
                        self._next_mr_id += 1
                        rid = self._next_mr_id
                        rec = [
                            dup_fd,
                            own_addr,
                            ln,
                            new_mrs,
                            0,
                            False,
                            is_rw,
                            rid,
                            key,
                        ]
                        self._rdma_mrs[key] = rec
                        self._mr_by_id[rid] = rec
                        dup_fd, own_addr = -1, 0
                    new_mrs = {}
                    return self._lease_hit_locked(key, ptrs)
            finally:
                dead_pin = None
                with self._lock:
                    if _opt(self._reg_inflight, key) is reg_ev:
                        self._reg_inflight.pop(key, None)
                    if pinned is not None:
                        dead_pin = self._unpin_locked(pinned)
                    reg_ev.set()
                if dead_pin is not None:
                    _destroy_mr(dead_pin)
                [_destroy_mr(r) for r in stale_mrs]
                [ckpt_rdma.dereg_mr(m) for m, _ in new_mrs.values()]
                if own_addr:
                    ckpt_rdma.munmap(own_addr, ln)
                close_fds((dup_fd,))

    def release_rdma_lease(self, key, lease_id=0):
        with self._lock:
            if lease_id:
                rec = _opt(self._mr_by_id, lease_id) if lease_id > 0 else None
                if rec is not None and rec[8] != key:
                    rec = None
            else:
                rec = next(
                    (r for r in self._deferred_mrs.values() if r[8] == key),
                    _opt(self._rdma_mrs, key),
                )
            dead = self._unpin_locked(rec) if rec is not None else None
        if dead is not None:
            _destroy_mr(dead)

    def fill_from_file(
        self,
        key,
        path,
        mt,
        sz,
        off=0,
        ln=None,
        loader_fn=create_sealed_memfd_from_file,
        file_key="",
    ):
        ln = sz if ln is None else ln
        if ln < 0 or ln > self._max_bytes:
            with self._lock:
                self._stats["bypasses"] += 1
                used_b = self._used
            self._tls.last_bypass_reason = "size_exceeds_max_cache"
            logging.warning(
                "ckpt_store bypass shard=%s size=%.1fMiB reason=%s pool_used=%.2f/%.2fGiB",
                os.path.basename(path),
                ln / (1 << 20),
                "size_exceeds_max_cache",
                used_b / (1 << 30),
                self._max_bytes / (1 << 30),
            )
            return False
        leader = False
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self._tls.last_bypass_reason = ""
                return True
            st = _opt(self._inflight, key)
            if st is None:
                st = self._inflight.setdefault(key, [threading.Event(), False, ""])
                leader = True
                ev0 = self._evicted_bytes
        if not leader:
            st[0].wait()
            ok = bool(st[1])
            self._tls.last_bypass_reason = "" if ok else st[2]
            return ok
        ok, ro_fd, garbage = False, None, []
        sem_acq, reserved = False, 0
        t0, t_read, t_hash, reason, used_after, ev_after = (
            time.monotonic(),
            0.0,
            0.0,
            "",
            0,
            ev0,
        )
        try:
            with self._lock:
                used_now = self._used
                used_phy = self._used + self._deferred_bytes
                inf_now = self._inflight_bytes
            hu0, hl0 = self._sample(used_phy)
            # Even evicting the whole cache cannot get host memory under the
            # high watermark: fail fast instead of queueing on the fill slots.
            hopeless = hl0 > 0 and (
                max(0, hu0 - used_now - inf_now) + ln > int(self._high_wm * hl0)
            )
            if hopeless:
                reason = "host_mem_high_watermark"
            else:
                sem_acq = self._fill_sem.acquire(timeout=self._fill_wait_s)
            if hopeless:
                pass
            elif not sem_acq:
                reason = "fill_busy"
            else:
                with self._lock:
                    self._inflight_bytes += ln
                    reserved = ln
                if self._ensure_headroom(ln, already_reserved=True):
                    _FILL_TLS.last_direct = False
                    tr0 = time.monotonic()
                    ro_fd = loader_fn(path, mt, sz, off, ln)
                    t_read = time.monotonic() - tr0
                    if ro_fd is None:
                        reason = "memfd_fill_failed"
                else:
                    reason = "host_mem_high_watermark"
            if ro_fd is not None:
                fk = file_key or make_file_key(os.path.realpath(path), mt, sz)
                with self._lock:
                    if self._evict_locked(self._used + ln - self._max_bytes, garbage):
                        old = self._entries.pop(key, None)
                        if old is not None:
                            self._drop_entry_locked(key, old, garbage)
                        self._entries[key] = [ro_fd, ln, b"" if ln == 0 else None, fk]
                        self._record_inv_locked("+", key)
                        self._used += ln
                        self._inflight_bytes = max(0, self._inflight_bytes - reserved)
                        reserved = 0
                        self._stats["cold_fills"] += 1
                        ro_fd, ok = None, True
                    else:
                        reason = "evict_failed"
                    used_after, ev_after = self._used, self._evicted_bytes
            else:
                with self._lock:
                    used_after, ev_after = self._used, self._evicted_bytes
            if ok:
                self._tls.last_bypass_reason = ""
                total_s = max(time.monotonic() - t0, 1e-6)
                try:
                    used_direct = 1 if _FILL_TLS.last_direct else 0
                except AttributeError:
                    used_direct = 0
                logging.info(
                    "ckpt_store cold_fill shard=%s size=%.1fMiB read_s=%.2f hash_s=%.2f total_s=%.2f rate=%.1fMiB/s direct=%d evicted=%.1fMiB pool_used=%.2f/%.2fGiB",
                    os.path.basename(path),
                    ln / (1 << 20),
                    t_read,
                    t_hash,
                    total_s,
                    (ln / (1 << 20)) / total_s,
                    used_direct,
                    max(0, ev_after - ev0) / (1 << 20),
                    used_after / (1 << 30),
                    self._max_bytes / (1 << 30),
                )
            else:
                reason = reason or "memfd_fill_failed"
                self._tls.last_bypass_reason = reason
                with self._lock:
                    self._stats["bypasses"] += 1
                    used_after = self._used
                logging.warning(
                    "ckpt_store bypass shard=%s size=%.1fMiB reason=%s pool_used=%.2f/%.2fGiB",
                    os.path.basename(path),
                    ln / (1 << 20),
                    reason,
                    used_after / (1 << 30),
                    self._max_bytes / (1 << 30),
                )
            return ok
        finally:
            if reserved > 0:
                with self._lock:
                    self._inflight_bytes = max(0, self._inflight_bytes - reserved)
            if sem_acq:
                self._fill_sem.release()
            [_destroy_mr(r) for r in garbage]
            close_fds((ro_fd,) if ro_fd is not None else ())
            with self._lock:
                self._inflight.pop(key, None)
                st[2] = "" if ok else (reason or "memfd_fill_failed")
                st[1] = ok
                st[0].set()

    def _evict_locked(self, target_free, garbage):
        freed = 0
        while freed < target_free and self._entries:
            victim, ent = self._entries.popitem(last=False)
            self._stats["evictions"] += 1
            self._drop_entry_locked(victim, ent, garbage)
            self._evicted_bytes += ent[1]
            freed += ent[1]
        return freed >= target_free

    def _ensure_headroom(self, needed, already_reserved=False):
        garbage = []
        try:
            with self._lock:
                extra = 0 if already_reserved else needed
                need = self._used + self._inflight_bytes + extra - self._max_bytes
                ok = needed <= self._max_bytes and self._evict_locked(need, garbage)
                used_phy = self._used + self._deferred_bytes
                inf_b = self._inflight_bytes + extra
            if not ok:
                return False
            for _ in range(2):
                hu, hl = self._sample(used_phy)
                if hl <= 0 or hu + inf_b <= int(self._high_wm * hl):
                    return True
                with self._lock:
                    ev = max(0, hu + inf_b - int(self._low_wm * hl))
                    self._evict_locked(ev, garbage)
                    used_phy = self._used + self._deferred_bytes
                    inf_b = self._inflight_bytes + (0 if already_reserved else needed)
            return False
        finally:
            [_destroy_mr(r) for r in garbage]

    def evict_to_watermark(self):
        with self._lock:
            before = self._used
        if before == 0:
            return 0
        self._ensure_headroom(0)
        with self._lock:
            return max(0, before - self._used)

    def clear(self):
        garbage = []
        with self._lock:
            n = len(self._entries)
            for k, ent in list(self._entries.items()):
                self._drop_entry_locked(k, ent, garbage)
            self._entries.clear()
            self._used = 0
            for k in list(self._rdma_mrs):
                self._retire_mr_locked(self._rdma_mrs.pop(k), garbage)
            dead_ids = [rid for rid, r in self._deferred_mrs.items() if r[4] <= 0]
            for rid in dead_ids:
                self._mr_by_id.pop(rid, None)
                r = self._deferred_mrs.pop(rid)
                self._deferred_bytes = max(0, self._deferred_bytes - int(r[2]))
                garbage.append(r)
        [_destroy_mr(r) for r in garbage]
        return n

    def close(self):
        self.clear()
        with self._lock:
            left = list(self._deferred_mrs.values())
            self._deferred_mrs.clear()
            self._deferred_bytes = 0
            self._mr_by_id.clear()
            reg_evs = list(self._reg_inflight.values())
            self._reg_inflight.clear()
            hp, self._hp_ref[0] = self._hp_ref[0], None
            rp, self._rp_ref[0] = self._rp_ref[0], None
        [ev.set() for ev in reg_evs]
        [_destroy_mr(r) for r in left]
        if hp is not None:
            hp.shutdown(wait=True)
        if rp is not None:
            rp.shutdown(wait=True)

    def stats(self):
        with self._lock:
            d = {**self._stats, "mem_used_bytes": self._used}
            d["max_cache_bytes"] = self._max_bytes
            d["entry_count"] = len(self._entries)
            d["deferred_bytes"] = self._deferred_bytes
            d["inflight_bytes"] = self._inflight_bytes
            return d


def _tcp_rpc(host, port, req, conn_to, io_to, keep_open=False, token=""):
    if not token:
        raise CkptCacheError("missing auth token for TCP RPC")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(conn_to)
        s.connect((host, port))
        s.settimeout(io_to)
        write_tcp_frame(s, req, token=token)
        if keep_open:
            return (s, *read_tcp_header(s, token=token))
        rep, _ = read_tcp_frame(s, token=token)
        s.close()
        return rep
    except BaseException:
        s.close()
        raise


def _parse_chunk_desc(d, fds, used):
    idx, ck = int(_opt(d, "index", 0)), str(d["chunk_key"])
    off, ln = int(d["offset"]), int(d["length"])
    if "fd_index" in d:
        fi = int(d["fd_index"])
        if not (0 <= fi < len(fds)) or fi in used:
            raise CkptCacheError(f"invalid fd_index {fi}")
        used.add(fi)
        return ChunkRef(ck, off, ln, fd=fds[fi], index=idx)
    if "host" in d and "port" in d:
        return ChunkRef(
            ck, off, ln, host=str(d["host"]), port=int(d["port"]), index=idx
        )
    raise CkptCacheError(f"invalid chunk descriptor: {d!r}")


_close_peer = lambda p: (_qclose(p[0]), _destroy_qps([qp for _cp, qp in p[1]]))


def _enable_keepalive(sock):
    sd = socket.__dict__
    try:
        if "SO_KEEPALIVE" in sd:
            sock.setsockopt(socket.SOL_SOCKET, sd["SO_KEEPALIVE"], 1)
        for opt, val in (
            ("TCP_KEEPIDLE", 15),
            ("TCP_KEEPINTVL", 5),
            ("TCP_KEEPCNT", 3),
        ):
            if opt in sd:
                sock.setsockopt(socket.IPPROTO_TCP, sd[opt], val)
    except OSError:
        pass


class CkptCacheClient:
    """Fail-open client over local UDS, optional 1-sided RDMA Read, and TCP fallback."""

    def __init__(
        self,
        socket_name=DEFAULT_SOCKET,
        timeout_s=DEFAULT_RPC_TIMEOUT_S,
        allow_rdma=True,
        rdma_dev="",
        auth_token="",
        unavailable_cooldown_s=UNAVAILABLE_COOLDOWN_S,
        peer_timeout_cooldown_s=PEER_TIMEOUT_COOLDOWN_S,
        verify_rdma_digests=False,
        preferred_numa=-1,
    ):
        self._socket_name = (socket_name or "").strip()
        self._timeout_s = max(0.2, float(timeout_s))
        self._allow_rdma = allow_rdma
        self._rdma_dev = rdma_dev
        self._auth_token = auth_token.strip()
        self._unavail_cd = max(0.0, float(unavailable_cooldown_s))
        self._peer_cooldown_s = max(0.0, float(peer_timeout_cooldown_s))
        self._verify_rdma_digests = bool(verify_rdma_digests)
        self._preferred_numa = int(preferred_numa)
        self._unavail_lock = threading.Lock()
        self._rdma_lock = threading.Lock()
        self._unavail_until = 0.0
        self._logged_unavail = False
        self._local_tmo_streak = 0
        self._local_fast_until = 0.0
        self._rdma_init = False
        self._rdma_ctxs = []
        self._rdma_peers = {}
        self._rdma_disabled = set()
        self._rdma_temp_disabled = {}
        self._peer_cooldown = {}
        self._hp_ref = [None]
        self._tls = threading.local()
        self._logged_bypass_reasons = set()
        self._cap_cache = None
        self._daemon_caps = None

    verify_rdma_digests = property(lambda s: s._verify_rdma_digests)

    def set_preferred_numa(self, numa_node):
        n = int(numa_node)
        if n < 0:
            return
        with self._rdma_lock:
            if not self._rdma_init:
                self._preferred_numa = n

    _hash_pool = property(lambda s: s._hp_ref[0])
    rdma_context_ptrs = lambda s: [p for p, _ in s._ensure_rdma()]
    rdma_context_ptr = lambda s: (s.rdma_context_ptrs() or [0])[0]

    def _set_tls(self, **kw):
        self._tls.__dict__.update(kw)

    def last_rdma_status(self):
        try:
            return str(self._tls.last_rdma_status)
        except AttributeError:
            return ""

    def last_lookup_status(self):
        try:
            return str(self._tls.last_lookup_status)
        except AttributeError:
            return ""

    def last_bypass_reason(self):
        try:
            return str(self._tls.last_bypass_reason)
        except AttributeError:
            return ""

    def _peer_cooldown_check(self, key):
        with self._rdma_lock:
            rec = _opt(self._peer_cooldown, key)
            if rec is None:
                return False, self._timeout_s, 0.0, False
            now = time.monotonic()
            if now < rec[0]:
                first = not rec[2]
                rec[2] = True
                return True, 0.0, rec[0] - now, first
            return False, min(self._timeout_s, PEER_PROBE_TIMEOUT_S), 0.0, False

    def _peer_record_timeout(self, key):
        if self._peer_cooldown_s <= 0.0:
            return 0.0, 0
        now = time.monotonic()
        with self._rdma_lock:
            prev = _opt(self._peer_cooldown, key)
            streak = (prev[1] + 1) if prev is not None else 1
            cd = min(
                PEER_TIMEOUT_MAX_COOLDOWN_S,
                self._peer_cooldown_s * (2 ** min(streak - 1, 2)),
            )
            self._peer_cooldown[key] = [now + cd, streak, False]
            return cd, streak

    def _peer_clear_cooldown(self, key):
        with self._rdma_lock:
            self._peer_cooldown.pop(key, None)

    def _rpc(self, host, port, req, keep=False, timeout_s=None):
        to = self._timeout_s if timeout_s is None else max(0.2, float(timeout_s))
        c_to = min(1.0, to)
        return _tcp_rpc(host, port, req, c_to, to, keep, self._auth_token)

    def _mark_unavail(self, reason):
        with self._unavail_lock:
            self._unavail_until = time.monotonic() + self._unavail_cd
            self._cap_cache = None
            self._daemon_caps = None
            if not self._logged_unavail:
                self._logged_unavail = True
                msg = "ckpt_cache unavailable on %r (%s); skipping %.0fs"
                logging.warning(msg, self._socket_name, reason, self._unavail_cd)

    def _ensure_rdma(self):
        if not self._allow_rdma:
            return []
        with self._rdma_lock:
            if not self._rdma_init:
                self._rdma_init = True
                self._rdma_ctxs = (
                    ckpt_rdma.open_ctxs(
                        self._rdma_dev, preferred_numa=self._preferred_numa
                    )
                    if self._preferred_numa >= 0
                    else ckpt_rdma.open_ctxs(self._rdma_dev)
                )
            return list(self._rdma_ctxs)

    def _get_rdma_peer(self, host, port):
        ctxs, key = self._ensure_rdma(), (host, port)
        if not ctxs or not self._auth_token:
            return None
        with self._rdma_lock:
            if (
                key in self._rdma_disabled
                or time.monotonic() < _opt(self._rdma_temp_disabled, key, 0.0)
                or key in self._rdma_peers
            ):
                return _opt(self._rdma_peers, key)
        created, extra, t0 = [], [], time.monotonic()
        qps_fn = (
            ckpt_rdma.rail_qps_per_dev
            if "rail_qps_per_dev" in ckpt_rdma.__dict__
            else (lambda _inf: 1)
        )
        for cp, inf in ctxs:
            cr = ckpt_rdma.qp_create(cp, inf)
            if cr is not None:
                created.append((cp, cr[0], cr[1]))
                n_extra = min(3, max(0, int(qps_fn(inf)) - 1))
                for _ in range(n_extra):
                    if len(created) + len(extra) >= 16:
                        break
                    ex = ckpt_rdma.qp_create(cp, inf)
                    if ex is not None:
                        extra.append((cp, ex[0], ex[1]))
        if not created:
            _destroy_qps([x[1] for x in extra])
            return None
        qps, hs = [x[1] for x in created], [x[2] for x in created]
        eqps, ehs = [x[1] for x in extra], [x[2] for x in extra]
        all_qps, sock = qps + eqps, None
        try:
            req = {"op": "RDMA_CONNECT", **hs[0], "rails": hs}
            if ehs:
                req["extra_rails"] = ehs
            sock, rep, _ = self._rpc(host, port, req, True)
            if _opt(rep, "status") != "OK":
                _qclose(sock)
                sock = None
                _destroy_qps(all_qps)
                all_qps = []
                if _opt(rep, "status") == "FALLBACK_TCP":
                    rsn = str(_opt(rep, "reason", ""))
                    logging.warning(
                        "ckpt_cache RDMA peer %s:%d requested FALLBACK_TCP (reason=%s); using TCP",
                        host,
                        port,
                        rsn or "unknown",
                    )
                    with self._rdma_lock:
                        if rsn in ("", "no_rdma"):
                            self._rdma_disabled.add(key)
                        else:
                            self._rdma_temp_disabled[key] = (
                                time.monotonic() + _RDMA_TEMP_FALLBACK_S
                            )
                return None
            _enable_keepalive(sock)
            rrs = _opt(rep, "rails")
            rrs = rrs if type(rrs) is list and rrs else [rep]
            k = min(len(qps), len(rrs))
            [ckpt_rdma.qp_connect(qps[i], rrs[i]) for i in range(k)]
            _destroy_qps(qps[k:])
            all_qps = qps[:k] + eqps
            rails = [(created[i][0], qps[i]) for i in range(k)]
            errs = _opt(rep, "extra_rails")
            errs = errs if type(errs) is list else []
            ek = min(len(eqps), len(errs))
            [ckpt_rdma.qp_connect(eqps[i], errs[i]) for i in range(ek)]
            _destroy_qps(eqps[ek:])
            all_qps = qps[:k] + eqps[:ek]
            rails.extend((extra[i][0], eqps[i]) for i in range(ek))
            peer = [sock, rails, threading.Lock(), {}, 0]
            with self._rdma_lock:
                prev = _opt(self._rdma_peers, key)
                if prev is not None:
                    sock, all_qps = None, []
                    _close_peer(peer)
                    return prev
                self._rdma_peers[key] = peer
                sock, all_qps = None, []
            logging.info(
                "ckpt_cache RDMA connected peer=%s:%d rails=%d elapsed=%.3fs",
                host,
                port,
                len(rails),
                time.monotonic() - t0,
            )
            return peer
        except (OSError, CkptCacheError, EOFError, ValueError) as exc:
            logging.warning("RDMA peer connect err %s:%d: %s", host, port, exc)
            _qclose(sock)
            _destroy_qps(all_qps)
            return None

    def _drop_rdma_peer(self, key, target, permanent=False, temp_s=0.0):
        with self._rdma_lock:
            if permanent:
                self._rdma_disabled.add(key)
            elif temp_s > 0.0:
                self._rdma_temp_disabled[key] = time.monotonic() + temp_s
            if target is not None and _opt(self._rdma_peers, key) is target:
                self._rdma_peers.pop(key, None)
            else:
                target = None
        if target is not None:
            _close_peer(target)

    def _uds_call(self, req, timeout_s=None):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(CONNECT_TIMEOUT_S)
            s.connect(store._address(self._socket_name))
            if store._peer_uid(s) != os.getuid():
                raise store.StoreError("ckpt_cache: peer UID differs from current user")
            t = self._timeout_s if timeout_s is None else max(0.2, float(timeout_s))
            dl = time.monotonic() + t
            store.send_message(s, req, deadline=dl)
            return store.recv_message(s, deadline=dl)

    def cluster_capacity(self, force=False):
        if not self._socket_name:
            return 0, 0, 0, 0
        now = time.monotonic()
        with self._unavail_lock:
            if (
                not force
                and self._cap_cache is not None
                and now - self._cap_cache[0] <= 10.0
            ):
                return self._cap_cache[1]
            if now < self._unavail_until:
                return 0, 0, 0, 0
        fds = []
        try:
            rep, fds = self._uds_call({"op": "STATUS"}, timeout_s=2.0)
        except (OSError, TimeoutError, store.StoreError, EOFError):
            return 0, 0, 0, 0
        finally:
            close_fds(fds)
        if _opt(rep, "status") != "OK":
            return 0, 0, 0, 0
        st = _opt(rep, "stats") or {}
        alive = _opt(rep, "alive_peers") or []
        local_max = int(_opt(st, "max_cache_bytes", 0))
        local_used = int(_opt(st, "mem_used_bytes", 0))
        local_free = max(0, local_max - local_used)
        c_max = int(_opt(rep, "cluster_max_cache_bytes", 0))
        if c_max <= 0:
            c_max = local_max + sum(int(_opt(p, "max_bytes", 0)) for p in alive)
        c_free = int(_opt(rep, "cluster_free_bytes", 0))
        if "cluster_free_bytes" not in rep:
            c_free = local_free + sum(int(_opt(p, "free_bytes", 0)) for p in alive)
        c_nodes = int(_opt(rep, "cluster_nodes", 0)) or (1 + len(alive))
        val = (c_max, c_free, c_nodes, local_max)
        dcaps = frozenset(str(x) for x in (_opt(rep, "caps") or ()))
        with self._unavail_lock:
            self._cap_cache = (time.monotonic(), val)
            self._daemon_caps = dcaps
        return val

    def daemon_supports(self, cap):
        with self._unavail_lock:
            caps = self._daemon_caps
        if caps is None:
            self.cluster_capacity()
            with self._unavail_lock:
                caps = self._daemon_caps
        if caps is None:
            return True
        return cap in caps

    def prewarm_shard(self, path):
        if not self._socket_name:
            return False
        now = time.monotonic()
        with self._unavail_lock:
            if now < self._unavail_until:
                return False
        ident = stat_file_identity(path)
        if ident is None:
            return False
        real, mtime_ns, size = ident
        req = {
            "op": "PREWARM",
            "protocol": PROTOCOL_VERSION,
            "path": real,
            "file_key": make_file_key(real, mtime_ns, size),
            "mtime_ns": mtime_ns,
            "size_bytes": size,
            "subchunk": True,
        }
        fds = []
        try:
            rep, fds = self._uds_call(req, timeout_s=0.5)
            return _opt(rep, "status") == "OK"
        except (OSError, TimeoutError, store.StoreError, EOFError):
            return False
        finally:
            close_fds(fds)

    def lookup_shard(self, path, hot_only=False, prewarm=False):
        if not self._socket_name:
            self._set_tls(
                last_lookup_status="unavail", last_bypass_reason="empty_socket"
            )
            return None
        if hot_only and not self.daemon_supports("hot_only"):
            self._set_tls(
                last_lookup_status="cold_miss",
                last_bypass_reason="daemon_no_hot_only",
            )
            return None
        now = time.monotonic()
        with self._unavail_lock:
            if now < self._unavail_until:
                self._set_tls(
                    last_lookup_status="unavail", last_bypass_reason="cooldown"
                )
                return None
            call_to = (
                min(self._timeout_s, LOCAL_LOOKUP_FAST_TIMEOUT_S)
                if now < self._local_fast_until
                else self._timeout_s
            )
        ident = stat_file_identity(path)
        if ident is None:
            self._set_tls(
                last_lookup_status="unavail", last_bypass_reason="stat_failed"
            )
            return None
        real, mtime_ns, size = ident
        fkey = make_file_key(real, mtime_ns, size)
        req = {"op": "LOOKUP_SHARD", "protocol": PROTOCOL_VERSION, "path": real}
        req.update(
            {
                "file_key": fkey,
                "mtime_ns": mtime_ns,
                "size_bytes": size,
                "subchunk": True,
            }
        )
        if hot_only:
            req["hot_only"] = True
        if prewarm:
            req["prewarm"] = True
        t0 = time.monotonic()
        try:
            rep, fds = self._uds_call(req, timeout_s=call_to)
        except TimeoutError as exc:
            elapsed = time.monotonic() - t0
            with self._unavail_lock:
                self._local_tmo_streak += 1
                streak = self._local_tmo_streak
                if streak >= 2 and self._peer_cooldown_s > 0.0:
                    self._local_fast_until = time.monotonic() + self._peer_cooldown_s
            self._set_tls(
                last_lookup_status="timeout", last_bypass_reason="lookup_timeout"
            )
            logging.warning(
                "ckpt_cache LOOKUP_SHARD timeout shard=%s elapsed=%.2fs timeout_s=%.1f streak=%d: %s",
                os.path.basename(real),
                elapsed,
                call_to,
                streak,
                exc,
            )
            return None
        except (OSError, store.StoreError, EOFError) as exc:
            self._set_tls(last_lookup_status="unavail", last_bypass_reason=str(exc))
            self._mark_unavail(exc)
            return None
        got_p = _opt(rep, "protocol")
        if got_p != PROTOCOL_VERSION:
            close_fds(fds)
            self._set_tls(
                last_lookup_status="unavail", last_bypass_reason="protocol_mismatch"
            )
            self._mark_unavail(f"protocol mismatch got={got_p} exp={PROTOCOL_VERSION}")
            return None
        with self._unavail_lock:
            self._unavail_until, self._logged_unavail = 0.0, False
        if _opt(rep, "status") == "MISS":
            self._set_tls(
                last_lookup_status="cold_miss", last_bypass_reason="cold_miss"
            )
            close_fds(fds)
            return None
        if _opt(rep, "status") != "OK":
            elapsed = time.monotonic() - t0
            reason = str(_opt(rep, "reason", _opt(rep, "status", "bypass")) or "bypass")
            self._set_tls(last_lookup_status="bypass", last_bypass_reason=reason)
            with self._unavail_lock:
                first = reason not in self._logged_bypass_reasons
                if first:
                    self._logged_bypass_reasons.add(reason)
            if first or elapsed > 1.0:
                logging.warning(
                    "ckpt_cache LOOKUP_SHARD bypass shard=%s reason=%s elapsed=%.2fs",
                    os.path.basename(real),
                    reason,
                    elapsed,
                )
            close_fds(fds)
            return None
        self._set_tls(last_lookup_status="ok", last_bypass_reason="")
        tok = _opt(rep, "auth_token", "")
        if tok and not self._auth_token:
            self._auth_token = str(tok)
        used = set()
        try:
            chunks = [_parse_chunk_desc(d, fds, used) for d in _opt(rep, "chunks", [])]
        except BaseException:
            close_fds(fds)
            return None
        if any(c.is_local for c in chunks):
            with self._unavail_lock:
                self._local_tmo_streak = 0
                self._local_fast_until = 0.0
        close_fds([fd for i, fd in enumerate(fds) if i not in used])
        return ShardPlan(fkey, real, mtime_ns, size, chunks, hot_only=bool(hot_only))

    def _emit_verified_blocks(self, rel, ln, a0, a1, blk, digs, fk, rd_fn, acq, cb):
        pos, req_end, bi0 = a0, rel + ln, a0 // blk
        while pos < a1:
            end, mv, direct = rd_fn(pos, a1)
            rn = end - pos
            b0, b1 = (pos // blk) - bi0, ((end + blk - 1) // blk) - bi0
            hp = (
                _lazy_pool(self._unavail_lock, self._hp_ref, 8, "ckpt_cli_hash")
                if rn >= blk * 4
                else None
            )
            sub, exp_n = digs[b0 * 16 : b1 * 16], ((rn + blk - 1) // blk) * 16
            if rn <= 0 or len(sub) != exp_n:
                return False
            if not hmac.compare_digest(_hash_blocks(mv[:rn], rn, blk, fk, hp), sub):
                return False
            c0, c1 = max(rel, pos) - pos, min(req_end, end) - pos
            dst_off = (pos + c0) - rel
            if direct:
                cb(c0, dst_off, c1 - c0)
            else:
                sp = c0
                while sp < c1:
                    cmv = acq()
                    tk = min(len(cmv), c1 - sp)
                    cmv[:tk] = mv[sp : sp + tk]
                    cb(0, dst_off + (sp - c0), tk)
                    sp += tk
            pos = end
        return True

    def _get_rdma_lease(self, peer, key, ref, plan):
        sock, _rails, _lk, leases, _ = peer
        lease = _opt(leases, ref.chunk_key)
        if lease is not None:
            return lease
        t0 = time.monotonic()
        req = {
            "op": "RDMA_LEASE",
            "path": plan.path,
            "file_key": plan.file_key,
            "chunk_index": ref.index,
            "chunk_offset": ref.offset,
            "chunk_length": ref.length,
        }
        if plan.hot_only:
            req["hot_only"] = True
        if not self._verify_rdma_digests:
            req["no_digest"] = True
        write_tcp_frame(sock, req, token=self._auth_token)
        rep, _ = read_tcp_frame(sock, token=self._auth_token)
        status = _opt(rep, "status")
        if status != "OK":
            reason = str(_opt(rep, "reason", ""))
            elapsed = time.monotonic() - t0
            if status == "FALLBACK_TCP":
                rsn = reason or "fallback_tcp"
                perm = reason in ("", "no_rdma")
                self._set_tls(
                    last_rdma_status="transport_err",
                    last_bypass_reason=rsn,
                )
                logging.warning(
                    "ckpt_cache RDMA_LEASE peer %s:%d requested FALLBACK_TCP (reason=%s); using TCP",
                    key[0],
                    key[1],
                    rsn,
                )
                self._drop_rdma_peer(
                    key,
                    peer,
                    permanent=perm,
                    temp_s=0.0 if perm else _RDMA_TEMP_FALLBACK_S,
                )
            else:
                reason = reason or str(status or "bypass")
                self._set_tls(last_rdma_status="bypass", last_bypass_reason=reason)
                logging.warning(
                    "ckpt_cache RDMA_LEASE bypass peer=%s:%d shard=%s reason=%s elapsed=%.2fs",
                    key[0],
                    key[1],
                    os.path.basename(plan.path),
                    reason,
                    elapsed,
                )
            return None
        r_raw = _opt(rep, "rkeys")
        ok_l = type(r_raw) is list and r_raw
        rks = [int(x) for x in r_raw] if ok_l else [int(rep["rkey"])]
        dig_b64 = str(_opt(rep, "block_digests", "") or "")
        digs = base64.b64decode(dig_b64) if dig_b64 else b""
        lease = (
            int(rep["raddr"]),
            rks,
            int(rep["length"]),
            int(_opt(rep, "digest_block_bytes", 0) or 0),
            digs,
            int(_opt(rep, "lease_id", 0)),
        )
        leases[ref.chunk_key] = lease
        return lease

    def read_remote_range_rdma(self, ref, plan, rel, ln, acq_mr, on_chunk):
        if ln == 0:
            self._set_tls(last_rdma_status="ok")
            return True
        if ref.is_local or ln < 0 or rel < 0 or not self._auth_token:
            self._set_tls(last_rdma_status="disabled")
            return False
        t0, key, shard = (
            time.monotonic(),
            (ref.host, ref.port),
            os.path.basename(plan.path),
        )
        in_cd, eff_to, rem_cd, first_skip = self._peer_cooldown_check(key)
        if in_cd:
            self._set_tls(
                last_rdma_status="cooldown", last_bypass_reason="peer_timeout_cooldown"
            )
            if first_skip:
                logging.info(
                    "ckpt_cache RDMA peer cooldown skip peer=%s:%d remaining=%.0fs shard=%s",
                    ref.host,
                    ref.port,
                    rem_cd,
                    shard,
                )
            return False
        for attempt in range(2):
            phase = "connect"
            peer = self._get_rdma_peer(ref.host, ref.port)
            if peer is None:
                with self._rdma_lock:
                    disabled = (
                        key in self._rdma_disabled
                        or time.monotonic() < _opt(self._rdma_temp_disabled, key, 0.0)
                        or not self._rdma_ctxs
                    )
                self._set_tls(
                    last_rdma_status="disabled" if disabled else "transport_err"
                )
                return False
            tmo_ms = int(eff_to * 1000)
            _sock, rails, plock, _leases, _ = peer
            try:
                with plock:
                    phase = "lease"
                    if peer[0] is not None:
                        peer[0].settimeout(eff_to)
                    lease = self._get_rdma_lease(peer, key, ref, plan)
                    if lease is None:
                        if not self.last_rdma_status():
                            self._set_tls(last_rdma_status="bypass")
                        return False
                    phase = "read"
                    raddr, rkeys, rlen, blk, digs, _lid = lease
                    if self._verify_rdma_digests:
                        al = _align_blocks(rel, ln, rlen, blk, digs)
                        if al is None:
                            self._set_tls(last_rdma_status="transport_err")
                            self._drop_rdma_peer(key, peer)
                            return False

                        def rd_one(pos, a1):
                            laddr, lks, mv = acq_mr()
                            cap = len(mv)
                            if cap < min(blk, a1 - pos):
                                raise CkptCacheError(
                                    "RDMA bounce buffer smaller than block"
                                )
                            mcap = max(1, cap // blk) * blk
                            end = a1 if (a1 - pos <= cap) else min(a1, pos + mcap)
                            nb = (end - pos + blk - 1) // blk
                            lkm = (
                                {rails[0][0]: lks}
                                if (type(lks) is int and rails)
                                else lks
                            )
                            act = [
                                (qp, lkm[cp], rkeys[i])
                                for i, (cp, qp) in enumerate(rails[: len(rkeys)])
                                if type(lkm) is dict and cp in lkm
                            ]
                            if not act:
                                raise CkptCacheError("no matching RDMA rail key")
                            k = 1 if (len(act) == 1 or nb < 2) else min(len(act), nb)
                            s = peer[4] % len(act)
                            peer[4] = (s + 1) % len(act)
                            q, r = divmod(nb, k)
                            ops, bcur, bo = [], pos, 0
                            for j in range(k):
                                seg = min((q + (1 if j < r else 0)) * blk, end - bcur)
                                qp, lk, rk = act[(s + j) % len(act)]
                                ops.append((qp, laddr + bo, lk, raddr + bcur, rk, seg))
                                bcur, bo = bcur + seg, bo + seg
                            ckpt_rdma.qp_read_multi(ops, tmo_ms)
                            return end, mv, True

                        a0, a1 = al
                        sd = digs[(a0 // blk) * 16 : ((a1 + blk - 1) // blk) * 16]
                        ok = self._emit_verified_blocks(
                            rel,
                            ln,
                            a0,
                            a1,
                            blk,
                            sd,
                            plan.file_key,
                            rd_one,
                            lambda: b"",
                            on_chunk,
                        )
                    else:
                        if rel < 0 or ln < 0 or rel + ln > rlen:
                            self._set_tls(last_rdma_status="transport_err")
                            self._drop_rdma_peer(key, peer)
                            return False
                        ok = True
                        pos, end_lim = rel, rel + ln
                        while pos < end_lim:
                            laddr, lks, mv = acq_mr()
                            cap = len(mv)
                            if cap <= 0:
                                raise CkptCacheError("empty RDMA bounce buffer")
                            end = min(end_lim, pos + cap)
                            take = end - pos
                            lkm = (
                                {rails[0][0]: lks}
                                if (type(lks) is int and rails)
                                else lks
                            )
                            act = [
                                (qp, lkm[cp], rkeys[i])
                                for i, (cp, qp) in enumerate(rails[: len(rkeys)])
                                if type(lkm) is dict and cp in lkm
                            ]
                            if not act:
                                raise CkptCacheError("no matching RDMA rail key")
                            seg_min = 256 << 10
                            k = (
                                1
                                if (len(act) == 1 or take < seg_min * 2)
                                else min(len(act), take // seg_min)
                            )
                            s = peer[4] % len(act)
                            peer[4] = (s + 1) % len(act)
                            base_seg = (
                                ((take // k) // 4096) * 4096
                                if (take // k) >= 4096
                                else (take // k)
                            )
                            ops, bcur, bo = [], pos, 0
                            for j in range(k):
                                seg = (end - bcur) if j == k - 1 else base_seg
                                if seg <= 0:
                                    continue
                                qp, lk, rk = act[(s + j) % len(act)]
                                ops.append((qp, laddr + bo, lk, raddr + bcur, rk, seg))
                                bcur, bo = bcur + seg, bo + seg
                            ckpt_rdma.qp_read_multi(ops, tmo_ms)
                            on_chunk(0, pos - rel, take)
                            pos = end
                    if ok:
                        self._peer_clear_cooldown(key)
                        self._set_tls(last_rdma_status="ok")
                    else:
                        self._set_tls(last_rdma_status="transport_err")
                        self._drop_rdma_peer(key, peer)
                    return ok
            except TimeoutError as exc:
                cd, streak = self._peer_record_timeout(key)
                self._set_tls(last_rdma_status="timeout")
                logging.warning(
                    "ckpt_cache RDMA timeout phase=%s peer=%s:%d shard=%s elapsed=%.2fs cooldown=%.0fs streak=%d: %s",
                    phase,
                    ref.host,
                    ref.port,
                    shard,
                    time.monotonic() - t0,
                    cd,
                    streak,
                    exc,
                )
                self._drop_rdma_peer(key, peer)
                return False
            except (OSError, CkptCacheError, EOFError, KeyError, ValueError) as exc:
                if (
                    attempt == 0
                    and phase == "lease"
                    and type(exc)
                    in (
                        EOFError,
                        ConnectionError,
                        BrokenPipeError,
                        ConnectionResetError,
                    )
                ):
                    logging.info(
                        "ckpt_cache RDMA idle session closed on %s:%d; reconnecting shard=%s",
                        ref.host,
                        ref.port,
                        shard,
                    )
                    self._drop_rdma_peer(key, peer)
                    continue
                self._set_tls(last_rdma_status="transport_err")
                logging.warning(
                    "ckpt_cache RDMA err phase=%s peer=%s:%d shard=%s elapsed=%.2fs: %s",
                    phase,
                    ref.host,
                    ref.port,
                    shard,
                    time.monotonic() - t0,
                    exc,
                )
                self._drop_rdma_peer(key, peer)
                return False
        return False

    def release_shard_leases(self, plan):
        if not self._auth_token:
            return
        for c in plan.chunks:
            if c.is_local:
                continue
            key = (c.host, c.port)
            with self._rdma_lock:
                peer = _opt(self._rdma_peers, key)
            if peer is None:
                continue
            try:
                with peer[2]:
                    lease = peer[3].pop(c.chunk_key, None)
                    if lease is not None:
                        req = {
                            "op": "RDMA_RELEASE",
                            "chunk_key": c.chunk_key,
                            "lease_id": lease[5],
                        }
                        write_tcp_frame(peer[0], req, token=self._auth_token)
                        read_tcp_frame(peer[0], token=self._auth_token)
            except (OSError, CkptCacheError, EOFError):
                self._drop_rdma_peer(key, peer)

    def stream_remote_range(self, ref, plan, rel, ln, acquire_buf, on_chunk):
        bad = ref.is_local or ln < 0 or rel < 0 or rel + ln > ref.length
        if ln == 0:
            return True
        if bad or not self._auth_token:
            return False
        key = (ref.host, ref.port)
        in_cd, eff_to, _rem_cd, _first_skip = self._peer_cooldown_check(key)
        if in_cd:
            self._set_tls(last_bypass_reason="peer_timeout_cooldown")
            return False
        t0, shard = time.monotonic(), os.path.basename(plan.path)
        req = {
            "op": "GET_RANGE",
            "path": plan.path,
            "file_key": plan.file_key,
            "chunk_index": ref.index,
            "chunk_offset": ref.offset,
            "chunk_length": ref.length,
            "rel_offset": rel,
            "length": ln,
        }
        if plan.hot_only:
            req["hot_only"] = True
        try:
            s, rep, plen = self._rpc(
                ref.host, ref.port, req, keep=True, timeout_s=eff_to
            )
            with s:
                if _opt(rep, "status") != "OK":
                    reason = str(
                        _opt(rep, "reason", _opt(rep, "status", "bypass")) or "bypass"
                    )
                    self._set_tls(last_bypass_reason=reason)
                    logging.warning(
                        "ckpt_cache TCP GET_RANGE bypass peer=%s:%d shard=%s reason=%s elapsed=%.2fs",
                        ref.host,
                        ref.port,
                        shard,
                        reason,
                        time.monotonic() - t0,
                    )
                    return False
                a0, blk = int(rep["aligned_start"]), int(rep["digest_block_bytes"])
                digs, a1 = base64.b64decode(str(rep["block_digests"])), a0 + plen
                nb = (plen + blk - 1) // blk if plen > 0 and blk > 0 else 0
                if blk <= 0 or a0 > rel or a1 < rel + ln or len(digs) != nb * 16:
                    return False

                def rx_one(pos, end_lim):
                    mv, rem = acquire_buf(), end_lim - pos
                    if len(mv) >= min(blk, rem):
                        mcap = (len(mv) // blk) * blk
                        rn = rem if rem <= len(mv) else min(rem, mcap)
                        bmv, direct = mv[:rn], True
                    else:
                        rn = min(blk, rem)
                        bmv, direct = memoryview(bytearray(rn)), False
                    recv_into_exact(s, bmv)
                    return pos + rn, bmv, direct

                ok = self._emit_verified_blocks(
                    rel,
                    ln,
                    a0,
                    a1,
                    blk,
                    digs,
                    plan.file_key,
                    rx_one,
                    acquire_buf,
                    on_chunk,
                )
                if ok:
                    self._peer_clear_cooldown(key)
                return ok
        except TimeoutError as exc:
            cd, streak = self._peer_record_timeout(key)
            logging.warning(
                "ckpt_cache TCP GET_RANGE timeout peer=%s:%d shard=%s elapsed=%.2fs cooldown=%.0fs streak=%d: %s",
                ref.host,
                ref.port,
                shard,
                time.monotonic() - t0,
                cd,
                streak,
                exc,
            )
            return False
        except (OSError, CkptCacheError, EOFError, KeyError, ValueError) as exc:
            logging.warning(
                "ckpt_cache TCP GET_RANGE fail peer=%s:%d shard=%s elapsed=%.2fs: %s",
                ref.host,
                ref.port,
                shard,
                time.monotonic() - t0,
                exc,
            )
            return False

    def close(self):
        with self._rdma_lock:
            peers, ctxs = list(self._rdma_peers.values()), list(self._rdma_ctxs)
            self._rdma_ctxs, self._rdma_init = [], False
            self._rdma_peers.clear()
        with self._unavail_lock:
            hp, self._hp_ref[0] = self._hp_ref[0], None
        [_close_peer(p) for p in peers]
        [ckpt_rdma.close_ctx(cp) for cp, _ in ctxs]
        if hp is not None:
            hp.shutdown(wait=True)


def _hosts_match(conn_ip, peer_host):
    cip, h, loop = _norm_ip(conn_ip), _norm_ip(peer_host), {"127.0.0.1", "::1"}
    if cip == h:
        return True
    if h in ("localhost", "127.0.0.1", "::1"):
        pips = loop
    else:
        try:
            infos = socket.getaddrinfo(h, None, proto=socket.IPPROTO_TCP)
            pips = {_norm_ip(i[4][0]) for i in infos}
        except OSError:
            pips = {h}
    return True if (cip in loop and (pips & loop)) else cip in pips


def _detect_host(peers):
    for host, port in list(peers) + [("10.0.0.1", 80)]:
        if host in ("127.0.0.1", "localhost", "::1"):
            return "127.0.0.1"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((host, port or 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith(("0.", "::")):
                    return ip
        except OSError:
            pass
    return "127.0.0.1"


def _parse_peers(specs):
    out = []
    for raw in specs:
        for item in raw.split(","):
            s = item.strip()
            if s and not s.startswith("#"):
                h, p = (s.split("@", 1)[1] if "@" in s else s).rsplit(":", 1)
                out.append((h.strip(), int(p)))
    return out


def _redis_op(uri, fn):
    try:
        import redis
    except ImportError:
        return None
    r = None
    try:
        r = redis.Redis.from_url(
            uri,
            protocol=2,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
            decode_responses=True,
        )
        return fn(r)
    except Exception:
        return None
    finally:
        _qclose(r)


def _redis_sync(uri, key, member, ttl_s):
    now = time.time()
    cut, exp = now - max(1.0, float(ttl_s)), int(max(60.0, float(ttl_s) * 4.0))

    def _run(r):
        p = r.pipeline()
        p.zadd(key, {member: now})
        p.zremrangebyscore(key, "-inf", f"({cut:.3f}")
        p.expire(key, exp)
        p.zrangebyscore(key, f"{cut:.3f}", "+inf")
        return p.execute()

    res = _redis_op(uri, _run)
    return _parse_peers(res[-1]) if res is not None else None


_OPT_SPECS = (
    ("--socket", "socket_name", str, DEFAULT_SOCKET, 1),
    ("--listen-host", "listen_host", str, "127.0.0.1", 1),
    ("--listen-port", "listen_port", int, DEFAULT_PORT, 1),
    ("--advertise-host", "advertise_host", str, "", 1),
    ("--redis-uri", "redis_uri", str, "", 1),
    ("--redis-uri-env", "redis_uri_env", str, "", 1),
    ("--redis-pool", "redis_pool", str, "", 1),
    ("--redis-pool-env", "redis_pool_env", str, "", 1),
    ("--auth-token", "auth_token", str, "", 1),
    ("--auth-token-file", "auth_token_file", str, "", 1),
    ("--auth-token-env", "auth_token_env", str, "", 1),
    ("--allowed-roots", "allowed_roots", str, "", 1),
    ("--transport", "transport", str, "auto", 1),
    ("--rdma-dev", "rdma_dev", str, "", 1),
    ("--max-cache-gb", "max_cache_bytes", float, 64.0, 1 << 30),
    ("--pod-memory-limit-gb", "pod_memory_limit_bytes", float, 0.0, 1 << 30),
    ("--high-watermark", "high_watermark", float, 0.80, 1),
    ("--low-watermark", "low_watermark", float, 0.68, 1),
    ("--heartbeat-interval-s", "heartbeat_interval_s", float, HEARTBEAT_INTERVAL_S, 1),
    ("--peer-dead-timeout-s", "peer_dead_timeout_s", float, PEER_DEAD_TIMEOUT_S, 1),
    ("--subchunk-mb", "subchunk_bytes", float, 512.0, 1 << 20),
    (None, "peers", None, (), 1),
    (None, "max_workers", None, 128, 1),
    (None, "max_rdma_sessions", None, 512, 1),
    (None, "prewarm_workers", None, _PREWARM_WORKERS, 1),
    (None, "sample_memory_fn", None, None, 1),
)
_DEFAULTS = {
    k: (int(v * s) if s > 1 and v is not None else v) for _, k, _, v, s in _OPT_SPECS
}


def _cfg_str(c, k, env_k=""):
    v = str(c[k] or "").strip()
    if v or not env_k:
        return v
    ek = str(c[env_k] or "").strip()
    return str(_opt(os.environ, ek, "")).strip() if ek else ""


class CkptCacheDaemon:
    """Native Host-RAM checkpoint shard cache daemon (stdlib + optional RDMA, zero VRAM)."""

    _rdma_ctx_ptr = property(lambda s: s._rdma_ctxs[0][0] if s._rdma_ctxs else 0)
    _rdma_info = property(lambda s: s._rdma_ctxs[0][1] if s._rdma_ctxs else None)

    def __init__(
        self,
        socket_name=DEFAULT_SOCKET,
        listen_host="127.0.0.1",
        listen_port=DEFAULT_PORT,
        **opts,
    ):
        unknown = set(opts) - _DEFAULTS.keys()
        if unknown:
            raise TypeError(f"unexpected option(s): {sorted(unknown)}")
        c = {**_DEFAULTS, **opts}
        self._socket_name, self._advertise_host = socket_name, c["advertise_host"]
        self._listen_host = str(listen_host).strip() if listen_host else "auto"
        self._listen_port, self._rdma_dev = int(listen_port), str(c["rdma_dev"] or "")
        tok, tf = _cfg_str(c, "auth_token"), _cfg_str(c, "auth_token_file")
        if not tok and tf:
            with open(tf, encoding="utf-8") as f:
                tok = f.read().strip()
        self._auth_token = tok or _cfg_str(c, "auth_token", "auth_token_env")
        raw_r = c["allowed_roots"]
        ritems = raw_r.split(",") if type(raw_r) is str else list(raw_r or ())
        self._allowed_roots = tuple(
            dict.fromkeys(
                os.path.realpath(str(x).strip()) for x in ritems if str(x).strip()
            )
        )
        self._static_peers, self._redis_peers = _parse_peers(c["peers"]), []
        uri = _cfg_str(c, "redis_uri", "redis_uri_env")
        rpool = _cfg_str(c, "redis_pool", "redis_pool_env")
        has_r = bool(self._auth_token and uri and rpool and urlsplit(uri).hostname)
        self._redis_uri = uri if has_r else ""
        self._redis_key = f"{_REDIS_PREFIX}{rpool}" if has_r else ""
        tr = str(c["transport"] or "auto").strip().lower()
        if tr not in ("auto", "rdma", "tcp"):
            raise ValueError(f"invalid transport {tr!r}")
        self._transport, self._rdma_ctxs = tr, []
        self._hb_interval = max(0.05, float(c["heartbeat_interval_s"]))
        self._dead_timeout = max(0.2, float(c["peer_dead_timeout_s"]))
        self._subchunk_bytes = max(0, int(c["subchunk_bytes"]))
        self._max_rdma_sessions = max(1, int(c["max_rdma_sessions"]))
        self._caps = ("subchunk", "inv", "hot_only")
        self._epoch = int(time.time() * 1000)
        mb, hi, lo = c["max_cache_bytes"], c["high_watermark"], c["low_watermark"]
        plim, sfn = c["pod_memory_limit_bytes"], c["sample_memory_fn"]
        self.pool = MemfdPool(mb, hi, lo, plim, sfn)
        self._peers_lock, self._conns_lock = threading.Lock(), threading.Lock()
        self._live_peers, self._conns, self._rdma_threads = {}, set(), set()
        self._peer_chunks, self._chunk_owners = {}, {}
        self._peer_inv_ver, self._peer_sent_ver = {}, {}
        self._hb_pool_ref = [None]
        self._prewarm_lock, self._prewarm_pending = threading.Lock(), set()
        self._stop_ev, self._uds_sock, self._tcp_sock = threading.Event(), None, None
        mw = max(4, int(c["max_workers"]))
        self._ctrl_executor = ThreadPoolExecutor(
            min(64, mw), thread_name_prefix="ckpt_tcp_ctrl"
        )
        self._uds_executor = ThreadPoolExecutor(mw, thread_name_prefix="ckpt_uds")
        self._io_executor = ThreadPoolExecutor(
            min(64, max(8, mw)), thread_name_prefix="ckpt_io"
        )
        self._prewarm_executor = ThreadPoolExecutor(
            max(1, int(c["prewarm_workers"])), thread_name_prefix="ckpt_prewarm"
        )
        self._rdma_sem = threading.Semaphore(self._max_rdma_sessions)
        self._threads, self.bound_port, self.peer_id = [], 0, ""

    def _reply_tcp(self, conn, status, sign=True, **extra):
        tok = self._auth_token if sign else ""
        write_tcp_frame(conn, {"status": status, **extra}, token=tok)

    _configured_peers = lambda s: list(dict.fromkeys(s._static_peers + s._redis_peers))

    def _sync_redis_once(self):
        if self._redis_uri and self.bound_port and self._advertise_host:
            m = f"{self._advertise_host}:{self.bound_port}"
            peers = _redis_sync(
                self._redis_uri, self._redis_key, m, max(self._dead_timeout, 5.0)
            )
            if peers is not None:
                self._redis_peers = peers

    def _self_peer(self):
        h, pt = self._advertise_host, self.bound_port
        return make_peer(
            self.peer_id,
            h,
            pt,
            *self.pool.budget_snapshot(),
            self._epoch,
            self.pool.inventory_version,
            self._caps,
            avail_cap=self.pool.reclaimable_capacity(),
        )

    def _active_ring(self, distributed):
        me = self._self_peer()
        if not distributed:
            return [me]
        now, dl = time.monotonic(), self._dead_timeout
        with self._peers_lock:
            ps = [
                p
                for pid, p in self._live_peers.items()
                if pid != self.peer_id and now - p["last_seen"] <= dl
            ]
            return [me] + ps

    @staticmethod
    def _bind_sock(family, addr, reuse=False):
        s = socket.socket(family, socket.SOCK_STREAM)
        if reuse:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(addr)
        s.listen(512)
        s.settimeout(0.5)
        return s

    def start(self):
        if self._auth_token and self._transport != "tcp":
            self._rdma_ctxs = ckpt_rdma.open_ctxs(self._rdma_dev)
            if not self._rdma_ctxs and self._transport == "rdma":
                logging.warning("RDMA requested but unavailable; falling back to TCP")
        self._uds_sock = self._bind_sock(
            socket.AF_UNIX, store._address(self._socket_name)
        )
        threads = [
            (
                "ckpt_uds",
                lambda: self._accept_loop(
                    self._uds_sock, self._handle_uds, self._uds_executor
                ),
            ),
            ("ckpt_bg", self._background_loop),
        ]
        if self._auth_token:
            sp = urlsplit(self._redis_uri) if self._redis_uri else None
            hint = [(sp.hostname, int(sp.port or 6379))] if sp and sp.hostname else []
            bh = self._listen_host
            if not bh or bh == "auto" or bh.startswith(("0.", "::")):
                bh = _detect_host(hint + self._configured_peers())
            addr = (bh, self._listen_port)
            self._tcp_sock = self._bind_sock(socket.AF_INET, addr, reuse=True)
            self.bound_port = self._tcp_sock.getsockname()[1]
            self._advertise_host = self._advertise_host or bh
            self.peer_id = f"{self._advertise_host}:{self.bound_port}"
            threads.append(
                (
                    "ckpt_tcp",
                    lambda: self._accept_loop(
                        self._tcp_sock, self._handle_tcp, self._ctrl_executor
                    ),
                )
            )
        else:
            self._tcp_sock, self.bound_port = None, 0
            self._advertise_host = self._advertise_host or "127.0.0.1"
            self.peer_id = f"local:{self._socket_name}"
        for name, fn in threads:
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        if self._auth_token:
            self._sync_redis_once()
            self._probe_peers_once()

    def stop(self):
        self._stop_ev.set()
        if self._redis_uri and self.bound_port and self._advertise_host:
            m = f"{self._advertise_host}:{self.bound_port}"
            _redis_op(self._redis_uri, lambda r: r.zrem(self._redis_key, m))
        [_qclose(s) for s in (self._uds_sock, self._tcp_sock)]
        with self._conns_lock:
            active = list(self._conns)
            rdma_ts = list(self._rdma_threads)
        for c in active:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        [t.join(timeout=2.0) for t in self._threads]
        [t.join(timeout=2.0) for t in rdma_ts]
        for ex in (
            self._ctrl_executor,
            self._uds_executor,
            self._io_executor,
            self._prewarm_executor,
        ):
            ex.shutdown(wait=True)
        _shutdown_pool(self._peers_lock, self._hb_pool_ref)
        self.pool.close()
        [ckpt_rdma.close_ctx(cp) for cp, _ in self._rdma_ctxs]
        self._rdma_ctxs = []

    def wait_forever(self):
        while not self._stop_ev.is_set():
            self._stop_ev.wait(1.0)

    def _accept_loop(self, sock, handler, executor):
        while not self._stop_ev.is_set():
            try:
                conn, _ = sock.accept()
                executor.submit(handler, conn)
            except socket.timeout:
                continue
            except (OSError, RuntimeError):
                break

    def _handle_uds(self, conn):
        try:
            conn.settimeout(DEFAULT_RPC_TIMEOUT_S)
            if store._peer_uid(conn) != os.getuid():
                raise PermissionError("UDS peer uid mismatch")
            dl = time.monotonic() + DEFAULT_RPC_TIMEOUT_S
            req, fds = store.recv_message(conn, deadline=dl)
            close_fds(fds)
            op = _opt(req, "op")
            if op == "LOOKUP_SHARD":
                self._lookup_shard(conn, req)
                return
            if op == "PREWARM":
                self._handle_prewarm_uds(conn, req)
                return

            def _stop():
                threading.Thread(target=self.stop, daemon=True).start()
                return {"status": "OK"}

            ops = {
                "STATUS": self._status_payload,
                "CLEAR": lambda: {"status": "OK", "cleared": self.pool.clear()},
                "STOP": _stop,
            }
            rep = (
                ops[op]()
                if op in ops
                else {"status": "ERR", "error": f"unknown op: {op}"}
            )
            store.send_message(conn, rep)
        except Exception as exc:
            logging.debug("UDS error: %s", exc)
        finally:
            conn.close()

    def _status_payload(self):
        now = time.monotonic()
        with self._peers_lock:
            self._prune_peers_locked(now)
            vs = [p for p in self._live_peers.values() if p["peer_id"] != self.peer_id]
            peers = [{**p, "age_s": round(now - p["last_seen"], 2)} for p in vs]
        st = self.pool.stats()
        hu, hl = self.pool._sample(st["mem_used_bytes"])
        devs = ",".join(i.device_name for _, i in self._rdma_ctxs)
        alive = [p for p in peers if p["age_s"] <= self._dead_timeout]
        me_max, _me_used, me_free = self.pool.budget_snapshot()
        cluster_max = me_max + sum(int(_opt(p, "max_bytes", 0)) for p in alive)
        cluster_free = me_free + sum(int(_opt(p, "free_bytes", 0)) for p in alive)
        return {
            "status": "OK",
            "protocol": PROTOCOL_VERSION,
            "peer_id": self.peer_id,
            "host": self._advertise_host,
            "port": self.bound_port,
            "redis_pool": self._redis_key,
            "transport": "rdma" if self._rdma_ctxs else "tcp",
            "rdma_dev": devs,
            "stats": st,
            "peers": peers,
            "host_mem_used": hu,
            "host_mem_limit": hl,
            "alive_peers": alive,
            "cluster_max_cache_bytes": cluster_max,
            "cluster_free_bytes": cluster_free,
            "cluster_nodes": 1 + len(alive),
            "subchunk_bytes": self._subchunk_bytes,
            "inv_ver": self.pool.inventory_version,
            "caps": list(self._caps),
        }

    def _resolve_file_identity(self, raw_path, expected_fkey="", require_roots=False):
        if not raw_path:
            return None
        if require_roots or self._allowed_roots:
            real = _validate_path_in_roots(raw_path, self._allowed_roots)
        else:
            real = os.path.realpath(raw_path) if not self._auth_token else None
        ident = stat_file_identity(real) if real else None
        if ident is None:
            return None
        real, mt, sz = ident
        fkey = make_file_key(real, mt, sz)
        if sz <= 0 or (expected_fkey and expected_fkey != fkey):
            return None
        return real, mt, sz, fkey

    def _resolve_chunk(self, raw_path, expected_fkey="", require_roots=False, req=None):
        ident = self._resolve_file_identity(raw_path, expected_fkey, require_roots)
        if ident is None:
            return None
        real, mt, sz, fkey = ident
        if req is None:
            ckey = make_chunk_key(fkey, 0, 0, sz, sz)
            return real, mt, sz, fkey, ckey, 0, sz
        try:
            cidx = int(req["chunk_index"] if "chunk_index" in req else -1)
        except (TypeError, ValueError):
            return None
        if cidx < 0 or cidx >= _MAX_CHUNKS_PER_FILE:
            return None
        if "chunk_offset" in req and "chunk_length" in req:
            try:
                off = int(req["chunk_offset"])
                ln = int(req["chunk_length"])
            except (TypeError, ValueError):
                return None
            if off < 0 or ln <= 0 or off + ln > sz:
                return None
            ckey = make_chunk_key(fkey, cidx, off, ln, sz)
            return real, mt, sz, fkey, ckey, off, ln
        if cidx != 0:
            return None
        ckey = make_chunk_key(fkey, 0, 0, sz, sz)
        return real, mt, sz, fkey, ckey, 0, sz

    def _get_or_fill_fd(
        self, ckey, real, mt, sz, fkey, is_remote, off=0, ln=None, hot_only=False
    ):
        ln = sz if ln is None else ln
        got = self.pool.dup_for_read(ckey, is_remote, True)
        if (
            got is None
            and not hot_only
            and self.pool.fill_from_file(ckey, real, mt, sz, off, ln, file_key=fkey)
        ):
            got = self.pool.dup_for_read(ckey, is_remote, count_hit=False)
        return got

    def _schedule_prewarm(self, real, mt, sz, fkey, items):
        if self._stop_ev.is_set() or not items:
            return
        for idx, off, ln, ckey, owner in items:
            if owner is not None and owner["peer_id"] != self.peer_id:
                host, port = owner["host"], int(owner["port"])
                with self._prewarm_lock:
                    if (
                        ckey in self._prewarm_pending
                        or len(self._prewarm_pending) >= _PREWARM_MAX_PENDING
                    ):
                        continue
                    self._prewarm_pending.add(ckey)

                def _remote_pw(ck=ckey, h=host, pt=port, i=idx, o=off, l=ln):
                    try:
                        if not self._stop_ev.is_set():
                            req = {
                                "op": "PREWARM",
                                "path": real,
                                "file_key": fkey,
                                "chunk_index": i,
                                "chunk_offset": o,
                                "chunk_length": l,
                            }
                            _tcp_rpc(h, pt, req, 0.3, 0.5, token=self._auth_token)
                    except (OSError, CkptCacheError, EOFError, ValueError):
                        pass
                    finally:
                        with self._prewarm_lock:
                            self._prewarm_pending.discard(ck)

                try:
                    self._prewarm_executor.submit(_remote_pw)
                except RuntimeError:
                    with self._prewarm_lock:
                        self._prewarm_pending.discard(ckey)
            else:
                if self.pool.has_key(ckey):
                    continue
                with self._prewarm_lock:
                    if (
                        ckey in self._prewarm_pending
                        or len(self._prewarm_pending) >= _PREWARM_MAX_PENDING
                    ):
                        continue
                    self._prewarm_pending.add(ckey)

                def _local_pw(ck=ckey, o=off, l=ln):
                    try:
                        if self._stop_ev.is_set() or self.pool.has_key(ck):
                            return
                        if self.pool.budget_snapshot()[2] < l:
                            return
                        if self.pool.fill_from_file(
                            ck, real, mt, sz, o, l, file_key=fkey
                        ):
                            self.pool.add_prewarm_stat()
                    finally:
                        with self._prewarm_lock:
                            self._prewarm_pending.discard(ck)

                try:
                    self._prewarm_executor.submit(_local_pw)
                except RuntimeError:
                    with self._prewarm_lock:
                        self._prewarm_pending.discard(ckey)

    def _effective_subchunk_bytes(self, ring):
        if self._subchunk_bytes <= 0:
            return 0
        for p in ring:
            if p["peer_id"] != self.peer_id and "subchunk" not in _opt(p, "caps", ()):
                return 0
        return self._subchunk_bytes

    def _route_layout(self, fkey, sz, ring, allow_subchunk=True):
        sub = self._effective_subchunk_bytes(ring) if allow_subchunk else 0
        layout = compute_chunk_layout(sz, sub)
        tf = max(1, self.pool.max_cache_bytes // 4)
        plan = []
        for idx, off, ln in layout:
            ckey = make_chunk_key(fkey, idx, off, ln, sz)
            if self.pool.has_key(ckey):
                plan.append((idx, off, ln, ckey, True, None))
                continue
            cached = self._find_cached_peer(ckey, ring)
            if cached is not None:
                plan.append((idx, off, ln, ckey, True, cached))
                continue
            elig = [
                p
                for p in ring
                if int(_opt(p, "avail_cap", _opt(p, "max_bytes", 0))) >= ln
            ]
            owner = select_owner(ckey, elig if elig else ring, tf)
            plan.append((idx, off, ln, ckey, False, owner))
        return plan

    def _handle_prewarm_uds(self, conn, req):
        P = PROTOCOL_VERSION
        if "protocol" in req and int(req["protocol"]) != P:
            store.send_message(
                conn, {"status": "ERR", "error": "protocol_mismatch", "protocol": P}
            )
            return
        res = self._resolve_file_identity(
            str(_opt(req, "path", "")), str(_opt(req, "file_key", ""))
        )
        if res is None:
            store.send_message(conn, {"status": "BYPASS", "protocol": P})
            return
        real, mt, sz, fkey = res
        ring = self._active_ring(bool(self._auth_token))
        plan = self._route_layout(
            fkey, sz, ring, allow_subchunk=bool(_opt(req, "subchunk", True))
        )
        cold = [
            (idx, off, ln, ckey, owner)
            for idx, off, ln, ckey, is_hot, owner in plan
            if not is_hot
        ]
        if cold:
            self._schedule_prewarm(real, mt, sz, fkey, cold)
        store.send_message(
            conn, {"status": "OK", "protocol": P, "scheduled": len(cold)}
        )

    def _handle_prewarm_tcp(self, conn, req):
        res = self._resolve_chunk(
            str(_opt(req, "path", "")), str(_opt(req, "file_key", "")), True, req
        )
        if res is None:
            self._reply_tcp(conn, "BYPASS", reason="resolve_failed")
            return
        real, mt, sz, fkey, ckey, off, ln = res
        try:
            idx = int(_opt(req, "chunk_index", 0))
        except (TypeError, ValueError):
            idx = 0
        self._schedule_prewarm(real, mt, sz, fkey, [(idx, off, ln, ckey, None)])
        self._reply_tcp(conn, "OK")

    def _lookup_shard(self, conn, req):
        P = PROTOCOL_VERSION
        if "protocol" in req and int(req["protocol"]) != P:
            rep = {"status": "ERR", "error": "protocol_mismatch", "protocol": P}
            store.send_message(conn, rep)
            return
        res = self._resolve_file_identity(
            str(req["path"]), str(_opt(req, "file_key", ""))
        )
        if res is None:
            store.send_message(
                conn, {"status": "BYPASS", "protocol": P, "reason": "resolve_failed"}
            )
            return
        real, mt, sz, fkey = res
        hot_only = bool(_opt(req, "hot_only", False))
        prewarm = bool(_opt(req, "prewarm", False))
        allow_subchunk = bool(_opt(req, "subchunk", False))
        ring = self._active_ring(bool(self._auth_token))
        routed = self._route_layout(fkey, sz, ring, allow_subchunk=allow_subchunk)
        descs, fds = [], []
        try:
            if hot_only:
                cold = []
                for idx, off, ln, ckey, is_hot, owner in routed:
                    desc = {
                        "chunk_key": ckey,
                        "index": idx,
                        "offset": off,
                        "length": ln,
                    }
                    if is_hot and owner is None:
                        got = self.pool.dup_for_read(ckey, False, True)
                        if got is not None:
                            desc["fd_index"] = len(fds)
                            fds.append(got[0])
                            descs.append(desc)
                            continue
                        cold.append((idx, off, ln, ckey, None))
                    elif is_hot and owner is not None:
                        desc["host"], desc["port"] = owner["host"], owner["port"]
                        descs.append(desc)
                    else:
                        cold.append((idx, off, ln, ckey, owner))
                if cold:
                    close_fds(fds)
                    fds.clear()
                    if prewarm:
                        self._schedule_prewarm(real, mt, sz, fkey, cold)
                    store.send_message(
                        conn,
                        {
                            "status": "MISS",
                            "protocol": P,
                            "reason": "cold_miss",
                            "hot_chunks": len(routed) - len(cold),
                            "total_chunks": len(routed),
                        },
                    )
                    return
                rep = {"status": "OK", "protocol": P, "chunks": descs}
                if self._auth_token:
                    rep["auth_token"] = self._auth_token
                store.send_message(conn, rep, fds=fds)
                return

            for idx, off, ln, ckey, _is_hot, owner in routed:
                desc = {
                    "chunk_key": ckey,
                    "index": idx,
                    "offset": off,
                    "length": ln,
                }
                if owner is None or owner["peer_id"] == self.peer_id:
                    got = self._get_or_fill_fd(
                        ckey, real, mt, sz, fkey, False, off=off, ln=ln
                    )
                    if got is None:
                        reason = self.pool.last_bypass_reason() or "memfd_unavailable"
                        store.send_message(
                            conn, {"status": "BYPASS", "protocol": P, "reason": reason}
                        )
                        return
                    desc["fd_index"] = len(fds)
                    fds.append(got[0])
                else:
                    desc["host"], desc["port"] = owner["host"], owner["port"]
                descs.append(desc)
            rep = {"status": "OK", "protocol": P, "chunks": descs}
            if self._auth_token:
                rep["auth_token"] = self._auth_token
            store.send_message(conn, rep, fds=fds)
        finally:
            close_fds(fds)

    def _clear_peer_inv_locked(self, pid):
        old = self._peer_chunks.pop(pid, None)
        if old:
            for ck in old:
                owners = _opt(self._chunk_owners, ck)
                if owners is not None:
                    owners.discard(pid)
                    if not owners:
                        self._chunk_owners.pop(ck, None)
        self._peer_inv_ver.pop(pid, None)
        self._peer_sent_ver.pop(pid, None)

    def _prune_peers_locked(self, now, cap=_MAX_LIVE_PEERS):
        dl = self._dead_timeout
        dead = [k for k, p in self._live_peers.items() if now - p["last_seen"] > dl]
        for pid in dead:
            self._live_peers.pop(pid, None)
            self._clear_peer_inv_locked(pid)
        while len(self._live_peers) > cap:
            oldest = min(
                self._live_peers, key=lambda pid: self._live_peers[pid]["last_seen"]
            )
            self._live_peers.pop(oldest, None)
            self._clear_peer_inv_locked(oldest)

    def _is_allowed_peer(self, conn_ip, peer_host, peer_port):
        if not peer_host or peer_port <= 0 or not _hosts_match(conn_ip, peer_host):
            return False
        for pass_idx in range(2):
            for h, p in self._configured_peers():
                if p == peer_port and (_hosts_match(conn_ip, h) or h == peer_host):
                    return True
            if pass_idx == 0 and self._redis_uri:
                self._sync_redis_once()
            else:
                break
        return False

    def _apply_peer_inv_locked(self, pid, epoch, adv_ver, msg):
        if "inv_keys" in msg:
            prev = _opt(self._peer_inv_ver, pid)
            if prev is not None and prev[0] != epoch:
                self._peer_sent_ver.pop(pid, None)
            new_s = set(str(x) for x in (_opt(msg, "inv_keys") or ()))
            old_s = _opt(self._peer_chunks, pid) or set()
            for ck in old_s - new_s:
                owners = _opt(self._chunk_owners, ck)
                if owners is not None:
                    owners.discard(pid)
                    if not owners:
                        self._chunk_owners.pop(ck, None)
            for ck in new_s - old_s:
                self._chunk_owners.setdefault(ck, set()).add(pid)
            self._peer_chunks[pid] = new_s
            self._peer_inv_ver[pid] = (epoch, int(_opt(msg, "inv_ver", adv_ver)))
            return False
        if "inv_added" in msg or "inv_removed" in msg:
            prev = _opt(self._peer_inv_ver, pid)
            base = int(_opt(msg, "inv_base", -1))
            if prev is None or prev[0] != epoch or prev[1] != base:
                return True
            cur_s = self._peer_chunks.setdefault(pid, set())
            for raw_k in _opt(msg, "inv_removed") or ():
                ck = str(raw_k)
                cur_s.discard(ck)
                owners = _opt(self._chunk_owners, ck)
                if owners is not None:
                    owners.discard(pid)
                    if not owners:
                        self._chunk_owners.pop(ck, None)
            for raw_k in _opt(msg, "inv_added") or ():
                ck = str(raw_k)
                cur_s.add(ck)
                self._chunk_owners.setdefault(ck, set()).add(pid)
            self._peer_inv_ver[pid] = (epoch, int(_opt(msg, "inv_ver", adv_ver)))
            return False
        if adv_ver <= 0:
            prev = _opt(self._peer_inv_ver, pid)
            if prev is None or prev[0] != epoch:
                self._clear_peer_inv_locked(pid)
                self._peer_chunks[pid] = set()
                self._peer_inv_ver[pid] = (epoch, 0)
            return False
        prev = _opt(self._peer_inv_ver, pid)
        if prev is None or prev[0] != epoch or prev[1] != adv_ver:
            return True
        return False

    def _record_peer(self, raw_peer, msg=None):
        if type(raw_peer) is not dict or not _opt(raw_peer, "peer_id"):
            return False
        ks = ("peer_id", "host", "port", "max_bytes", "used_bytes", "free_bytes")
        ep = int(_opt(raw_peer, "epoch", 0))
        iv = int(_opt(raw_peer, "inv_ver", 0))
        caps = tuple(str(x) for x in (_opt(raw_peer, "caps") or ()))
        ac_raw = _opt(raw_peer, "avail_cap", None)
        if ac_raw is None:
            mb = max(0, int(raw_peer["max_bytes"]))
            ub = max(0, int(raw_peer["used_bytes"]))
            fb = max(0, int(raw_peer["free_bytes"]))
            ac = mb if (mb > 0 and ub >= mb) else min(mb, ub + fb)
        else:
            ac = max(0, int(ac_raw))
        p = make_peer(*[raw_peer[k] for k in ks], ep, iv, caps, avail_cap=ac)
        p["last_seen"] = time.monotonic()
        pid = p["peer_id"]
        if pid == self.peer_id:
            return False
        need_full = False
        with self._peers_lock:
            cap = _MAX_LIVE_PEERS if pid in self._live_peers else _MAX_LIVE_PEERS - 1
            self._prune_peers_locked(p["last_seen"], cap)
            self._live_peers[pid] = p
            if msg is not None:
                need_full = self._apply_peer_inv_locked(pid, ep, iv, msg)
        return need_full

    def _find_cached_peer(self, ckey, ring):
        with self._peers_lock:
            owner_ids = _opt(self._chunk_owners, ckey)
            if not owner_ids:
                return None
            cands = [
                p
                for p in ring
                if p["peer_id"] != self.peer_id and p["peer_id"] in owner_ids
            ]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        return select_owner(ckey, [{**p, "free_bytes": 1} for p in cands], 0)

    def _dedup_redundant_chunks(self):
        ring = self._active_ring(bool(self._auth_token))
        if len(ring) <= 1:
            return 0
        now, fresh = time.monotonic(), self._hb_interval * 2.5
        local_keys = self.pool.list_keys()
        if not local_keys:
            return 0
        by_pid = {p["peer_id"]: p for p in ring}
        to_drop = []
        with self._peers_lock:
            for ck in local_keys:
                owner_ids = _opt(self._chunk_owners, ck)
                if not owner_ids:
                    continue
                holders = [{"peer_id": self.peer_id, "free_bytes": 1}]
                for pid in owner_ids:
                    if pid == self.peer_id:
                        continue
                    p = _opt(by_pid, pid)
                    if (
                        p is not None
                        and now - float(_opt(p, "last_seen", now)) <= fresh
                    ):
                        holders.append({"peer_id": pid, "free_bytes": 1})
                if len(holders) > 1:
                    keeper = select_owner(ck, holders, 0)
                    if keeper is not None and keeper["peer_id"] != self.peer_id:
                        to_drop.append(ck)
        dropped = 0
        for ck in to_drop:
            if self.pool.drop_if_unpinned(ck):
                dropped += 1
        return dropped

    def _handle_heartbeat(self, conn, req):
        rp = _opt(req, "peer")
        if type(rp) is not dict or not _opt(rp, "peer_id"):
            self._reply_tcp(conn, "ERR", error="invalid_peer")
            return
        try:
            cip = conn.getpeername()[0]
        except OSError:
            cip = ""
        pid, h, port = str(rp["peer_id"]), str(rp["host"]), int(rp["port"])
        if pid != f"{h}:{port}" or not self._is_allowed_peer(cip, h, port):
            self._reply_tcp(conn, "ERR", error="peer_not_allowed")
            return
        need_full = self._record_peer(rp, req)
        peer_wants_inv = (
            ("inv" in _opt(rp, "caps", ()))
            or ("known_epoch" in req)
            or bool(_opt(req, "want_inv", False))
        )
        extra = {}
        if peer_wants_inv:
            if need_full:
                extra["want_inv"] = True
            k_ep = int(_opt(req, "known_epoch", -1))
            k_v = int(_opt(req, "known_inv_ver", -1))
            if _opt(req, "want_inv", False) or k_ep != self._epoch:
                k_v = -1
            cur_v, base_v, full_keys, added, removed = self.pool.inventory_diff(k_v)
            if full_keys is not None:
                extra["inv_ver"] = cur_v
                extra["inv_keys"] = full_keys
            elif added or removed:
                extra["inv_ver"] = cur_v
                extra["inv_base"] = base_v
                extra["inv_added"] = added
                extra["inv_removed"] = removed
        sp = self._self_peer()
        if peer_wants_inv:
            sp["inv_ver"] = cur_v
        self._reply_tcp(conn, "OK", peer=sp, **extra)

    def _close_conn(self, conn):
        with self._conns_lock:
            self._conns.discard(conn)
        _qclose(conn)

    def _run_io_conn(self, conn, req):
        try:
            self._send_range(conn, req)
        except Exception as exc:
            logging.debug("TCP IO error: %s", exc)
        finally:
            self._close_conn(conn)

    def _run_rdma_conn(self, conn, init_req):
        me = threading.current_thread()
        try:
            self._handle_rdma_session(conn, init_req)
        except Exception as exc:
            logging.debug("TCP RDMA session error: %s", exc)
        finally:
            self._rdma_sem.release()
            with self._conns_lock:
                self._rdma_threads.discard(me)
            self._close_conn(conn)

    def _handle_tcp(self, conn):
        with self._conns_lock:
            self._conns.add(conn)
        handed_off = False
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(min(10.0, DEFAULT_RPC_TIMEOUT_S))
            req, _ = read_tcp_header(conn)
            if not _verify_frame(req, self._auth_token):
                self._reply_tcp(conn, "ERR", sign=False, error="unauthorized")
                return
            op = _opt(req, "op")
            if op == "HEARTBEAT":
                self._handle_heartbeat(conn, req)
            elif op == "PREWARM":
                self._handle_prewarm_tcp(conn, req)
            elif op == "GET_RANGE":
                conn.settimeout(DEFAULT_RPC_TIMEOUT_S)
                self._io_executor.submit(self._run_io_conn, conn, req)
                handed_off = True
            elif op == "RDMA_CONNECT":
                if not self._rdma_sem.acquire(blocking=False):
                    self._reply_tcp(conn, "FALLBACK_TCP", reason="rdma_session_limit")
                    return
                t = None
                try:
                    t = threading.Thread(
                        target=self._run_rdma_conn,
                        args=(conn, req),
                        name="ckpt_rdma_sess",
                        daemon=True,
                    )
                    with self._conns_lock:
                        self._rdma_threads.add(t)
                    t.start()
                    handed_off = True
                except BaseException:
                    if t is not None:
                        with self._conns_lock:
                            self._rdma_threads.discard(t)
                    self._rdma_sem.release()
                    raise
            else:
                self._reply_tcp(conn, "ERR", error=f"unknown op: {op}")
        except Exception as exc:
            logging.debug("TCP error: %s", exc)
        finally:
            if not handed_off:
                self._close_conn(conn)

    def _match_rails(self, init_req):
        raw = _opt(init_req, "rails")
        src = raw if (type(raw) is list and raw) else [init_req]
        c_rails = src[: len(self._rdma_ctxs)]
        pairs, used = [None] * len(c_rails), set()
        for i, rr in enumerate(c_rails):
            d = str(_opt(rr, "dev", "")) if type(rr) is dict else ""
            if d:
                for si, sc in enumerate(self._rdma_ctxs):
                    if si not in used and ckpt_rdma.rail_key(sc[1]) == d:
                        pairs[i] = sc
                        used.add(si)
                        break
        rem = iter(sc for si, sc in enumerate(self._rdma_ctxs) if si not in used)
        primary = [
            (pairs[i] if pairs[i] is not None else next(rem), c_rails[i])
            for i in range(len(c_rails))
        ]
        eraw = _opt(init_req, "extra_rails")
        esrc = eraw if type(eraw) is list else []
        ecap = max(0, min(32, len(self._rdma_ctxs) * 4) - len(primary))
        by_dev = {ckpt_rdma.rail_key(sc[1]): sc for sc in self._rdma_ctxs}
        extra = []
        for idx, rr in enumerate(esrc[:ecap]):
            d = str(_opt(rr, "dev", "")) if type(rr) is dict else ""
            sc = _opt(by_dev, d) if d else None
            if sc is None:
                sc = self._rdma_ctxs[idx % len(self._rdma_ctxs)]
            extra.append((sc, rr))
        return primary, extra

    def _rdma_lease_reply(self, conn, req, sess_ctxs, held):
        p, fk = str(_opt(req, "path", "")), str(_opt(req, "file_key", ""))
        res = self._resolve_chunk(p, fk, True, req)
        if res is None:
            self._reply_tcp(conn, "BYPASS", reason="resolve_failed")
            return
        real, mt, sz, fkey, ckey, off, ln = res
        hot_only = bool(_opt(req, "hot_only", False))
        no_digest = bool(_opt(req, "no_digest", False))
        info = self.pool.acquire_rdma_lease(ckey, sess_ctxs)
        if (
            info is None
            and not hot_only
            and self.pool.fill_from_file(ckey, real, mt, sz, off, ln, file_key=fkey)
        ):
            info = self.pool.acquire_rdma_lease(ckey, sess_ctxs)
        if info is None:
            if not self.pool.has_key(ckey):
                rs = (
                    "cold_miss"
                    if hot_only
                    else (self.pool.last_bypass_reason() or "memfd_unavailable")
                )
                self._reply_tcp(conn, "BYPASS", reason=rs)
            else:
                self._reply_tcp(conn, "FALLBACK_TCP", reason="mr_reg_failed")
            return
        bi = None if no_digest else self.pool.get_block_digests(ckey)
        if not no_digest and bi is None:
            self.pool.release_rdma_lease(ckey, info[3])
            rs = (
                "cold_miss"
                if hot_only
                else (self.pool.last_bypass_reason() or "memfd_unavailable")
            )
            self._reply_tcp(conn, "BYPASS", reason=rs)
            return
        held.setdefault(ckey, []).append(info[3])
        b64 = "" if no_digest else base64.b64encode(bi[1]).decode("ascii")
        kw = {
            "chunk_key": ckey,
            "raddr": info[0],
            "rkey": info[1][0],
            "rkeys": info[1],
            "lease_id": info[3],
        }
        kw.update(
            {
                "length": info[2],
                "digest_block_bytes": 0 if no_digest else bi[0],
                "block_digests": b64,
            }
        )
        self._reply_tcp(conn, "OK", **kw)

    def _handle_rdma_session(self, conn, init_req):
        if not self._rdma_ctxs:
            self._reply_tcp(conn, "FALLBACK_TCP", reason="no_rdma")
            return
        _enable_keepalive(conn)
        qps, srv_hs, sess_ctxs, held = [], [], [], {}
        try:
            primary_pairs, extra_pairs = self._match_rails(init_req)
            extra_srv_hs = []
            for is_extra, (s_ptr, s_info), rr in [
                *((False, s, r) for s, r in primary_pairs),
                *((True, s, r) for s, r in extra_pairs),
            ]:
                cr = ckpt_rdma.qp_create(s_ptr, s_info)
                if cr is None:
                    if is_extra:
                        break
                    raise OSError("qp_create failed")
                qps.append(cr[0])
                ckpt_rdma.qp_connect(cr[0], rr)
                (extra_srv_hs if is_extra else srv_hs).append(cr[1])
                sess_ctxs.append(s_ptr)
            if not srv_hs:
                raise OSError("qp_create failed")
        except Exception:
            _destroy_qps(qps)
            self._reply_tcp(conn, "FALLBACK_TCP", reason="qp_connect_failed")
            return
        try:
            rep_kw = {"rails": srv_hs}
            if extra_srv_hs:
                rep_kw["extra_rails"] = extra_srv_hs
            self._reply_tcp(conn, "OK", **srv_hs[0], **rep_kw)
            conn.settimeout(min(600.0, max(120.0, DEFAULT_RPC_TIMEOUT_S * 4)))
            while not self._stop_ev.is_set():
                try:
                    req, _ = read_tcp_header(conn)
                except (EOFError, OSError, CkptCacheError):
                    break
                if not _verify_frame(req, self._auth_token):
                    self._reply_tcp(conn, "ERR", sign=False, error="unauthorized")
                    break
                op = _opt(req, "op")
                if op == "RDMA_LEASE":
                    self._rdma_lease_reply(conn, req, sess_ctxs, held)
                elif op == "RDMA_RELEASE":
                    ckey, lid = str(req["chunk_key"]), int(_opt(req, "lease_id", 0))
                    ids = _opt(held, ckey)
                    rel_id = None
                    if ids:
                        if lid == 0:
                            rel_id = ids.pop(0)
                        elif lid > 0 and lid in ids:
                            ids.remove(lid)
                            rel_id = lid
                        if not ids:
                            held.pop(ckey, None)
                    if rel_id is not None:
                        self.pool.release_rdma_lease(ckey, rel_id)
                    self._reply_tcp(conn, "OK")
                else:
                    self._reply_tcp(conn, "ERR", error=f"unknown op: {op}")
        except Exception as exc:
            logging.warning("RDMA session error: %s", exc)
        finally:
            [
                self.pool.release_rdma_lease(k, lid)
                for k, ids in held.items()
                for lid in ids
            ]
            _destroy_qps(qps)

    def _send_range(self, conn, req):
        p, fk = str(_opt(req, "path", "")), str(_opt(req, "file_key", ""))
        res = self._resolve_chunk(p, fk, True, req)
        if res is None:
            self._reply_tcp(conn, "BYPASS", payload_len=0, reason="resolve_failed")
            return
        real, mt, sz, fkey, ckey, off, ln = res
        hot_only = bool(_opt(req, "hot_only", False))
        got = self._get_or_fill_fd(
            ckey, real, mt, sz, fkey, True, off=off, ln=ln, hot_only=hot_only
        )
        if got is None:
            rs = (
                "cold_miss"
                if hot_only
                else (self.pool.last_bypass_reason() or "memfd_unavailable")
            )
            self._reply_tcp(conn, "BYPASS", payload_len=0, reason=rs)
            return
        dup_fd, size_b = got
        bi = self.pool.get_block_digests(ckey)
        rel, length = int(_opt(req, "rel_offset", 0)), int(_opt(req, "length", 0))
        try:
            blk, digs = (bi[0], bi[1]) if bi is not None else (0, b"")
            aligned = _align_blocks(rel, length, size_b, blk, digs) if bi else None
            if aligned is None:
                self._reply_tcp(conn, "ERR", error="range_out_of_bounds")
                return
            a0, a1 = aligned
            dslice = digs[(a0 // blk) * 16 : ((a1 + blk - 1) // blk) * 16]
            rem = a1 - a0
            b64 = base64.b64encode(dslice if length > 0 else b"").decode("ascii")
            kw = {"payload_len": rem, "aligned_start": a0}
            kw["digest_block_bytes"], kw["block_digests"] = blk, b64
            self._reply_tcp(conn, "OK", **kw)
            if rem > 0:
                conn.settimeout(DEFAULT_RPC_TIMEOUT_S)
                with os.fdopen(dup_fd, "rb", closefd=False) as f:
                    if conn.sendfile(f, offset=a0, count=rem) != rem:
                        raise EOFError("short sendfile")
        finally:
            close_fds((dup_fd,))

    def _probe_one_peer(self, h, p, sd, tmo):
        pid = f"{h}:{p}"
        with self._peers_lock:
            seen_ep, seen_v = _opt(self._peer_inv_ver, pid) or (-1, -1)
            sent_ep, sent_v = _opt(self._peer_sent_ver, pid) or (-1, -1)
        since = sent_v if sent_ep == self._epoch else -1
        cur_v, base_v, full_keys, added, removed = self.pool.inventory_diff(since)
        req = {
            "op": "HEARTBEAT",
            "peer": {**sd, "inv_ver": cur_v},
            "known_epoch": seen_ep,
            "known_inv_ver": seen_v,
        }
        if full_keys is not None:
            req["inv_ver"] = cur_v
            req["inv_keys"] = full_keys
        elif added or removed:
            req["inv_ver"] = cur_v
            req["inv_base"] = base_v
            req["inv_added"] = added
            req["inv_removed"] = removed
        try:
            resp = _tcp_rpc(h, p, req, tmo, tmo, token=self._auth_token)
            rp = _opt(resp, "peer")
            if _opt(resp, "status") == "OK" and type(rp) is dict:
                mh = _hosts_match(h, str(_opt(rp, "host", "")))
                if mh and int(_opt(rp, "port", 0)) == p:
                    rpid = str(rp["peer_id"])
                    if _opt(resp, "want_inv", False):
                        with self._peers_lock:
                            self._peer_sent_ver.pop(rpid, None)
                    elif (
                        full_keys is not None
                        or added
                        or removed
                        or sent_ep != self._epoch
                    ):
                        with self._peers_lock:
                            self._peer_sent_ver[rpid] = (self._epoch, cur_v)
                    if self._record_peer(rp, resp):
                        with self._peers_lock:
                            self._peer_inv_ver.pop(rpid, None)
        except (OSError, CkptCacheError, EOFError, ValueError):
            pass

    def _probe_peers_once(self):
        peers = self._configured_peers() if self._auth_token else []
        if not peers:
            return
        sd, local = self._self_peer(), {"127.0.0.1", "localhost"}
        tmo = min(0.5, max(CONNECT_TIMEOUT_S, self._hb_interval / 2.0))
        targets = []
        for h, p in peers:
            same_lo = h in local and self._advertise_host in local
            if p == self.bound_port and (h == self._advertise_host or same_lo):
                continue
            targets.append((h, p))
        if not targets:
            return
        if len(targets) == 1:
            self._probe_one_peer(targets[0][0], targets[0][1], sd, tmo)
            return
        ex = _lazy_pool(self._peers_lock, self._hb_pool_ref, 4, "ckpt_hb", cap=8)
        list(ex.map(lambda hp: self._probe_one_peer(hp[0], hp[1], sd, tmo), targets))

    def _background_loop(self):
        last_hb, last_wm, last_st = 0.0, 0.0, time.monotonic()
        while not self._stop_ev.is_set():
            now = time.monotonic()
            if self._auth_token and now - last_hb >= self._hb_interval:
                with self._peers_lock:
                    self._prune_peers_locked(now)
                self._sync_redis_once()
                self._probe_peers_once()
                self._dedup_redundant_chunks()
                last_hb = time.monotonic()
            if now - last_wm >= 2.0:
                self.pool.evict_to_watermark()
                last_wm = time.monotonic()
            if now - last_st >= _STATS_INTERVAL_S:
                st = self.pool.stats()
                gb = st["mem_used_bytes"] / (1 << 30)
                n_ring = len(self._active_ring(True))
                logging.info("ckpt_cache stats: %s gb=%.2f peers=%d", st, gb, n_ring)
                last_st = time.monotonic()
            self._stop_ev.wait(0.2)


def main(argv=None):
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt)
    p = argparse.ArgumentParser(description="RTP-LLM Host-RAM ckpt_store daemon")
    sub = p.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve")
    for f, k, t, d, _ in _OPT_SPECS:
        if f is not None:
            serve.add_argument(f, dest=k, type=t, default=d)
    serve.add_argument("--peers", action="append", default=[])
    [
        sub.add_parser(n).add_argument("--socket", default=DEFAULT_SOCKET)
        for n in ("status", "clear", "stop")
    ]
    args = p.parse_args(argv)
    if args.cmd != "serve":
        cli = CkptCacheClient(args.socket, timeout_s=5.0, allow_rdma=False)
        rep = cli._uds_call({"op": args.cmd.upper()})[0]
        print(rep)
        return 0 if _opt(rep, "status") == "OK" else 1
    am, kw = vars(args), {"peers": args.peers}
    for f, k, _, _, sc in _OPT_SPECS:
        if f is not None:
            v = am[k]
            kw[k] = int(max(0.0, v) * sc) if (sc > 1 and v is not None) else v
    daemon = CkptCacheDaemon(**kw)
    signal.signal(signal.SIGTERM, lambda *_: daemon.stop())
    signal.signal(signal.SIGINT, lambda *_: daemon.stop())
    daemon.start()
    try:
        daemon.wait_forever()
    finally:
        daemon.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
