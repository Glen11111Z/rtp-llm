"""Pure-stdlib ctypes wrapper for `_ckpt_rdma.so` (1-sided RDMA Read + TCP fallback)."""

import ctypes as _c
import importlib.util
import os

MR_LOCAL_WRITE, MR_REMOTE_READ = 1, 2
_P, _U8, _U16 = _c.POINTER, _c.c_uint8, _c.c_uint16
_U32, _U64 = _c.c_uint32, _c.c_uint64


class RdmaInfo(_c.Structure):
    _ks = "port_num active_mtu link_layer gid_index max_rd_atomic _pad".split()
    _fields_ = [("dev_name", _c.c_char * 64), ("gid", _U8 * 16), ("lid", _U16)] + [
        (k, _U8) for k in _ks
    ]
    device_name = property(lambda s: s.dev_name.decode("utf-8", errors="replace"))
    gid_hex = property(lambda s: bytes(s.gid).hex())


_T = dict(zip("izqu", (_c.c_int, _c.c_size_t, _U64, _U32)))
_T.update(zip("hbvs", (_U16, _U8, _c.c_void_p, _c.c_char_p)))
_T.update(zip("PBIRn", (_P(_U32), _P(_U8), _P(_c.c_int), _P(RdmaInfo), None)))
_SIGS = (
    "mmap_ro:iz:q mmap_priv_rw:iz:q munmap:qz:n list_devs:vz:i open:sR:v close:v:n"
    " reg_mr:vqziPPI:v dereg_mr:v:n qp_create:vPP:v qp_connect:vuuhBb:i"
    " read:vququui:i read_multi:vvvvvvii:i qp_destroy:v:n"
)


def _load_library():
    sp = importlib.util.find_spec("rtp_ckpt_cache")
    dirs = [os.path.dirname(os.path.abspath(__file__))]
    if sp and sp.origin:
        dirs.append(os.path.dirname(sp.origin))
    for d in dirs:
        try:
            p = os.path.join(d, "_ckpt_rdma.so")
            lib = _c.CDLL(p) if os.path.isfile(p) else None
            if lib is None:
                continue
            for spec in _SIGS.split():
                nm, args, ret = spec.split(":")
                fn = lib[f"ckpt_rdma_{nm}"]
                fn.argtypes, fn.restype = [_T[x] for x in args], _T[ret]
                lib.__dict__[f"ckpt_rdma_{nm}"] = fn
            return lib
        except (OSError, AttributeError):
            pass


_LIB = _load_library()
is_library_loaded = lambda: _LIB is not None
mmap_ro = lambda fd, ln: int(_LIB.ckpt_rdma_mmap_ro(fd, ln)) if _LIB else 0
mmap_priv_rw = lambda fd, ln: int(_LIB.ckpt_rdma_mmap_priv_rw(fd, ln)) if _LIB else 0
munmap = lambda a, ln: _LIB.ckpt_rdma_munmap(a, ln) if _LIB and a and ln > 0 else None
close_ctx = lambda p: _LIB.ckpt_rdma_close(p) if _LIB and p else None
dereg_mr = lambda p: _LIB.ckpt_rdma_dereg_mr(p) if _LIB and p else None
qp_destroy = lambda p: _LIB.ckpt_rdma_qp_destroy(p) if _LIB and p else None
open_ctx = lambda dev="": (open_ctxs(dev, max_nics=1) or [None])[0]
qp_read = lambda q, la, lk, ra, rk, n, t: qp_read_multi([(q, la, lk, ra, rk, n)], t)


def list_devs():
    if _LIB is None:
        return []
    buf = _c.create_string_buffer(2048)
    n = _LIB.ckpt_rdma_list_devs(_c.cast(buf, _c.c_void_p), 2048)
    raw = buf.value.decode("utf-8", "replace") if n > 0 else ""
    return [d for d in raw.split(",") if d]


def dev_name_numa_node(dev):
    if not dev:
        return -1
    try:
        with open(
            f"/sys/class/infiniband/{dev}/device/numa_node", encoding="utf-8"
        ) as f:
            val = int(f.read().strip())
        return val if val >= 0 else -1
    except (OSError, ValueError):
        return -1


def dev_numa_node(info):
    return dev_name_numa_node(info.device_name) if info is not None else -1


def rail_key(info):
    if info is None:
        return ""
    dev = info.device_name
    p = f"/sys/class/infiniband/{dev}/ports/{int(info.port_num)}/gid_attrs/ndevs/{int(info.gid_index)}"
    try:
        with open(p, encoding="utf-8") as f:
            nd = f.read().strip()
        if nd.startswith("eth") or nd.startswith("bond"):
            return nd
    except OSError:
        pass
    return dev


def rail_qps_per_dev(info):
    if info is None:
        return 1
    dev = info.device_name
    p = f"/sys/class/infiniband/{dev}/ports/{int(info.port_num)}/gid_attrs/ndevs/{int(info.gid_index)}"
    try:
        with open(p, encoding="utf-8") as f:
            nd = f.read().strip()
        if nd:
            with open(f"/sys/class/net/{nd}/bonding/slaves", encoding="utf-8") as sf:
                slaves = sf.read().split()
            if slaves:
                return min(2, max(1, len(slaves)))
    except OSError:
        pass
    # bonding/slaves is often hidden inside container netns; fall back to the
    # advertised port rate (>=400G means a 2x200G LAG) or the bond naming.
    if dev.startswith("mlx5_bond_"):
        return 2
    try:
        with open(
            f"/sys/class/infiniband/{dev}/ports/{int(info.port_num)}/rate",
            encoding="utf-8",
        ) as rf:
            if float(rf.read().split()[0]) >= 400.0:
                return 2
    except (OSError, ValueError, IndexError):
        pass
    return 1


def open_ctxs(dev_spec="", max_nics=8, preferred_numa=-1):
    if _LIB is None or max_nics <= 0:
        return []
    sp = dev_spec.strip()
    if sp:
        devs = [d.strip() for d in sp.split(",") if d.strip()]
    else:
        devs = list_devs() or [""]
        if preferred_numa >= 0:
            numa_devs = [
                d for d in devs if d and dev_name_numa_node(d) == preferred_numa
            ]
            if len(numa_devs) >= 4:
                devs = numa_devs
            elif numa_devs:
                # Too few local NICs to saturate the host: keep every NIC but
                # put the NUMA-local ones first.
                numa_set = set(numa_devs)
                devs = numa_devs + [d for d in devs if d not in numa_set]
    out = []
    for d in devs[:max_nics]:
        info = RdmaInfo()
        ptr = _LIB.ckpt_rdma_open(d.encode() if d else b"", _c.byref(info))
        if ptr:
            out.append((int(ptr), info))
    out.sort(key=lambda x: rail_key(x[1]))
    return out


def reg_mr(ctx_ptr, addr, length, lw=False, rr=False):
    if not ctx_ptr or _LIB is None or addr == 0 or length <= 0:
        return 0, 0, 0, 22
    fl = (MR_LOCAL_WRITE if lw else 0) | (MR_REMOTE_READ if rr else 0)
    lk, rk, err, by = _U32(0), _U32(0), _c.c_int(0), _c.byref
    p = _LIB.ckpt_rdma_reg_mr(ctx_ptr, addr, length, fl, by(lk), by(rk), by(err))
    return int(p or 0), int(lk.value), int(rk.value), int(err.value)


def qp_create(ctx_ptr, info):
    if not ctx_ptr or _LIB is None:
        return None
    qp, psn = _U32(0), _U32(0)
    ptr = _LIB.ckpt_rdma_qp_create(ctx_ptr, _c.byref(qp), _c.byref(psn))
    if not ptr:
        return None
    hs = {
        "qpn": int(qp.value),
        "psn": int(psn.value),
        "lid": int(info.lid),
        "gid": info.gid_hex,
        "mtu": int(info.active_mtu),
        "dev": rail_key(info),
    }
    return int(ptr), hs


def qp_connect(qp_ptr, peer):
    if not qp_ptr or _LIB is None:
        raise OSError("RDMA QP closed")
    gid_b = bytes.fromhex(str(peer["gid"]))
    if len(gid_b) != 16:
        raise ValueError(f"invalid GID length: {len(gid_b)}")
    lid = int(peer["lid"]) if "lid" in peer else 0
    mtu = int(peer["mtu"]) if "mtu" in peer else 0
    arr = (_U8 * 16).from_buffer_copy(gid_b)
    rc = _LIB.ckpt_rdma_qp_connect(
        qp_ptr, int(peer["qpn"]), int(peer["psn"]), lid, arr, mtu
    )
    if rc != 0:
        raise OSError(f"ckpt_rdma_qp_connect failed: rc={rc}")


def qp_read_multi(ops, tmo):
    if not ops:
        return
    if _LIB is None or any(not o[0] for o in ops):
        raise OSError("RDMA QP closed")
    n, ts = len(ops), (_c.c_void_p, _U64, _U32, _U64, _U32, _U32)
    rc = _LIB.ckpt_rdma_read_multi(
        *[(t * n)(*[o[i] for o in ops]) for i, t in enumerate(ts)], n, tmo
    )
    if rc != 0:
        raise OSError(f"ckpt_rdma_read_multi failed: rc={rc}")
