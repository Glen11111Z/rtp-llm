"""Pure-stdlib unit, multi-NIC RDMA ABI/MR, security & 4-node chaos tests."""

import ctypes, errno, fcntl, importlib, io, os, socket, sys, threading, time, types, unittest
from unittest.mock import MagicMock, patch
from rtp_llm.resident_weights import ckpt_rdma, ckpt_store as cs, store
from rtp_llm.resident_weights.test import _ckpt_test_util as tu


def _fake_redis(zs, lock):
    class _R:
        @classmethod
        def from_url(cls, _u, **k):
            assert k["protocol"] == 2
            return cls()

        pipeline, close = (lambda s: s), (lambda s: None)

        def __init__(s):
            s.ops = []

        def _q(s, op, *a):
            s.ops.append((op, *a))
            return s

        zadd = lambda s, k, m: s._q("zadd", k, m)
        zremrangebyscore = lambda s, k, _a, b: s._q("rem", k, float(b[1:]))
        expire = lambda s, k, _t: s._q("exp", k)
        zrangebyscore = lambda s, k, a, _b: s._q("rng", k, float(a[1:]))

        def zrem(s, k, *ms):
            with lock:
                c = zs[k] if k in zs else {}
                return sum(1 for m in ms if c.pop(m, None) is not None)

        def execute(s):
            ops, s.ops, out = s.ops, [], []
            with lock:
                for op, k, *a in ops:
                    c = zs.setdefault(k, {})
                    if op == "zadd":
                        c.update({m: float(v) for m, v in a[0].items()})
                        out.append(len(a[0]))
                    elif op == "rem":
                        [c.pop(m, None) for m in [m for m, v in c.items() if v < a[0]]]
                        out.append(0)
                    else:
                        out.append(
                            sorted(m for m, v in c.items() if v >= a[0])
                            if op == "rng"
                            else True
                        )
            return out

    return types.SimpleNamespace(Redis=_R)


def _read_plan(cli, pl, owners=None):
    out = bytearray()
    for c in pl.chunks:
        if c.is_local:
            owners is not None and owners.add("local")
            out.extend(os.pread(c.fd, c.length, 0))
            continue
        owners is not None and owners.add(f"{c.host}:{c.port}")
        buf, part = bytearray(256 * 1024), bytearray(c.length)
        mv = memoryview(buf)
        cb = lambda bo, do, n, p=part, b=buf: p.__setitem__(
            slice(do, do + n), b[bo : bo + n]
        )
        assert cli.stream_remote_range(c, pl, 0, c.length, lambda mv=mv: mv, cb)
        out.extend(part)
    return bytes(out)


class ProtocolPoolAndRdmaTest(tu.CkptTestBase):
    def test_stdlib_framing_hrw_and_rdma_abi(self):
        self.assertNotIn("torch", sys.modules)
        self.assertEqual(ctypes.sizeof(ckpt_rdma.RdmaInfo), 88)
        self.assertIs(type(ckpt_rdma.is_library_loaded()), bool)
        if ckpt_rdma._LIB is not None:
            self.assertIs(ckpt_rdma._LIB.ckpt_rdma_open.restype, ctypes.c_void_p)
        mod = importlib.import_module("rtp_llm.resident_weights.ckpt_store")
        self.assertIs(mod.MemfdPool, cs.MemfdPool)
        c1, c2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        rfd, wfd = os.pipe()
        try:
            os.write(wfd, b"hello-memfd")
            os.close(wfd)
            wfd = -1
            store.send_message(c1, {"op": "TEST", "n": 1}, fds=[rfd])
            hdr, rfds = store.recv_message(c2)
            self.assertEqual(
                (hdr["op"], os.read(rfds[0], 32)), ("TEST", b"hello-memfd")
            )
            store._close(rfds)
            cs.write_tcp_frame(c1, {"op": "PING", "x": 42}, b"payload")
            th, pay = cs.read_tcp_frame(c2)
            self.assertEqual((th["op"], th["x"], pay), ("PING", 42, b"payload"))
        finally:
            cs.close_fds((wfd, rfd))
            c1.close()
            c2.close()
        ps = [cs.make_peer(f"p{i}", "127.0.0.1", 61000 + i, 9, 9, 0) for i in range(4)]
        ow = {cs.select_owner(f"k-{i}", ps, 9)["peer_id"] for i in range(64)}
        a = cs.select_owner("k-10", ps, 9)["peer_id"]
        b = cs.select_owner("k-10", list(reversed(ps)), 9)["peer_id"]
        self.assertEqual((len(ow), a), (4, b))

    def test_sealed_lru_single_flight_watermark_and_deferred_mr(self):
        high = False
        sfn = lambda u: (850 if high and u > 600 else 400, 1000)
        wm = cs.MemfdPool(4096, 0.80, 0.60, sample_fn=sfn)
        try:
            for i in range(3):
                idn = cs.stat_file_identity(self.wb(f"w{i}.bin", bytes([65 + i]) * 300))
                self.assertTrue(wm.fill_from_file(f"wk{i}", *idn, 0, 300))
            high = True
            self.assertGreaterEqual(wm.evict_to_watermark(), 300)
            self.assertLessEqual(wm.stats()["mem_used_bytes"], 600)
        finally:
            wm.close()
        unmap, closed, pool = [], [], cs.MemfdPool(max_bytes=2048)
        idns = [
            cs.stat_file_identity(self.wb(f"{c}.bin", c.encode() * 1024)) for c in "abc"
        ]
        pm = dict(
            mmap_ro=lambda _f, l: 0x1000 + l,
            munmap=lambda a, l: unmap.append((a, l)),
            reg_mr=lambda c, *_a, **_k: (c + 1, 9, 100, 0),
            dereg_mr=closed.append,
        )
        with patch.multiple(ckpt_rdma, **pm):
            loads, lk, bar, res = 0, threading.Lock(), threading.Barrier(6), []

            def loader(p, m, s, off, ln):
                nonlocal loads
                with lk:
                    loads += 1
                time.sleep(0.03)
                return cs.create_sealed_memfd_from_file(p, m, s, off, ln)

            go = lambda: (
                bar.wait(),
                res.append(pool.fill_from_file("k1", *idns[0], 0, 1024, loader)),
            )
            ths = [threading.Thread(target=go) for _ in range(6)]
            [t.start() for t in ths]
            [t.join() for t in ths]
            self.assertEqual((res, loads), ([True] * 6, 1))
            self.assertIsNotNone(pool.acquire_rdma_lease("k1", 77))
            fd1, sz1 = pool.dup_for_read("k1", False)
            self.assertEqual((sz1, fcntl.fcntl(fd1, 1034) & 0xF), (1024, 0xF))
            with self.assertRaises(OSError):
                os.write(fd1, b"X")
            self.assertTrue(pool.fill_from_file("k2", *idns[1], 0, 1024))
            self.assertTrue(pool.fill_from_file("k3", *idns[2], 0, 1024))
            self.assertIsNone(pool.dup_for_read("k1"))
            self.assertEqual((os.pread(fd1, 1024, 0), closed), (b"a" * 1024, []))
            os.close(fd1)
            pool.release_rdma_lease("k1")
            self.assertEqual((len(closed), len(unmap)), (1, 1))
            l1 = pool.acquire_rdma_lease("k1", 77)
            if l1 is None:
                self.assertTrue(pool.fill_from_file("k1", *idns[0], 0, 1024))
                l1 = pool.acquire_rdma_lease("k1", 77)
            self.assertTrue(pool.fill_from_file("k2", *idns[1], 0, 1024))
            self.assertTrue(pool.fill_from_file("k3", *idns[2], 0, 1024))
            self.assertEqual(len(pool._deferred_mrs), 1)
            self.assertTrue(pool.fill_from_file("k1", *idns[0], 0, 1024))
            l2 = pool.acquire_rdma_lease("k1", 77)
            self.assertTrue(pool.fill_from_file("k2", *idns[1], 0, 1024))
            self.assertTrue(pool.fill_from_file("k3", *idns[2], 0, 1024))
            self.assertEqual(len(pool._deferred_mrs), 2)
            self.assertTrue(pool.fill_from_file("k1", *idns[0], 0, 1024))
            l3 = pool.acquire_rdma_lease("k1", 77)
            self.assertNotEqual(l1[3], l2[3])
            self.assertNotEqual(l2[3], l3[3])
            pool.release_rdma_lease("k1", l1[3])
            self.assertEqual((len(closed), len(pool._deferred_mrs)), (2, 1))
            self.assertEqual(pool._rdma_mrs["k1"][4], 1)
            pool.release_rdma_lease("k1", l2[3])
            self.assertEqual((len(closed), len(pool._deferred_mrs)), (3, 0))
            self.assertEqual(pool._rdma_mrs["k1"][4], 1)
            pool.release_rdma_lease("k1", l3[3])
            self.assertEqual(pool._rdma_mrs["k1"][4], 0)
            pool.release_rdma_lease("other", l3[3])
            pool.release_rdma_lease("k1", -1)
            l4 = pool.acquire_rdma_lease("k1", 77)
            self.assertEqual(l4[3], l3[3])
            pool.release_rdma_lease("k1", l4[3])
            pool._deferred_mrs[9999] = [-1, 0, 0, {}, 0, True, False, 9999, "k1"]
            pool._mr_by_id[9999] = pool._deferred_mrs[9999]
            pool.clear()
            self.assertEqual((pool._deferred_mrs, pool._mr_by_id), ({}, {}))
            pool.close()

    def test_rdma_session_deferred_mr_stale_release_and_leak_free(self):
        tok = "rdma_sess_tok"
        files = [self.wb(f"f{i}.safetensors", bytes([65 + i]) * 1024) for i in range(3)]
        ids = [cs.stat_file_identity(p) for p in files]
        fks = [cs.make_file_key(*ident) for ident in ids]
        cks = [f"{fk}:0" for fk in fks]
        sinfo = ckpt_rdma.RdmaInfo()
        sinfo.dev_name = b"mlx5_0"
        sinfo.gid = (ctypes.c_uint8 * 16)(*([1] * 16))
        lk, next_addr, next_mr = threading.Lock(), 0x10000, 1000
        mmaps, unmaps, regs, deregs = [], [], [], []
        live_fds, counts = set(), [0, 0]
        orig_open, orig_dup = os.open, os.dup
        orig_memfd, orig_close_fds = cs._MEMFD, cs.close_fds

        def tracked_open(path, flags, *a, **kw):
            fd = orig_open(path, flags, *a, **kw)
            if type(path) is str and path.startswith((self.tmpdir, "/proc/self/fd/")):
                with lk:
                    live_fds.add(fd)
                    counts[0] += 1
            return fd

        def tracked_dup(fd):
            nfd = orig_dup(fd)
            with lk:
                live_fds.add(nfd)
                counts[0] += 1
            return nfd

        def tracked_memfd(name, flags):
            fd = orig_memfd(name, flags)
            if fd >= 0:
                with lk:
                    live_fds.add(fd)
                    counts[0] += 1
            return fd

        def tracked_close_fds(fds):
            fl = [fd for fd in fds if fd >= 0]
            with lk:
                for fd in fl:
                    if fd in live_fds:
                        live_fds.remove(fd)
                        counts[1] += 1
            orig_close_fds(fl)

        def fake_mmap(_fd, ln):
            nonlocal next_addr
            with lk:
                addr = next_addr
                next_addr += 0x1000
                mmaps.append((addr, ln))
            return addr

        def fake_munmap(addr, ln):
            with lk:
                unmaps.append((addr, ln))

        def fake_reg(cp, *_a, **_k):
            nonlocal next_mr
            with lk:
                mp = next_mr
                next_mr += 1
                regs.append(mp)
            return mp, 11, 700 + cp, 0

        def fake_dereg(mp):
            with lk:
                deregs.append(mp)

        nop = lambda *_: None
        pm = dict(
            open_ctxs=lambda *_a, **_k: [(100, sinfo)],
            close_ctx=nop,
            rail_key=lambda _inf: "eth0",
            qp_create=lambda cp, inf: (
                9000 + cp,
                {
                    "qpn": cp,
                    "psn": 1,
                    "lid": 0,
                    "gid": inf.gid_hex,
                    "mtu": 3,
                    "dev": "eth0",
                },
            ),
            qp_connect=nop,
            qp_destroy=nop,
            mmap_ro=fake_mmap,
            munmap=fake_munmap,
            reg_mr=fake_reg,
            dereg_mr=fake_dereg,
        )
        with (
            patch.multiple(ckpt_rdma, **pm),
            patch.object(os, "open", tracked_open),
            patch.object(os, "dup", tracked_dup),
            patch.object(cs, "_MEMFD", tracked_memfd),
            patch.object(cs, "close_fds", tracked_close_fds),
        ):
            srv = tu.make_daemon(
                tu.unique_socket("rsess"),
                auth_token=tok,
                allowed_roots=(self.tmpdir,),
                transport="rdma",
                max_cache_bytes=2048,
            )
            srv.start()
            self.daemons.append(srv)
            try:
                with socket.create_connection(("127.0.0.1", srv.bound_port), 2.0) as s:

                    def rpc(req):
                        cs.write_tcp_frame(s, req, token=tok)
                        return cs.read_tcp_frame(s, token=tok)[0]

                    hs = rpc(
                        {
                            "op": "RDMA_CONNECT",
                            "qpn": 1,
                            "psn": 1,
                            "lid": 0,
                            "gid": "00" * 16,
                            "mtu": 3,
                            "dev": "eth0",
                        }
                    )
                    self.assertEqual(hs["status"], "OK")
                    r1 = rpc(
                        {
                            "op": "RDMA_LEASE",
                            "path": files[0],
                            "file_key": fks[0],
                            "chunk_index": 0,
                        }
                    )
                    self.assertEqual((r1["status"], r1["chunk_key"]), ("OK", cks[0]))
                    l1 = r1["lease_id"]
                    self.assertGreater(l1, 0)
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)

                    self.assertTrue(
                        srv.pool.fill_from_file(
                            cks[1], *ids[1], 0, 1024, file_key=fks[1]
                        )
                    )
                    self.assertTrue(
                        srv.pool.fill_from_file(
                            cks[2], *ids[2], 0, 1024, file_key=fks[2]
                        )
                    )
                    self.assertNotIn(cks[0], srv.pool._rdma_mrs)
                    self.assertEqual(list(srv.pool._deferred_mrs), [l1])
                    self.assertEqual(len(unmaps), 0)

                    self.assertTrue(
                        srv.pool.fill_from_file(
                            cks[0], *ids[0], 0, 1024, file_key=fks[0]
                        )
                    )
                    r2 = rpc(
                        {
                            "op": "RDMA_LEASE",
                            "path": files[0],
                            "file_key": fks[0],
                            "chunk_index": 0,
                        }
                    )
                    self.assertEqual(r2["status"], "OK")
                    l2 = r2["lease_id"]
                    self.assertNotEqual(l1, l2)
                    self.assertEqual(list(srv.pool._deferred_mrs), [l1])
                    self.assertEqual(set(srv.pool._mr_by_id), {l1, l2})

                    rel1 = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[0], "lease_id": l1}
                    )
                    self.assertEqual(rel1["status"], "OK")
                    self.assertEqual(srv.pool._deferred_mrs, {})
                    self.assertEqual(set(srv.pool._mr_by_id), {l2})
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)
                    self.assertEqual((len(unmaps), len(deregs)), (1, 1))

                    stale = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[0], "lease_id": l1}
                    )
                    self.assertEqual(stale["status"], "OK")
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)
                    self.assertEqual((len(unmaps), len(deregs)), (1, 1))

                    xkey = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[1], "lease_id": l2}
                    )
                    self.assertEqual(xkey["status"], "OK")
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 1)

                    rel2 = rpc(
                        {"op": "RDMA_RELEASE", "chunk_key": cks[0], "lease_id": l2}
                    )
                    self.assertEqual(rel2["status"], "OK")
                    self.assertEqual(srv.pool._rdma_mrs[cks[0]][4], 0)
                    srv.pool.clear()
                    self.assertEqual(
                        (
                            srv.pool._deferred_mrs,
                            srv.pool._mr_by_id,
                            srv.pool._rdma_mrs,
                        ),
                        ({}, {}, {}),
                    )

                    r3 = rpc(
                        {
                            "op": "RDMA_LEASE",
                            "path": files[0],
                            "file_key": fks[0],
                            "chunk_index": 0,
                        }
                    )
                    l3 = r3["lease_id"]
                    srv.pool.clear()
                    self.assertEqual(list(srv.pool._deferred_mrs), [l3])
                    leg = rpc({"op": "RDMA_RELEASE", "chunk_key": cks[0]})
                    self.assertEqual(leg["status"], "OK")
                    self.assertEqual(
                        (srv.pool._deferred_mrs, srv.pool._mr_by_id), ({}, {})
                    )
            finally:
                srv.stop()
                self.daemons.remove(srv)
            self.assertEqual(
                (srv.pool._deferred_mrs, srv.pool._mr_by_id, srv.pool._rdma_mrs),
                ({}, {}, {}),
            )
            self.assertEqual(sorted(mmaps), sorted(unmaps))
            self.assertEqual(sorted(regs), sorted(deregs))
            self.assertGreater(counts[0], 0)
            self.assertEqual((counts[0], live_fds), (counts[1], set()))

    def test_multi_nic_4rail_striping_and_legacy_1rail_fallback(self):
        sz, calls = 4 << 20, []
        blob, tok, s_infs, c_infs = os.urandom(sz), "m_tok", [], []
        fp = self.wb("m.safetensors", blob)
        vmap = {}
        for i in range(4):
            si, ci = ckpt_rdma.RdmaInfo(), ckpt_rdma.RdmaInfo()
            sd, cd = f"mlx5_{10 + i}".encode(), f"mlx5_{20 + i}".encode()
            si.dev_name, ci.dev_name = sd, cd
            si.gid = (ctypes.c_uint8 * 16)(*([1] * 15 + [i + 1]))
            ci.gid = (ctypes.c_uint8 * 16)(*([2] * 15 + [i + 1]))
            s_infs.append((100 + i, si))
            c_infs.append((200 + i, ci))
            vmap[cd.decode()] = f"eth{i}"
            vmap[sd.decode()] = f"eth{(i + 2) % 4}"
        rmem, src = bytearray(blob), bytearray(sz)
        rb = ctypes.addressof((ctypes.c_char * sz).from_buffer(rmem))
        la = ctypes.addressof((ctypes.c_char * sz).from_buffer(src))
        lks = {cp: 500 + cp for cp, _ in c_infs}
        fmul = lambda ops, _t: (
            calls.append(list(ops)),
            [ctypes.memmove(d, ctypes.c_void_p(r), n) for _, d, _, r, _, n in ops],
        )
        nop = lambda *_: None
        pm = dict(
            close_ctx=nop,
            mmap_ro=lambda *_: rb,
            munmap=nop,
            reg_mr=lambda c, *_a, **_k: (300 + c, 11, 700 + c, 0),
            dereg_mr=nop,
            rail_key=lambda inf: vmap[inf.device_name],
            qp_create=lambda cp, inf: (
                9000 + cp,
                {
                    "qpn": cp,
                    "psn": 1,
                    "lid": 0,
                    "gid": inf.gid_hex,
                    "mtu": 3,
                    "dev": vmap[inf.device_name],
                },
            ),
            qp_connect=nop,
            qp_destroy=nop,
            qp_read=lambda q, d, lk, r, rk, n, t: fmul([(q, d, lk, r, rk, n)], t),
            qp_read_multi=fmul,
        )
        with patch.multiple(ckpt_rdma, **pm):
            for idx, (sc, cl, lk) in enumerate(
                ((s_infs, c_infs, lks), ([s_infs[0]], [c_infs[0]], lks[c_infs[0][0]]))
            ):
                calls.clear()
                with patch.object(ckpt_rdma, "open_ctxs", side_effect=[sc, cl]):
                    srv = tu.make_daemon(
                        tu.unique_socket(f"mn{idx}"),
                        auth_token=tok,
                        allowed_roots=(self.tmpdir,),
                        transport="rdma",
                    )
                    srv.start()
                    self.daemons.append(srv)
                    cli = cs.CkptCacheClient(
                        tu.unique_socket(f"mc{idx}"), 5.0, True, auth_token=tok
                    )
                    _fk, ref, pl = tu.make_remote_plan(fp, "127.0.0.1", srv.bound_port)
                    got, mv = bytearray(), memoryview(src)
                    cb = lambda b, _d, n: got.extend(src[b : b + n])
                    ok = cli.read_remote_range_rdma(
                        ref, pl, 0, sz, lambda: (la, lk, mv), cb
                    )
                    self.assertTrue(ok and bytes(got) == blob)
                    if idx == 0:
                        self.assertEqual(
                            (len(calls), len(calls[0]), len({x[0] for x in calls[0]})),
                            (1, 4, 4),
                        )
                        self.assertEqual(
                            {(q, rk) for q, _, _, _, rk, _ in calls[0]},
                            {(9200, 802), (9201, 803), (9202, 800), (9203, 801)},
                        )
                    cli.release_shard_leases(pl)
                    cli.close()
                    pl.close()
                    srv.stop()
                    self.daemons.remove(srv)


class DistributedClusterTest(tu.CkptTestBase):
    def test_4node_sharding_tcp_fallback_and_chaos(self):
        socks, nodes = self.c4(max_cache_bytes=4 << 20, peer_dead_timeout_s=0.6)
        blobs = [
            (
                self.wb(f"s{i}.safetensors", bytes([70 + i]) * 65536),
                bytes([70 + i]) * 65536,
            )
            for i in range(16)
        ]
        cli, owners = cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False), set()
        for r in range(2):
            for p, exp in blobs:
                with cli.lookup_shard(p) as pl:
                    self.assertEqual(_read_plan(cli, pl, owners), exp)
            r == 0 and self.assertGreaterEqual(len(owners), 3)
        st = tu.sum_pool_stats(nodes, ("remote_hits", "cold_fills"))
        self.assertTrue(st["cold_fills"] > 0 and st["remote_hits"] > 0)
        tok = nodes[0]._auth_token
        tsrv = tu.make_daemon(
            tu.unique_socket("tfb"),
            transport="tcp",
            auth_token=tok,
            allowed_roots=(self.tmpdir,),
        )
        tsrv.start()
        self.daemons.append(tsrv)
        rcli, p0 = cs.CkptCacheClient(socks[0], 5.0, True, auth_token=tok), blobs[0][0]
        _fk, fr, fpl = tu.make_remote_plan(p0, "127.0.0.1", tsrv.bound_port)
        self.assertFalse(
            rcli.read_remote_range_rdma(
                fr, fpl, 0, 16, lambda: (0, 0, memoryview(b"")), lambda *_: 0
            )
        )
        fpl.close()
        rcli.close()
        vp = nodes[2].bound_port
        nodes[2].stop()
        tu.wait_ring_size(nodes[0], 3, 2.0)
        for p, _e in blobs:
            with cli.lookup_shard(p) as pl:
                self.assertTrue(all(c.port != vp for c in pl.chunks if not c.is_local))
        ps_s = [",".join(f"127.0.0.1:{n.bound_port}" for n in nodes)]
        re = tu.make_daemon(
            socks[2],
            auth_token=tok,
            listen_port=vp,
            allowed_roots=(self.tmpdir,),
            peer_dead_timeout_s=0.6,
            peers=ps_s,
        )
        re.start()
        self.daemons[2] = re
        tu.wait_ring_size(nodes[0], 4, 2.0)
        self.assertIsNone(
            cs.CkptCacheClient(tu.unique_socket("m"), 1.0).lookup_shard(p0)
        )

    def test_redis_zset_peer_discovery_and_pool_isolation(self):
        zs, zlk = {}, threading.Lock()
        env = {"UT_R": "redis://s:p%23w@127.0.0.1:6379/1", "UT_A": "PA", "UT_B": "PB"}
        with patch.dict(sys.modules, {"redis": _fake_redis(zs, zlk)}), patch.dict(
            os.environ, env
        ):
            ds = []
            for i, pe in (
                (0, "UT_A"),
                (1, "UT_A"),
                (2, "UT_A"),
                (3, "UT_A"),
                (4, "UT_B"),
            ):
                d = tu.make_daemon(
                    tu.unique_socket(f"r{i}"),
                    auth_token="tok",
                    allowed_roots=(self.tmpdir,),
                    redis_uri_env="UT_R",
                    redis_pool_env=pe,
                    peer_dead_timeout_s=2.0,
                )
                d.start()
                self.daemons.append(d)
                ds.append(d)
            tu.wait_ring_size(ds[0], 4, 3.0)
            self.assertEqual(
                (len(ds[0]._active_ring(True)), len(ds[4]._active_ring(True))), (4, 1)
            )
            rep = cs.CkptCacheClient(ds[0]._socket_name, 2.0, False)._uds_call(
                {"op": "STATUS"}
            )[0]
            self.assertEqual(rep["redis_pool"], "ckpt_cache:pool:PA")
            ds[3].stop()
            with zlk:
                self.assertEqual(len(zs["ckpt_cache:pool:PA"]), 3)

    def test_security_auth_allowlist_path_and_digest_gates(self):
        loc = cs.CkptCacheDaemon(tu.unique_socket("notcp"), max_cache_bytes=1 << 20)
        loc.start()
        self.daemons.append(loc)
        self.assertEqual(
            (loc.bound_port, loc._tcp_sock, loc._listen_host), (0, None, "127.0.0.1")
        )
        rd, od = os.path.join(self.tmpdir, "allowed"), os.path.join(
            self.tmpdir, "outside"
        )
        os.makedirs(rd)
        os.makedirs(od)
        gd = os.urandom(64 * 1024)
        gp, tp = self.wb("allowed/good.safetensors", gd), self.wb("allowed/s.txt", b"s")
        ep, sp = self.wb("outside/evil.safetensors", b"evil"), os.path.join(
            rd, "escape.safetensors"
        )
        os.symlink(ep, sp)
        tok = "cluster-shared-secret"
        srv = tu.make_daemon(
            tu.unique_socket("sec"),
            auth_token=tok,
            allowed_roots=(rd,),
            peers=("127.0.0.1:61239",),
            peer_dead_timeout_s=0.3,
        )
        srv.start()
        self.daemons.append(srv)

        def tcall(req, ctok=""):
            with socket.create_connection(("127.0.0.1", srv.bound_port), 2.0) as s:
                cs.write_tcp_frame(s, req, token=ctok)
                return cs.read_tcp_frame(s)[0]

        stale = {
            "op": "HEARTBEAT",
            "peer": {},
            "protocol": cs.PROTOCOL_VERSION,
            "auth_ts": time.time() - 3600.0,
            "auth_nonce": "s",
        }
        stale["auth"] = cs._frame_mac(stale, tok)
        bp = {**cs._sign_frame({"op": "HEARTBEAT", "peer": {}}, tok), "protocol": 999}
        for req, ct in (
            ({"op": "GET_RANGE", "path": gp}, ""),
            ({"op": "HEARTBEAT", "peer": {}}, "bad"),
            (bp, ""),
            (stale, ""),
        ):
            with self.subTest(op=req["op"], tok=ct):
                self.assertEqual(tcall(req, ct)["error"], "unauthorized")
        for pid, h, pt in (
            ("127.0.0.1:61999", "127.0.0.1", 61999),
            ("10.9.9.9:61239", "10.9.9.9", 61239),
            ("127.0.0.1:69999", "127.0.0.1", 61239),
        ):
            with self.subTest(pid=pid):
                self.assertEqual(
                    tcall({"op": "HEARTBEAT", "peer": tu.peer_dict(h, pt, pid)}, tok)[
                        "error"
                    ],
                    "peer_not_allowed",
                )
        self.assertEqual(
            tcall({"op": "HEARTBEAT", "peer": tu.peer_dict("127.0.0.1", 61239)}, tok)[
                "status"
            ],
            "OK",
        )
        time.sleep(0.35)
        self.assertEqual(len(srv._active_ring(True)), 1)
        [
            srv._record_peer(tu.peer_dict("127.0.0.1", 20000 + i))
            for i in range(cs._MAX_LIVE_PEERS + 10)
        ]
        self.assertEqual(len(srv._live_peers), cs._MAX_LIVE_PEERS)
        for bad in (os.path.join(rd, "..", "outside", "evil.safetensors"), sp, ep, tp):
            with self.subTest(bad=bad):
                self.assertEqual(
                    tcall(
                        {
                            "op": "GET_RANGE",
                            "path": bad,
                            "chunk_index": 0,
                            "rel_offset": 0,
                            "length": 4,
                        },
                        tok,
                    )["status"],
                    "BYPASS",
                )
                self.assertIsNone(
                    cs.CkptCacheClient(srv._socket_name, 2.0).lookup_shard(bad)
                )
        _fk, _ref, pl = tu.make_remote_plan(gp, "127.0.0.1", srv.bound_port)
        self.assertEqual(
            _read_plan(
                cs.CkptCacheClient(tu.unique_socket("sc"), 2.0, False, auth_token=tok),
                pl,
            ),
            gd,
        )
        ucli = cs.CkptCacheClient(srv._socket_name, 2.0, unavailable_cooldown_s=5.0)
        with patch(
            "rtp_llm.resident_weights.store._peer_uid", return_value=os.getuid() + 1
        ):
            with self.assertLogs(level="WARNING") as ul:
                self.assertEqual(
                    (ucli.lookup_shard(gp), ucli.lookup_shard(gp)), (None, None)
                )
            self.assertTrue(len(ul.output) == 1 and "peer UID differs" in ul.output[0])

    def test_cooldown_protocol_mismatch_and_timeout_fallback(self):
        sock, p = tu.unique_socket("unavail"), self.wb("w.safetensors", b"hello-ckpt")
        cli = cs.CkptCacheClient(sock, 5.0, unavailable_cooldown_s=0.35)
        calls, orig = 0, cli._uds_call

        def counted(req, timeout_s=None):
            nonlocal calls
            calls += 1
            return orig(req, timeout_s=timeout_s)

        cli._uds_call = counted
        with self.assertLogs(level="WARNING") as cm:
            self.assertEqual((cli.lookup_shard(p), cli.lookup_shard(p)), (None, None))
        self.assertEqual((len(cm.output), calls), (1, 1))
        time.sleep(0.4)
        d = tu.make_daemon(sock)
        d.start()
        self.daemons.append(d)
        cli._uds_call = orig
        with patch.object(cli, "_uds_call", side_effect=socket.timeout("slow")):
            self.assertIsNone(cli.lookup_shard(p))
        with cli.lookup_shard(p) as pl:
            self.assertTrue(pl and len(pl.chunks) == 1 and pl.chunks[0].is_local)
        mm = cs.CkptCacheClient(tu.unique_socket("mm"), 5.0, unavailable_cooldown_s=5.0)
        mm._uds_call = lambda _r, timeout_s=None: (
            {"status": "OK", "protocol": 999},
            [],
        )
        with self.assertLogs(level="WARNING") as mml:
            self.assertEqual((mm.lookup_shard(p), mm.lookup_shard(p)), (None, None))
        self.assertTrue(len(mml.output) == 1 and "protocol mismatch" in mml.output[0])

    def test_parallel_memfd_fill_bypass_reason_and_rdma_idle_reconnect(self):
        payload = bytes((i * 13 + 7) & 0xFF for i in range(256 << 10))
        par_p = self.wb("parallel.safetensors", payload)
        par_idn = cs.stat_file_identity(par_p)
        with patch.object(cs, "_PARALLEL_FILL_THRESHOLD", 64 << 10), patch.object(
            cs, "_PARALLEL_FILL_STRIPE", 48 << 10
        ):
            rfd = cs.create_sealed_memfd_from_file(
                par_idn[0], par_idn[1], par_idn[2], 0, par_idn[2]
            )
        try:
            self.assertGreaterEqual(rfd, 0)
            self.assertEqual(fcntl.fcntl(rfd, 1034), cs._SEALS)
            got = bytearray()
            while len(got) < len(payload):
                got.extend(os.pread(rfd, len(payload) - len(got), len(got)))
            self.assertEqual(bytes(got), payload)
        finally:
            if rfd >= 0:
                os.close(rfd)

        small_p = self.wb("small.safetensors", b"a" * 1024)
        big_p = self.wb("big.safetensors", b"b" * 8192)
        d = tu.make_daemon(
            tu.unique_socket("why"),
            max_cache_bytes=4096,
            allowed_roots=(self.tmpdir,),
        )
        d.start()
        self.daemons.append(d)
        cli = cs.CkptCacheClient(d._socket_name, 2.0)
        with self.assertLogs(level="INFO") as fill_logs:
            with cli.lookup_shard(small_p) as pl:
                self.assertIsNotNone(pl)
        self.assertTrue(any("ckpt_store cold_fill" in l for l in fill_logs.output))
        with self.assertLogs(level="WARNING") as by_logs:
            self.assertIsNone(cli.lookup_shard(big_p))
        self.assertEqual(cli.last_lookup_status(), "bypass")
        self.assertEqual(cli.last_bypass_reason(), "size_exceeds_max_cache")
        self.assertTrue(any("size_exceeds_max_cache" in l for l in by_logs.output))

        fk, ref, plan = tu.make_remote_plan(small_p, "127.0.0.1", 61234)
        blk = 4096
        dig = cs._hash_blocks(memoryview(b"\x00" * 1024), 1024, blk, fk)
        rcli = cs.CkptCacheClient(tu.unique_socket("rc"), 2.0, True, auth_token="tok")
        peers = [
            [None, [(100, 1)], threading.Lock(), {}, 0],
            [None, [(100, 2)], threading.Lock(), {}, 0],
        ]
        peer_calls = 0

        def fake_peer(_h, _p):
            nonlocal peer_calls
            peer_calls += 1
            return peers[0 if peer_calls == 1 else 1]

        def fake_lease(peer, _key, _ref, _plan):
            if peer[1][0][1] == 1:
                raise EOFError("resident weight store connection closed")
            return (4096, [9], 1024, blk, dig, 1)

        buf = bytearray(1024)
        mv = memoryview(buf)
        try:
            with patch.object(
                rcli, "_get_rdma_peer", side_effect=fake_peer
            ), patch.object(
                rcli, "_get_rdma_lease", side_effect=fake_lease
            ), patch.object(
                cs.ckpt_rdma, "qp_read_multi", return_value=None
            ), patch.object(
                rcli, "_drop_rdma_peer", return_value=None
            ):
                ok = rcli.read_remote_range_rdma(
                    ref,
                    plan,
                    0,
                    1024,
                    lambda: (8192, 7, mv),
                    lambda _bo, _dst, _n: None,
                )
        finally:
            mv.release()
        self.assertTrue(ok)
        self.assertEqual(peer_calls, 2)
        self.assertEqual(rcli.last_rdma_status(), "ok")

    def test_connection_error_reconnect_peer_cooldown_local_fast_timeout_and_parallel_reg(
        self,
    ):
        small_p = self.wb("cd.safetensors", b"x" * 2048)
        fk, ref, plan = tu.make_remote_plan(small_p, "127.0.0.1", 61234)
        blk = 4096
        dig = cs._hash_blocks(memoryview(b"\x00" * 2048), 2048, blk, fk)

        # 1. ConnectionError triggers single reconnect on idle RDMA session.
        ccli = cs.CkptCacheClient(tu.unique_socket("crec"), 2.0, True, auth_token="tok")
        peers = [
            [None, [(100, 1)], threading.Lock(), {}, 0],
            [None, [(100, 2)], threading.Lock(), {}, 0],
        ]
        p_idx = [0]

        def next_peer(_h, _p):
            p = peers[min(p_idx[0], len(peers) - 1)]
            p_idx[0] += 1
            return p

        def lease_conn_err(peer, _k, _r, _pl):
            if peer[1][0][1] == 1:
                raise ConnectionError("resident weight store connection closed")
            return (4096, [9], 2048, blk, dig, 1)

        buf = bytearray(2048)
        mv = memoryview(buf)
        try:
            with patch.object(
                ccli, "_get_rdma_peer", side_effect=next_peer
            ), patch.object(
                ccli, "_get_rdma_lease", side_effect=lease_conn_err
            ), patch.object(
                cs.ckpt_rdma, "qp_read_multi", return_value=None
            ), patch.object(
                ccli, "_drop_rdma_peer", return_value=None
            ):
                ok = ccli.read_remote_range_rdma(
                    ref, plan, 0, 2048, lambda: (8192, 7, mv), lambda _a, _b, _c: None
                )
            self.assertTrue(ok)
            self.assertEqual(p_idx[0], 2)
            self.assertEqual(ccli.last_rdma_status(), "ok")

            # 2. Peer timeout cooldown skips peer, probes after expiry, and clears on success.
            cd_cli = cs.CkptCacheClient(
                tu.unique_socket("cd"),
                30.0,
                True,
                auth_token="tok",
                peer_timeout_cooldown_s=0.15,
            )
            fake_sock = MagicMock()
            peer_obj = [fake_sock, [(100, 1)], threading.Lock(), {}, 0]
            mode = ["timeout"]

            def lease_mode(_p, _k, _r, _pl):
                if mode[0] == "timeout":
                    raise TimeoutError("timed out")
                return (4096, [9], 2048, blk, dig, 2)

            with patch.object(
                cd_cli, "_get_rdma_peer", return_value=peer_obj
            ) as gp_m, patch.object(
                cd_cli, "_get_rdma_lease", side_effect=lease_mode
            ), patch.object(
                cs.ckpt_rdma, "qp_read_multi", return_value=None
            ), patch.object(
                cd_cli, "_drop_rdma_peer", return_value=None
            ):
                self.assertFalse(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(cd_cli.last_rdma_status(), "timeout")
                calls_after_tmo = gp_m.call_count
                # Immediate second call skips connecting due to cooldown.
                self.assertFalse(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(cd_cli.last_rdma_status(), "cooldown")
                self.assertEqual(gp_m.call_count, calls_after_tmo)
                # Wait past cooldown; probe runs with PEER_PROBE_TIMEOUT_S and clears cooldown.
                time.sleep(0.20)
                mode[0] = "ok"
                self.assertTrue(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(cd_cli.last_rdma_status(), "ok")
                self.assertGreaterEqual(gp_m.call_count, calls_after_tmo + 1)
                self.assertEqual(
                    fake_sock.settimeout.call_args_list[-1][0][0],
                    cs.PEER_PROBE_TIMEOUT_S,
                )
                self.assertTrue(
                    cd_cli.read_remote_range_rdma(
                        ref,
                        plan,
                        0,
                        2048,
                        lambda: (8192, 7, mv),
                        lambda _a, _b, _c: None,
                    )
                )
                self.assertEqual(fake_sock.settimeout.call_args_list[-1][0][0], 30.0)
        finally:
            mv.release()

        # 3. Local LOOKUP_SHARD timeout tightens to LOCAL_LOOKUP_FAST_TIMEOUT_S and resets on hit.
        lcli = cs.CkptCacheClient(
            tu.unique_socket("ltmo"), 60.0, False, peer_timeout_cooldown_s=30.0
        )
        seen_tos = []

        def fake_uds(_req, timeout_s=None):
            seen_tos.append(timeout_s)
            if len(seen_tos) <= 3:
                raise TimeoutError("timed out")
            # Return a minimal local fd ChunkRef descriptor
            rfd = os.open(small_p, os.O_RDONLY)
            return (
                {
                    "status": "OK",
                    "protocol": cs.PROTOCOL_VERSION,
                    "chunks": [
                        {
                            "chunk_key": f"{fk}:0",
                            "index": 0,
                            "offset": 0,
                            "length": 2048,
                            "fd_index": 0,
                        }
                    ],
                },
                [rfd],
            )

        with patch.object(lcli, "_uds_call", side_effect=fake_uds):
            self.assertIsNone(lcli.lookup_shard(small_p))
            self.assertIsNone(lcli.lookup_shard(small_p))
            self.assertIsNone(lcli.lookup_shard(small_p))
            with lcli.lookup_shard(small_p) as hit_pl:
                self.assertIsNotNone(hit_pl)
            with lcli.lookup_shard(small_p) as hit_pl2:
                self.assertIsNotNone(hit_pl2)
        self.assertEqual(
            seen_tos,
            [
                60.0,
                60.0,
                cs.LOCAL_LOOKUP_FAST_TIMEOUT_S,
                cs.LOCAL_LOOKUP_FAST_TIMEOUT_S,
                60.0,
            ],
        )

        # 4. MemfdPool._reg_ctx_list parallel registration & rollback.
        reg_seen, dereg_seen = [], []

        def mock_reg(cp, _addr, _len, lw=False, rr=True):
            del lw, rr
            reg_seen.append(cp)
            if cp == 3:
                return 0, 0, 0, 12
            return cp * 10, cp, cp * 100, 0

        def mock_dereg(mp):
            dereg_seen.append(mp)

        with patch.object(cs.ckpt_rdma, "reg_mr", side_effect=mock_reg), patch.object(
            cs.ckpt_rdma, "dereg_mr", side_effect=mock_dereg
        ):
            ok_p, mrs_p, err_p = cs.MemfdPool._reg_ctx_list(
                [1, 2, 4], 0x1000, cs._PARALLEL_FILL_THRESHOLD, False
            )
            self.assertTrue(ok_p)
            self.assertEqual(err_p, 0)
            self.assertEqual(sorted(mrs_p.keys()), [1, 2, 4])
            ok_f, mrs_f, err_f = cs.MemfdPool._reg_ctx_list(
                [1, 2, 3, 4], 0x1000, cs._PARALLEL_FILL_THRESHOLD, False
            )
            self.assertFalse(ok_f)
            self.assertEqual(mrs_f, {})
            self.assertEqual(err_f, 12)
            self.assertEqual(sorted(dereg_seen), [10, 20, 40])

    def test_executor_split_and_rdma_session_isolation(self):
        d = tu.make_daemon(
            tu.unique_socket("split"),
            auth_token="tok",
            allowed_roots=(self.tmpdir,),
            max_workers=4,
            max_rdma_sessions=6,
        )
        d.start()
        self.daemons.append(d)
        d._static_peers = [("127.0.0.1", d.bound_port)]
        d._rdma_ctxs = [(101, cs.ckpt_rdma.RdmaInfo())]
        qp_id = [0]

        def fake_qp_create(_cp, _info):
            qp_id[0] += 1
            return 700 + qp_id[0], {
                "qpn": qp_id[0],
                "psn": 1,
                "lid": 0,
                "gid": "00" * 16,
                "mtu": 5,
                "dev": "eth0",
            }

        sp = self.wb("iso.safetensors", b"I" * 4096)
        held_socks = []
        with patch.object(
            cs.ckpt_rdma, "qp_create", side_effect=fake_qp_create
        ), patch.object(cs.ckpt_rdma, "qp_connect", return_value=0), patch.object(
            cs.ckpt_rdma, "qp_destroy", return_value=None
        ):
            try:
                # Hold 6 concurrent RDMA sessions (> max_workers=4) simultaneously.
                for idx in range(6):
                    s, rep, _ = cs._tcp_rpc(
                        "127.0.0.1",
                        d.bound_port,
                        {
                            "op": "RDMA_CONNECT",
                            "qpn": idx + 1,
                            "psn": 1,
                            "lid": 0,
                            "gid": "00" * 16,
                            "mtu": 5,
                            "dev": "eth0",
                        },
                        1.0,
                        2.0,
                        keep_open=True,
                        token="tok",
                    )
                    self.assertEqual(rep["status"], "OK")
                    held_socks.append(s)
                # 7th concurrent RDMA session hits max_rdma_sessions=6 cleanly.
                rep7 = cs._tcp_rpc(
                    "127.0.0.1",
                    d.bound_port,
                    {
                        "op": "RDMA_CONNECT",
                        "qpn": 9,
                        "psn": 1,
                        "lid": 0,
                        "gid": "00" * 16,
                        "mtu": 5,
                    },
                    1.0,
                    2.0,
                    token="tok",
                )
                self.assertEqual(rep7["status"], "FALLBACK_TCP")
                self.assertEqual(rep7["reason"], "rdma_session_limit")
                # Even with all 6 RDMA threads active, HEARTBEAT & LOOKUP_SHARD/STATUS succeed.
                hb_rep = cs._tcp_rpc(
                    "127.0.0.1",
                    d.bound_port,
                    {"op": "HEARTBEAT", "peer": d._self_peer()},
                    1.0,
                    1.0,
                    token="tok",
                )
                self.assertEqual(hb_rep["status"], "OK")
                ucli = cs.CkptCacheClient(d._socket_name, 1.0, False)
                u_rep = ucli._uds_call({"op": "STATUS"})[0]
                self.assertEqual(u_rep["status"], "OK")
                with ucli.lookup_shard(sp) as pl:
                    self.assertIsNotNone(pl)
                    self.assertTrue(pl.chunks[0].is_local)
            finally:
                for s in held_socks:
                    cs._qclose(s)
                d._stop_ev.set()
                with d._conns_lock:
                    rdma_ts = list(d._rdma_threads)
                for t in rdma_ts:
                    t.join(timeout=2.0)
                d._rdma_ctxs = []

    def test_heartbeat_inventory_sync_dedup_and_lockfree_parallel_reg(self):
        # 1. Parallel MR registration across distinct keys must NOT serialize on a global lock.
        pool = cs.MemfdPool(16 << 20)
        fa = self.wb("pa.safetensors", b"A" * 4096)
        fb = self.wb("pb.safetensors", b"B" * 4096)
        fc = self.wb("pc.safetensors", b"C" * 4096)
        for k, fp in (("ka", fa), ("kb", fb), ("kc", fc)):
            _, mt, sz = cs.stat_file_identity(fp)
            self.assertTrue(pool.fill_from_file(k, fp, mt, sz, file_key=k))

        barrier = threading.Barrier(2, timeout=2.0)
        kc_calls = []

        def bar_reg(cp, _addr, _len, lw=False, rr=True):
            del lw, rr
            if _len == 4096 and len(kc_calls) == 0 and cp == 10:
                barrier.wait()
            return 500 + cp, 11, 22, 0

        def count_reg(cp, _addr, _len, lw=False, rr=True):
            del lw, rr
            kc_calls.append(cp)
            time.sleep(0.05)
            return 900 + cp, 33, 44, 0

        with patch.object(cs.ckpt_rdma, "mmap_ro", return_value=0x10000), patch.object(
            cs.ckpt_rdma, "munmap", return_value=None
        ), patch.object(cs.ckpt_rdma, "dereg_mr", return_value=None):
            try:
                with patch.object(cs.ckpt_rdma, "reg_mr", side_effect=bar_reg):
                    res = [None, None]
                    t1 = threading.Thread(
                        target=lambda: res.__setitem__(
                            0, pool.acquire_rdma_lease("ka", [10])
                        )
                    )
                    t2 = threading.Thread(
                        target=lambda: res.__setitem__(
                            1, pool.acquire_rdma_lease("kb", [10])
                        )
                    )
                    t1.start()
                    t2.start()
                    t1.join(timeout=3.0)
                    t2.join(timeout=3.0)
                    self.assertIsNotNone(res[0])
                    self.assertIsNotNone(res[1])
                with patch.object(cs.ckpt_rdma, "reg_mr", side_effect=count_reg):
                    cres = []
                    ts = [
                        threading.Thread(
                            target=lambda: cres.append(
                                pool.acquire_rdma_lease("kc", [10])
                            )
                        )
                        for _ in range(4)
                    ]
                    [t.start() for t in ts]
                    [t.join(timeout=3.0) for t in ts]
                    self.assertEqual(len(cres), 4)
                    self.assertTrue(all(x is not None for x in cres))
                    self.assertEqual(len(kc_calls), 1)
            finally:
                pool.close()

        # 2. Heartbeat inventory sync (delta + unchanged 0-key) + peer routing + dedup.
        p0 = self.wb("inv.safetensors", b"Z" * 8192)
        _, mt, sz = cs.stat_file_identity(p0)
        fk = cs.make_file_key(p0, mt, sz)
        ck = cs.make_chunk_key(fk, 0, 0, sz, sz)
        d0 = tu.make_daemon(
            tu.unique_socket("inv0"),
            auth_token="tok",
            allowed_roots=(self.tmpdir,),
            max_cache_bytes=8 << 20,
            subchunk_bytes=0,
        )
        d1 = tu.make_daemon(
            tu.unique_socket("inv1"),
            auth_token="tok",
            allowed_roots=(self.tmpdir,),
            max_cache_bytes=8 << 20,
            subchunk_bytes=0,
        )
        d0.start()
        d1.start()
        self.daemons.extend([d0, d1])
        ps = [("127.0.0.1", d0.bound_port), ("127.0.0.1", d1.bound_port)]
        d0._static_peers, d1._static_peers = list(ps), list(ps)
        d0._probe_peers_once()
        d1._probe_peers_once()
        tu.wait_ring_size(d1, 2, 2.0)

        self.assertTrue(d0.pool.fill_from_file(ck, p0, mt, sz, 0, sz, file_key=fk))
        d0._probe_peers_once()
        self.assertIn(ck, d1._peer_chunks[d0.peer_id])

        # Second steady-state heartbeat omits chunk lists when unchanged.
        hb_reqs = []
        real_rpc = cs._tcp_rpc

        def cap_rpc(h, pt, req, ct, it, keep_open=False, token=""):
            if req["op"] == "HEARTBEAT":
                hb_reqs.append(dict(req))
            return real_rpc(h, pt, req, ct, it, keep_open=keep_open, token=token)

        with patch.object(cs, "_tcp_rpc", side_effect=cap_rpc):
            d0._probe_peers_once()
        self.assertTrue(hb_reqs)
        for rk in ("inv_keys", "inv_added", "inv_removed"):
            self.assertNotIn(rk, hb_reqs[-1])

        # lookup_shard from d1 routes directly to d0 without duplicate cold_fill on d1.
        with cs.CkptCacheClient(d1._socket_name, 5.0, False).lookup_shard(p0) as pl:
            self.assertIsNotNone(pl)
            self.assertEqual(
                (pl.chunks[0].host, pl.chunks[0].port), ("127.0.0.1", d0.bound_port)
            )
        self.assertEqual(d1.pool.stats()["cold_fills"], 0)

        # Simulate duplicate copy on both d0 and d1; dedup drops non-keeper only when unpinned.
        self.assertTrue(d1.pool.fill_from_file(ck, p0, mt, sz, 0, sz, file_key=fk))
        d0._probe_peers_once()
        d1._probe_peers_once()
        holders = [
            {"peer_id": d0.peer_id, "free_bytes": 1},
            {"peer_id": d1.peer_id, "free_bytes": 1},
        ]
        keeper = cs.select_owner(ck, holders, 0)["peer_id"]
        non_keeper = d1 if keeper == d0.peer_id else d0
        keep_daemon = d0 if keeper == d0.peer_id else d1
        # Pinned non-keeper entry must NOT be evicted.
        non_keeper.pool._rdma_mrs[ck] = [
            -1,
            0,
            sz,
            {},
            1,
            False,
            False,
            999,
            ck,
        ]
        keep_daemon._dedup_redundant_chunks()
        non_keeper._dedup_redundant_chunks()
        self.assertTrue(non_keeper.pool.has_key(ck))
        # Once unpinned, non-keeper evicts duplicate while keeper keeps it.
        non_keeper.pool._rdma_mrs.pop(ck, None)
        non_keeper._dedup_redundant_chunks()
        keep_daemon._dedup_redundant_chunks()
        self.assertFalse(non_keeper.pool.has_key(ck))
        self.assertTrue(keep_daemon.pool.has_key(ck))
        self.assertEqual(non_keeper.pool.stats()["dedup_evictions"], 1)

    def test_subchunk_direct_io_and_hot_only_prewarm(self):
        # 1. Subchunk layout & 128-chunk cap.
        lay = cs.compute_chunk_layout((5 << 20) + 17, 2 << 20)
        self.assertEqual(
            lay, [(0, 0, 2 << 20), (1, 2 << 20, 2 << 20), (2, 4 << 20, (1 << 20) + 17)]
        )
        capped = cs.compute_chunk_layout(300 << 20, 1 << 20)
        self.assertLessEqual(len(capped), cs._MAX_CHUNKS_PER_FILE)
        self.assertEqual(sum(x[2] for x in capped), 300 << 20)

        # 2. Multi-chunk lookup + remote offset GET_RANGE + rolling-upgrade compat.
        raw = bytes((i % 251) for i in range((5 << 20) + 137))
        sub_p = self.wb("sub.safetensors", raw)
        socks, nodes = self.c4(
            max_cache_bytes=16 << 20, subchunk_bytes=2 << 20, prefix="sub"
        )
        cli = cs.CkptCacheClient(socks[0], 5.0, False)
        with cli.lookup_shard(sub_p) as pl:
            self.assertIsNotNone(pl)
            self.assertEqual(len(pl.chunks), 3)
            self.assertEqual([c.offset for c in pl.chunks], [0, 2 << 20, 4 << 20])
            for c in pl.chunks:
                if c.is_local:
                    got = os.pread(c.fd, c.length, 0)
                    self.assertEqual(got, raw[c.offset : c.offset + c.length])
                else:
                    buf = bytearray(c.length)
                    mv = memoryview(buf)
                    self.assertTrue(
                        cli.stream_remote_range(
                            c, pl, 0, c.length, lambda _mv=mv: _mv, lambda *_a: None
                        )
                    )
                    self.assertEqual(bytes(buf), raw[c.offset : c.offset + c.length])

        # Inject peer without "subchunk" cap -> lookup_shard falls back to single whole-file chunk.
        with nodes[0]._peers_lock:
            nodes[0]._live_peers["127.0.0.1:65432"] = {
                **cs.make_peer(
                    "127.0.0.1:65432", "127.0.0.1", 65432, 1 << 30, 0, 1 << 30
                ),
                "last_seen": time.monotonic(),
            }
        with cli.lookup_shard(sub_p) as old_pl:
            self.assertIsNotNone(old_pl)
            self.assertEqual(len(old_pl.chunks), 1)
            self.assertTrue(old_pl.chunks[0].chunk_key.endswith(":0"))

        # Legacy client without "subchunk": True gets single whole-file chunk even on subchunk cluster.
        with nodes[0]._peers_lock:
            nodes[0]._live_peers.pop("127.0.0.1:65432", None)
        _, smt, ssz = cs.stat_file_identity(sub_p)
        sfk = cs.make_file_key(sub_p, smt, ssz)
        leg_rep, leg_fds = cli._uds_call(
            {
                "op": "LOOKUP_SHARD",
                "protocol": cs.PROTOCOL_VERSION,
                "path": sub_p,
                "file_key": sfk,
                "mtime_ns": smt,
                "size_bytes": ssz,
            }
        )
        try:
            self.assertEqual(leg_rep["status"], "OK")
            self.assertEqual(len(leg_rep["chunks"]), 1)
            self.assertEqual(leg_rep["chunks"][0]["chunk_key"], f"{sfk}:0")
        finally:
            cs.close_fds(leg_fds)

        # New client hot_only=True skips blocking LOOKUP_SHARD when daemon STATUS omits "hot_only" cap.
        old_d_cli = cs.CkptCacheClient("fake_old_sock", 2.0, False)
        seen_ops = []

        def fake_old_uds(req, timeout_s=None):
            seen_ops.append(req["op"])
            return {
                "status": "OK",
                "protocol": 2,
                "stats": {"max_cache_bytes": 1 << 30},
            }, []

        with patch.object(old_d_cli, "_uds_call", side_effect=fake_old_uds):
            self.assertIsNone(
                old_d_cli.lookup_shard(sub_p, hot_only=True, prewarm=True)
            )
            self.assertEqual(old_d_cli.last_bypass_reason(), "daemon_no_hot_only")
            self.assertEqual(seen_ops, ["STATUS"])

        # 3. Aligned O_DIRECT cold-fill with offset + unaligned tail + EINVAL buffered fallback.
        unalign_p = self.wb("dir.safetensors", b"D" * 4096 + b"E" * 8245)
        _, mt, sz = cs.stat_file_identity(unalign_p)
        rfd = cs.create_sealed_memfd_from_file(unalign_p, mt, sz, 4096, 8245)
        self.assertIsNotNone(rfd)
        try:
            self.assertEqual(os.fstat(rfd).st_size, 8245)
            self.assertEqual(os.pread(rfd, 8245, 0), b"E" * 8245)
        finally:
            os.close(rfd)

        real_pread = cs._pread_exact
        einv = [0]

        def einval_once(fd, ptr, ln, off):
            if einv[0] == 0:
                einv[0] += 1
                raise OSError(errno.EINVAL, "sim EINVAL")
            return real_pread(fd, ptr, ln, off)

        with patch.object(
            cs,
            "_open_direct_or_buffered",
            side_effect=lambda p, ef=0: (os.open(p, os.O_RDONLY | ef), True),
        ), patch.object(cs, "_pread_exact", side_effect=einval_once):
            rfd2 = cs.create_sealed_memfd_from_file(unalign_p, mt, sz, 4096, 8245)
            self.assertIsNotNone(rfd2)
            try:
                self.assertEqual(os.pread(rfd2, 8245, 0), b"E" * 8245)
            finally:
                os.close(rfd2)
        self.assertGreaterEqual(einv[0], 1)

        # 4. hot_only & non-blocking prewarm (never evicts hot entries for prewarm).
        d_hw = tu.make_daemon(tu.unique_socket("hw"), max_cache_bytes=1 << 20)
        d_hw.start()
        self.daemons.append(d_hw)
        hcli = cs.CkptCacheClient(d_hw._socket_name, 2.0, False)
        sa = self.wb("a.safetensors", b"a" * (512 << 10))
        sb = self.wb("b.safetensors", b"b" * (700 << 10))
        sc = self.wb("c.safetensors", b"c" * (256 << 10))
        self.assertIsNone(hcli.lookup_shard(sa, hot_only=True, prewarm=False))
        self.assertEqual(hcli.last_lookup_status(), "cold_miss")
        self.assertEqual(d_hw.pool.stats()["cold_fills"], 0)
        # prewarm=True returns MISS immediately, then fills in background.
        self.assertIsNone(hcli.lookup_shard(sa, hot_only=True, prewarm=True))
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and d_hw.pool.stats()["cold_fills"] < 1:
            time.sleep(0.02)
        with hcli.lookup_shard(sa, hot_only=True, prewarm=False) as pl_a:
            self.assertIsNotNone(pl_a)
        # b is 700KiB > remaining 512KiB free headroom -> prewarm must skip without evicting a.
        self.assertIsNone(hcli.lookup_shard(sb, hot_only=True, prewarm=True))
        self.assertIsNone(hcli.lookup_shard(sc, hot_only=True, prewarm=True))
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and d_hw.pool.stats()["cold_fills"] < 2:
            time.sleep(0.02)
        with hcli.lookup_shard(sa, hot_only=True) as pl_a2, hcli.lookup_shard(
            sc, hot_only=True
        ) as pl_c:
            self.assertIsNotNone(pl_a2)
            self.assertIsNotNone(pl_c)
        self.assertEqual(d_hw.pool.stats()["evictions"], 0)
        hcli.close()

    def test_fill_semaphore_inflight_deferred_smooth_weights_and_transient_rdma(self):
        # 1. _fill_sem caps concurrent fills + tracks _inflight_bytes / _deferred_bytes.
        pool = cs.MemfdPool(4096, max_concurrent_fills=1, fill_wait_s=0.1)
        p1 = self.wb("s1.safetensors", b"1" * 1024)
        p2 = self.wb("s2.safetensors", b"2" * 1024)
        id1 = cs.stat_file_identity(p1)
        id2 = cs.stat_file_identity(p2)
        entered, release = threading.Event(), threading.Event()
        seen_snap = []

        def slow_loader(path, mt, sz, off, ln):
            seen_snap.append(
                (pool.stats()["inflight_bytes"], pool.budget_snapshot()[2])
            )
            entered.set()
            release.wait(2.0)
            return cs.create_sealed_memfd_from_file(path, mt, sz, off, ln)

        res1 = []
        t1 = threading.Thread(
            target=lambda: res1.append(
                pool.fill_from_file("k1:0", *id1, 0, 1024, loader_fn=slow_loader)
            )
        )
        t1.start()
        self.assertTrue(entered.wait(2.0))
        self.assertEqual(seen_snap[0], (1024, 3072))
        self.assertEqual(pool.reclaimable_capacity(), 3072)
        # Second fill times out cleanly on busy _fill_sem with fast fill_busy bypass.
        self.assertFalse(pool.fill_from_file("k2:0", *id2, 0, 1024))
        self.assertEqual(pool.last_bypass_reason(), "fill_busy")
        release.set()
        t1.join(timeout=2.0)
        self.assertEqual(res1, [True])
        self.assertEqual(pool.stats()["inflight_bytes"], 0)
        self.assertEqual(pool.stats()["deferred_bytes"], 0)
        pool.close()

        # 2. Smooth select_owner (empty vs full-cache peer <= 2:1) & avail_cap routing exclusion.
        p_empty = cs.make_peer(
            "10.0.0.1:1", "10.0.0.1", 1, 100 << 20, 0, 100 << 20, avail_cap=100 << 20
        )
        p_full = cs.make_peer(
            "10.0.0.2:1", "10.0.0.2", 1, 100 << 20, 100 << 20, 0, avail_cap=100 << 20
        )
        p_host_pressured = cs.make_peer(
            "10.0.0.3:1", "10.0.0.3", 1, 100 << 20, 0, 0, avail_cap=0
        )
        tf = 25 << 20
        cnt_e = sum(
            1
            for i in range(400)
            if cs.select_owner(f"k-{i}", [p_empty, p_full], tf)["peer_id"]
            == p_empty["peer_id"]
        )
        # Empty gets ~2x full (not 20x), and host-pressured avail_cap=0 gets ~1% fallback weight.
        self.assertLess(cnt_e, 330)
        self.assertGreater(cnt_e, 200)
        cnt_p = sum(
            1
            for i in range(200)
            if cs.select_owner(f"k-{i}", [p_empty, p_host_pressured], tf)["peer_id"]
            == p_host_pressured["peer_id"]
        )
        self.assertLess(cnt_p, 15)

        d_rt = tu.make_daemon(
            tu.unique_socket("rt"), max_cache_bytes=16 << 20, auth_token="t"
        )
        d_rt._advertise_host, d_rt.bound_port, d_rt.peer_id = (
            "127.0.0.1",
            61234,
            "127.0.0.1:61234",
        )
        ring = [
            cs.make_peer(
                "127.0.0.1:61234",
                "127.0.0.1",
                61234,
                16 << 20,
                16 << 20,
                0,
                avail_cap=0,
            ),
            cs.make_peer(
                "127.0.0.2:61234",
                "127.0.0.2",
                61234,
                16 << 20,
                0,
                16 << 20,
                avail_cap=16 << 20,
            ),
        ]
        for i in range(16):
            plan_i = d_rt._route_layout(f"fk{i}", 1 << 20, ring, allow_subchunk=False)
            self.assertEqual(plan_i[0][5]["peer_id"], "127.0.0.2:61234")
        d_rt.stop()

        # 3. Transient FALLBACK_TCP (rdma_session_limit) cools down instead of permanently disabling RDMA;
        #    reason='no_rdma' still disables permanently.
        cli = cs.CkptCacheClient(tu.unique_socket("fb_t"), 2.0, True, auth_token="tok")
        cli._rdma_init = True
        cli._rdma_ctxs = [(10, None)]
        fake_sock = type("S", (), {"close": lambda self: None})()
        with patch.object(
            ckpt_rdma, "qp_create", return_value=(1, {"dev": "d"})
        ), patch.object(ckpt_rdma, "qp_destroy", return_value=None), patch.object(
            ckpt_rdma, "close_ctx", return_value=None
        ):
            with patch.object(
                cli,
                "_rpc",
                return_value=(
                    fake_sock,
                    {"status": "FALLBACK_TCP", "reason": "rdma_session_limit"},
                    0,
                ),
            ):
                self.assertIsNone(cli._get_rdma_peer("127.0.0.2", 61234))
            self.assertNotIn(("127.0.0.2", 61234), cli._rdma_disabled)
            self.assertIn(("127.0.0.2", 61234), cli._rdma_temp_disabled)
            with patch.object(
                cli,
                "_rpc",
                return_value=(
                    fake_sock,
                    {"status": "FALLBACK_TCP", "reason": "no_rdma"},
                    0,
                ),
            ):
                self.assertIsNone(cli._get_rdma_peer("127.0.0.3", 61234))
            self.assertIn(("127.0.0.3", 61234), cli._rdma_disabled)
            cli.close()

        # 4. Old peer heartbeat without 'inv' cap / 'known_epoch' receives no inv_keys bloat.
        d_hb = tu.make_daemon(
            tu.unique_socket("hb_o"), max_cache_bytes=4 << 20, auth_token="tok"
        )
        try:
            d_hb.start()
            self.daemons.append(d_hb)
            self.assertTrue(d_hb.pool.fill_from_file("k:0", *id1, 0, 1024))
            with d_hb._peers_lock:
                d_hb._static_peers = [("127.0.0.1", 61999)]
            rep = cs._tcp_rpc(
                "127.0.0.1",
                d_hb.bound_port,
                {
                    "op": "HEARTBEAT",
                    "peer": {
                        "peer_id": "127.0.0.1:61999",
                        "host": "127.0.0.1",
                        "port": 61999,
                        "max_bytes": 1000,
                        "used_bytes": 0,
                        "free_bytes": 1000,
                    },
                },
                1.0,
                1.0,
                token="tok",
            )
            self.assertEqual(rep["status"], "OK")
            self.assertNotIn("inv_keys", rep)
            self.assertIn("avail_cap", rep["peer"])
        finally:
            if d_hb in self.daemons:
                self.daemons.remove(d_hb)
                d_hb.stop()

    def test_multistripe_fill_fallback_and_dup_oserror_safety(self):
        # 1. Multi-stripe _fill_memfd_direct waits for ALL stripes even when stripe 0 falls back.
        data = (b"H" * 4096) + (b"A" * 4096) + (b"B" * 4096) + (b"C" * 4096)
        mp = self.wb("multistripe.safetensors", data)
        mt, sz = os.stat(mp).st_mtime_ns, os.stat(mp).st_size
        real_pread = cs._pread_exact
        einv0 = [0]

        def einval_stripe0(fd, ptr, ln, offset):
            if offset == 4096 and einv0[0] == 0:
                einv0[0] = 1
                raise OSError(errno.EINVAL, "simulated stripe 0 EINVAL")
            if offset == 8192:
                time.sleep(0.03)
            return real_pread(fd, ptr, ln, offset)

        with patch.object(cs, "_PARALLEL_FILL_STRIPE", 4096), patch.object(
            cs, "_PARALLEL_FILL_THRESHOLD", 4096
        ), patch.object(
            cs,
            "_open_direct_or_buffered",
            side_effect=lambda p, ef=0: (os.open(p, os.O_RDONLY | ef), True),
        ), patch.object(
            cs, "_pread_exact", side_effect=einval_stripe0
        ):
            rfd = cs.create_sealed_memfd_from_file(mp, mt, sz, 4096, 12288)
            self.assertIsNotNone(rfd)
            try:
                self.assertEqual(
                    os.pread(rfd, 12288, 0),
                    (b"A" * 4096) + (b"B" * 4096) + (b"C" * 4096),
                )
            finally:
                os.close(rfd)
            self.assertFalse(cs._FILL_TLS.last_direct)

        # 2. os.dup OSError in acquire_rdma_lease never leaks an unset event in _reg_inflight.
        pool = cs.MemfdPool(1 << 20)
        p_dup = self.wb("dup_err.safetensors", b"D" * 4096)
        id_dup = cs.stat_file_identity(p_dup)
        self.assertTrue(pool.fill_from_file("k_dup:0", *id_dup, 0, 4096))
        real_dup = os.dup
        dup_fail = [0]

        def fail_first_dup(fd):
            if dup_fail[0] == 0:
                dup_fail[0] = 1
                raise OSError(errno.EMFILE, "simulated EMFILE")
            return real_dup(fd)

        pending_ev = threading.Event()
        with patch.object(ckpt_rdma, "mmap_ro", return_value=0x2000), patch.object(
            ckpt_rdma, "reg_mr", return_value=(300, 301, 400, 0)
        ), patch.object(ckpt_rdma, "munmap", return_value=None), patch.object(
            ckpt_rdma, "dereg_mr", return_value=None
        ):
            try:
                with patch("os.dup", side_effect=fail_first_dup):
                    self.assertIsNone(pool.acquire_rdma_lease("k_dup:0", [10]))
                self.assertEqual(dup_fail[0], 1)
                self.assertNotIn("k_dup:0", pool._reg_inflight)

                lease = pool.acquire_rdma_lease("k_dup:0", [10])
                self.assertIsNotNone(lease)
                pool.release_rdma_lease("k_dup:0", lease[3])

                pool._reg_inflight["k_wait"] = pending_ev
            finally:
                pool.close()
        self.assertTrue(pending_ev.is_set())

    def test_lazy_digests_multi_qp_lag_and_numa_affinity(self):
        # 1. Cold fill skips synchronous hashing; no_digest RDMA avoids _hash_blocks completely;
        #    verify_rdma_digests=True and TCP GET_RANGE compute & cache digests lazily on demand.
        sz = 1 << 20
        blob = bytes([(i * 13 + 7) & 0xFF for i in range(sz)])
        fp = self.wb("lazy_dig.safetensors", blob)
        tok = "tok-lazy"
        real_hash = cs._hash_blocks
        hash_calls = [0]

        def tracked_hash(*a, **kw):
            hash_calls[0] += 1
            return real_hash(*a, **kw)

        s_inf = ckpt_rdma.RdmaInfo(
            dev_name=b"mlx5_bond_0",
            port_num=1,
            active_mtu=5,
            link_layer=2,
            gid_index=3,
            max_rd_atomic=16,
        )
        c_inf = ckpt_rdma.RdmaInfo(
            dev_name=b"mlx5_bond_0",
            port_num=1,
            active_mtu=5,
            link_layer=2,
            gid_index=3,
            max_rd_atomic=16,
        )
        nop = lambda *_: None
        rmem, src = bytearray(blob), bytearray(sz)
        rb = ctypes.addressof((ctypes.c_char * sz).from_buffer(rmem))
        la = ctypes.addressof((ctypes.c_char * sz).from_buffer(src))
        qp_cnt = [0]
        calls = []

        def fake_qp_create(cp, inf):
            qp_cnt[0] += 1
            qid = 8000 + qp_cnt[0]
            return qid, {
                "qpn": qid,
                "psn": 1,
                "lid": 0,
                "gid": inf.gid_hex,
                "mtu": 5,
                "dev": f"bond_{cp}",
            }

        def fake_mul(ops, _t):
            calls.append(list(ops))
            for _, d, _, r, _, n in ops:
                ctypes.memmove(d, ctypes.c_void_p(r), n)

        pm = dict(
            close_ctx=nop,
            mmap_ro=lambda *_: rb,
            munmap=nop,
            reg_mr=lambda c, *_a, **_k: (300 + c, 11, 700 + c, 0),
            dereg_mr=nop,
            rail_key=lambda inf: inf.device_name,
            rail_qps_per_dev=lambda _inf: 2,
            qp_create=fake_qp_create,
            qp_connect=nop,
            qp_destroy=nop,
            qp_read_multi=fake_mul,
        )
        with patch.object(cs, "_hash_blocks", side_effect=tracked_hash), patch.multiple(
            ckpt_rdma, **pm
        ), patch.object(
            ckpt_rdma,
            "open_ctxs",
            side_effect=[[(100, s_inf), (101, s_inf)], [(200, c_inf), (201, c_inf)]],
        ):
            srv = tu.make_daemon(
                tu.unique_socket("lazy"),
                auth_token=tok,
                allowed_roots=(self.tmpdir,),
                transport="rdma",
            )
            srv.start()
            self.daemons.append(srv)
            cli = cs.CkptCacheClient(tu.unique_socket("lc1"), 5.0, True, auth_token=tok)
            self.assertFalse(cli.verify_rdma_digests)
            fk, ref, pl = tu.make_remote_plan(fp, "127.0.0.1", srv.bound_port)
            # Pre-fill server pool and confirm _entries[k][2] is None & hash_calls == 0
            ident = cs.stat_file_identity(fp)
            ckey = cs.make_chunk_key(cs.make_file_key(*ident), 0, 0, sz, sz)
            self.assertTrue(srv.pool.fill_from_file(ckey, *ident, 0, sz, file_key=fk))
            self.assertEqual(hash_calls[0], 0)
            self.assertIsNone(srv.pool._entries[ckey][2])

            mv = memoryview(src)
            lks = {200: 50, 201: 51}
            try:
                # Default fast RDMA (no_digest=True): unaligned + full reads skip hashing on both sides
                got = bytearray()
                self.assertTrue(
                    cli.read_remote_range_rdma(
                        ref,
                        pl,
                        77,
                        12345,
                        lambda: (la, lks, mv),
                        lambda bo, _d, n: got.extend(src[bo : bo + n]),
                    )
                )
                self.assertEqual(bytes(got), blob[77 : 77 + 12345])
                self.assertEqual(hash_calls[0], 0)
                self.assertIsNone(srv.pool._entries[ckey][2])

                calls.clear()
                got_full = bytearray()
                self.assertTrue(
                    cli.read_remote_range_rdma(
                        ref,
                        pl,
                        0,
                        sz,
                        lambda: (la, lks, mv),
                        lambda bo, _d, n: got_full.extend(src[bo : bo + n]),
                    )
                )
                self.assertEqual(bytes(got_full), blob)
                self.assertEqual(hash_calls[0], 0)
                # 2 NICs * 2 QPs/bond = 4 QPs active on 1 MiB transfer!
                self.assertEqual(len(calls[0]), 4)
                self.assertEqual(len({x[0] for x in calls[0]}), 4)

                # Explicit verify_rdma_digests=True triggers lazy server digest once & verifies client
                cli_v = cs.CkptCacheClient(
                    tu.unique_socket("lc_v"),
                    5.0,
                    True,
                    auth_token=tok,
                    verify_rdma_digests=True,
                )
                cli_v._rdma_init = True
                cli_v._rdma_ctxs = [(200, c_inf), (201, c_inf)]
                got_v = bytearray()
                self.assertTrue(
                    cli_v.read_remote_range_rdma(
                        ref,
                        pl,
                        0,
                        sz,
                        lambda: (la, lks, mv),
                        lambda bo, _d, n: got_v.extend(src[bo : bo + n]),
                    )
                )
                self.assertEqual(bytes(got_v), blob)
                self.assertEqual(hash_calls[0], 2)
                self.assertIsNotNone(srv.pool._entries[ckey][2])
                cli_v.release_shard_leases(pl)
                cli_v.close()

                # TCP GET_RANGE also works with cached/lazy digest
                cli_t = cs.CkptCacheClient(
                    tu.unique_socket("lc_t"), 5.0, False, auth_token=tok
                )
                self.assertEqual(_read_plan(cli_t, pl), blob)
                cli_t.close()
            finally:
                mv.release()
                cli.release_shard_leases(pl)
                cli.close()
                pl.close()
                srv.stop()
                self.daemons.remove(srv)

        # 2. Backward-compatible extra_rails fallback when talking to an old daemon without extra_rails in reply.
        destroyed = []
        with patch.multiple(
            ckpt_rdma,
            close_ctx=nop,
            rail_key=lambda inf: inf.device_name,
            rail_qps_per_dev=lambda _inf: 2,
            qp_create=fake_qp_create,
            qp_connect=nop,
            qp_destroy=destroyed.append,
        ):
            cli_compat = cs.CkptCacheClient(
                tu.unique_socket("old_srv"), 2.0, True, auth_token=tok
            )
            cli_compat._rdma_init = True
            cli_compat._rdma_ctxs = [(200, c_inf)]
            fake_sock = type(
                "S", (), {"close": lambda self: None, "setsockopt": lambda *_: None}
            )()
            old_rep = {
                "status": "OK",
                "qpn": 1,
                "psn": 1,
                "lid": 0,
                "gid": c_inf.gid_hex,
                "mtu": 5,
                "rails": [
                    {"qpn": 1, "psn": 1, "lid": 0, "gid": c_inf.gid_hex, "mtu": 5}
                ],
            }
            with patch.object(cli_compat, "_rpc", return_value=(fake_sock, old_rep, 0)):
                peer = cli_compat._get_rdma_peer("127.0.0.4", 61234)
            self.assertIsNotNone(peer)
            self.assertEqual(len(peer[1]), 1)
            self.assertEqual(len(destroyed), 1)
            cli_compat.close()

        # 3. preferred_numa filters devices to matching NUMA node and falls back if none match.
        opened = []

        def fake_open_c(dev_b, _ref):
            opened.append(dev_b.decode())
            return 100 + len(opened)

        dummy_lib = types.SimpleNamespace(ckpt_rdma_open=fake_open_c)
        with patch.object(ckpt_rdma, "_LIB", dummy_lib), patch.object(
            ckpt_rdma, "close_ctx", nop
        ), patch.object(
            ckpt_rdma, "list_devs", return_value=["mlx5_bond_0", "mlx5_bond_4"]
        ), patch.object(
            ckpt_rdma,
            "dev_name_numa_node",
            side_effect=lambda d: {"mlx5_bond_0": 0, "mlx5_bond_4": 1}[d],
        ), patch.object(
            ckpt_rdma, "rail_key", lambda inf: inf.device_name
        ):
            ctxs1 = ckpt_rdma.open_ctxs(preferred_numa=1)
            # Only 1 NUMA-local NIC (<4): keep every NIC, local one first.
            self.assertEqual(opened, ["mlx5_bond_4", "mlx5_bond_0"])
            self.assertEqual(len(ctxs1), 2)
            opened.clear()
            ctxs_fb = ckpt_rdma.open_ctxs(preferred_numa=3)
            self.assertEqual(opened, ["mlx5_bond_0", "mlx5_bond_4"])
            self.assertEqual(len(ctxs_fb), 2)

        # 3b. 8-NIC host with 4 local NICs per NUMA narrows to the local NICs only;
        #     a 4-NIC host with 2 local NICs keeps all 4 (local first).
        opened.clear()
        numa8 = {f"mlx5_bond_{i}": (0 if i < 4 else 1) for i in range(8)}
        with patch.object(ckpt_rdma, "_LIB", dummy_lib), patch.object(
            ckpt_rdma, "close_ctx", nop
        ), patch.object(ckpt_rdma, "list_devs", return_value=list(numa8)), patch.object(
            ckpt_rdma, "dev_name_numa_node", side_effect=lambda d: numa8[d]
        ), patch.object(
            ckpt_rdma, "rail_key", lambda inf: inf.device_name
        ):
            self.assertEqual(len(ckpt_rdma.open_ctxs(preferred_numa=1)), 4)
            self.assertEqual(opened, [f"mlx5_bond_{i}" for i in range(4, 8)])
        opened.clear()
        numa4 = {"mlx5_4": 0, "mlx5_14": 0, "mlx5_17": 1, "mlx5_31": 1}
        with patch.object(ckpt_rdma, "_LIB", dummy_lib), patch.object(
            ckpt_rdma, "close_ctx", nop
        ), patch.object(ckpt_rdma, "list_devs", return_value=list(numa4)), patch.object(
            ckpt_rdma, "dev_name_numa_node", side_effect=lambda d: numa4[d]
        ), patch.object(
            ckpt_rdma, "rail_key", lambda inf: inf.device_name
        ):
            self.assertEqual(len(ckpt_rdma.open_ctxs(preferred_numa=1)), 4)
            self.assertEqual(opened, ["mlx5_17", "mlx5_31", "mlx5_4", "mlx5_14"])

        # 4. rail_qps_per_dev falls back to rate/name when bonding/slaves is hidden.
        def info_for(name):
            return ckpt_rdma.RdmaInfo(
                dev_name=name,
                port_num=1,
                active_mtu=5,
                link_layer=2,
                gid_index=3,
                max_rd_atomic=16,
            )

        def fake_open_rate(rate_txt):
            def _fo(path, *_a, **_k):
                if path.endswith("/rate"):
                    return io.StringIO(rate_txt)
                raise OSError("hidden in netns")

            return _fo

        self.assertEqual(ckpt_rdma.rail_qps_per_dev(info_for(b"mlx5_bond_3")), 2)
        with patch.object(
            ckpt_rdma,
            "open",
            create=True,
            side_effect=fake_open_rate("400 Gb/sec (4X)"),
        ):
            self.assertEqual(ckpt_rdma.rail_qps_per_dev(info_for(b"mlx5_9")), 2)
        with patch.object(
            ckpt_rdma,
            "open",
            create=True,
            side_effect=fake_open_rate("200 Gb/sec (2X)"),
        ):
            self.assertEqual(ckpt_rdma.rail_qps_per_dev(info_for(b"mlx5_9")), 1)

        # 5. Hopeless host-memory pressure fails fast instead of queueing on fill slots.
        hp_file = self.wb("hopeless.bin", b"h" * 300)
        hp_id = cs.stat_file_identity(hp_file)
        pool_h = cs.MemfdPool(
            4096,
            0.80,
            0.60,
            sample_fn=lambda _u: (900, 1000),
            max_concurrent_fills=1,
            fill_wait_s=5.0,
        )
        self.assertTrue(pool_h._fill_sem.acquire(timeout=1.0))
        try:
            t_h = time.monotonic()
            self.assertFalse(pool_h.fill_from_file("hp:0", *hp_id, 0, 300))
            self.assertLess(time.monotonic() - t_h, 0.5)
            self.assertEqual(pool_h.last_bypass_reason(), "host_mem_high_watermark")
        finally:
            pool_h._fill_sem.release()
            pool_h.close()
        pool_ok = cs.MemfdPool(
            4096,
            0.80,
            0.60,
            sample_fn=lambda _u: (500, 1000),
            max_concurrent_fills=1,
            fill_wait_s=0.1,
        )
        self.assertTrue(pool_ok._fill_sem.acquire(timeout=1.0))
        try:
            self.assertFalse(pool_ok.fill_from_file("ok:0", *hp_id, 0, 300))
            self.assertEqual(pool_ok.last_bypass_reason(), "fill_busy")
        finally:
            pool_ok._fill_sem.release()
            pool_ok.close()

        # 4. Partial primary destroy followed by qp_connect failure on eqps must not double-destroy QPs.
        destroyed4, closed4 = [], []
        qids = iter([101, 201, 102, 202])

        def qp_create_4(cp, inf):
            qid = next(qids)
            return qid, {
                "qpn": qid,
                "psn": 1,
                "lid": 0,
                "gid": inf.gid_hex,
                "mtu": 5,
                "dev": f"bond_{cp}",
            }

        def qp_connect_4(qp, _peer):
            if qp == 201:
                raise OSError("extra_boom")

        dummy_sock = type(
            "Sock4",
            (),
            {
                "close": lambda self: closed4.append(True),
                "setsockopt": lambda *_: None,
            },
        )()
        partial_rep = {
            "status": "OK",
            "qpn": 1,
            "psn": 1,
            "lid": 0,
            "gid": c_inf.gid_hex,
            "mtu": 5,
            "rails": [{"qpn": 1, "psn": 1, "lid": 0, "gid": c_inf.gid_hex, "mtu": 5}],
            "extra_rails": [
                {"qpn": 2, "psn": 1, "lid": 0, "gid": c_inf.gid_hex, "mtu": 5}
            ],
        }
        with patch.multiple(
            ckpt_rdma,
            close_ctx=nop,
            rail_key=lambda inf: inf.device_name,
            rail_qps_per_dev=lambda _inf: 2,
            qp_create=qp_create_4,
            qp_connect=qp_connect_4,
            qp_destroy=destroyed4.append,
        ):
            cli4 = cs.CkptCacheClient(
                tu.unique_socket("ddest"), 2.0, True, auth_token=tok
            )
            cli4._rdma_init = True
            cli4._rdma_ctxs = [(200, c_inf), (201, c_inf)]
            try:
                with patch.object(
                    cli4, "_rpc", return_value=(dummy_sock, partial_rep, b"")
                ):
                    self.assertIsNone(cli4._get_rdma_peer("127.0.0.5", 61234))
            finally:
                cli4.close()
        self.assertEqual(closed4, [True])
        self.assertEqual(len(destroyed4), 4)
        self.assertEqual(set(destroyed4), {101, 102, 201, 202})


if __name__ == "__main__":
    unittest.main()
