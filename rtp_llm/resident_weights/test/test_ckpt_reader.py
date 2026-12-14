"""Reader tests: dtypes, slices, MoE, invalidation, fail-open & 4-node E2E."""

import base64, errno, json, os, socket, struct, threading, time, types, unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import safetensors.torch, torch
from rtp_llm.resident_weights import ckpt_rdma, ckpt_reader as cr, ckpt_store as cs
from rtp_llm.resident_weights.ckpt_reader import CachedShardSource, create_shard_reader
from rtp_llm.resident_weights.test import _ckpt_test_util as tu
from rtp_llm.utils import ckpt_file_info as cfi, database as db_mod
from rtp_llm.utils.database import CkptDatabase

join = os.path.join


class CkptCacheReaderTest(tu.CkptTestBase):
    def setUp(self):
        super().setUp()
        cfi._FILE_META_CACHE.clear()
        db_mod._INDEX_CACHE.clear()

    def test_local_dtypes_slices_moe_and_invalidation(self):
        d = tu.make_daemon(tu.unique_socket("local"), max_cache_bytes=128 << 20)
        d.start()
        self.daemons.append(d)
        cdir = join(self.tmpdir, "ckpt_dir")
        exp_t, files = tu.build_torch_sample_shards(cdir, (4, 6))
        cfg = types.SimpleNamespace(socket=d._socket_name)
        sr = create_shard_reader(cfg, timeout_s=5.0)
        self.assertTrue(sr.is_cache_backed() and type(sr) is CachedShardSource)
        db = CkptDatabase(cdir, ckpt_cache_config=cfg)
        try:
            for nm, exp in exp_t.items():
                self.assertEqual(db.get_tensor_shape(nm), exp.shape)
                got = db.load_tensor(nm, data_type=None)[0]
                self.assertEqual((got.dtype, got.shape), (exp.dtype, exp.shape))
                if exp.numel() > 0:
                    g8 = got.reshape(-1).view(torch.uint8)
                    self.assertTrue(torch.equal(g8, exp.reshape(-1).view(torch.uint8)))
            sl_cases = (
                (
                    (slice(1, 3), slice(None)),
                    "w_f32",
                    torch.float32,
                    exp_t["w_f32"][1:3, :],
                ),
                (
                    (slice(None), slice(2, 5)),
                    "w_f32",
                    torch.float32,
                    exp_t["w_f32"][:, 2:5],
                ),
                ((2,), "w_i64", torch.int64, exp_t["w_i64"][2]),
            )
            for sl, nm, dt, ref in sl_cases:
                with self.subTest(nm=nm, sl=sl):
                    self.assertTrue(torch.equal(db.load_tensor_slice(nm, sl, dt), ref))
            s0 = files[0]
            info0 = cfi.CkptFileInfo(s0, shard_reader=sr)
            self.assertIs(type(info0._reader), cfi.CachedSafetensorsReader)
            self.assertTrue(
                torch.equal(info0.load_tensors("cpu")["w_f32"], exp_t["w_f32"])
            )
            self.assertGreaterEqual(info0.get_tensor_read_order("w_f32"), 0)
            info0.close_safetensor_handle()
            want = {"w_bool", "w_empty", "layers.0.exp.1.w1", "layers.0.exp.3.w1"}
            stk = {"layers.0.moe.w": "layers.0.exp.{expert_id}.w1"}
            ld = dict(
                db.fastsafetensors_weights_iterator(
                    "cpu", False, stk, want.__contains__
                )
            )
            self.assertEqual(set(ld), want)
            self.assertTrue(
                torch.equal(ld["layers.0.exp.1.w1"], exp_t["layers.0.moe.w"][1])
            )
        finally:
            db.close()
            sr.close_all()

        s0_new = {**safetensors.torch.load_file(s0), "w_f32": torch.ones((4, 6)) * 7.0}
        mt = os.stat(s0).st_mtime_ns
        safetensors.torch.save_file(s0_new, s0)
        os.utime(s0, ns=(mt + 10_000_000, mt + 10_000_000))
        for _ in range(2):
            cfi._FILE_META_CACHE.clear()
            db2 = CkptDatabase(cdir, ckpt_cache_config=cfg)
            try:
                got2 = db2.load_tensor("w_f32", data_type=torch.float32)[0]
                self.assertTrue(torch.equal(got2, s0_new["w_f32"]))
            finally:
                db2.close()
            d.stop()

    def test_4node_streaming_e8m0_and_per_rank_fail_open(self):
        socks, nodes = self.c4(max_cache_bytes=64 << 20, prefix="e2e")
        ddir = join(self.tmpdir, "dist")
        os.makedirs(ddir)
        lt = torch.arange(3_000_000, dtype=torch.float32).reshape(1500, 2000)
        mw = torch.randn(4, 256, 256, dtype=torch.bfloat16)
        sa, sb, pt = (join(ddir, n) for n in ("a.safetensors", "b.safetensors", "l.pt"))
        safetensors.torch.save_file({"embed": lt}, sa)
        safetensors.torch.save_file({"moe.w": mw}, sb)
        torch.save({"legacy": torch.tensor([1, 2, 3])}, pt)
        lsr = create_shard_reader(socket_name="")
        self.assertFalse(lsr.is_cache_backed())
        self.assertIs(
            type(cfi.CkptFileInfo(sa, shard_reader=lsr)._reader),
            cfi.LocalSafetensorsReader,
        )
        pi = cfi.CkptFileInfo(pt, shard_reader=lsr)
        self.assertIs(type(pi._reader), cfi.TorchCheckpointReader)
        self.assertTrue(
            torch.equal(pi.load_tensor("legacy", torch.int64), torch.tensor([1, 2, 3]))
        )
        dsr = create_shard_reader(socket_name=socks[0], timeout_s=5.0)
        db = CkptDatabase(ddir, shard_reader=dsr)
        try:
            wf = {"embed", "moe.exp.0.w", "moe.exp.2.w"}.__contains__
            out = dict(
                db.fastsafetensors_weights_iterator(
                    "cpu", False, {"moe.w": "moe.exp.{expert_id}.w"}, wf
                )
            )
        finally:
            db.close()
            dsr.close_all()
        self.assertEqual(set(out), {"embed", "moe.exp.0.w", "moe.exp.2.w"})
        self.assertTrue(
            torch.equal(out["embed"], lt) and torch.equal(out["moe.exp.2.w"], mw[2])
        )
        t32 = {f"w{i:02d}": torch.randn(16, 16) for i in range(32)}
        tcli = cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
        for ti in range(16):
            tpath = join(ddir, f"win_{ti}.safetensors")
            safetensors.torch.save_file(t32, tpath)
            pl = tcli.lookup_shard(tpath)
            if pl is not None and pl.chunks and not pl.chunks[0].is_local:
                pl.close()
                break
        from rtp_llm.resident_weights import ckpt_reader as cr

        tsr = CachedShardSource(tcli)
        try:
            self.assertEqual(len(dict(tsr.iter_safetensors([tpath], "cpu"))), 32)
            r0 = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"]
            tsr2 = CachedShardSource(
                cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
            )
            tsr3 = CachedShardSource(
                cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
            )
            try:
                out32 = dict(tsr2.iter_safetensors([tpath], "cpu"))
                dr = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"] - r0
                r1 = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"]
                lt32 = {k: tsr3.load_tensor(tpath, k, None) for k in t32}
                dr_lt = tu.sum_pool_stats(nodes, ("remote_hits",))["remote_hits"] - r1
                self.assertEqual(dr_lt, 1)
                self.assertTrue(all(torch.equal(lt32[k], v) for k, v in t32.items()))
                tsr3.close_file(tpath)
                self.assertEqual(len(tsr3._win_cache), 0)
            finally:
                tsr2.close_all()
                tsr3.close_all()
        finally:
            tsr.close_all()
        self.assertTrue(
            dr == 1 and all(torch.equal(out32[k], v) for k, v in t32.items())
        )
        big = {
            "a": torch.arange(180000, dtype=torch.float32),
            "b": torch.arange(360000, dtype=torch.float32),
            "c": torch.arange(160000, dtype=torch.float32),
        }
        bcli = cs.CkptCacheClient(socks[0], 5.0, allow_rdma=False)
        for ti in range(16):
            bpath = join(ddir, f"span_win_{ti}.safetensors")
            safetensors.torch.save_file(big, bpath)
            bpl = bcli.lookup_shard(bpath)
            if bpl is not None and bpl.chunks and not bpl.chunks[0].is_local:
                bpl.close()
                break
        bc = CachedShardSource(bcli)
        try:
            with patch.object(cr, "_WIN_BYTES", 1 << 20):
                for k, v in big.items():
                    self.assertTrue(torch.equal(bc.load_tensor(bpath, k, None), v))
        finally:
            bc.close_all()
        if "float8_e8m0fnu" in vars(torch):
            e8d = join(self.tmpdir, "e8")
            os.makedirs(e8d)
            hdr = json.dumps(
                {"s": {"dtype": "F8_E8M0", "shape": [4, 6], "data_offsets": [0, 24]}}
            ).encode()
            hdr += b" " * ((8 - len(hdr) % 8) % 8)
            with open(join(e8d, "m.safetensors"), "wb") as f:
                f.write(struct.pack("<Q", len(hdr)) + hdr + bytes(range(24)))
            e8r = create_shard_reader(socket_name=socks[0], timeout_s=5.0)
            de8 = CkptDatabase(e8d, shard_reader=e8r)
            try:
                g = dict(de8.fastsafetensors_weights_iterator("cpu", False))["s"]
                self.assertEqual((g.dtype, g.shape), (torch.float8_e8m0fnu, (4, 6)))
            finally:
                de8.close()
                e8r.close_all()
        dead = create_shard_reader(socket_name=tu.unique_socket("dead"), timeout_s=0.5)
        try:
            dbd = CkptDatabase(None, shard_reader=dead)
            dbd.pretrain_file_list = [cfi.CkptFileInfo(file_name=sa, shard_reader=dead)]
            self.assertTrue(
                torch.equal(
                    dict(dbd.fastsafetensors_weights_iterator("cpu", False))["embed"],
                    lt,
                )
            )
            dbs = CkptDatabase(None, shard_reader=dead)
            dbs.pretrain_file_list = [
                types.SimpleNamespace(file_name="missing.safetensors")
            ]
            with patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}), patch.object(
                dbs, "_legacy_fastsafetensors_weights_iterator", return_value=iter([])
            ) as leg:
                list(dbs.fastsafetensors_weights_iterator("cpu", False))
                leg.assert_called_once()
        finally:
            dead.close_all()

    def test_corrupted_remote_chunk_fails_open(self):
        st_p = self.wb("corrupt.safetensors", b"")
        exp = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
        safetensors.torch.save_file({"w": exp}, st_p)
        srv = socket.create_server(("127.0.0.1", 0), reuse_port=False)
        srv.settimeout(0.2)
        ev, sz = threading.Event(), os.path.getsize(st_p)

        def serve():
            while not ev.is_set():
                try:
                    c, _ = srv.accept()
                except (socket.timeout, OSError):
                    continue
                with c:
                    if cs.read_tcp_header(c, token="tok")[0]["op"] == "GET_RANGE":
                        digs = base64.b64encode(b"\x00" * 16).decode()
                        rep = dict(
                            status="OK",
                            payload_len=sz,
                            aligned_start=0,
                            digest_block_bytes=sz,
                            block_digests=digs,
                        )
                        cs.write_tcp_frame(c, rep, payload=b"\xff" * sz, token="tok")

        threading.Thread(target=serve, daemon=True).start()
        try:
            cli = cs.CkptCacheClient(
                tu.unique_socket("bad"), 2.0, False, auth_token="tok"
            )
            _fk, ref, pl = tu.make_remote_plan(st_p, "127.0.0.1", srv.getsockname()[1])
            copied, mv = [], memoryview(bytearray(sz))
            self.assertFalse(
                cli.stream_remote_range(
                    ref, pl, 0, sz, lambda: mv, lambda _a, _b, n: copied.append(n)
                )
            )
            self.assertEqual(copied, [])
            cli.lookup_shard = lambda _p: pl
            rdr = CachedShardSource(cli)
            self.assertTrue(
                torch.equal(dict(rdr.iter_safetensors([st_p], "cpu"))["w"], exp)
            )
            rdr.close_all()
        finally:
            ev.set()
            srv.close()

    def test_order_skip_tcp_on_timeout_sorted_fallback_slice_and_summaries(self):
        # Craft a valid safetensors shard whose JSON key order puts b_second
        # ahead of a_first while data_offsets put a_first at byte offset 0.
        a_t = torch.arange(8, dtype=torch.float32)
        b_t = torch.arange(8, 16, dtype=torch.float32)
        hdr_json = json.dumps(
            {
                "b_second": {"dtype": "F32", "shape": [8], "data_offsets": [32, 64]},
                "a_first": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
            }
        ).encode("utf-8")
        hdr_json += b" " * ((-len(hdr_json)) % 8)
        p0 = self.wb(
            "s0.safetensors",
            struct.pack("<Q", len(hdr_json))
            + hdr_json
            + a_t.numpy().tobytes()
            + b_t.numpy().tobytes(),
        )
        p1 = self.wb("s1.safetensors", b"")
        mat = torch.arange(128, dtype=torch.float32).reshape(16, 8)
        safetensors.torch.save_file({"mat": mat}, p1)

        # 1. Verify caller order preservation + sorted fallback key order + iter summary.
        dead = cs.CkptCacheClient(tu.unique_socket("miss"), 1.0, False)
        rdr = CachedShardSource(dead)
        seen_paths, fb_order = [], []
        real_safe_open = safetensors.torch.safe_open

        class _WrapSF:
            def __init__(self, path, inner):
                self._path, self._inner = path, inner

            def __enter__(self):
                seen_paths.append(self._path)
                self._entered = self._inner.__enter__()
                return self

            def __exit__(self, *a):
                return self._inner.__exit__(*a)

            def keys(self):
                return self._entered.keys()

            def get_tensor(self, k):
                if self._path == p0:
                    fb_order.append(k)
                return self._entered.get_tensor(k)

            def get_slice(self, k):
                return self._entered.get_slice(k)

        with patch(
            "rtp_llm.resident_weights.ckpt_reader.safe_open",
            side_effect=lambda p, **kw: _WrapSF(p, real_safe_open(p, **kw)),
        ), self.assertLogs(level="INFO") as it_logs:
            out = dict(rdr.iter_safetensors([p1, p0], "cpu"))
        self.assertEqual(seen_paths, [p1, p0])
        self.assertEqual(fb_order, ["a_first", "b_second"])
        self.assertTrue(torch.equal(out["a_first"], a_t))
        self.assertTrue(torch.equal(out["b_second"], b_t))
        self.assertTrue(any("ckpt_cache iter summary:" in l for l in it_logs.output))

        # 2. Verify RDMA timeout skips TCP and does NOT double-retry via _read_tensor.
        _fk, _ref, plan = tu.make_remote_plan(p1, "127.0.0.1", 61234)
        rcli = cs.CkptCacheClient(tu.unique_socket("rtmo"), 1.0, True, auth_token="tok")
        rcli._rdma_init = True
        rcli._rdma_ctxs = [(1, None)]

        def rdma_timeout(*_a, **_kw):
            rcli._set_tls(last_rdma_status="timeout")
            return False

        rdr_tmo = CachedShardSource(rcli)
        with patch.object(rcli, "lookup_shard", return_value=plan), patch.object(
            rcli, "read_remote_range_rdma", side_effect=rdma_timeout
        ), patch.object(rcli, "stream_remote_range") as tcp_mock, patch.object(
            rdr_tmo, "_read_tensor"
        ) as rt_mock, patch(
            "rtp_llm.resident_weights.ckpt_reader._StreamPool"
        ) as sp_cls, self.assertLogs(
            level="INFO"
        ) as tmo_logs:
            sp_inst = sp_cls.return_value
            sp_inst.bufs = [bytearray(4096)]
            sp_inst.has_rdma = True
            sp_inst._next.return_value = 0
            sp_inst.slot_mr.return_value = (0, {}, memoryview(bytearray(4096)))
            got_tmo = dict(rdr_tmo.iter_safetensors([p1], "cpu"))
        tcp_mock.assert_not_called()
        rt_mock.assert_not_called()
        self.assertTrue(torch.equal(got_tmo["mat"], mat))
        self.assertTrue(any("ckpt_cache iter summary:" in l for l in tmo_logs.output))

        # 3. Verify byte-range slicing in load_tensor and direct summary on close_all().
        d = tu.make_daemon(tu.unique_socket("slc"), max_cache_bytes=16 << 20)
        d.start()
        self.daemons.append(d)
        rdr_d = CachedShardSource(cs.CkptCacheClient(d._socket_name, 2.0))
        read_sizes = []
        orig_rt = rdr_d._read_tensor

        def rec_rt(o, off, nbytes, shape, dt, dev, sp=None, metrics=None):
            read_sizes.append(nbytes)
            return orig_rt(o, off, nbytes, shape, dt, dev, sp, metrics=metrics)

        with patch.object(rdr_d, "_read_tensor", side_effect=rec_rt):
            sliced = rdr_d.load_tensor(
                p1, "mat", None, tensor_slice=(slice(4, 10), slice(None))
            )
        self.assertEqual(read_sizes, [6 * 8 * 4])
        self.assertTrue(torch.equal(sliced, mat[4:10]))
        with self.assertLogs(level="INFO") as dir_logs:
            rdr_d.close_all()
        self.assertTrue(any("ckpt_cache direct summary:" in l for l in dir_logs.output))

        # 4. Verify CkptDatabase fastsafetensors_weights_iterator prunes and rotates by rank.
        db = CkptDatabase(None, shard_reader=rdr_tmo)
        db.pretrain_file_list = [
            cfi.CkptFileInfo(file_name=p0, tensor_names=["a_first", "b_second"]),
            cfi.CkptFileInfo(file_name=p1, tensor_names=["mat"]),
        ]
        captured = {}

        def cap_iter(files, dev, filt, stacked):
            captured["files"] = list(files)
            return iter([])

        with patch.object(
            rdr_tmo, "iter_safetensors", side_effect=cap_iter
        ), patch.object(
            torch.distributed, "is_initialized", return_value=True
        ), patch.object(
            torch.distributed, "get_world_size", return_value=2
        ), patch.object(
            torch.distributed, "get_rank", return_value=1
        ):
            db.fastsafetensors_weights_iterator(
                "cpu", False, local_copyout_filter={"mat"}.__contains__
            )
        self.assertEqual(captured["files"], [p1])
        with patch.object(
            rdr_tmo, "iter_safetensors", side_effect=cap_iter
        ), patch.object(
            torch.distributed, "is_initialized", return_value=True
        ), patch.object(
            torch.distributed, "get_world_size", return_value=2
        ), patch.object(
            torch.distributed, "get_rank", return_value=1
        ):
            db.fastsafetensors_weights_iterator("cpu", False, local_copyout_filter=None)
        self.assertEqual(captured["files"], [p1, p0])

    def test_parallel_pread_fallback_coalesce_oversized_einval_and_cooldown(self):
        # 1. Build a shard with non-4K-aligned offsets, small+oversized+empty tensors, and stacked experts.
        big_t = torch.arange(12000, dtype=torch.float32).reshape(
            3000, 4
        )  # 48000 B (> 16384 B span)
        adj_a = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
        adj_b = torch.arange(64, 128, dtype=torch.bfloat16).reshape(8, 8)
        exp_t = torch.arange(2 * 32, dtype=torch.float32).reshape(2, 32)
        skip_t = torch.ones((4, 4), dtype=torch.float32)
        empty_t = torch.empty((0, 4), dtype=torch.float32)
        pf = self.wb("pread_fb.safetensors", b"")
        safetensors.torch.save_file(
            {
                "adj_a": adj_a,
                "adj_b": adj_b,
                "empty_k": empty_t,
                "experts.weight": exp_t,
                "skip_me": skip_t,
                "big_tensor": big_t,
            },
            pf,
        )

        dead = cs.CkptCacheClient(tu.unique_socket("pread"), 1.0, False)
        rdr = CachedShardSource(dead)
        keep = {"adj_a", "adj_b", "empty_k", "e.0.w", "big_tensor"}.__contains__
        with patch.object(cr, "_FB_PREAD_THRESHOLD", 0), patch.object(
            cr, "_FB_SPAN_BYTES", 16384
        ), patch.object(cr, "_FB_GAP_BYTES", 64), patch(
            "rtp_llm.resident_weights.ckpt_reader.safe_open",
            side_effect=AssertionError(
                "safe_open should not run when fallback_pread succeeds"
            ),
        ), self.assertLogs(
            level="INFO"
        ) as fb_logs:
            out = dict(
                rdr.iter_safetensors(
                    [pf],
                    "cpu",
                    local_copyout_filter=keep,
                    stacked_key_config={"experts.weight": "e.{expert_id}.w"},
                )
            )
        self.assertEqual(
            sorted(out.keys()), ["adj_a", "adj_b", "big_tensor", "e.0.w", "empty_k"]
        )
        self.assertTrue(torch.equal(out["adj_a"], adj_a))
        self.assertTrue(torch.equal(out["adj_b"], adj_b))
        self.assertTrue(torch.equal(out["e.0.w"], exp_t[0]))
        self.assertTrue(torch.equal(out["empty_k"], empty_t))
        self.assertTrue(torch.equal(out["big_tensor"], big_t))
        self.assertTrue(any("fallback=1[cd=0]" in l for l in fb_logs.output))

        # 2. Verify partial yielded skipping + O_DIRECT EINVAL transparent fallback to buffered pread.
        real_pread_exact = cr._pread_exact
        einval_raised = [0]

        def einval_once_open(path):
            return os.open(path, os.O_RDONLY), True

        def mock_pread_exact(fd, ptr, length, offset):
            if einval_raised[0] == 0:
                einval_raised[0] += 1
                raise OSError(errno.EINVAL, "simulated O_DIRECT EINVAL")
            return real_pread_exact(fd, ptr, length, offset)

        _, ref, plan = tu.make_remote_plan(pf, "127.0.0.1", 61234)
        ccli = cs.CkptCacheClient(
            tu.unique_socket("cd_it"), 1.0, True, auth_token="tok"
        )
        ccli._rdma_init = True
        ccli._rdma_ctxs = [(1, None)]

        def rdma_cd(*_a, **_kw):
            ccli._set_tls(last_rdma_status="cooldown")
            return False

        rdr_cd = CachedShardSource(ccli)
        with patch.object(ccli, "lookup_shard", return_value=plan), patch.object(
            ccli, "read_remote_range_rdma", side_effect=rdma_cd
        ), patch.object(ccli, "stream_remote_range") as tcp_m, patch.object(
            cr, "_FB_PREAD_THRESHOLD", 0
        ), patch.object(
            cr, "_FB_SPAN_BYTES", 16384
        ), patch.object(
            cr, "_open_direct_or_buffered", side_effect=einval_once_open
        ), patch.object(
            cr, "_pread_exact", side_effect=mock_pread_exact
        ), patch(
            "rtp_llm.resident_weights.ckpt_reader._StreamPool"
        ) as sp_cls, patch(
            "rtp_llm.resident_weights.ckpt_reader.safe_open",
            side_effect=AssertionError(
                "safe_open should not run after EINVAL buffered fallback"
            ),
        ), self.assertLogs(
            level="INFO"
        ) as cd_logs:
            sp_inst = sp_cls.return_value
            sp_inst.bufs = [bytearray(4096)]
            sp_inst.has_rdma = True
            got_cd = dict(
                rdr_cd.iter_safetensors(
                    [pf],
                    "cpu",
                    local_copyout_filter={"adj_a", "big_tensor"}.__contains__,
                )
            )
        tcp_m.assert_not_called()
        self.assertGreaterEqual(einval_raised[0], 1)
        self.assertTrue(torch.equal(got_cd["adj_a"], adj_a))
        self.assertTrue(torch.equal(got_cd["big_tensor"], big_t))
        self.assertTrue(any("fallback=1[cd=1]" in l for l in cd_logs.output))

    def test_subchunk_cross_boundary_hot_header_oversized_and_congestion(self):
        # 1. Build a ~5 MiB shard spanning multiple 2 MiB sub-chunks with cross-boundary tensors.
        t0 = torch.arange(1_800_000, dtype=torch.uint8)
        t_cross = torch.arange(600_000, dtype=torch.uint8).reshape(600, 1000)
        t_tail = torch.arange(2_800_000, dtype=torch.uint8)
        exp_m = torch.arange(4096, dtype=torch.bfloat16).reshape(2, 2048)
        sub_p = self.wb("multi_sub.safetensors", b"")
        safetensors.torch.save_file(
            {"t0": t0, "t_cross": t_cross, "t_tail": t_tail, "moe.w": exp_m}, sub_p
        )
        socks, nodes = self.c4(
            max_cache_bytes=16 << 20, subchunk_bytes=2 << 20, prefix="mr"
        )
        rdr = CachedShardSource(cs.CkptCacheClient(socks[0], 5.0, False))
        try:
            # Cold get_header must use hot_only=True (0 daemon cold fills).
            self.assertIsNone(rdr.get_header(sub_p))
            self.assertEqual(tu.sum_pool_stats(nodes, ("cold_fills",))["cold_fills"], 0)
            out = dict(
                rdr.iter_safetensors(
                    [sub_p],
                    "cpu",
                    local_copyout_filter={
                        "t0",
                        "t_cross",
                        "t_tail",
                        "e.1.w",
                    }.__contains__,
                    stacked_key_config={"moe.w": "e.{expert_id}.w"},
                )
            )
            self.assertTrue(torch.equal(out["t0"], t0))
            self.assertTrue(torch.equal(out["t_cross"], t_cross))
            self.assertTrue(torch.equal(out["t_tail"], t_tail))
            self.assertTrue(torch.equal(out["e.1.w"], exp_m[1]))
            # Verify load_tensor and contiguous dim-0 slicing across chunk boundary.
            self.assertTrue(
                torch.equal(rdr.load_tensor(sub_p, "t_cross", None), t_cross)
            )
            sl = rdr.load_tensor(
                sub_p, "t_cross", None, tensor_slice=(slice(150, 450), slice(None))
            )
            self.assertTrue(torch.equal(sl, t_cross[150:450]))
            rdr.close_file(sub_p)
        finally:
            rdr.close_all()

        # 2. Oversized cold model anti-amplification (preserves hot shards, avoids daemon eviction).
        d_os = tu.make_daemon(tu.unique_socket("os"), max_cache_bytes=2 << 20)
        d_os.start()
        self.daemons.append(d_os)
        hot_t = torch.arange(64_000, dtype=torch.float32)  # ~256 KiB
        c0_t = torch.arange(350_000, dtype=torch.float32)  # ~1.4 MiB
        c1_t = torch.arange(350_000, dtype=torch.float32)  # ~1.4 MiB
        hot_p, c0_p, c1_p = (
            self.wb("hot.safetensors", b""),
            self.wb("c0.safetensors", b""),
            self.wb("c1.safetensors", b""),
        )
        safetensors.torch.save_file({"hot": hot_t}, hot_p)
        safetensors.torch.save_file({"c0": c0_t}, c0_p)
        safetensors.torch.save_file({"c1": c1_t}, c1_p)

        os_cli = cs.CkptCacheClient(d_os._socket_name, 5.0, False)
        with os_cli.lookup_shard(hot_p) as _hp:
            pass
        self.assertEqual(d_os.pool.stats()["cold_fills"], 1)

        rdr_os = CachedShardSource(os_cli)
        try:
            got_os = dict(rdr_os.iter_safetensors([hot_p, c0_p, c1_p], "cpu"))
            self.assertTrue(torch.equal(got_os["hot"], hot_t))
            self.assertTrue(torch.equal(got_os["c0"], c0_t))
            self.assertTrue(torch.equal(got_os["c1"], c1_t))
            self.assertEqual(d_os.pool.stats()["cold_fills"], 1)
            self.assertEqual(d_os.pool.stats()["evictions"], 0)
            self.assertTrue(
                d_os.pool.has_key(
                    cs.make_chunk_key(
                        cs.make_file_key(*cs.stat_file_identity(hot_p)),
                        0,
                        0,
                        cs.stat_file_identity(hot_p)[2],
                        cs.stat_file_identity(hot_p)[2],
                    )
                )
            )

            # 3. CkptDatabase fastsafetensors_weights_iterator bypasses oversized cold model on world_size > 1.
            db = CkptDatabase(None, shard_reader=rdr_os)
            db.pretrain_file_list = [
                cfi.CkptFileInfo(file_name=c0_p, tensor_names=["c0"]),
                cfi.CkptFileInfo(file_name=c1_p, tensor_names=["c1"]),
            ]
            with patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}), patch.object(
                rdr_os,
                "iter_safetensors",
                side_effect=AssertionError("should bypass iter_safetensors"),
            ), patch.object(
                db, "_legacy_fastsafetensors_weights_iterator", return_value=iter([])
            ) as leg, patch.object(
                torch.distributed, "is_initialized", return_value=True
            ), patch.object(
                torch.distributed, "get_world_size", return_value=2
            ), patch.object(
                torch.distributed, "get_rank", return_value=0
            ), patch(
                "rtp_llm.utils.database.has_module", return_value=True
            ):
                list(db.fastsafetensors_weights_iterator("cpu", False))
                leg.assert_called_once()
        finally:
            rdr_os.close_all()

        # 4. Mid-pass congestion escalation switches remaining shards to hot_only=True.
        t_cli = cs.CkptCacheClient(tu.unique_socket("cong"), 1.0, False)
        seen_calls = []

        def tmo_then_record(path, hot_only=False, prewarm=False):
            seen_calls.append((os.path.basename(path), hot_only, prewarm))
            t_cli._set_tls(
                last_lookup_status="timeout" if len(seen_calls) == 1 else "cold_miss",
                last_bypass_reason=(
                    "lookup_timeout" if len(seen_calls) == 1 else "cold_miss"
                ),
            )
            return None

        rdr_cg = CachedShardSource(t_cli)
        with patch.object(
            t_cli, "cluster_capacity", return_value=(0, 0, 0, 0)
        ), patch.object(t_cli, "lookup_shard", side_effect=tmo_then_record):
            out_cg = dict(rdr_cg.iter_safetensors([c0_p, c1_p], "cpu"))
        self.assertTrue(torch.equal(out_cg["c0"], c0_t))
        self.assertTrue(torch.equal(out_cg["c1"], c1_t))
        self.assertEqual(
            seen_calls,
            [("c0.safetensors", False, False), ("c1.safetensors", True, False)],
        )

    def test_remote_rdma_direct_target_buffer_and_no_redundant_win_cache(self):
        # 1. Aligned >= 4MiB remote tensor uses zero-copy direct RDMA into out.data_ptr() and leaves _win_cache empty.
        big = torch.arange(1 << 20, dtype=torch.float32)  # 4 MiB exact
        small = torch.arange(1024, dtype=torch.float32)
        p_big = self.wb("rdma_dir.safetensors", b"")
        safetensors.torch.save_file({"small": small, "big": big}, p_big)
        _fk, _ref, plan = tu.make_remote_plan(p_big, "127.0.0.1", 61234)

        big_len = big.numel() * big.element_size()
        p_al = self.wb("rdma_aligned.safetensors", b"")
        raw_hdr_obj = {
            "pad": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
            "big": {"dtype": "F32", "shape": [1 << 20], "data_offsets": [0, big_len]},
        }
        raw_hdr_b = json.dumps(raw_hdr_obj).encode("utf-8")
        pad_spaces = cs.DIGEST_BLOCK_BYTES - 8 - len(raw_hdr_b)
        raw_hdr_b += b" " * pad_spaces
        with open(p_al, "wb") as f:
            f.write(
                struct.pack("<Q", len(raw_hdr_b)) + raw_hdr_b + big.numpy().tobytes()
            )
        _fk2, _ref2, al_plan = tu.make_remote_plan(p_al, "127.0.0.1", 61234)

        cli = cs.CkptCacheClient(
            tu.unique_socket("rdma_dir"), 2.0, True, auth_token="tok"
        )
        cli._rdma_init = True
        cli._rdma_ctxs = [(10, None)]
        rdr = CachedShardSource(cli)
        reg_ptrs, dereg_ptrs = [], []

        def fake_reg(cp, addr, length, lw=False, rr=False):
            del rr
            reg_ptrs.append((cp, addr, length, lw))
            return 8000 + len(reg_ptrs), 77, 88, 0

        def fake_rdma_read_from(path):
            def _fn(c, pl, rel, ln, acq_mr, on_chunk):
                del c, pl
                _laddr, _lks, mv = acq_mr()
                with open(path, "rb") as rf:
                    rf.seek(rel)
                    mv[:ln] = rf.read(ln)
                on_chunk(0, 0, ln)
                return True

            return _fn

        self.assertGreaterEqual(cr._DIRECT_RDMA_THRESHOLD, 32 << 20)
        with patch.object(cr, "_DIRECT_RDMA_THRESHOLD", 4 << 20), patch.object(
            cli, "lookup_shard", return_value=al_plan
        ), patch.object(cli, "release_shard_leases", return_value=None), patch.object(
            ckpt_rdma, "reg_mr", side_effect=fake_reg
        ), patch.object(
            ckpt_rdma, "dereg_mr", side_effect=dereg_ptrs.append
        ), patch.object(
            cli, "read_remote_range_rdma", side_effect=fake_rdma_read_from(p_al)
        ), patch.object(
            ckpt_rdma, "close_ctx", return_value=None
        ):
            # Case A: direct >=threshold aligned RDMA writes straight into returned tensor memory.
            got_big = rdr.load_tensor(p_al, "big", None)
            self.assertTrue(torch.equal(got_big, big))
            self.assertIn((10, got_big.data_ptr(), big_len, True), reg_ptrs)
            self.assertIn(8001, dereg_ptrs)
            self.assertEqual(len(rdr._win_cache), 0)

            # Case B: small remote tensor on RDMA uses reusable _cpu_sp and ALSO leaves _win_cache empty.
            with patch.object(cli, "lookup_shard", return_value=plan), patch.object(
                cli, "read_remote_range_rdma", side_effect=fake_rdma_read_from(p_big)
            ):
                got_small = rdr.load_tensor(p_big, "small", None)
            self.assertTrue(torch.equal(got_small, small))
            self.assertEqual(len(rdr._win_cache), 0)
            rdr.close_all()

    def test_parallel_open_shard_and_oversized_strided_probe(self):
        # 1. Lock-free _open_shard allows distinct shards to open concurrently without head-of-line lock blocking.
        pa = self.wb("open_a.safetensors", b"")
        pb = self.wb("open_b.safetensors", b"")
        safetensors.torch.save_file({"a": torch.arange(16, dtype=torch.float32)}, pa)
        safetensors.torch.save_file({"b": torch.arange(16, dtype=torch.float32)}, pb)
        cli = cs.CkptCacheClient(tu.unique_socket("par_open"), 2.0, False)
        rdr = CachedShardSource(cli)
        both_in = threading.Barrier(2, timeout=2.0)

        def fake_lookup(path, hot_only=False, prewarm=False):
            del hot_only, prewarm
            both_in.wait()
            fk, ref, pl = tu.make_remote_plan(path, "127.0.0.1", 61234)
            del fk, ref
            return pl

        with patch.object(cli, "lookup_shard", side_effect=fake_lookup), patch.object(
            cli, "release_shard_leases", return_value=None
        ):
            outs = [None, None]
            t1 = threading.Thread(
                target=lambda: outs.__setitem__(0, rdr._open_shard(pa))
            )
            t2 = threading.Thread(
                target=lambda: outs.__setitem__(1, rdr._open_shard(pb))
            )
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertIsNotNone(outs[0])
            self.assertIsNotNone(outs[1])
            rdr.close_all()

        # 2. Strided 16-shard probe in should_bypass_oversized_cold exits after <=16 probes on 40 cold shards.
        files40 = []
        for i in range(40):
            fp = self.wb(f"big_{i:02d}.safetensors", b"x" * 1024)
            files40.append(fp)
        cli2 = cs.CkptCacheClient(tu.unique_socket("strided"), 2.0, False)
        rdr2 = CachedShardSource(cli2)
        probes = [0]

        def miss_probe(path, hot_only=False, prewarm=False):
            del path, hot_only, prewarm
            probes[0] += 1
            return None

        with patch.object(
            cli2, "cluster_capacity", return_value=(16384, 16384, 2, 8192)
        ), patch.object(cli2, "lookup_shard", side_effect=miss_probe):
            self.assertTrue(rdr2.should_bypass_oversized_cold(files40))
        self.assertLessEqual(probes[0], 16)
        rdr2.close_all()

    def test_multispan_pread_fallback_and_distributed_bypass_consensus(self):
        # 1. Multi-span _pread_span_parallel completes ALL spans even when span 0 falls back.
        span_len = 8 << 20
        mp = self.wb("multispan.bin", (b"X" * (4 << 20)) + (b"Y" * (4 << 20)))
        raw = torch.empty(span_len + 4096, dtype=torch.uint8)
        aligned_ptr = ((raw.data_ptr() + 4095) // 4096) * 4096
        view_off = aligned_ptr - raw.data_ptr()
        dst_view = raw[view_off : view_off + span_len]
        real_pread = cr._pread_exact
        einv0 = [0]

        def einval_span0(fd, ptr, ln, offset):
            if offset == 0 and einv0[0] == 0:
                einv0[0] = 1
                raise OSError(errno.EINVAL, "simulated span 0 EINVAL")
            if offset == (4 << 20):
                time.sleep(0.03)
            return real_pread(fd, ptr, ln, offset)

        fd = os.open(mp, os.O_RDONLY)
        pool = ThreadPoolExecutor(2, thread_name_prefix="test_fb_io")
        try:
            with patch.object(cr, "_pread_exact", side_effect=einval_span0):
                lead, used_direct = cr._pread_span_parallel(
                    pool, fd, True, mp, aligned_ptr, 0, span_len, workers=2
                )
        finally:
            pool.shutdown(wait=True)
            os.close(fd)
        self.assertEqual(lead, 0)
        self.assertFalse(used_direct)
        self.assertEqual(einv0[0], 1)
        self.assertTrue(
            torch.equal(
                dst_view[: 4 << 20], torch.full((4 << 20,), ord("X"), dtype=torch.uint8)
            )
        )
        self.assertTrue(
            torch.equal(
                dst_view[4 << 20 :], torch.full((4 << 20,), ord("Y"), dtype=torch.uint8)
            )
        )

        # 2. iter_safetensors closes _fb_io executor before mmap buffer without BufferError.
        p_fb = self.wb("fb_clean.safetensors", b"")
        t_fb = torch.arange(32, dtype=torch.float32)
        safetensors.torch.save_file({"w": t_fb}, p_fb)
        cli_fb = cs.CkptCacheClient(tu.unique_socket("fb_clean"), 1.0, False)
        rdr_fb = CachedShardSource(cli_fb)
        try:
            with patch.object(
                cli_fb, "cluster_capacity", return_value=(0, 0, 0, 0)
            ), patch.object(cli_fb, "lookup_shard", return_value=None), patch.object(
                cr, "_FB_PREAD_THRESHOLD", 0
            ):
                got_fb = dict(rdr_fb.iter_safetensors([p_fb], "cpu"))
            self.assertTrue(torch.equal(got_fb["w"], t_fb))
        finally:
            rdr_fb.close_all()

        # 3. Distributed bypass consensus uses all_reduce(MAX) when peer rank votes bypass.
        p0 = self.wb("cons_0.safetensors", b"")
        p1 = self.wb("cons_1.safetensors", b"")
        safetensors.torch.save_file({"t0": torch.zeros(4)}, p0)
        safetensors.torch.save_file({"t1": torch.ones(4)}, p1)
        cli_c = cs.CkptCacheClient(tu.unique_socket("cons"), 1.0, False)
        rdr_c = CachedShardSource(cli_c)
        db = CkptDatabase(None, shard_reader=rdr_c)
        db.pretrain_file_list = [
            cfi.CkptFileInfo(file_name=p0, tensor_names=["t0"]),
            cfi.CkptFileInfo(file_name=p1, tensor_names=["t1"]),
        ]
        seen_ops = []

        def fake_all_reduce(tensor, op=None, group=None):
            del group
            seen_ops.append((op, int(tensor.item())))
            tensor.fill_(1)

        try:
            with patch.dict(os.environ, {"FASTSAFETENSORS_NOGDS": "1"}), patch.object(
                rdr_c, "should_bypass_oversized_cold", return_value=False
            ), patch.object(
                rdr_c,
                "iter_safetensors",
                side_effect=AssertionError("must bypass when peer votes bypass"),
            ), patch.object(
                db, "_legacy_fastsafetensors_weights_iterator", return_value=iter([])
            ) as leg, patch.object(
                torch.distributed, "is_initialized", return_value=True
            ), patch.object(
                torch.distributed, "get_world_size", return_value=2
            ), patch.object(
                torch.distributed, "get_rank", return_value=0
            ), patch.object(
                torch.distributed, "group", types.SimpleNamespace(WORLD=object())
            ), patch.object(
                torch.distributed, "get_backend", return_value="gloo"
            ), patch.object(
                torch.distributed, "all_reduce", side_effect=fake_all_reduce
            ):
                list(db.fastsafetensors_weights_iterator("cpu", False))
                leg.assert_called_once()
            self.assertEqual(seen_ops, [(torch.distributed.ReduceOp.MAX, 0)])
        finally:
            rdr_c.close_all()

    def test_async_prefetch_pipelining_unaligned_direct_and_numa_bind(self):
        # 1. Async prefetch double-buffering across multiple remote batches in _iter_shard,
        #    early close join safety, and unaligned RDMA->TCP fallback offset handling.
        ts = {
            f"t{i}": torch.arange(i * 1024, (i + 1) * 1024, dtype=torch.float32)
            for i in range(4)
        }
        p_pf = self.wb("prefetch.safetensors", b"")
        safetensors.torch.save_file(ts, p_pf)
        _fk, _ref, plan = tu.make_remote_plan(p_pf, "127.0.0.1", 61234)

        cli = cs.CkptCacheClient(tu.unique_socket("pf"), 2.0, True, auth_token="tok")
        rdr = CachedShardSource(cli)
        seen_slots = []
        closed_sp = []

        class FakeStreamPool:
            is_cuda = False
            has_rdma = True
            device = torch.device("cpu")

            def __init__(self, _dev, _ptrs):
                self.bufs = [torch.empty(65536, dtype=torch.uint8) for _ in range(3)]
                self.mvs = [memoryview(b.numpy()) for b in self.bufs]
                self.evs = [None, None, None]
                self._idx = -1

            def _next(self):
                self._idx = (self._idx + 1) % 3
                return self._idx

            def sync_slot(self, _slot):
                pass

            def slot_mr(self, slot):
                seen_slots.append(slot)
                return self.bufs[slot].data_ptr(), {1: 10 + slot}, self.mvs[slot]

            def slot_mv(self, slot):
                return self.mvs[slot]

            def mark_slot(self, _slot):
                pass

            def copy_from_slot(self, slot, dst, bo, n):
                dst.copy_(self.bufs[slot][bo : bo + n])

            def sync_all(self):
                pass

            def close(self):
                [m.release() for m in self.mvs]
                closed_sp.append(
                    any(t.name == "ckpt_prefetch" for t in threading.enumerate())
                )

        def fake_rdma(c, _pl, rel, ln, acq_mr, on_chunk):
            del c
            _ptr, _lks, mv = acq_mr()
            with open(p_pf, "rb") as rf:
                rf.seek(rel)
                mv[:ln] = rf.read(ln)
            on_chunk(0, 0, ln)
            return True

        class SmallFakeSP(FakeStreamPool):
            def __init__(self, _dev, _ptrs):
                self.bufs = [torch.empty(4096, dtype=torch.uint8) for _ in range(3)]
                self.mvs = [memoryview(b.numpy()) for b in self.bufs]
                self.evs = [None, None, None]
                self._idx = -1

        try:
            with patch.object(
                cli, "cluster_capacity", return_value=(0, 0, 0, 0)
            ), patch.object(cli, "rdma_context_ptrs", return_value=[10]), patch.object(
                cli, "lookup_shard", return_value=plan
            ), patch.object(
                cli, "release_shard_leases", return_value=None
            ), patch.object(
                cli, "read_remote_range_rdma", side_effect=fake_rdma
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader._StreamPool", SmallFakeSP
            ), patch.object(
                cr, "_gpu_numa_node", return_value=1
            ), patch.object(
                cli, "set_preferred_numa"
            ) as numa_m, patch.object(
                torch.distributed, "is_initialized", return_value=True
            ), patch.object(
                torch.distributed, "get_world_size", return_value=4
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader.safe_open",
                side_effect=AssertionError("safe_open must not run on RDMA prefetch"),
            ), self.assertLogs(
                level="INFO"
            ) as pf_logs:
                got = dict(rdr.iter_safetensors([p_pf], "cpu"))
                self.assertEqual(set(got.keys()), set(ts.keys()))
                for k, v in ts.items():
                    self.assertTrue(torch.equal(got[k], v))
                numa_m.assert_called_with(1)
                # Fewer than 4 ranks must NOT narrow to NUMA-local NICs.
                numa_m.reset_mock()
                with patch.object(torch.distributed, "get_world_size", return_value=2):
                    dict(rdr.iter_safetensors([p_pf], "cpu"))
                numa_m.assert_not_called()
                self.assertGreaterEqual(len(set(seen_slots)), 2)
                self.assertTrue(
                    any("rdma=1" in l and "fallback=0" in l for l in pf_logs.output)
                )

                # Early close must join producer before sp.close()
                it = rdr.iter_safetensors([p_pf], "cpu")
                first_k, _ = next(it)
                self.assertIn(first_k, ts)
                it.close()
                self.assertFalse(closed_sp[-1])

            # 2. Unaligned RDMA fails -> TCP fallback aligns to block and copies exact tensor slice.
            def fake_tcp(c, _pl, ta0, tlen, acq, on_chunk):
                del c
                mv = acq()
                with open(p_pf, "rb") as rf:
                    rf.seek(ta0)
                    mv[:tlen] = rf.read(tlen)
                on_chunk(0, 0, tlen)
                return True

            with patch.object(
                cli, "cluster_capacity", return_value=(0, 0, 0, 0)
            ), patch.object(cli, "rdma_context_ptrs", return_value=[10]), patch.object(
                cli, "lookup_shard", return_value=plan
            ), patch.object(
                cli, "release_shard_leases", return_value=None
            ), patch.object(
                cli, "read_remote_range_rdma", return_value=False
            ), patch.object(
                cli, "stream_remote_range", side_effect=fake_tcp
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader._StreamPool", FakeStreamPool
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader.safe_open",
                side_effect=AssertionError("safe_open must not run on TCP fallback"),
            ), self.assertLogs(
                level="INFO"
            ) as tcp_logs:
                got_tcp = dict(rdr.iter_safetensors([p_pf], "cpu"))
                for k, v in ts.items():
                    self.assertTrue(torch.equal(got_tcp[k], v))
                self.assertTrue(
                    any("tcp=1" in l and "fallback=0" in l for l in tcp_logs.output)
                )
        finally:
            rdr.close_all()

        # 3. _read_remote_cpu_direct_rdma works on unaligned offsets when verify_rdma_digests=False.
        p_un = self.wb("unalign_dir.safetensors", b"")
        big_u = torch.arange(1 << 16, dtype=torch.float32)
        safetensors.torch.save_file({"big": big_u}, p_un)
        _fk_u, _ref_u, plan_u = tu.make_remote_plan(p_un, "127.0.0.1", 61234)
        cli_u = cs.CkptCacheClient(
            tu.unique_socket("un_dir"),
            2.0,
            True,
            auth_token="tok",
            verify_rdma_digests=False,
        )
        cli_u._rdma_init = True
        cli_u._rdma_ctxs = [(10, None)]
        rdr_u = CachedShardSource(cli_u)
        reg_ptrs = []

        def fake_reg_u(cp, addr, length, lw=False, rr=False):
            del rr
            reg_ptrs.append((cp, addr, length, lw))
            return 9001, 77, 88, 0

        def fake_rdma_u(c, _pl, rel, ln, acq_mr, on_chunk):
            del c
            _ptr, _lks, mv = acq_mr()
            with open(p_un, "rb") as rf:
                rf.seek(rel)
                mv[:ln] = rf.read(ln)
            on_chunk(0, 0, ln)
            return True

        with patch.object(ckpt_rdma, "close_ctx", return_value=None):
            try:
                with patch.object(cr, "_DIRECT_RDMA_THRESHOLD", 1024), patch.object(
                    cli_u, "lookup_shard", return_value=plan_u
                ), patch.object(
                    cli_u, "release_shard_leases", return_value=None
                ), patch.object(
                    ckpt_rdma, "reg_mr", side_effect=fake_reg_u
                ), patch.object(
                    ckpt_rdma, "dereg_mr", return_value=None
                ), patch.object(
                    cli_u, "read_remote_range_rdma", side_effect=fake_rdma_u
                ):
                    got_u = rdr_u.load_tensor(p_un, "big", None)
                    self.assertTrue(torch.equal(got_u, big_u))
                    self.assertEqual(len(reg_ptrs), 1)
                    self.assertEqual(reg_ptrs[0][1], got_u.data_ptr())
            finally:
                rdr_u.close_all()

        # 4. Unaligned RDMA->TCP fallback keeps block-aligned span <= wcap.
        p_tb = self.wb("tcp_bound.safetensors", b"")
        tb_ts = {
            f"tb{i}": torch.arange(i * 1000, i * 1000 + 1000, dtype=torch.float32)
            for i in range(6)
        }
        safetensors.torch.save_file(tb_ts, p_tb)
        _fk_tb, _ref_tb, plan_tb = tu.make_remote_plan(p_tb, "127.0.0.1", 61234)
        cli_tb = cs.CkptCacheClient(
            tu.unique_socket("tb"),
            2.0,
            True,
            auth_token="tok",
            verify_rdma_digests=False,
        )
        cli_tb._rdma_init = True
        cli_tb._rdma_ctxs = [(10, None)]
        rdr_tb = CachedShardSource(cli_tb)
        tcp_spans = []

        def rec_tcp(c, _pl, ta0, tlen, acq, on_chunk):
            del c
            mv = acq()
            tcp_spans.append((ta0, tlen, len(mv)))
            with open(p_tb, "rb") as rf:
                rf.seek(ta0)
                mv[:tlen] = rf.read(tlen)
            on_chunk(0, 0, tlen)
            return True

        class Wcap8KSP(FakeStreamPool):
            def __init__(self, _dev, _ptrs):
                self.bufs = [torch.empty(8192, dtype=torch.uint8) for _ in range(3)]
                self.mvs = [memoryview(b.numpy()) for b in self.bufs]
                self.evs = [None, None, None]
                self._idx = -1

        with patch.object(ckpt_rdma, "close_ctx", return_value=None):
            try:
                with patch.object(cr, "DIGEST_BLOCK_BYTES", 4096), patch.object(
                    cli_tb, "cluster_capacity", return_value=(0, 0, 0, 0)
                ), patch.object(
                    cli_tb, "rdma_context_ptrs", return_value=[10]
                ), patch.object(
                    cli_tb, "lookup_shard", return_value=plan_tb
                ), patch.object(
                    cli_tb, "release_shard_leases", return_value=None
                ), patch.object(
                    cli_tb, "read_remote_range_rdma", return_value=False
                ), patch.object(
                    cli_tb, "stream_remote_range", side_effect=rec_tcp
                ), patch(
                    "rtp_llm.resident_weights.ckpt_reader._StreamPool", Wcap8KSP
                ), patch(
                    "rtp_llm.resident_weights.ckpt_reader.safe_open",
                    side_effect=AssertionError("safe_open must not run on bounded TCP"),
                ), self.assertLogs(
                    level="INFO"
                ) as tb_logs:
                    got_tb = dict(rdr_tb.iter_safetensors([p_tb], "cpu"))
                    for k, v in tb_ts.items():
                        self.assertTrue(torch.equal(got_tb[k], v))
                    self.assertGreaterEqual(len(tcp_spans), 4)
                    for _ta0, tlen, cap in tcp_spans:
                        self.assertLessEqual(tlen, cap)
                        self.assertLessEqual(tlen, 8192)
                    self.assertTrue(
                        any("tcp=1" in l and "fallback=0" in l for l in tb_logs.output)
                    )
            finally:
                rdr_tb.close_all()

        # 5. _StreamPool normalizes unindexed 'cuda', _produce early failure doesn't truncate, and cooldown increments fb_cd.
        ev_stub = type(
            "EvStub", (), {"synchronize": lambda s: None, "record": lambda s: None}
        )
        orig_empty = torch.empty
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "current_device", return_value=2
        ), patch.object(torch.cuda, "Event", side_effect=ev_stub), patch.object(
            torch,
            "empty",
            side_effect=lambda *a, **kw: orig_empty(
                *a, **{k: v for k, v in kw.items() if k != "pin_memory"}
            ),
        ), patch.object(
            cr, "_CUDA_BOUNCE_BYTES", 4096
        ):
            sp_norm = cr._StreamPool(torch.device("cuda"), ())
            try:
                self.assertEqual(sp_norm.device, torch.device("cuda", 2))
            finally:
                sp_norm.close()

        class CudaFlagFakeSP(SmallFakeSP):
            def __init__(self, _dev, _ptrs):
                super().__init__(_dev, _ptrs)
                self.is_cuda = True
                self.device = torch.device("cuda", 0)

        rdr_e = CachedShardSource(cli)
        try:
            with patch.object(
                cli, "cluster_capacity", return_value=(0, 0, 0, 0)
            ), patch.object(cli, "rdma_context_ptrs", return_value=[10]), patch.object(
                cli, "lookup_shard", return_value=plan
            ), patch.object(
                cli, "release_shard_leases", return_value=None
            ), patch.object(
                torch.cuda, "set_device", side_effect=RuntimeError("set_dev_boom")
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader._StreamPool", CudaFlagFakeSP
            ), self.assertLogs(
                level="INFO"
            ) as err_logs:
                got_e = dict(rdr_e.iter_safetensors([p_pf], "cpu"))
                for k, v in ts.items():
                    self.assertTrue(torch.equal(got_e[k], v))
                self.assertTrue(
                    any("ckpt_cache iter fallback" in l for l in err_logs.output)
                )
        finally:
            rdr_e.close_all()

        def cd_fail(*_a, **_kw):
            cli._set_tls(last_rdma_status="cooldown")
            return False

        rdr_cd = CachedShardSource(cli)
        try:
            with patch.object(
                cli, "cluster_capacity", return_value=(0, 0, 0, 0)
            ), patch.object(cli, "rdma_context_ptrs", return_value=[10]), patch.object(
                cli, "lookup_shard", return_value=plan
            ), patch.object(
                cli, "release_shard_leases", return_value=None
            ), patch.object(
                cli, "read_remote_range_rdma", side_effect=cd_fail
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader._StreamPool", SmallFakeSP
            ), self.assertLogs(
                level="INFO"
            ) as cd_logs:
                got_cd = dict(rdr_cd.iter_safetensors([p_pf], "cpu"))
                for k, v in ts.items():
                    self.assertTrue(torch.equal(got_cd[k], v))
                self.assertTrue(any("fallback=1[cd=1]" in l for l in cd_logs.output))
        finally:
            rdr_cd.close_all()

    def test_remote_rdma_header_mixed_bytes_and_direct_breakdown(self):
        # Remote chunk0 (header + "a") is read over RDMA without touching the
        # NAS path; chunk1 ("b") is local. Bytes must be attributed per source.
        ta = torch.arange(2048, dtype=torch.float32)
        tb = torch.arange(2048, 4096, dtype=torch.float32)
        p_mix = self.wb("mix.safetensors", b"")
        safetensors.torch.save_file({"a": ta, "b": tb}, p_mix)
        with open(p_mix, "rb") as rf:
            raw = rf.read()
        data_base, hdr = cr.parse_safetensors_header(raw)
        nbytes = ta.numel() * ta.element_size()
        (name_a, name_b) = sorted(("a", "b"), key=lambda n: hdr[n]["data_offsets"][0])
        split_off = data_base + hdr[name_b]["data_offsets"][0]
        p_c1 = self.wb("mix_c1.bin", raw[split_off:])
        r, mt, sz = cs.stat_file_identity(p_mix)
        fk = cs.make_file_key(r, mt, sz)
        c1_fd = os.open(p_c1, os.O_RDONLY)
        mix_fd = os.open(p_mix, os.O_RDONLY)
        plan = cs.ShardPlan(
            fk,
            r,
            mt,
            sz,
            [
                cs.ChunkRef(f"{fk}:0", 0, split_off, host="127.0.0.1", port=61234),
                cs.ChunkRef(f"{fk}:1", split_off, sz - split_off, fd=c1_fd),
            ],
        )
        cli = cs.CkptCacheClient(tu.unique_socket("mix"), 2.0, True, auth_token="tok")
        rdr = CachedShardSource(cli)

        class FakeStreamPool:
            is_cuda = False
            has_rdma = True
            device = torch.device("cpu")

            def __init__(self, _dev, _ptrs):
                self.bufs = [torch.empty(65536, dtype=torch.uint8) for _ in range(3)]
                self.mvs = [memoryview(b.numpy()) for b in self.bufs]
                self.evs = [None, None, None]
                self._idx = -1

            def _next(self):
                self._idx = (self._idx + 1) % 3
                return self._idx

            def sync_slot(self, _slot):
                pass

            def slot_mr(self, slot):
                return self.bufs[slot].data_ptr(), {1: 10 + slot}, self.mvs[slot]

            def slot_mv(self, slot):
                return self.mvs[slot]

            def mark_slot(self, _slot):
                pass

            def copy_from_slot(self, slot, dst, bo, n):
                dst.copy_(self.bufs[slot][bo : bo + n])

            def sync_all(self):
                pass

            def close(self):
                [m.release() for m in self.mvs]

        def fake_rdma(c, _pl, rel, ln, acq_mr, on_chunk):
            _ptr, _lks, mv = acq_mr()
            mv[:ln] = os.pread(mix_fd, ln, c.offset + rel)
            on_chunk(0, 0, ln)
            return True

        def guarded_open(path, *a, **kw):
            if path == p_mix:
                raise AssertionError("header must come over RDMA, not NAS open()")
            return open(path, *a, **kw)

        try:
            with patch.object(
                cli, "cluster_capacity", return_value=(0, 0, 0, 0)
            ), patch.object(cli, "rdma_context_ptrs", return_value=[10]), patch.object(
                cli, "lookup_shard", return_value=plan
            ) as lk_m, patch.object(
                cli, "release_shard_leases", return_value=None
            ), patch.object(
                cli, "read_remote_range_rdma", side_effect=fake_rdma
            ), patch(
                "rtp_llm.resident_weights.ckpt_reader._StreamPool", FakeStreamPool
            ), patch.object(
                cr, "open", create=True, side_effect=guarded_open
            ), patch.object(
                ckpt_rdma, "close_ctx", return_value=None
            ):
                sp_ref = [None, "cpu"]
                o = rdr._open_shard(p_mix, sp_ref=sp_ref)
                self.assertIsNotNone(o)
                self.assertIsNotNone(sp_ref[0])
                sm = {}
                res = dict(rdr._iter_shard(o, "cpu", sp_ref[0], None, {}, metrics=sm))
                sp_ref[0].close()
                self.assertTrue(torch.equal(res["a"], ta))
                self.assertTrue(torch.equal(res["b"], tb))
                want = {name_a: "b_rdma", name_b: "b_local"}
                self.assertEqual(sm[want[name_a]], nbytes)
                self.assertEqual(sm[want[name_b]], nbytes)
                self.assertEqual(sm["b_tcp"], 0)

                # Hot re-open short-circuits lookup and header work.
                self.assertIs(rdr._open_shard(p_mix), o)
                self.assertEqual(lk_m.call_count, 1)
                self.assertEqual((rdr._tls.lookup_s, rdr._tls.hdr_s), (0.0, 0.0))

                # Local tensor via load_tensor: bytes counted under local.
                got = rdr.load_tensor(p_mix, name_b, None)
                self.assertTrue(torch.equal(got, tb if name_b == "b" else ta))
                self.assertEqual(rdr._direct_stats["b_local"], nbytes)
                self.assertEqual(rdr._direct_stats["b_rdma"], 0)
                with self.assertLogs(level="INFO") as lg:
                    rdr.close_all()
                summary = [l for l in lg.output if "ckpt_cache direct summary" in l]
                self.assertEqual(len(summary), 1)
                for tok in ("(local=", "lookup=", "hdr="):
                    self.assertIn(tok, summary[0])
        finally:
            os.close(mix_fd)


if __name__ == "__main__":
    unittest.main()
