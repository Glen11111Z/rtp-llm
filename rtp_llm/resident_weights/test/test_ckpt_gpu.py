"""Real-hardware RDMA multi-NIC & CUDA streaming, deferred MR, TCP & speed."""

import ctypes, gc, mmap, os, secrets, threading, time, unittest
import torch
from rtp_llm.resident_weights import ckpt_rdma, ckpt_store as cs, store
from rtp_llm.resident_weights.ckpt_reader import CachedShardSource, create_shard_reader
from rtp_llm.resident_weights.test import _ckpt_test_util as tu
from rtp_llm.utils import ckpt_file_info as cfi, database as db_mod
from rtp_llm.utils.database import CkptDatabase

_QWEN25_PATH = "/mnt/nas1/hf/Qwen2.5-0.5B-Instruct"


class CkptCacheGpuTest(tu.CkptTestBase):
    def setUp(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU is required")
        super().setUp()
        cfi._FILE_META_CACHE.clear()
        db_mod._INDEX_CACHE.clear()
        torch.cuda.empty_cache()

    def tearDown(self):
        super().tearDown()
        gc.collect()
        torch.cuda.empty_cache()

    def _vram_ok(self, alloc0):
        gc.collect()
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_allocated(), alloc0)

    def test_1_rdma_multinic_cuda_streaming_and_chaos(self):
        self.assertTrue(ckpt_rdma.is_library_loaded(), "_ckpt_rdma.so failed")
        ctxs = ckpt_rdma.open_ctxs()
        self.assertGreaterEqual(len(ctxs), 1)
        ht, ha = store._host_memory()
        devs, mtu = [i.device_name for _, i in ctxs], ctxs[0][1].active_mtu
        print(f"[ckpt_rdma] devs={devs} mtu={mtu} mem={ht>>30}/{ha>>30}G", flush=True)
        [ckpt_rdma.close_ctx(p) for p, _ in ctxs]
        cdir = os.path.join(self.tmpdir, "syn")
        ts, files = tu.build_torch_sample_shards(cdir, (4096, 5120))
        moe = ts["layers.0.moe.w"]
        dense = {k: tu.tensor_sig(v) for k, v in ts.items() if k != "layers.0.moe.w"}
        opts = dict(
            transport="rdma",
            high_watermark=0.98,
            low_watermark=0.85,
            max_cache_bytes=128 << 20,
            prefix="hr",
        )
        socks, nodes = self.c4(**opts)
        [self.assertGreater(n._rdma_ctx_ptr, 0) for n in nodes]
        alloc0, errs, res, bar = (
            torch.cuda.memory_allocated(),
            [],
            {},
            threading.Barrier(3),
        )
        stk = {"layers.0.moe.w": "layers.0.exp.{expert_id}.w"}

        def run_rank(key, sock, exps, want_all=False):
            rdr = CachedShardSource(cs.CkptCacheClient(sock, 15.0, allow_rdma=True))
            filt = (
                None
                if want_all
                else ({*dense} | {f"layers.0.exp.{e}.w" for e in exps}).__contains__
            )
            try:
                bar.wait(10.0)
                res[key] = {
                    k: tu.tensor_sig(t)
                    for k, t in rdr.iter_safetensors(files, "cuda:0", filt, stk)
                }
                torch.cuda.synchronize()
            except BaseException as exc:
                errs.append(exc)
            finally:
                rdr.close_all()

        args = (
            (0, socks[0], (0, 1)),
            (1, socks[1], (2, 3)),
            (99, tu.unique_socket("d"), (), True),
        )
        ths = [threading.Thread(target=run_rank, args=a, daemon=True) for a in args]
        [t.start() for t in ths]
        for t in ths:
            t.join(60.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errs, [])
        for r, exps in ((0, (0, 1)), (1, (2, 3))):
            self.assertEqual(
                set(res[r]), {*dense, *(f"layers.0.exp.{e}.w" for e in exps)}
            )
            [
                self.assertEqual(res[r][f"layers.0.exp.{e}.w"], tu.tensor_sig(moe[e]))
                for e in exps
            ]
        [self.assertEqual((res[0][k], res[99][k]), (s, s)) for k, s in dense.items()]
        st = tu.sum_pool_stats(nodes, ("rdma_hits", "rdma_bytes", "remote_hits"))
        self.assertTrue(
            st["rdma_hits"] > 0 and st["rdma_bytes"] > 0 and st["remote_hits"] == 0
        )
        self._vram_ok(alloc0)
        db_sr = create_shard_reader(socket_name=socks[0], timeout_s=10.0)
        nodes[2].stop()
        time.sleep(0.2)
        db = CkptDatabase(cdir, shard_reader=db_sr)
        try:
            sig = tu.tensor_sig(
                dict(db.fastsafetensors_weights_iterator("cuda:0", False))["embed"]
            )
            self.assertEqual(sig, dense["embed"])
        finally:
            db.close()
            db_sr.close_all()
        self._vram_ok(alloc0)

    def test_2_rdma_deferred_mr_eviction(self):
        d0, d1 = os.urandom(2 << 20), os.urandom(2 << 20)
        p0, p1 = self.wb("c0.safetensors", d0), self.wb("c1.safetensors", d1)
        tok = secrets.token_hex(16)
        srv = tu.make_daemon(
            tu.unique_socket("ev"),
            auth_token=tok,
            allowed_roots=(self.tmpdir,),
            transport="rdma",
            max_cache_bytes=2 << 20,
            high_watermark=0.98,
        )
        srv.start()
        self.daemons.append(srv)
        cli = cs.CkptCacheClient(
            tu.unique_socket("u"), 10.0, allow_rdma=True, auth_token=tok
        )
        buf = mmap.mmap(-1, 2 << 20)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        mr_ptr, lk, _rk, _e = ckpt_rdma.reg_mr(
            cli.rdma_context_ptr(), addr, len(d0), lw=True
        )
        self.assertGreater(mr_ptr, 0)
        try:
            _fk, ref0, pl0 = tu.make_remote_plan(p0, "127.0.0.1", srv.bound_port)
            o0, o1 = bytearray(), bytearray()
            acq = lambda: (addr, lk, memoryview(buf))
            self.assertTrue(
                cli.read_remote_range_rdma(
                    ref0,
                    pl0,
                    0,
                    1 << 20,
                    acq,
                    lambda b, _d, n: o0.extend(buf[b : b + n]),
                )
            )
            st1 = os.stat(p1)
            self.assertTrue(
                srv.pool.fill_from_file(
                    "k1", p1, st1.st_mtime_ns, st1.st_size, 0, len(d1)
                )
            )
            self.assertEqual(len(srv.pool._deferred_mrs), 1)
            self.assertTrue(
                cli.read_remote_range_rdma(
                    ref0,
                    pl0,
                    1 << 20,
                    1 << 20,
                    acq,
                    lambda b, _d, n: o1.extend(buf[b : b + n]),
                )
            )
            self.assertEqual((bytes(o0), bytes(o1)), (d0[: 1 << 20], d0[1 << 20 :]))
            cli.release_shard_leases(pl0)
            pl0.close()
            self.assertEqual(len(srv.pool._deferred_mrs), 0)
        finally:
            ckpt_rdma.dereg_mr(mr_ptr)
            buf.close()
            cli.close()

    def test_3_real_qwen25_nas_vs_tcp_vs_rdma_parity_and_speed(self):
        if not os.path.isdir(_QWEN25_PATH):
            self.skipTest(f"{_QWEN25_PATH} not mounted")

        def run_load(sr):
            cfi._FILE_META_CACHE.clear()
            db_mod._INDEX_CACHE.clear()
            t0, db = time.perf_counter(), CkptDatabase(_QWEN25_PATH, shard_reader=sr)
            try:
                sigs = {
                    k: tu.tensor_sig(t)
                    for k, t in db.fastsafetensors_weights_iterator("cuda:0", False)
                }
            finally:
                db.close()
            torch.cuda.synchronize()
            self._vram_ok(0)
            return (time.perf_counter() - t0) * 1000.0, sigs

        nas_ms, base = run_load(create_shard_reader(socket_name=""))
        res = {}
        for mode in ("tcp", "rdma"):
            opts = dict(
                transport=mode,
                high_watermark=0.98,
                low_watermark=0.85,
                max_cache_bytes=1 << 30,
                prefix=f"q{mode}",
            )
            socks, nodes = self.c4(**opts)
            mf = os.path.join(_QWEN25_PATH, "model.safetensors")
            ident = cs.stat_file_identity(mf)
            owner_pids = set()
            if ident is not None:
                fkey = cs.make_file_key(*ident)
                for _i, _o, _l, _ck, _h, own in nodes[0]._route_layout(
                    fkey, ident[2], nodes[0]._active_ring(True)
                ):
                    if own is not None:
                        owner_pids.add(own["peer_id"])
            non_owners = [
                s for s, n in zip(socks, nodes) if n.peer_id not in owner_pids
            ]
            use_sock = non_owners[0] if non_owners else socks[0]
            sr = create_shard_reader(socket_name=use_sock, timeout_s=15.0)
            try:
                cms, csig = run_load(sr)
                wms, wsig = run_load(sr)
            finally:
                sr.close_all()
            self.assertEqual((csig, wsig), (base, base))
            res[mode] = (
                cms,
                wms,
                tu.sum_pool_stats(nodes, ("remote_hits", "rdma_hits", "rdma_bytes")),
            )
            tu.stop_daemons(self.daemons)
        self.assertTrue(
            res["tcp"][2]["remote_hits"] > 0
            and res["tcp"][2]["rdma_hits"] == 0
            and res["rdma"][2]["rdma_hits"] > 0,
            f"unexpected stats: tcp={res['tcp'][2]} rdma={res['rdma'][2]}",
        )
        print(
            f"[ckpt_bench] nas={nas_ms:.1f}ms tcp={res['tcp'][:2]} rdma={res['rdma'][:2]}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
