"""Shared helpers for Host-RAM ckpt cache tests (stdlib at import time)."""

import hashlib, os, secrets, shutil, tempfile, time, unittest
from rtp_llm.resident_weights import ckpt_store as cs

unique_socket = lambda p: f"ckpt_ut_{p}_{os.getpid()}_{secrets.token_hex(4)}"
peer_dict = lambda h, p, pid="": cs.make_peer(pid or f"{h}:{p}", h, p, 100, 0, 100)
sum_pool_stats = lambda ns, ks: {k: sum(n.pool.stats()[k] for n in ns) for k in ks}


def make_daemon(sock, **kw):
    kw.setdefault("advertise_host", "127.0.0.1")
    kw.setdefault("max_cache_bytes", 4 << 20)
    kw.setdefault("heartbeat_interval_s", 0.15)
    return cs.CkptCacheDaemon(sock, "127.0.0.1", kw.pop("listen_port", 0), **kw)


def wait_ring_size(d, want, tmo=3.0):
    dl = time.monotonic() + tmo
    while time.monotonic() < dl and len(d._active_ring(True)) != want:
        time.sleep(0.05)


def make_remote_plan(path, host, port):
    r, mt, sz = cs.stat_file_identity(path)
    fk = cs.make_file_key(r, mt, sz)
    ref = cs.ChunkRef(f"{fk}:0", 0, sz, host=host, port=port)
    return fk, ref, cs.ShardPlan(fk, r, mt, sz, [ref])


def stop_daemons(ds):
    for d in ds:
        try:
            d.stop()
        except Exception:
            pass
    ds.clear()


class CkptTestBase(unittest.TestCase):
    def setUp(self):
        self.tmpdir, self.daemons = tempfile.mkdtemp(prefix="ckpt_ut_"), []

    def tearDown(self):
        stop_daemons(self.daemons)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def wb(self, name, data):
        p = os.path.join(self.tmpdir, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def c4(self, **opts):
        tok = opts.pop("auth_token", "") or secrets.token_hex(16)
        roots = tuple(opts.pop("allowed_roots", ())) or (self.tmpdir, "/mnt/nas1")
        pfx = opts.pop("prefix", "n")
        opts.setdefault("peer_dead_timeout_s", 0.8)
        socks = [unique_socket(f"{pfx}{i}") for i in range(4)]
        nodes = [
            make_daemon(s, auth_token=tok, allowed_roots=roots, **opts) for s in socks
        ]
        [d.start() or self.daemons.append(d) for d in nodes]
        ps = [("127.0.0.1", n.bound_port) for n in nodes]
        for d in nodes:
            d._static_peers = list(ps)
            d._probe_peers_once()
        wait_ring_size(nodes[0], 4, 3.0)
        return socks, nodes


def tensor_sig(t):
    import torch

    u = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return tuple(t.shape), t.dtype, hashlib.blake2b(u, digest_size=16).hexdigest()


def build_torch_sample_shards(d, eshape):
    import json, safetensors.torch as st, torch as th

    os.makedirs(d, exist_ok=True)
    bf, i64 = th.bfloat16, th.int64
    ts = {
        "embed": th.randn(*eshape, dtype=bf),
        "w_f32": th.randn(4, 6),
        "w_i64": th.arange(12, dtype=i64).reshape(3, 4),
        "w_bool": th.tensor([[True, False], [False, True]]),
        "w_empty": th.empty((0, 4), dtype=bf),
        "layers.0.moe.w": th.arange(4096, dtype=bf).reshape(4, 32, 32),
    }
    if "float8_e4m3fn" in vars(th):
        ts["w_fp8"] = th.randn(32, 32).to(th.float8_e4m3fn)
    ks = list(ts)
    s0, s1 = {k: ts[k] for k in ks[:3]}, {k: ts[k] for k in ks[3:]}
    p0, p1 = os.path.join(d, "p0.safetensors"), os.path.join(d, "p1.safetensors")
    st.save_file(s0, p0)
    st.save_file(s1, p1)
    wm = {**{k: "p0.safetensors" for k in s0}, **{k: "p1.safetensors" for k in s1}}
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    return ts, [p0, p1]
