"""FUNCTIONAL UT: ERNIE-5.5 prefill MegaMoE production-kernel parity on SM103."""

from __future__ import annotations

import gc
import json
import math
import time
import traceback
import unittest

import deep_gemm
import torch as T
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.distributed import collective_torch as ct
from rtp_llm.models_py.kernels.cuda import quant_layouts as ql
from rtp_llm.models_py.modules.ernie55.fused_moe import rebalance as rb_mod
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import (
    mega_moe as mm,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import (
    chunked_layer as cl,
)
from rtp_llm.models_py.triton_kernels.moe import mega_moe_input_pack as pack_mod
from rtp_llm.ops import NcclCommConfig, ParallelismConfig
from rtp_llm.test.community.ernie55 import synth_fixtures as sf

_LAT, _INT, _NE, _TOPK, _EP = 2048, 2048, 512, 10, 4
_LOC_E, _BETA, _LBETA = _NE // _EP, 4.0, 25.0
_COS_MIN, _MEAN_MAX, _MAX_MAX = 0.995, 5.0e-3, 6.0e-2
_BF, _I32 = T.bfloat16, T.int32
_MXFP4_CASES = [
    ("asym_65536", [65536, 0, 0, 0], "uniform", (16384, 65536)),
    ("asym_65536", [65536, 0, 0, 0], "skewed", (16384, 65536)),
    ("bal_16384x4", [16384] * 4, "uniform", (16384,)),
    ("bal_16384x4", [16384] * 4, "skewed", (16384,)),
    ("bal_128x4", [128] * 4, "uniform", (16384,)),
    ("asym_512_0_0_0", [512, 0, 0, 0], "uniform", (16384,)),
    ("irreg_257_13_0_111", [257, 13, 0, 111], "uniform", (16384,)),
]
_FP8_CASES = [
    ("fp8_bal_16384x4_uni", [16384] * 4, "uniform", (False, True)),
    ("fp8_bal_16384x4_skew", [16384] * 4, "skewed", (True,)),
    ("fp8_asym_65536_skew", [65536, 0, 0, 0], "skewed", (True,)),
    ("fp8_irreg_257_13_0_111", [257, 13, 0, 111], "uniform", (False, True)),
    ("fp8_asym_512_0_0_0", [512, 0, 0, 0], "uniform", (True,)),
    ("fp8_empty_0x4", [0, 0, 0, 0], "uniform", (False, True)),
]


def _build_local_weights(rank, dev, mode):
    sd = (2026 if mode == "mxfp4" else 3031) + rank * 97
    g = T.Generator("cpu").manual_seed(sd)
    s1, s2 = 1.0 / math.sqrt(_LAT), 1.0 / math.sqrt(_INT)
    r = lambda a, b, s: (T.randn((_LOC_E, a, b), generator=g) * s).to(dev, _BF)
    w1, w3, w2 = r(_INT, _LAT, s1), r(_INT, _LAT, s1), r(_LAT, _INT, s2)
    q4 = lambda w: ql.quantize_moe_weight_to_fp4_ue8m0(w, block_size=ql.FP4_BLOCK)
    qf = q4 if mode == "mxfp4" else (lambda w: sf.quant_fp8(w, dev))
    (w1q, w1s), (w3q, w3s), (w2q, w2s) = qf(w1), qf(w3), qf(w2)
    w13q, w13s = T.cat([w1q, w3q], 1).contiguous(), T.cat([w1s, w3s], 1).contiguous()
    if mode == "mxfp4":
        p_ = ql.prepare_fp4_weight_scale_for_deepgemm
        p13, p2 = p_(w13s, 2 * _INT, _LAT, _LOC_E), p_(w2s, _LAT, _INT, _LOC_E)
        return w13q, p13, w2q, p2, w13s, w2s
    return w1q, w1s, w3q, w3s, w2q, w2s, w13q, w13s


def _make_routing(n, mode, seed, dev):
    if n == 0:
        z0 = T.empty((0, _LAT), device=dev, dtype=_BF)
        i0 = T.empty((0, _TOPK), device=dev, dtype=_I32)
        return z0, i0, T.empty((0, _TOPK), device=dev)
    g = T.Generator("cpu").manual_seed(seed)
    z = (T.randn((n, _LAT), generator=g) * 0.5).to(dev, _BF)
    lg = T.randn((n, _NE), generator=g)
    if mode == "skewed":
        b = T.zeros(_NE)
        hot = [3, 11, 27, 45, 71, 102, 260, 275, 290, 310, 140, 410]
        b[T.tensor(hot)] = 3.2 - 0.12 * T.arange(len(hot))
        lg += b.unsqueeze(0)
    assert mode in ("uniform", "skewed"), f"Unknown routing mode: {mode}"
    v, ti = T.topk(lg.to(dev), _TOPK, dim=-1, sorted=False)
    return z, ti.to(_I32).contiguous(), T.softmax(v, -1).contiguous()


def _ag(t, cts, fill, grp):
    pad = T.full((max(max(cts), 1), *t.shape[1:]), fill, device=t.device, dtype=t.dtype)
    pad[: t.shape[0]].copy_(t)
    gs = [T.empty_like(pad) for _ in range(len(cts))]
    dist.all_gather(gs, pad, group=grp)
    return T.cat([gs[r][: cts[r]] for r in range(len(cts))], 0)


def _fp32_oracle(z, ti, pr, wo, rank, cts, grp, mode):
    w13q, w13s, w2q, w2s = wo
    xc = _ag(z, cts, 0, grp)
    if mode == "mxfp4":
        xa, dq = xc.float(), ql.dequantize_fp4_weight
    else:
        t, d = xc.shape
        v = xc.float().view(t, d // 128, 128)
        s = T.exp2(T.ceil(T.log2(v.abs().amax(-1).clamp_min(1e-10) / 448.0)))
        q = (v / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(T.float8_e4m3fn)
        xa = (q.float() * s.unsqueeze(-1)).view(t, d)
        rep = lambda sf_: sf_.repeat_interleave(128, -2).repeat_interleave(128, -1)
        dq = lambda x, sf_: x.float() * rep(sf_)
    ia, pa = _ag(ti, cts, -1, grp), _ag(pr, cts, 0.0, grp)
    out, es = T.zeros((sum(cts), _LAT), device=z.device), rank * _LOC_E
    for le in range(_LOC_E):
        tp, sp = T.where(ia == (es + le))
        if tp.numel():
            w13f, w2f = dq(w13q[le], w13s[le]), dq(w2q[le], w2s[le])
            gu = xa[tp] @ w13f.t()
            g_, u_ = gu[..., :_INT], gu[..., _INT:]
            a = T.sigmoid(g_) * _BETA * T.tanh(g_ / _BETA)
            act = a * (_LBETA * T.tanh(u_ / _LBETA)) * pa[tp, sp].unsqueeze(-1)
            out.index_add_(0, tp, act @ w2f.t())
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=grp)
    s = sum(cts[:rank])
    return out[s : s + cts[rank]].to(_BF)


def _run_v1(z, pr, ti, l1, l2, sb, ys, fm, rb):
    def _mega(t):
        yc = ys[:t]
        kw = {"recipe": (1, 1, ql.FP4_BLOCK), "activation": "situ", "fast_math": fm}
        kw.update({"activation_beta": _BETA, "activation_linear_beta": _LBETA})
        kw.update({"l1_weights": l1, "l2_weights": l2, "sym_buffer": sb})
        deep_gemm.fp8_fp4_mega_moe(y=yc, **kw)
        return yc

    cts = rb.gather_counts(int(z.shape[0]))
    if rb_mod.needs_ep_input_rebalance(cts):
        kw = {"sym_buf": sb, "call_mega": _mega, "counts": cts}
        return rb.redistribute_forward(z, pr, ti, **kw)

    def _chunk(s, e, _o):
        t = e - s
        if t > 0:
            a = (z[s:e], pr[s:e], ti[s:e], sb.x[:t], sb.x_sf[:t], sb.topk_idx[:t])
            kw = {"allow_int32_indices": True}
            pack_mod.fused_pack_mega_moe_inputs_optimized(*a, sb.topk_weights[:t], **kw)
        return _mega(t)

    return cl.run_moe_chunks(z, int(sb.num_max_tokens_per_rank), _chunk)


def _check_case(ctx, cts, rm, fms, seed, wo, rc, tfn, pfx):
    rank, dev, grp, mode, fails = ctx
    z, ti, pr = _make_routing(cts[rank], rm, seed + rank, dev)
    if sum(cts) == 0:
        assert all(rc(z, pr, ti, fm).shape == (0, _LAT) for fm in fms)
        return
    ref = _ag(_fp32_oracle(z, ti, pr, wo, rank, cts, grp, mode), cts, 0, grp)
    for fm in fms:
        got = _ag(rc(z, pr, ti, fm), cts, 0, grp)
        if rank == 0:
            df = (got.float() - ref.float()).abs()
            c, mn, mx = sf.cosine_sim(got, ref), df.mean().item(), df.max().item()
            tg = tfn(fm)
            print(f"[{pfx} {tg}] cos={c:.6f} mean={mn:.4e} max={mx:.4e}", flush=True)
            if c < _COS_MIN or mn > _MEAN_MAX or mx > _MAX_MAX:
                fails.append(f"{tg} cos={c:.6f} mean={mn:.4e} max={mx:.4e}")
        del got
    del z, ti, pr, ref
    gc.collect(), T.cuda.empty_cache()


def _parity_worker_main(rank, port, queue, mode):
    try:
        dev = T.device("cuda", rank)
        T.cuda.set_device(dev)
        pc = ParallelismConfig()
        pc.dp_size = pc.ep_size = pc.world_size = pc.local_world_size = _EP
        pc.dp_rank = pc.ep_rank = pc.world_rank = pc.local_rank = rank
        pc.tp_size, pc.ffn_tp_size, pc.tp_rank, pc.ffn_tp_rank = 1, 1, 0, 0
        nc = NcclCommConfig("127.0.0.1", port + 1, port + 2, port + 3)
        kw = {"nccl_comm_config": nc, "nccl_init_port": port, "backend": "nccl"}
        ct.init_distributed_environment(pc, **kw, timeout=180)
        grp, fails = dist.group.WORLD, []
        ctx = (rank, dev, grp, mode, fails)
        if mode == "mxfp4":
            w13q, p13, w2q, p2, w13s, w2s = _build_local_weights(rank, dev, "mxfp4")
            tw = deep_gemm.transform_weights_for_mega_moe
            l1, l2 = tw((w13q, p13), (w2q, p2), activation="situ")
            rkw = {"latent_dim": _LAT, "topk": _TOPK, "num_experts": _NE}
            rb = rb_mod.MegaMoePrefillRebalancer(rank, _EP, grp, dev, **rkw)
            wo = (w13q, w13s, w2q, w2s)
            skw = {"num_shared_experts": 0, "mma_type": "fp8xfp4", "activation": "situ"}
            gsb = deep_gemm.get_symm_buffer_for_mega_moe
            for cap in (16384, 65536):
                sb = gsb(grp, _NE, cap, _TOPK, _LAT, _INT, **skw)
                al = int(sb.num_max_tokens_per_rank)
                ys = T.empty((al, _LAT), device=dev, dtype=_BF)
                _, ptmp = mm._activate_mega_moe_rank_nvcc_tmpdir(rank)
                try:
                    rc = lambda z, p, i, f: _run_v1(z, p, i, l1, l2, sb, ys, f, rb)
                    for sn, cts, rm, caps in _MXFP4_CASES:
                        if cap in caps:
                            tf = lambda f, s=sn, r=rm, c=al: f"{s} {r} c{c} f{int(f)}"
                            ca = (ctx, cts, rm, (False, True), 7000, wo, rc, tf, "P")
                            _check_case(*ca)
                    dist.barrier(group=grp)
                finally:
                    mm._restore_tmpdir(ptmp), sb.destroy()
                    del sb, ys
                    gc.collect(), T.cuda.empty_cache()
        else:
            from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
            from rtp_llm.models_py.modules.ernie55.fused_moe import latent_moe_fp8 as lm
            from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe import (
                fp8_buffer,
            )
            from rtp_llm.utils.model_weight import W

            if T.cuda.get_device_capability(dev)[0] != 10:
                dist.barrier(device_ids=[rank])
                ct.destroy_distributed_environment()
                return
            ws_ = _build_local_weights(rank, dev, "fp8")
            w13q, w13s, w2q, w2s = ws_[6], ws_[7], ws_[4], ws_[5]
            a1 = '{"dim":4096,"moe_latent_size":2048,"moe_inter_dim":2048,"n_routed_experts":512,'
            a2 = '"n_activated_experts":10,"n_shared_experts":0,"norm_topk_prob":true,'
            a3 = '"activation_situ_beta":4.0,"activation_situ_linear_beta":25.0,"ep_size":4}'
            args = Ernie55Args(**json.loads(a1 + a2 + a3), ep_rank=rank)
            ze = lambda sh, dt=T.float32: T.zeros(sh, device=dev, dtype=dt)
            on = lambda sh, dt=T.float32: T.ones(sh, device=dev, dtype=dt)
            f8, wv = T.float8_e4m3fn, {**vars(W), **vars(ErnieW)}
            lw = {wv["ernie_router_w"]: ze((_NE, 4096), _BF)}
            lw[wv["ernie_router_w1"]] = lw[wv["ernie_router_w"]]
            lw[wv["ernie_router_bias"]] = lw[wv["ernie_router_rho"]] = ze(_NE)
            lw[wv["ernie_moe_fc1_latent_w"]] = ze((_LAT, 4096), f8)
            lw[wv["ernie_moe_fc1_latent_s"]] = on((_LAT // 128, 32))
            lw[wv["ernie_moe_fc2_latent_w"]] = ze((4096, _LAT), f8)
            lw[wv["ernie_moe_fc2_latent_s"]] = on((32, _LAT // 128))
            lw[wv["ernie_moe_latent_norm"]] = on(_LAT, _BF)
            for k, v in zip("w1_w w1_s w3_w w3_s w2_w w2_s".split(), ws_[:6]):
                lw[wv["ernie_routed_" + k]] = v
            mk = {"ep_size": _EP, "ep_rank": rank, "ep_group": grp}
            mk.update({"consume_weights": True, "use_mega_moe": True})
            mk["mega_moe_max_tokens_per_rank"] = 8192
            mk["mega_moe_prefill_rebalance"] = True
            moe = lm.ErnieFusedLatentMoe(args, lw, **mk)
            assert moe._mega_moe_enabled and moe._mega_moe_is_fp8
            _, ptmp = mm._activate_mega_moe_rank_nvcc_tmpdir(rank)
            try:

                def _cand(z, p, i, fm):
                    moe.mega_moe_fast_math = fm
                    return moe._forward_routed_mega_moe(z, p, i, is_decode=False)

                wo = (w13q, w13s, w2q, w2s)
                for sn, cts, rm, fms in _FP8_CASES:
                    tf = lambda f, s=sn: f"{s} fm={int(f)}"
                    _check_case(ctx, cts, rm, fms, 8000, wo, _cand, tf, "FP8")
            finally:
                mm._restore_tmpdir(ptmp)
                [b.destroy() for b in list(fp8_buffer._MEGA_FP8_BUF_CACHE.values())]
                fp8_buffer._MEGA_FP8_BUF_CACHE.clear()
                del moe
                gc.collect(), T.cuda.empty_cache()
        if fails:
            raise AssertionError(f"{mode} MegaMoE parity failures: " + "; ".join(fails))
        dist.barrier(device_ids=[rank])
        ct.destroy_distributed_environment()
    except Exception:
        queue.put(("error", rank, traceback.format_exc()))
        raise


def _deq_ue8m0(q, sp, m, n):
    su = sp.t().contiguous().view(T.uint8).reshape(n // 512, m, 4)
    sc = su.permute(1, 0, 2).contiguous().reshape(m, n // 128).to(_I32) << 23
    return q.float().view(m, n // 128, 128) * sc.view(T.float32).unsqueeze(-1)


def _make_topk_scores(mode, nq, nk, dev, g):
    f32b = lambda b: T.tensor(b, dtype=T.int64, device=dev).to(_I32).view(T.float32)
    rn = lambda dt=T.float32: T.randn((nq, nk), dtype=dt, device=dev, generator=g)
    if mode in ("all_zero", "bf16", "relu_sparse_1k", "small_pos_ties"):
        if mode == "all_zero":
            return T.zeros((nq, nk), device=dev)
        if mode == "bf16":
            return rn(_BF).float()
        return T.relu(rn() - 2.1) if mode == "relu_sparse_1k" else T.relu(rn()) * 0.05
    if mode == "signed_neg_zero_mix":
        sc, nz = T.full((nq, nk), -1.0, device=dev), f32b(0x80000000)
        for r in range(nq):
            pm = T.randperm(nk, device=dev, generator=g)
            n0 = 2200 if r % 2 == 0 else 900
            sc[r, pm[:400]] = T.rand(400, device=dev, generator=g) + 0.1
            sc[r, pm[400 : 400 + n0]], sc[r, pm[400 + n0 : 2900 + n0]] = 0.0, nz
        return sc
    if mode == "tiny_subnormal_pos_3k":
        sc = T.zeros((nq, nk), device=dev)
        bt = T.arange(1, 3001, dtype=_I32, device=dev).view(T.float32)
        for r in range(nq):
            sc[r, T.randperm(nk, device=dev, generator=g)[:3000]] = bt
        return sc
    if mode == "nan_inf_mix":
        sc = T.relu(rn() - 2.3)
        sc[:, 7], sc[:, 19] = float("inf"), float("-inf")
        sc[:, 101], sc[:, 203] = f32b(0x7FC00001), f32b(0xFFC00001)
        return sc
    return rn()


class Ernie55MegaMoePrefillParityTest(unittest.TestCase):
    def _run_ep4_worker(self, mode):
        if not T.cuda.is_available() or T.cuda.device_count() < _EP:
            self.skipTest(f"Requires >= {_EP} GPUs for EP4 {mode} parity test")
        if mode == "fp8" and T.cuda.get_device_capability(0)[0] != 10:
            self.skipTest("Requires SM100/SM103 for fp8_fp8_mega_moe")
        port, q = sf.find_free_port(), mp.get_context("spawn").Queue()
        sc = mp.spawn(_parity_worker_main, args=(port, q, mode), nprocs=_EP, join=False)
        dl = time.monotonic() + 1600.0
        try:
            while not sc.join(timeout=1.0):
                if time.monotonic() >= dl:
                    raise TimeoutError(f"Timed out in 4-GPU ERNIE-5.5 {mode} parity")
        finally:
            [p.terminate() for p in sc.processes if p.is_alive()]
        if not q.empty():
            _, r, tb = q.get_nowait()
            self.fail(f"Worker rank {r} failed:\n{tb}")

    def test_01_decode_topk_and_situ_parity(self):
        if not T.cuda.is_available():
            self.skipTest("CUDA required")
        from rtp_llm.models_py.modules.ernie55.fused_moe import situ_quant_triton as sqt
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_scoring

        dev = T.device("cuda:0")
        T.cuda.set_device(dev)
        g, topk, nk = T.Generator(device=dev).manual_seed(2026), 2048, 65536
        ws = T.empty((32 * 1024 * 1024,), dtype=T.uint8, device=dev)

        def run_tk(sc, ls):
            o = T.empty((sc.shape[0], topk), dtype=_I32, device=dev)
            fn = d_indexer_scoring._run_sm10x_zero_offset_topk
            fn(sc, ls, o, topk, nk, topk_workspace=ws), T.cuda.synchronize(dev)
            return o

        m1 = "randn bf16 relu_sparse_1k small_pos_ties all_zero varlen_small".split()
        for nq in (8, 64):
            for md in m1:
                sc = _make_topk_scores(md, nq, nk, dev, g)
                ls = T.full((nq,), nk, dtype=_I32, device=dev)
                if md == "varlen_small":
                    ls[0], ls[1] = 1024, 2048
                o0, zo = run_tk(sc, ls), T.zeros(nq, dtype=_I32, device=dev)
                kw = {"ks_is_zero": True, "topk_workspace": ws}
                o1 = d_indexer_scoring._select_remote_topk(sc, zo, ls, ls, topk, **kw)
                T.cuda.synchronize(dev)
                for fn, ct_ in (("run_sm10x", o0), ("select_remote", o1)):
                    for r in range(nq):
                        vl, gt = int(ls[r].item()), ct_[r]
                        if vl <= topk:
                            assert gt[:vl].tolist() == list(range(vl))
                            assert (gt[vl:] == -1).all().item()
                        else:
                            assert int(T.unique(gt).numel()) == topk, f"{fn} dup {md}"
                            gv = T.sort(sc[r, :vl].index_select(0, gt.long()))[0]
                            rv = T.sort(T.topk(sc[r, :vl], topk).values)[0]
                            assert T.equal(gv, rv), f"{fn} mismatch {md}"
        kw = {"beta": 4.0, "beta_lin": 25.0, "scale_ue8m0": True}
        for m, n in (
            (56, 512),
            (56, 2048),
            (64, 512),
            (64, 2048),
            (512, 512),
            (512, 2048),
        ):
            gx = T.randn((m, 2 * n), dtype=_BF, device=dev, generator=g)
            pr = T.rand(m, device=dev, generator=g)
            oq, os_ = sqt.fused_situ_glu_prob_fp8_quant_contiguous(gx, pr, **kw)
            gf, uf = gx[:, :n].float(), gx[:, n:].float()
            a = 4.0 * T.tanh(gf / 4.0) * T.sigmoid(gf)
            ref = a * (25.0 * T.tanh(uf / 25.0)) * pr[:, None]
            assert sf.cosine_sim(_deq_ue8m0(oq, os_, m, n), ref) > 0.999
        rq = sqt.fused_rmsnorm_fp8_quant_1x128
        for m, d in ((56, 2048), (56, 4096), (64, 2048), (64, 4096)):
            xr = T.randn((m, d), dtype=_BF, device=dev, generator=g)
            wr = T.randn(d, dtype=_BF, device=dev, generator=g)
            oq, os_ = rq(xr, wr, norm_eps=1e-6, scale_ue8m0=True)
            xf = xr.float()
            inv = T.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            rn = (xf * inv * wr.float()).bfloat16().float()
            assert sf.cosine_sim(_deq_ue8m0(oq, os_, m, d), rn) > 0.999
        for nq in (8, 64):
            for md in ("signed_neg_zero_mix", "tiny_subnormal_pos_3k", "nan_inf_mix"):
                sc = _make_topk_scores(md, nq, nk, dev, g)
                ls = T.full((nq,), nk, dtype=_I32, device=dev)
                o0 = run_tk(sc, ls)
                for r in range(nq):
                    gt = o0[r].long()
                    assert int(T.unique(gt).numel()) == topk
                    rb = sc[r].view(_I32).to(T.int64) & 0xFFFFFFFF
                    m0, f_ = (rb & 0x80000000) != 0, T.full_like(rb, 0xFFFFFFFF)
                    neg = T.where(m0, (~rb) & 0xFFFFFFFF, rb | 0x80000000)
                    ok = T.where((rb & 0x7FFFFFFF) > 0x7F800000, f_, neg)
                    rk = ok.topk(topk, sorted=False).values.sort().values
                    assert T.equal(ok[gt].sort().values, rk), f"topk {md} nq={nq} r={r}"
                ok5 = all(T.equal(o0, run_tk(sc, ls)) for _ in range(5))
                assert ok5, f"nondet {md}"

    def test_4gpu_ep4_prefill_megamoe_parity(self):
        self._run_ep4_worker("mxfp4")

    def test_02_4gpu_ep4_prefill_fp8_megamoe_parity(self):
        self._run_ep4_worker("fp8")


if __name__ == "__main__":
    unittest.main()
