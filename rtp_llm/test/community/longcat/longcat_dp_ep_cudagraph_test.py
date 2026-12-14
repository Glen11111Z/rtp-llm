"""2-GPU DP+EP CUDA-Graph asymmetric-batch replay unit test for LongCat-2.5."""

import os
import socket
import sys
import time
import traceback
import types
import unittest
from contextlib import contextmanager
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

import rtp_llm.models_py.distributed.collective_torch as ct_m
import rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter as ca_m
import rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe as fm_m
import rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config as qc_m
import rtp_llm.models_py.modules.factory.fused_moe.defs.type as moe_t
import rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.triton_fused_executor as tfe
import rtp_llm.ops as ops
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.longcat.weight_keys import LongCatW
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import fp8_kernel as fk
from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import LongCat25Model
from rtp_llm.models_py.modules import longcat as lc
from rtp_llm.models_py.modules.factory import FusedMoeFactory
from rtp_llm.utils.model_weight import W

_NS, _CPU = types.SimpleNamespace, torch.device("cpu")
_BF16, _F32, _I32 = torch.bfloat16, torch.float32, torch.int32
_M25_AG = "rtp_llm.models_py.model_desc.longcat.longcat_2_5.all_gather"
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_cs = torch.nn.functional.cosine_similarity
_cos = lambda a, b: float(_cs(a.float().reshape(1, -1), b.float().reshape(1, -1)))


def _mk_pc(r, w):
    pc = ops.ParallelismConfig()
    pc.tp_size, pc.tp_rank = 1, 0
    pc.dp_size, pc.ep_size, pc.world_size, pc.local_world_size = w, w, w, w
    pc.dp_rank, pc.ep_rank, pc.world_rank, pc.local_rank = r, r, r, r
    return pc


def _mk_mcfg(h=512, ne=8, oe=False, qcfg=None):
    k = "enable_over_embedding oe_vocab_size_ratio oe_neighbor_num oe_split_num"
    k += " oe_embed_dim oe_ignore_tokens eos_token_id"
    cfg = ModelConfig()
    cfg.model_type = "longcat_2_5"
    cfg.hidden_size = h
    cfg.vocab_size = 256
    cfg.moe_k = 4
    cfg.expert_num = ne
    cfg.moe_inter_size = 256
    cfg.activation_type = "SiGLU"
    cfg.routed_scaling_factor = 1.0
    cfg.quant_config = qcfg
    cfg.longcat_extra_config = _dz(k, [oe, 1.0, 5, 4, 64, [], 2])
    return cfg


def _mk_dp_moe(mcfg, pcfg, ws_d, strat, dev):
    mc = ops.MoeConfig()
    mc.use_all_gather = True
    mc.use_deepep_low_latency = False
    mc.moe_strategy = strat
    adp = ca_m.MoEConfigAdapter(mcfg, pcfg, mc, mcfg.quant_config, True)
    moe = lc.LongCatDpEpFusedMoe(adp, ws_d).to(dev)
    moe._dp_capture_pad_tokens = 8
    return moe


def _run_ref(ref_ex, x, w, ids):
    pl = fm_m.ExpertForwardPayload(
        expert_x=x,
        expert_x_origin_dtype=_BF16,
        expert_topk_ids=ids,
        expert_topk_weights=w,
    )
    return ref_ex.execute(pl, "SiGLU", None, None, False, None).fused_expert_output


def _verify_asym(run_fn, rank, r8, r4, h, mtol, ctol, tag):
    sync, ek, gs = torch.cuda.synchronize, "RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD", {}
    sync(), dist.barrier()
    os.environ[ek] = "1"
    try:
        for ct in (8, 4, 0):
            run_fn(ct), sync()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ob = run_fn(ct)
            gs[ct] = (g, ob)
    finally:
        os.environ.pop(ek, None)
    sync(), dist.barrier()
    mt = 8 if rank == 0 else 4
    gs[mt][0].replay(), sync()
    got, exp = gs[mt][1], (r8 if rank == 0 else r4)
    ma, cs = float((got - exp).abs().max().item()), _cos(got, exp)
    assert ma < mtol and cs > ctol, f"{tag} r={rank}: {ma=} {cs=}"
    gs[4 if rank == 0 else 0][0].replay(), sync()
    ok0 = float((gs[4][1] - r4).abs().max().item()) < mtol if rank == 0 else True
    assert ok0 if rank == 0 else gs[0][1].shape == (0, h)
    return ma, cs


def _worker(rank, ws, port, err_q):
    try:
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
        torch.cuda.set_device(rank)
        dev, pc, nc = torch.device("cuda", rank), _mk_pc(rank, ws), ops.NcclCommConfig()
        nc.nccl_ip = "127.0.0.1"
        ct_m.init_distributed_environment(pc, nc, port, backend="nccl", timeout=60)
        mg = lambda s: torch.Generator(device="cpu").manual_seed(s)
        g, gi, h, inter, ne, tk = mg(42), mg(100 + rank), 512, 256, 8, 4
        sl = slice(rank * (ne // ws), (rank + 1) * (ne // ws))
        rn = lambda *s, sc=0.05, gn=g: (torch.randn(*s, generator=gn) * sc).to(dev)
        w1, w2 = rn(ne, 2 * inter, h).to(_BF16), rn(ne, h, inter).to(_BF16)
        w_loc = {W.moe_w1: w1[sl].contiguous(), W.moe_w2: w2[sl].contiguous()}
        dp_bf = _mk_dp_moe(_mk_mcfg(h, ne), pc, w_loc, "no_quant_pure_dp", dev)
        rw = lambda t: torch.rand(t, tk, generator=gi).to(dev)
        ri = lambda t: torch.randint(0, ne, (t, tk), generator=gi, dtype=_I32).to(dev)
        mk = lambda t: (rn(t, h, sc=0.2, gn=gi).to(_BF16), rw(t), ri(t))
        x8, w8, i8 = mk(8)
        e0 = lambda s, dt=_F32: torch.empty(s, dtype=dt, device=dev)
        b4 = (x8[:4].clone(), w8[:4].clone(), i8[:4].clone())
        b0 = (e0((0, h), _BF16), e0((0, tk)), e0((0, tk), _I32))
        bks = {8: (x8, w8, i8), 4: b4, 0: b0}
        mc0, pc0 = _mk_mcfg(h, ne), _mk_pc(0, 1)
        adp0 = ca_m.MoEConfigAdapter(mc0, pc0, ops.MoeConfig(), None, False)
        ww = {W.moe_w1: w1, W.moe_w2: w2}
        ref_ex = tfe.TritonFusedMoeExecutor(adp0, qc_m.FusedMoEQuantConfig(), ww)
        r8, r4 = _run_ref(ref_ex, x8, w8, i8), _run_ref(ref_ex, *b4)
        bf_f = lambda t: dp_bf(*bks[t])
        ma, cs = _verify_asym(bf_f, rank, r8, r4, h, 5e-2, 0.999, "BF16")
        goe = mg(777)
        r_o = lambda *s: (torch.randn(*s, generator=goe) * 0.05).to(_BF16)
        te = r_o(256, h).to(dev)
        om = lc.build_oe_hash_tables(256, 1.0, 5, 4, True, device=_CPU)[0]
        oem = torch.cat([r_o(int(om[j]), 64) for j in range(16)]).to(dev)
        oep = torch.stack([r_o(h, 64).t() for _ in range(16)]).contiguous().to(dev)
        ok_w = (
            f"{W.embedding} {LongCatW.lc_oe_embed_merged} {LongCatW.lc_oe_proj_stacked}"
        )
        w_oe, m_oe = lambda m: _dz(ok_w, [te, m, oep]), _mk_mcfg(h, ne, True)
        kw0 = {"oe_quant_mode": "none", "oe_gpu_shard": False}
        kw1 = {**kw0, "shard_group": ct_m.Group.STAGE, "oe_gpu_shard": True}
        oer = lc.FusedOverEmbedding(m_oe, pc0, w_oe(oem.clone()), **kw0).to(dev)
        oes = lc.FusedOverEmbedding(m_oe, pc, w_oe(oem), **kw1).to(dev)
        oes._dp_capture_pad_tokens = 8
        io8 = torch.randint(10, 256, (8,), generator=gi, dtype=_I32).to(dev)
        obks = {8: io8, 4: io8[:4].clone(), 0: e0((0,), _I32)}
        o8, o4, oe_f = oer(obks[8]), oer(obks[4]), lambda t: oes(obks[t])
        oma, ocs = _verify_asym(oe_f, rank, o8, o4, h, 1e-2, 0.9999, "OE")
        ue = is_deep_gemm_e8m0_used()
        cb = lambda w3, e: fk.per_block_cast_to_fp8(w3[e], use_ue8m0=ue)

        def q3(w3):
            qs, ss = zip(*(cb(w3, e) for e in range(w3.shape[0])))
            st = torch.stack(ss).contiguous()
            sc = fk._transform_scale_ue8m0(st, mn=int(w3.shape[-2])) if ue else st
            return torch.stack(qs).contiguous(), sc

        fk_w = f"{W.moe_w1} {W.moe_s1} {W.moe_w2} {W.moe_s2}"
        fw = _dz(fk_w, (*q3(w1[sl].contiguous()), *q3(w2[sl].contiguous())))
        m_fp = _mk_mcfg(h, ne, qcfg=Fp8BlockWiseQuantConfig())
        dp_fp = _mk_dp_moe(m_fp, pc, fw, "fp8_per_block_pure_dp", dev)
        fp_f = lambda t: dp_fp(*bks[t])
        fma, fcs = _verify_asym(fp_f, rank, r8, r4, h, 0.08, 0.99, "FP8")
        xl, wl, il = mk(160 if rank == 0 else 128)
        flc = _cos(dp_fp(xl, wl, il), _run_ref(ref_ex, xl, wl, il))
        xc, wc, ic = mk(9000 if rank == 0 else 100)
        rc = _run_ref(ref_ex, xc, wc, ic)
        bc, fc = _cos(dp_bf(xc, wc, ic), rc), _cos(dp_fp(xc, wc, ic), rc)
        assert flc > 0.99 and bc > 0.99 and fc > 0.99
        dist.barrier(), dist.destroy_process_group()
        meta = _dz("bf16 oe fp8 chk", [(ma, cs), (oma, ocs), (fma, fcs, flc), (bc, fc)])
        err_q.put((rank, None, meta))
    except BaseException:
        err_q.put((rank, traceback.format_exc(), None))
        sys.exit(1)


@contextmanager
def _patch_rs(mod, comm, nv, nccl, ag=False):
    m, p = f"{mod}.", mock.patch
    nk = {"side_effect": nv} if callable(nv) else {"return_value": nv}
    ps = [p(m + "get_nvlink_comm", return_value=comm)]
    ps.append(p(m + "nvlink_reduce_scatter", **nk))
    ps.append(p(m + "reduce_scatter", side_effect=nccl))
    if ag:
        c2 = lambda t, group=None: torch.cat([t, t])
        ps.append(p(m + "all_gather", side_effect=c2))
    [x.start() for x in ps]
    try:
        yield
    finally:
        [x.stop() for x in reversed(ps)]


def _run_unit_checks(tc):
    if torch.cuda.is_available():
        dev, cfg, mc = torch.device("cuda:0"), _mk_mcfg(512, 8), ops.MoeConfig()
        cfg.moe_k, cfg.moe_topk_group, cfg.moe_style, cfg.inter_size = 4, 1, 1, 256
        mc.use_all_gather, mc.use_deepep_low_latency = True, False
        mc.moe_strategy = "no_quant_pure_dp"
        z = lambda s, dt=_F32: torch.zeros(s, device=dev, dtype=dt)
        ws = {W.moe_gate: z((512, 8)), W.e_score_correction_b: z((8,))}
        ws |= {W.moe_w1: z((4, 512, 512), _BF16), W.moe_w2: z((4, 512, 256), _BF16)}
        sc_dp = lc.LongCatScMoE(cfg, _mk_pc(0, 2), ws, mc, True)
        assert sc_dp._dp_ep_moe and sc_dp._dp_ep_moe._dp_capture_pad_tokens == 0
        sc_dp.set_dp_capture_pad_tokens(8)
        assert sc_dp._dp_ep_moe._dp_capture_pad_tokens == 8
        rk = "tp_collective_size MAX_SUPPORTED_TOPK"
        rk += " max_dispatch_tokens_per_rank router_type"
        rt = _NS(**_dz(rk, [1, 0, 0, lambda: moe_t.RouterType.PURE_TP]))
        fe = _NS(executor_type=lambda: moe_t.ExecutorType.FUSED_MOE)
        ffm = _NS(fused_experts=fe, router=rt, topk_ids_dtype=_I32)
        with mock.patch.object(FusedMoeFactory, "create_fused_moe", return_value=ffm):
            sc_nd = lc.LongCatScMoE(cfg, _mk_pc(0, 1), ws, ops.MoeConfig(), True)
        assert sc_nd._dp_ep_moe is None
        sc_nd.set_dp_capture_pad_tokens(8)
        emb0, fk0 = _NS(_dp_capture_pad_tokens=0), "has_oe _dp_capture_pad_tokens"
        fk0 += " embed_tokens layers"
        fm0 = _NS(**_dz(fk0, [True, 0, emb0, [_NS(moe=sc_dp), _NS(moe=None)]]))
        LongCat25Model.set_dp_capture_pad_tokens(fm0, 16)  # type: ignore[arg-type]
        assert fm0._dp_capture_pad_tokens == emb0._dp_capture_pad_tokens == 16
        assert sc_dp._dp_ep_moe._dp_capture_pad_tokens == 16
    dp = lc.LongCatDpEpFusedMoe.__new__(lc.LongCatDpEpFusedMoe)
    fm = LongCat25Model.__new__(LongCat25Model)
    nn.Module.__init__(dp), nn.Module.__init__(fm)
    dk = "dp_size dp_rank ep_size ep_rank top_k _dp_capture_pad_tokens"
    dk += " _synced_t_pad is_fp8 _fp8_executor _bf16_executor"
    dp.__dict__.update(_dz(dk, [2, 0, 2, 0, 2, 0, None, False, None, None]))
    fk_ = "parallelism_config _ll_max_tokens _has_dp_ep_moe _dp_ep_chunk_tokens"
    fk_ += " _synced_moe_max_tokens _sync_device layers"
    ly_d = [_NS(moe=_NS(_dp_ep_moe=dp))]
    fv_ = [_NS(dp_size=2), 0, True, 8192, None, lambda: _CPU, ly_d]
    fm.__dict__.update(_dz(fk_, fv_))
    c0, c1 = ([[2, 0, 1], [5, 1, 1]], 0, 0, 5), ([[2, 0, 1], [4, 0, 1]], 1, 1, None)
    c2 = ([[2, 0, 1], [2, 0, 0]], 1, 0, 2)
    for idx, (tbl, lcg, ea, ep) in enumerate((c0, c1, c2)):
        ag_v = torch.tensor(tbl, dtype=torch.int64).reshape(-1)
        with mock.patch(_M25_AG, return_value=ag_v) as mag:
            allow = LongCat25Model.prepare_moe_forward(fm, 2, False, bool(lcg))
        assert (allow, mag.call_count) == (bool(ea), 1)
        assert (fm._synced_moe_max_tokens, dp._synced_t_pad) == (ep, ep)
        if idx == 0:
            sn = []
            dp._forward_chunk = lambda h, *_, t_pad, **__: (sn.append(t_pad), h + 1)[1]
            x, o2 = torch.ones((2, 8), dtype=_BF16), torch.ones((2, 2))
            z2 = torch.zeros((2, 2), dtype=_I32)
            ag_p = "rtp_llm.models_py.modules.longcat.scmoe_layer.all_gather"
            with mock.patch(ag_p, side_effect=AssertionError("dup AG")):
                out = dp.forward(x, o2, z2)
            assert (sn, dp._synced_t_pad) == ([5], None)
            torch.testing.assert_close(out, x + 1.0)
    pc_cp = ops.ParallelismConfig()
    pc_cp.tp_size = pc_cp.ep_size = pc_cp.world_size = 2
    pc_cp.prefill_cp_config.method = ops.CPRotateMethod.ALL_GATHER
    pc_cp.prefill_cp_config.kv_cache_sharded = True
    with tc.assertRaisesRegex(ValueError, "LONGCAT_CP_SHARDED_KV_UNSUPPORTED"):
        c_, m_, o_ = _mk_mcfg(64, 4), ModelWeights(0, _CPU, _BF16), ops.MoeConfig()
        LongCat25Model(c_, pc_cp, m_, moe_config=o_, max_generate_batch_size=4)
    tp, nr, h = 32, 24, 4096
    ck_ = "rank one_shot_threshold_bytes can_all_reduce"
    comm = _NS(**_dz(ck_, [0, 256 * 1024, lambda _: True]))
    f_out = _NS(fused_expert_output=torch.full((64, h), 1.5, dtype=_BF16))
    pak = lambda ts: tuple(torch.cat([t, t]) for t in ts)
    ex0 = _NS(execute=lambda p, *_: f_out)
    fmoe = _NS(is_fp8=False, _packed_all_gather=pak, _bf16_executor=ex0)
    fl2 = lambda s, d: torch.full(s, 2.0, device=d, dtype=_BF16)
    loc_s = lambda _i, tt, d, hi, **_: fl2((tt, hi), d)
    ok_f = "oe_proj_stacked shard_group _dp_capture_pad_tokens _sharded_indices"
    ok_f += " _needs_gather_scatter_sharded _compute_local_sharded_sum_merged"
    e1 = torch.empty((1, 1), dtype=_BF16)
    foe = _NS(**_dz(ok_f, [e1, ct_m.Group.STAGE, 0, [0], lambda: True, loc_s]))
    x, w = torch.zeros((nr, h), dtype=_BF16), torch.ones((nr, 2))
    ids, ng = torch.zeros((nr, 2), dtype=_I32), torch.zeros((4, nr), dtype=torch.int64)
    dp_fc = lc.LongCatDpEpFusedMoe._forward_chunk
    oe_sp = lc.FusedOverEmbedding._compute_sharded_partial
    fm_fn = lambda: dp_fc(fmoe, x, w, ids, t_pad=tp, capturing_or_warmup=False)
    oe_fn = lambda: oe_sp(foe, ng, _CPU, h, synced_max_tokens=tp)
    p1 = "rtp_llm.models_py.modules.longcat"
    c_s = (f"{p1}.scmoe_layer", 0, 3.0, fm_fn)
    c_o = (f"{p1}.over_embedding", 1, 4.0, oe_fn)
    for mod, ag, ev, fn in (c_s, c_o):
        nvc, rsd, exp_t = [], [], torch.full((nr, h), ev, dtype=_BF16)
        fl = lambda t, v=ev: torch.full((tp, h), v, dtype=t.dtype)
        nv = lambda c, t, f=fl: (nvc.append(c), f(t))[1]
        nc = lambda t, group=None: (rsd.append(t.dtype), t[:tp] * 2.0)[1]
        with _patch_rs(mod, comm, nv, AssertionError("no NCCL"), bool(ag)):
            on = fn()
        assert (len(nvc), tuple(on.shape), on.dtype) == (1, (nr, h), _BF16)
        torch.testing.assert_close(on, exp_t)
        with _patch_rs(mod, None, None, nc, bool(ag)):
            of = fn()
        assert (rsd, of.dtype) == ([_F32], _BF16)
        torch.testing.assert_close(of, exp_t)
    pc_c = ops.ParallelismConfig()
    pc_c.dp_size, pc_c.tp_size, pc_c.ep_size = 1, 4, 4
    fk_c = "config parallelism_config _moe_topk_width _ll_max_tokens"
    fk_c += " _has_dp_ep_moe _sync_device"
    fm_c = _NS(**_dz(fk_c, [_NS(hidden_size=4096), pc_c, 12, 128, False, lambda: _CPU]))
    rf = LongCat25Model._resolve_moe_token_chunks
    pd = "torch.distributed.is_initialized"
    with mock.patch(pd, return_value=False):
        assert rf(fm_c, 512, _CPU) == (4, 512)
    ag_v = torch.tensor([512, 640, 512, 512], dtype=torch.int64)
    p_i, p_a = mock.patch(pd, return_value=True), mock.patch(_M25_AG, return_value=ag_v)
    with p_i, p_a as mag:
        assert rf(fm_c, 512, _CPU) == (5, 640) and mag.call_count == 1


def _run_2gpu(tc):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        tc.skipTest("Requires >= 2 CUDA GPUs")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    ctx = mp.get_context("spawn")
    eq = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, 2, port, eq)) for r in range(2)]
    nxt = lambda: None if eq.empty() else eq.get_nowait()
    drain = lambda: {r: (tb, m) for r, tb, m in iter(nxt, None)}
    try:
        [p.start() for p in procs]
        dl = time.monotonic() + 180.0
        while any(p.is_alive() for p in procs):
            bad = [p for p in procs if not p.is_alive() and p.exitcode]
            assert not bad and time.monotonic() < dl, f"{bad} {drain()}"
            time.sleep(0.25)
        [p.join(5) for p in procs]
    finally:
        for p in procs:
            p.terminate() if p.is_alive() else None
            p.join(2), p.kill() if p.is_alive() else None, p.join(2)
    res, ok = drain(), all(p.exitcode == 0 for p in procs)
    assert ok and all(r in res and res[r][0] is None for r in range(2)), f"{res}"


class LongCatDpEpCudaGraphTest(unittest.TestCase):
    test_2gpu_dp_ep_and_oe_asymmetric_cudagraph_replay = _run_2gpu
    test_pad_tokens_consensus_cp_fail_closed_rs_and_chunking = _run_unit_checks


if __name__ == "__main__":
    unittest.main()
