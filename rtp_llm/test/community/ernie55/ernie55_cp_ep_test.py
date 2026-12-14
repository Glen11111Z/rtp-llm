"""ERNIE-5.5 CP+EP prefill, DP+EP + CUDA Graph + ECHO MTP + idle-DP-rank tests."""

from __future__ import annotations

import copy
import gc
import os
import tempfile
import time
import traceback
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import torch as T
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

mp.set_sharing_strategy("file_system")

from rtp_llm.models.ernie55 import kv_cache as ekv
from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.distributed import collective_torch as ct
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model, Ernie55MtpModel
from rtp_llm.models_py.modules.dsv41 import cp as dcp
from rtp_llm.models_py.modules.ernie55 import sparse_attn as sa
from rtp_llm.models_py.modules.ernie55.decode.forward import _parse_decode_batch
from rtp_llm.models_py.modules.ernie55.fused_moe import latent_moe_fp8 as lmf
from rtp_llm.models_py.modules.ernie55.paged_pools import parse_prefill_inputs
from rtp_llm.models_py.modules.ernie55.sparse_attn import cp_async as cpa
from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_h_attn as fha
from rtp_llm.models_py.modules.ernie55.sparse_attn import h_kv_kernels as hkv
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55Transformer
from rtp_llm.ops import CPRotateMethod, NcclCommConfig, ParallelismConfig
from rtp_llm.ops import compute_ops as co
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.model_weight import W

_NS, _M, _MM = SimpleNamespace, Ernie55Model, Ernie55MtpModel
_BF, _F32, _I32, _I64, _U8 = T.bfloat16, T.float32, T.int32, T.int64, T.uint8
_SWA, _HCA, _HST = ekv.SWA_KV_TAG, ekv.HCA_KV_TAG, ekv.HCA_STATE_TAG
_cp_t = lambda t: t.detach().cpu().clone()
_gcpu = lambda s: T.Generator("cpu").manual_seed(s)
_ld = lambda p, wo=True: T.load(p, weights_only=wo)


def _mka(rats, comp, fi, nl=1):
    kw = {"compress_ratios": rats, "has_compressor": comp, "has_flashindexer": fi}
    a = sf.preview_args(n_layers=nl, **kw)
    a.max_seq_len = 8192
    return a


def _mkr(cache, als, pls):
    rs = [fk.FakeRequest(cache) for _ in als]
    [r.ensure(P + L) for r, L, P in zip(rs, als, pls)]
    return rs


def _clone_mw(mw, dev):
    def mv(o):
        if T.is_tensor(o):
            return o.detach().clone().to(dev)
        if type(o) is dict:
            return {k: mv(v) for k, v in o.items()}
        return [mv(x) for x in o] if type(o) is list else o

    return _NS(global_weights=mv(mw.global_weights), weights=mv(mw.weights))


def _init_dist(rank, ws, port, init_pg=True, ffn_tp=1):
    T.cuda.set_device(rank)
    dev = T.device("cuda", rank)
    if ws <= 1:
        return dev, None
    if init_pg:
        kw = {"backend": "nccl", "init_method": f"tcp://127.0.0.1:{port}"}
        kw.update({"world_size": ws, "rank": rank, "timeout": timedelta(seconds=120)})
        try:
            dist.init_process_group(device_id=dev, **kw)
        except TypeError:
            dist.init_process_group(**kw)
        ct._group_map[ct.Group.WORLD] = dist.group.WORLD
    else:
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    pc = ParallelismConfig()
    pc.world_rank = pc.local_rank = pc.tp_rank = pc.ep_rank = rank
    pc.world_size = pc.local_world_size = pc.tp_size = pc.ep_size = ws
    pc.dp_size, pc.dp_rank = 1, 0
    pc.ffn_tp_size, pc.ffn_tp_rank = ffn_tp, (rank if ffn_tp > 1 else 0)
    pc.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
    pc.prefill_cp_config.kv_cache_sharded = False
    nc = NcclCommConfig("127.0.0.1", port + 1, port + 2, port + 3)
    kw = {"nccl_comm_config": nc, "nccl_init_port": port, "backend": "nccl"}
    ct.init_distributed_environment(pc, **kw, timeout=60)
    return dev, pc


def _done_dist(rank, destroy_pg=False):
    dist.barrier(device_ids=[rank])
    ct.destroy_distributed_environment()
    if destroy_pg and dist.is_initialized():
        dist.destroy_process_group()


def _zigzag(ts, sz, rk):
    chs, lens = [], []
    for tb in ts:
        L = int(tb.shape[0])
        ch = ((L + 2 * sz - 1) // (2 * sz)) * 2
        pr, pd = ch // 2, ch * sz
        pad = T.zeros((pd, *tb.shape[1:]), dtype=tb.dtype, device=tb.device)
        pad[:L] = tb
        f0, b0 = rk * pr, pd - (rk + 1) * pr
        chs.append(T.cat([pad[f0 : f0 + pr], pad[b0 : b0 + pr]], 0))
        lens.append(ch)
    return T.cat(chs, 0), lens


def _cp_info(lens, sz, rk, dev):
    rch, rsl = [[] for _ in range(sz)], [[] for _ in range(sz)]
    ms, sh, off = [], [], 0
    for L in lens:
        ch = ((L + 2 * sz - 1) // (2 * sz)) * 2
        pr, pd = ch // 2, ch * sz
        mb = T.zeros(pd, dtype=_I32)
        mb[:L] = 1
        ms.append(mb)
        ar = lambda s: T.arange(s, s + pr, dtype=_I32)
        for r in range(sz):
            f0, b0 = r * pr, pd - (r + 1) * pr
            rch[r].append(ch)
            rsl[r].extend(range(off + f0, off + f0 + pr))
            rsl[r].extend(range(off + b0, off + b0 + pr))
            if r == rk:
                sh.append(T.cat([ar(f0), ar(b0)]))
        off += pd
    mask = T.cat(ms)
    rst = T.zeros(int(mask.numel()), dtype=_I32)
    for gi, pp in enumerate(p for sl in rsl for p in sl):
        rst[pp] = gi
    i = co.PyContextParallelParams()
    i.prefill_cp_chunk_lengths = T.tensor(rch[rk], dtype=_I32)
    i.prefill_qkv_padding_mask_cpu, i.prefill_qkv_restore_indice_cpu = mask, rst
    i.prefill_qkv_padding_mask, i.prefill_qkv_restore_indice = mask.to(dev), rst.to(dev)
    i.prefill_shuffle_indices = T.cat(sh).to(dev)
    i.prefill_actual_input_lengths_cpu = T.tensor(lens, dtype=_I32)
    return i, rch


def _mk_attn(cache, reqs, pf, ils, pls, dev, cp=None, combo=None, ver=False):
    if not reqs:
        bt, z0 = {}, T.zeros(0, dtype=_I32)
        for tg in cache.group_tags:
            a = co.PyAttentionInputs()
            a.is_prefill, a.is_target_verify = pf, ver
            a.input_lengths = a.prefix_lengths = a.sequence_lengths = z0
            a.cu_seqlens = T.zeros(1, dtype=_I32)
            bt[tg] = a
    else:
        z = T.zeros(sum(ils), dtype=_I32)
        kw = {"is_prefill": pf, "is_target_verify": ver, "combo_position_ids": combo}
        bt = sf.build_model_inputs(reqs, z, ils, pls, **kw, device=dev).attention_inputs
        pt = T.tensor(pls, dtype=_I32)
        for a in bt.values():
            a.prefix_lengths, a.sequence_lengths = pt, pt.clone()
            a.kv_cache_block_id = a.kv_cache_kernel_block_id
            a.kv_cache_block_id_device = a.kv_cache_kernel_block_id_device
    if cp is not None:
        for a in bt.values():
            a.context_parallel_info = cp
    return bt


def _cp_meta(args, cache, reqs, lens, prefs, sz, rk, dev):
    ci, cl = _cp_info(lens, sz, rk, dev)
    ph, tl = T.tensor(prefs, dtype=_I32), sum(cl[rk])
    pkw = {"prefix_lengths": ph.to(dev, _I64), "prefix_lengths_host": ph}
    ctx = dcp.build_cp_context_for_forward(ci, sz, rk, tl, dev, **pkw)
    at = _mk_attn(cache, reqs, True, cl[rk], prefs, dev, ci)
    fm = sa.build_fused_cp_prefill_meta(args, cache, at, ctx, tl, dev)
    return ci, cl, ctx, at, fm


def _mp_entry(rank, fn, q, *args):
    try:
        fn(rank, *args)
    except Exception:
        q.put(("error", rank, traceback.format_exc()))
        raise


def _worker_cp_ep_unified(rank, ws, port, pay_path, out_dir):
    (ta, tmw, ma, mmw), batches = _ld(pay_path, False)
    dev, pc = _init_dist(rank, ws, port, True)
    tcfg, mcfg = sf.model_config_from_args(ta), sf.model_config_from_args(ma)
    m = _M(tcfg, pc, _clone_mw(tmw, dev), None, max_generate_batch_size=8)
    mtp = _MM(mcfg, pc, _clone_mw(mmw, dev), None, max_generate_batch_size=8)
    tc = fk.FakeKVCache([fk.H_TAGS, fk.D_TAGS], 2, 24, dev, ta)
    mc = fk.FakeKVCache([fk.D_TAGS], 2, 24, dev, ma)
    m.initialize(_NS(kv_cache=tc, is_speculative=True))
    mtp.initialize(_NS(kv_cache=mc, is_speculative=True))
    assert m.has_mtp_hidden_buffer()
    reqs = [fk.FakeRequest(tc) for _ in range(2)]
    mreqs = [fk.FakeRequest(mc) for _ in range(2)]
    steps = {}
    for si, (idsl, pls, _) in enumerate(batches):
        B, als = len(idsl), [int(x.numel()) for x in idsl]
        for rs_ in (reqs, mreqs):
            [rs_[b].ensure(pls[b] + als[b]) for b in range(B)]
        sh = [T.roll(x, shifts=-1) for x in idsl]
        if ws == 1:
            lt, lm = T.cat(idsl).to(dev), T.cat(sh).to(dev)
            ci, ils, cbo = None, als, None
        else:
            ci, rch = _cp_info(als, ws, rank, dev)
            ils = rch[rank]
            lt = _zigzag(idsl, ws, rank)[0].to(dev, _I32)
            lm = _zigzag(sh, ws, rank)[0].to(dev, _I32)
            dc = [T.arange(P + 1, P + L + 1, dtype=_I32) for L, P in zip(als, pls)]
            cbo = _zigzag(dc, ws, rank)[0].to(dev)
        at = _mk_attn(tc, reqs[:B], True, ils, pls, dev, ci)
        ot = m.forward(co.PyModelInputs(input_ids=lt, attention_inputs=at))
        assert ot.mtp_target_hidden_states is not None
        am = _mk_attn(mc, mreqs[:B], True, ils, pls, dev, ci, cbo)
        mi = co.PyModelInputs(input_ids=lm, attention_inputs=am)
        mi.input_hiddens = ot.mtp_target_hidden_states
        om = mtp.forward(mi)
        if ws == 1:
            ends = [sum(als[: b + 1]) - 1 for b in range(B)]
            fh = ot.hidden_states.detach().cpu()
            dl = om.mtp_target_hidden_states[ends].detach().cpu()
        else:
            assert T.equal(next(iter(am.values())).combo_position_ids, cbo)
            pl_h = T.tensor(pls, dtype=_I64)
            pkw = {"prefix_lengths": pl_h.to(dev), "prefix_lengths_host": pl_h}
            nl_ = int(lt.numel())
            ctx = dcp.build_cp_context_for_forward(ci, ws, rank, nl_, dev, **pkw)
            fh = cpa.cp_all_gather_full_varlen(ot.hidden_states, ctx).cpu().clone()
            dlt = mtp.get_mtp_last_hidden_states(B)
            assert dlt is not None and tuple(dlt.shape) == (B, ma.hc_mult * ma.dim)
            dl = dlt.cpu().clone()
        db = tc.eb["d_kv"] * tc.entry_bytes["d_kv"]
        hb = tc.eb[_HCA] * tc.entry_bytes[_HCA]
        r0 = reqs[0].tables
        b0 = _cp_t(tc.pools[(1, "d_kv")][r0["d_kv"][0]][:db])
        b1 = _cp_t(tc.pools[(0, _HCA)][r0[_HCA][0]][:hb])
        steps[si] = (fh, dl, b0, b1)
    if ws == 1:
        T.cuda.synchronize(dev)
        out = [steps[i] for i in range(len(batches))]
        T.save(out, os.path.join(out_dir, "oracle_cp2_ep2.pt"))
        return
    da = copy.deepcopy(ta)
    da.cp_size, da.cp_rank, da.dp_size, da.ep_size = 1, 0, ws, ws
    da.dp_rank = da.ep_rank = rank
    kw = {"use_fused": True, "max_generate_batch_size": 4, "max_q_len": 4}
    tr = Ernie55Transformer(da, _clone_mw(tmw, dev), **kw)
    dm = _NS(kv_cache=tc, transformer=tr, args=da, _cp_enabled=False)
    dm._capture_mtp_target_hidden = False
    dm._mtp_target_hidden_states = dm._last_cp_prefill_ctx = None
    dm._build_prepare_streams_fn = lambda _i: None
    wres = {"cp_steps": steps}
    i0 = ("idle_dp_decode", False, [11], 386)
    i1 = ("idle_dp_prefill", True, [1, 2, 3, 4, 5, 6], 0)
    for key, pf, toks, prf in (i0, i1):
        rs_, ils_, pls_, tk_ = [], [], [], []
        if rank == 0:
            ri = reqs[0] if not pf else fk.FakeRequest(tc)
            ri.ensure(prf + len(toks))
            rs_, ils_, pls_, tk_ = [ri], [len(toks)], [prf], toks
        ai = _mk_attn(tc, rs_, pf, ils_, pls_, dev)
        ii = T.tensor(tk_, dtype=_I32, device=dev)
        oi = _M.forward(dm, co.PyModelInputs(input_ids=ii, attention_inputs=ai))
        assert oi.hidden_states.shape == (len(tk_), da.dim)
        if rank == 0:
            wres[key] = _cp_t(oi.hidden_states)
    of = os.path.join(out_dir, f"rank_{rank}.pt")
    T.save(wres, of + ".tmp")
    os.replace(of + ".tmp", of)
    _done_dist(rank)


def _worker_preview_unified(rank, ws, port, pay_path, tdir):
    prev_cpp = fha._CPP_H_COMP_POOL_CHUNK
    fha._CPP_H_COMP_POOL_CHUNK = None
    try:
        ta, mw, seqs = _ld(pay_path, False)
        tcfg = sf.preview_model_config_from_args(ta)
        tcfg.capture_aux_hidden_layer_ids = [0, 1, 2]
        dev, pc = _init_dist(rank, ws, port, False, ws)
        dim, ag = int(ta.dim), cpa.cp_all_gather_full_varlen
        sp_ = (("s0_2056", "ids_2056", 0, None), ("s1_6", "ids_6", 0, None))
        sp_ += (("s2_528", "ids_528", 0, None),)
        sp_ += (("s3_p512_c16", "ids_p512_c16", 512, "s2_528"),)
        sp_ += (("s4_p2048_c8", "ids_p2048_c8", 2048, "s0_2056"),)
        with T.cuda.device(dev):
            tags = [fk.H_TAGS if ta.is_h_layer(i) else fk.D_TAGS for i in range(3)]
            res = {}
            for fp8 in (False, True):
                tmr = _clone_mw(mw, dev)
                if ws > 1:
                    lmh = tmr.global_weights[W.lm_head]
                    hv = int(lmh.shape[0]) // ws
                    s0 = rank * hv
                    tmr.global_weights[W.lm_head] = lmh[s0 : s0 + hv].contiguous()
                db_, sp0 = (656, 0) if fp8 else (None, 96)
                ckw = {"d_kv_entry_bytes": db_, "stride_pad": sp0}
                cr = fk.FakeKVCache(tags, 2, 96, dev, ta, **ckw)
                mr = _M(tcfg, pc, tmr, None, max_generate_batch_size=8)
                mr.initialize(_NS(kv_cache=cr, is_speculative=False))
                om, reqs = {}, {}
                for nm, sk, P, sf_ in sp_:
                    sids = seqs[sk]
                    L, r = int(sids.numel()), fk.FakeRequest(cr)
                    sf_ is not None and r.share_prefix_from(reqs[sf_], P // 256)
                    r.ensure(P + L)
                    reqs[nm] = r
                    if ws <= 1:
                        li, ci, cl = sids.to(dev), None, [L]
                    else:
                        ci, rch = _cp_info([L], ws, rank, dev)
                        ci.prefill_prefix_lengths_cpu = T.tensor([P], dtype=_I32)
                        li, cl = _zigzag([sids], ws, rank)[0].to(dev, _I32), rch[rank]
                    ai = _mk_attn(cr, [r], True, cl, [P], dev, ci)
                    nl_ = int(li.numel())
                    mi = co.PyModelInputs(input_ids=li, attention_inputs=ai)
                    with T.inference_mode():
                        o, ax = mr.forward(mi), mr.get_mtp_target_hidden_states(nl_)
                    if ws <= 1:
                        hf, rst = o.hidden_states, lambda u: u
                    else:
                        ctx = dcp.build_cp_context_for_forward(ci, ws, rank, nl_, dev)
                        rst = lambda u: ag(u.contiguous(), ctx)[:L].contiguous()
                        hf = rst(o.hidden_states)
                    lg = mr.forward_post_layers(hf[-1:].contiguous()).detach().cpu()
                    sl_ = lambda i: rst(ax[:, i * dim : (i + 1) * dim]).cpu()
                    db = cr.pools[(2, "d_kv")][r.tables["d_kv"][0]].clone().cpu()
                    om[nm] = {"hidden": hf.detach().cpu(), "logits_last": lg}
                    om[nm]["layers"] = {i: sl_(i) for i in (0, 1, 2)}
                    om[nm]["d_kv_blk"] = db
                res[fp8] = om
                del mr, cr, tmr
            if rank == 0:
                T.cuda.synchronize(dev)
                fn = "oracle_res.pt" if ws == 1 else "cp_res.pt"
                T.save(res, os.path.join(tdir, fn))
            ws > 1 and _done_dist(rank)
    finally:
        fha._CPP_H_COMP_POOL_CHUNK = prev_cpp


def _spawn(tc, fn, args, nprocs, tout, msg, kill=True):
    q = mp.get_context("spawn").Queue()
    sc = mp.spawn(_mp_entry, args=(fn, q, *args), nprocs=nprocs, join=False)
    dl = time.monotonic() + tout

    def drain():
        while not q.empty():
            it = q.get_nowait()
            if it[0] == "error":
                tc.fail(f"Worker rank {it[1]} failed:\n{it[2]}")

    try:
        while not sc.join(timeout=1.0):
            if time.monotonic() >= dl:
                drain()
                raise TimeoutError(msg)
    finally:
        [p.terminate() for p in sc.processes if p.is_alive()]
        if kill:
            for p in sc.processes:
                p.join(timeout=5.0)
                p.is_alive() and (p.kill(), p.join(timeout=2.0))
    drain()


def _worker_async_cp_parity_and_42layer(rank, ws, port):
    dev, _ = _init_dist(rank, ws, port, True)
    aws = cpa.CPVarlenAsyncWorkspace()
    ags, aga = cpa.cp_all_gather_full_varlen, cpa.cp_all_gather_full_varlen_async
    agw = cpa.cp_wait_gather_full_varlen
    cap_p = "torch.cuda.is_current_stream_capturing"
    c0 = (([2055], 2560, False), ([512], 512, False), ([2051], 648, False))
    c1 = (([17], 648, False), ([1031, 257, 515], 2560, False))
    c2 = (([643, 19, 1281, 33], 648, False), ([2055], 512, True))
    for ic, (lens, w, ro) in enumerate(c0 + c1 + c2):
        ci, cl = _cp_info(lens, ws, rank, dev)
        tl = sum(cl[rank])
        ctx = dcp.build_cp_context_for_forward(ci, ws, rank, tl, dev)
        xl = T.randn((tl, w), generator=_gcpu(9000 + ic * 17 + rank), dtype=_BF).to(dev)
        ref = ags(xl, ctx, replay_only=ro)
        h = aga(xl, ctx, workspace=aws, replay_only=ro)
        _ = (T.matmul(xl, xl.t()) if tl <= 2048 else xl + 1.0).shape
        assert T.equal(agw(h).view(_U8), ref.view(_U8))
        with mock.patch(cap_p, return_value=True):
            ch = aga(xl, ctx, workspace=aws, replay_only=ro)
            assert ch.done_event is None and T.equal(agw(ch).view(_U8), ref.view(_U8))
    del aws
    hca, hna = _mka([128], True, False), _mka([128], False, False)
    dfa = _mka([-2], False, True)
    ac = (("H_comp", hca, True, 5001, [1029, 259], [0, 0], False),)
    ac += (("H_comp_ragged_ov", hca, True, 5006, [4099, 4097], [0, 0], True),)
    ac += (("H_comp_pref", hca, True, 5005, [193, 131], [512, 256], False),)
    ac += (("H_nocomp", hna, True, 5002, [2055], [0], False),)
    ac += (("D_fi_long", dfa, False, 5003, [2305, 513], [0, 256], False),)
    ac += (("D_fi_short", dfa, False, 5004, [300], [0], False),)
    bh, bd = sf.build_h_attn_weights, sf.build_d_attn_weights
    ptgt = f"{cpa.__name__}.cp_all_gather_full_varlen_async"
    ah_ = cpa.CPVarlenAsyncHandle
    sh_ = lambda lf, c, *, workspace=None, **k: ah_(
        full_tensor=ags(lf, c, **k), done_event=None
    )
    for tn, ma, is_h, sd, als, pls, exp_a in ac:
        if is_h:
            w_ = bh(ma, sd, dev, with_compressor=ma.has_compressor)
            mod, ptags = sa.ErnieFusedHAttention(ma, w_), [fk.H_TAGS]
        else:
            mod = sa.ErnieFusedDAttention(ma, bd(ma, sd, dev, with_flashindexer=True))
            ptags = [fk.D_TAGS]
        nb = max(32, sum((L + P + 255) // 256 for L, P in zip(als, pls)) + 8)
        ca = fk.FakeKVCache(ptags, 2, nb, dev, ma)
        cs = ca.clone_deep()
        ra, rs = _mkr(ca, als, pls), _mkr(cs, als, pls)
        for b in range(len(als)):
            rs[b].tables = {k: list(v) for k, v in ra[b].tables.items()}
        _, chl, _, _, mta = _cp_meta(ma, ca, ra, als, pls, ws, rank, dev)
        mts = _cp_meta(ma, cs, rs, als, pls, ws, rank, dev)[4]
        g = _gcpu(7777 + rank + len(als))
        xi = (T.randn((sum(chl[rank]), ma.dim), generator=g) * 0.2).to(dev, _BF)
        with T.inference_mode():
            oa = mod.forward_paged(xi, 0, ca, mta)
            with mock.patch(ptgt, side_effect=sh_) as m_a:
                os_ = mod.forward_paged(xi, 0, cs, mts)
            assert (not exp_a) or m_a.call_count == 1
            assert exp_a or (not is_h) or m_a.call_count == 0
        assert T.equal(oa.view(_U8), os_.view(_U8)), f"{tn} out"
        assert all(T.equal(ca.pools[k], cs.pools[k]) for k in ca.pools), tn
        del ca, cs, mta, mts, mod, oa, os_, xi
    r43 = [-2] * 6 + [128] * 37
    sa_, sn_ = _mka(r43, True, True, 43), _mka(r43, False, False, 43)
    hc = sa.ErnieFusedHAttention(sa_, bh(sa_, 6100, dev, with_compressor=True))
    hn = sa.ErnieFusedHAttention(sn_, bh(sn_, 6101, dev, with_compressor=False))
    dm = sa.ErnieFusedDAttention(sa_, bd(sa_, 6102, dev, with_flashindexer=True))
    sc = fk.FakeKVCache([fk.D_TAGS, fk.H_TAGS], 2, 128, dev, sa_)
    s0_ = "cudaStreamSynchronize cudaDeviceSynchronize cudaEventSynchronize"
    snm = set(s0_.split()) | {"aten::_local_scalar_dense", "Memcpy DtoH"}
    T.cuda.synchronize(dev)
    gc_base = None
    r1, r2 = ([2101], [0]), ([4099, 4097], [0, 0])
    for ri, (lens, pls) in enumerate((r1, r2, r2, ([193], [512]))):
        rsim = _mkr(sc, lens, pls)
        _, chl, _, _, msim = _cp_meta(sa_, sc, rsim, lens, pls, ws, rank, dev)
        g = _gcpu(8100 + ri * 10 + rank)
        xc = (T.randn((sum(chl[rank]), sa_.dim), generator=g) * 0.1).to(dev, _BF)

        def run43(ms):
            nonlocal xc
            with T.inference_mode():
                for li in range(43):
                    mi, lid = (dm, 0) if li < 6 else ((hc if li < 41 else hn), 1)
                    y = mi.forward_paged(xc, lid, sc, ms)
                    xc = F.rms_norm(y, (sa_.dim,), eps=1e-6)

        if ri == 2:
            pa, tag = T.profiler.ProfilerActivity, "ernie55.overlap_43l"
            with T.profiler.profile(activities=[pa.CPU, pa.CUDA]) as prof:
                with T.profiler.record_function(tag):
                    run43(msim)
            evs, dtc = prof.events(), T.autograd.DeviceType.CPU
            s_ev = [e for e in evs if e.name == tag and e.device_type == dtc]
            assert len(s_ev) == 1
            s0, s1 = s_ev[0].time_range.start, s_ev[0].time_range.end
            ok_ = lambda e: s0 <= e.time_range.start and e.time_range.end <= s1
            bad = [e.name for e in evs if e.name in snm and ok_(e)]
            assert not bad, f"Unexpected host sync: {bad}"
        else:
            run43(msim)
        del msim, xc, rsim
        gc.collect(), T.cuda.synchronize(dev)
        if ri == 0:
            gc_base = T.cuda.memory_allocated(dev)
        elif ri == 3:
            assert T.cuda.memory_allocated(dev) <= gc_base
    _done_dist(rank, True)


class Ernie55CpEpUnitTest(unittest.TestCase):
    def _spawn_pair(self, worker, pay, td, tout, ofn, kill2=True):
        port = sf.find_free_port()
        _spawn(self, worker, (1, port, pay, td), 1, tout, "orc", False)
        orc = _ld(os.path.join(td, ofn))
        _spawn(self, worker, (2, port, pay, td), 2, tout, "cp2", kill2)
        return orc

    def test_cp_tp_guardrails(self):
        ta, tmw, _, _ = sf.build_full_model_weights(T.device("cpu"), max_seq_len=512)
        tc = sf.model_config_from_args(ta)
        pt, ps = ParallelismConfig(), ParallelismConfig()
        pt.tp_size = pt.ep_size = ps.tp_size = ps.ep_size = 2
        ps.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        ps.prefill_cp_config.kv_cache_sharded = True

        def mkns(tp, r, atp):
            cp = _NS(is_enabled=lambda: True, kv_cache_sharded=False)
            ns = _NS(tp_size=tp, tp_rank=r, dp_size=1, dp_rank=0, ep_size=tp, ep_rank=r)
            ns.local_rank, ns.prefill_cp_config = r, cp
            ns.get_attn_tp_size = lambda: atp
            return ns

        u_tp = "ERNIE55_TP_SHARDING_UNSUPPORTED"
        u_cp = "ERNIE55_CP_SHARDED_KV_UNSUPPORTED"
        for pb, pat in ((pt, u_tp), (mkns(2, 0, 2), u_tp), (ps, u_cp)):
            with self.subTest(pat=pat), self.assertRaisesRegex(ValueError, pat):
                _M(tc, pb, tmw, None, max_generate_batch_size=4)
        a = _M(tc, mkns(4, 2, 1), tmw, None, max_generate_batch_size=4).args
        got = (a.tp_size, a.cp_size, a.cp_rank, a.ep_size, a.cp_kv_cache_sharded)
        assert got == (1, 4, 2, 4, False)

    def test_zero_token_idle_dp_meta_and_mtp_inputs(self):
        if not T.cuda.is_available():
            self.skipTest("CUDA required")
        dev = T.device("cuda:0")
        ta, _, ma, mmw = sf.build_full_model_weights(dev, max_seq_len=512)
        tc = fk.FakeKVCache([fk.H_TAGS, fk.D_TAGS], 2, 4, dev, ta)
        ep = _mk_attn(tc, [], True, [], [], dev)
        ed = _mk_attn(tc, [], False, [], [], dev)
        mp_ = sa.build_fused_prefill_meta(ta, tc, ep, 0, dev)
        md_ = sa.build_fused_decode_meta(ta, tc, ed, 0, dev)
        assert (mp_.num_tokens, mp_.batch_size) == (0, 0)
        assert (md_.num_tokens, md_.batch_size) == (0, 0)
        rp, pp = parse_prefill_inputs(ep, tc, 0)
        rd, pd = _parse_decode_batch(ed, tc, 0)
        assert (rp, pp.numel(), rd, pd.numel()) == ([], 0, [], 0)
        mc_ = sf.model_config_from_args(ma)
        mtp = _MM(mc_, None, mmw, None, max_generate_batch_size=4)
        mc = fk.FakeKVCache([fk.D_TAGS], 2, 4, dev, ma)
        mtp.initialize(_NS(kv_cache=mc, is_speculative=True))
        mi = co.PyModelInputs(input_ids=T.zeros(0, dtype=_I32, device=dev))
        assert tuple(mtp._pre_hc_from_inputs(mi, 0).shape) == (0, ma.hc_mult * ma.dim)

    @T.inference_mode()
    def test_cp_restore_gathered_full_2d_aot_parity_and_no_aten_gather(self):
        rc = lambda idx, pf=False: _NS(
            unpad_restore=idx,
            unpad_restore_is_prefix=pf,
            gather_restore_positions=None,
            seq_len_full=int(idx.numel()),
        )
        rf = cpa._restore_full_2d
        cs, cp_ = T.randn((32, 64), dtype=_BF), T.randperm(32, dtype=_I64)[:24]
        for idx in (cp_, cp_.to(_I32)):
            assert T.equal(rf(cs, rc(idx)), cs.index_select(0, idx))
        if not T.cuda.is_available():
            return
        dev = T.device("cuda:0")
        g = T.Generator(device=dev).manual_seed(801)
        s0 = ((512, 2560, 512), (256, 512, 256), (128, 256, 128), (64, 64, 64))
        s1 = ((64, 24, 48), (64, 264, 52), (64, 8, 64), (64, 2560, 0))
        for r, c, or_ in s0 + s1:
            src = T.randn((r, c), generator=g, device=dev, dtype=_BF)
            pm = T.randperm(r, generator=g, device=dev)[:or_]
            st = T.arange(r, device=dev, dtype=_I64).flip(0)[::2][:or_]
            for idx in (pm, pm.to(_I32), st, st.to(_I32)):
                ctx, ref = rc(idx), src.index_select(0, idx)
                assert T.equal(rf(src, ctx), ref)
                pre = T.empty_like(ref)
                ao = rf(src, ctx, out=pre)
                assert ao is pre and T.equal(ao, ref)
        psrc = T.randn((64, 2560), generator=g, device=dev, dtype=_BF)
        assert T.equal(rf(psrc, rc(T.arange(48, device=dev), True)), psrc[:48])
        for dt, cc in ((_F32, 3), (_BF, 12)):
            us = T.randn((64, cc), generator=g, device=dev, dtype=dt)
            ui = T.randperm(64, generator=g, device=dev)[:40]
            assert T.equal(rf(us, rc(ui)), us.index_select(0, ui))
        if cpa._CPP_CP_ROW_GATHER is not None:
            ps_ = T.randn((512, 2560), generator=g, device=dev, dtype=_BF)
            pc_ = rc(T.randperm(512, generator=g, device=dev))
            rf(ps_, pc_), T.cuda.synchronize(dev)
            acts = [T.profiler.ProfilerActivity.CUDA]
            with T.profiler.profile(activities=acts) as prof:
                rf(ps_, pc_), T.cuda.synchronize(dev)
            dtg = T.autograd.DeviceType.CUDA
            cns = [e.name for e in prof.events() if e.device_type == dtg]
            assert [n for n in cns if "vectorized_gather" in n] == []
            assert any("row_gather_" in n for n in cns), f"got: {cns}"

    def test_cp2_ep2_prefill_parity_and_idle_dp_rank_multi_gpu(self):
        if not T.cuda.is_available() or T.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs for CP2+EP2 / DP2+EP2 tests")
        ws_ = sf.build_full_model_weights(T.device("cpu"), max_seq_len=1024)
        g = T.Generator().manual_seed(77)
        ri = lambda n: T.randint(1, 200, (n,), generator=g, dtype=_I32)
        pbs = [([ri(256)], [0], None), ([ri(130), ri(271)], [256, 0], None)]
        with tempfile.TemporaryDirectory() as td:
            pay = os.path.join(td, "cp_ep_payload.pt")
            T.save((ws_, pbs), pay)
            fn = "oracle_cp2_ep2.pt"
            orc = self._spawn_pair(_worker_cp_ep_unified, pay, td, 180.0, fn)
            res, ks = {}, ("idle_dp_decode", "idle_dp_prefill")
            for r in range(2):
                rd = _ld(os.path.join(td, f"rank_{r}.pt"))
                for si, tup in rd["cp_steps"].items():
                    res.setdefault(si, {})[r] = tup
                res.update({k: rd[k] for k in ks if k in rd})
        for si in (0, 1):
            ch, cdl, bd0, bh0 = res[si][0]
            ch1, cdl1, bd1, bh1 = res[si][1]
            assert T.equal(bd0, bd1) and T.equal(bh0, bh1)
            assert T.equal(ch, ch1) and T.equal(cdl, cdl1)
            rh, rdl, rd_, rhc = orc[si]
            for a, b in ((ch, rh), (cdl, rdl)):
                assert sf.cosine_sim(a, b) > 0.999
                assert float((a.float() - b.float()).abs().max()) < 0.15
            assert sf.cosine_sim(bd0.view(_BF).float(), rd_.view(_BF).float()) > 0.999
            assert sf.cosine_sim(bh0.view(_BF).float(), rhc.view(_BF).float()) > 0.999
        for k in ks:
            assert k in res and T.isfinite(res[k]).all()

    def test_cp2_ep2_preview_mxfp4_fp8kv_prefill_parity(self):
        if not T.cuda.is_available() or T.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 GPUs for Preview CP2+EP2 test")
        pkw = {"n_layers": 3, "compress_ratios": [128, 128, -2], "has_compressor": True}
        pkw.update({"has_flashindexer": True, "expert_weight_dtype": "mxfp4"})
        ta = sf.preview_args(**pkw, n_routed_experts=8, n_activated_experts=4)
        g, dim, nh = _gcpu(8100), ta.dim, ta.hc_mult
        gw = {W.embedding: (T.randn(ta.vocab_size, dim, generator=g) * 0.2).bfloat16()}
        gw[W.lm_head] = (T.randn(ta.vocab_size, dim, generator=g) * 0.25).bfloat16()
        gw[W.final_ln_gamma] = T.ones(dim, dtype=_BF)
        gw[ErnieW.ernie_hc_head_fn] = T.randn(nh * dim, nh, generator=g) * 0.02
        gw[ErnieW.ernie_hc_head_base] = T.zeros(nh)
        gw[ErnieW.ernie_hc_head_scale] = T.tensor([0.5])
        mmr = [14.875, 15.8125, 8.75, 0.3046875]
        mmt = [-0.095703125, 0.470703125, -0.15625, -0.01531982421875]
        gw[ErnieW.ernie_multimax_ranges] = T.tensor(mmr, dtype=_BF)
        gw[ErnieW.ernie_multimax_ts] = T.tensor(mmt, dtype=_BF)
        cpu, blw, lys = T.device("cpu"), sf.build_preview_layer_weights, []
        for i in range(3):
            kw = {"is_h": ta.is_h_layer(i), "is_dense": i == 0, "seed": 8200 + i * 50}
            lys.append(blw(ta, **kw, device=cpu))
        rb = T.tensor([-3.0, -2.2, -1.4, -0.6, 0.6, 1.4, 2.2, 3.0])
        for i in (1, 2):
            rw = lys[i][ErnieW.ernie_router_w].float() * 0.1
            lys[i][ErnieW.ernie_router_w], lys[i][ErnieW.ernie_router_bias] = (
                rw.bfloat16(),
                rb,
            )
        tg = _gcpu(9100)
        ns = ("ids_2056", "ids_6", "ids_528", "ids_p512_c16", "ids_p2048_c8")
        rl = lambda n: T.randint(1, ta.vocab_size, (n,), generator=tg, dtype=_I32)
        seqs = {k: rl(n) for k, n in zip(ns, (2056, 6, 528, 16, 8))}
        with tempfile.TemporaryDirectory() as td:
            pay = os.path.join(td, "preview_payload.pt")
            T.save((ta, _NS(global_weights=gw, weights=lys), seqs), pay)
            wp = _worker_preview_unified
            orc = self._spawn_pair(wp, pay, td, 420.0, "oracle_res.pt", False)
            cpr = _ld(os.path.join(td, "cp_res.pt"))
        strict, fails = {"s0_2056", "s1_6", "s4_p2048_c8"}, []
        for fp8 in (False, True):
            for nm in ("s0_2056", "s1_6", "s2_528", "s3_p512_c16", "s4_p2048_c8"):
                ref, got, is_s = orc[fp8][nm], cpr[fp8][nm], nm in strict
                mlc = (0.9995, 0.9995, 0.9985) if is_s else (0.998, 0.998, 0.998)
                for lid in (0, 1, 2):
                    cl = sf.cosine_sim(got["layers"][lid], ref["layers"][lid])
                    if cl <= mlc[lid]:
                        fails.append(f"fp8={fp8} {nm} L{lid} cos={cl:.6f}")
                gh, rh = got["hidden"], ref["hidden"]
                gl, rl_ = got["logits_last"], ref["logits_last"]
                ch = sf.cosine_sim(gh, rh)
                dh = float((gh.float() - rh.float()).abs().max())
                clg = sf.cosine_sim(gl, rl_)
                dlg = float((gl.float() - rl_.float()).abs().max())
                rlg = dlg / max(float(rl_.float().abs().max()), 1e-6)
                vb = (6 if nm == "s1_6" else 256) * 1152
                gd, rd = got["d_kv_blk"], ref["d_kv_blk"]
                ga, ra = (gd, rd) if fp8 else (gd[:vb], rd[:vb])
                dt_ = _U8 if fp8 else _BF
                cdkv = sf.cosine_sim(ga.view(dt_).float(), ra.view(dt_).float())
                h_ok = ch > (0.9985 if is_s else 0.998)
                l_ok = clg > (0.9985 if is_s else 0.9978)
                if not (h_ok and l_ok):
                    fails.append(f"fp8={fp8} {nm} ch={ch:.6f} clg={clg:.6f}")
                s_bad = dh >= 0.30 or cdkv <= (0.99 if fp8 else 0.9995)
                if is_s and (s_bad or ((not fp8) and rlg >= 0.08)):
                    fails.append(f"fp8={fp8} {nm} strict dh={dh:.4e} cdkv={cdkv:.6f}")
                if (not is_s) and cdkv <= (0.95 if fp8 else 0.999):
                    fails.append(f"fp8={fp8} {nm} cdkv={cdkv:.6f}")
        assert fails == [], fails


class Ernie55AsyncCpOverlapTests(unittest.TestCase):
    def test_cp2_async_varlen_bit_exact_and_42layer_zero_sync_multi_gpu(self):
        if not T.cuda.is_available() or T.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs for async CP2 parity")
        wp = _worker_async_cp_parity_and_42layer
        _spawn(self, wp, (2, sf.find_free_port()), 2, 240.0, "async CP2")


class Ernie55CompressedCpAndPersistTests(unittest.TestCase):
    def test_resolve_mega_moe_max_tokens_per_rank_bs20_and_headroom_fallback(self):
        from rtp_llm.models_py.model_desc.ernie55 import model as emod
        from rtp_llm.ops import RoleType

        rfn = emod._resolve_mega_moe_max_tokens_per_rank
        mc = _NS(max_seq_len=65792, gen_num_per_cycle=0, expert_num=128, moe_k=8)
        mc.hidden_size, mc.moe_inter_padding_size = 4096, 2048
        pc, mo = _NS(role_type=RoleType.PREFILL, ep_size=8), _NS(ll_num_max_token=0)
        assert rfn(mc, pc, mo, 1, 1, 8, max_context_batch_size=20) == 17280
        assert rfn(mc, pc, mo, 1, 1, 8, max_context_batch_size=1) == 8224
        kw = {"max_context_batch_size": 20, "device": T.device("cuda", 0)}
        gi = 1024**3
        for mi, exp in (((10 * gi, 48 * gi), 8192), ((220 * gi, 275 * gi), 17280)):
            with (
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch("torch.distributed.is_initialized", return_value=False),
                mock.patch("torch.cuda.mem_get_info", return_value=mi),
            ):
                assert rfn(mc, pc, mo, 1, 1, 8, **kw) == exp

    def test_cp_prefill_ctx_retention_policy(self):
        ret = _M._retains_cp_prefill_ctx
        assert not ret(_M.__new__(_M)) and ret(_MM.__new__(_MM)) and not ret(_NS())
        fa = _NS(is_prefill=True, is_target_verify=False)
        fi = _NS(input_ids=T.zeros((4,), dtype=T.long), attention_inputs=fa)
        p1 = "rtp_llm.models_py.modules.dsv4.kv_cache_utils.primary_attention_inputs"
        p2 = "rtp_llm.models_py.modules.ernie55.prefill.forward.build_ernie55_prefill_cp_ctx"
        p3 = "rtp_llm.models_py.modules.ernie55.prefill.forward.forward_prefill"
        for is_mtp in (False, True):
            cx = _NS(cp_info=object(), cp_size=8)
            ag_ = _NS(is_mtp=is_mtp, aux_hidden_layer_ids=())
            fs = _NS(args=ag_, kv_cache=object())
            fs.transformer = _NS(embed=_NS(device=T.device("cpu")))
            fs._capture_aux_hidden_layer_ids, fs._capture_mtp_target_hidden = (), False
            fs._mtp_target_hidden_states = None
            fs._last_cp_prefill_ctx = "stale" if not is_mtp else None
            fs._build_prepare_streams_fn = lambda _i: None
            if is_mtp:
                fs.get_mtp_last_hidden_states = lambda: None
            rv = (T.zeros((4, 8)), T.zeros((4, 8))) if is_mtp else T.zeros((4, 8))
            with (
                mock.patch(p1, return_value=fa),
                mock.patch(p2, return_value=cx),
                mock.patch(p3, return_value=rv),
            ):
                _M.forward(fs, fi)
            got = (fs._last_cp_prefill_ctx is cx, cx.cp_info is not None)
            assert got == (is_mtp, is_mtp)

    def test_cp8_compressed_pool_straddling_prefix_trail_and_compact_persist_parity(
        self,
    ):
        if not T.cuda.is_available():
            self.skipTest("Requires CUDA for Triton compressed CP & persist parity")
        dev, args = T.device("cuda", 0), _mka([128], True, False)
        bw = sf.build_h_attn_weights
        mod = sa.ErnieFusedHAttention(args, bw(args, 7101, dev, with_compressor=True))
        tkv = fk.FakeKVCache([fk.H_TAGS], 2, 16, dev, args)
        tr = _mkr(tkv, [12], [120])
        assert _cp_meta(args, tkv, tr, [12], [120], 8, 0, dev)[4].cp_h_comp_plan is None
        pv = lambda bt, v: (bt.stride(0), int(bt.shape[1]), v[3], v[4], v[1])
        nf, eps = int(mod.freqs_ri.shape[0]), mod.norm_eps
        hk = lambda n: vars(hkv)["_ernie_h_" + n]

        def p_full(wm, ku, suf, sbt, sv, tbt, tv):
            a = (wm.positions_i32, wm.doc_ids_i32, wm.req_seq_end_i32, ku, suf)
            a += (sv[0], sbt, tv[0], tbt, wm.num_tokens, ku.stride(0), suf.stride(0))
            a += (*pv(sbt, sv), *pv(tbt, tv))
            kw = {"PERSIST_STATE_RING_SURVIVORS": False, "HAS_COMP": True}
            hk("attn_ring_persist_kernel")[(wm.num_tokens,)](*a, **kw, num_warps=4)

        def p_cmp(wm, buf, suf, kv, st, hc):
            cnt, ps, pt, *_ = wm.h_persist_plan
            g, b5 = (min(max(wm.num_tokens, 1), 1024),), buf[:, :512]
            a1, p1, s1 = (suf, st[0], suf.stride(0)) if hc else (b5, kv[0], 1024)
            pt_ = pt if hc else ps
            a = (cnt, ps, pt_, b5, a1, kv[0], p1, buf.stride(0), s1, kv[1], st[1])
            hk("attn_ring_persist_compact_kernel")[g](*a, HAS_COMP=hc, num_warps=4)

        def rk_(n, g, ka, bs, u2=None):
            kw = {"BSEARCH_STEPS": bs, "num_warps": 4}
            if u2 is not None:
                kw["USE_2STAGE"] = u2
            hk(n)[(g,)](*ka, **kw)

        knw, fri = mod.kv_norm_w, mod.freqs_ri
        ape, cnw = mod.comp_ape_f32, mod.comp_norm_w
        for cp_sz, als, pls in ((8, [416, 130, 193], [0, 320, 0]), (2, [2056], [0])):
            bkv = fk.FakeKVCache([fk.H_TAGS], 2, 48, dev, args)
            rref = _mkr(bkv, als, pls)
            gs = _gcpu(9191 + cp_sz)
            [pt.zero_() for pt in bkv.pools.values()]
            sbv = mod._get_paged_pools(bkv, 0)[1][0]
            sbv.copy_(T.randn(sbv.shape, generator=gs).to(dev) * 0.1)
            kvc, kvu = bkv.clone_deep(), bkv.clone_deep()
            rc = [fk.FakeRequest(kvc) for _ in als]
            for b in range(len(als)):
                rc[b].tables = {k: list(v) for k, v in rref[b].tables.items()}
            xf = (T.randn((sum(als), args.dim), generator=gs) * 0.2).to(dev, _BF)
            xpr = list(T.split(xf, als, 0))
            slc, slu, mcs = [], [], []
            with T.inference_mode():
                for r in range(cp_sz):
                    mc = _cp_meta(args, kvc, rc, als, pls, cp_sz, r, dev)[4]
                    pl, wm = mc.cp_h_comp_plan, mc.cp_kv_write_meta
                    assert pl is not None and wm.h_persist_plan is not None
                    mcs.append(mc)
                    xl = _zigzag(xpr, cp_sz, r)[0]
                    tl = int(xl.shape[0])
                    _, kr, cr = mod._project_q_down_kv_comp(xl)
                    kvv, stv, _ = mod._get_paged_pools(kvc, 0)
                    sbt, tbt = mc.block_tables[_SWA], mc.block_tables[_HST]
                    pcb = T.empty((tl, 512 + pl.extra_cols), dtype=_BF, device=dev)
                    pub = T.empty((tl, 2560), dtype=_BF, device=dev)
                    for buf, em in ((pcb, False), (pub, True)):
                        b5 = buf[:, :512]
                        b1 = buf.view(_F32)[:, 256:] if em else b5
                        st0, stc = (stv[0], int(tbt.shape[1])) if em else (b5, 0)
                        a = (kr, knw, cr if em else kr, ape if em else knw)
                        a += (mc.positions_i32, mc.doc_ids_i32, mc.req_seq_end_i32, fri)
                        a += (b5, b1, kvv[0], sbt, st0, tbt, tl, nf, int(sbt.shape[1]))
                        a += (kvv[3], kvv[4], kvv[1], stc, stv[3], stv[4], stv[1], eps)
                        kw = {"write_pools_direct": False, "emit_state_out": em}
                        hk("kv_state_write")(*a, **kw, has_comp=em)
                    lsg = (pl.local_seg_cum, pl.local_seg_local_start)
                    ls2, bs_ = (cr.stride(0), pcb.stride(0)), pl.bsearch_steps_local
                    if pl.n_local_pool > 0:
                        pf32 = pcb.view(_F32)
                        ka = (pl.local_pool_items, cr, ape, cnw, fri, mc.positions_i32)
                        ka += (pcb, pf32, *lsg, *ls2, pf32.stride(0), nf)
                        ka += (pl.n_local_segs, pl.payload_slots, eps)
                        u2 = pl.n_global_pool <= 64
                        rk_("cp_pre_compress_kernel", pl.n_local_pool, ka, bs_, u2)
                    if pl.n_local_trail > 0:
                        ka = (pl.local_trail_items, cr, pcb, *lsg, *ls2)
                        ka += (pl.n_local_segs, pl.payload_slots)
                        rk_("cp_pre_trail_kernel", pl.n_local_trail, ka, bs_)
                    slc.append(pcb)
                    slu.append(pub)
                ur = mcs[0].cp_ctx.unpad_restore
                rc_ = T.cat(slc, 0).index_select(0, ur)
                ru_ = T.cat(slu, 0).index_select(0, ur)
                assert T.equal(rc_[:, :512], ru_[:, :512])
                wm, pl0 = mcs[0].cp_kv_write_meta, mcs[0].cp_h_comp_plan
                sbt, tbt = wm.block_tables[_SWA], wm.block_tables[_HST]
                hbt, suf = wm.block_tables[_HCA], ru_.view(_F32)[:, 256:]
                asg = (pl0.all_seg_cum, pl0.all_seg_global_start)
                bsa = pl0.bsearch_steps_all
                kvc_, stc_, hcc_ = mod._get_paged_pools(kvc, 0)
                if pl0.n_global_pool > 0:
                    rf32 = rc_.view(_F32)
                    ka = (pl0.global_pool_items, pl0.partial_slots, wm.req_prefix_i32)
                    ka += (rc_, rf32, *asg, cnw, fri, stc_[0], tbt, hcc_[0], hbt)
                    ka += (rc_.stride(0), rf32.stride(0), nf, pl0.n_all_segs)
                    ka += (pl0.payload_slots, *pv(tbt, stc_), *pv(hbt, hcc_), eps)
                    rk_("cp_post_unpack_pool_kernel", pl0.n_global_pool, ka, bsa)
                p_cmp(wm, rc_, None, kvc_, stc_, False)
                if pl0.n_global_trail > 0:
                    ka = (pl0.global_trail_items, rc_, *asg, ape, stc_[0], tbt)
                    ka += (rc_.stride(0), pl0.n_all_segs, pl0.payload_slots)
                    ka += pv(tbt, stc_)
                    rk_("cp_post_trail_write_kernel", pl0.n_global_trail, ka, bsa)
                kvu_, stu_, hcu_ = mod._get_paged_pools(kvu, 0)
                ka = (wm.req_start_q_i32, wm.req_prefix_i32, wm.req_seq_end_i32, suf)
                ka += (cnw, fri, stu_[0], tbt, hcu_[0], hbt, wm.batch_size)
                ka += (wm.h_max_new_blocks_per_req, suf.stride(0), nf)
                ka += (*pv(tbt, stu_), *pv(hbt, hcu_), eps)
                g_ = (wm.h_max_new_blocks_per_req, wm.batch_size)
                hk("attn_comp_pool_chunk_kernel")[g_](*ka, num_warps=8)
                p_full(wm, ru_[:, :512], suf, sbt, kvu_, tbt, stu_)
                u8 = lambda t: t[0].view(_U8)
                if cp_sz == 2 and als == [2056]:
                    k1, k2 = bkv.clone_deep(), bkv.clone_deep()
                    kv1, st1, _ = mod._get_paged_pools(k1, 0)
                    kv2, st2, _ = mod._get_paged_pools(k2, 0)
                    p_cmp(wm, ru_, suf, kv1, st1, True)
                    p_full(wm, ru_[:, :512], suf, sbt, kv2, tbt, st2)
                    assert T.equal(u8(kv1), u8(kv2)) and T.equal(u8(st1), u8(st2))
            assert T.equal(u8(kvc_), u8(kvu_)) and T.equal(u8(stc_), u8(stu_))
            hc_, hu_ = hcc_[0].float(), hcu_[0].float()
            T.testing.assert_close(hc_, hu_, rtol=8e-3, atol=4e-3)
            assert float((hc_ - hu_).abs().max()) <= 4e-3

    def test_dp_ep_dispatcher_fail_closed_and_pdfusion_prepare_moe_forward(self):
        fm = lmf.ErnieFusedLatentMoe.__new__(lmf.ErnieFusedLatentMoe)
        T.nn.Module.__init__(fm)
        zbf = lambda r, d: T.zeros((r, 64), device=d, dtype=_BF)
        fm.ep_size, fm.dp_size, fm.ep_group, fm.dp_ep_dispatcher = 2, 2, object(), None
        fm._mega_moe_enabled = fm.is_nvfp4_routed = False
        fm.scale_ue8m0 = fm.has_shared = False
        fm.hidden_size = fm.latent_dim = fm.latent_dim_padded = 64
        fm.decode_threshold, fm._should_use_decode = 256, lambda _n, d: bool(d)
        o_ = lambda n, d: T.ones((n, 2), device=d)
        z_ = lambda n, d: T.zeros((n, 2), device=d, dtype=_I32)
        fm._resolve_routing = lambda x, n, _o: (o_(n, x.device), z_(n, x.device))
        fm._launch_prefill_histogram = fm._prequant_shared_view = lambda _v: None
        fm._project_fc1_shared = lambda x, _n, _p: zbf(x.shape[0], x.device)
        zdec = lambda z, _s, _p, _i: zbf(z.shape[0], z.device)
        fm._execute_routed_decode_masked = zdec
        x = T.zeros((4, 64), dtype=_BF)
        qfn = "rtp_llm.models_py.modules.ernie55.fused_moe.latent_moe_fp8.fp8_group_quant_1x128"
        ret, re_ = (
            x.to(T.float8_e4m3fn),
            T.ones((4, 1)),
        ), "ERNIE55_DP_EP_DISPATCHER_REQUIRED"
        with mock.patch(qfn, return_value=ret), self.assertRaisesRegex(
            RuntimeError, re_
        ):
            lmf.ErnieFusedLatentMoe.forward(fm, x, is_decode=True)
        mdl = _M.__new__(_M)
        mdl.args, mdl.transformer = _NS(dp_size=2, ep_size=2), None
        mdl._moe_forward_plan = None
        pt = "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer._all_reduce_stage_plan_int64"
        kw = {"tokens": 2, "is_prefill": False, "local_can_run_graph": True, "q_len": 1}
        with mock.patch(pt, return_value=(16, [1, 0, 1, -1], (16, 2))):
            assert not _M.prepare_moe_forward(mdl, **kw)
        assert mdl._moe_forward_plan == (16, True, (16, 2))
        with mock.patch(pt, return_value=(4, [0, 0, 1, -1], (4, 2))):
            assert _M.prepare_moe_forward(mdl, **kw)
        assert mdl._moe_forward_plan is None

    def test_mtp_model_cp_enabled_cp1_gathers_last_hidden_by_request(self):
        fm = _MM.__new__(_MM)
        fm._cp_enabled, fm.kv_cache = True, object()
        fm._last_cp_prefill_ctx = fm._mtp_last_hidden_states = None
        hid = T.arange(20, dtype=_BF).reshape(5, 4)
        p1 = "rtp_llm.models_py.modules.dsv4.kv_cache_utils.primary_attention_inputs"
        for ver in (False, True):
            ils = T.tensor([2, 3], dtype=_I32)
            at = _NS(is_prefill=True, is_target_verify=ver, input_lengths=ils)
            at.input_lengths_device = at.cu_seqlens = None
            out, po = co.PyModelOutputs(hid, hid), mock.patch.object
            with po(_M, "forward", return_value=out), mock.patch(p1, return_value=at):
                _MM.forward(fm, _NS(attention_inputs=at), fmha_impl=object())
            if ver:
                assert fm._mtp_last_hidden_states is None
            else:
                g = _MM.get_mtp_last_hidden_states(fm, 2)
                assert g is not None and tuple(g.shape) == (2, 4)
                assert T.equal(g[0], hid[1]) and T.equal(g[1], hid[4])


if __name__ == "__main__":
    unittest.main()
