"""Hy4-flash model-descriptor, DFLY, multi-GPU DP/EP/CP, Engram, and CG overlap tests."""

import contextlib
import gc
import glob
import json
import math
import os
import socket
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.hy4flash import Hy4Flash
from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
from rtp_llm.models_py.model_desc.hy4flash import dfly_model as hy4_dfly_m
from rtp_llm.models_py.model_desc.hy4flash import model as hy4_m
from rtp_llm.models_py.modules.hy4flash import _utils as hy4_utils
from rtp_llm.models_py.modules.hy4flash import attention as attn_mod
from rtp_llm.models_py.modules.hy4flash import dfly_kernels, flash_mla_decode
from rtp_llm.models_py.modules.hy4flash import paged as hy4_paged
from rtp_llm.models_py.modules.hy4flash import paged_kernels
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
from rtp_llm.ops.compute_ops import (
    PyAttentionInputs,
    PyContextParallelParams,
    PyModelInputs,
)
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as H
from rtp_llm.utils.model_weight import W

torch.manual_seed(1)
_CUDA = torch.cuda.is_available()
_CUDA_NV = _CUDA and torch.version.hip is None
_DTAGS = ("hy_kv", "dfly_anchor")
_BF, _I32, _I64, _F8 = torch.bfloat16, torch.int32, torch.long, torch.float8_e4m3fn
_ac, _eq, _Hy4M = torch.testing.assert_close, torch.equal, hy4_m.Hy4FlashModel
_fi, _bpa, _bpc = (
    H._FakeInputs,
    H.build_paged_test_attention_inputs,
    H.build_paged_test_cache,
)
_cg = H.capture_cuda_graph
_i32 = lambda x, dev="cpu": torch.tensor(x, dtype=_I32, device=dev)
_i64 = lambda x, dev="cpu": torch.tensor(x, dtype=_I64, device=dev)
_ri32 = lambda hi, shp, dev="cpu": torch.randint(0, hi, shp, dtype=_I32, device=dev)
_rbf = lambda shp, sc=0.5, dev="cpu": (torch.randn(shp, device=dev) * sc).to(_BF)
_nkv = lambda: SimpleNamespace(kv_cache=None)
_fwd = lambda m, i, a=None, cp=None: m.forward(_fi(i, a, cp)).hidden_states
_cm = lambda m, i, h, a, cp=None: m.forward_commit(
    _fi(i, a, cp, None, None, h)
).hidden_states
_pr = lambda m, i, a, cp=None: m.forward_propose(_fi(i, a, cp)).hidden_states
_cos = lambda a, b: float(
    torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0)
)


def _mrope(st, ln, dev="cpu", rep=1):
    ar = torch.arange(st, st + ln, dtype=_I32)
    return torch.stack([ar, ar + 1, ar + 2], 1).repeat(rep, 1).reshape(-1).to(dev)


def _pos3(st, ln, b, dev):
    return torch.arange(st, st + ln, device=dev).view(1, 1, ln).expand(3, b, ln).clone()


def _init_kv(m, args, tpb, nb, dev):
    kv = _bpc(args, tpb, nb, str(dev))
    assert m.initialize(SimpleNamespace(kv_cache=kv))
    return kv


def _ptok(ltok, w, mid, dev):
    return torch.cat([ltok.to(_I32), torch.full((w - 1,), mid, dtype=_I32)]).to(dev)


def _pf_a(
    cnts, pfxs, lens, tpb=4, dev="cpu", fb=0, tags=None, pre=True, ver=False, cp=None
):
    m = _bpa(cnts, tpb, str(dev), fb, tags)
    pt, lt, z = _i32(pfxs), _i32(lens), torch.zeros((0,), dtype=_I32)
    for e in m.values():
        e.is_prefill, e.is_target_verify, e.is_cuda_graph = pre, ver, False
        e.prefix_lengths, e.input_lengths, e.sequence_lengths = pt, lt, z
        if cp is not None:
            e.context_parallel_info = cp
    return m


def _sa(src, row=None, tags=None, **kw):
    out = {}
    for tag, e in src.items():
        if tags is not None and tag not in tags:
            continue
        th, td = e.kv_cache_kernel_block_id, e.kv_cache_kernel_block_id_device
        if row is not None:
            th, td = th[row : row + 1], td[row : row + 1]
        ns = H._FakeAttn(td, th)
        ns.input_lengths = e.input_lengths
        ns.input_lengths_device = e.input_lengths_device
        ns.prefix_lengths = e.prefix_lengths
        ns.sequence_lengths = e.sequence_lengths
        ns.sequence_lengths_plus_1_device = e.sequence_lengths_plus_1_device
        ns.cu_seqlens = e.cu_seqlens
        if "pfx" in kw:
            ns.prefix_lengths = kw["pfx"]
        if "pfxd" in kw:
            ns.prefix_lengths_device = kw["pfxd"]
        if "ln" in kw:
            ns.input_lengths = kw["ln"]
        if "sl" in kw:
            ns.sequence_lengths = kw["sl"]
        if "sp1" in kw:
            ns.sequence_lengths_plus_1_device = kw["sp1"]
        if "pre" in kw:
            ns.is_prefill = kw["pre"]
        if "ver" in kw:
            ns.is_target_verify = kw["ver"]
        if "cg" in kw:
            ns.is_cuda_graph = kw["cg"]
        if "csi" in kw:
            ns.cache_store_inputs = kw["csi"]
        if "csw" in kw:
            ns.cache_store_writer = kw["csw"]
        out[tag] = ns
    return out


def _cga(src, pfx, pfxd, ln, tags=None):
    return _sa(src, tags=tags, pfx=pfx, pfxd=pfxd, ln=ln, ver=True, cg=True)


def _pfa(src, row, pfx, ln, tags=None):
    return _sa(src, row, tags, pfx=pfx, ln=ln, pre=True)


_PKS = "tp_size tp_rank ep_size ep_rank dp_size dp_rank local_rank local_world_size world_rank world_size".split()


def _pstub(atp=1, atpr=0, tp=1, tpr=0, ep=1, epr=0, dp=1, dpr=0, cp=False, lr=0, lw=1):
    ns = SimpleNamespace(**dict(zip(_PKS, (tp, tpr, ep, epr, dp, dpr, lr, lw, lr, lw))))
    ns.prefill_cp_config = SimpleNamespace(is_enabled=lambda: cp)
    ns.get_attn_tp_size, ns.get_attn_tp_rank = (lambda: atp), (lambda: atpr)
    return ns


def _slice_mw(mw, args, ep_sz, ep_rk, dev):
    sl = ModelWeights(args.n_layers, str(dev), _BF)
    sl.global_weights = {k: v.to(dev).clone() for k, v in mw.global_weights.items()}
    le = args.n_routed_experts // ep_sz
    st, en = ep_rk * le, (ep_rk + 1) * le
    mk = {
        Hy4W.hy4_moe_gate_up_w,
        Hy4W.hy4_moe_gate_up_s,
        Hy4W.hy4_moe_down_w,
        Hy4W.hy4_moe_down_s,
    }
    for lid in range(args.n_layers):
        d = {}
        for k, v in mw.weights[lid].items():
            if ep_sz > 1 and k in mk and torch.is_tensor(v) and v.dim() >= 1:
                d[k] = v[st:en].clone().to(dev)
            else:
                d[k] = v.to(dev).clone() if torch.is_tensor(v) else v
        sl.weights[lid] = d
    return sl


def _mk_m(cls, cfg, mw, args, dev, *, ep=1, rk=0, ps=None, bs=4, tpb=0, nb=48):
    m = cls(cfg, ps, _slice_mw(mw, args, ep, rk, dev), max_generate_batch_size=bs)
    if tpb > 0:
        _init_kv(m, args, tpb, nb, dev)
    return m


def _hy_g(kv, lid, tag="hy_kv"):
    return [g for g in kv.get_layer_cache_groups(lid) if g.tag == tag][0]


def _hy_sl(kv, tbl, lid, b, st, cnt, tpb, ent):
    base = _hy_g(kv, lid).kv_cache_base
    if base.dim() == 2:
        g = lambda s: base[int(tbl[b, s // tpb]), (s % tpb) * ent : (s % tpb + 1) * ent]
    else:
        g = lambda s: base[int(tbl[b, s // tpb]), s % tpb, :ent]
    return torch.stack([g(s).clone() for s in range(st, st + cnt)])


def _zigzag_cp(rlens, plens, cp_sz, cp_rk, stoks):
    pm, rf, cl, al = [], [], [], 2 * cp_sz
    pch, pp3 = [[] for _ in range(cp_sz)], [[] for _ in range(cp_sz)]
    for sl, pl, toks in zip(rlens, plens, stoks):
        pad = int(math.ceil(sl / al) * al) if sl > 0 else al
        c, hc = pad // cp_sz, pad // al
        cl.append(c)
        pm.extend(1 if i < sl else 0 for i in range(pad))
        for r in range(cp_sz):
            fs, bs = r * hc, pad - (r + 1) * hc
            pr = list(range(fs, fs + hc)) + list(range(bs, bs + hc))
            pch[r].append([int(toks[p]) if p < sl else 0 for p in pr])
            pp3[r].append([pl + p if p < sl else pl for p in pr])
    tot_c, off = sum(cl), 0
    for sl, c in zip(rlens, cl):
        pad, hc, rm = c * cp_sz, c // 2, {}
        for r in range(cp_sz):
            for i in range(hc):
                rm[r * hc + i] = r * tot_c + off + i
                rm[pad - (r + 1) * hc + i] = r * tot_c + off + hc + i
        rf.extend(rm[p] for p in range(pad))
        off += c
    fabs = _i32([p for a in pp3[cp_rk] for p in a])
    pos3 = torch.stack([fabs, fabs + 1, fabs + 2], 1).reshape(-1)
    ci = PyContextParallelParams()
    ci.prefill_qkv_padding_mask, ci.prefill_qkv_restore_indice = _i32(pm), _i32(rf)
    ci.prefill_actual_input_lengths_cpu = _i32(rlens)
    ci.prefill_cp_chunk_lengths = _i32(cl)
    return _i32([t for ch in pch[cp_rk] for t in ch]), pos3, _i32(cl), ci


@contextlib.contextmanager
def _dist_pg(rank, ws, port):
    from rtp_llm.models_py.distributed import collective_torch

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    im = f"tcp://127.0.0.1:{port}"
    dist.init_process_group(
        "nccl", init_method=im, rank=rank, world_size=ws, device_id=dev
    )
    gloo = None
    try:
        gloo = dist.new_group(backend="gloo")
        collective_torch._stage_gloo_group = gloo
        yield dev
    finally:
        collective_torch._stage_gloo_group = None
        gc.collect()
        torch.cuda.synchronize(dev)
        dist.barrier()
        if gloo is not None:
            dist.destroy_process_group(gloo)
        dist.destroy_process_group()


def _w_dp_ep_cg(rank, ws, port, st, od):
    with _dist_pg(rank, ws, port) as dev:
        ps = _pstub(ep=ws, epr=rank, dp=ws, dpr=rank)
        m = _mk_m(
            _Hy4M, st["cfg"], st["mw"], st["args"], dev, ep=ws, rk=rank, ps=ps, tpb=4
        )
        pt, pl = st["pt"].to(dev), int(st["pt"].numel())
        for ri in range(2):
            _fwd(m, pt, _pf_a([pl + 8], [0], [pl], 4, dev, ri * 6))
        torch.cuda.synchronize(dev)
        cnt = [pl + 8] * 2 if rank == 0 else []
        ma = _sa(_bpa(cnt, 4, str(dev)), sl=_i32([pl, pl] if rank == 0 else []))
        ina = (
            st["dt"][:2].to(dev)
            if rank == 0
            else torch.zeros(0, dtype=_I32, device=dev)
        )
        dec_b2 = _fwd(m, ina, ma)
        torch.cuda.synchronize(dev)
        graphs, obufs = {}, {}
        ctok, cseq = torch.zeros(2, dtype=_I32, device=dev), _i32([pl, pl], dev)
        for bs in (2, 1):
            sp1 = (cseq[:bs] + 1).to(_I32)
            slg = torch.full((bs,), pl, dtype=_I32)
            mg = _sa(_bpa([pl + 8] * bs, 4, str(dev)), sl=slg, sp1=sp1, cg=True)
            gin = _fi(ctok[:bs], mg)
            ow = m.prepare_fmha_impl(gin, is_cuda_graph=True)
            assert ow.support_cuda_graph()
            m.forward(gin)
            torch.cuda.synchronize(dev)
            dist.barrier()
            g, ob = _cg(lambda _i=gin: m.forward(_i).hidden_states)
            obufs[bs], graphs[bs] = ob, (g, ow, mg, sp1)
        rbs = 2 if rank == 0 else 1
        g, ow, mg, sp1 = graphs[rbs]
        ctok[:rbs].copy_(st["dt"][:rbs].to(dev))
        sp1.fill_(pl + 1)
        ow.prepare_cuda_graph(mg)
        dist.barrier()
        g.replay()
        torch.cuda.synchronize(dev)
        torch.save((dec_b2.cpu(), obufs[rbs].cpu()), f"{od}/r{rank}.pt")
        graphs.clear()
        obufs.clear()


def _w_cp_ep(rank, ws, port, st, od):
    with _dist_pg(rank, ws, port) as dev:
        ps = _pstub(tp=ws, tpr=rank, ep=ws, epr=rank, cp=True)
        m = _mk_m(
            _Hy4M, st["cfg"], st["mw"], st["args"], dev, ep=ws, rk=rank, ps=ps, tpb=4
        )
        assert m.has_mtp_hidden_buffer()
        rl, pfxs, seqs, ptl = st["rl"], st["pfxs"], st["seqs"], st["ptl"]
        for bi, (pl, ptoks) in enumerate(zip(pfxs, ptl)):
            if pl > 0:
                pf, pp, pch, pi = _zigzag_cp([pl], [0], ws, rank, [ptoks.tolist()])
                mp_ = _pf_a([pl + 24], [0], pch.tolist(), 4, dev, bi * 10, cp=pi)
                _fwd(m, pf.to(dev), mp_, pp.to(dev))
        tr, p3r, chl, ci = _zigzag_cp(rl, pfxs, ws, rank, [s.tolist() for s in seqs])
        cnts = [p + s + 8 for p, s in zip(pfxs, rl)]
        mcp = _pf_a(cnts, pfxs, chl.tolist(), 4, dev, cp=ci)
        mr1 = _bpa([pfxs[1] + rl[1] + 8], 4, str(dev), 10)
        for tag, e in mcp.items():
            t1 = mr1[tag].kv_cache_kernel_block_id_device
            e.kv_cache_kernel_block_id_device[1, : t1.shape[1]] = t1[0]
            e.kv_cache_kernel_block_id[1] = e.kv_cache_kernel_block_id_device[1].cpu()
        ocp = m.forward(_fi(tr.to(dev), mcp, p3r.to(dev)))
        assert ocp.mtp_target_hidden_states is not None
        da = st["da"]
        dm = _mk_m(Hy4FlashDflyModel, st["dc"], st["dmw"], da, dev, ps=ps, tpb=4)
        t0, p0, ch0, i0 = _zigzag_cp([rl[0]], [0], ws, rank, [seqs[0].tolist()])
        md = _pf_a([rl[0] + 12], [0], ch0.tolist(), 4, dev, tags=_DTAGS, cp=i0)
        ff = st["ff"].to(dev, _BF)
        hc0, pad0 = int(ch0[0]) // 2, int(i0.prefill_qkv_padding_mask.shape[0])
        ppad = torch.cat([ff, ff.new_zeros(pad0 - rl[0], da.dim)], 0)
        pfi, pbi = rank * hc0, pad0 - (rank + 1) * hc0
        sh_h = torch.cat([ppad[pfi : pfi + hc0], ppad[pbi : pbi + hc0]], 0)
        _cm(dm, t0.to(dev), sh_h, md, p0.to(dev))
        w = dm.dfly_args.query_width
        mpr = _pf_a([rl[0] + 12], [rl[0]], [w], 4, dev, tags=_DTAGS, pre=False)
        pout = _pr(dm, _ptok(seqs[0][-1:], w, da.mask_token_id, dev), mpr)
        out = (
            ocp.hidden_states.cpu(),
            ci.prefill_qkv_restore_indice.clone(),
            pout.cpu(),
        )
        torch.save(out, f"{od}/r{rank}.pt")


def _w_shm_eng(rank, ws, port, ckpt_dir, st, od):
    im = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("gloo", init_method=im, rank=rank, world_size=ws)
    try:
        cfg = st["cfg"]
        cfg.ckpt_path = cfg.hy4_config["checkpoint_path"] = ckpt_dir
        ps = _pstub(ep=ws, epr=rank, dp=ws, dpr=rank, lr=rank, lw=ws)
        m = _mk_m(
            _Hy4M, cfg, st["mw"], st["args"], torch.device("cpu"), ep=ws, rk=rank, ps=ps
        )
        m.initialize(_nkv())
        y = m.transformer.blocks[1].engram(st["s"], st["ng"], st["m"])
        dist.barrier()
        torch.save((y.cpu(), glob.glob("/dev/shm/hy4_eng_*")), f"{od}/r{rank}.pt")
    finally:
        dist.destroy_process_group()


def _cg_dfly(m, ans, ids, hid, cpos, ow, pa, mut_fn, dev, ref_m=None):
    ow.prepare_cuda_graph(pa)

    def _wm():
        _cm(m, ids, hid, ans, cpos)
        _pr(m, ids, ans, cpos)
        if ref_m is not None:
            _cm(ref_m, ids, hid, ans, cpos)
            _pr(ref_m, ids, ans, cpos)

    gc_, cb = _cg(lambda: _cm(m, ids, hid, ans, cpos), warmup_fn=_wm)
    gp_, pb = _cg(lambda: _pr(m, ids, ans, cpos))
    mut_fn()
    ow.prepare_cuda_graph(pa)
    gc_.replay()
    gp_.replay()
    torch.cuda.synchronize(dev)
    _ac(cb, _cm(m, ids, hid, ans, cpos), rtol=1e-3, atol=1e-3)
    _ac(pb, _pr(m, ids, ans, cpos), rtol=1e-2, atol=1e-2)
    return cb, pb


_C = json.loads(
    '{"mtxt":{"hidden_size":16,"num_attention_heads":2,"num_key_value_heads":2,'
    '"q_lora_rank":8,"kv_lora_rank":6,"qk_nope_head_dim":4,"qk_rope_head_dim":4,'
    '"v_head_dim":6,"vocab_size":32,"max_position_embeddings":512,"n_routed_experts":4,'
    '"num_experts_per_tok":2,"moe_intermediate_size":6,"engram_layer_ids":[2],"hc_mult":2},'
    '"dmini":{"dim":32,"heads":4,"qk_nope":6,"qk_rope":4,"v_head":8,"q_lora_rank":16,'
    '"kv_lora_rank":12,"dense_inter_dim":24,"target_kv_layers":[0,1],'
    '"target_index_layers":[0,1],"target_index_topk":8},'
    '"hmini":{"n_layers":3,"layer_types":["indexed_attention","indexed_attention",'
    '"indexed_attention"],"indexer_types":["full","shared","full"],"mlp_layer_types":'
    '["dense","sparse","sparse"],"use_compressed_indexer":false,"sandwich_norm":false,'
    '"routed_expert_hidden":0,"sliding_window":0,"indexer_heads":4,"indexer_head_dim":8,'
    '"index_topk":3},"hhc":{"use_compressed_indexer":false,"sandwich_norm":false,'
    '"index_n_heads":4,"index_head_dim":8,"hc_magnitude":2.0,"image_token_id":7,'
    '"video_token_id":8,"layer_types":["deepseek_sparse_attention",'
    '"deepseek_sparse_attention","deepseek_sparse_attention"],"indexer_types":["full",'
    '"shared","full"],"rope_parameters":{"mrope_interleaved":true,"mrope_section":[1,1,0],'
    '"rope_theta":10000}},"fp8qa":{"vocab_size":64,"routed_expert_hidden":256,"hc_mult":2,'
    '"sliding_window":0,"indexer_types":["full"],"target_kv_layers":[0],'
    '"target_index_layers":[0],"target_index_topk":16},"tgt":{"dim":128,"heads":32,'
    '"swa_heads":32,"q_lora_rank":128,"qk_nope":128,"v_head":128,"dense_inter_dim":256,'
    '"moe_inter_dim":256,"sliding_window":16,"indexer_heads":4,"indexer_head_dim":128,'
    '"indexer_group_topk":2,"n_routed_experts":4,"n_activated_experts":2},"dbig":{'
    '"dim":128,"heads":32,"qk_nope":128,"qk_rope":64,"v_head":128,"q_lora_rank":128,'
    '"kv_lora_rank":512,"dense_inter_dim":256,"mrope_section":[12,10,10]},"fe2e":{'
    '"dim":128,"n_layers":3,"vocab_size":64,"heads":4,"swa_heads":4,"q_lora_rank":128,'
    '"kv_lora_rank":512,"qk_nope":192,"qk_rope":64,"v_head":256,"sliding_window":16,'
    '"mrope_section":[12,10,10],"indexer_heads":4,"indexer_head_dim":128,'
    '"indexer_group_topk":8,"indexer_compress_ratio":4,"n_routed_experts":4,'
    '"n_activated_experts":2,"engram_layer_ids":[],"mlp_layer_types":["dense","dense",'
    '"dense"]},"erep":{"dim":64,"n_layers":6,"vocab_size":64,"engram_layer_ids":[1,2,3],'
    '"engram_n_head_per_ngram":2,"engram_n_embed_per_ngram":16,"engram_pad_id":2,'
    '"engram_lookup_table_size":32,"hc_mult":2}}'
)


class Hy4FlashModelDescAndDflyTest(unittest.TestCase):
    def test_desc_wires_init_engram_fp8_release_and_dfly_cg(self):
        a = H._mini_args()
        cfg, mw = H.make_fake_model_config(a), H.make_fake_model_weights(a)
        mini = H.make_mini_hy4_config_dict(a.n_layers)
        mini["text_config"].update(cfg.hy4_config, **_C["mtxt"])
        mini["text_config"]["engram_layer_head_vocab_sizes"] = {2: [[3, 5], [7, 11]]}
        with tempfile.TemporaryDirectory() as tmp:
            open(f"{tmp}/config.json", "w").write(json.dumps(mini))
            h = Hy4Flash.__new__(Hy4Flash)
            h.model_config, h.max_generate_batch_size = Hy4Flash._create_config(tmp), 4
            h.parallelism_config = h.weight = h.moe_config = h.fmha_config = None
            h.hw_kernel_config = None
            h._create_python_model()
            self.assertIsInstance(h.py_model, _Hy4M)
            h.py_model._ckpt_path = tmp
            with self.assertRaises((AttributeError, KeyError, FileNotFoundError)):
                h.py_model.initialize(_nkv())

        m = _Hy4M(cfg, None, mw, max_generate_batch_size=4)
        ow = m.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        self.assertIsInstance(ow, hy4_m.Hy4FlashGraphOwner)
        self.assertTrue(
            m.supports_device_only_attention_metadata and m.initialize(_nkv())
        )
        self.assertTrue(
            ow.cuda_graph_uses_device_metadata and ow.skip_host_block_table_mirror_d2h
        )
        qb = m.transformer.blocks[1].attn.q_b
        self.assertEqual((qb.dtype, qb.shape[0]), (_BF, a.swa_heads * 8))
        self.assertEqual(qb.shape[1], a.q_lora_rank)
        self.assertIsNotNone(_fwd(m, _ri32(a.vocab_size, (1, 5))))
        m.kv_cache = _bpc(a, device="cpu")
        hd = _fwd(m, _ri32(a.vocab_size, (1, 7)), _pf_a([7], [0], [7], 3))
        self.assertEqual(tuple(hd.shape), (7, a.dim))
        self.assertTrue(bool(torch.isfinite(hd.float()).all()))
        m.kv_cache = object()
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_KV_CACHE"):
            _fwd(m, _ri32(a.vocab_size, (1, 5)), _pf_a([5], [0], [5], 3))

        ae = H._mini_args(engram_layer_ids=[1])
        ce = H.make_fake_model_config(ae)
        ce.ckpt_path = None
        me = _Hy4M(ce, None, H.make_fake_model_weights(ae), max_generate_batch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            H.write_fake_engram_ckpt(tmp, ae)
            me._ckpt_path = tmp
            self.assertTrue(me.initialize(_nkv()))
            self.assertEqual(me.transformer.blocks[1].engram.primes, [3, 5, 7, 11])
            me.kv_cache = _bpc(ae, device="cpu")
            oe = _fwd(me, _ri32(ae.vocab_size, (1, 6)), _pf_a([6], [0], [6], 3))
            self.assertTrue(torch.isfinite(oe.float()).all())

        a2 = H._mini_args(heads=4, swa_heads=2)
        c2, mw2 = H.make_fake_model_config(a2), H.make_fake_model_weights(a2)
        mt = _Hy4M(c2, _pstub(2, 1, 2, 1, 2, 1), mw2, max_generate_batch_size=4)
        self.assertEqual((mt.hy4_args.heads_for(0), mt.hy4_args.heads_for(1)), (2, 1))
        kern = torch.ones(2, 2 * a2.moe_inter_dim, a2.routed_expert_hidden, dtype=_F8)
        sc4 = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1).contiguous()
        lw = {}
        d_s = {Hy4W.hy4_moe_gate_up_w: kern, Hy4W.hy4_moe_gate_up_s: sc4}
        hy4_m._sparse_expert_weights(replace(a2, ep_size=2, ep_rank=1), d_s, lw)
        w1 = lw[W.moe_w1]
        self.assertTrue(bool((w1[0] == 3).all() and (w1[1] == 4).all()))
        d_bad = {
            Hy4W.hy4_moe_gate_up_w: kern,
            Hy4W.hy4_moe_gate_up_s: torch.ones(3, 1, 1),
        }
        with self.assertRaisesRegex(ValueError, "HY4_MOE_SCALE_ROWS"):
            hy4_m._sparse_expert_weights(replace(a2, ep_size=2, ep_rank=0), d_bad, {})
        for q8, gone in ((True, True), (False, False)):
            mw_ = H.make_fake_model_weights(a2, quant_fp8=q8)
            self.assertTrue(_Hy4M(c2, None, mw_, 4).initialize(_nkv()))
            self.assertEqual(Hy4W.hy4_moe_gate_up_w not in mw_.weights[1], gone)
        if _CUDA:
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import requant_weight_ue8m0

            dev = torch.device("cuda:0")
            wf = (torch.randn(2, 256, 128, device=dev) * 2.0).to(_F8)
            sc = torch.rand(2, 2, 1, device=dev) * 0.5 + 0.1
            qf, sf = requant_weight_ue8m0(wf, sc)
            qb, sb = requant_weight_ue8m0(wf.to(_BF), sc)
            self.assertTrue(_eq(qf, qb) and _eq(sf, sb))

    def test_dfly_init_protocol_round_and_cg(self):
        a = H.make_dfly_args(2, **_C["dmini"])
        cfg, mw = H.make_fake_dfly_model_config(a), H.make_fake_dfly_model_weights(a)
        m = Hy4FlashDflyModel(cfg, None, mw, max_generate_batch_size=4)
        self.assertTrue(m.initialize(_nkv()) and m.lm_head is not None)
        w = m.dfly_args.query_width
        self.assertEqual(_cm(m, None, None, None).shape[0], 0)
        z2w = torch.zeros(2 * w, dtype=_I32)
        self.assertEqual(tuple(_pr(m, z2w, None).shape), (2 * w, a.dim))
        with self.assertRaisesRegex(RuntimeError, "forward_propose or"):
            m.forward(_fi())
        kvc = _init_kv(m, m.dfly_args, 4, 32, "cpu")
        self.assertEqual(kvc.group_tags, ["hy_kv", "dfly_anchor"])
        da = lambda cs, ps, ls, ver=False, inc=True: _pf_a(
            cs, ps, ls, 4, tags=_DTAGS if inc else ("hy_kv",), pre=not ver, ver=ver
        )
        pl, anc_h, ids = 5, _rbf((5, a.dim)), _ri32(a.vocab_size, (5,))
        with self.assertRaisesRegex(RuntimeError, "HY4_DFLY_ATTENTION_INPUTS"):
            _cm(m, ids, anc_h, da([12], [0], [pl], inc=False))
        _cm(m, ids, anc_h, da([16], [0], [pl]))
        blk = _ptok(ids[-1:], w, a.mask_token_id, "cpu")
        self.assertEqual(tuple(_pr(m, blk, da([16], [pl], [w])).shape), (w, a.dim))
        vr, end2 = _rbf((w, a.dim)), pl + 1
        _cm(m, blk, vr, da([16], [pl], [w], ver=True))
        ar2 = da([16], [end2], [w])
        an = ar2["dfly_anchor"]
        rd = m._read_anchor_shards(kvc, an, _i64([pl]), graph_mode=False)
        _ac(rd[0], vr[0], rtol=0, atol=0)
        o2, wblk, i6 = _pr(m, blk, ar2), torch.cat([blk, blk]), torch.cat([ids[:3]] * 2)
        _cm(m, i6, _rbf((6, a.dim)), da([16, 16], [0, 0], [3, 3]))
        _cm(m, wblk, _rbf((2 * w, a.dim)), da([24, 24], [end2, 3], [w, w], ver=True))
        _ac(_pr(m, wblk, da([24, 24], [end2, 0], [w, w]))[:w], o2, rtol=1e-2, atol=1e-2)
        z0 = torch.zeros(0, dtype=_I32)
        self.assertEqual(_pr(m, z0, da([16, 16], [pl, pl], [w, w])).shape[0], 0)
        if not _CUDA:
            return
        dev, B = torch.device("cuda:0"), 4
        mg = _mk_m(
            Hy4FlashDflyModel,
            cfg,
            H.make_fake_dfly_model_weights(a, dev),
            a,
            dev,
            tpb=4,
            nb=96,
        )
        ow = mg.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        self.assertTrue(ow.support_cuda_graph() and ow.cuda_graph_uses_device_metadata)
        pd = _i32([0, 5, 9, 12], dev)
        ans = _cga(_bpa([24] * B, 4, str(dev), tags=_DTAGS), pd, pd, _i32([w] * B))
        pa = {"dfly_anchor": ans["dfly_anchor"], "hy_kv": ans["hy_kv"]}
        gids, ghid = _ri32(a.vocab_size, (B * w,), dev), _rbf((B * w, a.dim), dev=dev)
        gids[1], cpos = -3, _ri32(64, (3 * B * w,), dev)

        def _mut():
            pd.copy_(_i32([7, 6, 0, 14], dev))
            gids.copy_(_ri32(a.vocab_size, (B * w,), dev))
            ghid.copy_(_rbf((B * w, a.dim), dev=dev))
            cpos.copy_(_ri32(64, (3 * B * w,), dev))

        _cg_dfly(mg, ans, gids, ghid, cpos, ow, pa, _mut, dev)
        self.assertEqual(ow.replays, 2)

    def test_dynamic_graph_tags_token_indexer_and_fp8_qa_dfly(self):
        torch.manual_seed(21)
        a = H._mini_args(**_C["hmini"])
        cfg = H.make_fake_model_config(a, ckpt_path="")
        cfg.swiglu_limit, cfg.attn_config.sliding_window = a.swiglu_limit, 0
        cfg.attn_config.rope_config = SimpleNamespace(base=10000, index_factor=3)
        cfg.hy4_config.update(_C["hhc"])
        mw = H.make_fake_model_weights(a, False, fp8_attn=False)
        for lid in range(3):
            raw, nh = mw.weights[lid], a.heads_for(lid)
            for k in (
                Hy4W.hy4_post_proj_norm,
                Hy4W.hy4_post_fc2_norm,
                Hy4W.hy4_moe_norm,
            ):
                raw.pop(k, None)
            if lid > 0:
                raw[a.gate_key(lid)] = H._r(nh * a.v_head, a.dim).to(_F8)
                raw[a.o_key(lid)] = H._r(a.dim, nh * a.v_head).to(_F8)
                raw[Hy4W.hy4_gate_s] = raw[Hy4W.hy4_o_s] = torch.ones(1, 1) * 0.5
            if a.has_own_indexer(lid):
                raw[Hy4W.hy4_indexer_key_norm_b] = torch.zeros(8, dtype=_BF)
            else:
                for k in [k for k in raw if "indexer" in str(k)]:
                    raw.pop(k, None)
            if a.is_sparse_mlp(lid):
                e, mi, d = a.n_routed_experts, a.moe_inter_dim, a.dim
                raw[Hy4W.hy4_moe_gate_up_w] = H._r(e, 2 * mi, d).to(_F8)
                raw[Hy4W.hy4_moe_down_w] = H._r(e, d, mi).to(_F8)
                sc = torch.ones(e, 1, 1) * 0.25
                raw[Hy4W.hy4_moe_gate_up_s] = raw[Hy4W.hy4_moe_down_s] = sc
                raw.pop(Hy4W.hy4_routed_expert_down_w, None)
                raw.pop(Hy4W.hy4_routed_expert_up_w, None)

        self.assertEqual(hy4_m._active_graph_tags(a), ("hy_kv", "indexer_kv"))
        m = _Hy4M(cfg, None, mw, max_generate_batch_size=4)
        self.assertEqual(m.cuda_graph_engram_window_size(), 0)
        ow = m.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        ow.prepare_cuda_graph({"hy_kv": 1, "indexer_kv": 1})
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            ow.prepare_cuda_graph({"hy_kv": 1, "indexer_kv": 1, "swa_kv": 1})
        rs = {Hy4W.hy4_moe_gate_up_w: None, Hy4W.hy4_moe_gate_up_s: None}
        ba = replace(a, dim=6140, routed_expert_hidden=0, moe_inter_dim=2048)
        self.assertFalse(hy4_m._executor_usable(ba, rs))
        if _CUDA:
            from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm

            ga = replace(ba, dim=6144)
            self.assertEqual(hy4_m._executor_usable(ga, rs), has_deep_gemm())
        kvc = _init_kv(m, a, 4, 8, "cpu")
        g1 = [g.tag for g in kvc.get_layer_cache_groups(1)]
        self.assertEqual((kvc.group_tags, g1), (["hy_kv", "indexer_kv"], ["hy_kv"]))
        at = _pf_a([8], [0], [5], 4, tags=("hy_kv", "indexer_kv"))
        self.assertEqual(tuple(_fwd(m, _i32([1, 2, 3, 4, 5]), at).shape), (5, a.dim))
        for e in at.values():
            e.is_prefill, e.sequence_lengths = False, _i32([5])
        self.assertEqual(tuple(_fwd(m, _i32([6]), at).shape), (1, a.dim))

        blk0 = m.transformer.blocks[0]
        ixr = blk0.attn.indexer
        self.assertTrue(ixr is not None and ixr.is_token_indexer)
        with self.assertRaises(AttributeError):
            _ = ixr.topk_phys_indices
        for sl, kind in ((2, "dense"), (5, "logical")):
            cap = []
            pos = _pos3(0, sl, 1, "cpu").long()
            cb = lambda l, r, _c=cap: _c.append((l, r))
            sic = {"_dfly_capture": (frozenset({0}), cb)}
            xh = _rbf((1, sl, a.hc_mult, a.dim))
            oc_ = H.OracleKVCache()
            out, sh, _ = blk0._forward_step(xh, pos, oc_, step_index_cache=sic)
            self.assertTrue(bool(torch.isfinite(out.float()).all()))
            self.assertNotIn("topk_indices", ixr.__dict__)
            if kind == "dense":
                self.assertTrue(sh is None and cap == [(0, ("dense", None))])
            else:
                r_ = cap[0][1]
                got_r = (r_[0], tuple(r_[1].shape), r_[2])
                self.assertEqual(got_r, ("logical", (1, sl, a.index_topk), None))

        dev = torch.device("cuda:0") if _CUDA_NV else torch.device("cpu")
        cu_d = (512, 4, 512, 64, [16, 8, 8])
        d, nh, lr, hd, mr = cu_d if _CUDA_NV else (256, 2, 128, 32, [6, 5, 5])
        dks = (
            "dim heads swa_heads q_lora_rank kv_lora_rank qk_nope qk_rope "
            "v_head dense_inter_dim moe_inter_dim mrope_section"
        ).split()
        da = H.make_dfly_args(
            1,
            2,
            **_C["fp8qa"],
            **dict(zip(dks, (d, nh, nh, lr, lr, hd, hd, hd, d, d, mr))),
        )
        dc = H.make_fake_dfly_model_config(da, target_index_topk=16, max_seq_len=64)
        dc.attn_config.rope_config = SimpleNamespace(base=10000000, index_factor=3)
        dmw = H.make_fake_dfly_model_weights(da, str(dev), quant_fp8=True, scale=0.05)
        raw = dmw.weights[0]
        raw.pop(Hy4W.hy4_post_proj_norm, None)

        def _mk(r, c):
            if _CUDA_NV:
                from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                    per_block_cast_to_fp8 as _pb,
                )

                q, s = _pb(_rbf((r, c), 0.05, dev), use_ue8m0=False)
                return q, s.float().contiguous(), hy4_dfly_m._dequant_2d(q, s)
            q = H._r(r, c).to(dev, _F8)
            s = torch.rand((r + 127) // 128, (c + 127) // 128, device=dev) + 0.2
            return q, s, hy4_dfly_m._dequant_2d(q, s)

        raw[Hy4W.hy4_q_a_w], raw[Hy4W.hy4_dfly_q_a_s], qar = _mk(da.q_lora_rank, da.dim)
        kvr = da.kv_lora_rank + da.qk_rope
        raw[Hy4W.hy4_kv_a_w], raw[Hy4W.hy4_dfly_kv_a_s], kvar = _mk(kvr, da.dim)
        dm = Hy4FlashDflyModel(dc, None, dmw, max_generate_batch_size=4)
        self.assertTrue(dm.initialize(_nkv()))
        la = dm.draft.layers[0].attn
        self.assertIsNone(la.post_norm)
        if la._q_kv_a_fp8 is None:
            _ac(la.q_a, qar, rtol=0, atol=0)
            _ac(la.kv_a, kvar, rtol=0, atol=0)
        if _CUDA_NV:
            if attn_mod._attn_fp8_runtime_ok(dev):
                self.assertIsNotNone(la._q_kv_a_fp8)
            with torch.inference_mode():
                xh = _rbf((2, 3, 512), 0.3, dev)
                qr = torch.nn.functional.linear(xh, torch.cat([qar, kvar], 0))
                got = la._eval_q_kv_a(xh) if la._q_kv_a_fp8 is not None else qr
                self.assertGreater(_cos(got, qr), 0.995)
                oc = H.OracleKVCache()
                oc.latent[0] = _rbf((2, 8, 512), 0.1, dev)
                oc.rope[0] = _rbf((2, 8, 64), 0.1, dev)
                emb = dm.draft.embed_input_ids(_i64([[3, 7, 7], [4, 7, 7]], dev))
                pp = torch.arange(8, 11, dtype=_I64, device=dev).view(1, 3).expand(2, 3)
                dl = dm.draft.fusion.project(emb[:, 0, :], _rbf((2, 512), 0.3, dev))
                fq = dm.draft.forward_query(emb, pp, oc, slot0_fused_delta=dl)
                self.assertTrue(torch.isfinite(fq.float()).all())


def _wrap_mlp_spy(blocks, tl):
    saved = []
    for blk in blocks:
        orig, lid, oc = blk.mlp, blk.layer_id, type(blk.mlp)

        def _mk(fn, _l=lid):
            return lambda s, *a, **k: (tl.append(("mlp", _l)), fn(s, *a, **k))[1]

        ns = {"__call__": _mk(oc.__call__)}
        if "forward_prequant" in oc.__dict__:
            ns["forward_prequant"] = _mk(oc.forward_prequant)
        spy = oc.__new__(type("_MlpSpy", (oc,), ns))
        spy.__dict__ = orig.__dict__
        saved.append((blk, orig))
        blk.mlp = spy
    return saved


class Hy4FlashStageParallelTest(unittest.TestCase):
    @staticmethod
    def _free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    @staticmethod
    def _scale_w(mw, sc, kc_sc=None):
        sk = ("norm", "ln", "hc", "sink", "bias", "correction", "ape")
        ft = (_BF, torch.float16, torch.float32)
        for ld in mw.weights:
            for k, v in list(ld.items()):
                skip = any(t in str(k).lower() for t in sk)
                if torch.is_tensor(v) and v.dtype in ft and not skip:
                    if k not in (Hy4W.hy4_moe_gate_up_s, Hy4W.hy4_moe_down_s):
                        kvc = k in (Hy4W.hy4_kv_kc, Hy4W.hy4_kv_vc)
                        ld[k] = v * (kc_sc if kc_sc and kvc else sc)

    def _mk_target(self, dev, nl=2, tidx=(0, 1), topk=16, fp8=False, tpb=64, nb=20):
        kw = dict(_C["tgt"], n_layers=nl, index_topk=topk, fp8_kv_cache=fp8)
        kw["layer_types"] = ["indexed_attention"] * nl
        kw["mlp_layer_types"] = ["dense"] * nl
        ta = H.make_kernel_args(**kw)
        ta.indexer_types = ["full"] * nl
        ta.dfly_target_index_layers, ta.dfly_target_index_topk = tuple(tidx), topk
        tmw = H.make_fake_model_weights(ta, False)
        self._scale_w(tmw, 0.05)
        tcfg = H.make_fake_model_config(ta)
        tcfg.hy4_config["dfly_target_index_layer"] = list(tidx)
        tcfg.hy4_config["dfly_target_index_topk"] = topk
        tm = _mk_m(_Hy4M, tcfg, tmw, ta, dev)
        return ta, tcfg, tmw, tm, _init_kv(tm, ta, tpb, nb, dev)

    def _mk_dfly(self, dev, *, big=False, tl=(0, 1), topk=8, fp8=False, **kw):
        nhl, wsc, bs = kw.pop("nhl", None), kw.pop("wsc", 1.0), kw.pop("bs", 4)
        b = dict(_C["dbig" if big else "dmini"], **kw)
        b.update(target_kv_layers=list(tl), target_index_layers=list(tl))
        b.update(target_index_topk=topk, fp8_kv_cache=fp8)
        da = H.make_dfly_args(2, **b)
        dc = H.make_fake_dfly_model_config(da, target_index_topk=topk)
        if nhl is not None:
            dc.hy4_config["num_hidden_layers"] = nhl
        dmw = H.make_fake_dfly_model_weights(da)
        if wsc != 1.0:
            self._scale_w(dmw, wsc)
        return da, dc, dmw, _mk_m(Hy4FlashDflyModel, dc, dmw, da, dev, bs=bs)

    def _run_cp2_ep2(self, a, cfg, mw, da, dc, dmw, dev, lbl):
        rl, pfxs = [11, 7], [4, 2]
        ptl = [_ri32(a.vocab_size, (p,)) for p in pfxs]
        seqs = [_ri32(a.vocab_size, (s,)) for s in rl]
        rm, rhs = _mk_m(_Hy4M, cfg, mw, a, dev, tpb=4), []
        for bi, (pl, pt, sl, st) in enumerate(zip(pfxs, ptl, rl, seqs)):
            c, b0 = [pl + sl + 8], bi * 10
            _fwd(rm, pt.to(dev), _pf_a(c, [0], [pl], 4, dev, b0), _mrope(0, pl, dev))
            a2 = _pf_a(c, [pl], [sl], 4, dev, b0)
            rhs.append(_fwd(rm, st.to(dev), a2, _mrope(pl, sl, dev)).cpu())
        ref_full, ff = torch.cat(rhs, 0), _rbf((rl[0], da.dim))
        dr = _mk_m(Hy4FlashDflyModel, dc, dmw, da, dev, tpb=4)
        md = _pf_a([rl[0] + 12], [0], [rl[0]], 4, dev, tags=_DTAGS)
        _cm(dr, seqs[0].to(dev), ff.to(dev), md, _mrope(0, rl[0], dev))
        for e in md.values():
            e.is_prefill, e.prefix_lengths = False, _i32([rl[0]])
        ptk = _ptok(seqs[0][-1:], dr.dfly_args.query_width, da.mask_token_id, dev)
        rprop = _pr(dr, ptk, md).cpu()
        ks = "args cfg mw rl pfxs seqs ptl da dc dmw ff".split()
        st_d = dict(zip(ks, (a, cfg, mw, rl, pfxs, seqs, ptl, da, dc, dmw, ff)))
        with tempfile.TemporaryDirectory() as od:
            ar = (2, self._free_port(), st_d, od)
            mp.spawn(_w_cp_ep, args=ar, nprocs=2, join=True)
            o0 = torch.load(f"{od}/r0.pt", weights_only=False)
            o1 = torch.load(f"{od}/r1.pt", weights_only=False)
        gath, p0a = torch.cat([o0[0], o1[0]], 0), ((rl[0] + 3) // 4) * 4
        ix = torch.cat([torch.arange(rl[0]), torch.arange(p0a, p0a + rl[1])])
        cp_full = gath.index_select(0, o0[1][ix].long())
        self.assertGreater(_cos(cp_full, ref_full), 0.999, lbl)
        _ac(cp_full, ref_full, rtol=3e-2, atol=3e-2)
        _ac(o0[2], rprop, rtol=3e-2, atol=3e-2)
        _ac(o1[2], rprop, rtol=3e-2, atol=3e-2)

    def test_thread_parallelism_dfly_block7_graph_owner_and_cgroup_cap(self):
        a = H._mini_args(heads=4, swa_heads=2)
        cfg, mw = H.make_fake_model_config(a), H.make_fake_model_weights(a)
        mdp = _Hy4M(cfg, _pstub(ep=4, epr=2, dp=4, dpr=2), mw, 4)
        mcp = _Hy4M(cfg, _pstub(tp=4, tpr=3, ep=4, epr=3, cp=True), mw, 4)
        self.assertEqual((mdp.hy4_args.ep_size, mdp.hy4_args.dp_size), (4, 4))
        self.assertTrue(mcp.hy4_args.cp_enabled and mcp.has_mtp_hidden_buffer())
        bads = (
            _pstub(ep=2, dp=3),
            _pstub(atp=2, tp=2, ep=2, dp=2),
            _pstub(tp=4, ep=2, cp=True),
        )
        for bad in bads:
            with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_UNSUPPORTED"):
                _Hy4M(cfg, bad, mw)
        sh = _pstub(tp=4, ep=4, cp=True)
        sh.prefill_cp_config = SimpleNamespace(
            is_enabled=lambda: True, kv_cache_sharded=True
        )
        with self.assertRaisesRegex(ValueError, "HY4_CP_SHARDED_KV_UNSUPPORTED"):
            _Hy4M(cfg, sh, mw)
        fd = Hy4FlashDflyModel.__new__(Hy4FlashDflyModel)
        fd.dfly_args = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_CP_SHARDED_KV_UNSUPPORTED"):
            fd._thread_parallelism(sh)

        mini = H.make_mini_hy4_config_dict(4)["text_config"]
        mini.update(
            dfly_num_hidden_layers=2,
            dfly_target_kv_layers=[0, 1],
            dfly_target_index_layer=[0, 1],
            dfly_target_index_topk=2048,
            dfly_mask_token_id=120009,
            dfly_mtp_fusion="slot0",
            dfly_enable_hidden_correction=True,
            dfly_block_size=7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            open(f"{tmp}/config.json", "w").write(json.dumps(mini))
            dcfg = Hy4FlashDfly._create_config(tmp)
        qw = Hy4DflyArgs.from_model_config(dcfg).query_width
        self.assertEqual((dcfg.gen_num_per_cycle, qw), (6, 7))

        _, _, _, dm = self._mk_dfly(torch.device("cpu"))
        os_ = dm.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        os_.prepare_cuda_graph({"hy_kv": 1, "dfly_anchor": 1})
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            os_.prepare_cuda_graph({"hy_kv": 1, "dfly_anchor": 1, "swa_kv": 1})
        t4 = ("hy_kv", "indexer_kv", "swa_kv", "dfly_anchor")
        inp4 = PyModelInputs(attention_inputs={t: PyAttentionInputs() for t in t4})
        oa = dm.prepare_fmha_impl(inp4, is_cuda_graph=True)
        oa.prepare_cuda_graph({t: 1 for t in t4})
        with self.assertRaisesRegex(RuntimeError, "HY4_GRAPH_TAG_SET"):
            oa.prepare_cuda_graph({"hy_kv": 1, "dfly_anchor": 1})
        tm = _Hy4M(cfg, None, mw, max_generate_batch_size=4)
        for m in (dm, tm):
            self.assertTrue(
                m.eager_outputs_owned() and m.supports_native_bf16_lm_head()
            )
            self.assertFalse(m.needs_context_total_kv_length())
            self.assertFalse(m.needs_host_attention_mirrors())
        tm.hy4_args.cp_enabled = True
        self.assertFalse(tm.eager_outputs_owned())
        with tempfile.TemporaryDirectory() as tmp:
            pp, v2, v1 = f"{tmp}/mi", f"{tmp}/v2", f"{tmp}/v1"
            os.makedirs(v2)
            os.makedirs(v1)
            for p, txt in (
                (pp, "MemTotal: 2097152000 kB\nMemAvailable: 1572864000 kB\n"),
                (f"{v2}/memory.max", str(800 << 30)),
                (f"{v2}/memory.current", str(200 << 30)),
                (f"{v2}/memory.stat", f"inactive_file {20 << 30}\n"),
                (f"{v1}/memory.limit_in_bytes", str(400 << 30)),
                (f"{v1}/memory.usage_in_bytes", str(150 << 30)),
                (f"{v1}/memory.stat", f"total_inactive_file {10 << 30}\n"),
            ):
                open(p, "w").write(txt)
            rfn = hy4_m._read_host_mem_available_bytes
            self.assertEqual(rfn(pp, v2, v1), 620 << 30)
            self.assertEqual(rfn(pp, f"{tmp}/no", v1), 260 << 30)
        if _CUDA_NV:
            dev = torch.device("cuda:0")
            dfly_kernels._TARGET_TOPK_BUSES.pop(0, None)
            try:
                da2, _, _, d2 = self._mk_dfly(dev, big=True, topk=16, bs=1024)
                self.assertEqual(d2._bus_max_batch(), 128)
                d2.prepare_target_topk_bus(max_n_blocks=70423)
                gbus = dfly_kernels.get_registered_target_topk_bus
                bus = gbus(dev)
                self.assertEqual((bus.max_n_blocks, bus.max_b), (70423, 128))
                dkv = _init_kv(d2, da2, 64, 20, dev)
                r1, bp = d2._topk_ring, bus.pending_topk.data_ptr()
                bus.frozen = r1.frozen = True
                self.assertTrue(d2.initialize(SimpleNamespace(kv_cache=dkv)))
                self.assertIs(d2._topk_ring, r1)
                self.assertEqual(gbus(dev).pending_topk.data_ptr(), bp)
            finally:
                dfly_kernels._TARGET_TOPK_BUSES.pop(0, None)

    @unittest.skipUnless(_CUDA and torch.cuda.device_count() >= 2, "Need >=2 GPUs")
    def test_2gpu_dp_ep_and_cp_ep_parity(self):
        torch.manual_seed(404)
        a = H._mini_args(heads=4, swa_heads=2, n_routed_experts=4)
        cfg, mw = H.make_fake_model_config(a), H.make_fake_model_weights(a, False)
        pt, dt, dev0 = _i32([1, 2, 3, 4, 5, 6]), _i32([7, 8]), torch.device("cuda:0")
        rm = _mk_m(_Hy4M, cfg, mw, a, dev0, tpb=4)
        for ri in range(2):
            _fwd(rm, pt.to(dev0), _pf_a([14], [0], [6], 4, dev0, ri * 6))
        at2 = _sa(_bpa([14, 14], 4, str(dev0)), sl=_i32([6, 6]))
        rb2 = _fwd(rm, dt.to(dev0), at2).cpu()
        with tempfile.TemporaryDirectory() as od:
            st_d = dict(args=a, cfg=cfg, mw=mw, pt=pt, dt=dt)
            ar = (2, self._free_port(), st_d, od)
            mp.spawn(_w_dp_ep_cg, args=ar, nprocs=2, join=True)
            r0, r1 = (torch.load(f"{od}/r{r}.pt", weights_only=False) for r in (0, 1))
        _ac(r0[0], rb2, rtol=1e-2, atol=1e-2)
        self.assertEqual(tuple(r1[0].shape), (0, a.dim))
        _ac(r0[1], rb2, rtol=1e-2, atol=1e-2)
        _ac(r1[1], rb2[:1], rtol=1e-2, atol=1e-2)
        torch.manual_seed(505)
        da, dc, dmw, _ = self._mk_dfly(dev0)
        mw2 = H.make_fake_model_weights(a, False)
        self._run_cp2_ep2(a, cfg, mw2, da, dc, dmw, dev0, "CP2+EP2")

    def test_engram_shm_shared_and_numa_replicas(self):
        oag = dist.all_gather_object

        def _nag(ol, o, *r, **k):
            t3 = type(o) is tuple and len(o) == 3 and type(o[2]) is int
            return oag(ol, (o[0], o[1], int(o[1])) if t3 else o, *r, **k)

        for seed, numa in ((606, False), (607, True)):
            torch.manual_seed(seed)
            a = H._mini_args(
                heads=4, swa_heads=2, engram_layer_ids=[1], engram_fp8_embedding=True
            )
            cfg, mw = H.make_fake_model_config(a), H.make_fake_model_weights(a, False)
            with tempfile.TemporaryDirectory() as td:
                ck, od = f"{td}/ck", f"{td}/od"
                os.makedirs(ck)
                os.makedirs(od)
                H.write_fake_engram_ckpt(ck, a, 2)
                ng = torch.randint(0, a.vocab_size, (1, 4, a.engram_max_ngram))
                s_ = _rbf((1, 4, a.hc_mult, a.dim), 1.0)
                st = {"args": a, "cfg": cfg, "mw": mw, "s": s_, "ng": ng}
                st["m"] = torch.ones(1, 4, dtype=torch.bool)
                ctx = (
                    patch.object(dist, "all_gather_object", side_effect=_nag)
                    if numa
                    else contextlib.nullcontext()
                )
                with ctx:
                    ar = (2, self._free_port(), ck, st, od)
                    mp.spawn(_w_shm_eng, args=ar, nprocs=2, join=True)
                r0 = torch.load(f"{od}/r0.pt", weights_only=False)
                r1 = torch.load(f"{od}/r1.pt", weights_only=False)
            _ac(r0[0], r1[0], rtol=0, atol=0)
            self.assertEqual((r0[1], r1[1]), ([], []))

    @unittest.skipUnless(_CUDA, "CUDA not available")
    def test_repeated_init_verify_routing_cache_store_and_evicted_anchor_cg(self):
        dev = torch.device("cuda:0")
        torch.manual_seed(707)
        a = H._mini_args(
            heads=4, swa_heads=2, n_routed_experts=4, n_activated_experts=2
        )
        cfg, mw = H.make_fake_model_config(a), H.make_fake_model_weights(a, True)
        m = _mk_m(_Hy4M, cfg, mw, a, dev)
        self.assertTrue(m.initialize(_nkv()))
        tref = m.transformer
        self.assertNotIn(Hy4W.hy4_q_b_w, m.weight.weights[1])
        wo = _fwd(m, _i32([1, 2], dev))
        self.assertEqual((tuple(wo.shape), int((wo != 0).sum())), ((2, a.dim), 0))
        kvr = _init_kv(m, a, 4, 48, dev)
        self.assertIs(m.transformer, tref)

        da, _, _, dm = self._mk_dfly(dev)
        self.assertTrue(dm.initialize(_nkv()))
        dref = dm.draft
        _init_kv(dm, dm.dfly_args, 4, 24, dev)
        self.assertIs(dm.draft, dref)

        writes, tl = [], []

        def _rec(cs, lk):
            k = (int(lk.layer_id), str(lk.tag))
            writes.append(k)
            tl.append(("store", *k))

        wr, csi = SimpleNamespace(write=_rec), SimpleNamespace(tag="mock_pd")

        def _chk_cs(blocks, kvo, nl, raw_a, run_pf, run_ver):
            writes.clear()
            tl.clear()
            saved = _wrap_mlp_spy(blocks, tl)
            run_pf(_sa(raw_a, pfx=_i32([0]), ln=_i32([4]), pre=True, csi=csi, csw=wr))
            exp = [
                (int(c.layer_id), str(c.tag))
                for l in range(nl)
                for c in kvo.get_layer_cache_groups(l)
            ]
            self.assertEqual(writes, exp)
            for l in range(nl):
                si = [i for i, ev in enumerate(tl) if ev[0] == "store" and ev[1] == l]
                self.assertTrue(si and max(si) < tl.index(("mlp", l)))
            for blk, orig in saved:
                blk.mlp = orig
            writes.clear()
            va = _sa(raw_a, pfx=_i32([4]), ln=_i32([2]), pre=True, ver=True)
            for e in va.values():
                e.cache_store_inputs, e.cache_store_writer = csi, wr
            run_ver(va)
            self.assertEqual(writes, [])

        id4, id2 = _i32([1, 2, 3, 4], dev), _i32([5, 6], dev)
        at1, at2 = _bpa([8], 4, str(dev)), _bpa([8], 4, str(dev), tags=_DTAGS)
        h4, h2 = _rbf((4, da.dim), dev=dev), _rbf((2, da.dim), dev=dev)
        f1, f2 = (lambda x: _fwd(m, id4, x)), (lambda x: _fwd(m, id2, x))
        _chk_cs(m.transformer.blocks, kvr, a.n_layers, at1, f1, f2)
        g1 = lambda x: _cm(dm, id4, h4, x, _mrope(0, 4, dev))
        _chk_cs(
            dm.draft.layers,
            dm.kv_cache,
            da.n_layers,
            at2,
            g1,
            lambda x: _cm(dm, id2, h2, x),
        )

        m.hy4_args.cp_enabled = True
        for b in range(4):
            fa = _pf_a([8], [0], [2], 4, dev, b * 4)
            hy4_paged.paged_forward(m, _fi(_i32([1, 2], dev), fa))
        mver = _pf_a([8] * 4, [2] * 4, [3] * 4, 4, dev, pre=True, ver=True)
        for e in mver.values():
            for b in range(4):
                td = _i32([b * 4, b * 4 + 1], dev)
                e.kv_cache_kernel_block_id_device[b, :2] = td
                e.kv_cache_kernel_block_id[b, :2] = td.cpu()
        vo = m.forward(_fi(torch.arange(12, dtype=_I32, device=dev), mver))
        ok = tuple(vo.hidden_states.shape) == (12, a.dim)
        self.assertTrue(ok and vo.mtp_target_hidden_states is None)

        seq, slen = 128, 2048
        da2, dc2, mwc, mev = self._mk_dfly(dev, anchor_shard_elems=64, bs=2)
        mref = _mk_m(Hy4FlashDflyModel, dc2, mwc, da2, dev, bs=2)
        for dm_ in (mev, mref):
            _init_kv(dm_, dm_.dfly_args, seq, 24, dev)
        hyt = torch.arange(slen // seq + 1, dtype=_I32, device=dev)[None]
        aev = torch.full_like(hyt, -1)
        aev[0, -3:] = _i32([1, 2, 3], dev)

        def _mka(at, st, ln, pf=False, ver=False, cg=False):
            p = st if torch.is_tensor(st) else _i32([st], dev)
            l = _i32([ln])
            mk = lambda tb: H._FakeAttn(tb, tb.cpu(), pf, ver, cg, False, l, None, p, p)
            return {"hy_kv": mk(hyt), "dfly_anchor": mk(at)}

        pt, pf = _ri32(da2.vocab_size, (slen,), dev), _rbf((slen, da2.dim), 0.1, dev)
        _cm(mev, pt, pf, _mka(aev, 0, slen, True))
        _cm(mref, pt, pf, _mka(hyt.clone(), 0, slen, True))
        w = da2.query_width
        vi, vh = _ri32(da2.vocab_size, (w,), dev), _rbf((w, da2.dim), 0.1, dev)
        cpos, pd = _mrope(slen, w, dev), _i32([slen], dev)
        cga = _mka(aev, pd, w, ver=True, cg=True)
        step = lambda: (_cm(mev, vi, vh, cga, cpos), _pr(mev, vi, cga, cpos))[1]
        g, pev = _cg(step, warmup_fn=step)
        for rb in (slen - 2, slen + 2):
            pd.fill_(rb)
            vi.copy_(_ri32(da2.vocab_size, (w,), dev))
            vh.copy_(_rbf((w, da2.dim), 0.1, dev))
            g.replay()
            torch.cuda.synchronize(dev)
            ra = _mka(hyt.clone(), rb, w, ver=True, cg=True)
            _cm(mref, vi, vh, ra, cpos)
            _ac(pev, _pr(mref, vi, ra, cpos), rtol=2e-2, atol=2e-2)
        ae_ = da2.anchor_shard_elems
        a3d = torch.zeros((4, seq, ae_), dtype=_BF, device=dev)
        ns = lambda b: SimpleNamespace(
            layer_id=0, tag="dfly_anchor", seq_size_per_block=seq, kv_cache_base=b
        )
        cpm = hy4_dfly_m._CachedPoolMeta
        dp = cpm("dfly_anchor", ns(a3d), ae_, build_3d=False)
        self.assertEqual(
            (dp.n_blocks, dp.row, dp.flat.data_ptr()), (4, seq * ae_, a3d.data_ptr())
        )
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_LAYOUT"):
            cpm("dfly_anchor", ns(a3d.transpose(1, 2)), ae_, build_3d=False)

    @unittest.skipUnless(_CUDA, "CUDA unavailable")
    def test_fp8_kv_end_to_end_target_dfly_and_cp_parity(self):
        dev, tpb, B, Sp = torch.device("cuda:0"), 64, 2, 10
        torch.manual_seed(619)
        ab = _C["fe2e"]
        af8 = H._mini_args(**ab, fp8_kv_cache=True)
        abf = H._mini_args(**ab, fp8_kv_cache=False)
        mw = H.make_fake_model_weights(af8, False)
        self._scale_w(mw, 0.05, 0.025)
        cf8, cbf = H.make_fake_model_config(af8), H.make_fake_model_config(abf)
        mf8, mbf = _mk_m(_Hy4M, cf8, mw, af8, dev), _mk_m(_Hy4M, cbf, mw, abf, dev)
        kv8, kvb = _init_kv(mf8, af8, tpb, 16, dev), _init_kv(mbf, abf, tpb, 16, dev)
        b8, bb = _hy_g(kv8, 0).kv_cache_base.nbytes, _hy_g(kvb, 0).kv_cache_base.nbytes
        self.assertEqual((b8, bb), (16 * tpb * 656, 16 * tpb * 1152))

        at_pf = _pf_a([64, 64], [0, 0], [Sp, Sp], tpb, dev)
        pfin = _fi(_ri32(af8.vocab_size, (B * Sp,), dev), at_pf, _mrope(0, Sp, dev, B))
        o8p, obp = mf8.forward(pfin).hidden_states, mbf.forward(pfin).hidden_states
        self.assertGreater(_cos(o8p, obp), 0.997)
        diff = (o8p.float() - obp.float()).norm()
        self.assertLess(float(diff / max(float(obp.float().norm()), 1e-6)), 0.08)

        ot = mf8.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        sh, sp1 = _i32([Sp, Sp]), _i32([Sp + 1, Sp + 1], dev)
        ra = _bpa([64, 64], tpb, str(dev))
        mdec = _sa(ra, ln=_i32([1, 1]), sl=sh, sp1=sp1, cg=True)
        td = _ri32(af8.vocab_size, (B,), dev)
        din = _fi(td, mdec)
        ot.prepare_cuda_graph(mdec)
        wm = lambda: (mf8.forward(din), mbf.forward(din))
        gt, cgo = _cg(lambda: mf8.forward(din).hidden_states, warmup_fn=wm)
        sh.fill_(Sp + 1)
        sp1.fill_(Sp + 2)
        td.copy_(_ri32(af8.vocab_size, (B,), dev))
        ot.prepare_cuda_graph(mdec)
        gt.replay()
        torch.cuda.synchronize(dev)
        _ac(cgo, mf8.forward(din).hidden_states, rtol=1e-3, atol=1e-3)
        self.assertGreater(_cos(cgo, mbf.forward(din).hidden_states), 0.997)

        dk = dict(big=True, heads=4, qk_nope=192, v_head=256, fp8=True)
        da8, dc8, dmw, _ = self._mk_dfly(dev, **dk)
        self._scale_w(dmw, 0.05, 0.025)
        dab = replace(da8, fp8_kv_cache=False)
        dcb = H.make_fake_dfly_model_config(dab)
        dm8 = _mk_m(Hy4FlashDflyModel, dc8, dmw, da8, dev, tpb=tpb, nb=16)
        dmb = _mk_m(Hy4FlashDflyModel, dcb, dmw, dab, dev, tpb=tpb, nb=16)
        self.assertEqual(_hy_g(dm8.kv_cache, 0).kv_cache_base.dtype, torch.uint8)
        wd, dph = dm8.dfly_args.query_width, _i32([6, 8])
        dpd = dph.to(dev)
        md = _cga(_bpa([64, 64], tpb, str(dev), tags=_DTAGS), dph, dpd, _i32([wd, wd]))
        dids = _ri32(da8.vocab_size, (B * wd,), dev)
        dhid = _rbf((B * wd, da8.dim), dev=dev)
        od = dm8.prepare_fmha_impl(_fi(), is_cuda_graph=True)

        def _mut():
            dph.copy_(_i32([10, 12]))
            dpd.copy_(dph.to(dev))
            dids.copy_(_ri32(da8.vocab_size, (B * wd,), dev))
            dhid.copy_(_rbf((B * wd, da8.dim), dev=dev))

        dcb_, dpb = _cg_dfly(dm8, md, dids, dhid, None, od, md, _mut, dev, dmb)
        self.assertGreater(_cos(dcb_, _cm(dmb, dids, dhid, md)), 0.997)
        self.assertGreater(_cos(dpb, _pr(dmb, dids, md)), 0.997)
        if torch.cuda.device_count() >= 2:
            self._run_cp2_ep2(af8, cf8, mw, da8, dc8, dmw, dev, "FP8 CP2+EP2")

    @unittest.skipUnless(_CUDA_NV, "CUDA non-HIP required")
    def test_target_to_draft_topk_sharing_and_shared_target_hy_kv(self):
        if flash_mla_decode._probe_unpatched_native_sparse() is None:
            self.skipTest("native flash_mla_sparse_fwd required")
        dev, tpb, B, topk, Sp = torch.device("cuda:0"), 64, 2, 16, 32
        torch.manual_seed(2027)
        ta, _, _, tm, tkv0 = self._mk_target(dev, 2, [0, 1], topk, tpb=tpb)
        da, dc, dmw, dm = self._mk_dfly(dev, big=True, tl=[0, 1], topk=topk, wsc=0.05)
        dkv = _init_kv(dm, da, tpb, 20, dev)
        self.assertIsNotNone(dm._topk_ring)
        tt = _bpa([128, 128], tpb, str(dev), tags=("hy_kv", "indexer_kv"))
        dt = _bpa([128, 128], tpb, str(dev), tags=_DTAGS)
        pz, pl = _i32([0]), _i32([Sp])
        for b in range(B):
            pids, ppos = _ri32(ta.vocab_size, (Sp,), dev), _mrope(0, Sp, dev)
            to = _fwd(tm, pids, _pfa(tt, b, pz, pl), ppos)
            dmb = _pfa(dt, b, pz, pl)
            _cm(dm, pids, to, dmb, ppos)

        wd, ent = da.query_width, da.kv_lora_rank + da.qk_rope
        hyc = dt["hy_kv"].kv_cache_kernel_block_id
        rkv = lambda kv, l, b, s, n: _hy_sl(kv, hyc, l, b, s, n, tpb, ent)
        vph, vlh = _i32([Sp, Sp]), _i32([wd, wd])
        vpd = vph.to(dev)
        ts, ds = _cga(tt, vph, vpd, vlh), _cga(dt, vph, vpd, vlh)
        ot = tm.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        od = dm.prepare_fmha_impl(_fi(), is_cuda_graph=True)
        ot.prepare_cuda_graph(ts)
        od.prepare_cuda_graph(ds)

        m3 = [da.mask_token_id] * 3
        _pr(dm, _i32([[1] + m3, [2] + m3], dev).reshape(-1), ds)
        sl0 = [rkv(dkv, 0, b, Sp + 1, wd - 1) for b in range(B)]
        vids = (_ri32(ta.vocab_size, (B * wd,), dev) % 64) + 3
        pv = _mrope(Sp, wd, dev)
        pvb = pv.view(1, wd * 3).expand(B, -1).reshape(-1).contiguous()
        tvh = _fwd(tm, vids, ts, pvb)
        self.assertEqual(tuple(_cm(dm, None, tvh, ds).shape), (B * wd, da.dim))
        t_rows = _hy_sl(
            tkv0, tt["hy_kv"].kv_cache_kernel_block_id, 0, 0, Sp + 1, wd - 1, tpb, ent
        )
        _ac(rkv(dkv, 0, 0, Sp + 1, wd - 1), t_rows, rtol=0, atol=0)
        self.assertFalse(torch.equal(sl0[0], t_rows))

        tvh = _fwd(tm, vids, ts, pvb)
        bus = dfly_kernels.get_registered_target_topk_bus(dev)
        self.assertEqual(int(bus.pending_valid_dev.item()), 1)
        esnap = bus.pending_topk[:, :B, :wd, :].clone()
        rn = "direct_dfly_reuse_paged_flash_mla"
        spy_p = patch.object(flash_mla_decode, rn, wraps=flash_mla_decode.__dict__[rn])
        with spy_p as sc:
            cout = _cm(dm, vids, tvh, ds, pvb)
            self.assertEqual(sc.call_count, 0)
        self.assertEqual(int(bus.pending_valid_dev.item()), 0)
        _ac(cout, tvh.reshape(-1, da.dim), rtol=0, atol=0)
        for b in range(B):
            g0 = rkv(dkv, 0, b, Sp, wd)
            t_b = _hy_sl(
                tkv0, tt["hy_kv"].kv_cache_kernel_block_id, 0, b, Sp, wd, tpb, ent
            )
            _ac(g0, t_b, rtol=0, atol=0)
            self.assertGreater(float((g0[1:] - sl0[b]).abs().max()), 0.1)

        pph = _i32([Sp + 2, Sp + 4])
        ppd = pph.to(dev)
        ps = _cga(dt, pph, ppd, vlh)
        od.prepare_cuda_graph(ps)
        pids = _i32([[5] + m3, [6] + m3], dev).reshape(-1)
        with spy_p as sp:
            pout = _pr(dm, pids, ps)
            self.assertEqual(sp.call_count, da.n_layers)
        anc_d = dt["dfly_anchor"].kv_cache_kernel_block_id_device
        lfn = dfly_kernels.lookup_dfly_history_snapshots
        gr = lfn(dm._topk_ring, dev, ppd.long(), anc_d, tpb, 20)
        _ac(gr[:, 0], esnap[:, 0, 1], rtol=0, atol=0)
        _ac(gr[:, 1], esnap[:, 1, 3], rtol=0, atol=0)

        ot.prepare_cuda_graph(ts)
        od.prepare_cuda_graph(ds)
        tc_fn = lambda: _cm(dm, vids, _fwd(tm, vids, ts), ds)
        cgc, _ = _cg(tc_fn)
        od.prepare_cuda_graph(ps)
        cgpo = torch.empty_like(pout)
        cgp, _ = _cg(lambda: cgpo.copy_(_pr(dm, pids, ps)))
        vph.copy_(_i32([Sp + 4, Sp + 4]))
        vpd.copy_(vph.to(dev))
        pph.copy_(_i32([Sp + 6, Sp + 8]))
        ppd.copy_(pph.to(dev))
        vids.copy_((_ri32(ta.vocab_size, (B * wd,), dev) % 64) + 17)
        ot.prepare_cuda_graph(ts)
        od.prepare_cuda_graph(ds)
        cgc.replay()
        torch.cuda.synchronize(dev)
        cgl0 = [rkv(dkv, 0, b, Sp + 4, wd) for b in range(B)]
        tc_fn()
        for b in range(B):
            _ac(cgl0[b], rkv(dkv, 0, b, Sp + 4, wd), rtol=1e-3, atol=1e-3)
        od.prepare_cuda_graph(ps)
        cgp.replay()
        torch.cuda.synchronize(dev)
        _ac(cgpo, _pr(dm, pids, ps), rtol=1e-3, atol=1e-3)

        for fp8 in (False, True):
            ta2, _, _, tm2, tkv = self._mk_target(dev, 4, [1, 3], topk, fp8, tpb)
            dk2 = dict(big=True, tl=[1, 3], topk=topk, fp8=fp8, nhl=4, wsc=0.05)
            da2, _, _, dm2 = self._mk_dfly(dev, **dk2)
            down = _bpc(da2, tpb, 20, str(dev))

            def _chk_ro(fn):
                sn = [_hy_g(tkv, l).kv_cache_base.clone() for l in (1, 3)]
                fn()
                for l, s in zip((1, 3), sn):
                    _ac(_hy_g(tkv, l).kv_cache_base, s, rtol=0, atol=0)

            def _u8(t):
                return t.view(torch.uint8)

            def _chk_draft_rows(dtab, ttab, b, st, cnt):
                ent = 656 if fp8 else 576
                for dl, tl_ in enumerate((1, 3)):
                    d_rows = _hy_sl(down, dtab, dl, b, st, cnt, tpb, ent)
                    t_rows = _hy_sl(tkv, ttab, tl_, b, st, cnt, tpb, ent)
                    self.assertTrue(_eq(_u8(d_rows), _u8(t_rows)))

            # The draft owns an independent hy_kv pool (own block ids); the
            # Target publishes its step table and the commit copies the rows.
            self.assertTrue(dm2.initialize(SimpleNamespace(kv_cache=down)))
            t3 = ("hy_kv", "indexer_kv", "dfly_anchor")
            tbl = _bpa([128, 128], tpb, str(dev), tags=t3)
            dtbl = _bpa([128, 128], tpb, str(dev), first_block=8, tags=_DTAGS)
            ttab = tbl["hy_kv"].kv_cache_kernel_block_id_device
            dtab = dtbl["hy_kv"].kv_cache_kernel_block_id_device
            touts = []
            for b in range(B):
                p_i, p_p = _ri32(ta2.vocab_size, (Sp,), dev), _mrope(0, Sp, dev)
                to = _fwd(tm2, p_i, _pfa(tbl, b, pz, pl, t3[:2]), p_p)
                touts.append(to)
                _chk_ro(lambda: _cm(dm2, p_i, to, _pfa(dtbl, b, pz, pl, _DTAGS), p_p))
                _chk_draft_rows(dtab, ttab, b, 0, Sp)
            pph2 = _i32([Sp, Sp])
            ppd2 = pph2.to(dev)
            ds2 = _cga(dtbl, pph2, ppd2, vlh, _DTAGS)
            dm2.prepare_fmha_impl(_fi(), is_cuda_graph=True).prepare_cuda_graph(ds2)
            pids2 = _i32([[3] + m3, [5] + m3], dev).reshape(-1)
            oe = _pr(dm2, pids2, ds2)
            cgo = torch.empty_like(oe)
            cg, _ = _cg(lambda: cgo.copy_(_pr(dm2, pids2, ds2)))
            cg.replay()
            torch.cuda.synchronize(dev)
            _ac(cgo, oe, rtol=1e-3, atol=1e-3)
            cg.reset()
            oc, thy = H.OracleKVCache(), ttab
            sz, ep = torch.zeros(B, dtype=_I64, device=dev), _i64([Sp] * B, dev)
            for dl, tl_ in enumerate((1, 3)):
                lp = hy4_paged._LayerPool(
                    "hy_kv", _hy_g(tkv, tl_), thy, 656 if fp8 else 576
                )
                hk = lp.read(sz, ep, Sp, validate=False)
                if hk.dtype == torch.uint8:
                    hk = paged_kernels.unpack_mla_kv_fp8(hk)
                r = da2.kv_lora_rank
                oc.latent[dl], oc.rope[dl] = hk[..., :r].clone(), hk[..., r:].clone()
            hsnap = dm2._lookup_topk_snapshots(ds2["dfly_anchor"], ppd2.long(), B, dev)
            ap = torch.arange(Sp, Sp + wd, dtype=_I64, device=dev)
            pos_o = torch.stack([ap, ap + 1, ap + 2], 0)[:, None].expand(3, B, wd)
            with torch.inference_mode():
                oe_ = dm2._clamp_embed(pids2.view(B, wd))
                th0 = torch.stack([touts[b][-1] for b in range(B)])
                s0d = dm2.draft.fusion.project(oe_[:, 0, :], th0)
                oh = dm2.draft.forward_query(
                    oe_,
                    pos_o.contiguous(),
                    oc,
                    history_snapshots=hsnap,
                    slot0_fused_delta=s0d,
                )
            self.assertGreater(_cos(oe, oh), 0.995 if not fp8 else 0.985)
            _fwd(tm2, pids2, _cga(tbl, pph2, ppd2, vlh, t3[:2]))
            _chk_ro(lambda: _cm(dm2, pids2, _rbf((B * wd, da2.dim), dev=dev), ds2))
            for b in range(B):
                _chk_draft_rows(dtab, ttab, b, Sp, wd)


class Hy4FlashEngramRepeatAndOverlapTest(unittest.TestCase):
    def test_engram_repeat_non_shm_and_share_shm(self):
        def _teq(a, b):
            return (
                _eq(a.view(torch.uint8), b.view(torch.uint8))
                if a.dtype == _F8
                else _eq(a, b)
            )

        hvs = {2: [[5, 7], [11, 13]], 3: [[7, 11], [13, 17]], 4: [[3, 5], [7, 7]]}
        kw = dict(_C["erep"], engram_head_vocab_sizes=hvs)
        kw["layer_types"] = ["indexed_attention"] * 6
        kw["mlp_layer_types"] = ["dense"] + ["sparse"] * 5
        args = Hy4Args(**kw)
        pat = f"/dev/shm/hy4_eng_{os.getpid()}_*"
        cln = lambda: [os.unlink(p) for p in glob.glob(pat) if os.path.exists(p)]
        self.addCleanup(cln)
        with tempfile.TemporaryDirectory() as tmp:
            wmap, bf = {}, lambda shp, v: torch.full(shp, v, dtype=_BF)
            for lid in (1, 2, 3):
                pfx = f"model.layers.{lid}.engram_layer."
                rows = sum(args.engram_head_vocab_flat(lid))
                off = 1.0 if lid == 1 else 900.0
                emb = (torch.arange(rows * 8).float().reshape(rows, 8) + off).to(_BF)
                t = {
                    f"{pfx}multi_head_embedding.embedding.weight": emb,
                    f"{pfx}lookup_table": torch.arange(32, dtype=_I32),
                    f"{pfx}value_proj.weight": bf((64, 32), 0.5),
                    f"{pfx}value_proj.bias": bf((64,), 0.0),
                    f"{pfx}unified_pre_gamma": bf((64,), 1.0),
                }
                for h in range(4):
                    t[f"{pfx}lookup_per_head_norms.{h}.weight"] = bf((8,), 1.0)
                for c in range(2):
                    t[f"{pfx}key_projs.{c}.weight"] = bf((64, 32), 0.25)
                    t[f"{pfx}key_projs.{c}.bias"] = bf((64,), 0.0)
                    t[f"{pfx}norm_key.{c}.weight"] = bf((64,), 1.0)
                    t[f"{pfx}norm_query.{c}.weight"] = bf((64,), 1.0)
                    t[f"{pfx}unified_per_hc_scales.{c}"] = bf((64,), 1.0)
                fn = f"engram_l{lid}.safetensors"
                save_file(t, f"{tmp}/{fn}")
                wmap.update({k: fn for k in t})
            idx = json.dumps({"metadata": {}, "weight_map": wmap})
            open(f"{tmp}/model.safetensors.index.json", "w").write(idx)

            def _stub(fp8_e, lws=1):
                args.engram_fp8_embedding = fp8_e
                m = _Hy4M.__new__(_Hy4M)
                m.hy4_args, m._ckpt_path, m._repeat_layer_weights = args, tmp, True
                m._local_world_size, m._local_rank = lws, 0
                m.weight = SimpleNamespace(
                    global_weights={W.embedding: bf((4, 8), 0.0)}
                )
                return m

            def _chk(out, fp8_e):
                l1, l2, l3 = out[1], out[2], out[3]
                trs = [(_eq, l1.table, l2.table, l3.table)]
                if fp8_e:
                    trs = [
                        (_teq, l1.table_q, l2.table_q, l3.table_q),
                        (_eq, l1.table_s, l2.table_s, l3.table_s),
                    ]
                for eq, t1, t2, t3 in trs:
                    ok = eq(t2[:36], t1) and eq(t2[36:], t1[:12]) and eq(t3, t1[:22])
                    self.assertTrue(ok)
                    self.assertEqual(
                        len({t1.data_ptr(), t2.data_ptr(), t3.data_ptr()}), 3
                    )

            rfn = hy4_m._read_engram_tensors
            spy_p = patch.object(hy4_m, "_read_engram_tensors", wraps=rfn)
            for fp8_e in (True, False):
                with spy_p as spy:
                    out = _stub(fp8_e)._load_engram_layers()
                spy.assert_called_once()
                got = (spy.call_args.args[2], set(out.keys()))
                self.assertEqual(got, ("model.layers.1.engram_layer.", {1, 2, 3}))
                _chk(out, fp8_e)
                ptrs = {out[i].value_proj_w.data_ptr() for i in (1, 2, 3)}
                self.assertEqual(len(ptrs), 3)

            seen = []

            def _fag(ol, o):
                if len(o) == 3 and type(o[2]) is int:
                    ol[:] = [(o[0], 0, 0), (o[0], 1, 0)]
                elif len(o) == 5:
                    ol[:] = [o, (o[0], 1, 1, False, False)]
                else:
                    ol[:] = [o, (o[0], 1, {})]

            du = SimpleNamespace(total=256 << 30, used=0, free=200 << 30)
            bar = lambda: seen.extend(sorted(glob.glob(pat)))
            with (
                spy_p as spy,
                patch("shutil.disk_usage", return_value=du),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=2),
                patch("torch.distributed.all_gather_object", side_effect=_fag),
                patch("torch.distributed.barrier", side_effect=bar),
            ):
                out_shm = _stub(True, 2)._load_engram_layers()
            spy.assert_called_once()
            self.assertTrue(len(seen) == 6 and all(not os.path.exists(p) for p in seen))
            _chk(out_shm, True)

    @unittest.skipUnless(_CUDA_NV, "CUDA non-HIP GPU required")
    @torch.inference_mode()
    def test_swa_and_indexed_overlap_cg_parity_and_uncached_fallback(self):
        dev = torch.device("cuda:0")
        seq, nb, dim, ql, vh, B, S = 64, 24, 256, 512, 128, 2, 4
        torch.manual_seed(2401)
        self.assertIsNotNone(hy4_utils.prewarm_overlap_stream_state(dev))
        mkeys = "layer_type with_indexer num_blocks tpb dim heads swa_heads q_lora_rank v_head".split()
        for lt, nh, ilen in (
            ("sliding_attention", 64, 600),
            ("indexed_attention", 32, 300),
        ):
            wix = lt == "indexed_attention"
            mkw = dict(zip(mkeys, (lt, wix, nb, seq, dim, nh, nh, ql, vh)))
            a, lw, rope, _, _, kvl = H.make_mla_layer_setup(dev, **mkw)
            specs = (
                (a.q_b_key(0), Hy4W.hy4_q_b_s, nh * 256, ql),
                (a.gate_key(0), Hy4W.hy4_gate_s, nh * vh, dim),
                (a.o_key(0), Hy4W.hy4_o_s, dim, nh * vh),
            )
            for k, sk, r, c in specs:
                lw[k] = (torch.randn(r, c, device=dev) * 0.25).to(_F8)
                lw[sk] = torch.full((r // 128, c // 128), 0.25, device=dev)
            if wix:
                lw[Hy4W.hy4_indexer_kv_proj] = lw[Hy4W.hy4_indexer_kv_proj].to(_BF)
                lw[Hy4W.hy4_indexer_kgate] = lw[Hy4W.hy4_indexer_kgate].to(_BF)
            ixr = Hy4CompressedIndexer(a, lw, rope) if wix else None
            mod = attn_mod.Hy4GatedMla(a, lw, 0, rope, indexer=ixr)
            mod.use_fused_kv_write = mod.use_flash_mla_decode = True
            kvr, ai = _bpc(a, seq, nb, str(dev)), _bpa([ilen + 64] * B, seq, str(dev))
            z0 = torch.zeros(B, dtype=_I64, device=dev)
            cs = hy4_paged.PagedHy4Cache(a, kvl, ai, z0, ilen, dev)
            xp, pp = _rbf((B, ilen, dim), 0.25, dev), _pos3(0, ilen, B, dev)
            mod.forward(xp, pp, cache=cs, indexer_position_ids=cs.indexer_position_ids)
            hst, stt = _rbf((B, S, dim), 0.25, dev), _i64([ilen] * B, dev)
            pst = _pos3(ilen, S, B, dev)
            pg = qfn = None
            if mod._gate_fp8 is not None and bool(mod._gate_fp8[2]):
                from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                    sgl_per_token_group_quant_fp8 as _qfn,
                )

                qfn = lambda x: _qfn(x.view(B * S, dim), 128, 1e-10, True, True, True)
                qx, qs = qfn(hst)
                pg = (qx.clone(), qs.clone())

            def _run(kp):
                c = hy4_paged.PagedHy4Cache(a, kp, ai, stt, S, dev, graph_mode=True)
                ip = c.indexer_position_ids
                return mod._forward_impl(
                    hst, pst, c, ip, step_index_cache={}, pre_gate_fp8=pg
                )[0]

            _run(kvl)
            torch.cuda.synchronize(dev)
            snaps = [g.kv_cache_base.clone() for g in kvl.get_layer_cache_groups(0)]
            ob = torch.empty((B, S, dim), dtype=_BF, device=dev)
            cg, _ = _cg(lambda: ob.copy_(_run(kvl)))
            for kp in (kvl, kvr):
                for gd, sn in zip(kp.get_layer_cache_groups(0), snaps):
                    gd.kv_cache_base.copy_(sn)
            stt.copy_(_i64([ilen + 4, ilen + 5], dev))
            ar = torch.arange(S, device=dev)[None, None]
            pst.copy_((stt.view(1, B, 1) + ar).expand(3, B, S))
            hst.copy_(_rbf((B, S, dim), 0.25, dev))
            if pg is not None:
                qx, qs = qfn(hst)
                pg[0].copy_(qx)
                pg[1].copy_(qs)
            cg.replay()
            torch.cuda.synchronize(dev)
            with patch.object(attn_mod, "get_overlap_stream_state", return_value=None):
                _ac(ob, _run(kvr), rtol=1e-3, atol=1e-3)
        saved = dict(hy4_utils._OVERLAP_STATES)
        try:
            hy4_utils._OVERLAP_STATES.clear()
            _, probe = _cg(lambda: hy4_utils.get_overlap_stream_state(dev))
            self.assertIsNone(probe)
        finally:
            hy4_utils._OVERLAP_STATES.clear()
            hy4_utils._OVERLAP_STATES.update(saved)


if __name__ == "__main__":
    unittest.main()
