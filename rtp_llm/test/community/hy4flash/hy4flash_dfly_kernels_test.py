"""Hy4-flash DFLY draft-side kernel tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import rtp_llm.models_py.model_desc.hy4flash.dfly_model as dm
import rtp_llm.models_py.modules.hy4flash.dfly as df
import rtp_llm.models_py.modules.hy4flash.dfly_kernels as dk
import rtp_llm.models_py.modules.hy4flash.norm_kernels as nk
import rtp_llm.test.community.hy4flash.hy4flash_test_helpers as th
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache, _resolve_positions
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

_GPU = torch.cuda.is_available() and torch.version.hip is None and dk._HAS_TRITON
_SKIP_GPU = unittest.skipUnless(_GPU, "NVIDIA CUDA + triton required")
torch.manual_seed(3)
_I32, _I64, _BF, _U8 = torch.int32, torch.long, torch.bfloat16, torch.uint8


def _bf(*sh, s=1.0, dev="cuda"):
    return (torch.randn(*sh, device=dev) * s).to(_BF)


def _ti(x, dt=_I32, dev="cuda"):
    return torch.tensor(x, dtype=dt, device=dev)


def _ri(lo, hi, sh, dt=_I32, dev="cuda"):
    return torch.randint(lo, hi, sh, dtype=dt, device=dev)


def _eq(tc, *pairs):
    for a, b in pairs:
        tc.assertTrue(torch.equal(a, b))


def _cg(fn):
    return th.capture_cuda_graph(fn, warmup_fn=fn)


class DflyKernelContractAndDispatchTest(unittest.TestCase):
    def test_contracts_dispatch_flags_and_snapshot_wiring(self):
        eq, cpu = self.assertEqual, torch.device("cpu")
        hist = torch.randint(0, 40, (3, 5))
        hist[:, 1] = -1
        kw = dict(batch_size=3, width=4, cache_len=48, window=2, device="cpu")
        self.assertIsNone(dk.build_dfly_reuse_mask(history_indices=hist, **kw))
        p5 = [25, 29, 33, 37, 41]
        eq(dk.dfly_producer_layers(p5), tuple(p5))
        eq(dk.dfly_draft_topk_planes(p5), (0, 1, 2, 3, 4))
        eq(dk.dfly_producer_layers([25, 29, 25]), (25, 29))
        eq(dk.dfly_draft_topk_planes([25, 29, 25]), (0, 1, 0))

        bkw = dict(batch_size=3, width=4, cache_len=48, window=0, device=cpu)
        o_bad = dict(history_indices=None, out=torch.zeros(3, 4, 40, dtype=torch.bool))
        h_bad = dict(history_indices=torch.zeros(2, 5))
        c1 = ("HY4_DFLY_KERNEL_REUSE_MASK_OUT", o_bad)
        c2 = ("HY4_DFLY_KERNEL_REUSE_MASK_HIST", h_bad)
        with patch.object(dk, "_can_use_dfly_kernels", lambda *a, **k: True):
            for tag, ek in (c1, c2):
                with self.assertRaisesRegex(RuntimeError, tag):
                    dk.build_dfly_reuse_mask(**bkw, **ek)

        a = th.make_dfly_args(use_dfly_kernels=True)
        lws = [th.make_dfly_layer_weights(a, i) for i in range(a.n_layers)]
        eq(df.Hy4DflyAttention(a, lws[0], 0, Hy4Rope(a)).use_dfly_kernels, True)
        draft = df.Hy4DflyDraft(a, th.make_dfly_global_weights(a), lws)
        snap = torch.randint(0, 8, (2, 3, 4), dtype=_I32)
        rows = draft.history_rows_from_snapshots(snap, 3)
        eq([r.data_ptr() for r in rows], [snap[0].data_ptr(), snap[1].data_ptr()])

        ad = th.make_dfly_args(use_dfly_kernels=True, target_index_layers=[5, 5])
        lws_d = [th.make_dfly_layer_weights(ad, i) for i in range(ad.n_layers)]
        dd = df.Hy4DflyDraft(ad, th.make_dfly_global_weights(ad), lws_d)
        rd = dd.history_rows_from_snapshots(_ri(0, 8, (1, 3, 4), dev="cpu"), 3)
        eq(rd[0].data_ptr(), rd[1].data_ptr())
        for b_sn in (snap[0], _ri(0, 8, (3, 3, 4), dev="cpu")):
            with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
                draft.history_rows_from_snapshots(b_sn, 3)


@_SKIP_GPU
class DflyReuseMaskAndRuntimeKernelsTest(unittest.TestCase):
    @torch.inference_mode()
    def test_reuse_mask_cg_layer_and_snapshot_parity(self):
        dev = torch.device("cuda")
        att0 = None
        for w in (0, 4):
            a = th.make_dfly_args(use_dfly_kernels=True, context_local_window=w)
            lw0 = th.make_dfly_layer_weights(a, 0, device="cuda")
            att = df.Hy4DflyAttention(a, lw0, 0, Hy4Rope(a))
            if w == 0:
                att0 = att
            h = _ri(0, 59, (3, 5), _I64)
            h[:, 1], h[:, 2] = -1, 59 - w
            for h_in in (h, None):
                got = att._reuse_mask(3, 4, 64, h_in, dev)
                ref = att._reuse_mask_eager(3, 4, 64, h_in, dev)
                _eq(self, (got, ref.expand(3, 1, 4, 64) if h_in is None else ref))
        bh = _ri(0, 4094, (1, 2048), _I64)
        bh[0, ::7] = -1
        g0 = att0._reuse_mask(1, 6, 4100, bh, dev)
        r0 = att0._reuse_mask_eager(1, 6, 4100, bh, dev)
        _eq(self, (g0, r0))

        h_cg = _ri(0, 60, (3, 5), _I64)
        h_cg[:, 1] = -1
        g, got = _cg(lambda: att0._reuse_mask(3, 4, 64, h_cg, dev))
        h_cg.copy_(_ri(0, 60, (3, 5), _I64))
        h_cg[:, 1], h_cg[0, 2] = -1, 59
        got.fill_(True)
        g.replay()
        _eq(self, (got, att0._reuse_mask_eager(3, 4, 64, h_cg, dev)))

        a_off = th.make_dfly_args(use_dfly_kernels=False)
        a_on = th.make_dfly_args(use_dfly_kernels=True)
        gw = th.make_dfly_global_weights(a_off, device="cuda")
        mkw = th.make_dfly_layer_weights
        lw = [mkw(a_off, i, device="cuda") for i in range(a_off.n_layers)]
        lw16 = {k: v.to(_BF) for k, v in lw[0].items()}
        h2 = _ri(0, 44, (2, 6), _I64)
        h2[:, 1] = -1
        lat0, rp0 = _bf(2, 44, a_off.kv_lora_rank), _bf(2, 44, a_off.qk_rope)
        c_on, c_off = th.OracleKVCache(), th.OracleKVCache()
        c_on.update(0, lat0.clone(), rp0.clone())
        c_off.update(0, lat0.clone(), rp0.clone())
        h16 = _bf(2, 4, a_off.dim)
        pos = torch.arange(44, 48, device=dev).repeat(2).reshape(2, 4)
        y_on = df.Hy4DflyLayer(a_on, lw16, 0, Hy4Rope(a_on))(h16, pos, c_on, h2)
        y_off = df.Hy4DflyLayer(a_off, lw16, 0, Hy4Rope(a_off))(h16, pos, c_off, h2)
        _eq(self, (y_on, y_off))

        on, qw = df.Hy4DflyDraft(a_on, gw, lw), a_on.query_width
        ids = torch.full((2, qw), a_on.mask_token_id, dtype=_I64, device=dev)
        ids[:, 0] = _ti([3, 9], _I64)
        qpos = _ti([10, 40], _I64)[:, None] + torch.arange(qw, device=dev)
        emb = on.embed_input_ids(ids)
        dt = on.fusion.project(emb[:, 0, :], torch.randn(2, a_on.dim, device=dev))
        sn = _ri(0, 8, (2, 2, 4))
        sn[0, 0, 2] = -1
        gq = on.forward_query(emb, qpos, None, None, sn, slot0_fused_delta=dt)
        rq = on.forward_query(emb, qpos, None, [sn[0], sn[1]], slot0_fused_delta=dt)
        _eq(self, (gq, rq))

    @torch.inference_mode()
    def test_anchor_shards_clamp_embed_norms_preamble_and_64k_evicted(self):
        dev = torch.device("cuda")
        b, s, d, nl, sh, seq, nb, eps = 4, 6, 3072, 5, 640, 16, 32, 1e-5
        pools = [torch.zeros(nb * seq * sh, dtype=_BF, device=dev) for _ in range(nl)]
        tbl = torch.arange(b * 8, dtype=_I32, device=dev).view(b, 8)
        st, feats = _ti([0, 14, 33, 60]), _bf(b, s, d)
        pkw = dict(seq=seq, row_stride=seq * sh, n_blocks=nb, shard_elems=sh)
        pkw["validate"] = True
        self.assertTrue(dk.dfly_write_anchor_shards(feats, st, tbl, pools, **pkw))
        bases = _ti([0, 15, 36, 66])
        rkw = dict(dim=d, from_bases=True, query_width=s, emit_bounds=True, **pkw)
        ga, s64, e64 = dk.dfly_read_anchor_shards(bases, tbl, pools, **rkw)
        z_d = torch.zeros(d, dtype=_BF, device=dev)
        _eq(self, (s64, bases.long()), (e64, bases.long() + s))
        _eq(self, (ga[0], z_d), (ga[2], feats[2, 2, :]))
        bt, zb = tbl.clone(), torch.zeros(b, dtype=_I32, device=dev)
        bt[1, 0] = -1
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
            dk.dfly_write_anchor_shards(feats, zb, bt, pools, **pkw)

        v, emb = 128, _bf(128, d)
        ids = _ri(-5, v + 5, (b, s), dev=dev)
        ids[0, 0], ids[1, 1] = -5, v + 9
        ge, il = dk.dfly_clamp_embed(ids, emb), ids.long()
        safe = torch.where((il >= 0) & (il < v), il, torch.zeros_like(il))
        _eq(self, (ge, emb[safe]))

        wa, wb, anc, s0 = _bf(d), _bf(d), _bf(b, d), ge[:, 0, :]
        gcat = dk.dfly_dual_rmsnorm_cat(s0, wa, anc, wb, eps)
        r0, r1 = hy4_rmsnorm(s0.contiguous(), wa, eps), hy4_rmsnorm(anc, wb, eps)
        torch.testing.assert_close(gcat, torch.cat((r0, r1), -1), rtol=2e-2, atol=2e-2)

        gt, fd, ln0 = _bf(d), _bf(b, d), _bf(d)
        skw = dict(return_fp8_ue8m0=True, inplace=True)
        fn_s = dk.dfly_slot0_add_rmsnorm_ue8m0
        hg, ng, qg, sg = fn_s(ge.clone(), fd, gt, ln0, eps, **skw)
        rh = ge.clone()
        rh[:, 0, :] = rh[:, 0, :] + gt * fd
        rn, rq, rs = nk.rmsnorm_ue8m0(rh, ln0, eps, return_bf16=True)
        _eq(self, (hg, rh), (ng, rn), (qg.view(_U8), rq.view(_U8)), (sg, rs))

        hid, oo, pn, pln = _bf(b, s, d), _bf(b, s, d), _bf(d), _bf(d)
        nkw = dict(return_fp8_ue8m0=True, return_bf16=False)
        hi, fn_n = hid.clone(), dk.dfly_norm_add_rmsnorm_ue8m0
        si, ni, qi, sci = fn_n(hi, oo, pn, pln, eps, inplace=True, **nkw)
        oo_n = nk.rmsnorm_fused(oo, pn, eps)
        sr, _, qr, scr = nk.add_rmsnorm_with_sum(hid, oo_n, pln, eps, **nkw)
        self.assertTrue(ni is None and si.data_ptr() == hi.data_ptr())
        _eq(self, (si, sr), (qi.view(_U8), qr.view(_U8)), (sci, scr))

        rp = Hy4Rope(th.make_dfly_args(qk_rope=64, mrope_section=[12, 10, 10]))
        inv = rp._inv_for("indexed_attention", dev)
        pids = dm._build_mrope_plane_ids(rp.section, dev)
        bkw = dict(ids_2d=ids, embed=emb, bases=bases, pools=pools, enorm=wa, hnorm=wb)
        bkw.update(eps=eps, inv=inv, plane_ids=pids, **pkw)
        cb = _ri(0, 500, (3 * b * s,))
        rp0 = _resolve_positions(cb, bases.long(), s, dev)
        rc, rs_ = rp.cos_sin(rp0, "indexed_attention")
        rcomb = dk.dfly_dual_rmsnorm_cat(ge[:, 0, :], wa, ga, wb, eps)
        fn_p = dk.dfly_propose_preamble
        ge2, gc, (gco, gsi), gst, ged = fn_p(table=tbl, combo=cb, **bkw)
        _eq(self, (ge2, ge), (gc, rcomb), (gco, rc), (gsi, rs_), (gst, s64), (ged, e64))
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
            fn_p(table=bt, combo=None, **bkw)
        b2, seq2, s64k = 2, 128, 65536
        w64k, nev, nrf = s64k // seq2, 8, b2 * (s64k // seq2) + 2

        def _zs(n):
            z = [torch.zeros(n * seq2 * sh, dtype=_BF, device=dev) for _ in range(nl)]
            return tuple(z)

        pev, prf = _zs(nev), _zs(nrf)
        tev = torch.full((b2, w64k), -1, dtype=_I32, device=dev)
        tev[1, -2:] = _ti([1, 2])
        trf = torch.arange(b2 * w64k, dtype=_I32, device=dev).view(b2, w64k)
        f_ev, sev = _bf(b2, 512, d, s=0.25), _ti([s64k - 512, s64k - 512], _I64)
        wkw = dict(seq=seq2, row_stride=seq2 * sh, shard_elems=sh, validate=True)
        fw = dk.dfly_write_anchor_shards
        ok1 = fw(f_ev, sev, tev, pev, n_blocks=nev, allow_null=True, **wkw)
        ok2 = fw(f_ev, sev, trf, prf, n_blocks=nrf, allow_null=False, **wkw)
        self.assertTrue(ok1 and ok2)
        bev, z2 = tev.clone(), torch.zeros(b2, dtype=_I64, device=dev)
        bev[1, 0] = -2
        f1 = f_ev[:, :1].contiguous()
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
            fw(f1, z2, bev, pev, n_blocks=nev, allow_null=True, **wkw)
        one = torch.ones(d, dtype=_BF, device=dev)
        ekw = dict(ids_2d=_ri(0, v, (b2, s)), embed=emb, bases=_ti([0, s64k], _I64))
        ekw.update(enorm=one, hnorm=one, eps=eps, combo=None, inv=inv)
        ekw.update(plane_ids=pids, **wkw)
        gev = fn_p(table=tev, pools=pev, n_blocks=nev, **ekw)
        grf = fn_p(table=trf, pools=prf, n_blocks=nrf, **ekw)
        _eq(self, *zip(gev[:2], grf[:2]))

    def test_production_geometry_direct_paged_dfly_cuda_graph(self):
        dev = torch.device("cuda:0")
        sk_s = "q_b_s gate_s o_s dfly_dense_s1 dfly_dense_s2 dfly_dense_s3".split()
        sks = tuple(Hy4W.__dict__[f"hy4_{k}"] for k in sk_s)
        dkw = dict(n_layers=5, num_speculative_tokens=5, dim=512, heads=32)
        dkw.update(swa_heads=32, q_lora_rank=512, kv_lora_rank=512, qk_nope=192)
        dkw.update(qk_rope=64, v_head=256, dense_inter_dim=512, vocab_size=64)
        dkw.update(mrope_section=[12, 10, 10], anchor_shard_elems=128)
        r5 = list(range(5))
        da = th.make_dfly_args(target_kv_layers=r5, target_index_layers=r5, **dkw)
        mw = th.make_fake_dfly_model_weights(da, str(dev), quant_fp8=True, scale=0.03)
        for lw in mw.weights:
            lw[Hy4W.hy4_attn_sink].zero_()
            for sk in sks:
                lw[sk].fill_(0.1)
        cfg = th.make_fake_dfly_model_config(da, target_index_topk=2048)
        cfg.attn_config.rope_config = SimpleNamespace(index_factor=3)
        cfg.mm_model_config = SimpleNamespace(mm_sep_tokens=[])
        cfg.hy4_config.update(dfly_context_local_window=None, num_attention_heads=32)
        cfg.hy4_config["num_attention_heads_swa"] = 32
        model = dm.Hy4FlashDflyModel(cfg, None, mw, max_generate_batch_size=4)
        kvc = th.build_paged_test_cache(model.dfly_args, 16, 64, device=str(dev))
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kvc)))

        b, wq, tags = 2, 6, ("hy_kv", "dfly_anchor")
        raw_a = th.build_paged_test_attention_inputs([64, 64], 16, str(dev), tags=tags)
        pf, lh = _ti([16, 20], dev=dev), torch.full((b,), wq, dtype=_I32)
        ca = dict(is_prefill=False, is_target_verify=True, is_cuda_graph=True)
        ca.update(prefix_lengths=pf, prefix_lengths_device=pf, input_lengths=lh)
        ca.update(sequence_lengths=None, sequence_lengths_plus_1_device=None)
        ca.update(context_parallel_info=None, cache_store_inputs=None)
        am = {}
        for t, e in raw_a.items():
            d_k = dict(ca, kv_cache_kernel_block_id=e.kv_cache_kernel_block_id)
            d_k["kv_cache_kernel_block_id_device"] = e.kv_cache_kernel_block_id_device
            am[t] = SimpleNamespace(**d_k)
        iids, ihid = _ri(0, 64, (b * wq,), dev=dev), _bf(b * wq, 512, s=0.2, dev=dev)
        cpos = _ri(0, 128, (3 * b * wq,), dev=dev)
        ikw = dict(input_ids=iids, combo_position_ids=cpos, attention_inputs=am)
        ci = SimpleNamespace(input_hiddens=ihid, multimodal_inputs=None, **ikw)
        pi = SimpleNamespace(input_hiddens=None, multimodal_inputs=None, **ikw)
        gc, co = _cg(lambda: model.forward_commit(ci).hidden_states)
        gp, po = _cg(lambda: model.forward_propose(pi).hidden_states)
        ac = torch.testing.assert_close
        try:
            for npf in ([12, 24], [0, 30]):
                pf.copy_(_ti(npf, dev=dev))
                iids.copy_(_ri(0, 64, (b * wq,), dev=dev))
                ihid.copy_(_bf(b * wq, 512, s=0.2, dev=dev))
                cpos.copy_(_ri(0, 128, (3 * b * wq,), dev=dev))
                gc.replay()
                gp.replay()
                torch.cuda.synchronize(dev)
                self.assertTrue(torch.isfinite(po.float()).all())
                ac(co, model.forward_commit(ci).hidden_states, rtol=1e-3, atol=1e-3)
                ac(po, model.forward_propose(pi).hidden_states, rtol=2e-2, atol=2e-2)
                bl, aa = pf.long(), am["dfly_anchor"]
                bm1 = (bl - 1).clamp_min(0)
                anc = model._read_anchor_shards(kvc, aa, bm1, graph_mode=True)
                anc = anc * (bl > 0).view(b, 1).to(_BF)
                re = model._clamp_embed(iids.view(b, wq))
                sd = model.draft.fusion.project(re[:, 0, :], anc)
                pr = _resolve_positions(cpos, bl, wq, dev)
                cr = PagedHy4Cache(model.dfly_args, kvc, am, bl, wq, dev, True)
                with torch.inference_mode():
                    sn = model._lookup_topk_snapshots(aa, bl, b, dev)
                    fq = model.draft.forward_query
                    hr = fq(re, pr, cr, history_snapshots=sn, slot0_fused_delta=sd)
                    hr = hr.reshape(-1, 512)
                    pf_, hf_ = po.float().flatten(), hr.float().flatten()
                    self.assertGreater(float(F.cosine_similarity(pf_, hf_, 0)), 0.999)
                    ac(po, hr, rtol=5e-2, atol=0.15)
        finally:
            gc.reset()
            gp.reset()

    def test_target_to_draft_topk_snapshot_bus_and_ring_cuda_graph(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        prods, topk, b, s, hs_, as_, hst = (25, 29, 33), 16, 2, 6, 8, 8, 10
        bkw = dict(active=True, max_batch=8, max_q_len=8, max_n_blocks=32)
        bus = dk.register_target_topk_producers(dev, prods, topk, **bkw)
        ring = dk.create_dfly_topk_ring(dev, prods, topk, max_slots=32 * as_)
        self.assertTrue(bus is not None and ring is not None)
        try:
            ht = _ti([[7, 3, 5, 9, 11, 13], [7, 4, 6, 8, 12, 14]], dev=dev)
            at = _ti([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]], dev=dev)
            st = _ti([16, 20], _I64, dev=dev)
            exp = torch.full((3, b, s, topk), -1, dtype=_I32, device=dev)
            ed = st + s
            exp[:, 0, :, :4] = _ti([0, 9, 15, 16], dev=dev)
            exp[:, 1, :, :4] = _ti([3, 10, 17, 19], dev=dev)
            for pi in range(3):
                for w in range(s):
                    exp[pi, 0, w, 4] = (pi + w) % 16
                    exp[pi, 1, w, 4] = 8 + ((pi + w) % 12)

            def _tp(row, bi):
                bids = ht[bi][(row // hs_).clamp_min(0)]
                return torch.where(row >= 0, bids * hst + (row % hs_), -1).to(_I32)

            pm = dict(table=ht, seq=hs_, stride_slots=hst, n_blocks=32)
            self.assertEqual(dk.begin_target_topk_step(bus, b, s, ed, st), (b, s, -1))
            l5 = torch.full((b, s), 5, dtype=_I32, device=dev)
            pmat = torch.stack([_tp(exp[0, 0], 0), _tp(exp[0, 1], 1)], 0)
            pmat[:, :, 5:] = 99
            rec = dk.record_target_topk_layer
            rec(bus, 25, ("phys", pmat, l5), b, s, s, -1, **pm)
            rec(bus, 29, ("dense", None), b, s, s, -1)
            rec(bus, 33, ("logical", exp[2], None), b, s, s, -1)
            dk.finish_target_topk_step(bus)
            bp = _ti([st[1] + 6, st[0] + 2], _I64, dev=dev)
            ap = at[[1, 0]].contiguous()

            def _commit():
                c_fn = dk.commit_target_topk_to_ring
                c_fn(ring, dev, st, s, at, as_, 32, clear_pending=True)

            def _lookup():
                return dk.lookup_dfly_history_snapshots(ring, dev, bp, ap, as_, 32)

            _commit()
            sn = _lookup()
            self.assertEqual((int(sn[1, 0, 0]), int(sn[1, 1, 0])), (-2, -2))
            for pi in (0, 2):
                _eq(self, (sn[pi, 0], exp[pi, 1, 5]), (sn[pi, 1], exp[pi, 0, 1]))
            hs = torch.full((2, topk), -1, dtype=_I32, device=dev)
            hs[0, 0], hs[1, 0] = -2, -3
            mkw = dict(batch_size=2, width=4, cache_len=32, window=0, device=dev)
            with torch.inference_mode():
                gs = dk.build_dfly_reuse_mask(history_indices=hs, **mkw)
                self.assertTrue((~gs[0, 0, :28]).all() and gs[1, 0, : 28 - topk].all())
                self.assertTrue((~gs[1, 0, 28 - topk : 28]).all())
            _commit()
            self.assertTrue((_lookup()[:, :, 0] == -3).all())
            pp = [torch.stack([_tp(x[0], 0), _tp(x[1], 1)], 0) for x in exp]
            cgo = torch.empty((3, b, topk), dtype=_I32, device=dev)

            def _cyc():
                dk.begin_target_topk_step(bus, b, s, ed, st)
                for pi, lid in enumerate(prods):
                    rec(bus, lid, ("phys", pp[pi], None), b, s, s, -1, **pm)
                dk.finish_target_topk_step(bus)
                _commit()
                cgo.copy_(_lookup())

            cg, _ = _cg(_cyc)
            st.copy_(_ti([24, 28], _I64, dev=dev))
            ed.copy_(st + s)
            exp[:, 0, 1, 0], exp[:, 1, 5, 0] = 21, 27
            for pi in range(3):
                pp[pi][0].copy_(_tp(exp[pi, 0], 0))
                pp[pi][1].copy_(_tp(exp[pi, 1], 1))
            bp.copy_(_ti([34, 26], _I64, dev=dev))
            cg.replay()
            torch.cuda.synchronize(dev)
            _eq(self, (cgo[:, 0], exp[:, 1, 5]), (cgo[:, 1], exp[:, 0, 1]))
            self.assertTrue(bus.frozen and ring.frozen)

            def _ptrs():
                p = (bus.pending_topk.data_ptr(), bus.inv_page_base.data_ptr())
                return (*p, ring.slot_to_entry.data_ptr())

            ptrs = _ptrs()
            rkw = dict(active=True, max_batch=64, max_q_len=16, max_n_blocks=70423)
            bus2 = dk.register_target_topk_producers(dev, prods, topk, **rkw)
            self.assertIs(bus2, bus)
            self.assertFalse(dk._ensure_bus_capacity(bus, 64, 16, 70423))
            self.assertFalse(dk._ensure_ring_slots(ring, as_, 70423))
            self.assertEqual(_ptrs(), ptrs)
        finally:
            dk._TARGET_TOPK_BUSES.pop(int(dev.index or 0), None)


if __name__ == "__main__":
    unittest.main()
