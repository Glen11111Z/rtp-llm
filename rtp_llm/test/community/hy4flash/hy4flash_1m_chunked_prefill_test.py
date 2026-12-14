"""Hy4-Flash 1M cold prefill via chunked prefill: parity & SM103 scale tests."""

import dataclasses
import json
import math
import tempfile
import unittest
from types import SimpleNamespace

import torch
from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel
from rtp_llm.models_py.modules.hy4flash import (
    flash_mla_decode,
    ihc_epilogue_kernels,
    indexer_score_kernels,
    mla_materialize,
    paged_kernels,
)
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs, Hy4DflyDraft
from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
from rtp_llm.models_py.modules.hy4flash.paged import (
    HY_KV_TAG,
    INDEXER_KV_TAG,
    SWA_KV_TAG,
    PagedHy4Cache,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    TestLayeredKVCache,
    _FakeAttn,
    _FakeInputs,
    build_paged_test_cache,
    make_bf16_model_weights,
    make_dfly_global_weights,
    make_dfly_layer_weights,
    make_engram_windows,
    make_fake_model_config,
    make_indexer_weights,
    make_kernel_args,
    max_abs_diff,
    write_fake_engram_ckpt,
)

_CUDA = torch.cuda.is_available()
_BF = torch.bfloat16
_I32 = torch.int32
_I64 = torch.long
_PROD_MLA_JSON = (
    '{"vocab_size":128,"q_lora_rank":256,"v_head":256,"n_routed_experts":4,'
    '"n_activated_experts":2,"moe_inter_dim":128,"routed_expert_hidden":128,'
    '"dense_inter_dim":256,"engram_n_head_per_ngram":4,"engram_n_embed_per_ngram":64,'
    '"engram_pad_id":2,"engram_lookup_table_size":64,"engram_fp8_embedding":false,'
    '"image_token_id":120,"video_token_id":124}'
)


def _prod_mla_args(
    *, dim=256, n_layers=3, heads=32, swa_heads=64, engram_layer_ids=None
) -> Hy4Args:
    cfg = json.loads(_PROD_MLA_JSON)
    cfg.update(
        dim=dim,
        n_layers=n_layers,
        heads=heads,
        swa_heads=swa_heads,
        engram_layer_ids=[] if engram_layer_ids is None else list(engram_layer_ids),
        engram_head_vocab_sizes={2: [[7, 11, 13, 17], [19, 23, 29, 31]]},
        layer_types=["indexed_attention", "sliding_attention", "indexed_attention"][
            :n_layers
        ],
        mlp_layer_types=["dense", "sparse", "sparse"][:n_layers],
    )
    return make_kernel_args(**cfg)


def _make_prefill_inputs(chunk_ids, prefix_len, table_by_tag, engram_windows, dev):
    q_len = int(chunk_ids.numel())
    il, pl = torch.tensor([q_len], dtype=_I32), torch.tensor([prefix_len], dtype=_I32)
    attn = {
        tag: _FakeAttn(tbl, tbl.cpu(), True, input_lengths=il, prefix_lengths=pl)
        for tag, tbl in table_by_tag.items()
    }
    pos = torch.arange(prefix_len, prefix_len + q_len, dtype=_I32)
    cpos = pos.unsqueeze(-1).expand(q_len, 3).reshape(-1).to(dev)
    return _FakeInputs(
        chunk_ids.to(dev, _I32), attn, cpos, engram_windows.to(dev, _I32)
    )


def _run_single_vs_chunked_model(
    args, full_ids, table_by_tag, chunk_size, block_size, num_blocks, dev
):
    seq_len, mw = int(full_ids.numel()), make_bf16_model_weights(args, dev)
    with tempfile.TemporaryDirectory() as tmpdir:
        ek = dict(
            lookup_vocab=True, weight_scale=0.1, bias_scale=0.05, hc_scale_ones=True
        )
        write_fake_engram_ckpt(tmpdir, args, 2, **ek)
        cfg = make_fake_model_config(args, ckpt_path=tmpdir, max_seq_len=1048832)
        model = Hy4FlashModel(cfg, None, mw)

        def _fwd(ids, st):
            w = make_engram_windows(full_ids, st, int(ids.numel()))
            inp = _make_prefill_inputs(ids, st, table_by_tag, w, dev)
            with torch.inference_mode():
                return model.forward(inp).hidden_states.clone()

        kv_s = build_paged_test_cache(args, block_size, num_blocks, dev)
        model.initialize(SimpleNamespace(kv_cache=kv_s))
        out_s = _fwd(full_ids, 0)
        kv_c = build_paged_test_cache(args, block_size, num_blocks, dev)
        model.initialize(SimpleNamespace(kv_cache=kv_c))
        outs = [
            _fwd(full_ids[s : s + chunk_size], s) for s in range(0, seq_len, chunk_size)
        ]
        return out_s, torch.cat(outs, dim=0), kv_s, kv_c


def _diff_metrics(a, b):
    d = (a.float() - b.float()).abs()
    cos = float(
        torch.nn.functional.cosine_similarity(
            a.float().flatten(), b.float().flatten(), 0
        )
    )
    return d, float(d.max()), float(d.quantile(0.99)), float(d.mean()), cos


class Hy4Flash1MChunkedPrefillTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_single_shot_vs_chunked_prefill_parity_with_engram_swa_indexer(self):
        torch.manual_seed(42)
        dev, seq_len, chunk_sz, blk_sz = "cuda", 2560, 512, 128
        n_blk, need = (seq_len // blk_sz) + 4, int(math.ceil(seq_len / blk_sz))
        perm = (torch.randperm(n_blk - 1, dtype=_I32, device=dev)[:need] + 1)[
            None
        ].contiguous()
        tbl_tag = {t: perm for t in (HY_KV_TAG, SWA_KV_TAG, INDEXER_KV_TAG)}
        full_ids = torch.randint(5, 60, (seq_len,), dtype=_I32)

        args = _prod_mla_args(engram_layer_ids=[1])
        os_, oc_, _, _ = _run_single_vs_chunked_model(
            args, full_ids, tbl_tag, chunk_sz, blk_sz, n_blk, dev
        )
        self.assertEqual(tuple(oc_.shape), tuple(os_.shape))
        self.assertTrue(torch.isfinite(oc_).all())
        diff, _, p99, mean_d, cos = _diff_metrics(oc_, os_)
        self.assertTrue(p99 < 2e-2 and mean_d < 6e-3 and cos > 0.9999)
        self.assertLess(int((diff.max(dim=-1).values > 5e-2).sum()), seq_len // 100)

        d_args = dataclasses.replace(args, mlp_layer_types=["dense"] * args.n_layers)
        ods, odc, kv_ds, kv_dc = _run_single_vs_chunked_model(
            d_args, full_ids, tbl_tag, chunk_sz, blk_sz, n_blk, dev
        )
        _, dmax, dp99, dmean, dcos = _diff_metrics(odc, ods)
        self.assertTrue(dmax < 6e-2 and dp99 < 2e-2 and dmean < 5e-3 and dcos > 0.99995)
        for lid in range(d_args.n_layers):
            for sg, cg in zip(
                kv_ds.get_layer_cache_groups(lid), kv_dc.get_layer_cache_groups(lid)
            ):
                self.assertLess(max_abs_diff(sg.kv_cache_base, cg.kv_cache_base), 5e-2)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    @torch.inference_mode()
    def test_cp_expand_group_recall_with_q_positions_bit_exact(self):
        torch.manual_seed(7)
        dev, ratio, cand, c_topk, K = "cuda", 4, 2048, 511, 1_048_576
        ar = lambda a, b: torch.arange(a, b, device=dev, dtype=_I64)
        q_pos = torch.cat([ar(0, 64), ar(2040, 2064), ar(K - 64, K)])[None]
        S, q_grp = int(q_pos.shape[1]), q_pos // ratio
        recall = torch.full((1, S, c_topk + 1), -1, dtype=_I64, device=dev)
        for s in range(S):
            g = int(q_grp[0, s])
            if g >= c_topk:
                recall[0, s, :c_topk] = torch.randint(0, g, (c_topk,), device=dev)
            elif g > 0:
                recall[0, s, :g] = ar(0, g)
            recall[0, s, -1] = g
        k_t = torch.tensor([K], dtype=_I64, device=dev)
        got_idx, got_len = indexer_score_kernels.expand_group_recall_to_token_topk(
            recall, k_t, K, ratio, cand, q_positions=q_pos
        )
        jc = torch.arange(cand, device=dev, dtype=_I32).view(1, 1, cand)
        qi32 = q_pos.to(_I32)
        dense_i = torch.where(jc <= qi32[..., None], jc, torch.full_like(jc, -1))
        rec = (recall[..., None] * ratio + ar(0, ratio)).flatten(-2)
        vg = (recall >= 0) & (recall < q_grp[..., None])
        vg[..., -1] = True
        val = vg[..., None].expand(-1, -1, -1, ratio).reshape(1, S, -1)
        val = val & (rec <= q_pos[..., None]) & (rec < K)
        sp_i = torch.where(val, rec.to(_I32), torch.full_like(rec, -1, dtype=_I32))
        sq = q_pos < cand
        ref_idx = torch.where(sq[..., None], dense_i, sp_i)
        sp_len = (c_topk * ratio + (q_pos - q_grp * ratio + 1).to(_I32)).clamp(1, cand)
        ref_len = torch.where(sq, (qi32 + 1).clamp(1, cand), sp_len)
        self.assertTrue(torch.equal(got_idx, ref_idx) and torch.equal(got_len, ref_len))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    @torch.inference_mode()
    def test_dfly_chunked_prefill_commit_parity(self):
        torch.manual_seed(11)
        dev, seq_len, chunk_sz, blk_sz = "cuda", 1024, 256, 128
        n_blk = (seq_len // blk_sz) + 2
        base = dataclasses.asdict(_prod_mla_args(dim=256, n_layers=2, swa_heads=32))
        base.update(
            layer_types=["indexed_attention"] * 2,
            mlp_layer_types=["dense"] * 2,
            mask_token_id=7,
            target_kv_layers=[5, 9],
            target_index_layers=[5, 9],
        )
        dargs = Hy4DflyArgs(**base)
        gw = make_dfly_global_weights(
            dargs, dargs.vocab_size, dev, scale=0.05, embed_scale=0.2, dtype=_BF
        )
        lkw = dict(scale=0.05, sink_scale=0.1, dtype=_BF)
        lws = [make_dfly_layer_weights(dargs, i, dev, **lkw) for i in range(2)]
        draft = Hy4DflyDraft(dargs, gw, lws)
        tbl = torch.arange(1, 1 + seq_len // blk_sz, dtype=_I32, device=dev)[None]
        attn = {t: _FakeAttn(tbl) for t in (HY_KV_TAG, INDEXER_KV_TAG)}
        ids = torch.randint(5, 60, (1, seq_len), dtype=_I64, device=dev)
        emb = draft.embed_input_ids(ids)
        pos = torch.arange(seq_len, dtype=_I64, device=dev).view(1, 1, seq_len)
        pos = pos.expand(3, 1, seq_len)
        kv_s, kv_c = (
            build_paged_test_cache(dargs, blk_sz, n_blk, dev) for _ in range(2)
        )
        run = lambda kv, st, ln: draft.forward_query(
            emb[:, st : st + ln],
            pos[:, :, st : st + ln],
            PagedHy4Cache(dargs, kv, attn, st, ln, dev),
        )
        out_s = run(kv_s, 0, seq_len)
        out_c = torch.cat(
            [run(kv_c, s, chunk_sz) for s in range(0, seq_len, chunk_sz)], 1
        )
        self.assertLess(max_abs_diff(out_c, out_s), 5e-2)
        for lid in range(dargs.n_layers):
            a0 = kv_s.get_layer_cache_groups(lid)[0].kv_cache_base
            b0 = kv_c.get_layer_cache_groups(lid)[0].kv_cache_base
            self.assertLess(max_abs_diff(a0, b0), 5e-2)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    @torch.inference_mode()
    def test_1m_scale_kernels_vram_and_int64_safety(self):
        from rtp_llm.ops.compute_ops import LayerKVCache, rtp_llm_ops

        torch.manual_seed(123)
        dev, K_1M, SEQ = "cuda", 1_048_576, 128
        N_BLK, N_GRP = K_1M // SEQ, K_1M // 4
        args = _prod_mla_args(dim=256, n_layers=1)
        bf = lambda *s, sc=1.0: (torch.randn(*s, device=dev) * sc).to(_BF)
        i32 = lambda x: torch.tensor(x, dtype=_I32, device=dev)
        i64 = lambda x: torch.tensor(x, dtype=_I64, device=dev)

        # 1. Hy4Rope at 1M positions
        rope = Hy4Rope(args)
        pos1m = torch.arange(0, K_1M, 4, dtype=_I64, device=dev).view(1, N_GRP)
        g_cos, g_sin = rope.cos_sin(pos1m, "indexed_attention")
        self.assertEqual(tuple(g_cos.shape), (1, N_GRP, 64))
        self.assertTrue(torch.isfinite(g_cos).all() and torch.isfinite(g_sin).all())
        exp_last = torch.cos(float(K_1M - 4) * rope.tables["indexed_attention"].to(dev))
        self.assertLess(max_abs_diff(g_cos[0, -1, :32], exp_last), 1e-5)
        del g_cos, g_sin

        # 2. paged_kernels at 1M blocks + M=600K (>524,280 grid.x fix)
        idx_buf = bf(N_BLK, SEQ * 128, sc=0.1)
        tbl_1m = torch.arange(N_BLK - 1, -1, -1, dtype=_I32, device=dev)[None]
        cw, w_st, ends_1m = 16384, i64([K_1M - 16384]), i64([K_1M])
        new_k, flags = bf(1, cw, 128), torch.zeros((1,), dtype=_I32, device=dev)
        tail = (SEQ, SEQ * 128, N_BLK, N_BLK, 128, flags)
        flat_idx = idx_buf.reshape(-1)
        paged_kernels.paged_write(
            new_k, None, w_st, tbl_1m, flat_idx, *tail, validate=True
        )
        rb = paged_kernels.paged_read(
            flat_idx, w_st, ends_1m, tbl_1m, cw, *tail, validate=True
        )
        self.assertTrue(int(flags.item()) == 0 and torch.equal(rb, new_k))
        del rb
        sp_slots = torch.randint(K_1M - cw, K_1M, (1, 600_000), dtype=_I32, device=dev)
        gath = paged_kernels.paged_read_indices(
            flat_idx, sp_slots, ends_1m, tbl_1m, *tail, validate=True
        )
        self.assertEqual((int(flags.item()), tuple(gath.shape)), (0, (1, 600_000, 128)))
        self.assertTrue(
            torch.equal(gath[0], new_k[0, (sp_slots[0] - (K_1M - cw)).long()])
        )
        del gath, sp_slots, new_k, flat_idx

        # 3. fast_topk_v2_variable(k=512) at L=262,144 (random & clustered)
        lens4 = torch.full((4,), N_GRP, dtype=_I32, device=dev)
        z4 = torch.zeros((4,), dtype=_I32, device=dev)
        for clustered in (False, True):
            sc = (
                torch.ones((4, N_GRP), device=dev)
                if clustered
                else torch.randn((4, N_GRP), device=dev)
            )
            if clustered:
                pos = torch.linspace(10, N_GRP - 10, 512, dtype=_I64, device=dev)
                sc[:, pos] = torch.linspace(2.0, 10.0, 512, device=dev)
            oids = torch.empty((4, 512), dtype=_I32, device=dev)
            rtp_llm_ops.fast_topk_v2_variable(sc, oids, lens4, z4, 512)
            rv, _ = sc.topk(512, dim=-1)
            gs = torch.gather(sc, 1, oids.long()).sort(dim=-1, descending=True).values
            self.assertLess(max_abs_diff(gs, rv), 1e-6)
            del sc, oids, rv

        # 4. Hy4CompressedIndexer direct-paged at 1M (S=4096) + VRAM bound
        torch.cuda.reset_peak_memory_stats(dev)
        mem0 = torch.cuda.memory_allocated(dev)
        idxr = Hy4CompressedIndexer(args, make_indexer_weights(args, dev, None), rope)
        self.assertTrue(
            idxr.can_pool_paged(torch.empty((1, 4, args.dim), dtype=_BF, device=dev))
        )
        dummy = torch.empty((1, SEQ * 576), dtype=_BF, device=dev)
        g_hy, g_ix = LayerKVCache(dummy, SEQ, 0, HY_KV_TAG), LayerKVCache(
            idx_buf, SEQ, 0, INDEXER_KV_TAG
        )
        kv_w = TestLayeredKVCache([[g_hy, g_ix]])
        z1 = torch.zeros((1, 1), dtype=_I32, device=dev)
        ai = {HY_KV_TAG: _FakeAttn(z1), INDEXER_KV_TAG: _FakeAttn(tbl_1m)}
        S_cp = 4096
        c1m = PagedHy4Cache(args, kv_w, ai, K_1M - S_cp, S_cp, dev)
        hq, qr = bf(1, S_cp, args.dim, sc=0.1), bf(1, S_cp, args.q_lora_rank, sc=0.1)
        qp1m = torch.arange(K_1M - S_cp, K_1M, dtype=_I64, device=dev)[None]
        pos3 = qp1m[None].expand(3, 1, S_cp)
        tk1m, tl1m = idxr.topk_indices(
            hq,
            qr,
            None,
            pos3,
            c1m.indexer_position_ids,
            ends_1m,
            kv_limit=K_1M,
            allow_dense_shortcut=True,
            indexer_pool=c1m.indexer_pool_meta(0),
            k_max=K_1M,
            q_positions=qp1m,
        )
        self.assertEqual(
            (tuple(tk1m.shape), tuple(tl1m.shape)), ((1, S_cp, 2048), (1, S_cp))
        )
        ok_b = bool((tk1m[tk1m >= 0] < K_1M).all())
        self.assertTrue(ok_b and bool((tk1m <= qp1m.to(_I32)[..., None]).all()))
        self.assertLess((torch.cuda.max_memory_allocated(dev) - mem0) / (1024**3), 1.5)
        del idx_buf, kv_w, c1m, hq, qr, dummy
        torch.cuda.empty_cache()

        # 5. FlashMLA direct_paged_topk + direct_paged_window at 1M + S=18K Q-chunking
        kv1m = bf(N_BLK, SEQ * 576, sc=0.05)
        kv3d = kv1m.view(N_BLK * SEQ, 1, 576)
        base = dict(
            kc=bf(32, 192, 512, sc=0.05),
            vc=bf(32, 256, 512, sc=0.05),
            sink=torch.zeros(32, device=dev),
            kv_3d=kv3d,
            table=tbl_1m,
            seq=SEQ,
            stride_slots=SEQ,
            n_blocks=N_BLK,
            scale=256.0**-0.5,
        )
        rqg = lambda S, sc=0.05: tuple(bf(1, S, 32, d, sc=sc) for d in (192, 64, 256))
        qkw = lambda qg: dict(q_nope=qg[0], q_pe=qg[1], gate=qg[2])
        chk = lambda o, s: self.assertTrue(
            o is not None and tuple(o.shape) == (1, s, 8192) and torch.isfinite(o).all()
        )
        topk = lambda qg, tk, tl, **kw: flash_mla_decode.direct_paged_topk_flash_mla(
            topk_indices=tk,
            topk_length=tl,
            **{**base, "kv_lens": ends_1m, "width_limit": K_1M, **qkw(qg), **kw},
        )
        qg = rqg(S_cp)
        chk(topk(qg, tk1m, tl1m), S_cp)
        chk(
            flash_mla_decode.direct_paged_window_flash_mla(
                ends=ends_1m, q_len=S_cp, window=512, max_width=512, **base, **qkw(qg)
            ),
            S_cp,
        )
        del qg

        S_big = 18_000
        qgb = rqg(S_big)
        tkb = tk1m[:, :1].expand(1, S_big, 2048).contiguous()
        tlb = tl1m[:, :1].expand(1, S_big).contiguous()
        obig = topk(qgb, tkb, tlb)
        otail = topk(tuple(t[:, -16:] for t in qgb), tkb[:, -16:], tlb[:, -16:])
        chk(obig, S_big)
        self.assertLess(max_abs_diff(obig[:, -16:], otail), 1e-3)
        del obig, otail, qgb, tkb, tlb, kv1m, kv3d, tk1m, tl1m
        torch.cuda.empty_cache()

        # 6. >2 GiB KV pool probe (2M slots = 2.25 GiB)
        nb2 = N_BLK * 2
        kv2m = torch.zeros((nb2, SEQ * 576), dtype=_BF, device=dev)
        kv2m[-1].copy_(bf(SEQ * 576, sc=0.2))
        kvref, qg2, e2 = kv2m[-1:].contiguous(), rqg(8, 0.1), i64([SEQ])
        tk2 = (
            torch.arange(SEQ, dtype=_I32, device=dev)
            .view(1, 1, SEQ)
            .expand(1, 8, SEQ)
            .contiguous()
        )
        tl2 = torch.full((1, 8), SEQ, dtype=_I32, device=dev)
        p_run = lambda kv, nb, bid: topk(
            qg2,
            tk2,
            tl2,
            kv_3d=kv.view(nb * SEQ, 1, 576),
            table=i32([[bid]]),
            n_blocks=nb,
            kv_lens=e2,
            width_limit=SEQ,
        )
        o2m, oref = p_run(kv2m, nb2, nb2 - 1), p_run(kvref, 1, 0)
        self.assertTrue(torch.isfinite(o2m).all() and max_abs_diff(o2m, oref) < 1e-3)
        del kv2m, kvref
        torch.cuda.empty_cache()

        # 7. mla_materialize & ihc_epilogue int64 safety
        kn, vl, kr = bf(1, 4, 4096, 192), bf(1, 4, 4096, 256), bf(1, 4096, 64)
        k32, vout = mla_materialize.materialize_kv(kn, vl, kr)
        self.assertTrue(
            torch.equal(vout, vl) and torch.equal(k32[..., :192], kn.float())
        )
        kr_exp = kr[:, None].expand(1, 4, 4096, 64).float()
        self.assertTrue(torch.equal(k32[..., 192:], kr_exp))
        ah, gb = bf(64, 8192, 256), bf(1, 8192, 64 * 256)
        gated = ihc_epilogue_kernels.sigmoid_gate_mul_flash(ah, gb, 1, 8192)
        ref_g = ah.transpose(0, 1).reshape(1, 8192, 64 * 256) * torch.sigmoid(gb)
        self.assertLess(max_abs_diff(gated, ref_g), 2e-2)


if __name__ == "__main__":
    unittest.main()
