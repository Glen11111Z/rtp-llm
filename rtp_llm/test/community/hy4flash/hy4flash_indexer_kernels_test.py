"""Hy4-flash indexer kernel tests: pool, MQA, Ozaki, MXFP8, prune-expand, fast_topk."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash import flash_mla_decode as fmd
from rtp_llm.models_py.modules.hy4flash import indexer as idx_mod
from rtp_llm.models_py.modules.hy4flash import indexer_pool_kernels as ipk
from rtp_llm.models_py.modules.hy4flash import indexer_score_kernels as isk
from rtp_llm.models_py.modules.hy4flash import paged_kernels as pk
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.paged import _LayerPool
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as th

_CUDA = torch.cuda.is_available()
_SKIP = unittest.skipUnless(_CUDA, "requires CUDA")
_S16 = 16**-0.5 * 128**-0.5
_BF, _F32, _I32 = torch.bfloat16, torch.float32, torch.int32
_I64, _U8 = torch.long, torch.uint8


def _bf(*sh, s=0.2, dev="cuda"):
    return (torch.randn(*sh, device=dev) * s).to(_BF)


def _t(x, dt=_I32, dev="cuda"):
    return torch.tensor(x, dtype=dt, device=dev)


def _ar(*a, dt=None, dev="cuda"):
    return torch.arange(*a, dtype=dt, device=dev)


def _eq(tc, *pairs):
    for a, b in pairs:
        tc.assertTrue(torch.equal(a, b))


def _pos3(lo, hi, b, dev="cuda"):
    return _ar(lo, hi, dev=dev).view(1, 1, hi - lo).expand(3, b, -1).clone()


def _rtbl(b, npg, nb, dev="cuda"):
    p = torch.randperm(nb, device=dev, dtype=_I32)[: b * npg]
    return p.view(b, npg).contiguous()


def _lp(buf, tbl, seq, elem=128, dev="cuda"):
    if type(buf) is tuple:
        buf = torch.zeros((buf[0], seq * elem), dtype=buf[1], device=dev)
    lc = SimpleNamespace(layer_id=0, seq_size_per_block=seq, tag="indexer_kv")
    lc.kv_cache_base = buf
    return _LayerPool("indexer_kv", lc, tbl, elem)


def _min_ov(a, la, b, lb):
    af, bf_ = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    lf, l2 = la.reshape(-1).tolist(), lb.reshape(-1).tolist()
    return min(
        len(set(af[i, : lf[i]].tolist()) & set(bf_[i, : l2[i]].tolist()))
        / max(lf[i], 1)
        for i in range(len(lf))
    )


def _mqa_ref(q, kd, w, rl, *, scale=1.0, qc=None, qs=None, skip_oob=False):
    b, s, kl = q.shape[0], q.shape[1], kd.shape[1]
    qr = (
        torch.cat(
            [q[..., :-64], apply_hy4_rope(q[..., -64:], q[..., -64:], qc, qs)[0]], -1
        )
        if qc is not None
        else q
    )
    dots = torch.relu(qr.float() @ kd.float().unsqueeze(1).transpose(-1, -2))
    ref = ((w.float() * scale).unsqueeze(-2) @ dots).squeeze(-2).reshape(b * s, kl)
    in_b = _ar(kl, dev=q.device)[None, :] < rl.reshape(-1, 1)
    return (ref if skip_oob else ref.masked_fill(~in_b, float("-inf"))), in_b


def _pack(src, tbl, nb, seq):
    pl = torch.zeros((nb, seq, 128), dtype=src.dtype, device=src.device)
    for bi in range(src.shape[0]):
        for pi in range(tbl.shape[1]):
            s0, s1 = pi * seq, min(src.shape[1], (pi + 1) * seq)
            pl[int(tbl[bi, pi]), : s1 - s0].copy_(src[bi, s0:s1])
    return pl


def _setup(dev, **kw):
    ws, wdt = kw.pop("ws", 0.08), kw.pop("wdt", _F32)
    knr, apes = kw.pop("knr", False), kw.pop("apes", 0.1)
    seed = kw.pop("seed", None)
    ak = dict(n_layers=1, dim=256, q_lora_rank=kw.pop("ql", 128), v_head=256)
    ak.update(indexer_heads=16, indexer_head_dim=128, indexer_compress_ratio=4)
    ak.update(indexer_group_topk=kw.pop("gtopk", 64), index_topk=2048)
    ak.update(layer_types=["indexed_attention"], mlp_layer_types=["dense"])
    args = th.make_kernel_args(**ak, **kw)
    rope = Hy4Rope(args)
    lw = th.make_indexer_weights(args, str(dev), seed, scale=0.05, token_norm_dtype=_BF)
    for k in (Hy4W.hy4_indexer_kv_proj, Hy4W.hy4_indexer_kgate):
        lw[k] = (lw[k] * (ws / 0.05)).to(wdt)
    lw[Hy4W.hy4_indexer_ape] = lw[Hy4W.hy4_indexer_ape] * (apes / 0.05)
    if knr:
        lw[Hy4W.hy4_indexer_token_norm] = _bf(128, s=0.1, dev=dev) + 1.0
        lw[Hy4W.hy4_indexer_key_norm] = torch.randn(128, device=dev) * 0.2 + 1.0
    return args, rope, lw, idx_mod.Hy4CompressedIndexer(args, lw, rope)


def _chk_mqa(tc, got, ref, in_b, *, skip_oob=False, tol=2e-3):
    tc.assertIsNotNone(got)
    if not skip_oob:
        _eq(tc, (torch.isinf(got), torch.isinf(ref)))
    if in_b.any():
        tc.assertLess((got[in_b] - ref[in_b]).abs().max().item(), tol)


class IndexerPoolRecallAndTokenFp8Test(unittest.TestCase):
    def test_pool_epilogue_recall_and_token_fp8_oracle(self):
        c4 = torch.randn(2, 16, 4, 128)
        self.assertFalse(ipk._can_use_pool_epilogue(c4, c4, 4))
        with torch.enable_grad():
            lg0 = torch.randn(2, 100)
            _eq(self, (idx_mod._select_recall_set(lg0, 37), lg0.topk(37, -1).indices))
        if not _CUDA:
            return
        torch.manual_seed(0)
        v = torch.randn(2, 16, 4, 128, device="cuda")
        self.assertFalse(ipk._can_use_pool_epilogue(v.to(_BF), v, 4))
        self.assertFalse(ipk._can_use_pool_epilogue(v, v[..., :64], 4))
        with torch.enable_grad():
            self.assertFalse(ipk._can_use_pool_epilogue(v, v, 4))
        for is_1d in (0, 1):
            keys = _bf(2, 256, 128, s=0.5)
            wv = torch.randn(128, 128, device="cuda") * 0.05
            wg = torch.randn(128, 128, device="cuda") * 0.05
            a2 = torch.randn(4, 128, device="cuda") * 0.5 + _ar(4)[:, None] * 1.5
            ape = torch.randn(128, device="cuda") * 0.5 if is_1d else a2
            kn = torch.randn(128, device="cuda") * 0.5 + 1.0
            g0 = keys.reshape(2, 64, 4, 128).float()
            vals, gats = F.linear(g0, wv), F.linear(g0, wg)
            with torch.inference_mode():
                self.assertTrue(
                    ipk._can_use_pool_epilogue(vals, gats, 4, ape=ape, key_norm=kn)
                )
                got = ipk.pool_epilogue_fused(vals, gats, ape, kn, 4, 1e-5)
            p = (vals * (gats + ape).softmax(dim=2)).sum(dim=2)
            ref = (p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + 1e-5) * kn).to(_BF)
            gf, rf = got.float(), ref.float()
            ulp = (rf.abs() * 2**-8 + 2**-10) * 1.5
            self.assertLessEqual(((gf - rf).abs() > ulp).float().mean().item(), 1e-4)

        lg = torch.randn(3, 16384, device="cuda") * 3.0
        lg[:, 600:] = float("-inf")
        with torch.inference_mode():
            got = idx_mod._select_recall_set(lg, 511)
        ref = lg.topk(511, dim=-1, sorted=True).indices
        for r in range(3):
            gf = {i for i in got[r].tolist() if lg[r, i] != float("-inf")}
            tf = {i for i in ref[r].tolist() if lg[r, i] != float("-inf")}
            self.assertEqual(gf, tf)

        ak = dict(dim=256, q_lora_rank=128, qk_nope=64, qk_rope=64, n_layers=1)
        ak.update(mrope_section=[12, 10, 10], indexer_heads=32, indexer_head_dim=128)
        ak.update(index_topk=2048, use_compressed_indexer=False, indexer_types=["full"])
        args = th._mini_args(layer_types=["indexed_attention"], **ak)
        lw = th.make_indexer_weights(args, "cuda", 0, scale=0.1, token_norm_dtype=_BF)
        lw[Hy4W.hy4_indexer_key_norm] = torch.ones(128, device="cuda", dtype=_BF)
        lw[Hy4W.hy4_indexer_key_norm_b] = torch.zeros(128, device="cuda", dtype=_BF)
        idx = idx_mod.Hy4TokenIndexer(args, lw, Hy4Rope(args))
        hid, qr = _bf(2, 2, 256, s=0.3), _bf(2, 2, 128, s=0.3)
        ks, kv_t = _bf(2, 3072, 128, s=0.3), _t([512, 3000], _I64)
        pos = (kv_t[:, None] - 2 + _ar(2)).unsqueeze(0).expand(3, 2, 2)
        with torch.inference_mode():
            kw = dict(kv_limit=3072, allow_dense_shortcut=False)
            fast = idx.topk_indices(hid, qr, ks, pos, kv_t, use_fp8_kernel=True, **kw)
            ref = idx.topk_indices(hid, qr, ks, pos, kv_t, use_fp8_kernel=False, **kw)
        self.assertEqual(fast[0, 0].tolist(), ref[0, 0].tolist())
        ov = len(set(fast[1, 1].tolist()) & set(ref[1, 1].tolist()))
        self.assertGreaterEqual(ov, int(2048 * 0.85))


@_SKIP
class WaveCIndexerKernelsTest(unittest.TestCase):
    @torch.inference_mode()
    def test_bf16_mqa_paged_batched_large_s_tma_gc_and_cg(self):
        dev = torch.device("cuda")
        torch.manual_seed(42)
        a_r = th.make_kernel_args(n_layers=1, layer_types=["indexed_attention"])
        rope = Hy4Rope(a_r)
        r_nm = [[310, 64, 384, 17, 250, 128], [200, 384, 0, 95, 350, 5]]
        for seq, k in ((3, 192), (64, 384)):
            npg = (k + seq - 1) // seq
            nb, rs = 2 * npg + 4, seq * 128
            kd, tbl = _bf(2, k, 128), _rtbl(2, npg, nb)
            pool = _pack(kd, tbl, nb, seq).reshape(-1)
            q, w = _bf(2, 6, 16, 128), torch.randn(2, 6, 16, device=dev) * 0.1
            rl = _t(r_nm).clamp(max=k)
            ref, in_b = _mqa_ref(q, kd, w, rl)
            gp = isk.paged_bf16_mqa_logits(q, pool, tbl, w, rl, k, seq, rs, nb)
            _chk_mqa(self, gp, ref, in_b)
            _chk_mqa(self, isk.batched_bf16_mqa_logits(q, kd, w, rl), ref, in_b)

        def _both():
            o1 = isk.paged_bf16_mqa_logits(q, pool, tbl, w, rl, 384, 64, 8192, nb)
            return o1, isk.batched_bf16_mqa_logits(q, kd, w, rl)

        gr, (o1, o2) = th.capture_cuda_graph(_both, warmup_fn=_both)
        for t_ in (q, pool, kd):
            t_.normal_(0, 0.2)
        rl.copy_(torch.randint(16, 385, (2, 6), dtype=_I32, device=dev))
        gr.replay()
        torch.cuda.synchronize()
        _eq(self, *zip((o1, o2), _both()))

        for b, s, k, rot in ((1, 32, 256, 1), (7, 129, 640, 0)):
            q2, kd2, w2 = _bf(b, s, 16, 128), _bf(b, k, 128), _bf(b, s, 16, s=0.1)
            rl2 = torch.randint(1, k + 1, (b, s), dtype=_I32, device=dev)
            pr = torch.randint(0, 1024, (b, s), device=dev)
            qc, qs = rope.cos_sin(pr, "indexed_attention") if rot else (None, None)
            rkw = dict(scale=_S16, qc=qc, qs=qs, skip_oob=True)
            ref, in_b = _mqa_ref(q2, kd2, w2, rl2, **rkw)
            mkw = dict(head_scale=_S16, q_cos=qc, q_sin=qs, skip_oob_fill=True)
            for am in (0, 3):
                g = isk.batched_bf16_mqa_logits(q2, kd2, w2, rl2, algo_mode=am, **mkw)
                _chk_mqa(self, g, ref, in_b, skip_oob=True)

        tbl_p, k_seq = _rtbl(3, 4, 15), _bf(3, 209, 128)
        gk_p, qp = _pack(k_seq, tbl_p, 15, 64).view(-1, 128), _bf(3, 65, 16, 128)
        wp = _bf(3, 65, 16, s=0.1)
        rlp = torch.randint(8, 210, (3, 65), dtype=_I32, device=dev)
        pp = torch.randint(0, 1024, (3, 65), device=dev)
        qcp, qsp = rope.cos_sin(pp, "indexed_attention")
        ref_p, in_bp = _mqa_ref(qp, k_seq, wp, rlp, scale=_S16, qc=qcp, qs=qsp)
        pgkw = dict(seq=256, n_groups=209, head_scale=_S16, q_cos=qcp, q_sin=qsp)
        pgkw["skip_oob_fill"] = False
        pg_ms = (0, 2, 3) if isk._supports_hy4_score_cuda(dev) else (0, 3)
        for am in pg_ms:
            gp = isk.paged_group_bf16_mqa_logits(
                qp, gk_p, tbl_p, wp, rlp, algo_mode=am, **pgkw
            )
            _chk_mqa(self, gp, ref_p, in_bp)

        kt = _bf(2, 2048, 128, s=0.1)
        ref_k = weakref.ref(kt)
        ot = isk.batched_bf16_mqa_logits(
            q, kt, w, torch.full((2, 6), 2048, dtype=_I32, device=dev)
        )
        del kt, ot
        gc.collect()
        self.assertIsNone(ref_k())

    @torch.inference_mode()
    def test_ozaki_fp16_pooler_and_chunked_s(self):
        dev = torch.device("cuda")
        torch.manual_seed(7)

        def _cos(a, b):
            return F.cosine_similarity(
                a.float().flatten(), b.float().flatten(), 0
            ).item()

        for ws in (1e-4, 20.0):
            _, rope, _, ix = _setup(
                dev, heads=32, swa_heads=32, ws=ws, knr=True, apes=0.3
            )
            self.assertIsNotNone(ix._fp16_pool_weights)
            raw = torch.randn(2, 512, 128, device=dev)
            rms = torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + ix.eps)
            toks = (raw * rms).to(_BF)
            gp = _ar(0, 512, 4)[None].expand(2, -1)
            gc_, gs_ = rope.cos_sin(gp, "indexed_attention", allow_broadcast=True)
            g0 = toks.reshape(2, 128, 4, 128).float()
            w_p = (F.linear(g0, ix.key_gate_w) + ix.ape).softmax(2)
            p0 = (F.linear(g0, ix.key_value_w) * w_p).sum(2)
            pr = torch.rsqrt(p0.pow(2).mean(-1, keepdim=True) + ix.eps)
            pooled = (p0 * pr * ix.key_norm).to(_BF)
            ref_r = ix._partial_rope(pooled.unsqueeze(2), gc_, gs_).squeeze(2)
            gf16, wr = ix._pool_groups_maybe_rope(toks, g_cos=gc_, g_sin=gs_)
            pa = (toks, *ix._ozaki_weights, ix.ape, ix.key_norm, ix.eps)
            pkw = dict(B=2, n_groups=128, g_cos=gc_, g_sin=gs_, k_stride=512)
            g2bf = ipk.pool_groups_fused_bf16(*pa, fp16_weights=None, **pkw)
            self.assertTrue(wr and _cos(gf16, ref_r) > 0.99995)
            self.assertGreater(_cos(g2bf, ref_r), 0.99995)
            if ws == 1e-4:
                tb = _rtbl(2, 8, 20)
                fl = _pack(toks, tb, 20, 64).reshape(-1)
                pm = SimpleNamespace(flat=fl, table=tb, seq=64, row=8192, n_blocks=20)
                kw_p = dict(paged_pool=pm, B=2, k_max=512)
                gp_r, wr_p = ix._pool_groups_maybe_rope(
                    None, g_cos=gc_, g_sin=gs_, **kw_p
                )
                gp_n, wn_p = ix._pool_groups_maybe_rope(None, **kw_p)
                self.assertTrue(wr_p and not wn_p and _cos(gp_n, pooled) > 0.99998)
                _eq(self, (gp_r, gf16))
                huge = toks.clone()
                huge[0, 0, 0] = _t(1e5, _BF)
                oh = ix._pool_groups_maybe_rope(huge, g_cos=gc_, g_sin=gs_)[0]
                self.assertTrue(torch.isfinite(oh).all())

        hc, qrc, gkc = _bf(1, 19, 256), _bf(1, 19, 128), _bf(1, 600, 128)
        gpc, qpc = _ar(0, 2400, 4)[None], _ar(2200, 2219)[None]
        qt, kt = _bf(1, 19, 32, 128), _bf(1, 600, 128)
        hwt, rlt = _bf(1, 19, 32), _ar(540, 559)[None]
        a_tk = (qt, kt, hwt, rlt, 512, 1, 19, 600)
        r_rec = ix.group_recall(hc, qrc, gkc, gpc, qpc, qpc // 4)
        r_tok = idx_mod._bf16_token_topk(*a_tk, head_scale=0.05)
        with mock.patch.object(idx_mod, "_INDEXER_LOGITS_MAX_ELEMS", 4800):
            g_rec = ix.group_recall(hc, qrc, gkc, gpc, qpc, qpc // 4)
            g_tok = idx_mod._bf16_token_topk(*a_tk, head_scale=0.05)
            _eq(self, (g_rec, r_rec), (g_tok, r_tok))

    @torch.inference_mode()
    def test_prune_expand_q_rope_bf16_topk_and_phys_cg(self):
        dev = torch.device("cuda")
        torch.manual_seed(123)
        a8, rope, lw, idx_f8 = _setup(
            dev, ql=256, wdt=_BF, apes=0.05, gtopk=512, fp8_kv_cache=True
        )
        a0 = Hy4Args(**{**vars(a8), "fp8_kv_cache": False})
        idx_bf = idx_mod.Hy4CompressedIndexer(a0, lw, rope)

        kvl = _t([140, 2050, 3071], _I64)
        own = (kvl[:, None] - 6 + _ar(6)) // 4
        m3 = _ar(768)[None] >= own.reshape(-1, 1)
        lg = torch.randn(18, 768, device=dev).masked_fill(m3, float("-inf"))
        tbl, tk = _rtbl(3, 24, 78), idx_mod._fast_topk_raw(lg, 512, 768, row_lens=own)
        rec = isk.fast_topk_prune_one_triton(lg, tk, append_val=own.reshape(-1))
        rl_i, rl_l = isk.expand_group_recall_to_token_topk(
            rec.view(3, 6, 512), kvl, 3072, 4, 2048
        )
        self.assertEqual(rl_l[0].tolist(), [135, 136, 137, 138, 139, 140])
        _eq(self, (rl_i[0, 5, :140], _ar(140, dt=_I32)))
        rp_i, rp_l = fmd._translate_topk_to_phys_slots(
            rl_i, kvl, tbl, 128, 128, 78, 3072, topk_length_in=rl_l
        )
        pkw = dict(table=tbl, seq=128, stride_slots=128, n_blocks=78)

        def _pr(**kw):
            return isk.prune_expand_group_recall_to_topk(
                lg, tk, kvl, 3, 6, 3072, 4, 2048, **kw
            )

        for phys, (ri, rl) in ((False, (rl_i, rl_l)), (True, (rp_i, rp_l))):
            kw = pkw if phys else {}
            _eq(self, *zip(_pr(**kw), (ri, rl)))
            gi, gl = _pr(out_width=2112, **kw)
            self.assertEqual(tuple(gi.shape), (18, 1, 2112) if phys else (3, 6, 2112))
            _eq(self, (gl, rl), (gi[..., :2048], ri))
            self.assertTrue((gi[..., 2048:] == -1).all())
            ob = torch.empty((18, 2112), dtype=_I32, device=dev)
            _eq(self, *zip(_pr(out_idx=ob, out_width=2112, **kw), (gi, gl)))
        bad = torch.empty((18, 2048), dtype=_I32, device=dev)
        self.assertIsNone(_pr(out_idx=bad, out_width=2112))

        qr, pos = _bf(4, 6, 16, 128, s=0.3), torch.randint(0, 512, (4, 6), device=dev)
        cb, sb = rope.cos_sin(pos, "indexed_attention")
        c1, s1 = rope.cos_sin(pos[:1], "indexed_attention")
        ws = _bf(4, 12, 16, s=1.0)[:, ::2, :]
        e0 = torch.empty((0, 6, 16, 128), dtype=_BF, device=dev)
        w0 = torch.empty((0, 6, 16), dtype=_BF, device=dev)
        self.assertEqual(len(isk.q_rope_mxfp8_quant(qr, cb, sb)), 2)
        self.assertEqual(len(isk.q_rope_mxfp8_quant(e0, weights=w0)), 3)
        for ci, si, wi in ((cb, sb, ws), (c1, s1, ws.float()), (None, None, ws)):
            rq, rsf = isk.q_rope_mxfp8_quant(qr, ci, si)
            gq, gsf, ghw = isk.q_rope_mxfp8_quant(
                qr, ci, si, weights=wi, head_scale=0.022
            )
            ew = (wi.reshape(24, 16).float() * 0.022).to(_BF)
            _eq(self, (gq.view(_U8), rq.view(_U8)), (gsf, rsf), (ghw, ew))

        rl_v3 = torch.randint(4096, 16385, (16,), dtype=_I32, device=dev)
        buf = torch.randn((16, 16896), dtype=_BF, device=dev)[:, :16384]
        ib = idx_mod._fast_topk_raw(buf, 2048, 16384, row_lens=rl_v3)
        if_ = idx_mod._fast_topk_raw(
            buf.float().contiguous(), 2048, 16384, row_lens=rl_v3
        )
        sv1 = buf.gather(1, ib.long()).float().sort(-1).values
        sv2 = buf.gather(1, if_.long()).float().sort(-1).values
        _eq(self, (sv1, sv2))

        tb2, pl2 = _rtbl(2, 32, 68), _bf(68 * 128, 128).view(68, 16384)
        lp2, kvl2 = _lp(pl2, tb2, 128), _t([2100, 4096], _I64)
        hg, qrg = _bf(2, 6, 256), _bf(2, 6, 256)
        p2q = (kvl2[:, None] - 6 + _ar(6))[None].expand(3, -1, -1).contiguous()
        p2k, meta2 = _pos3(0, 4096, 2), (tb2, 128, 128, 68)
        kw2 = dict(kv_limit=4096, indexer_pool=lp2, k_max=4096)
        a2 = (hg, qrg, None, p2q, p2k, kvl2)
        for is_f8, mod in ((True, idx_f8), (False, idx_bf)):
            li, ll = mod.topk_indices(*a2, **kw2)
            for ap in (False, True):
                pkw2 = {**kw2, "kv_phys_meta": meta2, "allow_pad_split_kv": ap}
                pi, pl, up = mod.topk_phys_indices(*a2, **pkw2)
                ew = (
                    fmd.choose_sparse_padded_topk(12, 2048, is_fp8_kv=is_f8)
                    if ap
                    else 2048
                )
                self.assertTrue(up and tuple(pi.shape) == (12, 1, ew))
                if ap:
                    tkw = dict(topk_length_in=ll, is_fp8_kv=is_f8)
                    rp, rl_ = fmd._translate_topk_to_phys_slots(
                        li, kvl2, *meta2, 4096, **tkw
                    )
                    _eq(self, (pi[..., :2048], rp[..., :2048]), (pl, rl_))

        gkw = {**kw2, "kv_phys_meta": meta2, "allow_dense_shortcut": True}
        gkw["sequential_group_positions"] = True

        def _run_tp():
            return idx_bf.topk_phys_indices(*a2, **gkw)

        gr, (cp, cl, cis) = th.capture_cuda_graph(_run_tp, warmup_fn=_run_tp)
        for t_ in (hg, qrg, pl2):
            t_.normal_(0, 0.2)
        kvl2.copy_(_t([300, 2400], _I64))
        gr.replay()
        torch.cuda.synchronize()
        ep, el, eis = _run_tp()
        self.assertTrue(cis and eis)
        _eq(self, (cp, ep), (cl, el))

    @torch.inference_mode()
    def test_sm100_fp8_132b_mxfp8_mqa_qr2_and_step_index_cache(self):
        dev = torch.device("cuda")
        if not (
            isk._supports_hy4_score_cuda(dev) and isk._supports_mxfp8_paged_mqa(dev)
        ):
            self.skipTest("SM100+ DeepGEMM MXFP8 paged MQA required")
        torch.manual_seed(505)
        a8, rope, lw, idx_f8 = _setup(
            dev, ql=256, wdt=_BF, apes=0.05, gtopk=512, fp8_kv_cache=True
        )
        idx_bf = idx_mod.Hy4CompressedIndexer(
            Hy4Args(**{**vars(a8), "fp8_kv_cache": False}), lw, rope
        )
        tb, tk_bf = _rtbl(2, 32, 68), _bf(2, 4096, 128, s=0.4)
        lp_bf, lp_f8 = _lp((68, _BF), tb, 128, 128), _lp((68, _U8), tb, 128, 132)
        st0 = torch.zeros(2, dtype=_I64, device=dev)
        lp_bf.write(st0, tk_bf, validate=True)
        lp_f8.write(st0, pk.pack_indexer_kv_fp8(tk_bf), validate=True)
        kvl32 = torch.full((2,), 4096, dtype=_I64, device=dev)
        h32, q32 = _bf(2, 32, 256, s=0.25), _bf(2, 32, 256, s=0.25)
        a32 = (h32, q32, None, _pos3(4064, 4096, 2), _pos3(0, 4096, 2), kvl32)
        k4 = dict(kv_limit=4096, k_max=4096)
        ibf, lbf = idx_bf.topk_indices(*a32, indexer_pool=lp_bf, **k4)
        if8, lf8 = idx_f8.topk_indices(*a32, indexer_pool=lp_f8, **k4)
        _eq(self, (lbf, lf8))
        self.assertGreaterEqual(_min_ov(ibf, lbf, if8, lf8), 0.85)

        gkb = idx_f8._get_or_alloc_group_cache(lp_f8, is_mxfp8_gk=True)[0]
        mk0 = dict(seq=128, n_groups=205, head_scale=1.0, skip_oob_fill=False)
        le = isk.paged_mxfp8_mqa_logits(
            _bf(1, 4, 16, 128),
            gkb,
            tb[:1],
            _bf(1, 4, 16),
            _t([[0, 17, 137, 200]]),
            **mk0,
        )
        self.assertTrue(
            tuple(le.shape) == (4, 205) and torch.isfinite(le[1, :17]).all()
        )

        qr, wi = _bf(2, 4, 16, 128, s=0.3), _bf(2, 4, 16, s=1.0)
        cb, sb = rope.cos_sin(
            torch.randint(0, 512, (2, 4), device=dev), "indexed_attention"
        )
        tb_cg, rl_cg = tb.clone(), _t([[100, 101, 60, 61], [240, 241, 80, 81]])
        kw_m = dict(seq=128, n_groups=1024, head_scale=0.022, q_cos=cb, q_sin=sb)
        kw_m["skip_oob_fill"] = True

        def _mqa_c(sc):
            return isk.paged_mxfp8_mqa_logits(
                qr, gkb, tb_cg, wi, rl_cg, step_index_cache=sc, **kw_m
            )

        _mqa_c({})
        cg, (o0, o1) = th.capture_cuda_graph(
            lambda: ((s_ := {}), (_mqa_c(s_), _mqa_c(s_)))[1]
        )
        rl_cg.copy_(_t([[200, 50, 51, 52], [10, 11, 12, 13]]))
        tb_cg.copy_(tb.flip(0))
        cg.replay()
        torch.cuda.synchronize()
        ref_cg = _mqa_c(None)
        mm = _ar(1024, dt=_I32)[None] < rl_cg.reshape(-1, 1)
        _eq(self, (o0[mm], ref_cg[mm]), (o1[mm], ref_cg[mm]))

        dg_real = isk._get_deep_gemm_mqa()
        if dg_real is not None:
            tb4 = _ar(128, dt=_I32).view(4, 32).contiguous()
            lp4 = _lp((130, _U8), tb4, 128, 132)
            kvl4, sc4 = torch.full((4,), 4096, dtype=_I64, device=dev), {}
            p4q, p4k = _pos3(4088, 4096, 4), _pos3(0, 4096, 4)
            a4 = (_bf(4, 8, 256), _bf(4, 8, 256), None, p4q, p4k, kvl4)
            w_m = dg_real.get_paged_mqa_logits_metadata
            p1 = mock.patch.object(idx_mod, "_INDEXER_LOGITS_MAX_ELEMS", 2 * 8 * 1024)
            p2 = mock.patch.object(dg_real, "get_paged_mqa_logits_metadata", wraps=w_m)
            with p1, p2 as spy_m:
                fn_i = idx_f8.topk_indices
                r1, r2, rf = [
                    fn_i(*a4, indexer_pool=lp4, step_index_cache=s_, **k4)
                    for s_ in (sc4, sc4, None)
                ]
            self.assertEqual(spy_m.call_count, 4)
            _eq(self, (r1[0], rf[0]), (r1[1], rf[1]), (r2[0], rf[0]), (r2[1], rf[1]))


@_SKIP
class AdversarialIndexerPagedCacheTest(unittest.TestCase):
    @torch.inference_mode()
    def test_03_adversarial_paged_cache_correctness(self):
        dev = torch.device("cuda:0")
        torch.manual_seed(42)

        def _mk():
            kw = dict(norm_eps=1e-6, ws=0.02, knr=True, apes=0.02, gtopk=512, seed=99)
            return _setup(dev, **kw)[3]

        kv_base = torch.zeros((24, 8192), dtype=_BF, device=dev)
        tbl = _ar(16, dt=_I32, dev=dev).view(2, 8).contiguous()
        idx, pool, ip0 = _mk(), _lp(kv_base, tbl, 64), _pos3(0, 512, 2, dev)
        h, qr = _bf(2, 1, 256, dev=dev), _bf(2, 1, 128, dev=dev)
        pk0 = dict(kv_limit=512, indexer_pool=pool, k_max=512)

        def ver(pos, kvl, hi=h, qri=qr, ip_v=None, sp=True, ws=None, got=None):
            ip = ip0 if ip_v is None else ip_v
            kw = {**pk0, "sequential_group_positions": sp, "write_starts": ws}
            gi, gl = got or idx.topk_indices(hi, qri, None, pos, ip, kvl, **kw)
            pt = pool.flat.view(24, 64, 128)[tbl.long()].reshape(2, 512, 128)
            ek = dict(kv_limit=512, indexer_pool=None, k_max=512)
            ei, el = _mk().topk_indices(
                hi, qri, pt, pos, ip, kvl, sequential_group_positions=False, **ek
            )
            _eq(self, (gl, el))
            self.assertGreaterEqual(_min_ov(gi, gl, ei, el), 0.99)

        for i in range(16):
            kv_base[i].copy_(_bf(8192, s=0.5, dev=dev))
        for kv_v in (64, 65, 129):
            kvl, o = _t([kv_v, kv_v], _I64, dev), ((kv_v - 1) % 64) * 128
            for bi in range(2):
                bid = int(tbl[bi, (kv_v - 1) // 64])
                kv_base[bid, o : o + 128].copy_(_bf(128, dev=dev))
            p_v = torch.full((3, 2, 1), kv_v - 1, dtype=_I64, device=dev)
            ver(p_v, kvl, ws=kvl - 1)

        hv, qrv = _bf(2, 6, 256, dev=dev), _bf(2, 6, 128, dev=dev)
        pv, k72 = _pos3(66, 72, 2, dev), _t([72, 72], _I64, dev)
        for _ in range(2):
            kv_base[int(tbl[0, 1]), 256:1024].copy_(_bf(768, s=1.0, dev=dev))
            ver(pv, k72, hv, qrv, ws=_t([66, 66], _I64, dev))

        kvl260 = _t([260, 260], _I64, dev)
        p259 = torch.full((3, 2, 1), 259, dtype=_I64, device=dev)
        upds = (
            ((1, 2, int(tbl[0, 0])), (0, 0, 18)),
            ((1, 0, 18), (0, 1, 19)),
            ((0, 3, 19), (0, 1, 20)),
        )
        for upd in upds:
            for bi, slot, bid in upd:
                tbl[bi, slot] = bid
                kv_base[bid].copy_(_bf(8192, s=0.5, dev=dev))
            ver(p259, kvl260)
        kv_base[20, 17 * 128 : 18 * 128].copy_(_bf(128, s=2.0, dev=dev))
        ver(p259, kvl260)

        wsg, kvg = _t([260, 260], _I64, dev), _t([261, 261], _I64, dev)
        pg = torch.full((3, 2, 1), 260, dtype=_I64, device=dev)
        gkw = {**pk0, "sequential_group_positions": True, "rope_cache": {}}
        gkw["write_starts"] = wsg

        def _rg():
            return idx.topk_indices(h, qr, None, pg, ip0, kvg, **gkw)

        gr, out_g = th.capture_cuda_graph(_rg, warmup_fn=_rg)
        wsg.fill_(264)
        kvg.fill_(265)
        pg.fill_(264)
        kv_base[20].copy_(_bf(8192, s=0.5, dev=dev))
        gr.replay()
        torch.cuda.synchronize()
        ver(pg, kvg, got=out_g)
        ip_m = ip0.clone()
        ip_m[1, 0, 64:128] += 13
        ver(pg, kvg, ip_v=ip_m, sp=False)


@_SKIP
class FastTopkEdgeCaseTest(unittest.TestCase):
    def test_zero_batch_and_tied_bin_overflow(self):
        try:
            from rtp_llm.ops import rtp_llm_ops as ops

            _ = (ops.fast_topk_v2, ops.fast_topk_v2_variable)
            _ = (ops.fast_topk_transform_fused, ops.fast_topk_transform_ragged_fused)
        except (ImportError, AttributeError):
            self.skipTest("fast_topk ops not available")
        dev = torch.device("cuda:0")
        sc0 = torch.empty((0, 4096), device=dev)
        l0 = torch.empty((0,), dtype=_I32, device=dev)
        o2k = torch.empty((0, 2048), dtype=_I32, device=dev)
        ops.fast_topk_v2(sc0, o2k, l0, None)
        for tk in (512, 1024, 2048):
            ops.fast_topk_v2_variable(
                sc0, torch.empty((0, tk), dtype=_I32, device=dev), l0, None, tk
            )
        z1 = torch.zeros((1,), dtype=_I32, device=dev)
        ops.fast_topk_transform_fused(sc0, l0, o2k, None, z1, None)
        ops.fast_topk_transform_ragged_fused(sc0, l0, o2k, l0, None)
        torch.cuda.synchronize(dev)

        ovf = ((21000, 18000, 1.1), (24000, 20000, 1.0001), (20000, 20000, 1.0))
        for n, cut, tv in ovf:
            row, lens = torch.full((1, n), 1.0, device=dev), _t([n], _I32, dev)
            row[0, cut:] = tv
            for tk in (512, 1024, 2048):
                out = torch.empty((1, tk), dtype=_I32, device=dev)
                if tk == 2048:
                    ops.fast_topk_v2(row, out, lens, None)
                else:
                    ops.fast_topk_v2_variable(row, out, lens, None, tk)
                nt = n - cut
                a0 = _ar(0, max(0, tk - nt), dt=_I64, dev=dev)
                a1 = _ar(cut, min(n, cut + tk), dt=_I64, dev=dev)
                _eq(self, (torch.sort(out[0].to(_I64)).values, torch.cat([a0, a1])))


if __name__ == "__main__":
    unittest.main()
