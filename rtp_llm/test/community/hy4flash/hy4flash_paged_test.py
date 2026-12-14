"""Hy4-flash paged KV-cache bridge, batched decode, and Triton paged-kernel tests."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import rtp_llm.models_py.modules.hy4flash.paged_kernels as pk
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel, Hy4FlashModel
from rtp_llm.models_py.modules.hy4flash import (
    fused_kv_write,
    indexer_score_kernels,
    nvfp4_kv_kernels,
)
from rtp_llm.models_py.modules.hy4flash.paged import (
    HY_KV_ENTRY_BYTES_FP8,
    SWA_KV_TAG,
    CpPrefillPlan,
    PagedHy4Cache,
    _CpSeg,
    _LayerPool,
    _resolve_positions,
    _splice_image_rows,
    _windows_ngram,
    _windows_ngram_batched,
    prepare_image_plan,
)
from rtp_llm.models_py.modules.hy4flash.transformer import build_ngram_tokens
from rtp_llm.ops.compute_ops import PyModelInputs
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as H

torch.manual_seed(5)

TOL, EXACT = dict(rtol=1e-2, atol=1e-2), dict(rtol=0, atol=0)
TPB, NUM_BLOCKS, _CUDA = 3, 16, torch.cuda.is_available()
_BF, _I32, _I64, _U8 = torch.bfloat16, torch.int32, torch.long, torch.uint8
_ac = torch.testing.assert_close
_eq = torch.equal
_rbf = lambda shp, sc=0.5, dev="cuda": (torch.randn(shp, device=dev) * sc).to(_BF)
_i32 = lambda x, dev="cuda": torch.tensor(x, dtype=_I32, device=dev)
_i64 = lambda x, dev="cuda": torch.tensor(x, dtype=_I64, device=dev)
_no_gate = lambda: patch.object(pk, "_paged_gate", lambda *a, **k: False)
_attn = lambda cs, dev, fb=0, tags=None: H.build_paged_test_attention_inputs(
    list(cs), TPB, dev, fb, tags
)
_ns = lambda tag, seq, base: SimpleNamespace(
    layer_id=0, tag=tag, seq_size_per_block=seq, kv_cache_base=base
)


_cos = lambda a, b: float(
    torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0)
)
_pos3 = lambda st, ln, dev: (
    torch.arange(st, st + ln, dtype=_I64, device=dev).view(1, 1, ln).expand(3, 1, ln)
)


def _amap(tbl, dev, tags=("hy_kv", "indexer_kv", "swa_kv"), pre=None, cpu=True):
    kw = {} if pre is None else {"is_prefill": pre}
    return {t: H._FakeAttn(tbl.to(dev), tbl.cpu() if cpu else None, **kw) for t in tags}


def _set_step(amap, starts, counts, dev, mode="d"):
    up = mode != "d"
    pfx = _i32(starts if up else [0] * len(starts), dev)
    il, sl = _i32(counts, dev), _i32([] if up else starts, dev)
    for e in amap.values():
        e.is_prefill, e.is_target_verify = mode == "p", mode == "v"
        e.prefix_lengths, e.input_lengths, e.sequence_lengths = pfx, il, sl


def _step(m, amap, row, starts, counts, dev, mode="d", win=None):
    _set_step(amap, starts, counts, dev, mode)
    inp = PyModelInputs(input_ids=row.to(_I32).to(dev), attention_inputs=amap)
    if win is not None:
        inp.engram_token_windows = win
    return m.forward(inp).hidden_states


def _pdec(m, amap, ids_l, starts, dev, win=None):
    row = torch.stack([r[st] for r, st in zip(ids_l, starts)])
    return _step(m, amap, row, starts, [1] * len(starts), dev, "d", win)


def _oracle(m, ids, cache, st, cnt):
    a, dev = m.hy4_args, m.transformer.embed.device
    il = ids.to(dev).long()
    h = m.transformer.embed[il[st : st + cnt].view(1, cnt)]
    pos = torch.arange(st, st + cnt, device=dev).view(1, cnt)
    ng = msk = None
    if a.engram_layer_ids:
        ng = build_ngram_tokens(il[None], None, a.engram_pad_id, a.engram_max_ngram)
        ng = ng[:, st : st + cnt]
        ok = (il != a.image_token_id) & (il != a.video_token_id)
        msk = (ok & (il != a.engram_pad_id))[st : st + cnt].view(1, cnt)
    ixp = torch.arange(st + cnt, device=dev)[None]
    kw = dict(cache=cache, ngram_tokens=ng, engram_mask=msk, indexer_position_ids=ixp)
    return m.transformer.forward(hidden=h, position_ids=pos, **kw)


def _rids(a, tot, dev):
    lo = max(a.engram_pad_id, a.video_token_id) + 1
    return torch.randint(
        0 if lo >= a.vocab_size else lo, a.vocab_size, (tot,), device=dev
    )


def _prefill_batch(m, totals, ids, dev, cnts=None, wins=None):
    cnts, nxt = ([t - 2 for t in totals] if cnts is None else cnts), 0
    for i, t in enumerate(totals):
        pm, c = _attn([t], dev, nxt), cnts[i]
        nxt += -(-t // TPB)
        got = _step(
            m, pm, ids[i][:c], [0], [c], dev, "p", None if wins is None else wins[i]
        )
        _ac(got, _oracle(m, ids[i], H.OracleKVCache(), 0, c)[0, :c], **TOL)


def _decode_vs_oracle(test, m, totals, starts, dev, *, engram=False):
    ids = [_rids(m.hy4_args, t, dev) for t in totals]
    wp = (
        [H.make_engram_windows(ids[i], 0, t - 2) for i, t in enumerate(totals)]
        if engram
        else None
    )
    _prefill_batch(m, totals, ids, dev, wins=wp)
    full = [_oracle(m, r, H.OracleKVCache(), 0, t) for r, t in zip(ids, totals)]
    dmap, cur = _attn(totals, dev), list(starts)
    for _ in range(2):
        wins = None
        if engram:
            wins = torch.cat(
                [H.make_engram_windows(r, st, 1) for r, st in zip(ids, cur)], 0
            )
            ng_b, lv_b = _windows_ngram_batched(m.hy4_args, wins, len(totals), 1)
            for i in range(len(totals)):
                ng_r, lv_r = _windows_ngram(m.hy4_args, wins, i, 1)
                test.assertTrue(_eq(ng_b[i], ng_r[0]) and _eq(lv_b[i], lv_r[0]))
        got = _pdec(m, dmap, ids, cur, dev, wins)
        for i in range(len(totals)):
            _ac(got[i : i + 1], full[i][:, cur[i]], **TOL)
        cur = [s + 1 for s in cur]


def _fresh_model(a, dev, n_blk=NUM_BLOCKS, max_bs=8):
    mw = H.make_fake_model_weights(a, True, dev, fp8_attn=False)
    m = Hy4FlashModel(
        H.make_fake_model_config(a), None, mw, max_generate_batch_size=max_bs
    )
    m._ckpt_path = None
    with tempfile.TemporaryDirectory() as tmp:
        if a.engram_layer_ids:
            H.write_fake_engram_ckpt(tmp, a)
            m._ckpt_path = tmp
        assert m.initialize(SimpleNamespace(kv_cache=None))
    m.kv_cache = H.build_paged_test_cache(a, TPB, n_blk, dev)
    return m


def _chk_packed(test, m, amap, ids, full, starts, counts, dev):
    flat = torch.cat([r[s : s + c] for r, s, c in zip(ids, starts, counts)])
    got, off = _step(m, amap, flat, starts, counts, dev, "p"), 0
    for i, (s, c) in enumerate(zip(starts, counts)):
        _ac(got[off : off + c], full[i][0, s : s + c], **TOL)
        off += c


_ka = lambda lt, **kw: H.make_kernel_args(
    n_layers=1, dim=128, v_head=256, layer_types=[lt], mlp_layer_types=["dense"], **kw
)


class PagedStepwiseAndBatchedOracleTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.dev = "cuda" if _CUDA else "cpu"
        self.args = H._mini_args()
        self.model = _fresh_model(self.args, self.dev)

    def test_prefill_chunks_and_decode_match_oracle(self):
        am, ids = _attn([10], self.dev), _rids(self.args, 10, self.dev)
        full, oc = _oracle(self.model, ids, H.OracleKVCache(), 0, 10), H.OracleKVCache()
        for st, cnt in ((0, 2), (2, 2), (4, 1)):
            got = _step(self.model, am, ids[st : st + cnt], [st], [cnt], self.dev, "p")
            _ac(got, full[0, st : st + cnt], **TOL)
            _ac(got, _oracle(self.model, ids, oc, st, cnt)[0], **TOL)
        for step in range(5, 10):
            got = _pdec(self.model, am, [ids], [step], self.dev)
            _ac(got, full[:, step], **TOL)
            _ac(got, _oracle(self.model, ids, oc, step, 1)[0], **TOL)
        self.assertEqual(oc.kv_len(0), 10)

    def test_packed_prefill_swa_indexer_and_decode_oracle(self):
        ts = (8, 5, 7)
        ids, pm = [_rids(self.args, t, self.dev) for t in ts], _attn(ts, self.dev)
        full = [
            _oracle(self.model, r, H.OracleKVCache(), 0, t) for r, t in zip(ids, ts)
        ]
        for st, cnt in (([0, 0, 0], [4, 2, 5]), ([4, 2, 5], [3, 2, 1])):
            _chk_packed(self, self.model, pm, ids, full, st, cnt, self.dev)
        got = _pdec(self.model, pm, ids, [7, 4, 6], self.dev)
        for i, st in enumerate((7, 4, 6)):
            _ac(got[i : i + 1], full[i][:, st], **TOL)
        for uc in (True, False):
            a = H._mini_args(sliding_window=4, use_compressed_indexer=uc)
            m, rts = _fresh_model(a, self.dev), (11, 6)
            ri, rpm = [_rids(a, t, self.dev) for t in rts], _attn(rts, self.dev)
            rf = [_oracle(m, r, H._TestRefKVCache(), 0, t) for r, t in zip(ri, rts)]
            for st, cnt in (([0, 0], [6, 2]), ([6, 2], [5, 4])):
                _chk_packed(self, m, rpm, ri, rf, st, cnt, self.dev)

    def test_batched_decode_poison_and_target_verify(self):
        _decode_vs_oracle(self, self.model, (10, 6, 3), [8, 4, 1], self.dev)
        ts = (8, 6)
        ids = [_rids(self.args, t, self.dev) for t in ts]
        dm, starts = _attn(ts, self.dev), [6, 4]
        for e in dm.values():
            for i, t in enumerate(ts):
                e.kv_cache_kernel_block_id_device[i, -(-t // TPB) :] = NUM_BLOCKS - 1
        _prefill_batch(self.model, ts, ids, self.dev)
        for gs in self.model.kv_cache._groups:
            for g in gs:
                g.kv_cache_base[NUM_BLOCKS - 1, :] = float("nan")
        got = _pdec(self.model, dm, ids, starts, self.dev)
        self.assertTrue(torch.isfinite(got.float()).all())
        _prefill_batch(self.model, ts, ids, self.dev)
        nxt = 0
        for i, t in enumerate(ts):
            am1 = _attn([t], self.dev, nxt)
            b1 = _pdec(self.model, am1, [ids[i]], [starts[i]], self.dev)
            nxt += -(-t // TPB)
            _ac(got[i : i + 1], b1, **TOL)
        w, pfxs = 3, [5, 3]
        _prefill_batch(self.model, ts, ids, self.dev, pfxs)
        full = [
            _oracle(self.model, r, H.OracleKVCache(), 0, t) for r, t in zip(ids, ts)
        ]
        row = torch.cat([r[p : p + w] for r, p in zip(ids, pfxs)])
        vg = _step(self.model, _attn(ts, self.dev), row, pfxs, [w, w], self.dev, "v")
        for i, p in enumerate(pfxs):
            _ac(vg[i * w : (i + 1) * w], full[i][0, p : p + w], **TOL)


class PagedEngramSpliceAndGuardsTest(unittest.TestCase):
    def test_engram_windows_and_image_splice(self):
        torch.manual_seed(5)
        a = H._mini_args(engram_layer_ids=[1])
        m = _fresh_model(a, "cpu")
        ids_ng = _i32([11, 5, 9, 4, 13, 6], "cpu")
        ng, msk = _windows_ngram(a, H.make_engram_windows(ids_ng, 0, 6), 0, 6)
        ref = build_ngram_tokens(
            ids_ng.view(1, -1).long(), None, a.engram_pad_id, a.engram_max_ngram
        )
        _ac(ng, ref, **EXACT)
        self.assertTrue(bool(msk.all()))
        _decode_vs_oracle(self, m, (10, 8), [8, 6], "cpu", engram=True)
        am = _attn([10], "cpu")
        _set_step(am, [5], [1], "cpu", "d")
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_ENGRAM_HISTORY_MISSING"):
            m.forward(PyModelInputs(input_ids=ids_ng[5:6], attention_inputs=am))

        a2, C = H._mini_args(), H._mini_args().dim
        empty_mm = H._FakeInputs(multimodal_inputs=H._FakeMM([]))
        self.assertIsNone(prepare_image_plan(empty_mm, "cpu"))
        mk = lambda fs, ls: prepare_image_plan(
            H._FakeInputs(multimodal_inputs=H._FakeMM(fs, _i32(ls, "cpu"))), "cpu"
        )
        fs = [torch.randn(3, C, dtype=_BF), torch.randn(2, C, dtype=_BF)]
        pl = mk(fs, [2, 6])
        self.assertEqual((pl[0].shape, pl[2]), ((5, C), [3, 2]))
        ns, i10 = SimpleNamespace(_image_plan=pl), torch.arange(10, dtype=_I32)
        out = _splice_image_rows(ns, torch.zeros(1, 10, C, dtype=_BF), i10, 0, 10)
        self.assertTrue(_eq(out[0, 2:5], fs[0]) and _eq(out[0, 6:8], fs[1]))
        cf = [torch.randn(4, C, dtype=_BF)]
        cns, z2 = SimpleNamespace(_image_plan=mk(cf, [1])), torch.zeros(
            1, 2, C, dtype=_BF
        )
        oc = _splice_image_rows(cns, z2, i10[:4], 2, 2)
        self.assertTrue(
            _eq(oc[0, 0], torch.zeros(C, dtype=_BF)) and _eq(oc[0, 1], cf[0][0])
        )
        m2, am2 = _fresh_model(a2, "cpu", 8, 4), _attn([10], "cpu")
        _set_step(am2, [0], [10], "cpu", "p")
        ids = _rids(a2, 10, "cpu").to(_I32)
        mm = H._FakeMM([torch.randn(3, C, dtype=_BF)], _i32([4], "cpu"))
        got = m2.forward(H._FakeInputs(ids, am2, multimodal_inputs=mm)).hidden_states
        pln = m2.forward(H._FakeInputs(ids, am2)).hidden_states
        self.assertTrue(not _eq(got, pln) and bool(torch.isfinite(got.float()).all()))

    def test_bridge_roundtrip_guards_and_empty_batch(self):
        a, dev = H._mini_args(), "cuda" if _CUDA else "cpu"
        cache, am = H.build_paged_test_cache(a, TPB, 8, "cpu"), _attn([4], "cpu")
        adp = lambda c=cache, at=am, st=0: PagedHy4Cache(
            a, c, at, st, 1, torch.device("cpu")
        )
        lat = _rbf((1, 1, a.kv_lora_rank), dev="cpu")
        rp = _rbf((1, 1, a.qk_rope), dev="cpu")
        keys = _rbf((1, 1, a.indexer_head_dim), dev="cpu")
        a0 = adp()
        gl, gr = a0.update(0, lat, rp)
        _ac(gl, lat, **EXACT)
        _ac(gr, rp, **EXACT)
        _ac(a0.update_indexer(0, keys), keys, **EXACT)
        self.assertEqual(a0.kv_len(0), 1)

        filt = lambda lid: [
            g for g in cache.get_layer_cache_groups(lid) if g.tag != "indexer_kv"
        ]
        broken = SimpleNamespace(get_layer_cache_groups=filt)
        bad_tbl = am["hy_kv"].kv_cache_kernel_block_id_device.clone()
        bad_tbl[0, 0] = 99
        fp16_c = H.build_paged_test_cache(a, TPB, 8, "cpu")
        for gs in fp16_c._groups:
            for g in gs:
                g.kv_cache_base = g.kv_cache_base.to(torch.float16)
        m, am1 = _fresh_model(a, dev), _attn([4], dev)
        _set_step(am1, [3, 4], [1, 1], dev, "d")
        badp = PagedHy4Cache(
            a, m.kv_cache, _attn([4, 4], dev), _i64([0, 1], dev), 1, torch.device(dev)
        )
        pos, ixr = torch.arange(8).view(1, -1), m.transformer.blocks[0].attn.indexer
        a_bad = {**am, "hy_kv": H._FakeAttn(bad_tbl)}
        a_nar = {**am, "hy_kv": H._FakeAttn(torch.zeros((1, 1), dtype=_I32))}
        a_noix = {k: v for k, v in am.items() if k != "indexer_kv"}
        upd = lambda **kw: (lambda: adp(**kw).update(0, lat, rp))
        f_in = PyModelInputs(input_ids=_i32([11, 12], "cpu"), attention_inputs=am1)
        r3 = lambda *s: torch.randn(3, *s)
        ix_a = (
            r3(1, a.dim),
            r3(1, a.q_lora_rank),
            r3(8, a.indexer_head_dim),
            pos,
            pos,
            _i64([8, 8], "cpu"),
        )
        z_win = torch.zeros((1, 4), dtype=_I32)
        u_noix = lambda: adp(at=a_noix).update_indexer(0, keys)
        u_win = lambda: _windows_ngram_batched(a, z_win, 2, 1)
        guards = (
            (RuntimeError, "HY4_PAGED_KV_CACHE", upd(c=object())),
            (RuntimeError, "HY4_PAGED_POOL", upd(c=broken)),
            (RuntimeError, "HY4_PAGED_BLOCK_ID", upd(at=a_bad)),
            (RuntimeError, "HY4_PAGED_BLOCK_TABLE", upd(at=a_nar, st=3)),
            (RuntimeError, "HY4_PAGED_POOL_DTYPE", upd(c=fp16_c)),
            (RuntimeError, "HY4_PAGED_ATTENTION_INPUTS", u_noix),
            (RuntimeError, "HY4_PAGED_BLOCK_TABLE", lambda: m.forward(f_in)),
            (RuntimeError, "HY4_PAGED_BATCH", lambda: badp.update(0, lat, rp)),
            (ValueError, "HY4_INDEXER_KV_LENS", lambda: ixr.token_mask(*ix_a)),
            (RuntimeError, "HY4_PAGED_ENGRAM_WINDOW", u_win),
        )
        for exc, rx, fn in guards:
            with self.assertRaisesRegex(exc, rx):
                fn()
        ame = _attn([4], dev)
        _set_step(ame, [], [], dev, "d")
        z0 = torch.zeros((0,), dtype=_I32)
        out = m.forward(PyModelInputs(input_ids=z0, attention_inputs=ame)).hidden_states
        self.assertEqual(tuple(out.shape), (0, a.dim))


def _mk_lp(seq, nb, entry, B=1, w=8, seed=0, *, tbl=None, dtype=_BF, tag="hy_kv"):
    torch.manual_seed(seed)
    pool = torch.zeros((nb, seq * entry), dtype=dtype, device="cuda")
    if tbl is None:
        tbl = torch.zeros((B, w), dtype=_I32, device="cuda")
        for b in range(B):
            tbl[b, :3] = torch.arange(b * 3, b * 3 + 3, dtype=_I32)
    else:
        tbl = tbl.clone()
    return _LayerPool(tag, _ns(tag, seq, pool), tbl, entry)


def _read_raw(lp, st, en, k):
    a = (lp.seq, lp.row, lp.width, lp.n_blocks, lp.entry, None)
    return pk.paged_read(lp.flat, st, en, lp.table, k, *a, validate=False)


def _slice_lp(lp, b):
    d = dict(table=lp.table[b : b + 1], flat=lp.flat, seq=lp.seq, row=lp.row)
    return SimpleNamespace(**d, width=lp.width, n_blocks=lp.n_blocks)


_IX_KEYS = (
    "idx_table idx_pool_flat idx_seq idx_row idx_width idx_n_blocks idx_d".split()
)


def _cp_write(fn, src, *args, kv, ix, **kw):
    ka = (kv.table, kv.flat, kv.seq, kv.row, kv.width, kv.n_blocks, 512, 64)
    ik = (ix.table, ix.flat, ix.seq, ix.row, ix.width, ix.n_blocks, 128)
    return fn(src, *args, *ka, **dict(zip(_IX_KEYS, ik)), **kw)


@unittest.skipUnless(_CUDA, "requires CUDA")
class PagedKernelWriteReadTest(unittest.TestCase):
    @torch.inference_mode()
    def test_write_read_geometries_guards_and_graph_replay(self):
        cfgs = (
            (3, 576, 2, 4, [1, 4], [8, 8], 8, 2),
            (3, 128, 2, 2, [0, 0], [2, 4], 6, 6),
            (3, 576, 1, 1, [2], [3], 3, 4),
        )
        for seq, entry, B, S, stl, enl, km, sd in cfgs:
            torch.manual_seed(sd)
            lp, lpe = _mk_lp(seq, 16, entry, B, 8), _mk_lp(seq, 16, entry, B, 8)
            lpe.flat.copy_(lp.flat)
            le = 512 if entry == 576 else entry
            lat, rp = _rbf((B, S, le)), (_rbf((B, S, 64)) if entry == 576 else None)
            st, en, z = _i64(stl), _i64(enl), _i64([0] * B)
            with _no_gate():
                lpe.write_pair(st, lat, rp, validate=True)
            lp.write_pair(st, lat, rp, validate=True)
            self.assertTrue(_eq(lp.flat, lpe.flat))
            with _no_gate():
                ref = lp.read(z, en, km, validate=True)
            got = lp.read(z, en, km, validate=True)
            self.assertTrue(_eq(got, ref) and tuple(got.shape) == (B, km, entry))

        lp, lp2, z1 = _mk_lp(3, 4, 128, 1, 8), _mk_lp(3, 4, 128, 1, 8), _i64([0])
        lp.table[0, 0], lp2.table[0, 0] = 99, -1
        with self.assertRaisesRegex(Exception, "HY4_PAGED_BLOCK_ID"):
            lp.write_pair(z1, _rbf((1, 2, 128)), None, validate=True)
        with self.assertRaisesRegex(Exception, "HY4_PAGED_BLOCK_ID"):
            lp2.read(z1, _i64([4]), 4, validate=True)

        lpg, z2, en2 = _mk_lp(3, 16, 128, 2, 8), _i64([0, 0]), _i64([4, 4])
        lpg.write_pair(z2, _rbf((2, 2, 128)), None, validate=False)
        rd = lambda: lpg.read(z2, en2, 6, validate=False)
        out = torch.empty_like(rd())
        g, _ = H.capture_cuda_graph(lambda: out.copy_(rd()))
        lpg.write_pair(z2, _rbf((2, 2, 128), 0.4), None, validate=False)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(_eq(out, rd()))

        lps, ends = _mk_lp(16, 32, 576, 2, 16), _i64([113, 197])
        torch.manual_seed(42)
        idx = torch.randint(0, 220, (2, 64), dtype=_I32, device="cuda")
        idx[0, -10:], idx[1, -5:] = -1, -1

        def _chk_sp(got):
            ref = lps.read(z2, ends, 200, validate=False)
            for b in range(2):
                ok = (idx[b] >= 0) & (idx[b] < ends[b])
                self.assertTrue(_eq(got[b, ok], ref[b, idx[b, ok].long()]))
                self.assertTrue(_eq(got[b, ~ok], torch.zeros_like(got[b, ~ok])))

        ri = lambda: lps.read_indices(idx, ends, validate=False)
        sp = ri()
        _chk_sp(sp)
        buf = torch.empty_like(sp)
        gs, _ = H.capture_cuda_graph(lambda: buf.copy_(ri()))
        idx.copy_(torch.randint(0, 210, (2, 64), dtype=_I32, device="cuda"))
        idx[:, -7:], ends[:] = -1, _i64([100, 160])
        gs.replay()
        torch.cuda.synchronize()
        _chk_sp(buf)
        lpb = _mk_lp(4, 4, 576, 1, 4)
        lpb.table[0, 0] = 99
        with self.assertRaisesRegex(Exception, "HY4_PAGED_BLOCK_ID"):
            lpb.read_indices(_i32([[0, 1]]), _i64([4]), validate=True)

    @torch.inference_mode()
    def test_prepare_decode_step_meta_parity_and_cuda_graph(self):
        dev, V, pad, img, vid = torch.device("cuda"), 1000, 0, 998, 999
        tkw = dict(engram_pad_id=pad, image_token_id=img, video_token_id=vid)
        meta = lambda st, ids, B, Q, **kw: pk.prepare_decode_step_meta(
            st, ids, B, Q, V, **tkw, **kw
        )
        for B, Q, s1, cp, uw in ((8, 6, False, True, True), (4, 6, True, False, False)):
            st = torch.randint(5, 500, (B,), dtype=_I32, device=dev)
            ids = torch.randint(-3, V + 6, (B * Q,), dtype=_I32, device=dev)
            wins = None
            if uw:
                wins = torch.randint(-1, V, (B * Q, 4), dtype=_I32, device=dev)
                wins[0, 0], wins[1, 0], wins[2, 1], wins[3, 0] = img, vid, -1, pad
            kw = dict(sub_one=s1, compute_pos=cp, windows=wins, max_ngram=3 * int(uw))
            ws, en, ps, li, ng, lv = meta(st, ids, B, Q, **kw)
            rws, rli = st.long() - int(s1), ids.view(B, Q).long()
            rli = torch.where((rli >= 0) & (rli < V), rli, torch.zeros_like(rli))
            self.assertTrue(_eq(ws, rws) and _eq(en, rws + Q) and _eq(li, rli))
            rps = (rws[:, None] + torch.arange(Q, device=dev))[None].expand(3, -1, -1)
            self.assertTrue(_eq(ps, rps) if cp else ps is None)
            if uw:
                raw, cur = wins[:, :3].reshape(B, Q, 3), wins[:, 0].reshape(B, Q)
                rng = torch.where(raw < 0, torch.full_like(raw, pad), raw).long()
                rlv = (cur >= 0) & (cur != img) & (cur != vid) & (cur != pad)
                self.assertTrue(_eq(ng, rng) and _eq(lv, rlv))
            else:
                self.assertTrue(ng is None and lv is None)

        B, Q = 4, 6
        stg = _i32([10, 20, 30, 40], dev)
        idsg = torch.arange(B * Q, dtype=_I32, device=dev)
        wing = torch.arange(B * Q * 4, dtype=_I32, device=dev).view(B * Q, 4)
        kw = dict(sub_one=True, compute_pos=True, windows=wing, max_ngram=3)
        bufs = [torch.empty_like(t) for t in meta(stg, idsg, B, Q, **kw)]
        g, _ = H.capture_cuda_graph(
            lambda: [d.copy_(s) for d, s in zip(bufs, meta(stg, idsg, B, Q, **kw))]
        )
        stg.copy_(_i32([101, 202, 303, 404], dev))
        idsg.fill_(V + 10)
        idsg[0], wing[:, :], wing[0, 0] = 42, -1, 55
        g.replay()
        torch.cuda.synchronize()
        ref = meta(stg, idsg, B, Q, **kw)
        self.assertTrue(all(_eq(a, b) for a, b in zip(bufs, ref)))

    @torch.inference_mode()
    def test_packed_cp_write_qpos_validate_once_and_ragged_scatter(self):
        dev = torch.device("cuda")
        torch.manual_seed(123)
        kvt = torch.arange(8, dtype=_I32, device=dev)[None]
        st = pk.scalar_i64_triton(19, dev)
        self.assertEqual((tuple(st.shape), int(st[0].item())), ((1,), 19))
        for usrc in (False, True):
            lkg, lkr = (_mk_lp(16, 16, 576, 1, 8, tbl=kvt) for _ in range(2))
            lig, lir = (_mk_lp(16, 16, 128, 1, 8, tbl=kvt.flip(1)) for _ in range(2))
            raw = _rbf((96 if usrc else 75, 704))
            si = torch.randperm(96, dtype=_I64, device=dev)[:75] if usrc else None
            kw = {}
            if usrc:
                kw = dict(src_idx=si, kv_flags=lkg._flags(), idx_flags=lig._flags())
            self.assertTrue(
                _cp_write(pk.paged_write_packed_cp, raw, st, kv=lkg, ix=lig, **kw)
            )
            if usrc:
                self.assertFalse(bool(kw["kv_flags"].any() or kw["idx_flags"].any()))
            mat = raw.index_select(0, si) if usrc else raw
            k1, k2 = mat[:, :512].contiguous()[None], mat[:, 512:576].contiguous()[None]
            lkr.write_pair(st, k1, k2, validate=False)
            lir.write_pair(st, mat[:, 576:].contiguous()[None], None, validate=False)
            self.assertTrue(_eq(lkg.flat, lkr.flat) and _eq(lig.flat, lir.flat))

        segs = (_CpSeg(0, 0, 100, 32, 100, 132), _CpSeg(0, 100, 250, 500, 150, 650))
        a_r = lambda lo, hi: torch.arange(lo, hi, device=dev)
        rqp = torch.cat([a_r(32, 132), a_r(500, 650)])[None]
        qp, qg = pk.build_cp_qpos_triton(segs, "cuda", ratio=4)
        self.assertTrue(_eq(qp, rqp) and _eq(qg, (rqp // 4).to(_I32)))
        self.assertTrue(_eq(pk.arange_i64_triton(2049, dev), a_r(0, 2049)))
        fi8 = indexer_score_kernels.fill_i32_triton(8, 7, "cuda")
        self.assertTrue(_eq(fi8, torch.full((8,), 7, dtype=_I32, device=dev)))

        stc, idsc = _i32([5, 10, 15], dev), torch.arange(18, dtype=_I32, device=dev)
        for sz in (18, 54):
            cb = torch.randint(0, 500, (sz,), dtype=_I32, device=dev)
            pg = pk.prepare_decode_step_meta(
                stc, idsc, 3, 6, 1000, compute_pos=False, combo_pos=cb
            )[2]
            self.assertTrue(_eq(pg, _resolve_positions(cb, stc, 6, dev)))

        args = H._mini_args()
        kvc = H.build_paged_test_cache(args, TPB, 8, "cuda")
        aok = _amap(torch.arange(4, dtype=_I32)[None], dev)
        bok = PagedHy4Cache(args, kvc, aok, 0, 8, dev)
        p0 = bok._pool(0, "hy_kv")
        v0 = bok.validate_tag_once(0, "hy_kv", p0)
        self.assertFalse(v0 or bok.validate_tag_once(1, "hy_kv", p0))
        bad_am = {**aok, **_amap(_i32([[0, 99, 2, 3]], "cpu"), dev, ("hy_kv",))}
        bbad = PagedHy4Cache(args, kvc, bad_am, 0, 8, dev)
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
            bbad.validate_tag_once(0, "hy_kv", bbad._pool(0, "hy_kv"))

        # Ragged CP scatter + CpPrefillPlan meta + scatter_ragged_phys_topk
        specs = [(0, 0), (19, 17), (5, 65), (37, 42)]
        B, seq, rngs, off = len(specs), 16, [], 0
        for p, ln in specs:
            rngs.append((off, ln, p, p + ln))
            off += ln
        sr, sraw = off, off + 33
        w = max((p + ln + seq - 1) // seq for p, ln in specs)
        nb, tbl = B * w + 8, torch.arange(B * w, dtype=_I32, device=dev).view(B, w)
        lkg, lkr = (_mk_lp(seq, nb, 576, B, w, tbl=tbl) for _ in range(2))
        lig, lir = (_mk_lp(seq, nb, 128, B, w, tbl=tbl + 4) for _ in range(2))
        raw, si = _rbf((sraw, 704)), torch.randperm(sraw, dtype=_I64, device=dev)[:sr]
        rid, slt = pk.build_cp_scatter_ragged_meta(rngs, sr, dev)
        kf, i_f = lkg._flags(), lig._flags()
        fkw = dict(kv=lkg, ix=lig, src_idx=si, kv_flags=kf, idx_flags=i_f)
        ok = _cp_write(pk.paged_write_packed_cp_ragged, raw, rid, slt, **fkw)
        self.assertTrue(ok and not bool(kf.any() or i_f.any()))
        unp = raw.index_select(0, si)
        for b, (ob, lb, pb, _) in enumerate(rngs):
            if lb > 0:
                slc = unp[ob : ob + lb].contiguous()
                k_b, i_b = _slice_lp(lkr, b), _slice_lp(lir, b)
                ok_b = _cp_write(
                    pk.paged_write_packed_cp, slc, _i64([pb], dev), kv=k_b, ix=i_b
                )
                self.assertTrue(ok_b)
        self.assertTrue(_eq(lkg.flat, lkr.flat) and _eq(lig.flat, lir.flat))

        lt2 = ["sliding_attention", "indexed_attention"]
        a2 = H._mini_args(n_layers=2, heads=2, swa_heads=2, layer_types=lt2)
        k2 = H.build_paged_test_cache(a2, 8, 64, "cuda")
        am2 = H.build_paged_test_attention_inputs([128] * 3, 8, "cuda")
        s0 = (_CpSeg(0, 0, 10, 10, 10, 20), _CpSeg(0, 15, 25, 20, 10, 30))
        rr = ((0, 20, 10, 30), (20, 0, 5, 5), (20, 35, 16, 51))
        s2 = (_CpSeg(2, 30, 65, 16, 35, 51),)
        plan = CpPrefillPlan(None, 3, rr, (30, 5, 51), (s0, (), s2))
        ca = PagedHy4Cache(a2, k2, am2, _i64([10, 5, 16], dev), 1, dev, cp_plan=plan)
        _, tpos, _, treal, allr = ca.get_cp_ragged_attn_meta(70, ratio=4)
        gi = ca.get_cp_indexer_groups(70, ratio=4)
        self.assertFalse(allr or gi["uniform"])
        self.assertEqual((int(treal.sum().item()), len(gi["groups"])), (55, 1))
        for sl, lo, hi in (
            (slice(0, 10), 10, 20),
            (slice(15, 25), 20, 30),
            (slice(30, 65), 16, 51),
        ):
            self.assertTrue(_eq(tpos[sl], a_r(lo, hi)))
        oi = torch.full((70, 64), -1, dtype=_I32, device=dev)
        ol = torch.ones((70,), dtype=_I32, device=dev)
        g0 = gi["groups"][0]
        mg, sm = int(g0["b_g"]) * int(g0["s_max_g"]), int(g0["s_max_g"])
        fi = torch.arange(mg * 64, dtype=_I32, device=dev).view(mg, 64)
        fl = torch.arange(1, mg + 1, dtype=_I32, device=dev)
        pk.scatter_ragged_phys_topk(fi, fl, g0["scatter_dst_1d"], oi, ol)
        self.assertTrue(_eq(ol[0:10], fl[0:10]) and _eq(ol[15:25], fl[10:20]))
        self.assertTrue(_eq(ol[30:65], fl[sm : sm + 35]))


def _swa_am(tbl, pre=True, cpu=True):
    return _amap(tbl, tbl.device, (SWA_KV_TAG,), pre, cpu)


def _swa_fwd(mod, a, kv, am, h, p, st, ln, dev):
    c = PagedHy4Cache(a, kv, am, st, ln, dev)
    return mod._forward_impl(h, p, cache=c, step_index_cache={})[0]


def _ev_tbl(nc, tail, dev, B=1):
    t = torch.full((B, nc), -1, dtype=_I32, device=dev)
    for b in range(B):
        t[b, -tail:] = torch.arange(
            b * tail + 1, (b + 1) * tail + 1, dtype=_I32, device=dev
        )
    return t


@unittest.skipUnless(_CUDA, "requires CUDA")
class SwaPrefixEvictionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_validate_eviction_prefill_64k_3d_pool_and_cp(self):
        dev, seq, tail = torch.device("cuda"), 128, 5
        torch.manual_seed(41)
        a, lw, _, _, mod, _ = H.make_mla_layer_setup(
            dev, heads=4, dim=256, q_lora_rank=512, sliding_window=512
        )
        lw[Hy4W.hy4_attn_sink].zero_()
        mod.sink.zero_()

        # 1) Evicted prefix validate + Triton/Py read parity at 64K
        slen, nc = 65536, 512
        kvc = H.build_paged_test_cache(a, seq, 12, str(dev))
        base0 = lambda k: k.get_layer_cache_groups(0)[0].kv_cache_base
        base0(kvc).normal_(0, 0.2)
        tbl = _ev_tbl(nc, tail, dev)
        aok = _swa_am(tbl)
        cd = PagedHy4Cache(a, kvc, aok, slen - 1, 1, dev)
        v_ok = cd.validate_tag_once(0, SWA_KV_TAG, cd._pool(0, SWA_KV_TAG))
        self.assertFalse(cd.swa_needs_cur_kv(0) or v_ok)
        cg = PagedHy4Cache(a, kvc, _swa_am(tbl, cpu=False), slen - 1, 1, dev)
        self.assertTrue(cg.validate_tag_once(0, SWA_KV_TAG, cg._pool(0, SWA_KV_TAG)))
        for col, val in ((-2, -1), (0, -2)):
            bad = tbl.clone()
            bad[0, col] = val
            cb = PagedHy4Cache(a, kvc, _swa_am(bad, False), slen - 1, 1, dev)
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                cb.validate_tag_once(0, SWA_KV_TAG, cb._pool(0, SWA_KV_TAG))
        self.assertTrue(PagedHy4Cache(a, kvc, aok, 0, slen, dev).swa_needs_cur_kv(0))
        tb2, g0 = _ev_tbl(nc, tail, dev, 2), kvc.get_layer_cache_groups(0)[0]
        lpe = _LayerPool(SWA_KV_TAG, g0, tb2, 576)
        lpf = _LayerPool(SWA_KV_TAG, g0, tb2.clamp_min(0), 576)
        rs, re = _i64([slen - 400, slen - 512], dev), _i64([slen - 100, slen], dev)
        gt = lpe.read(rs, re, 512, validate=True)
        rf = lpf.read(rs, re, 512, validate=True)
        with _no_gate():
            gp = lpe.read(rs, re, 512, validate=True)
        self.assertTrue(_eq(gt, rf) and _eq(gt, gp))

        def _vdec(st, ka, aa, kb, ab):
            for dl in (1, 6):
                hd, pd = _rbf((1, dl, 256), 0.25), _pos3(st, dl, dev)
                for uf in (True, False):
                    mod.use_flash_mla_decode = uf
                    o1 = _swa_fwd(mod, a, ka, aa, hd, pd, st, dl, dev)
                    _ac(o1, _swa_fwd(mod, a, kb, ab, hd, pd, st, dl, dev), **EXACT)
                mod.use_flash_mla_decode = True

        def _run_pair(n_c, tl_n, st, ln, seed_n=0):
            ke = H.build_paged_test_cache(a, seq, 12, str(dev))
            kr = H.build_paged_test_cache(a, seq, n_c + 4, str(dev))
            for bi in range(seed_n):
                sb = _rbf((128, 576), 0.2).reshape(-1)
                base0(ke)[bi + 1].copy_(sb)
                base0(kr)[n_c - tl_n + bi].copy_(sb)
            ae = _swa_am(_ev_tbl(n_c, tl_n, dev))
            ar = _swa_am(torch.arange(n_c, dtype=_I32, device=dev)[None])
            h, p = _rbf((1, ln, 256), 0.25), _pos3(st, ln, dev)
            oe = _swa_fwd(mod, a, ke, ae, h, p, st, ln, dev)
            _ac(oe, _swa_fwd(mod, a, kr, ar, h, p, st, ln, dev), **EXACT)
            ke_pre = base0(ke).clone()
            _vdec(st + ln - 64, ke, ae, kr, ar)
            return ke_pre, ae, h, p, oe

        kev_pre, aev, h7, p7, oev = _run_pair(6, tail, 0, 768)
        _run_pair(512, 10, 65536 - 640, 640, seed_n=5)

        b3d = torch.zeros((12, seq, 576), dtype=_BF, device=dev)
        h3 = _ns(SWA_KV_TAG, seq, b3d)
        k3d = SimpleNamespace(get_layer_cache_groups=lambda _: [h3])
        td = torch.zeros((1, 1), dtype=_I32, device=dev)
        for bad in (b3d.reshape(-1)[:128], b3d.unsqueeze(0), b3d.transpose(1, 2)):
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_LAYOUT"):
                _LayerPool(SWA_KV_TAG, _ns(SWA_KV_TAG, seq, bad), td, 576)
        u83 = torch.zeros((4, seq, 656), dtype=_U8, device=dev)
        lu8 = _LayerPool(SWA_KV_TAG, _ns(SWA_KV_TAG, seq, u83), td, 656)
        self.assertEqual(
            (lu8.n_blocks, lu8.row, lu8.flat.data_ptr()), (4, seq * 656, u83.data_ptr())
        )
        _ac(_swa_fwd(mod, a, k3d, aev, h7, p7, 0, 768, dev), oev, **EXACT)
        self.assertTrue(_eq(b3d.view(12, -1), kev_pre))

        kcp, pcp = H.build_paged_test_cache(a, seq, 12, str(dev)), _rbf(
            (1, 2048, 576), 0.2
        )
        pl = CpPrefillPlan(None, 1, ((0, 2048, 0, 2048),), (2048,), ())
        ccp = PagedHy4Cache(
            a,
            kcp,
            _swa_am(_ev_tbl(16, tail, dev)),
            _i64([0], dev),
            2048,
            dev,
            cp_plan=pl,
        )
        sr = ccp.write_cp_full_kv_packed(0, pcp, return_swa_req_kv=True)
        self.assertTrue(len(sr) == 1 and sr[0][1] == 0 and _eq(sr[0][0], pcp[0]))
        self.assertTrue(
            _eq(base0(kcp)[1 : tail + 1].view(tail * seq, 576), pcp[0, -tail * seq :])
        )

    @torch.inference_mode()
    def test_fp8_kv_656b_fused_write_swa_eviction_and_indexer_132b(self):
        dev, B, S, seq, nb, w = torch.device("cuda"), 2, 19, 16, 16, 4
        torch.manual_seed(91)
        zu8 = lambda *s: torch.zeros(s, dtype=_U8, device=dev)
        lat, rp = _rbf((B, S, 512), 0.6), _rbf((B, S, 64), 0.4)
        pu8 = pk.pack_mla_kv_fp8(lat, rp)
        unp = pk.unpack_mla_kv_fp8(pu8)
        self.assertEqual(
            (pu8.dtype, tuple(pu8.shape), unp.dtype), (_U8, (B, S, 656), _BF)
        )
        self.assertTrue(_eq(unp[..., 512:], rp) and _cos(unp[..., :512], lat) > 0.999)
        scf = pu8.view(-1, 656)[:, 512:528].view(torch.float32)
        si = scf.view(_I32)
        self.assertTrue(bool((((si & 0x7F800000) == si) | (scf == 0)).all()))

        tbl = torch.arange(B * w, dtype=_I32, device=dev).view(B, w)
        lp = _mk_lp(seq, nb, 656, B, w, tbl=tbl, dtype=_U8)
        st, kt = _i64([5, 9], dev), 9 + S
        iq = _i32([[3, 5, 11, 20, -1], [0, 9, 15, 27, 4]], dev)
        lp.write_pair(st, lat, rp, validate=True)
        gall = lp.read(
            torch.zeros(B, dtype=_I64, device=dev), st + S, kt, validate=True
        )
        gidx = lp.read_indices(iq, _i64([kt, kt], dev), validate=True)
        for bi in range(B):
            _ac(gall[bi, int(st[bi]) : int(st[bi]) + S], unp[bi], **EXACT)
        self.assertTrue(_eq(gidx[0, 1], unp[0, 0]) and _eq(gidx[1, 3], unp[1, 18]))
        self.assertEqual(float(gidx[0, 4].abs().max()), 0.0)

        Scp, ct = 75, torch.arange(8, dtype=_I32, device=dev)[None]
        cs = pk.scalar_i64_triton(19, dev)
        lcp, rcp, icp = _rbf((Scp, 512)), _rbf((Scp, 64)), _rbf((Scp, 128), 0.3)
        lkc = _mk_lp(seq, nb, 656, 1, 8, tbl=ct, dtype=_U8)
        lic = _mk_lp(seq, nb, 128, 1, 8, tbl=ct)
        cpp = pk.pack_mla_kv_cp_bf16(lcp, rcp, icp)
        ok_cp = _cp_write(pk.paged_write_packed_cp, cpp, cs, kv=lkc, ix=lic)
        self.assertTrue(tuple(cpp.shape) == (Scp, 456) and ok_cp)
        ref_cp = pk.unpack_mla_kv_fp8(pk.pack_mla_kv_fp8(lcp, rcp))
        _ac(_read_raw(lkc, cs, None, Scp)[0], ref_cp, **EXACT)
        _ac(_read_raw(lic, cs, None, Scp)[0], icp, **EXACT)

        # Fused QKV norm + RoPE + paged write vs fused_qkv_norm_rope
        Sf, ioff = 13, 1088
        qkv = _rbf((B, Sf, ioff + 128), 0.4)
        o1 = lambda d: torch.ones(d, dtype=_BF, device=dev)
        ql, kl, il = o1(512), o1(512), o1(128)
        cos = torch.randn((B, Sf, 64), device=dev)
        sin = torch.randn((B, Sf, 64), device=dev)
        fkv = _mk_lp(seq, nb, 656, B, w, tbl=tbl, dtype=_U8)
        fix = _mk_lp(seq, nb, 128, B, w, tbl=tbl)
        ffl, fifl, fst = _i32([0, 0], dev), _i32([0, 0], dev), _i64([2, 6], dev)
        fkw = dict(q_lora=512, kv_lora=512, rope_dim=64, eps=1e-6, idx_k_ln=il)
        wks = "seq row_stride n_blocks validate idx_k_offset idx_pool_flat idx_table idx_flags idx_seq idx_row_stride idx_n_blocks"
        wvals = (seq, fkv.row, nb, True, ioff, fix.flat, tbl, fifl, seq, fix.row, nb)
        wkw = {**fkw, **dict(zip(wks.split(), wvals))}
        qout = fused_kv_write.fused_qkv_norm_rope_paged_write(
            qkv, ql, kl, cos, sin, fkv.flat, fst, tbl, ffl, **wkw
        )
        self.assertTrue(qout is not None and not bool(ffl.any() or fifl.any()))
        f_nr = lambda t=qkv, c=cos, s=sin, off=ioff, **kw: fused_kv_write.fused_qkv_norm_rope(
            t, ql, kl, c, s, idx_src_off=off, idx_dim=128, **fkw, **kw
        )
        qcp, cppf = f_nr(fp8_kv=True)
        bfq, bfkv = f_nr(fp8_kv=False)
        self.assertEqual(tuple(cppf.shape), (B, Sf, 456))
        _ac(qcp, qout, **EXACT)
        _ac(qout, bfq, **EXACT)
        dcp = pk.unpack_mla_kv_fp8(cppf[..., :328])
        _ac(_read_raw(fkv, fst, fst + Sf, Sf), dcp, rtol=1e-3, atol=1e-3)
        _ac(dcp[..., 512:], bfkv[..., 512:576], **EXACT)
        self.assertGreater(_cos(dcp[..., :512], bfkv[..., :512]), 0.999)
        _ac(cppf[..., 328:], bfkv[..., 576:], **EXACT)

        ba = H._mini_args(kv_lora_rank=512, qk_rope=64, fp8_kv_cache=True)
        bkv = H.build_paged_test_cache(
            H._mini_args(kv_lora_rank=512, qk_rope=64), 8, 8, "cuda"
        )
        a4 = _amap(torch.arange(4, dtype=_I32)[None], dev)
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_LAYOUT"):
            PagedHy4Cache(ba, bkv, a4, 0, 8, dev)._pool(0, "hy_kv")
        for g in bkv.get_layer_cache_groups(0):
            if g.tag in ("hy_kv", SWA_KV_TAG):
                g.kv_cache_base = torch.zeros((8, 8 * 656), dtype=_BF, device=dev)
        with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_POOL_DTYPE"):
            PagedHy4Cache(ba, bkv, a4, 0, 8, dev)._pool(0, "hy_kv")

        sk = dict(
            q_lora_rank=128, heads=4, swa_heads=4, sliding_window=48, fp8_kv_cache=True
        )
        sa, et = _ka("sliding_attention", **sk), _ev_tbl(8, 4, dev)
        kt_, kp_, kcp_ = [
            H.build_paged_test_cache(sa, seq, 10, str(dev)) for _ in range(3)
        ]
        lpt = _LayerPool(SWA_KV_TAG, kt_.get_layer_cache_groups(0)[0], et, 656)
        lpp = _LayerPool(SWA_KV_TAG, kp_.get_layer_cache_groups(0)[0], et, 656)
        z1, ls = _i64([0], dev), _rbf((1, 128, 512), 0.25)
        rs_ = _rbf((1, 128, 64), 0.25)
        lpt.write_pair(z1, ls, rs_, validate=True, allow_null=True)
        with _no_gate():
            lpp.write_pair(z1, ls, rs_, validate=True, allow_null=True)
        self.assertTrue(_eq(lpt.flat, lpp.flat))
        gt = lpt.read(_i64([88], dev), _i64([128], dev), 64, validate=True)
        exp = pk.unpack_mla_kv_fp8(pk.pack_mla_kv_fp8(ls, rs_))
        _ac(gt[:, :40], exp[:, -40:], **EXACT)
        cpp_s = CpPrefillPlan(None, 1, ((0, 128, 0, 128),), (128,), ())
        cs_ = PagedHy4Cache(sa, kcp_, _swa_am(et), z1, 128, dev, cp_plan=cpp_s)
        sr = cs_.write_cp_full_kv(0, ls, rs_, return_swa_req_kv=True)
        self.assertEqual((len(sr), sr[0][1], tuple(sr[0][0].shape)), (1, 0, (128, 576)))
        _ac(sr[0][0], exp[0], **EXACT)

        x, t3 = _rbf((2, 16, 128)), dict(rtol=1e-3, atol=1e-3)
        iu8 = pk.pack_indexer_kv_fp8(x)
        xb = pk.unpack_indexer_kv_fp8(iu8)
        self.assertEqual((iu8.dtype, tuple(iu8.shape)), (_U8, (2, 16, 132)))
        self.assertGreater(_cos(x, xb), 0.998)
        st2 = torch.zeros(2, dtype=_I64, device=dev)
        lpi = _mk_lp(seq, 12, 132, 2, 4, tbl=tbl, dtype=_U8, tag="indexer_kv")
        lpi.write_pair(st2, x, None, validate=True)
        _ac(lpi.read(st2, _i64([16, 16], dev), 16, validate=True), xb, **t3)
        ia = _ka("indexed_attention", q_lora_rank=512, fp8_kv_cache=True)
        ia.kv_cache_spec_descs_use_fp8_indexer = True
        grps = [
            _ns(t, seq, zu8(12, seq * e))
            for t, e in (("hy_kv", 656), ("indexer_kv", 132))
        ]
        segs2 = ((_CpSeg(0, 0, 16, 0, 16, 16),), (_CpSeg(1, 16, 32, 0, 16, 16),))
        pl2 = CpPrefillPlan(None, 2, ((0, 16, 0, 16), (16, 16, 0, 16)), (16, 16), segs2)
        ns_g = SimpleNamespace(get_layer_cache_groups=lambda _: grps)
        am_i = _amap(tbl, dev, ("hy_kv", "indexer_kv"), True)
        cr = PagedHy4Cache(ia, ns_g, am_i, st2, 32, dev, cp_plan=pl2)
        cr.write_cp_full_kv(
            0, _rbf((1, 32, 512), 0.25), _rbf((1, 32, 64), 0.25), x.reshape(1, 32, 128)
        )
        _ac(cr.read_req_indexer(0, 0, 0, 16), xb[:1], **t3)
        _ac(cr.read_req_indexer(0, 1, 0, 16), xb[1:2], **t3)
        c8, s8 = torch.ones(1, 8, 64, device=dev), torch.zeros(1, 8, 64, device=dev)
        _, pout = f_nr(
            _rbf((1, 8, 1232), 0.2), c8, s8, 1104, fp8_kv=True, fp8_idx_k=True
        )
        self.assertEqual(tuple(pout.shape), (1, 8, 394))


class MultimodalChunkedPrefillTest(unittest.TestCase):
    def tearDown(self):
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels

        dfly_kernels._TARGET_TOPK_BUSES.clear()

    @torch.inference_mode()
    def test_multimodal_chunked_prefill_matches_full_prefill(self):
        dev = "cuda" if _CUDA else "cpu"
        torch.manual_seed(2027)
        a, tot, c0, loc, ilen = H._mini_args(), 12, 6, 4, 4
        feat = (H._r(ilen, a.dim).to(dev) * 0.5).to(_BF)
        ids = _rids(a, tot, dev).to(_I32)
        ids[loc : loc + ilen] = int(a.image_token_id)
        r0 = [[p] * 3 for p in range(loc)]
        r1 = [[loc, loc + r // 2, loc + r % 2] for r in range(ilen)]
        r2 = [[p - ilen + 2] * 3 for p in range(loc + ilen, tot)]
        combo = _i32(r0 + r1 + r2, dev).reshape(-1)

        def _ma(pfx, ln, tags=None, pre=True):
            am = _attn([tot + 8], dev, tags=tags)
            pl, il = _i32([pfx], "cpu"), _i32([ln], "cpu")
            for e in am.values():
                e.is_prefill, e.is_target_verify, e.is_cuda_graph = pre, False, False
                e.prefix_lengths, e.input_lengths = pl, il
            return am

        def _mm(s0, s1, f0, f1, lc, tags=None, hid=None):
            mmi = H._FakeMM([feat[f0:f1]], _i32([lc], "cpu"))
            am, cb = _ma(s0, s1 - s0, tags), combo[s0 * 3 : s1 * 3]
            return H._FakeInputs(
                ids[s0:s1], am, cb, multimodal_inputs=mmi, input_hiddens=hid
            )

        def _pair(cls, cfg, mw, kv_fn):
            ms = [
                cls(cfg, None, H.clone_model_weights(mw), max_generate_batch_size=4)
                for _ in range(2)
            ]
            for m in ms:
                self.assertTrue(m.initialize(SimpleNamespace(kv_cache=kv_fn(m))))
            return ms

        cfg = H.make_fake_model_config(a)
        mwt = H.make_fake_model_weights(a, True, dev, fp8_attn=False)
        mf, mc = _pair(Hy4FlashModel, cfg, mwt, lambda _: None)
        for m in (mf, mc):
            m.kv_cache = H.build_paged_test_cache(a, TPB, 16, dev)
        hf = mf.forward(_mm(0, tot, 0, ilen, loc)).hidden_states
        hc0 = mc.forward(_mm(0, c0, 0, 2, loc)).hidden_states
        hc1 = mc.forward(_mm(c0, tot, 2, 4, 0)).hidden_states
        _ac(torch.cat([hc0, hc1], 0), hf, **TOL)

        da = H.make_dfly_args(
            2, target_kv_layers=[0, 1], target_index_layers=[0, 1], target_index_topk=8
        )
        dc, mwd = H.make_fake_dfly_model_config(da), H.make_fake_dfly_model_weights(
            da, dev
        )
        kv_d = lambda m: H.build_paged_test_cache(m.dfly_args, TPB, 16, dev)
        df, dch = _pair(Hy4FlashDflyModel, dc, mwd, kv_d)
        dt = ("hy_kv", "dfly_anchor")
        df.forward_commit(_mm(0, tot, 0, ilen, loc, dt, hf))
        dch.forward_commit(_mm(0, c0, 0, 2, loc, dt, hc0))
        dch.forward_commit(_mm(c0, tot, 2, 4, 0, dt, hc1))
        qw = df.dfly_args.query_width
        pq = torch.full((qw,), da.mask_token_id, dtype=_I32, device=dev)
        pq[0] = 7
        pinp = H._FakeInputs(pq, _ma(tot, qw, dt, False))
        p_ch = dch.forward_propose(pinp).hidden_states
        _ac(p_ch, df.forward_propose(pinp).hidden_states, **TOL)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    @torch.inference_mode()
    def test_cp_chunked_swa_window_clipping_and_fp8_entry_check(self):
        dev, seq = torch.device("cuda"), 128
        packed, kvt = torch.empty((4, 328), dtype=_BF, device=dev), torch.zeros(
            (1, 4), dtype=_I32, device=dev
        )
        fp8p = torch.empty((4, 27 * HY_KV_ENTRY_BYTES_FP8), dtype=_U8, device=dev)
        ba = (packed, kvt, fp8p, 27 * HY_KV_ENTRY_BYTES_FP8, 512, 64, None, None, 1, 0)
        p1 = pk._prepare_packed_cp_args(*ba, kv_seq=27, kv_entry=HY_KV_ENTRY_BYTES_FP8)
        p2 = pk._prepare_packed_cp_args(*ba, kv_seq=27)
        self.assertEqual((p1[2], p1[3], p2[2]), (256, 72, 256))

        a = _ka("sliding_attention", heads=4, swa_heads=4, q_lora_rank=64)
        kvc = H.build_paged_test_cache(a, seq, 16, str(dev))
        s0 = ((_CpSeg(0, 0, 128, 1024, 128, 1152),),)
        pl = CpPrefillPlan(None, 1, ((0, 128, 1024, 1152),), (1152,), s0)
        br = PagedHy4Cache(
            a, kvc, _swa_am(_ev_tbl(9, 4, dev)), _i64([1024], dev), 128, dev, cp_plan=pl
        )
        self.assertEqual(br._swa_required_col_lo(1152, 9, seq), 5)
        br.validate_tag_once(0, SWA_KV_TAG, br._pool(0, SWA_KV_TAG))
        sr = br._scatter_cp_packed(
            0, _rbf((128, 576), 0.1), has_indexer=False, return_swa_req_kv=True
        )
        self.assertEqual((sr[0][1], tuple(sr[0][0].shape)), (640, (512, 576)))

        lat, zr = torch.zeros((2, 512), dtype=_BF, device=dev), torch.zeros(
            (2, 64), dtype=_BF, device=dev
        )
        lat[0, 0], lat[0, 16] = 2.0, 1e-4
        unp = nvfp4_kv_kernels.unpack_mla_kv_nvfp4(
            nvfp4_kv_kernels.pack_mla_kv_nvfp4(lat, zr)
        )
        self.assertFalse(torch.isnan(unp).any().item() or torch.isinf(unp).any().item())
        pref, sref, _ = nvfp4_kv_kernels._quantize_rows_ref(lat, 512)
        self.assertTrue(
            bool((sref.float() > 0).all()) and tuple(pref.shape) == (2, 256)
        )


if __name__ == "__main__":
    unittest.main()
