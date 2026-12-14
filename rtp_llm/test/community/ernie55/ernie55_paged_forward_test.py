"""ERNIE-5.5 paged-KV pool unit tests and MultiMax logits-hook tests."""

import os
import unittest
from types import SimpleNamespace as NS

import torch
from rtp_llm.models.ernie55 import kv_cache as desc
from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model
from rtp_llm.models_py.modules.ernie55 import paged_pools as pp
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.decode.forward import _parse_decode_batch
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.models_py.modules.ernie55.sparse_attn import sparse_mla_dispatch as smd
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
from rtp_llm.test.community.ernie55 import fake_kv_cache as fk

_BF, _I32, _I64 = torch.bfloat16, torch.int32, torch.long
_t32 = lambda v, dev=None: torch.tensor(v, dtype=_I32, device=dev)


class ErniePagedPoolsUnitTest(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.args = Ernie55Args()
        self.cache = fk.FakeKVCache([fk.H_TAGS, fk.D_TAGS], 2, 8, self.dev, self.args)

    def _pools(self, tables, kv_dtype=_BF, cache=None, **kw):
        bt = {t: _t32([r], self.dev) for t, r in tables.items()}
        return pp.ErniePagedPools(cache or self.cache, bt, self.args, kv_dtype, **kw)

    def _pos(self, *vals):
        return torch.tensor(vals, dtype=_I64, device=self.dev)

    def test_tags_slot_math_ring_and_fail_loud(self):
        ga, eq, ok = object.__getattribute__, self.assertEqual, self.assertTrue
        tags = ("HCA_KV_TAG", "HCA_STATE_TAG", "SWA_KV_TAG", "D_KV_TAG")
        for a in tags + ("INDEXER_KV_TAG",):
            eq(ga(pp, a), ga(desc, a))
        eq((desc.H_LAYER_TAGS, desc.D_LAYER_TAGS), (fk.H_TAGS, fk.D_TAGS))

        tbl = {"swa_kv": [3, 5], "hca_state": [2, 4], "hca_kv": [6, 7], "d_kv": [1, 2]}
        tbl["ernie_indexer_kv"] = [3, 4]
        pools, p = self._pools(tbl), self._pos
        for tag, ps, eb, ee in (
            ("swa_kv", (200, 256, 300), [3, 5, 5], [70, 126, 40]),
            ("hca_state", (600, 300), [2, 4], [80, 40]),
            ("hca_kv", (0, 128, 256, 384), [6, 6, 7, 7], [0, 1, 0, 1]),
            ("d_kv", (5, 261), [1, 2], [5, 5]),
        ):
            blk, ent = pools.slots(tag, 0, p(*ps))
            eq((blk.tolist(), ent.tolist()), (eb, ee), tag)

        pos = torch.arange(0, 300, device=self.dev)
        vals = torch.randn(300, 576, device=self.dev).to(_BF)
        pools.write(1, "d_kv", 0, pos, vals)
        ok(torch.equal(pools.read(1, "d_kv", 0, pos), vals))
        ok(bool((self.cache.pools[(1, "d_kv")][1:3, -fk.STRIDE_PAD :] == 0xFF).all()))

        bad = self._pools({"swa_kv": [0, 3], "hca_kv": [1]})
        fc = fk.FakeKVCache([fk.H_TAGS], 1, 4, self.dev, self.args)
        fp8, z2 = self._pools({"hca_kv": [1]}, cache=fc), torch.zeros(2, 512)
        for pat, fn in (
            (pp.UNALLOCATED_TAG, lambda: bad.read(0, "swa_kv", 0, p(5))),
            (pp.UNALLOCATED_TAG, lambda: bad.read(0, "hca_kv", 0, p(256))),
            (pp.DUPLICATE_TAG, lambda: bad.write(0, "swa_kv", 0, p(256, 386), z2)),
            (pp.LAYOUT_TAG, lambda: fp8.view(0, "hca_kv")),
        ):
            with self.assertRaisesRegex(RuntimeError, pat):
                fn()

        keep = self._pools({"swa_kv": [3, 5]}).ring_survivors("swa_kv", pos, 300)
        ok(torch.equal(keep, ((pos >= 126) & (pos < 256)) | (pos >= 256)))
        ap = self._pools({"swa_kv": [0, 5], "hca_state": [0, 4]})
        for tag in ("swa_kv", "hca_state"):
            eq(ap.allocated(tag, 0, p(10, 300, 600)).tolist(), [False, True, False])
        ret = pp.ErniePagedPools.retained
        ok(torch.equal(ret("swa_kv", pos, 300, 128, 128), pos >= 173))
        ok(torch.equal(ret("hca_state", pos, 300, 128, 128), pos >= 256))
        self.assertFalse(bool(ret("hca_state", pos[:256], 256, 128, 128).any()))

    def test_dispatch_warmup_target_verify_and_multimax(self):
        eq, ok, d = self.assertEqual, self.assertTrue, self.args.dim
        kw = dict(kv_cache=None, transformer=None, args=self.args)
        kw.update(_emit_mtp_pre_hc=False, _capture_mtp_target_hidden=False)
        inp0 = PyModelInputs(input_ids=torch.zeros(5, dtype=_I32))
        eq(tuple(Ernie55Model.forward(NS(**kw), inp0).hidden_states.shape), (5, d))

        sk = dict(embed=torch.zeros(16, d, device=self.dev, dtype=_BF), args=self.args)
        sk.update(
            n=self.args.hc_mult, use_fused=False, layers=[], final_norm=lambda x: x
        )
        sk.update(hc_head=NS(head=lambda x: x.mean(dim=1).to(_BF)))
        sk.update(begin_dp_ep_step=lambda *a, **k: None, end_dp_ep_step=lambda: None)
        stub, req = NS(**sk), fk.FakeRequest(self.cache)
        c0 = (torch.tensor([1, 2, 3], device=self.dev), 0)
        fk.prefill(stub, self.cache, [req], [c0], self.dev)
        kw.update(kv_cache=self.cache, transformer=stub, _cp_enabled=False)
        kw.update(_last_cp_prefill_ctx=None, _mtp_target_hidden_states=None)
        kw["_build_prepare_streams_fn"] = lambda _i: None
        live = NS(**kw)
        for n_en, toks, tv, il, seq, cu, pl in (
            (4, [4], False, [3], [3], [0, 0], None),
            (6, [5, 6], True, [2], [3], None, [4]),
        ):
            req.ensure(n_en)
            bt = {}
            for tag in self.cache.group_tags:
                a = PyAttentionInputs()
                a.is_prefill, a.is_target_verify = False, tv
                a.input_lengths, a.sequence_lengths = _t32(il), _t32(seq)
                if cu is not None:
                    a.cu_seqlens = _t32(cu)
                if pl is not None:
                    a.prefix_lengths = _t32(pl)
                a.kv_cache_kernel_block_id_device = _t32([req.tables[tag]], self.dev)
                bt[tag] = a
            t_in = torch.tensor(toks, device=self.dev)
            res = Ernie55Model.forward(
                live, PyModelInputs(input_ids=t_in, attention_inputs=bt)
            )
            eq(tuple(res.hidden_states.shape), (len(toks), d))

        R = (14.875, 15.8125, 8.75, 0.3046875)
        T = (-0.095703125, 0.470703125, -0.15625, -0.01531982421875)

        def _mk(r, t):
            t_ns = NS(multimax_ranges=r, multimax_ts=t)
            t_ns.multimax_ranges_f32, t_ns.multimax_ts_f32 = None, None
            return NS(transformer=t_ns)

        g = torch.Generator().manual_seed(5)
        lg = (torch.randn(6, 1000, generator=g) * 20).to(self.dev)
        rv, tv_t = torch.tensor(R, dtype=_BF, device=self.dev), torch.tensor(
            T, dtype=_BF, device=self.dev
        )
        am = Ernie55Model._apply_multimax
        got = am(_mk(rv, tv_t), lg)
        eq((got.dtype, got.shape), (torch.float32, lg.shape))
        ok(torch.equal(got, multimax(lg, rv, tv_t)))
        rl = torch.relu
        ref = lg + T[0] * rl(R[0] - lg) + T[1] * rl(lg - R[1])
        ref = ref + T[2] * rl(R[2] - lg) ** 2 + T[3] * rl(lg - R[3]) ** 2
        torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-5)
        self.assertGreater((got - lg).abs().max().item(), 1.0)
        cl, z = torch.randn(3, 50) * 20, torch.zeros(4, dtype=_BF)
        ok(torch.equal(am(_mk(z, z), cl), cl))
        self.assertIs(am(_mk(None, None), cl), cl)
        self.assertIs(am(NS(transformer=None), cl), cl)

    def test_parse_decode_batch_and_subpage64_indexer_kv(self):
        eq, B, a = self.assertEqual, 16, PyAttentionInputs()
        a.is_prefill, a.is_target_verify = False, False
        a.sequence_lengths = torch.arange(10, 10 + B, dtype=_I32)
        a.input_lengths = torch.full((B,), 100, dtype=_I32)
        reqs, pos = _parse_decode_batch({"d_kv": a}, None, B)
        exp = (B, (0, 1, 10), (15, 1, 25), list(range(10, 10 + B)))
        eq((len(reqs), reqs[0], reqs[-1], pos.tolist()), exp)

        ls = [2 if i % 2 == 0 else 3 for i in range(12)]
        st = [50 + i * 7 for i in range(12)]
        a2 = PyAttentionInputs()
        a2.is_prefill, a2.is_target_verify = True, True
        a2.input_lengths, a2.prefix_lengths = _t32(ls), _t32(st)
        r2, p2 = _parse_decode_batch({"d_kv": a2}, None, sum(ls))
        eq(len(r2), 12)
        eq(p2.tolist(), [p for lb, pb in zip(ls, st) for p in range(pb, pb + lb)])

        tag, d = pp.INDEXER_KV_TAG, self.args.index_head_dim
        eq(self.cache.entry_bytes[tag], d + 4)
        pools = self._pools({tag: [1]})
        eq(pools._index_head_dim, d)
        ip = self._pos(0, 63, 64, 127, 128, 199)
        torch.manual_seed(19)
        vals = (torch.randn(ip.numel(), d, device=self.dev) * 0.5).to(_BF)
        pools.write(1, tag, 0, ip, vals)
        got = pools.read(1, tag, 0, ip)
        eq((got.dtype, tuple(got.shape)), (_BF, (ip.numel(), d)))
        err = (got.float() - vals.float()).norm() / vals.float().norm().clamp_min(1e-12)
        self.assertLess(float(err), 0.08)

        ppad = self._pools({tag: [0, 2]}, is_s_padded=True)
        ppos, pvals = self._pos(5, 260, 330), torch.full(
            (3, d), 2.0, dtype=_BF, device=self.dev
        )
        ppad.write(1, tag, 0, ppos, pvals)
        pgot = ppad.read(1, tag, 0, ppos)
        eq(float(pgot[0].abs().max()), 0.0)
        torch.testing.assert_close(pgot[1:], pvals[1:], rtol=0.08, atol=0.1)

    def test_validate_cpu_block_tables_and_l2_policy(self):
        tags, tpb, mb = pp.FULL_POOL_TAGS + pp.RING_POOL_TAGS, 256, 300
        f = lambda _t: tpb
        kv_c = NS(group_tags=list(tags), get_kernel_seq_size_per_block=f)
        kv_c.get_seq_size_per_block, kv_c.get_entries_per_block = f, lambda _t: 256

        def _mk(rows, ttag=None):
            bt = torch.arange(1, 1 + len(rows) * mb, dtype=_I32).view(len(rows), mb)
            bad = bt.clone()
            for b, rv in enumerate(rows):
                for col, val in (rv or {}).items():
                    bad[b, col] = val
            out = {}
            for t in tags:
                a = PyAttentionInputs()
                a.kv_cache_kernel_block_id = (
                    bad.clone() if ttag in (None, t) else bt.clone()
                )
                out[t] = a
            return out

        val = pp.validate_cpu_block_tables
        ok = [(0, 64, 0), (64, 6656, 58880), (6720, 0, 128), (6720, 300, 1025)]
        val(_mk([None] * 5), kv_c, ok + [(7020, 1, 65535)])
        val(_mk([None]), kv_c, [(0, 129, 0)])

        for tag, bad_b, cz in (
            (pp.D_KV_TAG, (0, 6656, 58880), 250),
            (pp.INDEXER_KV_TAG, (0, 100, 1000), 4),
            (pp.HCA_KV_TAG, (0, 512, 512), 3),
            (pp.SWA_KV_TAG, (0, 64, 58880), 58880 // tpb),
            (pp.HCA_STATE_TAG, (0, 200, 1025), 1024 // tpb),
        ):
            with self.assertRaises(RuntimeError) as cm:
                val(_mk([None, {cz: 0}], tag), kv_c, [(0, 10, 0), bad_b])
            self.assertIn(pp.UNALLOCATED_TAG, str(cm.exception))
            self.assertIn(f"tag={tag} req=1 col={cz}", str(cm.exception))

        with self.assertRaises(RuntimeError) as oob:
            val(_mk([None]), kv_c, [(0, 256, mb * tpb)])
        self.assertIn(pp.UNALLOCATED_TAG, str(oob.exception))
        self.assertIn(f"col={mb}", str(oob.exception))

        smd._ensure_l2_persist_configured()
        self.assertEqual(os.environ["FLASH_MLA_NO_L2_PERSIST"], "1")


if __name__ == "__main__":
    unittest.main()
