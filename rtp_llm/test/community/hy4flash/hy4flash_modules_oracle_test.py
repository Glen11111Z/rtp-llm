"""Hy4-flash module oracle and module-TP/EP equivalence CPU tests."""

import math
import unittest
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

import rtp_llm.models_py.modules.hy4flash.engram as eng
import rtp_llm.models_py.modules.hy4flash.indexer as ix_m
import rtp_llm.models_py.modules.hy4flash.transformer as tr_m
import rtp_llm.test.community.hy4flash.hy4flash_test_helpers as th
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection, Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.moe import Hy4LatentMoe
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.utils.model_weight import W, sp_0, sp_id, sp_neg1

torch.manual_seed(0)
_R, _L, _WD = th._r, F.linear, {**W.__dict__, **Hy4W.__dict__}
_S0 = "q_b_w q_b_s gate_w gate_s kv_kc kv_vc attn_sink".split()
_SI = "q_a_w kv_a_w post_proj_norm routed_expert_down_w routed_expert_up_w "
_SI += "shared_w1 shared_w2 shared_w3 dense_w1 dense_w2 dense_w3 "
_SI += "moe_gate_up_w moe_gate_up_s moe_down_w moe_down_s"
_SP0 = tuple(_WD[f"hy4_{k}"] for k in _S0)
_SPID = tuple(_WD[f"hy4_{k}"] for k in _SI.split())


def _cl(a, b, tol=1e-5):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _alw(a, lid, sw=True):
    kw = dict(seed=None, scale=0.5, sink_scale=0.5, dtype=torch.float32)
    lw = th.make_attn_weights(a, lid, **kw)
    if not sw:
        lw.pop(Hy4W.hy4_post_proj_norm, None)
    return lw


def _mlw(a, full=False):
    e, it, c = a.n_routed_experts, a.moe_inter_dim, a.dim
    lat = c if full else a.routed_expert_hidden
    lw = {W.moe_gate: _R(e, c), W.e_score_correction_b: _R(e)}
    lw[W.moe_w1], lw[W.moe_w2] = _R(e, 2 * it, lat), _R(e, lat, it)
    lw[Hy4W.hy4_shared_w1], lw[Hy4W.hy4_shared_w2] = _R(it, c), _R(c, it)
    lw[Hy4W.hy4_shared_w3] = _R(it, c)
    if not full:
        lw[Hy4W.hy4_routed_expert_down_w], lw[Hy4W.hy4_moe_norm] = _R(
            lat, c
        ), torch.ones(c)
        lw[Hy4W.hy4_routed_expert_up_w] = _R(c, lat)
    return lw


def _hclw(c, n):
    lw = {Hy4W.hy4_hc_attn_fn: _R(2 * n, n * c), Hy4W.hy4_hc_attn_base: _R(2 * n)}
    lw[Hy4W.hy4_hc_attn_scale], lw[Hy4W.hy4_hc_ffn_fn] = _R(2), _R(2 * n, n * c)
    lw[Hy4W.hy4_hc_ffn_base], lw[Hy4W.hy4_hc_ffn_scale] = _R(2 * n), _R(2)
    return lw


def _idx_lg(a, rp, lw, hid, qr, k_f, pq):
    b, s, hs, d = hid.shape[0], hid.shape[1], a.indexer_heads, a.indexer_head_dim
    q = _L(qr, lw[Hy4W.hy4_indexer_wq]).view(b, s, hs, d)
    cq, sq = rp.cos_sin(pq, "indexed_attention")
    dp = d - a.qk_rope
    qrr = apply_hy4_rope(q[..., dp:], q[..., dp:], cq, sq)[0]
    q_f = torch.cat([q[..., :dp], qrr], -1).float()
    hw = _L(hid, lw[Hy4W.hy4_indexer_head_w]).float() * (hs**-0.5 * d**-0.5)
    return (hw.unsqueeze(-2) @ F.relu(q_f @ k_f.float().unsqueeze(1).mT)).squeeze(-2)


def _moe_ref(a, lw, hid, full=False):
    fl = hid.reshape(-1, a.dim)
    sc = _L(fl.float(), lw[W.moe_gate].float()).sigmoid()
    bs = sc + lw[W.e_score_correction_b].float()
    _, ti = torch.topk(bs, a.n_activated_experts, -1)
    tw = sc.gather(1, ti)
    tw = tw / (tw.sum(-1, keepdim=True) + 1e-20) * a.route_scale
    lat = fl if full else _L(fl, lw[Hy4W.hy4_routed_expert_down_w])
    lim = a.swiglu_limit
    g, u = torch.einsum("td,tkod->tko", lat, lw[W.moe_w1][ti]).chunk(2, -1)
    act = F.silu(g.clamp(max=lim)) * u.clamp(min=-lim, max=lim)
    rt = (torch.einsum("tko,tkdo->tkd", act, lw[W.moe_w2][ti]) * tw[..., None]).sum(1)
    ro = rt if full else _L(rt, lw[Hy4W.hy4_routed_expert_up_w])
    sh = F.silu(_L(fl, lw[Hy4W.hy4_shared_w1])) * _L(fl, lw[Hy4W.hy4_shared_w3])
    cb = (ro + _L(sh, lw[Hy4W.hy4_shared_w2])).view_as(hid)
    return cb if full else _rms(cb, a.norm_eps)


class Hy4CoreModulesOracleTest(unittest.TestCase):
    def test_hc_rope_and_attention_oracles(self):
        a = th._mini_args()
        n, c, eps, mag = a.hc_mult, a.dim, a.hc_eps, a.hc_magnitude

        def _mix(st, fn):
            fl = st.flatten(1)
            return _L(fl, fn) * torch.rsqrt(fl.pow(2).mean(-1, True) + a.norm_eps)

        lw, st = _hclw(c, n), _R(5, n, c)
        pb, ob = lw[Hy4W.hy4_hc_attn_base].split(n, -1)
        ps, os_ = lw[Hy4W.hy4_hc_attn_scale].unbind(0)
        pl, ol = _mix(st, lw[Hy4W.hy4_hc_attn_fn]).split(n, -1)
        post, out = Hy4HyperConnection(a, lw, "attn")(st)
        _cl(post, mag * torch.sigmoid(ol * os_ + ob) + eps, 0)
        _cl(out, ((torch.sigmoid(pl * ps + pb) + eps).unsqueeze(-1) * st).sum(1), 0)
        hf, hb, hs, s4 = _R(n, n * c), _R(n), _R(1), _R(4, n, c)
        gw = {
            Hy4W.hy4_hc_head_fn: hf,
            Hy4W.hy4_hc_head_base: hb,
            Hy4W.hy4_hc_head_scale: hs,
        }
        p4 = torch.sigmoid(_mix(s4, hf) * hs + hb) + eps
        _cl(Hy4HyperHead(a, gw)(s4), (p4.unsqueeze(-1) * s4).sum(1), 0)
        p3, sub3, res3 = _R(3, 2), _R(3, 16), _R(3, 2, 16)
        rc = p3[..., None] * sub3[:, None] + res3
        _cl(Hy4HyperConnection.combine(p3, sub3, res3), rc, 0)
        rp = Hy4Rope(a)
        pos3 = torch.stack([torch.arange(o, o + 5).view(1, 5) for o in (0, 100, 200)])
        cos, _ = rp.cos_sin(pos3, "indexed_attention")
        _cl(cos[..., :2], cos[..., 2:], 0)
        inv = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
        self.assertLess(abs(float(cos[0, 0, 1]) - math.cos(100.0 * inv[1])), 1e-6)
        q, k, raw = _R(2, 3, 2, 8), _R(2, 3, 1, 8), _R(2, 3, 8)
        ct, st_ = raw.cos().unsqueeze(2), raw.sin().unsqueeze(2)
        qo, ko = apply_hy4_rope(q, k, ct, st_)
        ci, si = (t[..., :4].repeat_interleave(2, -1) for t in (ct, st_))
        for o, x in ((qo, q), (ko, k)):
            rx = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
            _cl(o, (x.float() * ci + rx.float() * si).to(x.dtype), 0)
        lw0, hid, pos = _alw(a, 0), _R(2, 5, a.dim), torch.arange(5).view(1, 5)
        out = Hy4GatedMla(a, lw0, 0, rp)(hid, pos, cache=None)
        h, np_, rd = a.heads_for(0), a.qk_nope, a.qk_rope
        v, kvl = a.v_head, a.kv_lora_rank
        qn = _rms(_L(hid, lw0[Hy4W.hy4_q_a_w]), a.norm_eps)
        q = _L(qn, lw0[a.q_b_key(0)]).view(2, 5, h, np_ + rd)
        gate = _L(hid, lw0[a.gate_key(0)]).view(2, 5, h, v).sigmoid().transpose(1, 2)
        lat, kr = _L(hid, lw0[Hy4W.hy4_kv_a_w]).split([kvl, rd], -1)
        lat, (ca, sa) = _rms(lat, a.norm_eps), rp.cos_sin(pos, "indexed_attention")
        qr, krt = apply_hy4_rope(q[..., np_:], kr.unsqueeze(2), ca, sa)
        kn = torch.einsum("bkl,hol->bhko", lat, lw0[Hy4W.hy4_kv_kc].view(h, np_, kvl))
        val = torch.einsum("bkl,hvl->bhkv", lat, lw0[Hy4W.hy4_kv_vc].view(h, v, kvl))
        key = torch.cat([kn, krt.squeeze(2).unsqueeze(1).expand(2, h, 5, rd)], -1)
        qf = torch.cat([q[..., :np_], qr], -1).transpose(1, 2).float()
        sc = (qf @ key.float().mT) * ((np_ + rd) ** -0.5)
        cm = torch.arange(5) > torch.arange(5).unsqueeze(-1)
        sk = lw0[Hy4W.hy4_attn_sink].float().view(1, h, 1, 1).expand(2, h, 5, 1)
        cb = torch.cat([sc.masked_fill(cm, float("-inf")), sk], -1)
        pr = torch.softmax(cb - cb.max(-1, keepdim=True).values, -1)[..., :-1]
        ao = ((pr @ val.float()).to(val.dtype) * gate).transpose(1, 2)
        _cl(out, _rms(_L(ao.reshape(2, 5, h * v), lw0[a.o_key(0)]), a.norm_eps))
        lw2, h6, p6 = _alw(a, 2), _R(1, 6, a.dim), torch.arange(6).view(1, 6)
        inc, c = Hy4GatedMla(a, lw2, 2, rp), th.OracleKVCache()
        steps = [inc(h6[:, i : i + 1], p6[:, i : i + 1], cache=c) for i in range(6)]
        _cl(torch.cat(steps, 1), Hy4GatedMla(a, lw2, 2, rp)(h6, p6))
        as_, ac = Hy4GatedMla(a, _alw(a, 1), 1, rp), Hy4GatedMla(a, lw0, 0, rp)
        kv, cpu = torch.tensor([9, 4, 3]), torch.device("cpu")
        for fn in (as_._sliding_mask, ac._causal_mask):
            bt = fn(kv, 2, 9, cpu)
            self.assertEqual(tuple(bt.shape), (3, 1, 2, 9))
            for i, kl in enumerate((9, 4, 3)):
                self.assertTrue(torch.equal(bt[i], fn(kl, 2, 9, cpu)[0]))

    def test_compressed_indexer_moe_and_engram_oracles(self):
        a = th._mini_args()
        rp, d = Hy4Rope(a), a.indexer_head_dim
        ikw = dict(seed=None, scale=0.5, ape_scale=0.5, dtype=torch.float32)
        lw = th.make_indexer_weights(a, **ikw)
        ix = ix_m.Hy4CompressedIndexer(a, lw, rp)
        tk = _R(2, 6, d)
        gi = tk.reshape(2, 3, 2, d).float()
        wg = (_L(gi, ix.key_gate_w) + ix.ape).softmax(2)
        rp_ = _rms((_L(gi, ix.key_value_w) * wg).sum(2), a.norm_eps)
        _cl(ix.pool_groups(tk), (rp_ * ix.key_norm).to(tk.dtype), 1e-6)
        hid, qr, gk = _R(1, 4, a.dim), _R(1, 4, a.q_lora_rank), _R(1, 4, d)
        pos, dp = torch.arange(4).view(1, 4), d - a.qk_rope
        qgi = (torch.arange(4) // a.indexer_compress_ratio).expand(1, -1)
        rec = ix.group_recall(hid, qr, gk, pos, pos, qgi)
        gc, gs = rp.cos_sin(pos, "indexed_attention")
        gt = gk.unsqueeze(2)[..., dp:]
        krr = apply_hy4_rope(gt, gt, gc, gs)[0]
        kf = torch.cat([gk.unsqueeze(2)[..., :dp], krr], -1).squeeze(2)
        lg = _idx_lg(a, rp, lw, hid, qr, kf, pos)
        lg = lg.masked_fill(torch.arange(4) >= qgi.unsqueeze(-1), float("-inf"))
        top_n = min(a.indexer_group_topk - 1, 4)
        _cl(rec, torch.cat([lg.topk(top_n, -1).indices, qgi.unsqueeze(-1)], -1), 0)
        hb, qrb = _R(2, 2, a.dim), _R(2, 2, a.q_lora_rank)
        tkb, kvl = _R(2, 10, d), torch.tensor([10, 5])
        pb = (kvl[:, None] - 2 + torch.arange(2)).long()
        ipb = torch.arange(10).view(1, -1).expand(2, -1)
        bt = ix.token_mask(hb, qrb, tkb, pb, ipb, kvl)
        for i, kv in enumerate((10, 5)):
            sl = slice(i, i + 1)
            sc = ix.token_mask(hb[sl], qrb[sl], tkb[sl], pb[sl], ipb[sl], kv)
            ok = bool(sc.all()) and bool(bt[i, :, :kv].all())
            self.assertTrue(ok if kv <= a.candidate_topk else torch.equal(bt[i], sc[0]))
        lw_m = _mlw(a)
        moe, x4 = Hy4LatentMoe(a, lw_m, use_fused_moe=False), _R(1, 4, a.dim)
        _cl(moe(x4), _moe_ref(a, lw_m, x4))
        m_lim = Hy4LatentMoe(th._mini_args(swiglu_limit=0.5), lw_m, use_fused_moe=False)
        self.assertFalse(torch.isnan(m_lim(torch.randn(1, 3, a.dim))).any())
        half = max(1, np.iinfo(np.int64).max // 20)
        rv = np.random.default_rng(20014).integers(0, half, 3, np.int64) * 2 + 1
        _cl(eng.draw_hash_multipliers(0, 2, 10), torch.tensor(rv.tolist()), 0)
        pr, lkp = [3, 5, 7, 11], torch.arange(10, dtype=torch.int32)
        ng = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64)
        mt = torch.tensor([11, 13, 17], dtype=torch.int64)
        hi = eng.hash_ngrams(ng, lkp, mt, torch.tensor(pr), 3, 2, lkp[2])
        want_h = [(11 ^ 39) % 3, (11 ^ 39) % 5, (11 ^ 39 ^ 68) % 7, (11 ^ 39 ^ 68) % 11]
        self.assertEqual([int(hi[0, 0, j]) for j in range(4)], want_h)
        ew, tbl = th.make_engram_weights(a), _R(sum(pr), 4)
        lay = eng.Hy4EngramLayer(a, 1, ew, tbl, lkp)
        oe = lay(_R(1, 3, a.hc_mult, a.dim), ng, torch.tensor([[True, True, False]]))
        self.assertTrue(torch.all(oe[:, 2] == 0) and not torch.all(oe[:, 0] == 0))

        def _h_raw(m, ngs):
            hv = m.head_vocab_sizes
            ix_ = eng.hash_ngrams(ngs, lkp, m.multipliers, hv, 3, 2, m.pad_compressed)
            return ix_, tbl[(ix_ + m.offsets).reshape(-1)].view(*ix_.shape, 4)

        aq = th._mini_args(engram_fp8_embedding=True)
        lq = eng.Hy4EngramLayer(aq, 1, ew, tbl.clone(), lkp)
        iq, rr = _h_raw(lq, ng)
        rt = eng.fp8_round_trip(rr.float()).to(rr.dtype)
        self.assertTrue(lq.table is None and torch.equal(lq._lookup(iq), rt))
        s2, ng2 = _R(1, 2, a.hc_mult, a.dim), ng[:, :2]
        o2 = lay(s2, ng2, torch.ones(1, 2, dtype=torch.bool))
        _, r2 = _h_raw(lay, ng2)
        e_ = a.norm_eps
        hns = [hy4_rmsnorm(r2[..., i, :], lay.head_norms[i], e_) for i in range(4)]
        fl2 = torch.stack(hns, -2).flatten(-2)
        kp0 = _L(fl2, lay.key_projs[0]) + lay.key_biases[0]
        k0 = hy4_rmsnorm(kp0, lay.norm_key[0], e_)
        q0 = hy4_rmsnorm(s2[:, :, 0, :], lay.norm_query[0], e_)
        g0 = (k0.float() * q0.float()).sum(-1) * (a.dim**-0.5)
        g0 = torch.sigmoid(g0.abs().clamp(min=1e-6).sqrt() * torch.sign(g0))
        mn = _L(fl2, lay.value_proj_w) + lay.value_proj_b
        mn = lay.pre_gamma * _rms(mn.float(), 1e-6).to(mn.dtype)
        _cl(o2[:, :, 0, :], g0.unsqueeze(-1) * mn + lay.per_hc_scales[0] * mn)


class Hy4TpEpAndTokenDsaOracleTest(unittest.TestCase):
    def _run2(self, ms, call):
        bank, outs = [], {}
        for r in (1, 0):
            rd = th.banked_reducer(bank) if r else th.replay_reducer(bank)
            ms[r].tp_all_reduce = rd
            outs[r] = call(ms[r])
        self.assertEqual(len(bank), 0)
        return outs[0]

    def test_tp_ep_equivalence_gather_and_strategy_pins(self):
        a = th._mini_args(heads=4, swa_heads=2)
        tp2 = replace(a, tp_size=2)
        hs = (a.heads_for(0), a.heads_for(1), tp2.heads_for(0), tp2.heads_for(1))
        self.assertEqual(hs, (4, 2, 2, 1))
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_HEADS"):
            replace(th._mini_args(heads=4, swa_heads=3), tp_size=2).heads_for(1)

        def _sla(lw, lid, r):
            h = a.heads if a.is_indexed(lid) else a.swa_heads
            loc, qk, n, v = h // 2, a.qk_nope + a.qk_rope, a.qk_nope, a.v_head
            s0, s1, kvl = r * loc, (r + 1) * loc, a.kv_lora_rank
            o = dict(lw)
            o[a.q_b_key(lid)] = lw[a.q_b_key(lid)][s0 * qk : s1 * qk].contiguous()
            o[a.gate_key(lid)] = lw[a.gate_key(lid)][s0 * v : s1 * v].contiguous()
            o[a.o_key(lid)] = lw[a.o_key(lid)][:, s0 * v : s1 * v].contiguous()
            kc, vc = lw[Hy4W.hy4_kv_kc].view(h, n, kvl), lw[Hy4W.hy4_kv_vc].view(
                h, v, kvl
            )
            o[Hy4W.hy4_kv_kc] = kc[s0:s1].reshape(-1).contiguous()
            o[Hy4W.hy4_kv_vc] = vc[s0:s1].reshape(-1).contiguous()
            o[Hy4W.hy4_attn_sink] = lw[Hy4W.hy4_attn_sink][s0:s1]
            return o

        def _slm(ar, lw, r):
            loc = ar.n_routed_experts // 2
            s0, s1 = r * loc, (r + 1) * loc
            w1, w2 = lw[W.moe_w1][s0:s1].contiguous(), lw[W.moe_w2][s0:s1].contiguous()
            return {**lw, W.moe_w1: w1, W.moe_w2: w2}

        rp, hid, pos = Hy4Rope(a), _R(2, 5, a.dim), torch.arange(5).view(1, 5)
        for lid in (0, 1):
            lw = _alw(a, lid)
            a0, a1 = replace(a, tp_size=2, tp_rank=0), replace(a, tp_size=2, tp_rank=1)
            m0 = Hy4GatedMla(a0, _sla(lw, lid, 0), lid, rp)
            m1 = Hy4GatedMla(a1, _sla(lw, lid, 1), lid, rp)
            ref = Hy4GatedMla(a, lw, lid, rp)(hid, pos)
            _cl(self._run2((m0, m1), lambda m: m(hid, pos)), ref)
        with self.assertRaises(RuntimeError):
            Hy4GatedMla(replace(a, tp_size=2, tp_rank=0), _alw(a, 0), 0, rp)
        am = th._mini_args(heads=4, swa_heads=2, n_activated_experts=2)
        lwm, hm = _mlw(am), _R(2, 3, am.dim)
        e0, e1 = replace(am, ep_size=2, ep_rank=0), replace(am, ep_size=2, ep_rank=1)
        m0 = Hy4LatentMoe(e0, _slm(am, lwm, 0), use_fused_moe=False)
        m1 = Hy4LatentMoe(e1, _slm(am, lwm, 1), use_fused_moe=False)
        ref_m = Hy4LatentMoe(am, lwm, use_fused_moe=False)(hm)
        _cl(self._run2((m0, m1), lambda m: m(hm)), ref_m)
        with self.assertRaisesRegex(KeyError, "HY4_FUSED_MOE_WEIGHTS"):
            Hy4LatentMoe(replace(a, ep_size=2), _slm(a, _mlw(a), 0))
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_EP_LAYOUT"):
            Hy4LatentMoe(replace(a, ep_size=2, ep_rank=0), _mlw(a))
        a5 = replace(th._mini_args(heads=4, swa_heads=2, n_routed_experts=5), ep_size=2)
        with self.assertRaisesRegex(ValueError, "HY4_MODULE_EP_EXPERTS"):
            Hy4LatentMoe(a5, {})
        full, c2 = _R(a.vocab_size, a.dim), a.dim // 2
        ids = torch.randint(0, a.vocab_size, (2, 5))
        oth = full[:, c2:][ids].reshape(-1, c2)
        fn_g = tr_m.tp_gather_hidden
        _cl(fn_g(full[:, :c2][ids], 2, lambda f: torch.cat([f, oth], 0)), full[ids], 0)
        loc = _R(3, 4, 8)
        self.assertIs(fn_g(loc, 1), loc)
        pins = ((sp_0, _SP0), (sp_neg1, (Hy4W.hy4_o_w, Hy4W.hy4_o_s)), (sp_id, _SPID))
        for want, ks in pins:
            for k in ks:
                self.assertIs(W.gpt_style_tp_strategy[k], want)
        qk = a.qk_nope + a.qk_rope
        qb, ow = _R(4 * qk, a.q_lora_rank), _R(a.dim, 4 * a.v_head)
        self.assertTrue(torch.equal(sp_0(qb, tp=2, tp_rank=1), qb[2 * qk :]))
        so = sp_neg1(ow, tp=2, tp_rank=1)
        self.assertTrue(torch.equal(so, ow[:, 2 * a.v_head :]))

    def test_token_indexer_full_width_moe_and_shared_index_transformer(self):
        def _mk_a(topk, its=None):
            b = dict(n_layers=3, layer_types=["indexed_attention"] * 3)
            b.update(indexer_types=its or ["full", "shared", "full"])
            b.update(sandwich_norm=False, use_compressed_indexer=False)
            b.update(routed_expert_hidden=0, sliding_window=0, index_topk=topk)
            b["mlp_layer_types"] = ["dense", "sparse", "sparse"]
            ar = th._mini_args(indexer_heads=4, indexer_head_dim=8, **b)
            ar.fused_moe_executor = False
            return ar

        def _tlw(ar):
            d, nh = ar.indexer_head_dim, ar.indexer_heads
            lw = {Hy4W.hy4_indexer_wq: _R(nh * d, ar.q_lora_rank)}
            lw[Hy4W.hy4_indexer_wk], lw[Hy4W.hy4_indexer_head_w] = _R(d, ar.dim), _R(
                nh, ar.dim
            )
            lw[Hy4W.hy4_indexer_key_norm] = torch.ones(d) + _R(d) * 0.1
            lw[Hy4W.hy4_indexer_key_norm_b] = _R(d) * 0.1
            return lw

        torch.manual_seed(11)
        a, eq = _mk_a(4), self.assertEqual
        lw, rp = _tlw(a), Hy4Rope(a)
        ix = ix_m.Hy4TokenIndexer(a, lw, rp)
        b, s, k, d = 2, 3, 10, a.indexer_head_dim
        hk, pk = _R(b, k, a.dim), torch.arange(k).view(1, 1, k).expand(3, b, k)
        keys = ix.token_keys(hk, pk)
        nw = lw[Hy4W.hy4_indexer_key_norm].float()
        nb = lw[Hy4W.hy4_indexer_key_norm_b].float()
        kl = _L(hk, lw[Hy4W.hy4_indexer_wk]).float()
        kr0 = F.layer_norm(kl, (d,), nw, nb, 1e-6).to(hk.dtype)
        kp, kr = kr0.split([d - a.qk_rope, a.qk_rope], -1)
        ck, sk = rp.cos_sin(pk, "indexed_attention")
        krr = apply_hy4_rope(kr.unsqueeze(2), kr.unsqueeze(2), ck, sk)[0].squeeze(2)
        kref = torch.cat([kp, krr], -1)
        _cl(keys, kref, 0)
        hq, qr = _R(b, s, a.dim), _R(b, s, a.q_lora_rank)
        pq0 = torch.stack([torch.arange(0, 3), torch.arange(7, 10)])
        pq = pq0[None].expand(3, b, s)
        tkw = dict(kv_limit=10, allow_dense_shortcut=False, use_fp8_kernel=False)
        got = ix.topk_indices(hq, qr, keys, pq, torch.tensor([3, 10]), **tkw)
        eq((tuple(got.shape), got.dtype), ((b, s, 4), torch.int32))
        eq(got[0].tolist(), [[0, -1, -1, -1], [0, 1, -1, -1], [0, 1, 2, -1]])
        lg = _idx_lg(a, rp, lw, hq, qr, kref, pq)
        for si, rl_n in enumerate((8, 9, 10)):
            rl = lg[1, si].clone()
            rl[rl_n:] = float("-inf")
            eq(got[1, si].tolist(), rl.topk(4, -1).indices.to(torch.int32).tolist())
        skw = dict(kv_limit=3, allow_dense_shortcut=True, use_fp8_kernel=False)
        k3, t3 = keys[:, :3], torch.tensor([3, 3])
        r3 = ix.topk_indices(hq[:, :1], qr[:, :1], k3, pq[:, :, :1], t3, **skw)
        self.assertIsNone(r3)
        lwm, x = _mlw(a, full=True), _R(2, 4, a.dim)
        moe = Hy4LatentMoe(a, lwm, use_fused_moe=False)
        self.assertTrue(moe.routed_down is None and moe.combine_norm is None)
        _cl(moe(x), _moe_ref(a, lwm, x, full=True))
        at = _mk_a(3)
        c, n, di = at.dim, at.hc_mult, at.dense_inter_dim
        lwd = {Hy4W.hy4_dense_w1: _R(di, c), Hy4W.hy4_dense_w2: _R(c, di)}
        lwd[Hy4W.hy4_dense_w3] = _R(di, c)
        gw = {W.embedding: _R(at.vocab_size, c), W.final_ln_gamma: torch.ones(c)}
        gw[Hy4W.hy4_hc_head_fn], gw[Hy4W.hy4_hc_head_base] = _R(n, n * c), _R(n)
        gw[Hy4W.hy4_hc_head_scale] = _R(1)
        lws = []
        for lid in range(3):
            li = {**_alw(at, lid, False), **_hclw(c, n)}
            li[W.pre_ln_gamma] = li[W.post_ln_gamma] = torch.ones(c)
            li.update(_tlw(at) if at.has_own_indexer(lid) else {})
            li.update(_mlw(at, full=True) if at.is_sparse_mlp(lid) else lwd)
            lws.append(li)
        tr = tr_m.Hy4Transformer(at, gw, lws)
        b0, b1, b2 = tr.blocks
        ok_b = b0.attn.indexer is not None and b1.attn.is_shared_indexer
        ok_b = ok_b and b2.attn.indexer is not None and b0.attn.post_norm is None
        self.assertTrue(ok_b and b0.mlp.post_fc2_norm is None)
        seen, orig = [], b1.attn._forward_impl

        def _spy(*aa, **kw):
            ks = "shared_topk_indices"
            seen.append(kw[ks] if ks in kw else None)
            return orig(*aa, **kw)

        b1.attn._forward_impl = _spy
        cache = th.OracleKVCache()
        opf = tr(input_ids=torch.randint(0, at.vocab_size, (1, 6)), cache=cache)
        eq((tuple(opf.shape), sorted(cache.token_keys)), ((1, 6, c), [0, 2]))
        p6 = torch.full((3, 1, 1), 6, dtype=torch.long)
        id1 = torch.randint(0, at.vocab_size, (1, 1))
        odc = tr(input_ids=id1, position_ids=p6, cache=cache)
        eq((tuple(odc.shape), tuple(seen[0].shape)), ((1, 1, c), (1, 6, 3)))
        eq(tuple(seen[1].shape), (1, 1, 3))
        with self.assertRaisesRegex(ValueError, "HY4_INDEXER_SHARE"):
            tr_m.Hy4Transformer(_mk_a(3, ["shared", "full", "full"]), gw, lws)


if __name__ == "__main__":
    unittest.main()
