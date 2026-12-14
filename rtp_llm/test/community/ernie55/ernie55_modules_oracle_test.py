"""ERNIE-5.5 module oracle tests vs Megatron-Bridge / mcore reference formulas."""

import contextlib
import dataclasses
import json
import math
import types
import unittest
from unittest import mock

import torch as T
import torch.nn.functional as F

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.hc import ErnieHcHead, ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.moe import ErnieSplitFeatureRouter
from rtp_llm.models_py.modules.ernie55.quant import multimax
from rtp_llm.test.community.ernie55 import synth_fixtures as sf
from rtp_llm.utils.model_weight import W

_CPU, _BF, _F32, _WV = (
    T.device("cpu"),
    T.bfloat16,
    T.float32,
    {**vars(W), **vars(ErnieW)},
)
_NS, _close, _es = types.SimpleNamespace, T.testing.assert_close, T.einsum
_MINI = (
    '{"dim":16,"n_layers":4,"h_heads":2,"h_head_dim":8,"h_q_lora_rank":6,'
    '"h_rope_head_dim":4,"o_groups":2,"o_lora_rank":5,"window_size":3,"d_heads":2,'
    '"d_q_lora_rank":6,"d_kv_lora_rank":8,"d_qk_nope_head_dim":4,'
    '"d_qk_rope_head_dim":4,"d_v_head_dim":6,"index_n_heads":2,"index_head_dim":8,'
    '"index_topk":5,"original_seq_len":64,"moe_inter_dim":8,"moe_latent_size":8,'
    '"n_routed_experts":4,"inter_dim":12,"compress_ratios":[128,-2,128,-2]}'
)


def _mini_args(**kw) -> Ernie55Args:
    cfg = json.loads(_MINI)
    cfg.update(kw)
    return dataclasses.replace(sf.synth_args(False), **cfg)


def _dq(lw, k):
    w, s = lw[_WV[f"ernie_{k}_w"]], lw[_WV[f"ernie_{k}_s"]]
    return sf.dequant_fp8_2d_to_fp32(w, s).to(_BF)


_fl = lambda x, lw, k: F.linear(x, _dq(lw, k))


def _rms(x, w=None, eps=1e-6):
    xf = x.float()
    y = xf * T.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y.to(x.dtype) if w is None else (y * w.float()).to(w.dtype)


def _rot(x, pos, base, inv=False, split=None):
    if split is not None:
        return T.cat([x[..., :split], _rot(x[..., split:], pos, base, inv)], -1)
    xf, d = x.float(), x.shape[-1]
    ev, od = xf[..., 0::2], xf[..., 1::2]
    ang = pos.float() * (base ** (-T.arange(0, d, 2, dtype=_F32) / d))
    if ang.ndim > xf.ndim:
        ang = ang.reshape(xf.shape[0], *([1] * (xf.ndim - 2)), ang.shape[-1])
    c, s = ang.cos(), (-ang.sin() if inv else ang.sin())
    return T.stack((ev * c - od * s, od * c + ev * s), -1).flatten(-2).to(x.dtype)


def _sink_sm(lg, mask, sink):
    lg, s = lg.masked_fill(mask, float("-inf")), sink.view(lg.shape[0], 1, 1)
    pk = T.maximum(lg.max(-1, keepdim=True).values, s)
    ex = T.exp(lg - pk)
    return ex / (ex.sum(-1, keepdim=True) + T.exp(s - pk))


def _vha_gate_o(x, cq, lw, nh, shape_fn):
    u, v = lw[ErnieW.ernie_vha_u].float(), lw[ErnieW.ernie_vha_v].float()
    vh = _es("kh,thd->tkd", T.eye(nh) + v @ u.t(), x.float()).bfloat16()
    z = shape_fn(vh)
    g = T.sigmoid(_fl(cq, lw, "attn_gate").float()).to(z.dtype)
    return _fl(z * g, lw, "attn_o").float()


class MhcOracleTest(unittest.TestCase):
    def test_compute_mappings_and_hc_head_match_reference(self):
        a = _mini_args()
        T.manual_seed(0)
        n, c, rn = a.hc_mult, a.dim, T.randn
        od = n * n + 2 * n
        sp = (("mapping", (n * c, od)), ("alpha_pre", (1,)), ("alpha_post", (1,)))
        sp += (("alpha_res", (1,)), ("bias", (od,)))
        lw = {_WV["ernie_hc_attn_" + k]: rn(*s) for k, s in sp}
        hc, x = ErnieHyperConnection(a, lw, "attn"), rn(3, n * c)
        r = 1.0 / (x.norm(dim=-1, keepdim=True) / math.sqrt(x.shape[-1]) + 1e-6)
        as_ = (("pre", n), ("post", n), ("res", n * n))
        al = T.cat([lw[_WV["ernie_hc_attn_alpha_" + k]].expand(m) for k, m in as_])
        h = (
            r * (x @ lw[ErnieW.ernie_hc_attn_mapping]) * al
            + lw[ErnieW.ernie_hc_attn_bias]
        )
        hp_r, hpo_r = h[..., :n].sigmoid() + 1e-6, h[..., n : 2 * n].sigmoid() * 2
        m = h[..., 2 * n :].reshape(3, n, n).softmax(-1) + a.hc_eps
        m = m / (m.sum(-2, keepdim=True) + a.hc_eps)
        for _ in range(a.hc_sinkhorn_iters - 1):
            m = m / (m.sum(-1, keepdim=True) + a.hc_eps)
            m = m / (m.sum(-2, keepdim=True) + a.hc_eps)
        hp, hpo, hr = hc.compute_mappings(x)
        [_close(u, v) for u, v in ((hp, hp_r), (hpo, hpo_r), (hr, m))]
        st, y = x.view(3, n, c), rn(3, c)
        _close(hc.aggregate(x, hp), (st * hp_r.unsqueeze(-1)).sum(-2))
        ref = hpo_r.unsqueeze(-1) * y.unsqueeze(1) + _es("...ji,...jc->...ic", m, st)
        _close(hc.residual_update(m, x, hpo_r, y), ref.reshape(3, n * c))
        T.manual_seed(1)
        fn_t, base, sc = rn(n * c, n), rn(n), rn(1)
        head, sin = ErnieHcHead(fn_t, base, sc, dim=c, n=n), rn(5, n, c, dtype=_BF)
        xs = sin.float()
        fl = xs.reshape(5, n * c)
        mix = (fl @ fn_t) * T.rsqrt(fl.square().mean(-1, keepdim=True) + 1e-6)
        yr = (xs * (T.sigmoid(mix * sc + base) + 1e-6).unsqueeze(-1)).sum(1)
        _close(head.head(sin), yr.to(_BF), rtol=1.6e-2, atol=1.6e-2)


class RouterAndMultimaxOracleTest(unittest.TestCase):
    def test_split_feature_routing_and_multimax_match_reference(self):
        T.manual_seed(2)
        E, h, k, rn = 7, 16, 3, T.randn
        lw = {ErnieW.ernie_router_w: rn(E, h, dtype=_BF).float()}
        lw[ErnieW.ernie_router_w1] = rn(E, h, dtype=_BF).float()
        lw[ErnieW.ernie_router_bias], lw[ErnieW.ernie_router_rho] = (
            rn(E),
            T.rand(E) + 0.5,
        )
        rtr, x = ErnieSplitFeatureRouter(lw), rn(6, h, dtype=_BF)
        probs, idx = rtr.routing(rtr.gating(x), topk=k)
        xf = x.float()
        s = F.linear(xf, lw[ErnieW.ernie_router_w]).sigmoid()
        s = s + F.linear(xf, lw[ErnieW.ernie_router_w1]).sigmoid()
        ir = T.topk(s + lw[ErnieW.ernie_router_bias], k=k, dim=-1).indices
        pr = s.gather(-1, ir)
        pr = pr / (pr.sum(-1, keepdim=True) + 1e-20) * lw[ErnieW.ernie_router_rho][ir]
        [_close(u, v) for u, v in ((idx, ir), (probs, pr))]
        x0 = rn(4, 100)
        assert T.equal(multimax(x0, T.zeros(4), T.zeros(4)), x0)
        T.manual_seed(3)
        xm, r, t = rn(3, 50, dtype=_BF), rn(4, dtype=_BF), rn(4, dtype=_BF)
        xf, rl = xm.float(), T.relu
        r0, r1, r2, r3 = r.float().unbind()
        t0, t1, t2, t3 = t.float().unbind()
        q_ = t2 * rl(r2 - xf).square() + t3 * rl(xf - r3).square()
        ref = xf + t0 * rl(r0 - xf) + t1 * rl(xf - r1) + q_
        _close(multimax(xm, r, t), ref.to(_BF))


class HAttentionOracleTest(unittest.TestCase):
    def test_h_attention_matches_reference(self):
        from rtp_llm.models_py.modules.ernie55.attention import ErnieHAttention

        a = _mini_args(window_size=3, original_seq_len=0)
        lw = sf.build_h_attn_weights(a, 7, _CPU, with_compressor=True)
        T.manual_seed(7)
        for k in (
            ErnieW.ernie_attn_q_norm,
            ErnieW.ernie_attn_kv_norm,
            ErnieW.ernie_compressor_norm,
        ):
            lw[k] = T.randn_like(lw[k])
        L = 300
        T.manual_seed(11)
        x, p0 = T.randn(L, a.dim, dtype=_BF), T.arange(L)
        out = ErnieHAttention(a, lw)(x, p0, T.tensor([0, L]))
        H, D, rp = a.h_heads, a.h_head_dim, a.h_rope_head_dim
        np_, base, pos = D - rp, a.compress_rope_theta, p0.view(L, 1, 1)
        cq = _rms(_fl(x, lw, "attn_q_down"), lw[ErnieW.ernie_attn_q_norm])
        q = _rms(_fl(cq, lw, "attn_q_up").view(L, H, D))
        kv = _rms(_fl(x, lw, "attn_kv"), lw[ErnieW.ernie_attn_kv_norm])
        qr = _rot(q, pos, base, split=np_)
        kvr = _rot(kv, p0.view(L, 1), base, split=np_)
        nb = L // 128
        xb = x[: nb * 128].view(nb, 128, a.dim)
        wg, ape = lw[ErnieW.ernie_compressor_wgate], lw[ErnieW.ernie_compressor_ape]
        sc = F.linear(xb, wg).float() + ape.float()
        pl = (
            F.linear(xb, lw[ErnieW.ernie_compressor_wkv]).float() * sc.softmax(1)
        ).sum(1)
        pl = _rms(pl.to(_BF), lw[ErnieW.ernie_compressor_norm])
        br = _rot(pl, (T.arange(nb) * 128).view(nb, 1), base, split=np_)
        ks = T.cat([kvr, br], 0)
        lg = (qr.float().permute(1, 0, 2) @ ks.float().t()) / math.sqrt(D)
        ti, ki = T.arange(L).view(L, 1), T.arange(ks.shape[0])
        tk = ((ti - ki[:L].view(1, L)) < a.window_size) & (ki[:L].view(1, L) <= ti)
        bk = (ki[L:] - L).view(1, -1) < ((ti + 1) // 128)
        pr = _sink_sm(
            lg, ~T.cat([tk, bk], 1).view(1, L, -1), lw[ErnieW.ernie_attn_sink]
        )
        o = _es("hts,sc->htc", pr, ks.float()).permute(1, 0, 2)
        inv = _rot(o, pos, base, True, np_)
        G, Dg = a.o_groups, (H // a.o_groups) * D
        wog = _dq(lw, "attn_ogroup").view(G, a.o_lora_rank, Dg)
        sfn = lambda vh: _es("tgd,god->tgo", vh.reshape(L, G, Dg), wog).flatten(1)
        _close(out.float(), _vha_gate_o(inv, cq, lw, H, sfn), rtol=5e-2, atol=5e-2)


class TopkAllowedMaskTest(unittest.TestCase):
    def test_invalid_slots_do_not_clear_column0(self):
        from rtp_llm.models_py.modules.ernie55.attention import _topk_allowed

        ti = T.tensor([[2, 0, -1, -1], [-1, -1, -1, -1]])
        v, want = ti >= 0, T.tensor([[True, False, True, False, False], [False] * 5])
        assert T.equal(_topk_allowed(ti, v, 5), want)
        bad = T.zeros(2, 5, dtype=T.bool).scatter_(1, ti.clamp(min=0), v)
        assert not bool(bad[0, 0])


class DAttentionOracleTest(unittest.TestCase):
    def test_d_attention_matches_reference(self):
        from rtp_llm.models_py.modules.ernie55.attention import ErnieDAttention

        a = _mini_args(window_size=3)
        lw = sf.build_d_attn_weights(a, 13, _CPU, with_flashindexer=False)
        T.manual_seed(13)
        for k in "attn_qa_norm attn_kva_norm indexer_k_norm_w indexer_k_norm_b".split():
            lw[_WV["ernie_" + k]] = T.randn_like(lw[_WV["ernie_" + k]])
        L = 20
        T.manual_seed(17)
        x, p0 = T.randn(L, a.dim, dtype=_BF), T.arange(L)
        out = ErnieDAttention(a, lw)(x, p0, T.tensor([0, L]))
        H, np_, rp = a.d_heads, a.d_qk_nope_head_dim, a.d_qk_rope_head_dim
        v, C = a.d_v_head_dim, a.d_kv_lora_rank
        base, pos = a.rope_theta, p0.view(L, 1, 1)
        cq = _rms(_fl(x, lw, "attn_q_a"), lw[ErnieW.ernie_attn_qa_norm])
        q = _fl(cq, lw, "attn_q_b").view(L, H, np_ + rp)
        kv = _fl(x, lw, "attn_kv_a")
        ckv = _rms(kv[..., :C], lw[ErnieW.ernie_attn_kva_norm])
        ph = _dq(lw, "attn_kv_b").float().view(H, np_ + v, C)
        wuk, wuv = ph[:, :np_].transpose(1, 2), ph[:, np_:]
        qn = _es("thd,hcd->thc", q[..., :np_].float(), wuk)
        qa = T.cat([qn, _rot(q[..., np_:], pos, base).float()], -1)
        lk = T.cat([ckv, _rot(kv[..., C:], pos, base)], -1).float()
        d, Hi = a.index_head_dim, a.index_n_heads
        qi = _fl(cq, lw, "indexer_wq_b").view(L, Hi, d)
        kf = F.linear(x, lw[ErnieW.ernie_indexer_wk]).float()
        km = kf.mean(-1, keepdim=True)
        kn = (kf - km) / T.sqrt(kf.pow(2).mean(-1, keepdim=True) - km.pow(2) + 1e-6)
        kw, kb = lw[ErnieW.ernie_indexer_k_norm_w], lw[ErnieW.ernie_indexer_k_norm_b]
        ki = (kn * kw.float() + kb.float()).to(_BF)
        R, hh = d // 2, d // 4
        ang = p0.float().view(L, 1) * (base ** (-T.arange(0, R, 2, dtype=_F32) / R))
        cs, sn = ang.cos().view(L, 1, hh), ang.sin().view(L, 1, hh)

        def rh(t):
            u, z_ = t[..., :hh], t[..., hh:R]
            return T.cat([u * cs - z_ * sn, z_ * cs + u * sn, t[..., R:]], -1)

        qr = rh(qi.float()).to(_BF).float()
        kr = rh(ki.view(L, 1, d).float()).to(_BF).view(L, d).float()
        wp = F.linear(x, lw[ErnieW.ernie_indexer_weights_proj_w]).float()
        w = wp * (Hi**-0.5) * (d**-0.5)
        sc = _es("th,hts->ts", w, T.relu(_es("thd,sd->hts", qr, kr))) * (d**-0.5)
        t0, t1 = T.arange(L).view(1, L), T.arange(L).view(L, 1)
        s_ = sc.masked_fill(~(t0 <= t1 - a.window_size), float("-inf"))
        ts, tk = T.topk(s_, min(a.index_topk, L), -1)
        ok, al = T.isfinite(ts), T.zeros(L, L, dtype=T.bool)
        for t in range(L):
            al[t, tk[t][ok[t]]] = True
        al |= (t0 <= t1) & (t0 > t1 - a.window_size)
        lg = _es("thc,sc->hts", qa, lk) / math.sqrt(np_ + rp)
        pr = _sink_sm(lg, ~al.view(1, L, -1), lw[ErnieW.ernie_attn_softmax_offset])
        pj = _es("htc,hdc->htd", _es("hts,sc->htc", pr, lk[:, :C]), wuv)
        pjb = pj.permute(1, 0, 2).bfloat16()
        ref = _vha_gate_o(pjb, cq, lw, H, lambda vh: vh.flatten(1))
        _close(out.float(), ref, rtol=5e-2, atol=5e-2)


class DecodeDpEpStepScopeTest(unittest.TestCase):
    def test_decode_begin_dp_ep_step_inside_chunk_plan_scope(self):
        from rtp_llm.models_py.modules.ernie55.decode.forward import forward_decode
        from rtp_llm.models_py.modules.ernie55.fused_moe import dp_ep_dispatcher as dep
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            _uses_chunked_mega_moe,
        )

        class _FakeMegaLayer:
            use_mega_moe = True
            use_fused = False
            is_h = True

        _uses_chunked_mega_moe.register(_FakeMegaLayer)(lambda _l: True)

        mod = "rtp_llm.models_py.modules.ernie55.decode.forward"
        ids, pos = T.tensor([1, 2]), T.tensor([4, 5])
        id1, nop = lambda h, *a, **k: h, lambda *a, **k: None
        for fused in (False, True):
            with self.subTest(fused=fused):
                seen, ends, a = [], [], _mini_args(window_size=3)
                z = lambda n: T.zeros((n, a.dim), dtype=_BF)
                ly = _FakeMegaLayer()
                ly.attn, ly.forward_with_attn = _NS(forward_paged=id1), id1
                emb = _NS(device=_CPU, is_cuda=True, dtype=_BF) if fused else z(16)
                m = _NS(args=a, use_fused=fused, layers=[ly], embed=emb)
                m.embed_streams_forward = lambda i: z(int(i.numel()))
                hh = lambda h, return_pre_hc=False: (h, h) if return_pre_hc else h
                m.head_hidden_forward = hh
                pc_ = dep.planned_moe_rank_counts
                m.begin_dp_ep_step = lambda *x, **k: seen.append(pc_())
                m.end_dp_ep_step = lambda: ends.append(True)
                at, ret = _NS(is_s_padded=False), lambda v: {"return_value": v}
                if fused:
                    mm = lambda *x, **k: mock.MagicMock()
                    mf = lambda *x, **k: _NS(positions_i32=pos)
                    ops = (None, id1, mm, mf, lambda x: x.bfloat16(), nop, nop)
                    ps = {"_get_fused_decode_ops": ret(ops)}
                else:
                    ps = {"ErniePagedPools": ret(_NS()), "embed_streams": ret(z(2))}
                    ps["primary_attention_inputs"] = ret(at)
                    ps["block_tables_for"] = ret({})
                    ps["head_hidden"] = {"side_effect": lambda _m, h: h}
                    ps["_parse_decode_batch"] = ret(([(0, 1, 4), (1, 1, 5)], pos))
                with contextlib.ExitStack() as st:
                    for name, kw in ps.items():
                        st.enter_context(mock.patch(f"{mod}.{name}", **kw))
                    forward_decode(m, _NS(), ids, at, moe_plan=(16, True, (16, 2)))
                assert (seen, len(ends)) == ([(16, 2)], 1)


if __name__ == "__main__":
    unittest.main()
