"""Hy4-flash DFLY draft module CPU oracle tests."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import rtp_llm.models_py.modules.hy4flash.dfly as df
import rtp_llm.test.community.hy4flash.hy4flash_test_helpers as th
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.utils.model_weight import W

torch.manual_seed(3)


def _cl(a, b, tol=1e-5):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _rms(x, g, eps):
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * g.float()
    return r.to(x.dtype)


def _nz(t):
    return set(t.nonzero().flatten().tolist())


def _attn_ref(a, lw, lid, hid, pos, lh, rh, hist):
    h, np_, rd = a.heads_for(lid), a.qk_nope, a.qk_rope
    v, kvl, b, s, eps = a.v_head, a.kv_lora_rank, hid.shape[0], hid.shape[1], a.norm_eps
    qn = _rms(F.linear(hid, lw[Hy4W.hy4_q_a_w]), lw[W.mla_q_a_ln_gamma], eps)
    q = F.linear(qn, lw[Hy4W.hy4_q_b_w]).view(b, s, h, np_ + rd)
    gt = F.linear(hid, lw[Hy4W.hy4_gate_w]).view(b, s, h, v)
    lat, kr = F.linear(hid, lw[Hy4W.hy4_kv_a_w]).split([kvl, rd], -1)
    lat = _rms(lat, lw[W.mla_kv_a_ln_gamma], eps)
    c, sn = Hy4Rope(a).cos_sin(pos, "indexed_attention")
    qr, krt = apply_hy4_rope(q[..., np_:], kr.unsqueeze(2), c, sn)
    lf, rf = torch.cat((lh, lat), 1), torch.cat((rh, krt.squeeze(2)), 1)
    kl = lf.shape[1]
    kn = torch.einsum("bkl,hol->bhko", lf, lw[Hy4W.hy4_kv_kc].view(h, np_, kvl))
    vl = torch.einsum("bkl,hvl->bhkv", lf, lw[Hy4W.hy4_kv_vc].view(h, v, kvl))
    key = torch.cat([kn, rf.unsqueeze(1).expand(b, h, kl, rd)], -1)
    qf = torch.cat([q[..., :np_], qr], -1).transpose(1, 2)
    sc = (qf.float() @ key.float().transpose(-1, -2)) * ((np_ + rd) ** -0.5)
    bs, wn, rw = kl - s, int(a.context_local_window), torch.arange(kl)
    vis = torch.zeros(b, s, kl, dtype=torch.bool)
    vis[:, :, bs:] = rw[None, None, bs:] <= (bs + torch.arange(s).view(1, s, 1))
    vis |= ((rw >= bs - wn) & (rw < bs))[None, None, :]
    if hist is None:
        vis |= (rw < bs - wn)[None, None, :]
    else:
        ix = hist.long()
        ok = (ix >= 0) & (ix < bs - wn)
        for bi in range(b):
            vis[bi][:, ix[bi][ok[bi]]] = True
    sc = sc.masked_fill(~vis[:, None, :, :], float("-inf"))
    sk = lw[Hy4W.hy4_attn_sink].float().view(1, h, 1, 1).expand(b, h, s, 1)
    cb = torch.cat([sc, sk], -1)
    pr = torch.softmax(cb - cb.max(-1, keepdim=True).values, -1)[..., :-1]
    at = (pr @ vl.float()) * torch.sigmoid(gt).transpose(1, 2)
    oo = F.linear(at.transpose(1, 2).reshape(b, s, h * v), lw[Hy4W.hy4_o_w])
    return _rms(oo, lw[Hy4W.hy4_post_proj_norm], eps)


def _hist(a, b, kl, lid):
    pos = torch.arange(kl).view(1, kl).expand(b, kl)
    c, sn = Hy4Rope(a).cos_sin(pos, "indexed_attention")
    kr = th._r(b, kl, 1, a.qk_rope)
    lat, rp = th._r(b, kl, a.kv_lora_rank), apply_hy4_rope(kr, kr, c, sn)[0][:, :, 0]
    cache = th.OracleKVCache()
    cache.latent[lid], cache.rope[lid] = lat.clone(), rp.clone()
    return lat, rp, cache


def _fcfg(**ov):
    ls = [25, 29, 33, 37, 41]
    c = th.make_fake_dfly_model_config(th.make_dfly_args())
    t = dict(num_hidden_layers=42, hidden_size=3072, vocab_size=120832)
    t.update(num_attention_heads=32, q_lora_rank=1024, kv_lora_rank=512)
    t.update(qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256)
    t.update(sliding_window=512, mrope_section=[12, 10, 10], dfly_mtp_fusion="slot0")
    t.update(routed_expert_hidden_size=1536, moe_intermediate_size=1536)
    t.update(dfly_num_hidden_layers=5, dfly_target_kv_layers=ls)
    t.update(dfly_target_index_layer=ls, dfly_target_index_topk=2048)
    t.update(dfly_mask_token_id=120009, dfly_enable_hidden_correction=True)
    t.update(dfly_context_local_window=None, **ov)
    for k in [k for k, v in ov.items() if v is ...]:
        del t[k]
    c.hy4_config, c.num_layers, c.hidden_size, c.vocab_size = t, 42, 3072, 120832
    ak = "head_num q_lora_rank kv_lora_rank nope_head_dim rope_head_dim v_head_dim"
    ad = dict(zip(ak.split(), (32, 1024, 512, 192, 64, 256)))
    c.attn_config, c.mm_model_config = SimpleNamespace(**ad), SimpleNamespace(
        mm_sep_tokens=[]
    )
    return c


class DflyArgsAndModulesOracleTest(unittest.TestCase):
    def test_args_config_and_fail_loud(self):
        a, eq = th.make_dfly_args(), self.assertEqual
        eq((a.q_b_key(0), a.gate_key(0)), (Hy4W.hy4_q_b_w, Hy4W.hy4_gate_w))
        eq((a.o_key(0), a.query_width), (Hy4W.hy4_o_w, a.num_speculative_tokens + 1))
        eq(a.layer_types, ["indexed_attention"] * a.n_layers)
        eq((a.mlp_layer_types, a.heads_for(0)), (["dense"] * a.n_layers, a.heads))
        lt = {"layer_types": ["sliding_attention", "indexed_attention"]}
        for rx, kw in (
            ("HY4_DFLY_LAYER_TYPES", lt),
            ("HY4_DFLY_MLP_TYPES", {"mlp_layer_types": ["sparse", "dense"]}),
            ("HY4_DFLY_TARGET_LAYERS", {"target_kv_layers": [5]}),
            ("HY4_DFLY_FUSION_MODE", {"mtp_fusion_mode": "slot1"}),
            ("HY4_DFLY_CONFIG", {"num_speculative_tokens": 0}),
        ):
            with self.assertRaisesRegex(ValueError, rx):
                th.make_dfly_args(**kw)

        a2 = df.Hy4DflyArgs.from_model_config(_fcfg(), num_speculative_tokens=5)
        eq((a2.n_layers, a2.query_width, a2.target_index_topk), (5, 6, 2048))
        eq((a2.mask_token_id, a2.context_local_window, a2.heads), (120009, 0, 32))
        eq((a2.enable_hidden_correction, a2.dim), (True, 3072))
        ls = [25, 29, 33, 37, 41]
        eq((a2.q_b_key(0), a2.target_kv_layers), (Hy4W.hy4_q_b_w, ls))
        eq(a2.target_index_layers, ls)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_CONFIG"):
            df.Hy4DflyArgs.from_model_config(_fcfg(dfly_mask_token_id=...))
        c_oor = _fcfg(dfly_target_kv_layers=[25, 29, 33, 37, 42])
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_TARGET_LAYERS"):
            df.Hy4DflyArgs.from_model_config(c_oor)

    def test_fusion_mlp_reuse_mask_attention_layer_and_draft_oracle(self):
        a, eq = th.make_dfly_args(), self.assertEqual
        gw, lw = th.make_dfly_global_weights(a), th.make_dfly_layer_weights(a, 0)
        anc, tgt = th._r(4, a.dim), th._r(4, a.dim)
        ra = _rms(anc, gw[df.DflyW.FUSION_ENORM], a.norm_eps)
        rh = _rms(tgt, gw[df.DflyW.FUSION_HNORM], a.norm_eps)
        ref_f = F.linear(torch.cat((ra, rh), -1), gw[df.DflyW.FUSION_EH_PROJ])
        _cl(df.Hy4DflyFusion(a, gw).project(anc, tgt), ref_f, 0)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_SHAPE"):
            df.Hy4DflyFusion(a, {**gw, df.DflyW.FUSION_EH_PROJ: th._r(a.dim, a.dim)})

        mlp, x = df.Hy4DflyDenseMlp(a, lw), th._r(3, 5, a.dim)
        ma = F.silu(F.linear(x, lw[Hy4W.hy4_dense_w1])) * F.linear(
            x, lw[Hy4W.hy4_dense_w3]
        )
        _cl(mlp(x), F.linear(ma, lw[Hy4W.hy4_dense_w2]), 0)
        eq(mlp.inter, a.dense_inter_dim)
        bad_m = {**lw, Hy4W.hy4_dense_w2: th._r(a.dim, 2 * a.dense_inter_dim)}
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_SHAPE"):
            df.Hy4DflyDenseMlp(a, bad_m)

        att, cpu = df.Hy4DflyAttention(a, lw, 0, Hy4Rope(a)), torch.device("cpu")
        ht = torch.tensor([[0, 5, 9, -1], [1, 2, 8, 3]])
        vis = ~att._reuse_mask(2, 3, 10, ht, cpu)[:, 0]
        for bi, base in enumerate(({0, 5}, {1, 2, 3})):
            for si in range(3):
                eq(_nz(vis[bi, si]), base | set(range(7, 8 + si)))
        eq(_nz((~att._reuse_mask(1, 3, 10, None, cpu)[0, 0])[2]), set(range(10)))
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
            att._reuse_mask(2, 3, 10, torch.zeros(3, 4, dtype=torch.long), cpu)

        aw = th.make_dfly_args(context_local_window=2)
        atw = df.Hy4DflyAttention(aw, th.make_dfly_layer_weights(aw, 0), 0, Hy4Rope(aw))
        vw = ~atw._reuse_mask(1, 3, 10, torch.tensor([[3, 4, 5, 6, 9]]), cpu)[0, 0]
        eq((atw.dfly_window, _nz(vw[0])), (2, {3, 4, 5, 6, 7}))

        h0 = torch.tensor([[0, 3, 5, -1], [1, 2, 4, 5]])
        for lid, b, kl, s, hst in ((0, 2, 6, 3, h0), (1, 1, 5, 2, None)):
            lwi = th.make_dfly_layer_weights(a, lid)
            lh, rh, c = _hist(a, b, kl, lid)
            hd = th._r(b, s, a.dim)
            ps = torch.arange(kl, kl + s).view(1, s).expand(b, s)
            got = df.Hy4DflyAttention(a, lwi, lid, Hy4Rope(a))(hd, ps, c, hst)
            _cl(got, _attn_ref(a, lwi, lid, hd, ps, lh, rh, hst))
            eq(c.kv_len(lid), kl + s)
        lw_no = {k: v for k, v in lw.items() if k != Hy4W.hy4_o_w}
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_MISSING"):
            df.Hy4DflyAttention(a, lw_no, 0, Hy4Rope(a))

        a1 = th.make_dfly_args(n_layers=1, num_speculative_tokens=2)
        gw1, lw1 = th.make_dfly_global_weights(a1), th.make_dfly_layer_weights(a1, 0)
        d1 = df.Hy4DflyDraft(a1, gw1, [lw1])
        l1 = df.Hy4DflyLayer(a1, lw1, 0, Hy4Rope(a1))
        ids = torch.full((1, a1.query_width), a1.mask_token_id, dtype=torch.long)
        ids[:, 0] = 3
        ps = torch.arange(5, 5 + a1.query_width).view(1, -1)
        lh1, rh1, c1 = _hist(a1, 1, 5, 0)
        c2 = th.OracleKVCache()
        c2.latent[0], c2.rope[0] = lh1.clone(), rh1.clone()
        hi, emb = torch.tensor([[0, 2, 4]]), d1.embed_input_ids(ids)
        dl = d1.fusion.project(emb[:, 0, :], th._r(1, a1.dim))
        oq = d1.forward_query(emb, ps, c1, [hi], slot0_fused_delta=dl)
        re = gw1[W.embedding][ids].clone()
        re[:, 0, :] = re[:, 0, :] + gw1[df.DflyW.FUSION_GATE] * dl
        hi_n = _rms(re, lw1[W.pre_ln_gamma], a1.norm_eps)
        h1 = re + _attn_ref(a1, lw1, 0, hi_n, ps, lh1, rh1, hi)
        n1 = _rms(h1, lw1[W.post_ln_gamma], a1.norm_eps)
        g1, u1 = F.linear(n1, lw1[Hy4W.hy4_dense_w1]), F.linear(
            n1, lw1[Hy4W.hy4_dense_w3]
        )
        rl = h1 + F.linear(F.silu(g1) * u1, lw1[Hy4W.hy4_dense_w2])
        _cl(l1(re, ps, c2, hi), rl)
        _cl(oq, _rms(rl, gw1[W.final_ln_gamma], a1.norm_eps))

        lws = [th.make_dfly_layer_weights(a, i) for i in range(a.n_layers)]
        gwm = {k: v for k, v in gw.items() if k != df.DflyW.FUSION_GATE}
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_LAYERS"):
            df.Hy4DflyDraft(a, gw, lws[:1])
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_WEIGHT_MISSING"):
            df.Hy4DflyDraft(a, gwm, lws)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_ARGS"):
            df.Hy4DflyDraft(th._mini_args(), gw, lws)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
            p2, x2 = torch.arange(2).view(1, 2), th._r(1, 2, a.dim)
            df.Hy4DflyDraft(a, gw, lws).forward_query(x2, p2, None, [None])


if __name__ == "__main__":
    unittest.main()
