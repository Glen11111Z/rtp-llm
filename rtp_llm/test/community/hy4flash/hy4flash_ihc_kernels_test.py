"""Hy4-flash iHC kernel tests: epilogues, PDL/stream-split fusion, single-CTA CUDA."""

import contextlib
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import rtp_llm.models_py.modules.hy4flash._utils as hy4_utils
from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash import hc_pre_kernel as hcp
from rtp_llm.models_py.modules.hy4flash import ihc_epilogue_kernels as iep
from rtp_llm.models_py.modules.hy4flash import norm_kernels as nk
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection, Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as th
from rtp_llm.utils.model_weight import W

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = importlib.util.find_spec("triton") is not None
_SKIP = unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
_BF, _F32, _I32, _U8 = torch.bfloat16, torch.float32, torch.int32, torch.uint8
_KW = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)
_HKW = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5)


def _bf(*sh, s=0.4, dev="cuda"):
    return (torch.randn(*sh, device=dev) * s).to(_BF)


def _eq(tc, *pairs):
    for a, b in pairs:
        tc.assertTrue(torch.equal(a, b))


def _close(a, b, tol=2e-2):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _e_mix(st, fn, eps=1e-5):
    fl = (st.flatten(2) if st.dim() == 4 else st.flatten(1)).float()
    return F.linear(fl, fn) * torch.rsqrt(fl.square().mean(-1, keepdim=True) + eps)


def _e_pp(st, fn, sc, bs, eps=1e-5, he=1e-6, mag=2.0):
    pb, ob = bs.split(4, dim=-1)
    ps, os_ = sc.reshape(2).unbind(0)
    pl, ol = _e_mix(st, fn, eps).split(4, dim=-1)
    return torch.sigmoid(pl * ps + pb) + he, mag * torch.sigmoid(ol * os_ + ob) + he


def _e_comb(post, sub, res):
    r = post.float()[..., None] * sub.float().unsqueeze(-2) + res.float()
    return r.to(res.dtype)


def _e_rms(x, gam, eps=1e-5):
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * gam.float()
    return r.to(_BF)


def _chk_ue8m0(tc, q_g, qs_g, h_ref, c):
    t = h_ref.shape[0]
    rf = h_ref.float().view(t, c // 128, 128)
    bits = (rf.abs().amax(dim=-1).clamp(min=1e-4) / 448.0).view(_I32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(_I32)
    sf = (exp << 23).view(_F32)
    qr = torch.clamp(rf / sf[..., None], -448.0, 448.0).to(torch.float8_e4m3fn)
    e4 = (exp & 0xFF).view(t, c // 512, 4)
    qsr = e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
    _eq(tc, (q_g.view(_U8), qr.view(t, c).view(_U8)), (qs_g, qsr))


def _ihc_w(c, dev="cuda"):
    g1, g2 = (_bf(c, s=0.1, dev=dev) + 1.0).to(_BF), (_bf(c, s=0.1, dev=dev) + 1.0).to(
        _BF
    )
    fn = torch.randn(8, 4 * c, device=dev) * 0.02
    sc, bs = torch.tensor([0.5, 0.5], device=dev), torch.randn(8, device=dev) * 0.1
    fh = torch.randn(4, 4 * c, device=dev) * 0.02
    sh, bh = torch.tensor([0.5], device=dev), torch.randn(4, device=dev) * 0.1
    return fn, sc, bs, fh, sh, bh, g1, g2


def _comb(pp, sub, st, fn, sc, bs, gam, *, fp8=False, pw=None):
    kw = dict(post_norm_w=pw, post_norm_eps=1e-5) if pw is not None else {}
    return hcp.ihc_combine_pre_mix_rmsnorm(
        pp, sub, st, fn, sc, bs, gam, return_fp8_ue8m0=fp8, **kw, **_KW
    )


def _head(pp, sub, st, fh, sh, bh, gam, *, pw=None):
    kw = dict(post_norm_w=pw, post_norm_eps=1e-5) if pw is not None else {}
    return hcp.ihc_combine_head_rmsnorm(pp, sub, st, fh, sh, bh, gam, **kw, **_HKW)


def _to_cuda(obj):
    if torch.is_tensor(obj):
        return obj.cuda()
    if type(obj) is list:
        return [_to_cuda(v) for v in obj]
    return {k: _to_cuda(v) for k, v in obj.items()} if type(obj) is dict else obj


def _mk_tr(dim, dev, *, with_eng=False, fp8_gate=False, seed=91):
    torch.manual_seed(seed)
    sm = dim == 128
    ak = dict(dim=dim, n_layers=3, hc_mult=4, heads=4, swa_heads=4, qk_nope=16)
    ak.update(qk_rope=16, q_lora_rank=32 if sm else 64, kv_lora_rank=32 if sm else 64)
    ak.update(v_head=16 if sm else 64, dense_inter_dim=64 if sm else 256)
    ak.update(sliding_window=16, mrope_section=[4, 2, 2], engram_pad_id=2)
    ak.update(engram_max_ngram=3, engram_n_head_per_ngram=2, engram_n_embed_per_ngram=8)
    ak.update(engram_fp8_embedding=False, layer_types=["sliding_attention"] * 3)
    ak.update(mlp_layer_types=["dense"] * 3, engram_layer_ids=[1] if with_eng else [])
    args = th.make_kernel_args(engram_head_vocab_sizes={2: [[3, 5], [7, 11]]}, **ak)
    mw = th.make_bf16_model_weights(args, device=dev)
    nks = (
        Hy4W.hy4_post_proj_norm,
        W.pre_ln_gamma,
        W.post_ln_gamma,
        Hy4W.hy4_post_fc2_norm,
    )
    for lid, lw in enumerate(mw.weights):
        for k in nks:
            lw[k] = (_bf(dim, s=0.1, dev=dev) + 1.0).to(_BF)
        if fp8_gate:
            on = args.heads_for(lid) * args.v_head
            w_g = (torch.randn(on, dim, device=dev) * 0.05).to(torch.float8_e4m3fn)
            lw[args.gate_key(lid)] = w_g
            lw[Hy4W.hy4_gate_s] = torch.full((on // 128, dim // 128), 0.02, device=dev)
    eng = None
    if with_eng:
        ew = {}
        for k, v in th.make_engram_weights(args, "cpu", seed=seed).items():
            ew[k] = (
                [t.to(dev, dtype=_BF) for t in v]
                if type(v) is list
                else v.to(dev, dtype=_BF)
            )
        eng = (
            ew,
            _bf(26, 4, s=0.2, dev=dev),
            torch.arange(args.vocab_size, device=dev, dtype=_I32),
        )
    return args, mw.global_weights, mw.weights, eng


class IhcScaleGatesContractsAndDispatchTest(unittest.TestCase):
    def test_scale_squeeze_dispatch_gate_misses_and_fail_loud(self):
        args = Hy4Args(dim=64, hc_mult=4)
        torch.manual_seed(0)
        lw = {
            Hy4W.hy4_hc_attn_fn: torch.randn(8, 256) * 0.02,
            Hy4W.hy4_hc_attn_base: torch.randn(8) * 0.5,
        }
        lw[Hy4W.hy4_hc_attn_scale] = torch.randn(2, 1) * 0.5
        gw = {
            Hy4W.hy4_hc_head_fn: torch.randn(4, 256) * 0.02,
            Hy4W.hy4_hc_head_base: torch.randn(4) * 0.5,
        }
        gw[Hy4W.hy4_hc_head_scale] = torch.randn(1, 1) * 0.5
        hc, head = Hy4HyperConnection(args, lw, "attn"), Hy4HyperHead(args, gw)
        self.assertEqual((tuple(hc.scale.shape), tuple(head.scale.shape)), ((2,), (1,)))

        pc, sc, rc = (
            torch.rand(5, 4),
            _bf(5, 64, s=0.5, dev="cpu"),
            _bf(5, 4, 64, s=0.5, dev="cpu"),
        )
        ref, sent = _e_comb(pc, sc, rc), rc.clone()
        with patch.object(iep, "ihc_post_merge", return_value=sent):
            self.assertIs(Hy4HyperConnection.combine(pc, sc, rc), sent)
        with patch.object(iep, "ihc_post_merge", return_value=None):
            _eq(self, (Hy4HyperConnection.combine(pc, sc, rc), ref))

        a0, g0 = _bf(2, 4, 3, 16, s=0.5, dev="cpu"), _bf(2, 3, 4, 16, s=3.0, dev="cpu")
        fn, sc_, bs, fh, sh_, bh, gam, _ = _ihc_w(128, dev="cpu")
        stc, sub = _bf(4, 4, 128, s=0.5, dev="cpu"), _bf(4, 128, s=0.5, dev="cpu")
        po, dl = torch.rand(4, 4), _bf(4, 4, 128, s=0.25, dev="cpu")
        with torch.enable_grad():
            for res in (
                iep.ihc_post_merge(pc, sc, rc),
                iep.sigmoid_gate_mul(a0, g0),
                _comb(po, sub, stc, fn, sc_, bs, gam),
                hcp.ihc_pre_mix_rmsnorm(stc, fn, sc_, bs, gam, **_KW),
                hcp.ihc_add_pre_mix_rmsnorm(stc, dl, fn, sc_, bs, gam, **_KW),
                hcp.ihc_expand_streams(sub, hc_mult=4),
                hcp.ihc_expand_pre_mix_rmsnorm(sub, fn, sc_, bs, gam, **_KW),
                hcp.ihc_head_rmsnorm(stc, fh, sh_, bh, gam, **_HKW),
            ):
                self.assertIsNone(res)

        p1 = patch.object(hy4_utils, "_can_use_ihc", lambda *a: True)
        p2 = patch.object(iep, "_can_use_ihc", lambda *a: True, create=True)
        p3 = patch.object(iep, "_can_use_gate_mul", lambda *a: True)
        with p1, p2, p3:
            with patch.object(iep, "_HAS_TRITON", False):
                with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_TRITON"):
                    iep.ihc_post_merge(pc, sc, rc)
                with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_GATE_TRITON"):
                    iep.sigmoid_gate_mul(a0, g0)
            for attr, tag, fn_c in (
                (
                    "_launch_ihc_post",
                    "HY4_IHC_EPI_POST_LAUNCH",
                    lambda: iep.ihc_post_merge(pc, sc, rc),
                ),
                (
                    "_launch_sigmoid_gate_mul",
                    "HY4_IHC_EPI_GATE_LAUNCH",
                    lambda: iep.sigmoid_gate_mul(a0, g0),
                ),
            ):
                with patch.object(iep, attr, side_effect=ValueError("jit boom")):
                    with self.assertRaises(RuntimeError) as ctx:
                        fn_c()
                    self.assertIsInstance(ctx.exception.__cause__, ValueError)
                    self.assertIn(tag, str(ctx.exception))
            nc_s = _bf(5, 128, s=0.5, dev="cpu")[:, :64]
            bad_cs = [
                ("HY4_IHC_EPI_POST_DTYPE", (pc, sc.float(), rc)),
                ("HY4_IHC_EPI_POST_CONTIG", (pc, nc_s, rc)),
                ("HY4_IHC_EPI_POST_MIX_DTYPE", (pc.to(_BF), sc, rc)),
                ("HY4_IHC_EPI_POST_MIX_CONTIG", (torch.rand(5, 8)[:, :4], sc, rc)),
                ("HY4_IHC_EPI_POST_LEAD", (pc, _bf(6, 64, s=0.5, dev="cpu"), rc)),
                ("HY4_IHC_EPI_POST_MIX_SHAPE", (torch.rand(5, 3), sc, rc)),
            ]
            if _CUDA:
                bad_cs.append(("HY4_IHC_EPI_POST_DEVICE", (pc, sc, rc.cuda())))
            for tag, bad in bad_cs:
                with self.subTest(tag=tag), self.assertRaisesRegex(RuntimeError, tag):
                    iep.ihc_post_merge(*bad)


@_SKIP
class IhcEpilogueAndPdlFusionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_epilogues_cg_and_attention_e2e(self):
        for sh, atol in (
            ((7, 4, 64), 0),
            ((4, 1, 4, 3072), 4e-6),
            ((1, 33, 4, 3072), 4e-6),
        ):
            p = torch.rand(*sh[:-2], sh[-2], device="cuda")
            s, r = _bf(*sh[:-2], sh[-1], s=0.5), _bf(*sh, s=0.5)
            ref, got = _e_comb(p, s, r.clone()), iep.ihc_post_merge(p, s, r)
            self.assertIs(got, r)
            torch.testing.assert_close(got, ref, rtol=0, atol=atol)

        p, s = torch.rand(2, 13, 4, device="cuda"), _bf(2, 13, 64, s=0.5)
        r = _bf(2, 13, 4, 64, s=0.5)
        gr, mg = th.capture_cuda_graph(lambda: iep.ihc_post_merge(p, s, r, hc_mult=4))
        p.copy_(torch.rand_like(p))
        s.copy_(_bf(*s.shape, s=0.5))
        r.copy_(_bf(*r.shape, s=0.5))
        r_pre = r.clone()
        gr.replay()
        torch.cuda.synchronize()
        self.assertIs(mg, r)
        _eq(self, (mg, _e_comb(p, s, r_pre)))

        def _eg(a, g):
            b, h, s_, v = a.shape
            return (
                (a * torch.sigmoid(g).transpose(1, 2))
                .transpose(1, 2)
                .reshape(b, s_, h * v)
            )

        for b, h, s_, v in ((4, 32, 1, 256), (4, 64, 512, 256)):
            a, g = _bf(b, h, s_, v, s=0.5), _bf(b, s_, h, v, s=3.0)
            ref, got = _eg(a, g), iep.sigmoid_gate_mul(a, g)
            _close(got, ref, tol=1e-2)
            th.assert_bf16_ulp_bounded(self, got, ref)
        ag, gg = _bf(2, 8, 13, 64, s=0.5), _bf(2, 13, 8, 64, s=3.0)
        gr_g, og = th.capture_cuda_graph(lambda: iep.sigmoid_gate_mul(ag, gg))
        ag.copy_(_bf(*ag.shape, s=0.5))
        gg.copy_(_bf(*gg.shape, s=3.0))
        gr_g.replay()
        torch.cuda.synchronize()
        th.assert_bf16_ulp_bounded(self, og, _eg(ag, gg))

        ka = th.make_kernel_args()
        mod = Hy4GatedMla(ka, th.make_attn_weights(ka, device="cuda"), 0, Hy4Rope(ka))
        hi, pi = th._hidden(ka, 2, 5, "cuda"), th._pos_ids(2, 5, "cuda")
        with patch.object(iep, "sigmoid_gate_mul", return_value=None):
            off = mod(hi, pi)
        with patch.object(
            iep, "_launch_sigmoid_gate_mul", wraps=iep._launch_sigmoid_gate_mul
        ) as sg:
            on = mod(hi, pi)
        self.assertEqual(sg.call_count, 1)
        _close(on, off, tol=1e-2)

    @torch.inference_mode()
    def test_pdl_regimes_post_norm_flash_gate_cg_and_sm100_cta(self):
        torch.manual_seed(42)
        dev = torch.device("cuda")
        for c, t in ((3072, 6), (3072, 2560), (6144, 1024)):
            fn, sc, bs, fh, sh, bh, gam, _ = _ihc_w(c)
            fp8 = c == 3072
            st, sub, x = _bf(t, 4, c), _bf(t, c), _bf(t, c)
            dl, pp = _bf(t, 4, c, s=0.25), torch.rand(t, 4, device=dev) + 0.1
            wm, wh = (
                hcp._launch_prefill_gemm_mix_rmsnorm,
                hcp._launch_prefill_gemm_head_rmsnorm,
            )
            p_m = patch.object(hcp, "_launch_prefill_gemm_mix_rmsnorm", wraps=wm)
            p_h = patch.object(hcp, "_launch_prefill_gemm_head_rmsnorm", wraps=wh)
            with p_m as sm, p_h as shd:
                m_ref = _e_comb(pp, sub, st)
                ex_ref = x.unsqueeze(1).expand(t, 4, c).contiguous()
                r_a = (st.float() + dl.float()).to(_BF)
                fkw = dict(return_fp8_ue8m0=fp8, **_KW)
                ops = (
                    (1, m_ref, _comb(pp, sub, st.clone(), fn, sc, bs, gam, fp8=fp8)),
                    (0, st, hcp.ihc_pre_mix_rmsnorm(st, fn, sc, bs, gam, **fkw)),
                    (
                        1,
                        r_a,
                        hcp.ihc_add_pre_mix_rmsnorm(
                            st.clone(), dl, fn, sc, bs, gam, **fkw
                        ),
                    ),
                    (
                        1,
                        ex_ref,
                        hcp.ihc_expand_pre_mix_rmsnorm(x, fn, sc, bs, gam, **fkw),
                    ),
                )
                for has_s, ref_s, res in ops:
                    pr, po = _e_pp(ref_s, fn, sc, bs)
                    if has_s:
                        _eq(self, (res[0], ref_s))
                    p_g, h_g = (res[1], res[2]) if has_s else (res[0], res[1])
                    self.assertLess(th.max_abs_diff(p_g, po), 1e-4)
                    hr_e = _e_rms((pr[..., None] * ref_s.float()).sum(-2).to(_BF), gam)
                    _close(h_g, hr_e)
                    if fp8:
                        _chk_ue8m0(self, res[-1][0], res[-1][1], h_g, c)
                _eq(self, (hcp.ihc_expand_streams(x, hc_mult=4), ex_ref))
                for src, gh in (
                    (st, hcp.ihc_head_rmsnorm(st, fh, sh, bh, gam, **_HKW)),
                    (m_ref, _head(pp, sub, st.clone(), fh, sh, bh, gam)),
                ):
                    hp = torch.sigmoid(_e_mix(src, fh) * sh.float() + bh) + 1e-6
                    _close(
                        gh, _e_rms((hp[..., None] * src.float()).sum(1).to(_BF), gam)
                    )
                if c == 3072 and t == 2560:
                    self.assertEqual((sm.call_count, shd.call_count), (4, 2))

        fn, sc, bs, fh, sh, bh, gam_bf, pw_bf = _ihc_w(3072)
        emb = _bf(1024, 3072, s=0.1)
        ids = torch.randint(0, 1024, (4, 6), device=dev, dtype=_I32)
        _eq(self, (hcp.ihc_embed_lookup(emb, ids), emb[ids]))
        gi = _bf(96, 768, s=0.2)
        ref_tp = gi.reshape(4, 24, 768).transpose(0, 1).reshape(24, 3072)
        _eq(self, (hcp.ihc_tp_gather_transpose(gi, 4, 24, 768), ref_tp))

        st, raw = _bf(48, 4, 3072), _bf(48, 3072)
        pp, gf, pf = torch.rand(48, 4, device=dev) + 0.1, gam_bf.float(), pw_bf.float()
        nrm = nk.rmsnorm_fused(raw, pf, 1e-5)
        sr, _, hr, _ = _comb(pp, nrm, st.clone(), fn, sc, bs, gf, fp8=True)
        sg, _, hg, (qg, qsg) = _comb(
            pp, raw, st.clone(), fn, sc, bs, gf, fp8=True, pw=pf
        )
        _close(sg, sr)
        _close(hg, hr)
        _chk_ue8m0(self, qg, qsg, hg, 3072)
        h_r = _head(pp, nrm, st.clone(), fh, sh, bh, gf)
        _close(_head(pp, raw, st.clone(), fh, sh, bh, gf, pw=pf), h_r)

        a2k, g2k = _bf(64, 2048, 256, s=0.5), _bf(1, 2048, 64, 256, s=2.0)
        ref2k = (a2k.permute(1, 0, 2)[None] * torch.sigmoid(g2k)).reshape(
            1, 2048, 16384
        )
        _eq(self, (iep.sigmoid_gate_mul_flash(a2k, g2k, 1, 2048), ref2k))
        for h, b, s_, al in ((32, 16, 6, True), (64, 1, 6, False)):
            t = b * s_
            at, gt = _bf(h, t, 256, s=1.0), _bf(b, s_, h, 256, s=1.0)
            q, so = iep.sigmoid_gate_mul_flash_fp8_ue8m0(
                at, gt, b, s_, allow_large_t=al
            )
            sig = torch.sigmoid(gt.reshape(t, h, 256).float()).to(_BF)
            ref_bf = (
                (at.permute(1, 0, 2).float() * sig.float()).to(_BF).reshape(t, h * 256)
            )
            _chk_ue8m0(self, q, so, ref_bf, h * 256)
            if t > 64:
                self.assertIsNone(iep.sigmoid_gate_mul_flash_fp8_ue8m0(at, gt, b, s_))

        sw = [torch.empty_like(st) for _ in range(2)]
        at_g, gt_g = _bf(64, 48, 256, s=1.5), _bf(8, 6, 64, 256, s=1.5)

        def _step(fresh=False):
            a1, a2 = (st.clone(), st.clone()) if fresh else sw
            if not fresh:
                a1.copy_(st)
                a2.copy_(st)
            c1 = _comb(pp, raw, a1, fn, sc, bs, gam_bf, fp8=True, pw=pw_bf)
            ho = _head(pp, raw, a2, fh, sh, bh, gam_bf, pw=pw_bf)
            gq, gs = iep.sigmoid_gate_mul_flash_fp8_ue8m0(at_g, gt_g, 8, 6)
            return (*c1[:3], c1[3][0].view(_U8), c1[3][1], ho, gq.view(_U8), gs)

        gr, caps = th.capture_cuda_graph(_step, warmup_fn=_step)
        for buf in (st, raw, at_g, gt_g):
            buf.copy_(_bf(*buf.shape, s=0.4))
        pp.copy_(torch.rand_like(pp) + 0.1)
        gr.replay()
        torch.cuda.synchronize()
        _eq(self, *zip(caps, _step(fresh=True)))

        if torch.cuda.get_device_capability(0)[0] >= 10:
            self.assertTrue(hcp._supports_hy4_ihc_cuda(dev))
            ro = hcp._get_ihc_cuda_ops()
            rs2 = hcp._hy4_ihc_norm_combine_stage1_split2_3072_kernel
            for t, ec, es2 in ((96, 2, 0), (192, 0, 2)):
                cc, s2c = [0], [0]

                class _GSpy:
                    def __getitem__(self, g):
                        s2c[0] += 1
                        return rs2[g]

                def _op_w(*a, **kw):
                    cc[0] += 1
                    return ro.hy4_ihc_combine_pre_mix_rmsnorm(*a, **kw)

                st2, r2 = _bf(t, 4, 3072), _bf(t, 3072)
                p2 = torch.rand(t, 4, device=dev) + 0.1
                ops_s = SimpleNamespace(hy4_ihc_combine_pre_mix_rmsnorm=_op_w)
                po = patch.object(hcp, "_get_ihc_cuda_ops", return_value=ops_s)
                kn = "_hy4_ihc_norm_combine_stage1_split2_3072_kernel"
                with po, patch.object(hcp, kn, _GSpy()):
                    _comb(p2, r2, st2.clone(), fn, sc, bs, gam_bf, fp8=True, pw=pw_bf)
                    _head(p2, r2, st2.clone(), fh, sh, bh, gam_bf, pw=pw_bf)
                self.assertEqual((cc[0], s2c[0]), (ec, es2))

    @torch.inference_mode()
    def test_transformer_pdl_engram_pre_gate_fp8_and_post_norm_fusion(self):
        a1, gw1, lws1, (ew1, t1, l1) = _mk_tr(128, "cpu", with_eng=True, seed=91)
        eg_c = Hy4EngramLayer(a1, 1, ew1, t1.clone(), l1)
        eg_g = Hy4EngramLayer(a1, 1, _to_cuda(ew1), t1.cuda(), l1.cuda())
        tr_c = Hy4Transformer(a1, gw1, lws1, engram_layers={1: eg_c})
        tr_g = Hy4Transformer(
            a1, _to_cuda(gw1), _to_cuda(lws1), engram_layers={1: eg_g}
        )
        ids = torch.randint(0, a1.vocab_size, (2, 6))
        pos = torch.arange(6).view(1, 1, 6).expand(3, 2, 6)
        ng = torch.randint(0, a1.vocab_size, (2, 6, 3))
        mk = torch.ones(2, 6, dtype=torch.bool)
        pns = (
            "expand_pre_mix_rmsnorm add_pre_mix_rmsnorm combine_pre_mix_rmsnorm "
            "combine_head_rmsnorm embed_lookup"
        ).split()
        ref = tr_c(input_ids=ids, position_ids=pos, ngram_tokens=ng, engram_mask=mk)
        with contextlib.ExitStack() as stk:
            spies = [
                stk.enter_context(
                    patch.object(hcp, f"ihc_{n}", wraps=vars(hcp)[f"ihc_{n}"])
                )
                for n in pns
            ]
            got = tr_g(
                input_ids=ids.cuda(),
                position_ids=pos.cuda(),
                ngram_tokens=ng.cuda(),
                engram_mask=mk.cuda(),
            )
            self.assertEqual(tuple(sp.call_count for sp in spies), (1, 1, 4, 1, 1))
        _close(got.cpu(), ref, tol=3e-2)

        a2, gw2, lws2, (ew2, t2, l2) = _mk_tr(
            512, "cuda", with_eng=True, fp8_gate=True, seed=308
        )
        tr2 = Hy4Transformer(
            a2, gw2, lws2, engram_layers={1: Hy4EngramLayer(a2, 1, ew2, t2, l2)}
        )
        if tr2.blocks[0]._wants_gate_fp8:
            i2 = torch.randint(0, a2.vocab_size, (2, 12), device="cuda", dtype=_I32)
            p2 = torch.arange(12, device="cuda").view(1, 1, 12).expand(3, 2, 12)
            ng2 = torch.randint(0, a2.vocab_size, (2, 12, 3), device="cuda")
            mk2 = torch.ones(2, 12, device="cuda", dtype=torch.bool)
            seen = []
            with contextlib.ExitStack() as stk:
                for b in tr2.blocks:
                    orig = b.attn._forward_impl

                    def _wa(*a, _f=orig, **kw):
                        seen.append(
                            "pre_gate_fp8" in kw and kw["pre_gate_fp8"] is not None
                        )
                        return _f(*a, **kw)

                    stk.enter_context(
                        patch.object(b.attn, "_forward_impl", side_effect=_wa)
                    )
                o_f = tr2(
                    input_ids=i2, position_ids=p2, ngram_tokens=ng2, engram_mask=mk2
                )
                for b in tr2.blocks:
                    b._wants_gate_fp8 = False
                o_s = tr2(
                    input_ids=i2, position_ids=p2, ngram_tokens=ng2, engram_mask=mk2
                )
            self.assertEqual(seen, [True] * 3 + [False] * 3)
            _eq(self, (o_f, o_s))

        a3, gw3, lws3, _ = _mk_tr(3072, "cuda", with_eng=False, seed=616)
        tr3 = Hy4Transformer(a3, gw3, lws3)
        oc, oh = hcp.ihc_combine_pre_mix_rmsnorm, hcp.ihc_combine_head_rmsnorm
        cnt = {"c": 0, "h": 0}

        def _unf(fn):
            def _u(pp, sub, res, *a, post_norm_w=None, post_norm_eps=0.0, **kw):
                s_in = (
                    sub
                    if post_norm_w is None
                    else nk.rmsnorm_fused(sub, post_norm_w, post_norm_eps)
                )
                return fn(pp, s_in, res, *a, **kw)

            return _u

        def _spy(fn, k):
            def _s(*a, **kw):
                cnt[k] += int("post_norm_w" in kw and kw["post_norm_w"] is not None)
                return fn(*a, **kw)

            return _s

        hid, pos = _bf(1, 300, 3072, s=0.5), th._pos_ids(1, 300, "cuda")
        k1, k2 = "ihc_combine_pre_mix_rmsnorm", "ihc_combine_head_rmsnorm"
        with patch.object(hcp, k1, _unf(oc)), patch.object(hcp, k2, _unf(oh)):
            ref = tr3(hidden=hid, position_ids=pos)
        with patch.object(hcp, k1, _spy(oc, "c")), patch.object(hcp, k2, _spy(oh, "h")):
            got = tr3(hidden=hid, position_ids=pos)
        self.assertEqual(cnt, {"c": 5, "h": 1})
        _eq(self, (got, ref))


if __name__ == "__main__":
    unittest.main()
