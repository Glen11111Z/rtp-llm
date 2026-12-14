"""Hy4-flash attention, norm, RoPE, KV-write, MLA-materialize, and softmax tests."""

import importlib.util
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash import attention as attn_mod
from rtp_llm.models_py.modules.hy4flash import attention_softmax_kernels as smk
from rtp_llm.models_py.modules.hy4flash import fused_kv_write as fkv_mod
from rtp_llm.models_py.modules.hy4flash import mla_materialize as mat_mod
from rtp_llm.models_py.modules.hy4flash import norm_kernels as nk
from rtp_llm.models_py.modules.hy4flash import paged as pg_mod
from rtp_llm.models_py.modules.hy4flash import paged_kernels as pk
from rtp_llm.models_py.modules.hy4flash import rope as rope_mod
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.test.community.hy4flash import hy4flash_test_helpers as th

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = importlib.util.find_spec("triton") is not None
_SKIP_CUDA = unittest.skipUnless(_CUDA, "requires CUDA")
_SKIP_GPU = unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
_BF, _F32, _F8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
_I32, _I64, _U8, EPS = torch.int32, torch.long, torch.uint8, 1e-5


def _bf(*sh, s=0.5, add=0.0, dev="cuda"):
    return (torch.randn(*sh, device=dev) * s + add).to(_BF)


def _eq(tc, *pairs):
    for a, b in pairs:
        tc.assertTrue(torch.equal(a, b))


def _close(a, b, tol=1e-2):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _rope_std():
    ka = th.make_kernel_args(n_layers=1, dim=256, q_lora_rank=1024, v_head=256)
    return rope_mod.Hy4Rope(ka)


def _e_rms(x, gam, eps=EPS):
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * gam.float()
    return r.to(x.dtype)


def _e_rot(x, cos, sin):
    r = cos.shape[-1]
    c = cos[..., : r // 2].repeat_interleave(2, -1).to(x.dtype)
    s = sin[..., : r // 2].repeat_interleave(2, -1).to(x.dtype)
    if x.dim() == 4:
        c, s = c.unsqueeze(2), s.unsqueeze(2)
    rh = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
    return (x.float() * c + rh.float() * s).to(x.dtype)


def _e_kv(x, gam, cos, sin, nd=512, rd=64):
    lat, kr = x.split([nd, rd], dim=-1)
    return torch.cat([_e_rms(lat, gam, EPS), _e_rot(kr, cos, sin)], dim=-1)


def _ulp_frac(got, ref):
    ulp = ref.float().abs().clamp_min(1e-30) * (2.0**-8)
    return ((got.float() - ref.float()).abs() > ulp + 1e-9).float().mean().item()


def _cos(a, b):
    af, bf = a.float().reshape(1, -1), b.float().reshape(1, -1)
    return F.cosine_similarity(af, bf).item()


def _deq_ue8m0(qf, qs, b, s, d):
    sc = (qs.contiguous().view(_U8).reshape(b * s, d // 128).to(_I32) << 23).view(_F32)
    return (qf.float().view(b * s, d // 128, 128) * sc[..., None]).view(b, s, d)


def _e_sm(scores, kv, sink, sc, win, imask, sl):
    b, h, s, k = scores.shape
    qp = kv[:, None] - s + torch.arange(s, device=scores.device)
    ki = torch.arange(k, device=scores.device)
    oob = ki >= kv[:, None, None]
    neg = (
        ~((ki <= qp[..., None]) & (ki > qp[..., None] - win))
        if sl
        else (ki > qp[..., None])
    ) | oob
    if imask is not None:
        neg = neg | ~imask.unsqueeze(1)
    s_m = (scores * sc).masked_fill(neg.unsqueeze(1), float("-inf"))
    comb = torch.cat([s_m, sink.view(1, h, 1, 1).expand(b, h, s, 1)], -1)
    return torch.softmax(comb - comb.max(-1, keepdim=True).values, -1)[..., :-1]


def _mk_mla(b, h, k, dev="cuda", seed=0):
    torch.manual_seed(seed)
    lat, kr = _bf(b, k, 512, s=0.6, dev=dev), _bf(b, k, 64, s=0.5, dev=dev)
    kc, vc = _bf(h, 192, 512, s=0.05, dev=dev), _bf(h, 256, 512, s=0.05, dev=dev)
    return (
        torch.einsum("bkl,hol->bhko", lat, kc),
        torch.einsum("bkl,hvl->bhkv", lat, vc),
        kr,
    )


class FusedKvWriteContractAndDispatchTest(unittest.TestCase):
    def test_gate_misses_fail_loud_and_attention_dispatch(self):
        fkv = fkv_mod.fused_kv_norm_rope
        x, g = _bf(2, 5, 576, dev="cpu"), torch.ones(512)
        cos, sin = torch.rand(2, 5, 64), torch.rand(2, 5, 64)
        for a_t in (
            (x, g, cos, sin),
            (x, None, cos, sin),
            (x.float(), g.float(), cos, sin),
            (x[0], g, cos[0], sin[0]),
            (x[:0], g, cos[:0], sin[:0]),
            (x, torch.ones(600), cos, sin),
        ):
            self.assertIsNone(fkv(*a_t, eps=EPS))
        if _CUDA:
            xg, gg, cg, sg = x.cuda(), g.cuda(), cos.cuda(), sin.cuda()
            with torch.enable_grad():
                self.assertIsNone(fkv(xg, gg, cg, sg, eps=EPS))
            with torch.inference_mode():
                self.assertIsNone(fkv(_bf(4, 5, 576)[:, ::2], gg, cg, sg, eps=EPS))

        with patch.object(fkv_mod, "_can_use_fused_kv_write", lambda _: True):
            with patch.object(fkv_mod, "_HAS_TRITON", False):
                with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_TRITON"):
                    fkv(x, g, cos, sin, eps=EPS)
            p_l = patch.object(
                fkv_mod, "_launch_fused_kv_norm_rope", side_effect=ValueError("j")
            )
            with p_l, self.assertRaises(RuntimeError) as ctx:
                fkv(x, g, cos, sin, eps=EPS)
            self.assertIsInstance(ctx.exception.__cause__, ValueError)
            self.assertIn("HY4_FUSED_KV_LAUNCH", str(ctx.exception))
            bad = [
                ("HY4_FUSED_KV_WEIGHT", (x, g.half(), cos, sin), {}),
                ("HY4_FUSED_KV_WEIGHT", (x, torch.ones(512, 2)[:, 0], cos, sin), {}),
                ("HY4_FUSED_KV_FREQS", (x, g, cos.bfloat16(), sin), {}),
                ("HY4_FUSED_KV_FREQS", (x, g, cos[0], sin[0]), {}),
                ("HY4_FUSED_KV_OUT", (x, g, cos, sin), {"out": torch.empty(2, 5, 576)}),
            ]
            if _CUDA:
                bad.append(
                    ("HY4_FUSED_KV_DEVICE", (x.cuda(), g, cos.cuda(), sin.cuda()), {})
                )
            for tag, a_t, kw in bad:
                with self.subTest(tag=tag), self.assertRaisesRegex(RuntimeError, tag):
                    fkv(*a_t, eps=EPS, **kw)

        args = th.make_kernel_args()
        lw = th.make_attn_weights(args, 0, device="cpu")
        mod = attn_mod.Hy4GatedMla(args, lw, 0, rope_mod.Hy4Rope(args))
        self.assertTrue(mod.use_fused_kv_write and mod.use_flash_mla_decode)
        mod.use_fused_kv_write = False
        hid, pos = th._hidden(args, 2, 5, "cpu"), th._pos_ids(2, 5, "cpu")
        with torch.inference_mode():
            out_off = mod(hid, pos)
            with patch.object(
                fkv_mod, "fused_kv_norm_rope", side_effect=AssertionError("off")
            ):
                mod(hid, pos)
            mod.use_fused_kv_write = True
            _eq(self, (mod(hid, pos), out_off))


@_SKIP_GPU
class FusedKvRopeAndCosSinGpuTest(unittest.TestCase):
    @torch.inference_mode()
    def test_fused_kv_norm_rope_q_rope_cos_sin_and_attention_e2e(self):
        fkv, pa = fkv_mod.fused_kv_norm_rope, th.make_kernel_args()
        rope = rope_mod.Hy4Rope(pa)
        for b, s, lt, rg in (
            (1, 1, "sliding_attention", 0),
            (3, 512, "indexed_attention", 1),
        ):
            torch.manual_seed(b * 100 + s)
            x = _bf(b, s, 576)
            g = (
                (torch.randn(512, device="cuda") * 0.5 + 1.0)
                if rg
                else torch.ones(512, device="cuda")
            )
            cos, sin = rope.cos_sin(th._pos_ids(b, s, "cuda"), lt)
            ref, got = _e_kv(x, g, cos, sin), fkv(x, g, cos, sin, eps=EPS)
            _eq(self, (got[..., 512:], ref[..., 512:]))
            _close(got[..., :512], ref[..., :512])
            th.assert_bf16_ulp_bounded(self, got[..., :512], ref[..., :512])

        p6 = th._pos_ids(2, 6, "cuda")
        cm, sm = rope.cos_sin(
            torch.stack([p6, p6 * 2 + 1, p6 * 3 + 2]), "indexed_attention"
        )
        ct, st = rope.cos_sin(p6, "indexed_attention")
        xm, gm = _bf(2, 6, 576), torch.ones(512, device="cuda")
        got_m, ref_m = fkv(xm, gm, cm, sm, eps=EPS), _e_kv(xm, gm, cm, sm)
        _eq(self, (got_m[..., 512:], ref_m[..., 512:]))
        self.assertFalse(torch.equal(got_m, fkv(xm, gm, ct, st, eps=EPS)))
        op = xm.clone()
        r2 = fkv(op, gm, cm, sm, eps=EPS, out=op)
        self.assertEqual(r2.data_ptr(), op.data_ptr())
        _eq(self, (op, got_m))

        xc, gc = _bf(2, 13, 576), torch.randn(512, device="cuda") * 0.5 + 1.0
        cc, sc = rope.cos_sin(th._pos_ids(2, 13, "cuda"), "indexed_attention")
        gr, out_c = th.capture_cuda_graph(lambda: fkv(xc, gc, cc, sc, eps=EPS))
        xc.copy_(_bf(2, 13, 576))
        nc, ns = rope.cos_sin(th._pos_ids(2, 13, "cuda"), "sliding_attention")
        cc.copy_(nc)
        sc.copy_(ns)
        gr.replay()
        torch.cuda.synchronize()
        ref_c = _e_kv(xc, gc, cc, sc)
        _eq(self, (out_c[..., 512:], ref_c[..., 512:]))
        _close(out_c[..., :512], ref_c[..., :512])

        h0, p0 = th._hidden(pa, 2, 5, "cuda"), th._pos_ids(2, 5, "cuda")
        lw = th.make_attn_weights(pa, 0, device="cuda", seed=0)
        mod = attn_mod.Hy4GatedMla(pa, lw, 0, rope)
        pos3 = torch.stack([p0, p0 * 2 + 1, p0 * 3 + 2])
        mod.use_fused_kv_write = False
        c_off, c_on = th.OracleKVCache(), th.OracleKVCache()
        oo = mod(h0, pos3, c_off)
        mod.use_fused_kv_write = True
        on = mod(h0, pos3, c_on)
        _eq(self, (c_on.rope[0], c_off.rope[0]))
        _close(c_on.latent[0], c_off.latent[0])
        _close(on, oo)

        q, k = _bf(4, 8, 64, 64), _bf(4, 8, 1, 64)
        fr = torch.randn(4, 8, 64, device="cuda") * 3.0
        cos, sin = fr.cos(), fr.sin()
        self.assertTrue(fkv_mod._can_use_q_rope(q, k, cos, sin))
        qo, ko = fkv_mod.fused_q_rope(q, k, cos, sin)
        aq, ak = rope_mod.apply_hy4_rope(q, k, cos, sin)
        qr, kr = _e_rot(q, cos, sin), _e_rot(k, cos, sin)
        _eq(self, (qo, qr), (ko, kr), (aq, qr), (ak, kr))
        q_rot, k_r = _bf(2, 5, 4, 256)[..., 192:], _bf(2, 5, 1, 64)
        fr2 = torch.randn(2, 5, 64, device="cuda") * 3.0
        c_r, s_r = fr2.cos(), fr2.sin()
        qo, ko = rope_mod.apply_hy4_rope(q_rot, k_r, c_r, s_r)
        o1, o2 = rope_mod.apply_hy4_rope(q_rot, q_rot, c_r, s_r)
        self.assertTrue(qo.is_contiguous() and o1 is o2)
        _eq(self, (qo, _e_rot(q_rot, c_r, s_r)), (ko, _e_rot(k_r, c_r, s_r)))
        self.assertFalse(
            fkv_mod._can_use_q_rope(q_rot.contiguous(), k_r, c_r.double(), s_r)
        )
        qc_g = q_rot.contiguous()
        gr_q, (ogq, ogk) = th.capture_cuda_graph(
            lambda: fkv_mod.fused_q_rope(qc_g, k_r, c_r, s_r)
        )
        qc_g.copy_(_bf(*qc_g.shape, s=0.8))
        gr_q.replay()
        torch.cuda.synchronize()
        _eq(self, (ogq, _e_rot(qc_g, c_r, s_r)), (ogk, _e_rot(k_r, c_r, s_r)))

        rs = _rope_std()
        for b, s, d3 in ((2, 5, False), (4, 8, True)):
            pos = torch.randint(0, 60000, (3, b, s) if d3 else (b, s), device="cuda")
            for lt in ("indexed_attention", "sliding_attention"):
                self.assertIsNotNone(rope_mod._rope_cos_sin_fused(rs, pos, lt))
                c, sn = rs.cos_sin(pos, lt)
                p = pos if d3 else pos[None].expand(3, -1, -1)
                rf = rs._recompose(p[..., None].float() * rs.tables[lt].to("cuda"))
                _eq(self, (c, rf.cos()), (sn, rf.sin()))


class NormMaterializeAndSoftmaxTest(unittest.TestCase):
    def test_norm_materialize_and_softmax_kernels_parity_gates_and_cg(self):
        self.assertEqual((nk._next_pow2(6144), nk._num_warps(8192)), (8192, 16))
        xc, gc = _bf(4, 8, 512, s=1.0, dev="cpu"), torch.randn(512)
        bc = _bf(4, 8, 512, s=1.0, dev="cpu")
        self.assertFalse(nk._can_use_norm_kernel(xc, gc))
        _eq(self, (hy4_rmsnorm(xc, gc, EPS), _e_rms(xc, gc)))
        _eq(self, (nk.add_rmsnorm(xc, bc, gc, EPS), _e_rms(xc + bc, gc)))
        kn_c, v_c, kr_c = _mk_mla(1, 32, 64, dev="cpu")
        self.assertFalse(mat_mod._can_materialize(kn_c, v_c, kr_c))
        self.assertEqual(mat_mod.materialize_kv(kn_c, v_c, kr_c), (None, None))
        if not _CUDA:
            return

        xs, g5 = _bf(8, 512, s=1.0)[::2], torch.randn(512, device="cuda")
        self.assertFalse(nk._can_use_norm_kernel(xs, g5))
        _eq(self, (hy4_rmsnorm(xs, g5, EPS), _e_rms(xs, g5)))
        with self.assertRaises(RuntimeError):
            hy4_rmsnorm(_bf(4, 512), torch.randn(256, device="cuda"), EPS)

        torch.manual_seed(0)
        for d in (512, 3072, 6144):
            for gdt in (_F32, _BF):
                x = _bf(2, 7, d, s=0.7)
                g = (torch.randn(d, device="cuda") * 0.5 + 1.0).to(gdt)
                self.assertLessEqual(
                    _ulp_frac(hy4_rmsnorm(x, g, EPS), _e_rms(x, g)), 1e-3
                )
            a, b, g = _bf(7, d, s=0.6), _bf(7, d, s=0.6), _bf(d, s=0.5, add=1.0)
            ra = _e_rms(a + b, g)
            self.assertLessEqual(_ulp_frac(nk.add_rmsnorm(a, b, g, EPS), ra), 1e-3)
            with torch.inference_mode():
                _close(nk.rmsnorm_fused(a, g, EPS), _e_rms(a, g))
                _close(nk.add_rmsnorm_fused(a, b, g, EPS), ra)
        xn, gn = _bf(64, 3072, s=0.7), _bf(3072, s=0.5, add=1.0)
        gr, og = th.capture_cuda_graph(lambda: hy4_rmsnorm(xn, gn, EPS))
        xn.copy_(torch.randn_like(xn) * 0.9)
        gr.replay()
        torch.cuda.synchronize()
        self.assertLessEqual(_ulp_frac(og, _e_rms(xn, gn)), 1e-3)

        kn, val, kr = _mk_mla(4, 32, 512, seed=9)
        with torch.enable_grad():
            self.assertFalse(mat_mod._can_materialize(kn, val, kr))
        with torch.inference_mode():
            gr_m, (gk, gv) = th.capture_cuda_graph(
                lambda: mat_mod.materialize_kv(kn, val, kr)
            )
            gr_m.replay()
            torch.cuda.synchronize()
            rk = torch.cat(
                [kn, kr[:, None].expand(4, 32, 512, 64).to(kn.dtype)], -1
            ).float()
            _eq(self, (gk, rk), (gv, val))

        sm_cs = (
            (False, (1, 4, 2, 128, True, True, [100]), 2**-7),
            (True, (1, 4, 1, 65536, False, True, [65536]), 2**-6),
            (True, (1, 4, 1, 20000, True, True, [19000]), 2**-6),
        )
        for is_sk, (b, h, s, k, sl, him, kvl), tol_r in sm_cs:
            can_f = (
                smk._can_use_attn_softmax_splitk if is_sk else smk._can_use_attn_softmax
            )
            run_f = smk.attn_softmax_fused_splitk if is_sk else smk.attn_softmax_fused
            sc = torch.randn(b, h, s, k, device="cuda") * 2.0
            kv = torch.tensor(kvl, dtype=_I64, device="cuda")
            sink = torch.randn(h, device="cuda") * 0.5
            im = (
                (torch.rand(b, k, device="cuda") > (0.05 if is_sk else 0.3))
                if him
                else None
            )
            win = (512 if is_sk else 7) if sl else 0
            with torch.inference_mode():
                self.assertTrue(can_f(sc, kv, sink, im))
                got = run_f(sc, kv, sink, 0.125, win, im, sl).float()
            ref = _e_sm(sc, kv, sink, 0.125, win, im, sl)
            err = ((got - ref).abs() / ref.abs().clamp_min(1e-6)).max().item()
            self.assertLessEqual(err, tol_r)
        sc0 = torch.randn(2, 4, 3, 16, device="cuda")
        kv0 = torch.tensor([16, 14], dtype=_I64, device="cuda")
        sk0 = torch.randn(4, device="cuda")
        with torch.inference_mode():
            z_k = torch.tensor([0], dtype=_I64, device="cuda")
            z_o = smk.attn_softmax_fused(
                sc0[:1, :2, :1, :8], z_k, sk0[:2], 0.125, 0, None, False
            )
            self.assertTrue((z_o == 0).all())

            def _sm_fn():
                return smk.attn_softmax_fused(sc0, kv0, sk0, 0.125, 0, None, False)

            gr_s, og_s = th.capture_cuda_graph(_sm_fn, warmup_fn=_sm_fn)
            kv0.copy_(torch.tensor([15, 13], dtype=_I64, device="cuda"))
            gr_s.replay()
            torch.cuda.synchronize()
            _eq(self, (og_s, _sm_fn()))
        self.assertFalse(smk._can_use_attn_softmax(sc0.bfloat16(), kv0, sk0, None))
        self.assertFalse(smk._can_use_attn_softmax_splitk(sc0, kv0, sk0, None))


class NativeFp8AndFusedQkvPagedWriteTest(unittest.TestCase):
    @staticmethod
    def _qd_fp8(w):
        n, k = w.shape
        v = w.float().view(n // 128, 128, k // 128, 128)
        sc = (v.abs().amax((1, 3)).clamp_min(1e-4) / 448.0).to(_BF)
        se = sc.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
        wq = (w.float() / se).clamp(-448.0, 448.0).to(_F8).contiguous()
        return wq, sc.contiguous(), (wq.float() * se).to(_BF)

    def test_native_fp8_linear_gates_parity_and_cg(self):
        w_c, s_c = torch.zeros((256, 256), dtype=_F8), torch.ones((2, 2), dtype=_BF)
        self.assertFalse(
            attn_mod.attn_fp8_usable(w_c, s_c) or attn_mod.attn_fp8_usable(w_c, None)
        )
        if not _CUDA or not attn_mod.attn_fp8_usable(w_c.cuda(), s_c.cuda()):
            return
        w_bad = torch.zeros((192, 256), dtype=_F8, device="cuda")
        self.assertFalse(attn_mod.attn_fp8_usable(w_bad, s_c.cuda()))
        torch.manual_seed(17)
        for n, k, m in ((1024, 3072, 1), (1024, 6144, 16), (6144, 1024, 0)):
            wq, ws, wd = self._qd_fp8(_bf(n, k, s=0.02))
            wp, meta = attn_mod._prepare_fp8_linear(wq, ws)
            x = _bf(m, k)
            with torch.inference_mode():
                got = attn_mod._linear_fp8_or_bf16(x, wp, meta)
            self.assertEqual(tuple(got.shape), (m, n))
            if m > 0:
                self.assertGreater(_cos(got, F.linear(x, wd)), 0.998)
        wq, ws, wd = self._qd_fp8(_bf(1024, 6144, s=0.02))
        wp, meta = attn_mod._prepare_fp8_linear(wq, ws)
        xb = _bf(8, 6144)
        with torch.inference_mode():
            gr, ob = th.capture_cuda_graph(
                lambda: attn_mod._linear_fp8_or_bf16(xb, wp, meta)
            )
            xb.copy_(_bf(8, 6144, s=0.5))
            gr.replay()
            torch.cuda.synchronize()
            self.assertGreater(_cos(ob, F.linear(xb, wd)), 0.998)

    @_SKIP_CUDA
    @torch.inference_mode()
    def test_fused_qkv_paged_bf16_fp8_q_rope_pad_and_skip_post_norm(self):
        dev, rope = torch.device("cuda"), _rope_std()
        torch.manual_seed(91)
        q_l, kv_l, rd, idx_off, idx_d = 1024, 512, 64, 1616, 128
        c_kw = dict(
            q_lora=q_l, kv_lora=kv_l, rope_dim=rd, eps=EPS, return_q_fp8_ue8m0=True
        )

        def _mk_qkv(b, s, starts):
            qkv = _bf(b, s, idx_off + idx_d, s=0.4)
            ql, kvl, il = (_bf(d, s=0.2, add=1.0) for d in (q_l, kv_l, idx_d))
            p1 = (starts[:, None] + torch.arange(s, device=dev))[None].expand(3, -1, -1)
            cos, sin = rope.cos_sin(p1.contiguous(), "indexed_attention")
            kr_in = qkv[..., q_l + kv_l : q_l + kv_l + rd].unsqueeze(2)
            r1 = hy4_rmsnorm(qkv[..., :q_l], ql, EPS)
            r2 = hy4_rmsnorm(qkv[..., q_l : q_l + kv_l], kvl, EPS)
            r3 = rope_mod.apply_hy4_rope(kr_in, kr_in, cos, sin)[1].squeeze(2)
            r4 = hy4_rmsnorm(qkv[..., idx_off:], il, EPS)
            return (qkv, ql, kvl, il, cos, sin), (r1, r2, r3, r4)

        def _qkv_p(inp, starts, pt, ret_bf):
            qkv, ql, kvl, il, cos, sin = inp
            kv_p, kv_t, kf, ix_p, ix_t, ixf, seq, nb, kvw, ixw = pt
            pw = dict(seq=seq, row_stride=seq * kvw, n_blocks=nb, validate=True)
            pw.update(return_q_bf16=ret_bf, idx_k_offset=idx_off, idx_k_ln=il)
            pw.update(idx_pool_flat=ix_p, idx_table=ix_t, idx_flags=ixf)
            pw.update(idx_seq=seq, idx_row_stride=seq * ixw, idx_n_blocks=nb)
            fn = fkv_mod.fused_qkv_norm_rope_paged_write
            return fn(qkv, ql, kvl, cos, sin, kv_p, starts, kv_t, kf, **c_kw, **pw)

        starts = torch.tensor([10, 23, 36, 49], device=dev, dtype=_I64)
        inp, (rq, rlat, rkr, rik) = _mk_qkv(4, 6, starts)
        kv_p = torch.zeros(18 * 128 * 576, dtype=_BF, device=dev)
        ix_p = torch.zeros(18 * 128 * idx_d, dtype=_BF, device=dev)
        kv_t = torch.arange(16, device=dev, dtype=_I32).view(4, 4)
        ix_t = kv_t.flatten().flip(0).view(4, 4).contiguous()
        kf = torch.zeros(4, dtype=_I32, device=dev)
        ixf = torch.zeros(4, dtype=_I32, device=dev)
        pt1 = (kv_p, kv_t, kf, ix_p, ix_t, ixf, 128, 18, 576, idx_d)
        q_bf, (q_fp8, q_s) = _qkv_p(inp, starts, pt1, True)
        self.assertFalse(bool(kf.any()) or bool(ixf.any()))
        self.assertLess(th.max_abs_diff(q_bf, rq), 2e-2)
        self.assertGreater(_cos(_deq_ue8m0(q_fp8, q_s, 4, 6, q_l), q_bf), 0.998)
        ko = int(kv_t[1, 0]) * 128 * 576 + 23 * 576
        io = int(ix_t[1, 0]) * 128 * idx_d + 23 * idx_d
        self.assertLess(th.max_abs_diff(kv_p[ko : ko + kv_l], rlat[1, 0]), 2e-2)
        self.assertLess(th.max_abs_diff(ix_p[io : io + idx_d], rik[1, 0]), 2e-2)
        _eq(self, (kv_p[ko + kv_l : ko + 576], rkr[1, 0]))

        starts2 = torch.tensor([3, 5], device=dev, dtype=_I64)
        inp2, (rq2, rlat2, rkr2, rik2) = _mk_qkv(2, 4, starts2)
        qkv2, ql2, kvl2, il2, c2, s2 = inp2
        nkw = dict(idx_k_ln=il2, idx_src_off=idx_off, idx_dim=idx_d)
        tbl2 = torch.arange(4, device=dev, dtype=_I32).view(2, 2)
        f2 = torch.zeros(2, dtype=_I32, device=dev)
        if2 = torch.zeros(2, dtype=_I32, device=dev)
        fkw = dict(fp8_kv=True, fp8_idx_k=True, **c_kw, **nkw)
        for ret_bf in (False, True):
            kp8 = torch.zeros(6 * 64 * 656, dtype=_U8, device=dev)
            ip8 = torch.zeros(6 * 64 * 132, dtype=_U8, device=dev)
            pt2 = (kp8, tbl2, f2, ip8, tbl2, if2, 64, 6, 656, 132)
            res = _qkv_p(inp2, starts2, pt2, ret_bf)
            fn_r = fkv_mod.fused_qkv_norm_rope
            _, pk_cp = fn_r(qkv2, ql2, kvl2, c2, s2, return_q_bf16=ret_bf, **fkw)
            q_fp8, q_s = res[1] if ret_bf else res
            self.assertGreater(_cos(_deq_ue8m0(q_fp8, q_s, 2, 4, q_l), rq2), 0.998)
            u_kv = pk.unpack_mla_kv_fp8(kp8[3 * 656 : 7 * 656].view(1, 4, 656))
            u_ix = pk.unpack_indexer_kv_fp8(ip8[3 * 132 : 7 * 132].view(1, 4, 132))
            self.assertGreater(_cos(u_kv[..., :kv_l], rlat2[:1]), 0.998)
            self.assertGreater(_cos(u_ix, rik2[:1]), 0.998)
            self.assertEqual(tuple(pk_cp.shape), (2, 4, 394))

        qr = _bf(3, 6, 4, rd, s=0.3)
        pos = torch.arange(6, device=dev).view(1, 1, 6).expand(3, 3, 6).contiguous()
        cos, sin = rope.cos_sin(pos, "indexed_attention")
        qa = torch.full((18, 64, 576), float("nan"), dtype=_BF, device=dev)
        ok_q = fkv_mod.fused_q_rope_into(
            qr, cos, sin, qa[:, :4, kv_l:], zero_pad_tensor=qa
        )
        self.assertTrue(ok_q)
        rr = rope_mod.apply_hy4_rope(qr, qr.new_empty(3, 6, 0, rd), cos, sin)[0]
        _eq(self, (qa[:, :4, kv_l:], rr.reshape(18, 4, rd)))
        _eq(self, (qa[:, 4:, :], torch.zeros_like(qa[:, 4:, :])))

        ak = dict(n_layers=1, dim=32, q_lora_rank=16, kv_lora_rank=8, qk_nope=8)
        ak.update(qk_rope=4, v_head=8, heads=2, swa_heads=2, sliding_window=16)
        ak.update(mrope_section=[1, 1, 0], layer_types=["sliding_attention"])
        a_sm = th.make_kernel_args(mlp_layer_types=["dense"], engram_layer_ids=[], **ak)
        lw_sm = th.make_attn_weights(a_sm, 0, device=str(dev), seed=2026)
        lw_sm[Hy4W.hy4_post_proj_norm] = _bf(32, s=0.2, add=1.0)
        mla = attn_mod.Hy4GatedMla(a_sm, lw_sm, 0, rope_mod.Hy4Rope(a_sm))
        hid = _bf(1, 6, 32, s=0.3)
        pm = torch.arange(6, device=dev).view(1, 1, 6).expand(3, 1, 6).contiguous()

        class _CpCache(th.OracleKVCache):
            def __init__(self, plan):
                super().__init__()
                self.cp_plan, self.k_lat, self.k_rp = plan, None, None

            def write_cp_full_kv(self, _l, lat, rp, _tk=None):
                self.k_lat, self.k_rp = lat, rp

            def read_req_kv(self, _l, _b, st, ed):
                return self.k_lat[:, st:ed], self.k_rp[:, st:ed]

        seg = pg_mod._CpSeg(0, 0, 6, 0, 6, 6)
        plan = pg_mod.CpPrefillPlan(None, 1, ((0, 6, 0, 6),), (6,), ((seg,),))
        on = mla.forward(hid, pm, cache=th.OracleKVCache(), skip_post_norm=False)
        oraw = mla.forward(hid, pm, cache=th.OracleKVCache(), skip_post_norm=True)
        cp_n = mla.forward(hid, pm, cache=_CpCache(plan), skip_post_norm=False)
        cp_r = mla.forward(hid, pm, cache=_CpCache(plan), skip_post_norm=True)
        _eq(self, (hy4_rmsnorm(oraw, mla.post_norm, mla.eps), on))
        _eq(self, (hy4_rmsnorm(cp_r, mla.post_norm, mla.eps), cp_n))
        _close(cp_n, on)


if __name__ == "__main__":
    unittest.main()
