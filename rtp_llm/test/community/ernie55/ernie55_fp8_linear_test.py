"""SM90/SM100/SM103/SM120 correctness, zero-copy view, and chain tests for FP8 linears."""

from __future__ import annotations

import math
import unittest

import torch
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import per_block_cast_to_fp8
from rtp_llm.models_py.modules.ernie55 import fp8_linear as fl
from rtp_llm.models_py.modules.ernie55.fp8_linear import deepgemm_linear as dgl
from rtp_llm.models_py.modules.ernie55.fused_moe import situ_quant_triton as sqt
from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear
from rtp_llm.models_py.modules.ernie55.sparse_attn import vha_gate_triton as vg
from rtp_llm.test.community.ernie55 import synth_fixtures as sf

_BF, _F32, _I32 = torch.bfloat16, torch.float32, torch.int32
_F8, _U8, _D = torch.float8_e4m3fn, torch.uint8, "cuda"


def _deq_act(xf, xs):
    m, k = xf.shape
    kb = math.ceil(k / 128)
    if xs.dtype == _I32:
        sh = torch.tensor([0, 8, 16, 24], device=xf.device, dtype=_I32)
        exp = (xs.contiguous().unsqueeze(-1) >> sh) & 0xFF
        sc = (exp << 23).view(_F32).reshape(m, -1)[:, :kb]
    else:
        sc = xs.float().reshape(m, -1)[:, :kb]
    return xf.float() * sc.repeat_interleave(128, -1)[:, :k]


def _deq_w(wf, sc):
    n, k = wf.shape
    s = sc.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return wf.float() * s


def _mk_w(n, k, seed, dev=_D):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = torch.randn((n, k), generator=g, device=dev, dtype=_BF) / math.sqrt(k)
    nb, kb = math.ceil(n / 128), math.ceil(k / 128)
    a, b = torch.arange(nb, device=dev)[:, None], torch.arange(kb, device=dev)[None, :]
    gn = torch.pow(2.0, (((a * 5 + b * 3) % 5) - 2).float())
    gn = gn.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    wf, sc = per_block_cast_to_fp8((w.float() * gn).to(_BF), use_ue8m0=True)
    assert int((sc.view(_I32) & 0x807FFFFF).abs().max().item()) == 0
    return wf.contiguous(), sc.contiguous()


def _mk_bf(sh, seed, dev=_D):
    g = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn(sh, generator=g, device=dev, dtype=_BF) * 0.5


def _mk_vha(seed):
    g = torch.Generator(device=_D).manual_seed(seed)
    u = torch.randn((64, 16), generator=g, device=_D) * 0.1
    v = torch.randn((64, 16), generator=g, device=_D) * 0.1
    th = torch.arange(0, 32, device=_D, dtype=_F32) * 0.01 + 0.001
    st = torch.arange(0, 512, device=_D, dtype=_F32)
    fc = torch.polar(torch.ones((512, 32), device=_D), torch.outer(st, th))
    return vg.build_vha_matrix(u, v, dtype=_BF), fc, torch.view_as_real(fc).contiguous()


class Ernie55Fp8LinearTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA required")
        self.major, minor = torch.cuda.get_device_capability()
        self.assertIn(self.major, (9, 10, 12), f"SM{self.major}.{minor}")
        self.ue8 = is_deep_gemm_e8m0_used()
        self.s_dt = _I32 if self.ue8 else _F32

    def _acc(self, c, r, tag, mc=0.9995, mr=0.035):
        cs, rl = sf.cosine_sim(c, r), sf.rel_l2(c, r)
        self.assertGreater(cs, mc, f"{tag} cos={cs:.6f}")
        self.assertLess(rl, mr, f"{tag} rel_l2={rl:.6f}")

    def _eq8(self, a, sa, b, sb):
        self.assertTrue(torch.equal(a.view(_U8), b.view(_U8)) and torch.equal(sa, sb))

    def test_repack_and_single_linears(self) -> None:
        eq, ok = self.assertEqual, self.assertTrue
        sh = torch.tensor([0, 8, 16, 24], device=_D, dtype=_I32)
        for n, k in ((1024, 4096), (576, 4096), (1600, 4096), (577, 1024)):
            nb, kb = math.ceil(n / 128), math.ceil(k / 128)
            r = torch.arange(nb, device=_D)[:, None] * 7
            c = torch.arange(kb, device=_D)[None, :] * 3
            re = (118 + (r + c) % 16).to(_I32)
            sf32 = (re << 23).view(_F32).contiguous()
            pk = fl.repack_ernie_fp8_scale_to_int32(sf32, n, k)
            kp, tn = math.ceil(k / 512), ((n + 3) // 4) * 4
            eq((pk.dtype, tuple(pk.shape), pk.stride()), (_I32, (n, kp), (1, tn)))
            unp = ((pk.contiguous().unsqueeze(-1) >> sh) & 0xFF).reshape(n, kp * 4)
            ok(torch.equal(unp[:, :kb], re[torch.arange(n, device=_D) // 128]))

        specs = (
            ("kv_a_576", 576, 4096, True, (1, 7, 128, 4096)),
            ("q_a_kv_a_1600", 1600, 4096, True, (1, 7, 128, 4096)),
            ("sm103_40960", 40960, 1024, False, (4096,)),
            ("dense_mlp_up", 14336, 4096, False, (7, 128)),
            ("dense_mlp_down", 4096, 14336, False, (7, 128)),
            ("h_q_down_kv", 1536, 4096, False, (7, 128)),
            ("h_o_proj", 4096, 8192, False, (7, 128)),
            ("d_o_proj", 4096, 16384, False, (7, 128)),
        )
        for idx, (lbl, n, k, det, ms) in enumerate(specs):
            wf, sc = _mk_w(n, k, 101 + idx * 13)
            cand, ref = fl.ErnieFp8Linear(wf, sc), Fp8BlockLinear(wf, sc)
            ok(cand.is_deepgemm and cand.weight.dtype == _F8, lbl)
            if det:
                nb, kb, kp = math.ceil(n / 128), math.ceil(k / 128), math.ceil(k / 512)
                ws = cand.weight_scales
                es = (n, kp) if self.ue8 else (nb, kb)
                eq((ws.dtype, tuple(ws.shape)), (self.s_dt, es))
                ts, w_ex = (n // 128) * 128, _deq_w(wf, sc)
            for m in ms:
                x = _mk_bf((m, k), 200 + idx * 50 + m)
                yc, yr = cand(x), ref(x)
                self._acc(yc, yr, f"{lbl} M={m}")
                if det:
                    self._acc(yc[:, ts:n], yr[:, ts:n], f"{lbl} tail M={m}")
                    xf, xs = cand.quantize_input(x)
                    eq((xs.dtype, xs.stride()), (self.s_dt, (1, ((m + 3) // 4) * 4)))
                    ex = _deq_act(xf, xs) @ w_ex.T
                    self._acc(yc, ex, f"{lbl} ex", 0.99999, 0.0025)
            x3 = _mk_bf((14, k), 500 + idx).view(2, 7, k)
            y3, (xf, xs) = cand(x3), cand.quantize_input(x3)
            eq(tuple(y3.shape), (2, 7, n))
            ok(torch.equal(y3, cand.forward_quantized(xf.view(2, 7, k), xs)))

        with self.assertRaises(RuntimeError):
            z = torch.zeros((577, 1024), dtype=_F8, device=_D)
            fl.ErnieFp8Linear(z, torch.ones((5, 8), dtype=_F32, device=_D))

    def test_merged_and_grouped_linears(self) -> None:
        eq, ok = self.assertEqual, self.assertTrue
        specs = (
            ("H_q_down_kv", 4096, (1024, 512)),
            ("H_q_down_kv_comp", 4096, (1024, 512, 1024)),
            ("H_q_up_gate", 1024, (32768, 8192)),
            ("D_q_a_kv_a", 4096, (1024, 576)),
            ("D_q_b_gate_wq_b", 1024, (16384, 16384, 8192)),
            ("MoE_fc1_shared_w1_w3", 4096, (2048, 2048, 2048)),
        )
        for idx, (lbl, k, outs) in enumerate(specs):
            sl = [_mk_w(ni, k, 600 + idx * 10 + i) for i, ni in enumerate(outs)]
            merged = fl.ErnieMergedFp8Linear(sl)
            refs = [Fp8BlockLinear(w, s) for w, s in sl]
            ok(merged.is_deepgemm and merged.weight.dtype == _F8, lbl)
            for m in (1, 7, 128, 4096):
                x = _mk_bf((m, k), 700 + idx * 31 + m)
                sp = merged(x)
                bs, bp = sp[0].untyped_storage().data_ptr(), sp[0].data_ptr()
                eb, off = sp[0].element_size(), 0
                for si, (yi, ni, ri) in enumerate(zip(sp, outs, refs)):
                    eq((tuple(yi.shape), yi.data_ptr()), ((m, ni), bp + off * eb))
                    eq(yi.untyped_storage().data_ptr(), bs)
                    self.assertIsNotNone(yi._base)
                    off += ni
                    self._acc(yi, ri(x), f"{lbl} s={si} M={m}")
            x3 = _mk_bf((14, k), 800 + idx).view(2, 7, k)
            s3, (xf, xs) = merged(x3), merged.quantize_input(x3)
            q3 = merged.forward_quantized(xf.view(2, 7, k), xs)
            for ya, yb, ni in zip(s3, q3, outs):
                eq(tuple(ya.shape), (2, 7, ni))
                ok(torch.equal(ya, yb))
        with self.assertRaises(ValueError):
            fl.ErnieMergedFp8Linear([_mk_w(576, 4096, 901), _mk_w(1024, 4096, 902)])

        g, r, k = 8, 1024, 4096
        wf, sc = _mk_w(g * r, k, 1001)
        grp = fl.ErnieGroupedFp8Einsum(wf, sc, num_groups=g)
        ok(grp.is_deepgemm and grp.is_sm120_grouped_gemm == (self.major == 12))
        eq((grp.w_stk.dtype, tuple(grp.w_stk.shape)), (_F8, (8, 1024, 4096)))
        st, sh = grp.s_stk, tuple(grp.s_stk.shape)
        if self.ue8:
            eq((st.dtype, sh, st.stride()), (_I32, (8, 1024, 8), (8192, 1, 1024)))
        else:
            eq((st.dtype, sh, st.is_contiguous()), (_F32, (8, 8, 32), True))

        wd = Fp8BlockLinear(wf, sc).weight.view(g, r, k)
        wex = _deq_w(wf, sc).view(g, r, k)
        for m in (1, 7, 63, 64, 128, 4096):
            x = _mk_bf((m * g, k), 1100 + m).view(m, g, k)
            yc, yr = grp(x), torch.einsum("tgk,grk->tgr", x, wd)
            self._acc(yc, yr, f"o_group M={m}")
            xf, xs = grp.quantize_input(x)
            eq((xs.dtype, xs.stride(0), xs.stride(2)), (self.s_dt, 1, (m + 3) // 4 * 4))
            ok(torch.equal(yc, grp.forward_quantized(xf, xs)))
            xd = _deq_act(xf.reshape(m * g, k), xs.reshape(m * g, -1)).view(m, g, k)
            ref_e = torch.einsum("tgk,grk->tgr", xd, wex)
            self._acc(yc, ref_e, f"ex M={m}", 0.99999, 0.0025)
            if grp.is_sm120_grouped_gemm:
                mb = max(64, ((m + 63) // 64) * 64)
                qfn = dgl.quantize_grouped_bf16_to_fp8
                fg, sg = qfn(x, scale_ue8m0=True, group_major_m_buf=mb)
                zg = grp.forward_quantized_sm120_gmr(fg, sg, actual_t=m)
                eq(tuple(zg.shape), (g, mb, r))
                ok(torch.equal(zg[:, :m, :].permute(1, 0, 2).contiguous(), yc))
        xnc = _mk_bf((7 * g, k), 1201).view(g, 7, k).transpose(0, 1)
        self.assertFalse(xnc.is_contiguous())
        ok(torch.equal(grp(xnc), grp(xnc.contiguous())))
        eq(tuple(grp(_mk_bf((14 * g, k), 1205).view(2, 7, g, k)).shape), (2, 7, g, r))

    @torch.inference_mode()
    def test_vha_chain_fused_kernels_and_fallbacks(self) -> None:
        ok, g, r, kg, do = self.assertTrue, 8, 1024, 4096, 4096
        wg, sg = _mk_w(g * r, kg, 1401)
        wo, so = _mk_w(do, g * r, 1402)
        og = fl.ErnieGroupedFp8Einsum(wg, sg, num_groups=g)
        op, op_r = fl.ErnieFp8Linear(wo, so), Fp8BlockLinear(wo, so)
        og_rw = Fp8BlockLinear(wg, sg).weight.view(g, r, kg)
        mix, fc, fri = _mk_vha(1403)

        for t in (1, 7, 63, 64, 128):
            ao = _mk_bf((t * 64, 512), 1500 + t).view(t, 64, 512)
            pos = (torch.arange(t, device=_D, dtype=_I32) * 3) % 500
            _, gate = _mk_bf((t, 32768 + g * r), 1600 + t).split((32768, g * r), dim=-1)
            vb = sf.ref_vha_inv_rope(ao, mix, fc.index_select(0, pos.long()))
            zr = torch.einsum("tgk,grk->tgr", vb.view(t, g, kg), og_rw).reshape(t, -1)
            y_ref = op_r(sf.ref_sigmoid_gate_mul(zr, gate))

            vf, vs = vg.ernie_vha_inv_rope_fp8_quant(ao, fri, pos, mix)
            kw = dict(nope_dim=448, pos_i32=pos, freqs_table_ri=fri, n_groups=g)
            kw.update(vha_mix=mix, is_identity=False)
            vk, sk = vg.ernie_vha_inv_rope_fp8_quant(ao, **kw)
            self.assertEqual(vs.dtype, self.s_dt)
            self._eq8(vf, vs, vk, sk)
            z3 = og.forward_quantized(vf, vs)
            yf, ys = vg.ernie_sigmoid_gate_mul_fp8_quant(z3, gate)
            yc = op.forward_quantized(yf, ys)
            self._acc(yc, y_ref, f"chain T={t}", mc=0.999, mr=0.05)

            mb = max(64, ((t + 63) // 64) * 64)
            zg = torch.empty((g, mb, r), dtype=_BF, device=_D)
            zg[:, :t, :].copy_(z3.permute(1, 0, 2))
            ygf, ygs = vg.ernie_sigmoid_gate_mul_fp8_quant(zg, gate, z_is_gmr=True)
            self._eq8(ygf, ygs, yf, ys)
            if og.is_sm120_grouped_gemm:
                sfg = torch.empty((g, mb, kg), dtype=_F8, device=_D)
                dev = torch.device(_D)
                ssg = sqt.allocate_masked_fp8_scale(
                    g, mb, kg, device=dev, scale_ue8m0=True
                )
                okw = dict(group_major_m_buf=mb, out_gmk=(sfg, ssg))
                vg.ernie_vha_inv_rope_fp8_quant(ao, fri, pos, mix, **okw)
                zb = og.forward_quantized_sm120_gmr(sfg, ssg, actual_t=t)
                yf2, ys2 = vg.ernie_sigmoid_gate_mul_fp8_quant(zb, gate, z_is_gmr=True)
                ok(torch.equal(op.forward_quantized(yf2, ys2), yc))

        zb, gb = _mk_bf((4097, 8192), 1503), _mk_bf((4097, 8192), 1504)
        yf, ys = vg.ernie_sigmoid_gate_mul_fp8_quant(zb, gb)
        zg4 = zb.view(4097, 8, 1024).permute(1, 0, 2).contiguous()
        self._eq8(yf, ys, *vg.ernie_sigmoid_gate_mul_fp8_quant(zg4, gb, z_is_gmr=True))
        self._acc(_deq_act(yf, ys).to(_BF), sf.ref_sigmoid_gate_mul(zb, gb), "M=4097")

        cases = (("D128", 512, 128, False, 1510), ("D256", 8400, 256, True, 1600))
        for tag, tn, dd, strd, sd in cases:
            od = _mk_bf((tn * 64, dd), sd).view(tn, 64, dd)
            gd = _mk_bf((tn, 64 * dd + (8192 if strd else 0)), sd + 1)
            if strd:
                gd = gd[:, 8192:]
            df, ds = vg.ernie_vha_sigmoid_gate_mul_fp8_quant(od, gd, vha_mix=mix)
            mx = torch.einsum("gh,thd->tgd", mix.float(), od.float()).to(_BF)
            ref = sf.ref_sigmoid_gate_mul(mx.reshape(tn, -1), gd)
            self._acc(_deq_act(df, ds).to(_BF), ref, tag)

        wb, xc = _mk_bf((256, 512), 1301), _mk_bf((5, 512), 1302)
        lb = fl.ErnieFp8Linear(wb, None)
        ok((not lb.is_deepgemm) and torch.equal(lb(xc), Fp8BlockLinear(wb, None)(xc)))
        wc, sc = (t.cpu() for t in _mk_w(256, 512, 1303))
        x_cpu = xc.cpu()
        lc, rc = fl.ErnieFp8Linear(wc, sc), Fp8BlockLinear(wc, sc)
        ok((not lc.is_deepgemm) and torch.equal(lc(x_cpu), rc(x_cpu)))
        m_cpu = fl.ErnieMergedFp8Linear([(wc[:128], sc[:1]), (wc[128:], sc[1:])])
        s0, s1 = m_cpu(x_cpu)
        ok(torch.equal(torch.cat([s0, s1], -1), rc(x_cpu)))
        xg = _mk_bf((6, 512), 1304).cpu().view(3, 2, 512)
        ref_g = torch.einsum("tgk,grk->tgr", xg, rc.weight.view(2, 128, 512))
        ok(torch.equal(fl.ErnieGroupedFp8Einsum(wc, sc, num_groups=2)(xg), ref_g))


if __name__ == "__main__":
    unittest.main()
