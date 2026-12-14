"""SM100/SM103 GPU verification suite for ERNIE-5.5 fused mHC Triton kernels & Ernie55Block."""

from __future__ import annotations

import json
import math
import unittest

import torch as T
import torch.nn.functional as F
import triton
import triton.language as tl

from rtp_llm.models.ernie55.weight_keys import ErnieW
from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper as dgw
from rtp_llm.models_py.modules.ernie55 import hc_kernels as hk
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.block import Ernie55Block
from rtp_llm.models_py.modules.ernie55.fused_moe import situ_quant_triton as sqt
from rtp_llm.models_py.modules.ernie55.hc import ErnieHcHead, ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm, multimax
from rtp_llm.test.community.ernie55 import synth_fixtures as sf

DEV, N_STR, DIM, VOCAB = "cuda", 4, 4096, 201216
WIDTH, TP_VOCAB = N_STR * DIM, VOCAB // 8
_BF, _F32, _I64 = T.bfloat16, T.float32, T.int64
_AUX, _MHC = hk.hc_aux_ops, hk.mhc_triton
_g = lambda s: T.Generator(device=DEV).manual_seed(s)
_ALLOW_CPU = set(
    "aten::empty aten::empty_like aten::empty_strided aten::view aten::as_strided "
    "aten::reshape aten::_unsafe_view aten::transpose aten::t".split()
)
_BLK_JSON = (
    '{"vocab_size":8192,"dim":4096,"n_layers":2,"n_mtp_layers":1,"h_heads":8,'
    '"h_head_dim":512,"h_q_lora_rank":512,"h_rope_head_dim":64,"o_groups":4,'
    '"o_lora_rank":256,"window_size":128,"compress_ratio":128,"d_heads":8,'
    '"d_q_lora_rank":512,"d_kv_lora_rank":512,"d_qk_nope_head_dim":192,'
    '"d_qk_rope_head_dim":64,"d_v_head_dim":256,"index_n_heads":8,"index_head_dim":128,'
    '"index_topk":64,"moe_inter_dim":2048,"moe_latent_size":2048,"n_routed_experts":32,'
    '"n_activated_experts":10,"n_shared_experts":1,"route_scale":3.0,'
    '"norm_topk_prob":true,"inter_dim":14336,"first_k_dense":1,'
    '"activation_situ_beta":4.0,"activation_situ_linear_beta":25.0,"hc_mult":4,'
    '"hc_sinkhorn_iters":20,"hc_eps":1e-6,"norm_eps":1e-6,"compress_ratios":[128,-2]}'
)


def _ulp(cand, ref, lbl, max_ulp=1, floor=1e-5, strict=True):
    assert cand.dtype == _BF and ref.dtype == _BF and cand.shape == ref.shape
    ulp = (sf.bf16_ordered_int(cand) - sf.bf16_ordered_int(ref)).abs()
    ad, aw = (cand.float() - ref.float()).abs(), ref.float().abs() >= 1e-3
    mu = int(ulp[aw].max().item()) if aw.any() else 0
    ra = ref.abs()
    step = T.nextafter(ra, T.full_like(ref, float("inf"))).float() - ra.float()
    bnd = T.maximum(step * max_ulp, T.full_like(ref, floor, dtype=_F32))
    if (strict and mu > max_ulp) or bool((ad > bnd).any().item()):
        i = int(ad.view(-1).argmax().item())
        cv, rv = float(cand.float().view(-1)[i]), float(ref.float().view(-1)[i])
        raise AssertionError(f"{lbl}: ULP>{max_ulp} mu={mu} i={i} {cv:.6e}!={rv:.6e}")
    return mu, float(ad.max().item())


def _mk_hc(seed=42, sd=_F32, dim=DIM):
    g, w, mo = _g(seed), N_STR * dim, N_STR * N_STR + 2 * N_STR
    kw = {"dim": dim, "hc_mult": N_STR, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6}
    a = Ernie55Args(**kw, norm_eps=1e-6)
    mp = T.randn((w, mo), device=DEV, generator=g) / math.sqrt(w)
    ap, ao, ar = (T.tensor([v], device=DEV) for v in (0.85, 0.65, 1.15))
    b = T.randn((mo,), device=DEV, generator=g) * 0.25
    gma = (T.randn((dim,), dtype=_BF, device=DEV, generator=g) * 0.2 + 1.0).bfloat16()
    lw = {ErnieW.ernie_hc_attn_mapping: mp, ErnieW.ernie_hc_attn_bias: b}
    lw[ErnieW.ernie_hc_attn_alpha_pre] = ap
    lw[ErnieW.ernie_hc_attn_alpha_post], lw[ErnieW.ernie_hc_attn_alpha_res] = ao, ar
    hc = ErnieHyperConnection(a, lw, "attn", stream_dtype=sd)
    av = hk.pack_ernie_hc_alpha(ap, ao, ar, n=N_STR)
    return a, mp, hc, ErnieRMSNorm(gma, a.norm_eps), av


def _mk_aux(mp, vocab=8192):
    r = T.tensor([-10.0, 10.0, -18.0, 18.0], device=DEV)
    t = T.tensor([-0.12, 0.11, -0.02, 0.02], device=DEV)
    ew = T.randn((vocab, DIM), dtype=_BF, device=DEV)
    b, sc = T.zeros(N_STR, device=DEV), T.ones(1, device=DEV)
    return mp[:, :N_STR].contiguous(), b, sc, ew, r, t


def _rand_post(L, dim, sd, g=None):
    kw = {"device": DEV} if g is None else {"device": DEV, "generator": g}
    x = T.randn((L, N_STR * dim), dtype=_F32, **kw).to(sd)
    s = T.randn((L, dim), dtype=_BF, **kw)
    hr = T.softmax(T.randn((L, N_STR, N_STR), dtype=_F32, **kw), -1)
    return x, s, hr, T.rand((L, N_STR), dtype=_F32, **kw) * 2.0


@triton.jit
def _dummy_attn_scale_kernel(xp, op, st, DIM: tl.constexpr, BLOCK_C: tl.constexpr):
    pt, pc = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    m, ro = offs < DIM, pt * tl.cast(st, tl.int64)
    v = tl.load(xp + ro + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(op + ro + offs, (v * 0.375).to(op.dtype.element_ty), mask=m)


def _dummy_triton_attn(x):
    L, d = x.shape
    o = T.empty_like(x)
    if L > 0:
        g = (L, triton.cdiv(d, 256))
        _dummy_attn_scale_kernel[g](x, o, x.stride(0), DIM=d, BLOCK_C=256, num_warps=2)
    return o


class Ernie55MhcKernelsTest(unittest.TestCase):
    def setUp(self):
        if not T.cuda.is_available():
            self.skipTest("CUDA device required")

    def _zero_aten(self, fn, exp_k, lbl, check_cpu=True):
        pa = T.profiler.ProfilerActivity
        acts = [pa.CPU, pa.CUDA] if check_cpu else [pa.CUDA]
        T.cuda.synchronize()
        with T.profiler.profile(activities=acts, record_shapes=False) as prof:
            fn()
            T.cuda.synchronize()
        dt = T.autograd.DeviceType
        cns = [e.name for e in prof.events() if e.device_type == dt.CUDA]
        assert len(cns) == exp_k, f"{lbl}: got {cns}"
        for cn in cns:
            assert cn.startswith(("_mhc_", "_ernie_")), f"{lbl}: {cn}"
            bads = ("at::native", "aten", "memcpy", "memset", "cublas", "cutlass")
            assert not any(b in cn.lower() for b in bads), f"{lbl}: {cn}"
        if check_cpu:
            evs = [e.name for e in prof.events() if e.device_type == dt.CPU]
            bad = [n for n in evs if n.startswith("aten::") and n not in _ALLOW_CPU]
            assert bad == [], f"{lbl}: {bad}"
        return cns

    def _chk_fp8(self, pq, nrm, exp, e8m0, cols=None, stride=False):
        if not exp:
            return
        assert pq is not None
        fc, sc = pq
        L = int(nrm.shape[0])
        assert (fc.shape, sc.dtype) == (nrm.shape, T.int32 if e8m0 else _F32)
        if cols is not None:
            assert sc.shape == (L, cols)
        fr, sr = sqt.fp8_group_quant_1x128(nrm, scale_ue8m0=e8m0)
        assert T.equal(fc.view(T.uint8), fr.view(T.uint8)) and T.equal(sc, sr)
        if stride:
            assert sc.stride() == (1, ((L + 3) // 4) * 4) and sc.stride() == sr.stride()

    def _chk_cg(self, pipe, mut, ref, names, tol=None):
        [pipe() for _ in range(3)]
        T.cuda.synchronize()
        gr = T.cuda.CUDAGraph()
        with T.cuda.graph(gr):
            cap = pipe()
        T.cuda.synchronize()
        mut()
        gr.replay()
        T.cuda.synchronize()
        snaps, refs = [t.clone() for t in cap], ref()
        T.cuda.synchronize()
        for nm, rt, et in zip(names, snaps, refs):
            tol(nm, rt, et) if tol else self.assertTrue(T.equal(rt, et), f"CG {nm}")
        gr.reset()

    def test_0_zero_recompilation_across_dynamic_t(self):
        _, mp, hc, rms, av = _mk_hc(505)
        ft, b, sc, ew, rg, ts = _mk_aux(mp, 4096)
        mv, av_ = vars(_MHC), vars(_AUX)
        k0 = "_mhc_proj_sumsq_splitk_kernel _ernie_mhc_pre_epilogue_rmsnorm_kernel "
        k1 = "_ernie_mhc_post_n4_kernel _ernie_mhc_head_epilogue_rmsnorm_kernel"
        trk = {k: mv[k] for k in (k0 + k1).split()}
        trk["emb"] = av_["_ernie_embed_stream_expand_kernel"]
        trk["mm"] = av_["_ernie_multimax_kernel"]
        assert all(sf.triton_cache_size(k) == 0 for k in trk.values())

        def run(L):
            ids = T.randint(0, 4096, (L,), dtype=_I64, device=DEV)
            x = hk.ernie_embed_stream_expand(ids, ew, n=N_STR, out_dtype=_F32)
            nrm, hp, hr = hk.ernie_mhc_pre_rmsnorm(x, mp, av, hc.bias, rms.weight)
            hk.ernie_mhc_post(x, hr, hp, nrm, out=x)
            hk.ernie_mhc_head_rmsnorm(x, ft, b, sc, rms.weight)
            lg = T.randn((L, TP_VOCAB), device=DEV)
            hk.ernie_multimax(lg, rg, ts, out=lg)
            T.cuda.synchronize()

        run(3)
        c3 = {n: sf.triton_cache_size(k) for n, k in trk.items()}
        assert all(cnt > 0 for cnt in c3.values())
        for L in (19, 1, 7, 16, 32, 128, 2048):
            run(L)
            assert c3 == {n: sf.triton_cache_size(k) for n, k in trk.items()}, f"T={L}"

    def test_a1_pre_and_post_parity_fp32_and_bf16(self):
        for sd in (_F32, _BF):
            a, mp, hc, rms, av = _mk_hc(101, sd)
            b, gma = hc.bias, rms.weight
            pkw = {"norm_eps": a.norm_eps, "hc_eps": a.hc_eps, "n": N_STR, "dim": DIM}
            pkw["sinkhorn_iters"] = a.hc_sinkhorn_iters
            for i, L in enumerate((1, 7, 128, 2048)):
                g = _g(1000 + i)
                x = T.randn((L, WIDTH), device=DEV, generator=g).to(sd)
                sub = T.randn((L, DIM), dtype=_BF, device=DEV, generator=g)
                hp0, hpr, hrr = hc.compute_mappings(x)
                nref = rms(hc.aggregate(x, hp0))
                pref = hc.residual_update(hrr, x, hpr, sub)
                nc, hpc, hrc = hk.ernie_mhc_pre_rmsnorm(x, mp, av, b, gma, **pkw)
                assert float((hpc - hpr).abs().max()) <= 1e-5
                assert float((hrc - hrr).abs().max()) <= 1e-5
                assert float(hrc.min()) >= 0.0
                assert float((hrc.sum(-2) - 1.0).abs().max()) <= 2e-5
                assert float((hrc.sum(-1) - hrr.sum(-1)).abs().max()) <= 1e-5
                _ulp(nc, nref, f"pre(T={L}, {sd})")
                pc, xi = hk.ernie_mhc_post(x, hrr, hpr, sub), x.clone()
                pi = hk.ernie_mhc_post(xi, hrr, hpr, sub, out=xi)
                assert pi.data_ptr() == xi.data_ptr() and T.equal(pc, pi)
                if sd == _F32:
                    assert float((pc - pref).abs().max()) <= 1e-5
                else:
                    _ulp(pc, pref, f"post(T={L})")
            xt = T.randn((5, WIDTH), dtype=sd, device=DEV)
            r1 = hk.ernie_mhc_pre_rmsnorm(xt, hc.mapping_weight.t(), av, b, gma)
            r2 = hk.ernie_mhc_pre_rmsnorm(xt, mp, av, b, gma)
            assert all(T.equal(u, v) for u, v in zip(r1, r2))

    def test_a2_head_rmsnorm_parity_fp32_and_bf16(self):
        g = _g(202)
        ft = T.randn((WIDTH, N_STR), device=DEV, generator=g) / math.sqrt(WIDTH)
        b = T.randn(N_STR, device=DEV, generator=g) * 0.2
        sc = T.tensor([0.9], device=DEV)
        gma = (T.randn(DIM, dtype=_BF, device=DEV, generator=g) * 0.2 + 1.0).bfloat16()
        hh, fn = ErnieHcHead(ft, b, sc, dim=DIM, n=N_STR), ErnieRMSNorm(gma, eps=1e-6)
        hkw = {"norm_eps": 1e-6, "hc_eps": 1e-6, "n": N_STR, "dim": DIM}
        for sd in (_F32, _BF):
            for i, L in enumerate((1, 7, 128, 2048)):
                s3 = T.randn((L, N_STR, DIM), device=DEV, generator=_g(2000 + i)).to(sd)
                xs = s3.float()
                fl = xs.reshape(L, WIDTH)
                inv = T.rsqrt(fl.square().mean(-1, keepdim=True) + hh.eps)
                mm = (fl @ hh.weight.float().t()) * inv * hh.scale + hh.base
                yf = (xs * (T.sigmoid(mm) + hh.eps).unsqueeze(-1)).sum(-2)
                rh, ch = yf.to(sd), hh.head(s3)
                if sd == _F32:
                    assert float((ch - rh).abs().max()) <= 1e-5
                else:
                    _ulp(ch, rh, f"head(T={L}, {sd})")
                ref = fn(rh)
                c3 = hk.ernie_mhc_head_rmsnorm(s3, ft, b, sc, gma, **hkw)
                c2 = hk.ernie_mhc_head_rmsnorm(s3.view(L, WIDTH), ft, b, sc, gma, **hkw)
                assert T.equal(c3, c2)
                if sd == _F32:
                    _ulp(c3, ref, f"head_rms(T={L}, {sd})")
                else:
                    rlo, rhi = fn((yf - 5e-6).bfloat16()), fn((yf + 5e-6).bfloat16())
                    lo = T.minimum(T.minimum(ref, rlo), rhi)
                    hi = T.maximum(T.maximum(ref, rlo), rhi)
                    _ulp(c3, T.maximum(lo, T.minimum(hi, c3)), f"head_tie(T={L})")

    def test_a3_embed_stream_expand_and_multimax_parity(self):
        ew = T.randn((32768, DIM), dtype=_BF, device=DEV, generator=_g(303))
        rg = T.tensor([-12.0, 12.0, -20.0, 20.0], device=DEV)
        ts = T.tensor([-0.15, 0.12, -0.02, 0.03], device=DEV)
        ex = hk.ernie_embed_stream_expand
        for od in (_F32, _BF):
            for L in (1, 7, 128, 2048):
                ids = T.randint(0, 32768, (L,), dtype=_I64, device=DEV)
                e0 = F.embedding(ids, ew).to(od).unsqueeze(1).expand(L, N_STR, DIM)
                re = e0.reshape(L, WIDTH).contiguous()
                assert T.equal(ex(ids, ew, n=N_STR, out_dtype=od), re)
                pos = T.arange(L, dtype=_I64, device=DEV) % 4
                im, rm = ids.clone(), re.clone()
                im[pos == 0], rm[pos == 0] = -1, 0
                kw = {"n": N_STR, "out_dtype": od, "mask_pos0_positions": pos}
                assert T.equal(ex(im, ew, **kw), rm)
        for voc in (VOCAB, TP_VOCAB):
            for i, L in enumerate((1, 7, 128, 2048)):
                lg = T.randn((L, voc), device=DEV, generator=_g(4000 + i)) * 15.0
                rm, cm = multimax(lg, rg, ts), hk.ernie_multimax(lg, rg, ts)
                assert float((cm - rm).abs().max()) <= 1e-5
                li = lg.clone()
                rt = hk.ernie_multimax(li, rg, ts, out=li)
                assert rt.data_ptr() == li.data_ptr() and T.equal(rt, cm)
                del lg, rm, cm, li, rt

    def test_c_d_cudagraph_and_zero_aten_profiler(self):
        nms = ("x_post", "normed", "h_post", "h_res", "final_h", "multimax")
        for sd in (_F32, _BF):
            _, mp, hc, rms, av = _mk_hc(606, sd)
            ft, b, sc, ew, rg, ts = _mk_aux(mp)
            L = 8
            si = T.randint(0, 8192, (L,), dtype=_I64, device=DEV)
            sp = T.arange(L, dtype=_I64, device=DEV)
            ss = T.randn((L, DIM), dtype=_BF, device=DEV)
            sl = T.randn((L, VOCAB), device=DEV) * 12.0

            def pipe():
                ek = {"n": N_STR, "out_dtype": sd, "mask_pos0_positions": sp}
                xs = hk.ernie_embed_stream_expand(si, ew, **ek)
                nrm, hp, hr = hk.ernie_mhc_pre_rmsnorm(xs, mp, av, hc.bias, rms.weight)
                hk.ernie_mhc_post(xs, hr, hp, ss, out=xs)
                fh = hk.ernie_mhc_head_rmsnorm(xs, ft, b, sc, rms.weight)
                return xs, nrm, hp, hr, fh, hk.ernie_multimax(sl, rg, ts)

            def mut():
                si.copy_(T.randint(0, 8192, (L,), dtype=_I64, device=DEV))
                sp.copy_(T.tensor([2, 0, 5, 1, 0, 3, 4, 7], dtype=_I64, device=DEV))
                ss.normal_()
                sl.normal_(std=15.0)

            self._chk_cg(pipe, mut, pipe, nms)
        _, mp, hc, rms, av = _mk_hc(707)
        ft, b, sc, ew, rg, ts = _mk_aux(mp)
        L = 32
        ids = T.randint(0, 8192, (L,), dtype=_I64, device=DEV)
        pos, x = T.arange(L, dtype=_I64, device=DEV), T.randn((L, WIDTH), device=DEV)
        sub = T.randn((L, DIM), dtype=_BF, device=DEV)
        lg = T.randn((L, VOCAB), device=DEV)
        pre_fn = lambda: hk.ernie_mhc_pre_rmsnorm(x, mp, av, hc.bias, rms.weight)
        _, hp, hr = pre_fn()
        ek = {"n": N_STR, "out_dtype": _F32, "mask_pos0_positions": pos}
        f_po = lambda: hk.ernie_mhc_post(x, hr, hp, sub)
        f_hd = lambda: hk.ernie_mhc_head_rmsnorm(x, ft, b, sc, rms.weight)
        f_em = lambda: hk.ernie_embed_stream_expand(ids, ew, **ek)
        f_mm = lambda: hk.ernie_multimax(lg, rg, ts)
        cs = (("pre", 2, pre_fn), ("post", 1, f_po), ("head", 2, f_hd))
        for nm, nk, fn in cs + (("emb", 1, f_em), ("mm", 1, f_mm)):
            fn()
            self._zero_aten(fn, nk, nm)

    def test_f_g_h_emit_fp8_ue8m0_large_t4096_and_dim5120(self):
        exp = dgw.has_deep_gemm() and T.cuda.get_device_capability()[0] >= 9
        e8m0 = dgw.is_deep_gemm_e8m0_used()
        _, mp, hc, rms, av = _mk_hc(909)
        pr = hk.ernie_mhc_pre_rmsnorm
        pre = lambda u, ef=True: pr(u, mp, av, hc.bias, rms.weight, emit_fp8_ue8m0=ef)
        n0, _, _, pq0 = pre(T.empty((0, WIDTH), device=DEV))
        assert n0.shape == (0, DIM)
        if exp:
            assert pq0 is not None
            assert (pq0[0].shape, pq0[1].dtype) == ((0, DIM), T.int32 if e8m0 else _F32)
        pre(T.randn((3, WIDTH), device=DEV))
        ek = _MHC._ernie_mhc_pre_epilogue_rmsnorm_kernel
        c0 = sf.triton_cache_size(ek)
        pa = [T.profiler.ProfilerActivity.CUDA]
        for L in (1, 3, 4, 17, 64, 4096):
            x = T.randn((L, WIDTH), device=DEV)
            nrm, hp, hr, pq = pre(x)
            if L == 4096:
                hp0, hpr, hrr = hc.compute_mappings(x)
                nref = rms(hc.aggregate(x, hp0))
                assert (hp - hpr).abs().max() < 1e-5 and (hr - hrr).abs().max() < 1e-5
                with T.profiler.profile(activities=pa) as prof:
                    pre(x)
                T.cuda.synchronize()
                ok = lambda e: e.device_time_total > 0 and "at::native" in e.key
                assert not [e for e in prof.key_averages() if ok(e)]
            else:
                nref, hpr, hrr = pre(x, False)
                assert T.equal(hp, hpr) and T.equal(hr, hrr)
            _ulp(nrm, nref, f"emit_fp8 T={L}")
            self._chk_fp8(pq, nrm, exp, e8m0, stride=(L != 4096))
        assert c0 == sf.triton_cache_size(ek)
        a5, mp5, hc5, r5, av5 = _mk_hc(5120, dim=5120)
        g5 = _g(5120)
        kw5 = {"norm_eps": a5.norm_eps, "hc_eps": a5.hc_eps, "n": N_STR, "dim": 5120}
        kw5.update({"sinkhorn_iters": a5.hc_sinkhorn_iters, "emit_fp8_ue8m0": True})
        for L in (1, 7, 64):
            x = T.randn((L, N_STR * 5120), device=DEV, generator=g5)
            hp0, hpr, hrr = hc5.compute_mappings(x)
            nrm, hp, hr, pq = pr(x, mp5, av5, hc5.bias, r5.weight, **kw5)
            _ulp(nrm, r5(hc5.aggregate(x, hp0)), f"dim5120 T={L}")
            assert float((hp - hpr).abs().max()) <= 1e-5
            assert float((hr - hrr).abs().max()) <= 1e-5
            self._chk_fp8(pq, nrm, exp, e8m0, 10 if e8m0 else 40, True)

    def test_i_block_dense_and_moe_parity_fp32_and_bf16(self):
        if not dgw.has_deep_gemm():
            self.skipTest("DeepGEMM required for fused Ernie55Block parity test")
        args, dev = Ernie55Args(**json.loads(_BLK_JSON)), T.device(DEV)
        cs_ = ((0, False, "dense_mlp_l0"), (1, True, "latent_moe_l1"))
        for lid, is_moe, lbl in cs_:
            lw = sf.build_layer_weights(args, not is_moe, 310 + lid * 90, dev)
            eb = Ernie55Block(args, lw, lid, use_fused=False)
            fb = Ernie55Block(args, lw, lid, use_fused=True)
            assert (not eb.use_fused) and fb.use_fused
            for sd in (_F32, _BF):
                eb.stream_dtype = fb.stream_dtype = sd
                for i, L in enumerate((1, 7, 128, 1024)):
                    g = _g(1100 + lid * 100 + i)
                    xr = T.randn((L, WIDTH), device=DEV, generator=g).to(sd)
                    xc = xr.clone()
                    p0 = xc.data_ptr()
                    o_r = eb.forward_with_attn(xr, _dummy_triton_attn)
                    o_c = fb.forward_with_attn(xc, _dummy_triton_attn)
                    assert (o_c.dtype, o_r.dtype, o_c.data_ptr()) == (sd, sd, p0)
                    assert sf.cosine_sim(o_c, o_r) > 0.999, f"{lbl} {sd} T={L}"

    @T.inference_mode()
    def test_k_l_m_n_fused_post_pre_rmsnorm_sm103_and_strict_parity(self):
        cap = tuple(T.cuda.get_device_capability())
        exp, e8m0 = dgw.has_deep_gemm() and cap[0] >= 9, dgw.is_deep_gemm_e8m0_used()
        pr, ppr = hk.ernie_mhc_pre_rmsnorm, hk.ernie_mhc_post_pre_rmsnorm

        def verify(fx, sd, L, g, ef=True, aux=False, bmm=None, om="eager"):
            a, mp, hc, rms, av = fx
            x, sub, hr, hp = _rand_post(L, a.dim, sd, g)
            ob = T.empty_like(x)
            ac = T.empty((L, a.dim), dtype=_BF, device=DEV) if aux else None
            kw = {"out": ob, "out_dtype": sd, "norm_eps": a.norm_eps}
            kw.update({"hc_eps": a.hc_eps, "sinkhorn_iters": a.hc_sinkhorn_iters})
            kw.update({"n": N_STR, "dim": a.dim, "emit_fp8_ue8m0": ef})
            kw.update({"aux_out": ac, "next_mapping_bmm": bmm})
            res = ppr(x, hr, hp, sub, mp, av, hc.bias, rms.weight, **kw)
            fxo, fn, fhp, fhr, fpq = res if ef else (*res, None)
            if om == "fused_seq":
                xr = hk.ernie_mhc_post(x, hr, hp, sub)
                assert T.equal(fxo, xr)
                p_ = (xr, mp, av, hc.bias, rms.weight)
                rn, rhp, rhr, rpq = pr(*p_, emit_fp8_ue8m0=True)
                _ulp(fn, rn, f"pp {sd} T={L}")
                assert float((fhp - rhp).abs().max()) <= 1e-4
                assert float((fhr - rhr).abs().max()) <= 1e-4
                if rpq is not None and fpq is not None:
                    assert (fpq[0].shape, fpq[1].shape) == (rpq[0].shape, rpq[1].shape)
            else:
                st_ = om == "strict"
                fn_p = hc.residual_update if st_ else hk.ernie_mhc_post
                xr = fn_p(hr, x, hp, sub) if st_ else fn_p(x, hr, hp, sub)
                if st_ and sd == _F32:
                    assert float((fxo - xr).abs().max()) <= 1e-5
                elif st_:
                    _ulp(fxo, xr, f"post d={a.dim} T={L}")
                else:
                    assert T.equal(fxo, xr)
                src = fxo if st_ else xr
                kp, khp, khr = hc.compute_mappings(src)
                rn = rms(hc.aggregate(src, kp))
                u, fl_ = (2, 1e-4) if st_ else (1, 1e-5)
                _ulp(fn, rn, f"{om} d={a.dim} {sd} T={L}", u, fl_, not st_)
                assert float((fhp - khp).abs().max()) <= 5e-5
                assert float((fhr - khr).abs().max()) <= 5e-5
                if ef:
                    self._chk_fp8(fpq, fn, exp, e8m0)
                if ac is not None:
                    ref_a = xr.view(L, N_STR, a.dim).float().mean(1).bfloat16()
                    _ulp(ac, ref_a, f"aux {sd} T={L}")

        fx = _mk_hc(919)
        _, mp, hc, rms, av = fx
        mp_, b_, w_, e8 = mp, hc.bias, rms.weight, {"emit_fp8_ue8m0": True}
        pp = lambda x, hr, hp, y, **k: ppr(x, hr, hp, y, mp_, av, b_, w_, **e8, **k)
        for sd in (_F32, _BF):
            for L in (1, 2, 4, 8, 16, 32, 64):
                verify(fx, sd, L, _g(919 + L * 17), om="fused_seq")
        for L, scg in ((4, False), (16, False), (8, True), (64, True)):
            if scg and cap != (10, 3):
                continue
            xc, yc, hrc, hpc = _rand_post(L, DIM, _F32)
            xo = T.empty_like(xc)
            call = lambda o=xo: pp(xc, hrc, hpc, yc, out=o)[:4]
            mut = lambda: (xc.normal_(), yc.normal_())
            if scg:
                self._chk_cg(call, mut, lambda: call(None), ("x", "norm", "hp", "hr"))
            else:

                def rseq():
                    rx = hk.ernie_mhc_post(xc, hrc, hpc, yc)
                    return (rx, *pr(rx, mp_, av, b_, w_, **e8)[:3])

                def tol(nm, r, e):
                    if nm == "x":
                        assert T.equal(r, e)
                    elif nm == "norm":
                        _ulp(r, e, f"CG T={L}")

                self._chk_cg(call, mut, rseq, ("x", "norm", "hp", "hr"), tol)
        if cap == (10, 3):
            ft, b, sc, *_ = _mk_aux(mp)
            hh = ErnieHcHead(ft, b, sc, dim=DIM, n=N_STR)
            xh = T.randn((32, N_STR, DIM), device=DEV)
            hh.head(xh)
            self._zero_aten(lambda: hh.head(xh), 2, "hc_head", False)
            gsm = _g(2026)
            for sd in (_F32, _BF):
                for L in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384):
                    verify(fx, sd, L, gsm, aux=True, om="sm103")
            x4, s4, hr4, hp4 = _rand_post(4096, DIM, _F32)
            p1 = lambda: pp(x4, hr4, hp4, s4)
            p1()
            mv = vars(_MHC)
            k2 = "_ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel"
            k3 = "_ernie_mhc_pre_epilogue_rmsnorm_kernel"
            ks = (mv["_ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel"], mv[k2], mv[k3])
            cb = tuple(sf.triton_cache_size(k) for k in ks)
            ev = self._zero_aten(p1, 2, "SM103 P1", False)
            assert any(k2 in n for n in ev) and any(k3 in n for n in ev)
            for td in (2, 5, 7, 17, 33, 65, 129, 255, 1025, 4097, 8193):
                xd, sd_, hrd, hpd = _rand_post(td, DIM, _F32)
                pp(xd, hrd, hpd, sd_)
            assert cb == tuple(sf.triton_cache_size(k) for k in ks)
        prev = T.backends.cuda.matmul.allow_tf32
        T.backends.cuda.matmul.allow_tf32 = False
        try:
            for dim in (2048, 4096):
                for sd in (_F32, _BF):
                    pfx = _mk_hc(101 + dim, sd, dim)
                    m_ = pfx[1]
                    pbmm = hk.pack_ernie_hc_mapping_bmm(m_) if m_.is_cuda else None
                    for ef in (False, True):
                        for L in (1, 7, 8, 32, 56, 64, 128, 1024, 8192, 16384):
                            g = _g(2026 + L + dim)
                            verify(pfx, sd, L, g, ef, False, pbmm, "strict")
        finally:
            T.backends.cuda.matmul.allow_tf32 = prev


if __name__ == "__main__":
    unittest.main()
