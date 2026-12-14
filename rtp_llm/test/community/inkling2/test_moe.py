"""Unit tests for Inkling-2 Mixed NVFP4 + MXFP8 Sparse MoE with SiTU (SM103 Blackwell)."""

from __future__ import annotations

import unittest

import torch
from rtp_llm.models_py.modules.inkling2 import moe as mm
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    BF16,
    FP8,
    assert_cudagraph_replay,
    bf16,
    cos_sim,
    f32,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    make_synthetic_mxfp8_weights as mk_mx,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    make_synthetic_nvfp4_weights as mk_nv,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import unit_rms_input


def _mk_kw(
    sc, et, el, h, it, dev, *, er=0, es=1, s13=0.03, s2=0.03, sd=100, gw=None, gb=None
):
    gw = bf16((et, h), dev, 0.04) if gw is None else gw
    gb = f32((et,), dev, 0.05) if gb is None else gb
    ks = "scheme gate_weight gate_bias ep_rank ep_size"
    base = dict(zip(ks.split(), [sc, gw, gb, er, es]))
    if sc == "nvfp4":
        p13 = mk_nv(el, 2 * it, h, dev, std=s13, seed=sd)
        p2 = mk_nv(el, h, it, dev, std=s2, seed=sd + 1)
        nk = "w13_weight w13_scale w13_amax w13_denom w2_weight w2_scale w2_amax w2_denom"
        base.update(zip(nk.split(), (*p13, *p2)))
    else:
        p13 = mk_mx(el, 2 * it, h, dev, std=s13, seed=sd)
        p2 = mk_mx(el, h, it, dev, std=s2, seed=sd + 1)
        base.update(zip("w13_weight w13_scale w2_weight w2_scale".split(), (*p13, *p2)))
    return base


def _run_parity(dev, nm, sc, ne, es, er, h, it, tc, cq, cb):
    kw = _mk_kw(
        sc,
        ne,
        ne // es,
        h,
        it,
        dev,
        er=er,
        es=es,
        s13=h**-0.5,
        s2=it**-0.5,
        sd=101 if sc == "nvfp4" else 303,
    )
    moe = mm.Inkling2SparseMoe(**kw)
    if torch.cuda.get_device_capability(dev)[0] == 10:
        assert moe._backend == f"flashinfer_{sc}"
    for t in tc:
        x = unit_rms_input(t, h, dev, seed=1000 + t)
        out = moe(x, reduce_output=False)
        assert (out.shape, out.dtype) == (x.shape, x.dtype) and torch.isfinite(
            out
        ).all()
        rq = mm.inkling2_moe_reference(x, quantize_activations=True, **kw)
        rb = mm.inkling2_moe_reference(x, quantize_activations=False, **kw)
        if rq.float().norm().item() == 0.0:
            assert out.float().abs().max().item() == 0.0
        else:
            assert cos_sim(out, rq) > cq and cos_sim(out, rb) > cb, f"{nm} T={t}"


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2SparseMoe(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")
        torch.manual_seed(1234)

    def test_swizzle_roundtrip(self) -> None:
        for sh in ((4, 130, 144), (8, 256, 72), (2, 17, 6)):
            sf = (torch.rand(sh, device=self.device) * 100.0 + 1.0).to(FP8)
            sw = mm.swizzle_blackwell_block_scale(sf)
            rt = mm.unswizzle_blackwell_block_scale(sw, sh[1], sh[2])
            assert torch.equal(sf.view(torch.uint8), rt.view(torch.uint8))

    def test_situ_exact_parity_uncapped_sigmoid(self) -> None:
        g = torch.tensor(
            [-20.0, -8.0, -4.0, -1.0, 0.0, 1.0, 4.0, 8.0, 20.0], device=self.device
        )
        u = torch.tensor(
            [-50.0, -10.0, -1.0, 0.5, 0.0, 2.0, 10.0, 25.0, 60.0], device=self.device
        )
        got = mm.inkling2_situ_reference(
            torch.stack((g, u), -1).reshape(1, -1), gate_softcap=4.0, up_softcap=25.0
        )
        gt, ut = 4.0 * torch.tanh(g / 4.0), 25.0 * torch.tanh(u / 25.0)
        exp, bad = gt * torch.sigmoid(g) * ut, gt * torch.sigmoid(gt) * ut
        assert (got.squeeze(0) - exp).abs().max().item() < 1e-6
        assert (exp - bad).abs().max().item() > 0.5

    def test_mini_nvfp4_parity(self) -> None:
        _run_parity(
            self.device,
            "Mini-NVFP4",
            "nvfp4",
            128,
            1,
            0,
            2304,
            1152,
            (1, 4, 16, 64, 512),
            0.9985,
            0.985,
        )

    def test_mini_mxfp8_parity(self) -> None:
        _run_parity(
            self.device,
            "Mini-MXFP8",
            "mxfp8",
            128,
            1,
            0,
            2304,
            1152,
            (1, 4, 16, 64, 512),
            0.9995,
            0.998,
        )

    def test_small_ep8_nvfp4_parity(self) -> None:
        _run_parity(
            self.device,
            "Small-EP8-NVFP4",
            "nvfp4",
            384,
            8,
            3,
            4608,
            2304,
            (1, 4, 16, 64, 512),
            0.9985,
            0.985,
        )

    def test_small_ep8_mxfp8_parity(self) -> None:
        _run_parity(
            self.device,
            "Small-EP8-MXFP8",
            "mxfp8",
            384,
            8,
            5,
            4608,
            2304,
            (1, 4, 16, 64, 512),
            0.9995,
            0.998,
        )

    def test_ep_sharding_sum_matches_ep1(self) -> None:
        dev, et, es, h, it = self.device, 32, 4, 1024, 512
        el, gw, gb = et // es, bf16((et, h), dev, 0.05), f32((et,), dev, 0.05)
        sh_k = set("w13_weight w13_scale w13_amax w2_weight w2_scale w2_amax".split())
        for sc, sd in (("nvfp4", 11), ("mxfp8", 13)):
            fkw = _mk_kw(sc, et, et, h, it, dev, sd=sd, gw=gw, gb=gb)
            m1 = mm.Inkling2SparseMoe(**fkw)
            ranks = []
            for r in range(es):
                sl = slice(r * el, (r + 1) * el)
                rkw = {k: (v[sl] if k in sh_k else v) for k, v in fkw.items()}
                rkw["ep_rank"], rkw["ep_size"] = r, es
                ranks.append(mm.Inkling2SparseMoe(**rkw))
            for t in (1, 16):
                x = unit_rms_input(t, h, dev, seed=500 + t)
                o1 = m1(x, reduce_output=False)
                os_ = sum(m(x, reduce_output=False).float() for m in ranks).to(BF16)
                assert cos_sim(o1, os_) > 0.99999

    def test_edge_cases_empty_zeros_3d_and_dict_ctor(self) -> None:
        dev, e, h, it = self.device, 16, 256, 128
        kw = _mk_kw("nvfp4", e, e, h, it, dev, s13=0.05, s2=0.05, sd=77)
        lw = {k: v for k, v in kw.items() if k not in ("scheme", "ep_rank", "ep_size")}
        moe = mm.Inkling2SparseMoe.from_layer_weights(lw)
        assert tuple(moe(torch.empty((0, h), dtype=BF16, device=dev)).shape) == (0, h)
        zo = moe(torch.zeros((4, h), dtype=BF16, device=dev))
        assert torch.isfinite(zo).all() and zo.abs().max().item() == 0.0
        x3 = unit_rms_input(6, h, dev, seed=88).view(2, 3, h)
        assert tuple(moe(x3).shape) == (2, 3, h)

    def test_cuda_graph_capture_and_10_replays(self) -> None:
        dev, e, h, it = self.device, 128, 2304, 1152
        gw, gb = bf16((e, h), dev, 0.04), f32((e,), dev, 0.05)
        for sc, sd in (("nvfp4", 901), ("mxfp8", 903)):
            moe = mm.Inkling2SparseMoe(
                **_mk_kw(sc, e, e, h, it, dev, s13=0.02, sd=sd, gw=gw, gb=gb)
            )
            for t in (1, 8):
                sx, box = unit_rms_input(t, h, dev, seed=2000 + t), [None]
                step = lambda m=moe, x=sx, b=box: b.__setitem__(0, m(x))

                def mut(s, x=sx, tk=t):
                    lx = unit_rms_input(tk, h, dev, seed=3000 + s * 17 + tk)
                    x.copy_((lx.float() * (0.25 + 0.5 * (s % 5))).to(BF16))

                assert_cudagraph_replay(
                    step,
                    mut,
                    lambda b=box: (b[0],),
                    eager_fn=lambda _s, m=moe, x=sx: (m(x.clone()),),
                    label=f"MoE-{sc}-T{t}",
                )

    def test_multi_cuda_graph_isolation_and_small_2d_pdl(self) -> None:
        dev, et, es, h, it = self.device, 384, 8, 4608, 2304
        kw = _mk_kw("nvfp4", et, et // es, h, it, dev, es=es, s13=0.02, s2=0.02, sd=951)
        ms = mm.Inkling2SparseMoe(**kw)
        x1, x8 = unit_rms_input(1, h, dev, 4101), unit_rms_input(8, h, dev, 4108)
        for _ in range(3):
            ms(x1, reduce_output=False), ms(x8, reduce_output=False)
        torch.cuda.synchronize()
        g1, g8 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            y1 = ms(x1, reduce_output=False)
        with torch.cuda.graph(g8):
            y8 = ms(x8, reduce_output=False)
        torch.cuda.synchronize()
        for s in range(10):
            l1, l8 = unit_rms_input(1, h, dev, 4200 + s), unit_rms_input(
                8, h, dev, 4300 + s
            )
            x1.copy_(l1), x8.copy_(l8)
            g1.replay(), g8.replay(), torch.cuda.synchronize()
            e1, e8 = ms(l1, reduce_output=False), ms(l8, reduce_output=False)
            torch.cuda.synchronize()
            assert (y1.float() - e1.float()).abs().max().item() == 0.0
            assert (y8.float() - e8.float()).abs().max().item() == 0.0

    def test_prefill_t128_zero_sync_and_non_contiguous_input(self) -> None:
        dev, e, h, it = self.device, 64, 1024, 512
        gw, gb = bf16((e, h), dev, 0.04), f32((e,), dev, 0.05)
        for sc, sd in (("nvfp4", 961), ("mxfp8", 963)):
            kw = _mk_kw(sc, e, e, h, it, dev, sd=sd, gw=gw, gb=gb)
            moe = mm.Inkling2SparseMoe(**kw)
            x128 = unit_rms_input(128, h, dev, 970)
            ref = mm.inkling2_moe_reference(x128, quantize_activations=True, **kw)
            assert cos_sim(moe(x128), ref) > 0.9985
            xs = unit_rms_input(32, h, dev, 971)[::2]
            assert not xs.is_contiguous()
            assert (
                moe(xs).float() - moe(xs.contiguous()).float()
            ).abs().max().item() == 0.0

    def test_prefill_chunked_and_64k_int64_safety(self) -> None:
        dev, e, el, h, it = self.device, 128, 64, 2304, 1152
        gw, gb = bf16((e, h), dev, 0.04), f32((e,), dev, 0.05)
        for sc, sd in (("nvfp4", 981), ("mxfp8", 983)):
            kw = _mk_kw(sc, e, el, h, it, dev, es=2, sd=sd, gw=gw, gb=gb)
            moe = mm.Inkling2SparseMoe(**kw)
            xc = unit_rms_input(5000, h, dev, 990)
            ref = mm.inkling2_moe_reference(xc, quantize_activations=True, **kw)
            assert cos_sim(moe(xc, reduce_output=False), ref) > 0.9985
            x64 = unit_rms_input(1, h, dev, 991).expand(65536, h).contiguous()
            y64 = moe(x64, reduce_output=False)
            torch.cuda.synchronize()
            assert tuple(y64.shape) == (65536, h) and torch.isfinite(y64).all()
            del moe, xc, ref, x64, y64
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
