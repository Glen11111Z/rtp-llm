"""Unit tests and CUDA Graph verification for Inkling-2 AttnRes & MessageGate."""

from __future__ import annotations

import itertools
import unittest

import torch
import torch.nn as nn
from rtp_llm.models_py.modules.inkling2 import attn_res as ar
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    BF16,
    F32,
    assert_cudagraph_replay,
    bf16,
    cos_sim,
    error_metrics,
    f32,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    ref_block_attn_res as r_bar,
)
from rtp_llm.test.community.inkling2.inkling2_test_helpers import (
    ref_message_gate as r_mg,
)


def _init_gate(H, dev, *, gate_rank=64, down_dtype=BF16):
    g = ar.MessageGate(H, gate_rank=gate_rank, down_dtype=down_dtype).to(dev)
    nn.init.normal_(g.down_weight, std=0.05)
    nn.init.normal_(g.forget_weight, std=0.1)
    nn.init.normal_(g.gain_weight, std=0.1)
    return g


def _run_loop_parity(dev):
    T, H, nl, bs, ls, le, np_ = 16, 2304, 24, 6, 6, 18, 3
    emb = bf16((T, H), dev)
    am = nn.ModuleList(
        [
            ar.BlockAttentionResidual(H, 1 if i % 6 != 5 else 3).to(dev)
            for i in range(nl)
        ]
    )
    mm = nn.ModuleList([ar.BlockAttentionResidual(H, 1).to(dev) for _ in range(nl)])
    fr = ar.BlockAttentionResidual(H, 1).to(dev)
    mr = ar.MessageAttentionResidual(le - ls, H).to(dev)
    [nn.init.normal_(m.query, std=0.2) for m in (*am, *mm, fr, mr)]
    gen = torch.Generator(device=dev).manual_seed(123)
    mk_o = lambda: {
        (p, l): bf16((T, H), dev, 0.1, gen)
        for p, l in itertools.product(range(np_), range(nl))
    }
    a_o, m_o = mk_o(), mk_o()
    st = ar.Inkling2AttnResState(
        emb,
        max_blocks=9,
        n_layers_per_block=bs,
        state_dtype=F32,
        enable_loop_buffers=True,
    )
    gt, rt, hr, br = [], [], emb.float(), emb.new_zeros(0, T, H, dtype=F32)
    cat = lambda b, h: torch.cat([b, h.unsqueeze(0)], dim=0)

    def step(li, pi, pf=None, pb=None, ph=None, lli=None):
        nonlocal hr, br
        if li > 0:
            gt.append(am[li](st.active_states))
            rt.append(r_bar(cat(br, hr), am[li].query))
        if pf is not None:
            gt.append(mr(pf, lli))
            rt.append(r_bar(cat(pb, ph), mr.query[lli]))
        ao = a_o[(pi, li)]
        if st.is_block_boundary(li):
            st.commit_block().copy_(ao)
            br, hr = cat(br, hr), ao.float()
        else:
            st.partial.add_(ao)
            hr = hr + ao.float()
        gt.append(mm[li](st.active_states))
        rt.append(r_bar(cat(br, hr), mm[li].query))
        mo = m_o[(pi, li)]
        st.add_mlp_output(mo)
        hr = hr + mo.float()

    [step(l, 0) for l in range(ls)]
    st.save_snapshot()
    pre_h, pre_b = hr.clone(), br.clone()
    npre = pre_b.shape[0]
    [step(l, 0) for l in range(ls, le)]
    for p in range(1, np_):
        pf = st.restore_snapshot(save_prev_pass=True, skip_first_loop_block=1)
        assert pf.shape[0] == 2
        pb, ph = br[npre + 1 :].clone(), hr.clone()
        hr, br = pre_h.clone(), pre_b.clone()
        [step(l, p, pf, pb, ph, idx) for idx, l in enumerate(range(ls, le))]
    [step(l, 0) for l in range(le, nl)]
    gf, rf = fr(st.active_states), r_bar(cat(br, hr), fr.query)
    assert st.active_states.shape[0] == 5 and len(gt) == len(rt)
    assert all(error_metrics(a, b)[0] < 2e-4 for a, b in zip(gt, rt))
    fe, fc, _ = error_metrics(gf, rf)
    assert fe < 2e-4 and fc > 0.999999


class TestInkling2AttnRes(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_fused_attn_res_parity_sweep(self) -> None:
        dev, far = self.device, ar.fused_attn_res_rmsnorm
        for H, Q in itertools.product((2304, 4608), (1, 3, 4)):
            qs, nw = f32((Q, H), dev, 0.5), bf16((Q, H), dev, 0.2) + 1.0
            for T in (1, 7, 128, 2048):
                for M in range(1, 10) if T == 7 else (1, 3, 9):
                    sf = f32((M, T, H), dev)
                    assert error_metrics(far(sf, qs), r_bar(sf, qs))[0] < 2e-4
                    gb = far(sf, qs, nw)
                    assert gb.dtype == BF16 and cos_sim(gb, r_bar(sf, qs, nw)) > 0.99999
                    if T == 7:
                        sb = sf.to(BF16)
                        assert cos_sim(far(sb, qs, nw), r_bar(sb, qs, nw)) > 0.99999

    def test_edge_cases_and_chunked_path(self) -> None:
        dev, far = self.device, ar.fused_attn_res_rmsnorm
        o0 = far(torch.empty(3, 0, 2304, device=dev), f32((3, 2304), dev))
        assert tuple(o0.shape) == (3, 0, 2304)
        sz, q, nw = (
            f32((4, 5, 2304), dev),
            f32((3, 2304), dev),
            torch.ones(3, 2304, dtype=BF16, device=dev),
        )
        sz[1].zero_()
        g = far(sz, q, nw)
        assert not torch.isnan(g).any() and cos_sim(g, r_bar(sz, q, nw)) > 0.99999
        s, q1 = f32((5, 8, 2304), dev), f32((2304,), dev)
        assert (
            error_metrics(
                far(s, q1, normalize_values=False), r_bar(s, q1, normalize_values=False)
            )[0]
            < 2e-4
        )
        for H, Q, wn in ((4608, 4, 0), (9216, 3, 1), (9216, 1, 0), (1000, 3, 1)):
            st, qu = f32((6, 11, H), dev), f32((Q, H), dev, 0.3)
            nwt = bf16((Q, H), dev, 0.2) + 1.0 if wn else None
            ma, cos, _ = error_metrics(far(st, qu, nwt), r_bar(st, qu, nwt))
            assert (cos > 0.99999) if wn else (ma < 2e-4)

    def test_state_and_loop_snapshot_parity(self) -> None:
        _run_loop_parity(self.device)

    def test_message_gate_parity(self) -> None:
        dev = self.device
        for H, dt in itertools.product((2304, 4608), (F32, BF16)):
            nw, gate = bf16((H,), dev, 0.2) + 1.0, _init_gate(H, dev, down_dtype=dt)
            for packed in (False, True):
                if packed:
                    gate.pack_weights()
                for T in (0, 1, 7, 16, 128, 2048):
                    h, m = f32((T, H), dev), f32((T, H), dev)
                    rw = (gate.down_weight, gate.forget_weight, gate.gain_weight)
                    err, cos, _ = error_metrics(gate(h, m), r_mg(h, m, *rw))
                    if dt == F32:
                        assert err < 2e-4
                    elif T > 0:
                        gn = gate(h, m, norm_weight=nw)
                        rn = r_mg(h, m, *rw, norm_weight=nw)
                        assert (
                            cos > 0.99999
                            and gn.dtype == BF16
                            and cos_sim(gn, rn) > 0.99999
                        )

    def test_cuda_graph_capture_and_10_replays(self) -> None:
        dev, T, H = self.device, 7, 2304
        emb = bf16((T, H), dev)
        bufs = [bf16((T, H), dev, 0.1) for _ in range(4)]
        ao0, mo0, ao1, mo1 = bufs
        st = ar.Inkling2AttnResState(
            emb,
            max_blocks=9,
            n_layers_per_block=1,
            state_dtype=F32,
            enable_loop_buffers=True,
        )
        br3 = ar.BlockAttentionResidual(H, num_queries=3).to(dev)
        mr, gate = ar.MessageAttentionResidual(2, H).to(dev), _init_gate(H, dev)
        nn.init.normal_(br3.query, std=0.2)
        nn.init.normal_(mr.query, std=0.2)
        gate.pack_weights()
        nw3, nw1 = bf16((3, H), dev, 0.2) + 1.0, bf16((H,), dev, 0.2) + 1.0
        oa = torch.empty(3, T, H, device=dev, dtype=BF16)
        om = torch.empty(4, T, H, device=dev, dtype=F32)
        og = torch.empty(T, H, device=dev, dtype=BF16)

        def step():
            st.reset(emb)
            st.save_snapshot()
            st.commit_block().copy_(ao0)
            st.add_mlp_output(mo0)
            st.commit_block().copy_(ao1)
            st.add_mlp_output(mo1)
            pv = st.restore_snapshot(save_prev_pass=True, skip_first_loop_block=1)
            mr(pv, 0, out=om)
            st.commit_block().copy_(ao0)
            br3(st.active_states, norm_weights=nw3, out=oa)
            gate(oa[0].float(), om[0], norm_weight=nw1, out=og)

        def mutate(r):
            g = torch.Generator(device=dev).manual_seed(1000 + r)
            emb.copy_(bf16((T, H), dev, 1.0, g))
            [b.copy_(bf16((T, H), dev, 0.1, g)) for b in bufs]

        assert_cudagraph_replay(step, mutate, lambda: (oa, om, og), label="AttnRes")

    def test_m1_fast_path_and_batched_message_gate(self) -> None:
        dev, far = self.device, ar.fused_attn_res_rmsnorm
        for H, Q, nv in itertools.product((512, 2304, 4608), (1, 3, 4), (True, False)):
            st, q, nw = (
                f32((1, 37, H), dev),
                f32((Q, H), dev, 0.3),
                bf16((Q, H), dev, 0.2) + 1.0,
            )
            g_b = far(st, q, nw, normalize_values=nv, out_dtype=BF16)
            assert cos_sim(g_b, r_bar(st, q, nw, normalize_values=nv)) > 0.99999
            g_f = far(st, q, None, normalize_values=nv)
            assert (
                g_f - r_bar(st, q, None, normalize_values=nv)
            ).abs().max().item() < 2e-5
        H, T = 2304, 9
        emb = bf16((T, H), dev)
        so = ar.Inkling2AttnResState(
            emb,
            max_blocks=9,
            n_layers_per_block=2,
            state_dtype=F32,
            enable_loop_buffers=True,
        )
        sr = ar.Inkling2AttnResState(
            emb,
            max_blocks=9,
            n_layers_per_block=2,
            state_dtype=F32,
            enable_loop_buffers=True,
        )
        so.save_snapshot(skip_partial_copy=True)
        sr.save_snapshot(skip_partial_copy=False)
        for p in range(3):
            if p > 0:
                po = so.restore_snapshot(
                    save_prev_pass=True, skip_first_loop_block=1, restore_partial=False
                )
                pr = sr.restore_snapshot(
                    save_prev_pass=True, skip_first_loop_block=1, restore_partial=True
                )
                assert torch.equal(po, pr)
            a0, m0 = f32((T, H), dev, 0.1), f32((T, H), dev, 0.1)
            so.commit_block().copy_(a0)
            so.partial.add_(m0)
            sr.commit_block().copy_(a0)
            sr.add_mlp_output(m0)
            assert torch.equal(so.active_states, sr.active_states)
        Q, R = 3, 64
        for dt in (BF16, F32):
            gs = [_init_gate(H, dev, gate_rank=R, down_dtype=dt) for _ in range(Q)]
            [g.pack_weights() for g in gs]
            down_t = (
                torch.stack([g.down_weight.data for g in gs])
                .transpose(1, 2)
                .contiguous()
            )
            fg_p = torch.stack([g._fg_weight_packed for g in gs]).contiguous()
            nw3 = bf16((Q, H), dev, 0.2) + 1.0
            for tc in (1, 7, 128):
                h1, h3, m3 = (
                    f32((tc, H), dev),
                    f32((Q, tc, H), dev),
                    f32((Q, tc, H), dev),
                )
                for hi, nwi, sh in ((h1, nw3[0], True), (h3, nw3, False)):
                    gb = ar.fused_message_gate_batched(
                        hi, m3, down_t, fg_p, norm_weights=nwi, out_dtype=BF16
                    )
                    rb = torch.stack(
                        [
                            r_mg(
                                hi if sh else hi[q],
                                m3[q],
                                gs[q].down_weight,
                                gs[q].forget_weight,
                                gs[q].gain_weight,
                                norm_weight=nwi if sh else nwi[q],
                            ).to(BF16)
                            for q in range(Q)
                        ]
                    )
                    assert cos_sim(gb, rb) > 0.99998


if __name__ == "__main__":
    unittest.main()
