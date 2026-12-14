"""UT + perf sweep for ``rtp_llm_ops.dsv4_top_k_per_row_prefill``."""

from __future__ import annotations

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import (
    bench_cuda_ms,
    has_rtp_op,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops

_HAS_OP = has_rtp_op("dsv4_top_k_per_row_prefill")
_HAS_FAST_TOPK = has_rtp_op("fast_topk_v2_variable")


def _make(num_rows: int, max_T: int, lens, *, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(num_rows, max_T, device="cuda", generator=g),
        torch.zeros(num_rows, dtype=torch.int32, device="cuda"),
        torch.tensor(list(lens), dtype=torch.int32, device="cuda"),
    )


def _run(
    logits,
    rs,
    re,
    K,
    *,
    force_radix_sort: bool = False,
    row_indices=None,
    num_rows: int | None = None,
    init_val: int = -1,
):
    total_rows = logits.size(0)
    n_launch = total_rows if num_rows is None else num_rows
    out = torch.full((total_rows, K), init_val, dtype=torch.int32, device=logits.device)
    rtp_llm_ops.dsv4_top_k_per_row_prefill(
        logits,
        rs,
        re,
        out,
        n_launch,
        logits.stride(0),
        logits.stride(1),
        K,
        force_radix_sort,
        row_indices,
    )
    return out


def _assert_row_equiv(out_row, logits_row, s: int, e: int, K: int, *, tag: str):
    keep = min(K, max(0, e - s))
    assert (out_row[keep:] == -1).all(), f"{tag}: pad not -1"
    valid = out_row[:keep].tolist()
    assert -1 not in valid and len(set(valid)) == len(valid), f"{tag}: bad indices"
    if keep == 0:
        return
    ref_vals, ref_idx = logits_row[s:e].topk(keep, dim=-1)
    if set(valid) != set(ref_idx.tolist()):
        kv = logits_row[s:e].cpu()[valid].sort(descending=True).values
        torch.testing.assert_close(
            kv, ref_vals.cpu().sort(descending=True).values, atol=0.0, rtol=0.0
        )


def _assert_equiv(out, logits, rs, re, K, *, tag: str):
    out_h, rs_h, re_h = out.cpu(), rs.cpu().tolist(), re.cpu().tolist()
    for r, (s, e) in enumerate(zip(rs_h, re_h)):
        _assert_row_equiv(out_h[r], logits[r], s, e, K, tag=f"{tag}: row {r}")


def _assert_raises_runtime(fn, substr: str):
    try:
        fn()
    except RuntimeError as exc:
        assert substr in str(exc), f"expected {substr!r} in {exc}"
        return
    raise AssertionError(f"expected RuntimeError containing {substr!r}")


def test_strided_windows_fast_topk_and_relu_ties():
    starts, lengths = [1, 7, 23, 61, 127, 255], [1024, 65, 64, 7, 1, 0]
    rs = torch.tensor(starts, dtype=torch.int32, device="cuda")
    re = rs + torch.tensor(lengths, dtype=torch.int32, device="cuda")
    logits = torch.full((len(starts), 4096), 1e6, device="cuda")[:, ::2]
    g = torch.Generator(device="cuda").manual_seed(43)
    for row, (s, ln) in enumerate(zip(starts, lengths)):
        logits[row, s : s + ln] = torch.randn(ln, device="cuda", generator=g)
    for fr in (False, True):
        _assert_equiv(
            _run(logits, rs, re, 64, force_radix_sort=fr),
            logits,
            rs,
            re,
            64,
            tag=f"strided fr={fr}",
        )

    assert _HAS_FAST_TOPK, "rtp_llm_ops.fast_topk_v2_variable must be built"
    f_rs = torch.tensor([0, 17, 256, 2048], dtype=torch.int32, device="cuda")
    f_lens = torch.tensor([1536, 1200, 2048, 64], dtype=torch.int32, device="cuda")
    f_re = f_rs + f_lens
    f_lg = torch.randn(
        4,
        int(f_re.max().item()),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(42),
    )
    for K in (512, 1024):
        out_f = torch.full((4, K), -1, dtype=torch.int32, device="cuda")
        rtp_llm_ops.fast_topk_v2_variable(f_lg, out_f, f_lens, f_rs, K)
        _assert_equiv(out_f, f_lg, f_rs, f_re, K, tag=f"fast_topk K={K}")

    N, T, K = 16, 10240, 2048
    g77 = torch.Generator(device="cuda").manual_seed(77)
    lg_t = torch.zeros((N, T), device="cuda", dtype=torch.float32)
    lg_t[:, ::5] = torch.randn((N, T // 5), device="cuda", generator=g77).clamp_min(0.0)
    lg_t[0, 3000:6000] = -0.0
    lg_t[1, :5000] = -0.0
    lg_t[1, 5000:5200] = 1e-8
    lg_t[2, :4000] = float("-inf")
    lg_t[3, :3500] = 1.0
    lg_t[3, 3500:3600] = 1.1
    lg_t[4, :3000] = 1.0 + torch.arange(3000, device="cuda", dtype=torch.float32) * 1e-7
    rs_t, re_t = torch.zeros(N, dtype=torch.int32, device="cuda"), torch.full(
        (N,), T, dtype=torch.int32, device="cuda"
    )
    re_t[-1] = 1234
    for fr in (False, True):
        _assert_equiv(
            _run(lg_t, rs_t, re_t, K, force_radix_sort=fr),
            lg_t,
            rs_t,
            re_t,
            K,
            tag=f"relu ties fr={fr}",
        )

    strided = torch.full((4, 16384), 1e6, device="cuda", dtype=torch.float32)[:, ::2]
    strided.zero_()
    strided[:, 10:1510] = torch.randn((4, 1500), device="cuda", generator=g77).relu()
    srs, sre = torch.full((4,), 10, dtype=torch.int32, device="cuda"), torch.full(
        (4,), 6010, dtype=torch.int32, device="cuda"
    )
    for fr in (False, True):
        _assert_equiv(
            _run(strided, srs, sre, 2048, force_radix_sort=fr),
            strided,
            srs,
            sre,
            2048,
            tag=f"strided relu fr={fr}",
        )


def test_row_indices_mapping_subset_and_validation():
    starts = [0, 3, 10, 7, 1, 15, 0, 31, 4, 2]
    lens = [16, 4096, 0, 512, 8192, 64, 2048, 128, 300, 1024]
    n_rows, max_t, k = len(lens), max(s + ln for s, ln in zip(starts, lens)) + 8, 64
    g = torch.Generator(device="cuda").manual_seed(91)
    logits = torch.randn(n_rows, max_t, device="cuda", generator=g)
    rs = torch.tensor(starts, dtype=torch.int32, device="cuda")
    re = rs + torch.tensor(lens, dtype=torch.int32, device="cuda")
    desc = torch.argsort(re - rs, descending=True).to(torch.int32).contiguous()
    shuf = torch.tensor(
        [5, 0, 9, 2, 7, 1, 8, 4, 6, 3], dtype=torch.int32, device="cuda"
    )

    for fr in (False, True):
        for name, row_idx in (("desc", desc), ("shuf", shuf)):
            out = _run(logits, rs, re, k, force_radix_sort=fr, row_indices=row_idx)
            _assert_equiv(out, logits, rs, re, k, tag=f"row_indices={name} fr={fr}")

    # Partial subset: num_rows < logits.size(0); unselected rows must keep sentinel.
    total_rows = 12
    sub_lens = [1024, 0, 512, 16, 2048, 300, 4096, 64, 900, 7, 1500, 256]
    lg_sub, rs_sub, re_sub = _make(total_rows, 4096, sub_lens, seed=92)
    subset = [10, 3, 7, 1, 9, 0]
    sub_t = torch.tensor(subset, dtype=torch.int32, device="cuda")
    sub_set = set(subset)
    for fr in (False, True):
        out_sub = _run(
            lg_sub,
            rs_sub,
            re_sub,
            k,
            force_radix_sort=fr,
            row_indices=sub_t,
            num_rows=len(subset),
            init_val=-7,
        )
        out_h = out_sub.cpu()
        rs_h, re_h = rs_sub.cpu().tolist(), re_sub.cpu().tolist()
        for r in range(total_rows):
            if r in sub_set:
                _assert_row_equiv(
                    out_h[r],
                    lg_sub[r],
                    rs_h[r],
                    re_h[r],
                    k,
                    tag=f"subset r={r} fr={fr}",
                )
            else:
                assert (out_h[r] == -7).all(), f"unselected row {r} mutated (fr={fr})"

    # Invalid row_indices TORCH_CHECK validation.
    out_v = torch.full((n_rows, k), -1, dtype=torch.int32, device="cuda")
    call = lambda ri, nr=n_rows: rtp_llm_ops.dsv4_top_k_per_row_prefill(
        logits, rs, re, out_v, nr, logits.stride(0), logits.stride(1), k, False, ri
    )
    bad_cases = (
        (torch.arange(n_rows, dtype=torch.int64, device="cuda"), "int32"),
        (torch.arange(2 * n_rows, dtype=torch.int32, device="cuda")[::2], "contiguous"),
        (torch.arange(n_rows - 1, dtype=torch.int32, device="cuda"), "row_indices"),
        (torch.arange(n_rows, dtype=torch.int32, device="cuda").view(2, -1), "1D"),
        (torch.arange(n_rows, dtype=torch.int32), "CUDA"),
    )
    for bad_ri, msg in bad_cases:
        _assert_raises_runtime(lambda ri=bad_ri: call(ri), msg)


def _run_fast_topk(logits, starts, ends, K):
    lengths = (ends - starts).clamp_min(0)
    out = torch.full((logits.size(0), K), -1, dtype=torch.int32, device=logits.device)
    rtp_llm_ops.fast_topk_v2_variable(logits, out, lengths, starts, K)
    return out


def test_fast_topk_stable_cutoff_ties_and_output_order():
    """Repeated scores must select the same keys in the same reduction order."""
    from rtp_llm.models_py.kernels.cuda.fast_topk import (
        fast_topk_transform_fused,
        fast_topk_transform_ragged_fused,
    )

    for K, width in ((512, 526), (1024, 4096), (2048, 2384), (2048, 65536)):
        starts = torch.tensor(
            [0, 7, 13, 0, 3, 11, 5, 9], device="cuda", dtype=torch.int32
        )
        lengths = torch.tensor(
            [width, width, K - 1, 0, width, width, width, width],
            device="cuda",
            dtype=torch.int32,
        )
        ends = starts + lengths
        logits = torch.full((8, width + 16), 1e6, device="cuda")
        for row, (start, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
            scores = torch.ones(length, device="cuda")
            if row == 1:
                scores = (torch.arange(length, device="cuda") % 7).float() - 3
            if row == 5:
                scores = (
                    1.001 + (torch.arange(length, device="cuda") % 128).float() * 1e-6
                )
            if row == 4:
                scores.zero_()
                scores[::2] = -0.0
            if row in (6, 7):
                bits = torch.arange(length, device="cuda", dtype=torch.int32) % 128 + 1
                if row == 7:
                    bits = bits.bitwise_or(-2147483648)
                scores = bits.view(torch.float32)
            logits[row, start : start + length] = scores

        expected = torch.full((8, K), -1, device="cuda", dtype=torch.int32)
        for row, (start, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
            selected = (
                torch.argsort(
                    logits[row, start : start + length], descending=True, stable=True
                )[:K]
                .sort()
                .values
            )
            expected[row, : selected.numel()] = selected.to(torch.int32)
        for _ in range(8):
            actual = _run_fast_topk(logits, starts, ends, K)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _run_fast_topk(logits, starts, ends, K)
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        logits.neg_()
        graph.replay()
        for row, (start, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
            selected = (
                torch.argsort(
                    logits[row, start : start + length], descending=True, stable=True
                )[:K]
                .sort()
                .values.to(torch.int32)
            )
            torch.testing.assert_close(
                captured[row, : selected.numel()], selected, rtol=0, atol=0
            )
            assert (captured[row, selected.numel() :] == -1).all()
        logits.neg_()
        if K == 2048:
            cu_q = torch.arange(9, device="cuda", dtype=torch.int32)
            offsets = torch.tensor(
                [3, 5, 9, 11, 17, 23, 27, 31], device="cuda", dtype=torch.int32
            )
            for _ in range(8):
                paged = fast_topk_transform_fused(logits, lengths, cu_q, K)
                direct = _run_fast_topk(logits, torch.zeros_like(starts), lengths, K)
                torch.testing.assert_close(paged, direct, rtol=0, atol=0)
                ragged = fast_topk_transform_ragged_fused(
                    logits, lengths, offsets, K, starts
                )
                shifted = torch.where(
                    expected >= 0, expected + offsets[:, None], expected
                )
                torch.testing.assert_close(ragged, shifted, rtol=0, atol=0)


def test_auto_masked_rows_topk_2048_matches_torch():
    """Auto backend must route masked topk=2048 rows to fast_topk_v2.

    LongCat passes per-row valid lengths on every indexer selection; before
    the routing change the auto backend bailed to the eager torch path
    (~19%% of LongCat prefill GPU time). The fused kernel must reproduce the
    torch backend's contract: -1 padding past the row's valid count and the
    same selected SET over the valid window (order is not contractual).
    """
    from rtp_llm.models_py.modules.dsv4.indexer_topk import (
        AutoIndexerTopKBackend,
        TorchIndexerTopKBackend,
    )

    auto = AutoIndexerTopKBackend()
    ref = TorchIndexerTopKBackend()

    K = 2048
    for tag, N, L, lo in (
        ("varlen full-width", 16, 6144, 2100),   # radix branch: lens > K
        ("short rows", 12, 4096, 1),             # naive branch: lens <= K
        ("narrow width", 8, 256, 1),             # width < K with clamped lens
    ):
        g = torch.Generator(device="cuda").manual_seed(31)
        score = torch.randn(N, L, device="cuda", generator=g)
        lens = torch.randint(lo, L + 1, (N,), device="cuda", generator=g, dtype=torch.int32)
        got = auto.select(score, K, lengths=lens)
        want = ref.select(score, K, lengths=lens)
        assert got.shape == want.shape, f"{tag}: shape {got.shape} != {want.shape}"
        got_h, want_h = got.cpu(), want.cpu()
        lens_h = lens.cpu().tolist()
        for r in range(N):
            keep = min(K, lens_h[r])
            assert (got_h[r, keep:] == -1).all(), (
                f"{tag}: row {r} pad not -1 (fast backend left slots uninitialized)"
            )
            gs = {x for x in got_h[r, :keep].tolist() if x >= 0}
            ws = {x for x in want_h[r, :keep].tolist() if x >= 0}
            assert gs == ws, (
                f"{tag}: row {r} set mismatch; fast-only={sorted(gs - ws)[:8]}, "
                f"torch-only={sorted(ws - gs)[:8]}"
            )
        print(f"  [{tag}] N={N} L={L} K={K} OK")

def bench_prefill_sweep():
    print("\n  prefill sweep — kernel vs torch.topk")
    for N, T, K in (
        (8, 2048, 64),
        (32, 2048, 128),
        (128, 2048, 64),
        (512, 2048, 64),
        (4096, 2048, 64),
        (16384, 2048, 64),
    ):
        lg, rs, re = _make(N, T, [T] * N, seed=100)
        out = torch.full((N, K), -1, dtype=torch.int32, device="cuda")
        t_t = bench_cuda_ms(lambda: lg.topk(K, dim=-1)[1], warmup=20, iters=100)
        t_k = bench_cuda_ms(
            lambda: rtp_llm_ops.dsv4_top_k_per_row_prefill(
                lg, rs, re, out, N, lg.stride(0), lg.stride(1), K
            ),
            warmup=20,
            iters=100,
        )
        print(
            f"    {N:5d}  {T:6d}  {K:5d}  {t_t*1e3:8.2f}us  {t_k*1e3:8.2f}us  {t_t/t_k:8.2f}x"
        )


if __name__ == "__main__":
    if not _HAS_OP:
        raise RuntimeError("rtp_llm_ops.dsv4_top_k_per_row_prefill is required")
    test_strided_windows_fast_topk_and_relu_ties()
    test_row_indices_mapping_subset_and_validation()
    test_fast_topk_stable_cutoff_ties_and_output_order()
    test_auto_masked_rows_topk_2048_matches_torch()
    bench_prefill_sweep()
