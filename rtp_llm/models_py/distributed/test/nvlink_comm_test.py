# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU correctness and CUDA Graph replay suite for NvlinkCommunicator."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import unittest
from typing import Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rtp_llm.models_py.distributed.nvlink_comm import NvlinkCommunicator

_EXACT_TOL = {
    torch.bfloat16: (1e-2, 1e-3),
    torch.float16: (2e-3, 1e-3),
    torch.float32: (1e-5, 1e-5),
}
_NCCL_TOL = {
    torch.bfloat16: (3e-2, 4e-2),
    torch.float16: (1e-2, 1e-2),
    torch.float32: (1e-5, 1e-5),
}
_MIXED_TOL = {
    torch.bfloat16: (2e-2, 2e-2),
    torch.float16: (5e-3, 5e-3),
    torch.float32: (1e-5, 1e-5),
}
_RMS_TOL = {
    torch.bfloat16: (2e-2, 2e-2),
    torch.float16: (5e-3, 5e-3),
    torch.float32: (1e-4, 1e-4),
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_pg(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
    )


def _ref_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float = 0.0
) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * (weight.float() + weight_offset)).to(x.dtype)


def _check_close_metrics(
    actual: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float, label: str
) -> Tuple[float, float]:
    diff = (actual.float() - ref.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    a_flat, r_flat = actual.float().reshape(-1), ref.float().reshape(-1)
    if float(r_flat.norm().item()) == 0.0 and float(a_flat.norm().item()) == 0.0:
        cos_sim = 1.0
    else:
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                a_flat.unsqueeze(0), r_flat.unsqueeze(0), eps=1e-12
            ).item()
        )
    torch.testing.assert_close(
        actual,
        ref,
        rtol=rtol,
        atol=atol,
        msg=f"{label} mismatch (max_abs={max_abs:.6g}, cos_sim={cos_sim:.8f})",
    )
    return max_abs, cos_sim


def _check_bit_exact(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert actual.shape == ref.shape, f"{label}: shape {actual.shape} != {ref.shape}"
    assert actual.dtype == ref.dtype, f"{label}: dtype {actual.dtype} != {ref.dtype}"
    a_u8 = actual.contiguous().view(torch.uint8)
    r_u8 = ref.contiguous().view(torch.uint8)
    if not torch.equal(a_u8, r_u8):
        mismatches = int((a_u8 != r_u8).sum().item())
        raise AssertionError(
            f"{label}: bit-exact check failed ({mismatches}/{a_u8.numel()} bytes)"
        )


def _nccl_all_gather_raw(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """NCCL all_gather supporting fp8 via uint8 view."""
    src_u8 = tensor.contiguous().view(torch.uint8)
    out_u8 = torch.empty(
        (world_size * src_u8.shape[0], *src_u8.shape[1:]),
        dtype=torch.uint8,
        device=tensor.device,
    )
    dist.all_gather_into_tensor(out_u8, src_u8)
    return out_u8.view(tensor.dtype)


def _verify_all_reduce(comm: NvlinkCommunicator, rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)
    cases = [
        ((1, 8), torch.bfloat16, "1shot"),
        ((1, 32), torch.bfloat16, "1shot"),
        ((1, 136), torch.bfloat16, "1shot"),
        ((2, 3072), torch.bfloat16, "1shot"),
        ((4, 3072), torch.bfloat16, "1shot"),
        ((32, 1024), torch.bfloat16, "1shot"),
        ((128, 1024), torch.bfloat16, "1shot"),
        ((128, 1024), torch.bfloat16, "2shot"),
        ((256, 1024), torch.bfloat16, "2shot"),
        ((512, 1024), torch.bfloat16, "2shot"),
        ((2048, 1024), torch.bfloat16, "2shot"),
        ((4096, 1024), torch.bfloat16, "auto"),
        ((1, 136), torch.bfloat16, "2shot"),
        ((4, 3072), torch.float16, "1shot"),
        ((256, 1024), torch.float16, "2shot"),
        ((4, 3072), torch.float32, "1shot"),
        ((128, 1024), torch.float32, "2shot"),
    ]

    for idx, (shape, dtype, algo) in enumerate(cases):
        if (
            algo == "2shot"
            and world_size == 2
            and shape[0] * shape[1] * torch.tensor([], dtype=dtype).element_size()
            > comm.ar_slot_bytes
        ):
            continue
        gen = torch.Generator(device=device).manual_seed(1000 + idx * 17 + rank)
        x = torch.randn(shape, device=device, dtype=dtype, generator=gen) * 0.5

        ref_fp32 = x.float().clone()
        dist.all_reduce(ref_fp32, op=dist.ReduceOp.SUM)
        ref_exact = ref_fp32.to(dtype)

        ref_nccl = x.clone()
        dist.all_reduce(ref_nccl, op=dist.ReduceOp.SUM)

        out = comm.all_reduce(x, algo=algo)
        _check_close_metrics(
            out, ref_exact, *_EXACT_TOL[dtype], f"AR-vs-FP32[{algo}] {shape} {dtype}"
        )
        _check_close_metrics(
            out, ref_nccl, *_NCCL_TOL[dtype], f"AR-vs-NCCL[{algo}] {shape} {dtype}"
        )

        gathered_out = _nccl_all_gather_raw(out.reshape(1, -1), world_size)
        for peer in range(1, world_size):
            _check_bit_exact(
                gathered_out[peer],
                gathered_out[0],
                f"AR rank-determinism {shape} {dtype} {algo}",
            )

        x_inplace = x.clone()
        comm.all_reduce(x_inplace, out=x_inplace, algo=algo)
        _check_bit_exact(x_inplace, out, f"AR inplace {shape} {dtype} {algo}")

    # Lamport +0.0 / -0.0 edge cases across dtypes and algorithms.
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for algo in ("1shot", "2shot"):
            for sign, tag in ((1.0, "+0.0"), (-1.0, "-0.0")):
                z = sign * torch.zeros((4, 256), device=device, dtype=dtype)
                out_z = comm.all_reduce(z, algo=algo)
                assert (
                    float(out_z.abs().max().item()) == 0.0
                ), f"all {tag} failed for {dtype} {algo}"

            mixed = torch.zeros((4, 256), device=device, dtype=dtype)
            mixed[:, 1::4] = -0.0
            mixed[:, 2::4] = float(rank + 1) * 0.25
            mixed[:, 3::4] = -float(rank + 1) * 0.125
            ref_m = mixed.clone()
            dist.all_reduce(ref_m, op=dist.ReduceOp.SUM)
            out_m = comm.all_reduce(mixed, algo=algo)
            _check_close_metrics(
                out_m, ref_m, *_MIXED_TOL[dtype], f"AR mixed-zero {dtype} {algo}"
            )

    # Back-to-back mixed-dtype & varying sizes (triple-buffer zero cleanup).
    torch.cuda.synchronize(device)
    mix_specs = (
        ((128, 1024), torch.bfloat16, "1shot"),
        ((1, 64), torch.float32, "1shot"),
        ((256, 1024), torch.float16, "2shot"),
    )
    for step in range(24):
        shape, dtype, algo = mix_specs[step % 3]
        t = torch.randn(shape, device=device, dtype=dtype) * 0.1
        ref = t.float().clone()
        dist.all_reduce(ref, op=dist.ReduceOp.SUM)
        out = comm.all_reduce(t, algo=algo)
        _check_close_metrics(
            out, ref.to(dtype), *_EXACT_TOL[dtype], f"AR mixed-seq step={step}"
        )


def _verify_all_reduce_rmsnorm(
    comm: NvlinkCommunicator, rank: int, world_size: int
) -> None:
    del world_size
    device = torch.device("cuda", rank)
    eps = 1e-6
    configs = [
        (2, 3072, torch.bfloat16, True, 0.0),
        (4, 3072, torch.bfloat16, True, 0.0),
        (8, 4096, torch.bfloat16, True, 0.0),
        (4, 7168, torch.bfloat16, True, 0.0),
        (4, 8192, torch.bfloat16, False, 0.0),
        (2, 12288, torch.bfloat16, True, 0.0),
        (4, 72, torch.bfloat16, True, 1.0),
        (4, 3072, torch.float16, True, 0.0),
        (4, 2048, torch.float32, True, 0.0),
    ]

    for idx, (rows, hidden, dtype, has_res, w_off) in enumerate(configs):
        gen_x = torch.Generator(device=device).manual_seed(5000 + idx * 31 + rank)
        gen_s = torch.Generator(device=device).manual_seed(9000 + idx)
        x = (
            torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen_x)
            * 0.25
        )
        weight = (
            torch.randn((hidden,), device=device, dtype=dtype, generator=gen_s) * 0.5
            + 1.0
        )
        residual = (
            torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen_s)
            * 0.5
            if has_res
            else None
        )

        ref_ar_fp32 = x.float().clone()
        dist.all_reduce(ref_ar_fp32, op=dist.ReduceOp.SUM)
        ref_ar = ref_ar_fp32.to(dtype)
        tol = _RMS_TOL[dtype]

        if has_res:
            assert residual is not None
            ref_res_out = (ref_ar.float() + residual.float()).to(dtype)
            ref_norm = _ref_rmsnorm(ref_res_out, weight, eps, w_off)
            norm_out, res_out = comm.all_reduce_residual_rmsnorm(
                x, residual, weight, eps, weight_offset=w_off
            )
            _check_close_metrics(
                res_out, ref_res_out, *tol, f"AR+RMSNorm res ({rows},{hidden}) {dtype}"
            )
            _check_close_metrics(
                norm_out, ref_norm, *tol, f"AR+RMSNorm norm ({rows},{hidden}) {dtype}"
            )

            res_inplace = residual.clone()
            norm_out2, res_out2 = comm.all_reduce_residual_rmsnorm(
                x,
                res_inplace,
                weight,
                eps,
                residual_out=res_inplace,
                weight_offset=w_off,
            )
            _check_bit_exact(
                res_out2, res_out, f"AR+RMSNorm inplace res ({rows},{hidden})"
            )
            _check_bit_exact(
                norm_out2, norm_out, f"AR+RMSNorm inplace norm ({rows},{hidden})"
            )
        else:
            ref_norm = _ref_rmsnorm(ref_ar, weight, eps, w_off)
            norm_out = comm.all_reduce_residual_rmsnorm(
                x, None, weight, eps, weight_offset=w_off
            )
            _check_close_metrics(
                norm_out,
                ref_norm,
                *tol,
                f"AR+RMSNorm(no-res) ({rows},{hidden}) {dtype}",
            )


def _verify_all_gather(comm: NvlinkCommunicator, rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)
    ag_cases = [
        ((3,), torch.uint8),
        ((7,), torch.uint8),
        ((19,), torch.uint8),
        ((1, 5), torch.int32),
        ((8, 1024), torch.float8_e4m3fn),
        ((8, 8), torch.float32),
        ((8, 8), torch.bfloat16),
        ((8, 8), torch.int32),
        ((16, 16), torch.int64),
        ((32, 1024), torch.float16),
        ((256, 1024), torch.bfloat16),
    ]

    for shape, dtype in ag_cases:
        if dtype == torch.float8_e4m3fn:
            x = torch.randint(0, 256, shape, device=device, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
        elif dtype in (torch.uint8, torch.int32, torch.int64):
            x = torch.randint(0, 200, shape, device=device, dtype=dtype)
            if dtype in (torch.int32, torch.int64):
                x.reshape(-1)[0] = 0
                if x.numel() > 1:
                    x.reshape(-1)[1] = -rank - 1
        else:
            x = torch.randn(shape, device=device, dtype=dtype)
            x.reshape(-1)[0] = 0.0
            if x.numel() > 1:
                x.reshape(-1)[1] = -0.0

        _check_bit_exact(
            comm.all_gather(x),
            _nccl_all_gather_raw(x, world_size),
            f"AG uniform {shape} {dtype}",
        )

    # Variable-size / ragged byte offsets (including a 0-byte rank and odd byte sizes).
    rank_sizes = [0 if r == 0 else (r * 37 + 13) for r in range(world_size)]
    offsets = [0]
    for sz in rank_sizes:
        offsets.append(offsets[-1] + sz)
    local_bytes = torch.arange(
        rank * 17, rank * 17 + rank_sizes[rank], device=device, dtype=torch.uint8
    )
    out_var = comm.all_gather(local_bytes, dst_byte_offsets=offsets)
    for src in range(world_size):
        expected = torch.arange(
            src * 17, src * 17 + rank_sizes[src], device=device, dtype=torch.uint8
        )
        _check_bit_exact(
            out_var[offsets[src] : offsets[src + 1]],
            expected,
            f"AG variable src={src}",
        )

    # Fused packed 4-tensor ERNIE-5.5 EP shapes across batch sizes.
    for batch in (1, 2, 8, 32, 64):
        recv_z_fp8 = torch.randint(
            0, 256, (batch, 1024), device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        z_scale = torch.randn((batch, 8), device=device, dtype=torch.float32)
        probs = torch.randn((batch, 8), device=device, dtype=torch.bfloat16)
        indices = torch.randint(-1, 128, (batch, 8), device=device, dtype=torch.int32)
        indices[0, 0] = 0
        inputs = [recv_z_fp8, z_scale, probs, indices]
        refs = [_nccl_all_gather_raw(t, world_size) for t in inputs]
        for k, (o, r) in enumerate(zip(comm.all_gather_packed(inputs), refs)):
            _check_bit_exact(o, r, f"AG packed ERNIE-5.5 B={batch} tensor[{k}]")

    # Interleaved Tagged-AG + Barrier-AG stress test.
    for step in range(18):
        if step % 3 == 0:
            t = torch.full((128, 1024), step + 3, device=device, dtype=torch.int32)
            tag = "big"
        elif step % 3 == 1:
            t = torch.randint(0, 256, (8, 1024), device=device, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            tag = "small"
        else:
            t = torch.randint(0, 256, (19,), device=device, dtype=torch.uint8)
            tag = "odd"
        _check_bit_exact(
            comm.all_gather(t),
            _nccl_all_gather_raw(t, world_size),
            f"AG mix {tag} {step}",
        )


def _verify_cuda_graph_100x(
    comm: NvlinkCommunicator, rank: int, world_size: int
) -> None:
    """Capture ALL collectives in one CUDA Graph and replay 100x with mutated inputs."""
    device = torch.device("cuda", rank)
    eps = 1e-6

    ar1_in = torch.zeros((2, 3072), device=device, dtype=torch.bfloat16)
    ar1_out = torch.empty_like(ar1_in)
    ar2_in = torch.zeros((256, 1024), device=device, dtype=torch.bfloat16)
    ar2_out = torch.empty_like(ar2_in)
    rms_in = torch.zeros((4, 3072), device=device, dtype=torch.bfloat16)
    rms_res = torch.zeros((4, 3072), device=device, dtype=torch.bfloat16)
    rms_w = torch.ones((3072,), device=device, dtype=torch.bfloat16)
    rms_norm_out = torch.empty_like(rms_in)
    rms_res_out = torch.empty_like(rms_res)

    ag_fp8 = torch.zeros((8, 1024), device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    ag_scale = torch.zeros((8, 8), device=device, dtype=torch.float32)
    ag_probs = torch.zeros((8, 8), device=device, dtype=torch.bfloat16)
    ag_idx = torch.zeros((8, 8), device=device, dtype=torch.int32)
    ag_outs = [
        torch.empty((world_size * 8, 1024), device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        ),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.float32),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.bfloat16),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.int32),
    ]

    def _run_all() -> None:
        comm.all_reduce(ar1_in, out=ar1_out, algo="1shot")
        comm.all_reduce(ar2_in, out=ar2_out, algo="2shot")
        comm.all_reduce_residual_rmsnorm(
            rms_in, rms_res, rms_w, eps, out=rms_norm_out, residual_out=rms_res_out
        )
        comm.all_gather_packed([ag_fp8, ag_scale, ag_probs, ag_idx], outs=ag_outs)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        _run_all()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)
    dist.barrier()

    ar_epoch_before = int(comm._ar_epoch.item()) >> 32
    ag_epoch_before = int(comm._ag_epoch.item()) >> 32

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        _run_all()
    torch.cuda.synchronize(device)
    dist.barrier()

    num_replays = 100
    for step in range(num_replays):
        if step % 10 == 0:
            ar1_in.zero_()
            ar2_in.zero_()
            rms_in.zero_()
            rms_res.fill_(float(step % 7 + 1) * 0.25)
            exp_base = 0.0
        else:
            val = float(((step + 1) * 3 + rank) % 19 - 9) * 0.125
            ar1_in.fill_(val)
            ar2_in.fill_(val * 0.5)
            rms_in.fill_(val * 0.25)
            rms_res.fill_(float(step % 5 + 1) * 0.5)
            exp_base = sum(
                float(((step + 1) * 3 + r) % 19 - 9) * 0.125 for r in range(world_size)
            )

        ag_fp8.view(torch.uint8).fill_((step * 7 + rank * 13) & 0xFF)
        ag_scale.fill_(float(step * 100 + rank))
        ag_probs.fill_(float((step + rank) % 11) * 0.5)
        ag_idx.fill_(0 if (step % 5 == 0) else (step * 10 + rank))

        graph.replay()
        torch.cuda.synchronize(device)

        ref_ar1 = torch.full_like(ar1_out, exp_base)
        ref_ar2 = torch.full_like(ar2_out, exp_base * 0.5)
        ref_res = (
            torch.full_like(rms_res, exp_base * 0.25).float() + rms_res.float()
        ).to(torch.bfloat16)
        ref_norm = _ref_rmsnorm(ref_res, rms_w, eps)

        for actual, ref, tag in (
            (ar1_out, ref_ar1, "AR1"),
            (ar2_out, ref_ar2, "AR2"),
            (rms_res_out, ref_res, "RMS res"),
            (rms_norm_out, ref_norm, "RMS norm"),
        ):
            _check_close_metrics(actual, ref, 2e-2, 2e-2, f"Graph replay={step} {tag}")

        for peer in range(world_size):
            sl = slice(peer * 8, (peer + 1) * 8)
            checks = (
                (
                    ag_outs[0].view(torch.uint8)[sl],
                    (step * 7 + peer * 13) & 0xFF,
                    "fp8",
                ),
                (ag_outs[1][sl], float(step * 100 + peer), "scale"),
                (ag_outs[2][sl], float((step + peer) % 11) * 0.5, "probs"),
                (ag_outs[3][sl], 0 if (step % 5 == 0) else (step * 10 + peer), "idx"),
            )
            for tensor_sl, expected_val, tag in checks:
                assert bool(
                    (tensor_sl == expected_val).all().item()
                ), f"Graph replay={step} AG {tag} mismatch for peer {peer}"

    ar_epoch_after = int(comm._ar_epoch.item()) >> 32
    ag_epoch_after = int(comm._ag_epoch.item()) >> 32
    assert (
        ar_epoch_after - ar_epoch_before == 3 * num_replays
    ), f"Expected ar_epoch +{3 * num_replays}, got {ar_epoch_after - ar_epoch_before}"
    assert (
        ag_epoch_after - ag_epoch_before == num_replays
    ), f"Expected ag_epoch +{num_replays}, got {ag_epoch_after - ag_epoch_before}"


def _worker_main(rank: int, world_size: int, port: int) -> None:
    _init_pg(rank, world_size, port)
    comm = None
    try:
        device = torch.device("cuda", rank)
        comm = NvlinkCommunicator(dist.group.WORLD, device)
        _verify_all_reduce(comm, rank, world_size)
        _verify_all_reduce_rmsnorm(comm, rank, world_size)
        _verify_all_gather(comm, rank, world_size)
        _verify_cuda_graph_100x(comm, rank, world_size)
        dist.barrier()

        # Verify clean 2-phase teardown and re-creation
        comm.destroy()
        comm = None
        comm2 = NvlinkCommunicator(dist.group.WORLD, device)
        t = torch.full((2, 256), float(rank + 1), device=device, dtype=torch.bfloat16)
        out = comm2.all_reduce(t)
        expected = float(world_size * (world_size + 1) // 2)
        assert float((out.float() - expected).abs().max().item()) == 0.0
        comm2.destroy()
        dist.barrier()
    finally:
        if comm is not None:
            comm.destroy()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_world_size(world_size: int) -> None:
    mp.spawn(
        _worker_main,
        args=(world_size, _find_free_port()),
        nprocs=world_size,
        join=True,
    )


class NvlinkCommTest(unittest.TestCase):
    def _run_if_gpus(self, world_size: int) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
            self.skipTest(f"Requires >= {world_size} CUDA GPUs")
        _run_world_size(world_size)

    def test_world_size_2(self) -> None:
        self._run_if_gpus(2)

    def test_world_size_4(self) -> None:
        self._run_if_gpus(4)

    def test_world_size_8(self) -> None:
        self._run_if_gpus(8)


def main() -> None:
    parser = argparse.ArgumentParser(description="NVLink Pure-IPC Comm Test")
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[2, 4, 8])
    args, remaining = parser.parse_known_args()
    if remaining and any(arg.startswith("test_") or arg == "-v" for arg in remaining):
        unittest.main(argv=[sys.argv[0], *remaining])
        return
    for ws in args.world_sizes:
        _run_world_size(ws)


if __name__ == "__main__":
    main()
