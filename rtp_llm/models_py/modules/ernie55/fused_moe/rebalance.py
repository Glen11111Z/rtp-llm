"""Water-filling EP input-row redistribution for MegaMoE eager prefill.

Moves excess rows off overloaded EP ranks via FP8 e4m3 1x128 UE8M0 packed
``all_to_all_single`` rows ``[x | sf | probs | int16 expert ids]``, runs the
mega kernel across balanced chunks, and returns bf16 outputs in original order.
"""

from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.moe.mega_moe_input_pack import (
    fused_pack_mega_moe_inputs_optimized,
)

# Mirrors fused_pack_mega_moe_inputs_optimized's eps for bit-identical quantization.
_REBAL_QUANT_EPS = 1.0e-4
_MAX_PACKED_EXPERT_ID = 2**15 - 1
_REBAL_MIN_TOTAL_ROWS = 256
_REBAL_MIN_SLACK_ROWS = 128


def compute_water_filling_plan(
    counts: Sequence[int], rank: int
) -> Tuple[int, int, List[int], List[int]]:
    """Minimal prefix-preserving water-filling EP row exchange: (keep_n, target_n, send_splits, recv_splits)."""
    ep_size = len(counts)
    q, rem = divmod(sum(counts), ep_size)
    targets = [q + (1 if r < rem else 0) for r in range(ep_size)]
    keep = [min(counts[r], targets[r]) for r in range(ep_size)]
    s_rem = [counts[r] - keep[r] for r in range(ep_size)]
    d_rem = [targets[r] - keep[r] for r in range(ep_size)]
    flow = [[0] * ep_size for _ in range(ep_size)]
    s, d = 0, 0
    while s < ep_size and d < ep_size:
        if s_rem[s] == 0:
            s += 1
        elif d_rem[d] == 0:
            d += 1
        else:
            amt = min(s_rem[s], d_rem[d])
            flow[s][d] = amt
            s_rem[s] -= amt
            d_rem[d] -= amt
    return (
        keep[rank],
        targets[rank],
        flow[rank],
        [flow[src][rank] for src in range(ep_size)],
    )


def needs_ep_input_rebalance(counts: Sequence[int]) -> bool:
    """Whether the per-rank input imbalance is worth a water-filling exchange."""
    total = sum(counts)
    if total < _REBAL_MIN_TOTAL_ROWS:
        return False
    ep_size = len(counts)
    target_max = (total + ep_size - 1) // ep_size
    max_c, min_c = max(counts), min(counts)
    return (max_c - min_c) > 0 and max_c > target_max + max(
        _REBAL_MIN_SLACK_ROWS, target_max // 4
    )


@triton.jit(do_not_specialize=["M"])
def _rebal_fp8_pack_kernel(
    x_ptr,
    weights_ptr,
    indices_ptr,
    out_fp8_u8_ptr,
    out_sf_ptr,
    out_weights_ptr,
    out_indices_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    x_stride_m: tl.constexpr,
    weights_stride_m: tl.constexpr,
    indices_stride_m: tl.constexpr,
    out_fp8_stride_m: tl.constexpr,
    out_sf_stride_m: tl.constexpr,
    out_weights_stride_m: tl.constexpr,
    out_indices_stride_m: tl.constexpr,
    eps: tl.constexpr,
    fp8_max: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m_blk = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1)
    offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_32 = tl.arange(0, 32)
    row_mask = offs_m < M
    packed = tl.zeros((BLOCK_M,), dtype=tl.int32)

    for pack_idx in tl.static_range(4):
        cols = pid_blk * 128 + pack_idx * 32 + offs_32
        mask = row_mask[:, None] & (cols[None, :] < N)
        x = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        x = tl.where(tl.abs(x) < float("inf"), x, 0.0)
        scale_raw_bits = (tl.maximum(tl.max(tl.abs(x), axis=1), eps) / fp8_max).to(
            tl.int32, bitcast=True
        )
        exp = tl.minimum(
            tl.maximum(
                ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0), 1
            ),
            254,
        )
        scale = (exp << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(x / scale[:, None], -fp8_max, fp8_max).to(tl.float8e4nv)
        tl.store(
            out_fp8_u8_ptr + offs_m[:, None] * out_fp8_stride_m + cols[None, :],
            q.to(tl.uint8, bitcast=True),
            mask=mask,
        )
        packed = packed | (exp << (pack_idx * 8))

    tl.store(out_sf_ptr + offs_m * out_sf_stride_m + pid_blk, packed, mask=row_mask)

    if pid_blk == 0:
        r_offs = tl.arange(0, BLOCK_K)
        r_mask = row_mask[:, None] & (r_offs[None, :] < K)
        w = tl.load(
            weights_ptr + offs_m[:, None] * weights_stride_m + r_offs[None, :],
            mask=r_mask,
            other=0.0,
        ).to(tl.float32)
        idx = tl.load(
            indices_ptr + offs_m[:, None] * indices_stride_m + r_offs[None, :],
            mask=r_mask,
            other=0,
        ).to(tl.int16)
        tl.store(
            out_weights_ptr + offs_m[:, None] * out_weights_stride_m + r_offs[None, :],
            w,
            mask=r_mask,
        )
        tl.store(
            out_indices_ptr + offs_m[:, None] * out_indices_stride_m + r_offs[None, :],
            idx,
            mask=r_mask,
        )


@triton.jit(do_not_specialize=["M"])
def _rebal_copy_packed_rows_kernel(
    in_fp8_u8_ptr,
    in_sf_ptr,
    in_weights_ptr,
    in_indices_ptr,
    out_fp8_u8_ptr,
    out_sf_ptr,
    out_weights_ptr,
    out_indices_ptr,
    M,
    in_fp8_stride_m: tl.constexpr,
    in_sf_stride_m: tl.constexpr,
    in_w_stride_m: tl.constexpr,
    in_idx_stride_m: tl.constexpr,
    out_fp8_stride_m: tl.constexpr,
    out_sf_stride_m: tl.constexpr,
    out_sf_stride_k: tl.constexpr,
    out_w_stride_m: tl.constexpr,
    out_idx_stride_m: tl.constexpr,
    N: tl.constexpr,
    SCALE_K: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= M:
        return
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    tl.store(
        out_fp8_u8_ptr + pid * out_fp8_stride_m + offs_n,
        tl.load(in_fp8_u8_ptr + pid * in_fp8_stride_m + offs_n, mask=mask_n, other=0),
        mask=mask_n,
    )
    offs_sf = tl.arange(0, BLOCK_SK)
    mask_sf = offs_sf < SCALE_K
    tl.store(
        out_sf_ptr + pid * out_sf_stride_m + offs_sf * out_sf_stride_k,
        tl.load(in_sf_ptr + pid * in_sf_stride_m + offs_sf, mask=mask_sf, other=0),
        mask=mask_sf,
    )
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    tl.store(
        out_weights_ptr + pid * out_w_stride_m + offs_k,
        tl.load(in_weights_ptr + pid * in_w_stride_m + offs_k, mask=mask_k, other=0.0),
        mask=mask_k,
    )
    tl.store(
        out_indices_ptr + pid * out_idx_stride_m + offs_k,
        tl.load(
            in_indices_ptr + pid * in_idx_stride_m + offs_k, mask=mask_k, other=0
        ).to(tl.int64),
        mask=mask_k,
    )


def _group_ranks(pg: object) -> Optional[List[int]]:
    try:
        return [int(r) for r in dist.get_process_group_ranks(pg)]
    except (AttributeError, ValueError, RuntimeError, TypeError):
        return None


def _group_matches_ep(
    pg: object,
    ep_size: int,
    ep_rank: int,
    reference_group: Optional[object] = None,
) -> bool:
    """Verify ``pg`` matches ``(ep_size, ep_rank)`` and the EP member ordering."""
    try:
        if int(pg.size()) != ep_size or int(pg.rank()) != ep_rank:
            return False
    except (AttributeError, ValueError, RuntimeError, TypeError):
        return False
    if reference_group is None or reference_group is pg:
        return True
    pg_ranks, ref_ranks = _group_ranks(pg), _group_ranks(reference_group)
    return True if (pg_ranks is None or ref_ranks is None) else (pg_ranks == ref_ranks)


class MegaMoePrefillRebalancer:
    """Water-filling input-row redistribution around a MegaMoE prefill call."""

    def __init__(
        self,
        ep_rank: int,
        ep_size: int,
        group: dist.ProcessGroup,
        device: torch.device,
        *,
        latent_dim: int,
        topk: int,
        num_experts: int,
    ):
        if ep_size < 2:
            raise ValueError(f"EP rebalancing requires ep_size >= 2, got {ep_size}")
        if latent_dim % 128 != 0:
            raise ValueError(f"latent_dim must be 128-aligned, got {latent_dim}")
        if not 1 <= topk <= 512:
            raise ValueError(f"topk must be in [1, 512], got {topk}")
        if num_experts > _MAX_PACKED_EXPERT_ID:
            raise ValueError(
                f"packed exchange rows support {_MAX_PACKED_EXPERT_ID} experts, got {num_experts}"
            )
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.group = group
        self.device = torch.device(device)
        self.latent_dim = int(latent_dim)
        self.topk = int(topk)
        self.scale_k = self.latent_dim // 128
        # Packed exchange row: [latent fp8 | sf int32[scale_k] | probs f32[topk] | ids int16[topk]], 16B-aligned.
        self.row_bytes = (
            (self.latent_dim + self.scale_k * 4 + self.topk * 6 + 15) // 16 * 16
        )
        with torch.inference_mode(False):
            self._cpu_counts = torch.empty(
                (self.ep_size,), device="cpu", dtype=torch.int64
            )
        self._local_count: Optional[torch.Tensor] = None
        self._all_counts: Optional[torch.Tensor] = None

    def _resolve_cpu_gloo_group(self) -> Optional[dist.ProcessGroup]:
        if not dist.is_available() or not dist.is_initialized():
            return None
        try:
            if dist.get_backend(self.group) == "gloo" and _group_matches_ep(
                self.group, self.ep_size, self.ep_rank
            ):
                return self.group
        except (AttributeError, ValueError, RuntimeError, TypeError):
            pass
        from rtp_llm.models_py.distributed import collective_torch

        stage_gloo = collective_torch._stage_gloo_group
        if stage_gloo is not None and _group_matches_ep(
            stage_gloo, self.ep_size, self.ep_rank, self.group
        ):
            return stage_gloo
        return None

    def _planned_counts_match_group(self) -> bool:
        from rtp_llm.models_py.distributed import collective_torch

        stage_gloo = collective_torch._stage_gloo_group
        if stage_gloo is not None:
            return _group_matches_ep(stage_gloo, self.ep_size, self.ep_rank, self.group)
        return self.group is dist.group.WORLD or _group_matches_ep(
            self.group, self.ep_size, self.ep_rank
        )

    @property
    def uses_stage_group(self) -> bool:
        """Whether standalone count gathering routes over the stage CPU Gloo group."""
        return self._resolve_cpu_gloo_group() is not None

    def gather_counts(self, local_rows: int) -> List[int]:
        """Return per-rank input row counts across the EP group (cached plan -> CPU Gloo -> device)."""
        local_count = int(local_rows)
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            planned_moe_rank_counts,
        )

        planned = planned_moe_rank_counts()
        if (
            planned is not None
            and len(planned) == self.ep_size
            and planned[self.ep_rank] == local_count
            and self._planned_counts_match_group()
        ):
            return list(planned)

        cpu_pg = self._resolve_cpu_gloo_group()
        if cpu_pg is not None:
            with torch.inference_mode(False):
                self._cpu_counts.fill_(-1)
                self._cpu_counts[self.ep_rank] = local_count
                dist.all_reduce(self._cpu_counts, op=dist.ReduceOp.MAX, group=cpu_pg)
                counts = [int(v) for v in self._cpu_counts.tolist()]
            if len(counts) == self.ep_size and all(c >= 0 for c in counts):
                return counts

        if self._local_count is None:
            self._local_count = torch.empty((1,), device=self.device, dtype=torch.int64)
            self._all_counts = torch.empty(
                (self.ep_size,), device=self.device, dtype=torch.int64
            )
        self._local_count.fill_(local_count)
        dist.all_gather_into_tensor(
            self._all_counts, self._local_count, group=self.group
        )
        return [int(v) for v in self._all_counts.tolist()]

    def _packed_views(self, buf: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        latent = self.latent_dim
        sf_end = latent + self.scale_k * 4
        w_end = sf_end + self.topk * 4
        return (
            buf[:, :latent],
            buf[:, latent:sf_end].view(torch.int32),
            buf[:, sf_end:w_end].view(torch.float32),
            buf[:, w_end : w_end + self.topk * 2].view(torch.int16),
        )

    def _pack_suffix(
        self,
        z_bf16: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        send_buf: torch.Tensor,
        send_total: int,
    ) -> None:
        s_fp8_u8, s_sf, s_w, s_idx = self._packed_views(send_buf)
        bm = 4
        _rebal_fp8_pack_kernel[(triton.cdiv(send_total, bm), self.scale_k)](
            z_bf16,
            probs,
            top_indices,
            s_fp8_u8,
            s_sf,
            s_w,
            s_idx,
            send_total,
            N=self.latent_dim,
            K=self.topk,
            x_stride_m=z_bf16.stride(0),
            weights_stride_m=probs.stride(0),
            indices_stride_m=top_indices.stride(0),
            out_fp8_stride_m=s_fp8_u8.stride(0),
            out_sf_stride_m=s_sf.stride(0),
            out_weights_stride_m=s_w.stride(0),
            out_indices_stride_m=s_idx.stride(0),
            eps=_REBAL_QUANT_EPS,
            fp8_max=torch.finfo(torch.float8_e4m3fn).max,
            BLOCK_M=bm,
            BLOCK_K=triton.next_power_of_2(self.topk),
        )

    def _copy_packed_slice(self, src, dst, rows: int) -> None:
        """Copy ``rows`` packed rows ``(fp8_u8, sf, w, idx)`` ``src`` -> ``dst``."""
        in_fp8, in_sf, in_w, in_idx = src
        out_fp8, out_sf, out_w, out_idx = dst
        _rebal_copy_packed_rows_kernel[(rows,)](
            *src,
            *dst,
            rows,
            in_fp8_stride_m=in_fp8.stride(0),
            in_sf_stride_m=in_sf.stride(0),
            in_w_stride_m=in_w.stride(0),
            in_idx_stride_m=in_idx.stride(0),
            out_fp8_stride_m=out_fp8.stride(0),
            out_sf_stride_m=out_sf.stride(0),
            out_sf_stride_k=out_sf.stride(1),
            out_w_stride_m=out_w.stride(0),
            out_idx_stride_m=out_idx.stride(0),
            N=self.latent_dim,
            SCALE_K=self.scale_k,
            K=self.topk,
            BLOCK_N=triton.next_power_of_2(self.latent_dim),
            BLOCK_SK=triton.next_power_of_2(self.scale_k),
            BLOCK_K=triton.next_power_of_2(self.topk),
        )

    def _populate_balanced_rows(
        self,
        z_bf16: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        recv_buf: torch.Tensor,
        dst,
        keep_n: int,
        target_n: int,
        recv_total: int,
    ) -> None:
        dst_fp8, dst_sf, dst_w, dst_idx = dst
        if keep_n > 0:
            fused_pack_mega_moe_inputs_optimized(
                z_bf16[:keep_n],
                probs[:keep_n],
                top_indices[:keep_n],
                dst_fp8[:keep_n],
                dst_sf[:keep_n],
                dst_idx[:keep_n],
                dst_w[:keep_n],
                allow_int32_indices=True,
            )
        if recv_total > 0:
            rows = (dst_fp8[keep_n:target_n].view(torch.uint8),) + tuple(
                t[keep_n:target_n] for t in (dst_sf, dst_w, dst_idx)
            )
            self._copy_packed_slice(self._packed_views(recv_buf), rows, recv_total)

    def redistribute_forward(
        self,
        z_bf16: torch.Tensor,
        probs: torch.Tensor,
        top_indices: torch.Tensor,
        *,
        sym_buf,
        call_mega: Callable[[int], torch.Tensor],
        counts: List[int],
    ) -> torch.Tensor:
        """Run the rebalanced mega forward; rows return in original order."""
        local_n = int(z_bf16.shape[0])
        keep_n, target_n, send_splits, recv_splits = compute_water_filling_plan(
            counts, self.ep_rank
        )
        send_total, recv_total = sum(send_splits), sum(recv_splits)
        cap = int(sym_buf.num_max_tokens_per_rank)
        max_target = (sum(counts) + self.ep_size - 1) // self.ep_size

        send_buf = torch.empty(
            (send_total, self.row_bytes), device=self.device, dtype=torch.uint8
        )
        recv_buf = torch.empty(
            (recv_total, self.row_bytes), device=self.device, dtype=torch.uint8
        )
        if send_total > 0:
            self._pack_suffix(
                z_bf16[keep_n:],
                probs[keep_n:],
                top_indices[keep_n:],
                send_buf,
                send_total,
            )

        dist.all_to_all_single(
            recv_buf.reshape(-1),
            send_buf.reshape(-1),
            [s * self.row_bytes for s in recv_splits],
            [s * self.row_bytes for s in send_splits],
            group=self.group,
        )

        # Must agree across all EP ranks: every rank enters call_mega the exact same number of times.
        sym = (sym_buf.x, sym_buf.x_sf, sym_buf.topk_weights, sym_buf.topk_idx)
        if max_target <= cap:
            self._populate_balanced_rows(
                z_bf16, probs, top_indices, recv_buf, sym, keep_n, target_n, recv_total
            )
            y_bal = call_mega(target_n)
        else:
            bal = tuple(
                torch.empty((target_n, cols), device=self.device, dtype=dt)
                for cols, dt in (
                    (self.latent_dim, torch.float8_e4m3fn),
                    (self.scale_k, torch.int32),
                    (self.topk, torch.float32),
                    (self.topk, torch.int64),
                )
            )
            self._populate_balanced_rows(
                z_bf16, probs, top_indices, recv_buf, bal, keep_n, target_n, recv_total
            )
            y_bal = torch.empty(
                (target_n, self.latent_dim), device=self.device, dtype=torch.bfloat16
            )
            for start in range(0, max_target, cap):
                l_start, l_end = min(start, target_n), min(start + cap, target_n)
                t = l_end - l_start
                if t > 0:
                    views = (bal[0][l_start:l_end].view(torch.uint8),) + tuple(
                        x[l_start:l_end] for x in bal[1:]
                    )
                    sym_t = (sym[0][:t].view(torch.uint8),) + tuple(
                        x[:t] for x in sym[1:]
                    )
                    self._copy_packed_slice(views, sym_t, t)
                y_chunk = call_mega(t)
                if t > 0:
                    y_bal[l_start:l_end].copy_(y_chunk)

        y_out = torch.empty(
            (local_n, self.latent_dim), device=self.device, dtype=torch.bfloat16
        )
        if keep_n > 0:
            y_out[:keep_n].copy_(y_bal[:keep_n])
        y_send_back = y_bal[keep_n:target_n] if recv_total > 0 else y_bal[:0]
        y_recv_back = y_out[keep_n:] if send_total > 0 else y_out[:0]
        dist.all_to_all_single(
            y_recv_back, y_send_back, send_splits, recv_splits, group=self.group
        )
        return y_out
