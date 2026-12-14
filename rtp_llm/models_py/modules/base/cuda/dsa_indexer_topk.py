"""DSV4 Indexer TopK backend selection.

The DSV4 indexer score kernel already fuses score generation; the remaining
hot path is the row-wise ``torch.topk`` plus mask/copy post-processing.  vLLM
and SGLang avoid this for DeepSeek sparse attention with custom row-wise TopK
kernels. Selection uses the automatic exact backend; model-specific bounded
selection is exposed through separate candidate APIs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch

_FAST_TOPK_VALUES = (2048,)
_PERSISTENT_TOPK_VALUES = (512, 1024, 2048)


def persistent_topk_bucket_bound(max_row_len: int, width: int) -> int:
    """Bucket ``max_row_len`` up to a power of two, clamped to ``[1, width]``."""
    w, v = max(int(width), 1), max(int(max_row_len), 0)
    return min(1, w) if v <= 1 else min(1 << (v - 1).bit_length(), w)


def native_exact_topk_enabled(device=None):
    from rtp_llm.models_py.utils.arch import is_cuda

    if not is_cuda() or not torch.cuda.is_available():
        return False
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda", torch.cuda.current_device())
    )
    if dev.type != "cuda":
        return False
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev) not in ((10, 0), (10, 3)):
        return False
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    try:
        _ = rtp_llm_ops.dsa_select_topk_candidates
    except AttributeError:
        return False
    return True


def native_candidate_selection_supported(columns, topk):
    """Shared selector/prepare policy; a running merge selects 2K down to K."""
    return topk in (512, 1024, 2048) and columns >= 0


def native_page_rr_selection_supported(owner_width, topk, *, shards, page, start):
    """Use one static policy for Decode preparation and CUDA Graph replay."""
    columns = owner_width * shards
    # At most K visible columns use the same ordered copy in both selectors.
    # For longer spans, radix selection preserves exact members but its emission
    # order can change floating-point accumulation in FP8 sparse attention.
    return (
        0 < shards <= 256
        and (shards & (shards - 1)) == 0
        and page >= 4
        and (page & (page - 1)) == 0
        and owner_width > 0
        and start >= 0
        and owner_width % page == start % page == 0
        and (start + owner_width) * shards < 2**31
        and native_candidate_selection_supported(columns, topk)
        and columns <= topk
    )


def _flatten_score(score: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    sh = tuple(score.shape)
    if score.dim() == 2:
        return score.contiguous(), sh
    if score.dim() == 3:
        return (
            score.reshape(
                score.shape[0] * score.shape[1], score.shape[-1]
            ).contiguous(),
            sh,
        )
    raise ValueError(f"score must be [rows,T] or [B,S,T], got {sh}")


def _normalize_lengths(
    score: torch.Tensor, rows: int, lengths: Optional[torch.Tensor]
) -> torch.Tensor:
    if lengths is None:
        return torch.full(
            (rows,), score.shape[-1], device=score.device, dtype=torch.int32
        )
    out = lengths.to(device=score.device, dtype=torch.int32).reshape(-1)
    if out.numel() != rows:
        raise ValueError(f"lengths rows mismatch: expected {rows}, got {out.numel()}")
    return out.clamp(min=0, max=score.shape[-1])


def _finalize_indices(
    indices: torch.Tensor, offset: int | torch.Tensor, shape: tuple[int, ...]
) -> torch.Tensor:
    if torch.is_tensor(offset):
        off = offset.to(device=indices.device, dtype=torch.int32).reshape(-1, 1)
        flat = indices.reshape(-1, indices.shape[-1])
        indices = torch.where(flat >= 0, flat + off, flat).view_as(indices)
    elif offset != 0:
        indices = torch.where(indices >= 0, indices + int(offset), indices)
    return (
        indices
        if len(shape) == 2
        else indices.view(shape[0], shape[1], indices.shape[-1])
    )


class IndexerTopKBackend(ABC):
    name: str
    supports_bounded_selection: bool = False

    @abstractmethod
    def _select_flat(
        self,
        flat: torch.Tensor,
        score: torch.Tensor,
        lengths: Optional[torch.Tensor],
        topk: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def select(
        self,
        score: torch.Tensor,
        topk: int,
        *,
        lengths: Optional[torch.Tensor] = None,
        offset: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        flat, sh = _flatten_score(score)
        return _finalize_indices(
            self._select_flat(flat, score, lengths, int(topk)), offset, sh
        )


class TorchIndexerTopKBackend(IndexerTopKBackend):
    """Exact PyTorch backend matching the pre-optimization implementation."""

    name = "torch"

    def __init__(self, *, stable_ties: bool = False):
        self.stable_ties = stable_ties

    def _select_flat(self, flat, score, lengths, k):
        lens = _normalize_lengths(score, flat.shape[0], lengths)
        k_eff, dev = min(k, flat.shape[-1]), flat.device
        out = torch.full((flat.shape[0], k), -1, dtype=torch.int32, device=dev)
        if k_eff > 0:
            if lengths is not None:
                col = torch.arange(flat.shape[-1], device=dev, dtype=torch.int32).view(
                    1, -1
                )
                f_in = torch.where(
                    col < lens.view(-1, 1), flat, torch.full_like(flat, float("-inf"))
                )
            else:
                f_in = flat
            if self.stable_ties:
                idx = f_in.argsort(dim=-1, descending=True, stable=True)[:, :k_eff].to(
                    torch.int32
                )
            else:
                idx = f_in.topk(k_eff, dim=-1).indices.to(torch.int32)
            out[:, :k_eff].copy_(
                torch.where(idx < lens.view(-1, 1), idx, torch.full_like(idx, -1))
            )
        return out

    def select_candidates(
        self,
        score,
        positions,
        topk,
        *,
        workspace=None,
        prefix="block",
        out=None,
        starts=None,
        ends=None,
    ):
        """Direct selection of bounded score/global-position candidates.

        The unique integer key includes the tie rule before selection. This
        avoids a full stable argsort and remains exact across KV blocks and
        PageRR owners. ``workspace`` supplies reusable, phase-owned buffers.
        """
        if (
            score.ndim != 2
            or score.dtype != torch.float32
            or positions.dtype != torch.int32
            or positions.shape not in (score.shape, (score.shape[1],))
            or positions.device != score.device
            or topk <= 0
        ):
            raise ValueError(
                "TopK candidates require FP32 scores/INT32 global positions"
            )
        rows, columns = score.shape
        if starts is not None or ends is not None:
            col = torch.arange(columns, device=score.device).view(1, -1)
            valid = positions >= 0
            if starts is not None:
                valid = valid & (col >= starts.view(-1, 1))
            if ends is not None:
                valid = valid & (col < ends.view(-1, 1))
            score = torch.where(valid, score, -float("inf"))

        def buffer(name, shape, dtype):
            if workspace is not None:
                return workspace(prefix + "." + name, shape, dtype)
            return torch.empty(shape, dtype=dtype, device=score.device)

        output = (
            out
            if out is not None
            else (
                buffer("scores", (rows, topk), torch.float32),
                buffer("positions", (rows, topk), torch.int32),
            )
        )
        if (
            output[0].shape != (rows, topk)
            or output[1].shape != (rows, topk)
            or output[0].dtype != torch.float32
            or output[1].dtype != torch.int32
        ):
            raise ValueError("incorrect bounded TopK output buffers")
        selected = min(topk, columns)
        if selected == 0:
            output[0].fill_(-float("inf"))
            output[1].fill_(-1)
            return output
        keys = buffer("keys", (rows, columns), torch.int64)
        values = buffer("selected_keys", (rows, selected), torch.int64)
        slots = buffer("selected_slots", (rows, selected), torch.int64)
        if score.is_cuda:
            from rtp_llm.models_py.kernels.cuda.indexer_topk_keys import (
                pack_indexer_topk_keys,
                unpack_indexer_topk_keys,
            )

            pack_indexer_topk_keys(score, positions, keys)
            # Members use the complete score/global-position key. Consumers
            # need that set, not a sorted visit order for sparse attention.
            torch.topk(keys, selected, dim=-1, sorted=False, out=(values, slots))
            unpack_indexer_topk_keys(values, *output)
        else:
            # Small constructed references use the same key contract on CPU.
            bits = score.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            bits = torch.where(score == 0, 0, bits)
            ordered = torch.where(
                (bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000
            )
            upper = ordered ^ 0x80000000
            upper = torch.where(upper >= 0x80000000, upper - 0x100000000, upper)
            packed = (upper << 32) | (0xFFFFFFFF - positions.to(torch.int64))
            valid = torch.isfinite(score) & (positions >= 0)
            keys.copy_(torch.where(valid, packed, torch.iinfo(torch.int64).min))
            torch.topk(keys, selected, dim=-1, sorted=True, out=(values, slots))
            ordered = ((values >> 32) & 0xFFFFFFFF) ^ 0x80000000
            bits = torch.where(
                (ordered & 0x80000000) != 0, ordered ^ 0x80000000, ordered ^ 0xFFFFFFFF
            )
            valid = values != torch.iinfo(torch.int64).min
            output[0].fill_(-float("inf"))
            output[1].fill_(-1)
            output[0][:, :selected].copy_(
                torch.where(
                    valid,
                    bits.to(torch.int32).contiguous().view(torch.float32),
                    -float("inf"),
                )
            )
            output[1][:, :selected].copy_(
                torch.where(
                    valid,
                    (0xFFFFFFFF - (values & 0xFFFFFFFF)).to(torch.int32),
                    -1,
                )
            )
        return output

    def merge_candidates(self, running, current, *, workspace=None):
        """Merge at most 2K candidates into the same FP32/INT32 running K."""
        rows, topk = running[0].shape
        if current[0].shape != (rows, topk) or current[1].shape != (rows, topk):
            raise ValueError("running/current TopK shapes differ")

        def buffer(name, dtype):
            if workspace is not None:
                return workspace("merge." + name, (rows, 2 * topk), dtype)
            return torch.empty((rows, 2 * topk), dtype=dtype, device=running[0].device)

        scores = buffer("input_scores", torch.float32)
        positions = buffer("input_positions", torch.int32)
        scores[:, :topk].copy_(running[0])
        scores[:, topk:].copy_(current[0])
        positions[:, :topk].copy_(running[1])
        positions[:, topk:].copy_(current[1])
        return self.select_candidates(
            scores, positions, topk, workspace=workspace, prefix="merge", out=running
        )


class NativeExactIndexerTopKBackend(TorchIndexerTopKBackend):
    """Bounded GLM radix selection with the complete global-position tie key.

    The input is read-only; bounds exclude unwritten MQA columns, while holes
    and non-finite values are handled during selection. Unordered pairs feed
    SFA directly or a real 2K-to-K running merge. No separate repair or sort.
    """

    name = "native_exact"
    supports_bounded_selection: bool = True

    def select_candidates(
        self,
        score,
        positions,
        topk,
        *,
        workspace=None,
        prefix="block",
        out=None,
        starts=None,
        ends=None,
    ):
        if (
            not score.is_cuda
            or not native_exact_topk_enabled(score.device)
            or not native_candidate_selection_supported(score.shape[-1], topk)
        ):
            return super().select_candidates(
                score,
                positions,
                topk,
                workspace=workspace,
                prefix=prefix,
                out=out,
                starts=starts,
                ends=ends,
            )
        if (
            score.ndim != 2
            or score.dtype != torch.float32
            or score.stride(1) != 1
            or positions.dtype != torch.int32
            or positions.stride(-1) != 1
            or positions.shape not in (score.shape, (score.shape[1],))
            or positions.device != score.device
        ):
            raise ValueError(
                "Native exact TopK requires FP32 scores/INT32 global positions"
            )
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        rows, columns = score.shape

        def buffer(name, shape, dtype):
            return (
                workspace(prefix + ".native." + name, shape, dtype)
                if workspace is not None
                else torch.empty(shape, device=score.device, dtype=dtype)
            )

        selected_scores, selected_positions = (
            out
            if out is not None
            else (
                buffer("scores", (rows, topk), torch.float32),
                buffer("positions", (rows, topk), torch.int32),
            )
        )
        if (
            selected_scores.shape != (rows, topk)
            or selected_positions.shape != (rows, topk)
            or selected_scores.dtype != torch.float32
            or selected_positions.dtype != torch.int32
        ):
            raise ValueError("incorrect bounded TopK output buffers")
        rtp_llm_ops.dsa_select_topk_candidates(
            score, positions, starts, ends, selected_scores, selected_positions, topk
        )
        return selected_scores, selected_positions

    def select_page_rr_candidates(
        self,
        received,
        query_positions,
        topk,
        *,
        workspace,
        out,
        shard_rank,
        shards,
        page,
        start,
    ):
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        shape = (received.size(0) // shards, topk)
        scores, positions = (
            out
            if out is not None
            else (
                workspace("block.native.scores", shape, torch.float32),
                workspace("block.native.positions", shape, torch.int32),
            )
        )
        rtp_llm_ops.dsa_select_page_rr_candidates(
            received,
            query_positions,
            scores,
            positions,
            topk,
            shards,
            shard_rank,
            page,
            start,
        )
        return scores, positions


class FastIndexerTopKBackend(IndexerTopKBackend):
    name = "fast"

    def _select_flat(self, flat, score, lengths, k):
        if not (
            score.is_cuda and score.dtype == torch.float32 and k in _FAST_TOPK_VALUES
        ):
            raise RuntimeError(
                f"DSV4 fast indexer TopK requires CUDA float32 and topk=2048; got {score.device}, {score.dtype}, {k}"
            )
        from rtp_llm.models_py.kernels.cuda.fast_topk import fast_topk_v2

        return fast_topk_v2(flat, _normalize_lengths(score, flat.shape[0], lengths), k)


class PersistentIndexerTopKBackend(IndexerTopKBackend):
    name = "persistent"

    def _select_flat(self, flat, score, lengths, k):
        if not (
            score.is_cuda
            and score.dtype == torch.float32
            and k in _PERSISTENT_TOPK_VALUES
        ):
            raise RuntimeError(
                "DSV4 persistent indexer TopK requires CUDA float32 and topk in "
                f"{{512, 1024, 2048}}; got {score.device}, {score.dtype}, {k}"
            )
        rows, width, dev = int(flat.shape[0]), int(flat.shape[1]), flat.device
        if rows == 0:
            return torch.empty((0, k), dtype=torch.int32, device=dev)
        if width == 0:
            return torch.full((rows, k), -1, dtype=torch.int32, device=dev)
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        out = torch.empty((rows, k), dtype=torch.int32, device=dev)
        ws = torch.empty((1 << 20,), dtype=torch.uint8, device=dev)
        if lengths is None or lengths.is_cuda:
            cb = width
        else:
            cb = persistent_topk_bucket_bound(int(lengths.max().item()), width)
        lens = _normalize_lengths(score, rows, lengths)
        try:
            op = rtp_llm_ops.dsv4_persistent_topk if rtp_llm_ops else None
        except AttributeError:
            op = None
        if op is None:
            raise ImportError("dsv4_persistent_topk unavailable on rtp_llm_ops")
        op(flat, lens, out, ws, k, cb)
        return out


class AutoIndexerTopKBackend(IndexerTopKBackend):
    name = "auto"

    def __init__(self) -> None:
        self._fast = FastIndexerTopKBackend()
        self._persistent = PersistentIndexerTopKBackend()
        self._torch = TorchIndexerTopKBackend()

    def _select_flat(self, flat, score, lengths, k):
        return self._torch._select_flat(flat, score, lengths, k)

    def select(
        self,
        score: torch.Tensor,
        topk: int,
        *,
        lengths: Optional[torch.Tensor] = None,
        offset: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        ok = int(topk) > 0 and score.shape[-1] > 0 and lengths is None
        if ok and score.is_cuda and score.dtype == torch.float32:
            for allowed, be in (
                (_FAST_TOPK_VALUES, self._fast),
                (_PERSISTENT_TOPK_VALUES, self._persistent),
            ):
                if int(topk) in allowed:
                    try:
                        return be.select(score, topk, lengths=lengths, offset=offset)
                    except ImportError:
                        pass
        return self._torch.select(score, topk, lengths=lengths, offset=offset)


def get_indexer_topk_backend() -> IndexerTopKBackend:
    return AutoIndexerTopKBackend()


def select_indexer_topk(
    score: torch.Tensor,
    topk: int,
    *,
    lengths: Optional[torch.Tensor] = None,
    offset: int | torch.Tensor = 0,
) -> torch.Tensor:
    return get_indexer_topk_backend().select(
        score, topk, lengths=lengths, offset=offset
    )
