"""ERNIE-5.5 CP varlen all-gather: AOT row-gather restore + side-stream overlap.

Extends ``dsv41.cp`` without modifying it: the CP varlen gather/restore uses a
128-bit AOT CUDA row-gather when eligible and can run on a side stream.
"""

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import torch

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv41._cp_collectives import borrowed_all_gather
from rtp_llm.models_py.modules.dsv41._profiler import record_function_range
from rtp_llm.models_py.modules.dsv41.cp import (
    _DEFAULT_CP_PROFILE_NAME,
    CPContext,
    _cp_all_gather_into_empty,
    _cp_restore_gathered_full_2d,
)

try:
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_cp_row_gather as _CPP_CP_ROW_GATHER,
    )

    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
except Exception:
    _CPP_CP_ROW_GATHER = None


def _fast_row_gather_2d(
    gathered: torch.Tensor,
    indices: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather rows via 128-bit AOT CUDA C++ kernel when eligible, else index_select."""
    if (
        _CPP_CP_ROW_GATHER is not None
        and gathered.is_cuda
        and gathered.dim() == 2
        and gathered.is_contiguous()
        and gathered.size(1) > 0
        and (gathered.size(1) * gathered.element_size()) % 16 == 0
        and (gathered.data_ptr() & 15) == 0
        and indices.is_cuda
        and indices.device == gathered.device
        and indices.dim() == 1
        and indices.dtype in (torch.int64, torch.int32)
        and indices.stride(0) > 0
        and (
            out is None
            or (
                out.is_cuda
                and out.device == gathered.device
                and out.dim() == 2
                and out.is_contiguous()
                and out.dtype == gathered.dtype
                and out.size(0) == indices.size(0)
                and out.size(1) == gathered.size(1)
                and (out.data_ptr() & 15) == 0
                and not torch._C._overlaps(out, gathered)
                and not torch._C._overlaps(out, indices)
            )
        )
    ):
        return _CPP_CP_ROW_GATHER(gathered, indices, out)
    if out is not None:
        torch.index_select(gathered, 0, indices, out=out)
        return out
    return gathered.index_select(0, indices)


def _restore_full_2d(
    gathered: torch.Tensor,
    cp_ctx: CPContext,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``dsv41`` restore, with the AOT row gather on its non-prefix path."""
    if cp_ctx.gather_restore_positions is None and not cp_ctx.unpad_restore_is_prefix:
        return _fast_row_gather_2d(gathered, cp_ctx.unpad_restore, out=out)
    return _cp_restore_gathered_full_2d(gathered, cp_ctx, out=out)


def cp_all_gather_full_varlen(
    local_flat: torch.Tensor,
    cp_ctx: CPContext,
    *,
    profile_name: Optional[str] = None,
    replay_only: bool = False,
) -> torch.Tensor:
    """Varlen all-gather ``[chunk_length, *F]`` -> ``[seq_len_full, *F]`` over CP.

    Same contract as ``dsv41.cp.cp_all_gather_full_varlen`` but restores rows
    through :func:`_fast_row_gather_2d`.
    """
    profile_name = profile_name or f"{_DEFAULT_CP_PROFILE_NAME}.varlen"
    trailing = local_flat.shape[1:]
    local_2d = local_flat.reshape(cp_ctx.chunk_length, -1).contiguous()
    # A prefix restore can return a view. Borrow the transport buffer only
    # when restore materializes a private tensor before the scope ends.
    materializes = (
        replay_only
        or not cp_ctx.unpad_restore_is_prefix
        or cp_ctx.gather_restore_positions is not None
    )
    scope = borrowed_all_gather(local_2d, Group.TP) if materializes else nullcontext()
    with scope as gathered:
        if gathered is None:
            with record_function_range(f"{profile_name}.launch"):
                gathered = _cp_all_gather_into_empty(local_2d, group=Group.TP)
        with record_function_range(f"{profile_name}.restore"):
            full = (
                _fast_row_gather_2d(gathered, cp_ctx.unpad_restore)
                if replay_only
                else _restore_full_2d(gathered, cp_ctx)
            )
    return full.view((full.shape[0],) + trailing)


_CP_VARLEN_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_cp_varlen_comm_stream(device: torch.device) -> torch.cuda.Stream:
    """Return per-device CUDA stream for overlapped CP varlen gather."""
    dev_idx = 0 if device.index is None else int(device.index)
    try:
        return _CP_VARLEN_COMM_STREAMS[dev_idx]
    except KeyError:
        stream = torch.cuda.Stream(device=device, priority=0)
        _CP_VARLEN_COMM_STREAMS[dev_idx] = stream
        return stream


@dataclass
class CPVarlenAsyncWorkspace:
    """Per-forward reusable CUDA scratch buffers for async CP varlen gather/restore."""

    _gathered_u8: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _full_u8: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _done_event: Optional[torch.cuda.Event] = field(
        default=None, init=False, repr=False
    )

    def acquire_event(self) -> torch.cuda.Event:
        if self._done_event is None:
            self._done_event = torch.cuda.Event()
        return self._done_event

    @staticmethod
    def _alloc_u8_view(
        existing: Optional[torch.Tensor],
        shape: Tuple[int, int],
        dtype: torch.dtype,
        elem_bytes: int,
        device: torch.device,
        comm_stream: torch.cuda.Stream,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows, cols = shape
        need_bytes = rows * cols * elem_bytes
        buf = existing
        if buf is None or buf.device != device or int(buf.numel()) < need_bytes:
            if buf is not None and buf.is_cuda:
                buf.record_stream(comm_stream)
            cap_bytes = max(((need_bytes + 511) // 512) * 512, 512)
            buf = torch.empty((cap_bytes,), dtype=torch.uint8, device=device)
        return buf, buf[:need_bytes].view(dtype).view(rows, cols)

    def gathered_view(self, rows, cols, dtype, elem_bytes, device, comm_stream):
        self._gathered_u8, view = self._alloc_u8_view(
            self._gathered_u8, (rows, cols), dtype, elem_bytes, device, comm_stream
        )
        return view

    def full_view(self, rows, cols, dtype, elem_bytes, device, comm_stream):
        self._full_u8, view = self._alloc_u8_view(
            self._full_u8, (rows, cols), dtype, elem_bytes, device, comm_stream
        )
        return view


_CP_VARLEN_ASYNC_MIN_LOCAL_ROWS = 4096
_CP_VARLEN_ASYNC_MIN_GATHER_BYTES = 32 * 1024 * 1024


def should_async_overlap_cp_varlen(
    local_rows: int,
    gather_rows: int,
    cols: int,
    elem_bytes: int,
) -> bool:
    """Return True when side-stream CP varlen overlap beats cross-stream overhead."""
    if local_rows < _CP_VARLEN_ASYNC_MIN_LOCAL_ROWS or cols <= 0 or elem_bytes <= 0:
        return False
    return (gather_rows * cols * elem_bytes) >= _CP_VARLEN_ASYNC_MIN_GATHER_BYTES


@dataclass
class CPVarlenAsyncHandle:
    """In-flight handle for :func:`cp_all_gather_full_varlen_async`."""

    full_tensor: torch.Tensor
    done_event: Optional[torch.cuda.Event] = None
    work: Any = None
    local_ref: Optional[torch.Tensor] = None
    gathered_ref: Optional[torch.Tensor] = None
    profile_name: str = f"{_DEFAULT_CP_PROFILE_NAME}.varlen.async"


def cp_all_gather_full_varlen_async(
    local_flat: torch.Tensor,
    cp_ctx: CPContext,
    *,
    workspace: Optional[CPVarlenAsyncWorkspace] = None,
    profile_name: Optional[str] = None,
    replay_only: bool = False,
) -> CPVarlenAsyncHandle:
    """Launch CP varlen ``all_gather`` + ``row_gather`` restore on a side stream."""
    profile_name = profile_name or f"{_DEFAULT_CP_PROFILE_NAME}.varlen.async"
    world_size = 1
    if (
        local_flat.is_cuda
        and torch.distributed.is_initialized()
        and cp_ctx.cp_size > 1
        and cp_ctx.chunk_length > 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        process_group = collective_torch._get_group(Group.TP)
        world_size = torch.distributed.get_world_size(process_group)
    if world_size <= 1:
        full = cp_all_gather_full_varlen(
            local_flat, cp_ctx, profile_name=profile_name, replay_only=replay_only
        )
        return CPVarlenAsyncHandle(full_tensor=full, profile_name=profile_name)

    trailing = local_flat.shape[1:]
    local_2d = local_flat.reshape(cp_ctx.chunk_length, -1).contiguous()
    H = int(local_2d.shape[1])
    gather_rows = world_size * int(local_2d.shape[0])
    dtype = local_2d.dtype
    elem_bytes = local_2d.element_size()
    device = local_2d.device

    compute_stream = torch.cuda.current_stream(device)
    comm_stream = _get_cp_varlen_comm_stream(device)
    comm_stream.wait_stream(compute_stream)

    ws = workspace if workspace is not None else CPVarlenAsyncWorkspace()
    gathered = ws.gathered_view(gather_rows, H, dtype, elem_bytes, device, comm_stream)
    use_prefix_view = (
        (not replay_only)
        and cp_ctx.unpad_restore_is_prefix
        and cp_ctx.gather_restore_positions is None
    )
    out_rows = (
        int(cp_ctx.unpad_restore.shape[0]) if replay_only else cp_ctx.seq_len_full
    )
    out_buf = (
        None
        if use_prefix_view
        else ws.full_view(out_rows, H, dtype, elem_bytes, device, comm_stream)
    )

    local_2d.record_stream(comm_stream)
    gathered.record_stream(comm_stream)
    if out_buf is not None:
        out_buf.record_stream(comm_stream)

    with torch.cuda.stream(comm_stream):
        with record_function_range(f"{profile_name}.launch"):
            work = torch.distributed.all_gather_into_tensor(
                gathered,
                local_2d,
                group=process_group,
                async_op=True,
            )
            if work is not None:
                work.wait()
        with record_function_range(f"{profile_name}.restore"):
            if replay_only:
                full_2d = _fast_row_gather_2d(
                    gathered, cp_ctx.unpad_restore, out=out_buf
                )
            else:
                full_2d = _restore_full_2d(gathered, cp_ctx, out=out_buf)
        done_event = ws.acquire_event()
        done_event.record(comm_stream)

    return CPVarlenAsyncHandle(
        full_tensor=full_2d.view((full_2d.shape[0],) + trailing),
        done_event=done_event,
        work=work,
        local_ref=local_2d,
        gathered_ref=gathered,
        profile_name=profile_name,
    )


def cp_wait_gather_full_varlen(handle: CPVarlenAsyncHandle) -> torch.Tensor:
    """Join compute stream onto an async CP varlen gather+restore handle."""
    if handle.done_event is not None:
        compute_stream = torch.cuda.current_stream(handle.full_tensor.device)
        with record_function_range(f"{handle.profile_name}.wait"):
            compute_stream.wait_event(handle.done_event)
    handle.local_ref = None
    handle.gathered_ref = None
    handle.work = None
    return handle.full_tensor
