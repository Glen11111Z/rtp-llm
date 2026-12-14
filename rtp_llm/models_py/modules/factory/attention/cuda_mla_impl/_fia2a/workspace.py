"""TP-group output storage; each graph keeps the generation it captured."""

import cutlass
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import triton
import tvm_ffi

from rtp_llm.models_py.distributed.symm_mem import (
    rendezvous_symmetric_workspace,
    symmetric_workspace_phase,
)

from .ops import CONTROL_SIZE
from .pull_merge import compile_pull_merge, warps_for


class _OutputBuffers:
    def __init__(self, heads, capacity, device, dtype, group=None):
        self.capacity = capacity
        self.world = dist.get_world_size(group) if group is not None else 1
        if heads <= 0 or heads % self.world != 0:
            raise ValueError(
                f"FIA2A heads ({heads}) must be positive and divisible by world ({self.world})"
            )
        local_heads = heads // self.world
        allocate = symm.empty if group is not None else torch.empty
        with symmetric_workspace_phase(group, "fia2a_output_allocation"):
            self.output = allocate(
                (self.world, capacity, local_heads, 512), dtype=dtype, device=device
            )
            self.lse = allocate(
                (self.world, capacity, local_heads), dtype=torch.float32, device=device
            )
            if group is not None:
                # The producer publishes completion into each peer's ready slot.
                self.control = symm.empty(
                    (CONTROL_SIZE,), dtype=torch.int64, device=device
                )
        if group is not None:
            self.handles = rendezvous_symmetric_workspace(
                group, "fia2a_output", self.output, self.lse, self.control
            )
        with symmetric_workspace_phase(group, "fia2a_output_mapping"):
            if group is None:
                pointers = [(self.output.data_ptr(), self.lse.data_ptr())]
                self.output_ptrs = (cutlass.Int64(self.output.data_ptr()),)
            else:
                pointers = list(
                    zip(self.handles[0].buffer_ptrs, self.handles[1].buffer_ptrs)
                )
                self.output_ptrs = tuple(
                    cutlass.Int64(p) for p in self.handles[0].buffer_ptrs
                )
                self.control_peers = torch.tensor(
                    self.handles[2].buffer_ptrs, device=device, dtype=torch.int64
                )
                self.control.zero_()
            self.pointers = torch.tensor(pointers, device=device, dtype=torch.int64)
            if group is not None:
                torch.cuda.synchronize(device)


class _AllToAllBuffers:
    """Direct O/LSE sources and replay epochs for a serial TP group.

    No consumption barrier: a layer's following TP collective orders each
    rank's next source write after every peer's reads of the current sources.
    """

    def __init__(self, heads, capacity, device, group):
        self.capacity = capacity
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        if not (1 <= self.world <= 32):
            raise ValueError(
                f"FIA2A all-to-all requires 1 <= world <= 32, got {self.world}"
            )
        if heads <= 0 or heads % self.world != 0:
            raise ValueError(
                f"FIA2A heads ({heads}) must be positive and divisible by world ({self.world})"
            )
        self.local_heads = heads // self.world
        # Match local producer storage (world=1), while making its final O/LSE
        # readable by peers. Split partials themselves remain private FP32.
        with symmetric_workspace_phase(group, "fia2a_all_to_all_allocation"):
            self.output = symm.empty(
                (1, capacity, heads, 512), dtype=torch.bfloat16, device=device
            )
            self.lse = symm.empty(
                (1, capacity, heads), dtype=torch.float32, device=device
            )
            self.control = symm.empty((CONTROL_SIZE,), dtype=torch.int64, device=device)
        self.handles = rendezvous_symmetric_workspace(
            group, "fia2a_all_to_all", self.output, self.lse, self.control
        )
        with symmetric_workspace_phase(group, "fia2a_all_to_all_mapping"):
            pointers = list(
                zip(self.handles[0].buffer_ptrs, self.handles[1].buffer_ptrs)
            )
            self.peers = torch.tensor(pointers, dtype=torch.int64, device=device)
            self.control_peers = torch.tensor(
                self.handles[2].buffer_ptrs, dtype=torch.int64, device=device
            )
            self.sm_count = torch.cuda.get_device_properties(
                device
            ).multi_processor_count
            self.warps = warps_for(self.world)
            self.kernel = compile_pull_merge(
                self.world, self.local_heads, heads, self.warps
            )
            self.control.zero_()
            torch.cuda.synchronize(device)

    def combine(self, rows):
        output = self.output.new_empty(self.local_heads, rows, 512)
        if rows == 0:
            return output
        # At most one CTA per SM; each warp owns an output row.
        ctas = min(self.sm_count, triton.cdiv(rows * self.local_heads, self.warps))
        with tvm_ffi.use_torch_stream():
            self.kernel(
                self.peers,
                self.control_peers,
                output,
                cutlass.Int32(rows),
                cutlass.Int32(self.rank),
                cutlass.Int32(ctas),
            )
        return output


class FIA2AWorkspace:
    """Growing local/peer allocations per wire dtype for one serial TP group.

    Backend instances retain their allocation when a later eager step grows the
    group's capacity. Captured pointers and rendezvous handles then remain valid.
    No allocation is keyed by every historical batch size.
    """

    def __init__(self, communicator):
        self.communicator = communicator
        self.buffers = {}
        self.all_to_all_buffers = None
        self._retired_buffers = []
        self._retired_all_to_all = []
        self.prepared = set()

    def acquire_all_to_all(self, rows):
        current = self.all_to_all_buffers
        if current is None or current.capacity < rows:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "FIA2A all-to-all buffers must be prepared before graph capture"
                )
            capacity = max(16, 1 << (max(rows, 1) - 1).bit_length())
            replacement = _AllToAllBuffers(
                self.communicator.heads,
                capacity,
                self.communicator.device,
                self.communicator.group,
            )
            if current is not None:
                self._retired_all_to_all.append(current)
            current = self.all_to_all_buffers = replacement
        return current

    def acquire(self, rows, splits, fused):
        dtype = torch.bfloat16 if splits == 1 else torch.float32
        key = (fused, dtype)
        current = self.buffers[key] if key in self.buffers else None
        required = rows * splits
        if current is None or current.capacity < required:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "FIA2A workspace must be prepared before graph capture"
                )
            # Geometric growth avoids rendezvous on each eager batch-size change.
            capacity = max(16, 1 << (max(required, 1) - 1).bit_length())
            replacement = _OutputBuffers(
                self.communicator.heads,
                capacity,
                self.communicator.device,
                dtype,
                self.communicator.group if fused else None,
            )
            if current is not None:
                self._retired_buffers.append(current)
            current = self.buffers[key] = replacement
        return current


_workspaces = {}
try:
    from rtp_llm.models_py.distributed.collective_torch import register_destroy_hook

    register_destroy_hook(_workspaces.clear)
except ImportError:
    pass


def get_workspace(communicator):
    device = torch.device(communicator.device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        communicator.group,
        index,
        communicator.heads,
        communicator.q_dim,
        communicator.latent_dim,
        communicator.dtype,
    )
    if key not in _workspaces:
        _workspaces[key] = FIA2AWorkspace(communicator)
    return _workspaces[key]
