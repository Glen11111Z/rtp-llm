"""AllGather of independently quantized NVFP4 source shards."""

import torch
import torch.distributed as dist

from rtp_llm.models_py.utils.module_profiler import profile_scope
from rtp_llm.models_py.utils.nvfp4_types import (
    DsaDecodeActivation,
    Fp4Activation,
    PackedNvfp4Activation,
    _align,
    decode_packet_capacity,
    nvfp4_packet_capacity,
)


class DecodeNvfp4AllGather:
    def __init__(self, group, direct):
        self.group = group
        self.direct = direct

    def gather_gemm_layout(self, packet):
        """Publish final activation fields into the serialized AG workspace."""
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        if type(packet) is DsaDecodeActivation:
            local_shape = packet.local_hidden.shape
            gate_cols = packet.head_gate_columns
        else:
            local_shape = packet.shape
            gate_cols = 0
        local_rows, width = local_shape
        wire = packet.wire
        if (
            self.direct is None
            or self.group.size() != 4
            or width != 7168
            or local_rows <= 0
            or local_rows % 4
            or not packet.rowwise
            or gate_cols not in (0, 96)
            or not self.direct.can_gather_packed(wire.numel())
        ):
            return None
        try:
            custom_ag_decode_nvfp4 = rtp_llm_ops.custom_all_gather_decode_nvfp4
        except AttributeError:
            return None
        if torch.cuda.get_device_capability(wire.device) != (10, 3):
            return None
        # Never branch collective selection on rank-local contiguity or pointer
        # alignment, which could send ranks down different collectives and hang.
        if not wire.is_contiguous():
            wire = wire.contiguous()
        if wire.data_ptr() % 16:
            wire = wire.clone()

        rows = local_rows * self.group.size()
        fp4_bytes = nvfp4_packet_capacity(rows, width, rowwise=True)
        output = self.direct.storage["values"][: self.group.size() * wire.numel()]
        blocks = min(
            max(8, (wire.numel() + 16383) // 16384), self.direct.counters.numel()
        )
        with profile_scope("RTP::attention.decode.nvfp4_gemm_layout_ag"):
            custom_ag_decode_nvfp4(
                wire.view(1, -1),
                output.view(self.group.size(), -1),
                self.direct.storage["semaphores"],
                self.direct.pointers["values"],
                self.direct.pointers["semaphores"],
                self.direct.rank,
                blocks,
                local_rows,
            )
        fp4_packet = PackedNvfp4Activation(
            output[:fp4_bytes], torch.Size((rows, width)), True
        )
        fp4 = fp4_packet.unpack(output)
        if not gate_cols:
            return fp4, (fp4.values, fp4.block_scales.T[:rows]), fp4.scale
        fp8_end = fp4_bytes + rows * width
        scales_end = fp8_end + rows * (width // 128)
        gate_end = scales_end + rows * gate_cols * 4
        fp8 = output[fp4_bytes:fp8_end].view(torch.float8_e4m3fn).view(rows, width)
        scales = output[fp8_end:scales_end].view(torch.int32).view(width // 512, rows).T
        head_gate = (
            output[scales_end:gate_end].view(torch.float32).view(rows, gate_cols)
        )
        return fp4, (fp8, scales), head_gate

    def __call__(self, packet):
        gathered = self.gather_gemm_layout(packet)
        if gathered is not None:
            return gathered
        return self.gather_and_unpack(packet)

    def gather_and_unpack(self, packet):
        from rtp_llm.models_py.triton_kernels.common.nvfp4 import unpack_decode_nvfp4

        wire = packet.wire.contiguous()
        tp_size = self.group.size()
        with profile_scope("RTP::attention.decode.nvfp4_packet_ag"):
            if self.direct is not None and self.direct.can_gather_packed(wire.numel()):
                gathered = self.direct.all_gather_packed(wire)
            else:
                gathered = wire.new_empty(tp_size * wire.numel())
                dist.all_gather_into_tensor(gathered, wire, group=self.group)
        with profile_scope("RTP::attention.decode.nvfp4_unpack"):
            return unpack_decode_nvfp4(gathered, packet, tp_size)


def _pack_nvfp4(local):
    values, block_scales, scale = local
    values_bytes = values.reshape(-1).view(torch.uint8)
    block_bytes = block_scales.reshape(-1).view(torch.uint8)
    # Each field and the next rank's packet start on a 16-byte boundary.
    values_end = values_bytes.numel()
    block_offset = _align(values_end, 16)
    block_end = block_offset + block_bytes.numel()
    scale_offset = _align(block_end, 16)
    padding = values_bytes.new_zeros(16)
    packet = torch.cat(
        (
            values_bytes,
            padding[: block_offset - values_end],
            block_bytes,
            padding[: scale_offset - block_end],
            scale.view(torch.uint8),
            padding[:12],
        )
    )

    def unpack(source):
        return Fp4Activation(
            source[:values_end].view(values.dtype).view(values.shape),
            source[block_offset:block_end]
            .view(block_scales.dtype)
            .view(block_scales.shape),
            source[scale_offset : scale_offset + 4].view(torch.float32),
        )

    return packet, unpack


def all_gather_nvfp4_gemm(hidden, projection, group, *, overlap, direct=None):
    if overlap and direct is not None:
        raise ValueError("NVFP4 Direct AllGather runs on one stream")
    world_size = group.size()
    rows = hidden.shape[0]
    if type(hidden) is PackedNvfp4Activation:
        packet, unpack = hidden.wire.contiguous(), hidden.unpack
        local = unpack(packet)
    else:
        with profile_scope("RTP::attention.kda.fp4_quantize_local"):
            local = projection.quantize_dynamic(hidden)
        with profile_scope("RTP::attention.kda.fp4_pack"):
            packet, unpack = _pack_nvfp4(local)
    output = packet.new_empty(
        (world_size * rows, projection.output_size), dtype=torch.bfloat16
    )
    out_views = output.split(rows)
    with profile_scope("RTP::attention.kda.fp4_prepare_gemm"):
        gemms = projection.prepare_quantized_gemms(
            local,
            out_views[group.rank()],
            num_streams=2 if overlap else 1,
        )

    def consume(source, rank, lane):
        with profile_scope("RTP::attention.kda.fp4_shard_gemm"):
            projection.forward_quantized(
                unpack(source),
                out=out_views[rank],
                gemm=gemms[lane],
            )

    if overlap:
        from torch.distributed import _symmetric_memory as symm

        gathered = packet.new_empty(world_size * packet.numel())
        compute = torch.cuda.current_stream(packet.device)
        side = symm._get_backend_stream()

        def consume_on_current_stream(shard, rank):
            # As in FP8, each stream owns both the copy and its consumer.
            # CUTLASS needs a different workspace on each of those streams.
            lane = int(torch.cuda.current_stream(packet.device) != compute)
            consume(shard[0], rank, lane)

        from rtp_llm.models_py.distributed.symm_mem import symm_mem_rendezvous_env

        try:
            with profile_scope("RTP::attention.kda.fp4_packet_ag_overlap"):
                with symm_mem_rendezvous_env():
                    symm._pipelined_multi_all_gather_and_consume(
                        [packet],
                        consume_on_current_stream,
                        [gathered],
                        group.group_name,
                        ag_out_needed=False,
                    )
        except BaseException:
            # The helper normally joins its side stream before returning.
            # Keep the buffers and CUTLASS workspace live on a failed launch too.
            compute.wait_stream(side)
            raise
    else:
        if direct is not None and direct.can_gather_packed(packet.numel()):
            with profile_scope("RTP::attention.kda.fp4_packet_ag_direct"):
                gathered = direct.all_gather_packed(packet)
        else:
            gathered = packet.new_empty(world_size * packet.numel())
            with profile_scope("RTP::attention.kda.fp4_packet_ag_nccl"):
                dist.all_gather_into_tensor(gathered, packet, group=group)
        for rank, shard in enumerate(gathered.split(packet.numel())):
            consume(shard, rank, 0)
    return output


__all__ = [
    "DecodeNvfp4AllGather",
    "all_gather_nvfp4_gemm",
    "decode_packet_capacity",
]
