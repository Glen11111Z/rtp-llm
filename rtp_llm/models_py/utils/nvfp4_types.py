"""Pure data carriers and byte-capacity helpers for NVFP4 activations.

Kept in a leaf utility module so ``triton_kernels`` and ``distributed`` never
need to import higher-level ``modules.factory.linear`` implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass
class Fp8Activation:
    """Group128 E4M3 rows with TMA-aligned packed UE8M0 scale storage."""

    values: torch.Tensor
    scale_wire: torch.Tensor

    def __post_init__(self):
        if (
            self.values.ndim != 2
            or self.values.dtype != torch.float8_e4m3fn
            or not self.values.is_contiguous()
        ):
            raise ValueError("FP8 activation values must be contiguous E4M3 [M,K]")
        m, k = self.values.shape
        if (
            k % 128
            or self.scale_wire.shape != ((k + 511) // 512, (m + 3) // 4 * 4)
            or self.scale_wire.dtype != torch.int32
            or not self.scale_wire.is_contiguous()
            or self.scale_wire.device != self.values.device
        ):
            raise ValueError("FP8 activation scales must be packed UE8M0 group128")

    @property
    def shape(self):
        return self.values.shape

    @property
    def device(self):
        return self.values.device

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def is_cuda(self):
        return self.values.is_cuda


class Fp4Activation(NamedTuple):
    values: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor


def _align(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


def nvfp4_packet_capacity(rows: int, width: int, *, rowwise: bool = False) -> int:
    """Capacity for FlashInfer's E2M1 values and CUTLASS 128x4 scale layout."""
    scale_bytes = _align(4 * rows, 16) if rowwise else 16
    return (
        _align(rows * (width // 2), 16)
        + _align(rows, 128) * _align(width // 16, 4)
        + scale_bytes
    )


class PackedNvfp4Activation(NamedTuple):
    wire: torch.Tensor
    shape: torch.Size
    rowwise: bool = False

    @property
    def device(self):
        return self.wire.device

    @classmethod
    def empty(cls, rows: int, width: int, device, *, rowwise: bool = False):
        wire = torch.empty(
            nvfp4_packet_capacity(rows, width, rowwise=rowwise),
            dtype=torch.uint8,
            device=device,
        )
        return cls(wire, torch.Size((rows, width)), rowwise)

    def unpack(self, source: torch.Tensor) -> Fp4Activation:
        rows, width = self.shape
        values_end = rows * (width // 2)
        block_offset = _align(values_end, 16)
        scale_offset = block_offset + _align(rows, 128) * _align(width // 16, 4)
        scale_count = rows if self.rowwise else 1
        return Fp4Activation(
            source[:values_end].view(rows, width // 2),
            source[block_offset:scale_offset],
            source[scale_offset : scale_offset + 4 * scale_count].view(torch.float32),
        )


def decode_packet_capacity(
    rows: int, width: int, head_gate_columns: int = 0, *, rowwise: bool = False
) -> int:
    size = nvfp4_packet_capacity(rows, width, rowwise=rowwise)
    if head_gate_columns:
        size += rows * width + _align(rows, 4) * (width // 128)
        size += rows * head_gate_columns * 4
    return size


class DsaDecodeActivation(NamedTuple):
    """One packet holding FP4/FP8 activations, their scales and FP32 head gates."""

    wire: torch.Tensor
    local_hidden: torch.Tensor
    head_gate_columns: int
    rowwise: bool = False

    @classmethod
    def empty(
        cls,
        local_hidden: torch.Tensor,
        head_gate_columns: int,
        *,
        rowwise: bool = False,
    ):
        rows, width = local_hidden.shape
        size = decode_packet_capacity(rows, width, head_gate_columns, rowwise=rowwise)
        return cls(
            local_hidden.new_empty(size, dtype=torch.uint8),
            local_hidden,
            head_gate_columns,
            rowwise,
        )

    def views(self):
        rows, width = self.local_hidden.shape
        fp4_end = nvfp4_packet_capacity(rows, width, rowwise=self.rowwise)
        fp8_end = fp4_end + rows * width
        scales_end = fp8_end + _align(rows, 4) * (width // 128)
        return (
            PackedNvfp4Activation(
                self.wire[:fp4_end], self.local_hidden.shape, self.rowwise
            ),
            Fp8Activation(
                self.wire[fp4_end:fp8_end].view(torch.float8_e4m3fn).view(rows, width),
                self.wire[fp8_end:scales_end].view(torch.int32).view(width // 512, -1),
            ),
            self.wire[scales_end:]
            .view(torch.float32)
            .view(rows, self.head_gate_columns),
        )
