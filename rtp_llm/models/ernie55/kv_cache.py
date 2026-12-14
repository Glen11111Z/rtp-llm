"""ERNIE-5.5-Flash KV cache spec descriptors.

H layers (compress ratio 128) reuse the dsv4 HCA pools ``[hca_kv, hca_state,
swa_kv]``; D layers (ratio -2) use ``[d_kv, ernie_indexer_kv]`` (576-wide
absorbed-MLA latent + DSA indexer K, no compressor state, no window pool).

BF16 widths: H 1024 B, D 1152 B.  FP8 pins ``d_kv`` to 656 B (FlashMLA
container); NVFP4 uses H 288 B and D 416 B.  The indexer pool always carries
the 132 B FP8 container DeepGEMM's paged-mqa kernel walks.
"""

from typing import Optional, Sequence

from rtp_llm.models.dsv4_kv_cache import (
    HCA_KV_TAG,
    HCA_LAYER_COMPRESS_RATIO,
    HCA_STATE_TAG,
    SWA_KV_TAG,
    _make_dsv4_desc,
)
from rtp_llm.ops import DataType, KVCacheSpecDesc

D_LAYER_COMPRESS_RATIO = -2

D_KV_TAG = "d_kv"
INDEXER_KV_TAG = "ernie_indexer_kv"

H_LAYER_TAGS = (HCA_KV_TAG, HCA_STATE_TAG, SWA_KV_TAG)
D_LAYER_TAGS = (D_KV_TAG, INDEXER_KV_TAG)

_COMPRESSED_KV_KIND = "compressed_kv"
_FIXED_STATE_KIND = "fixed_state"
_SLIDING_WINDOW_KV_KIND = "sliding_window_kv"

# FlashMLA block stride alignment (576-byte multiple) for the BF16 D latent.
_MLA_BLOCK_ALIGNMENT_BYTES = 576
TOKENS_PER_BLOCK = 256


def _make_desc(
    tag: str,
    kind: str,
    entry_elems: int,
    dtype: DataType,
    compression_ratio: int = 1,
    mla_align: bool = False,
) -> KVCacheSpecDesc:
    desc = _make_dsv4_desc(tag, kind, entry_elems, dtype, compression_ratio)
    desc.block_stride_bytes_alignment = _MLA_BLOCK_ALIGNMENT_BYTES if mla_align else 0
    return desc


def _nvfp4_or_bf16_bytes(head_dim: int, nvfp4_kv: bool) -> int:
    return head_dim // 2 + head_dim // 16 if nvfp4_kv else 2 * head_dim


def build_ernie55_kv_cache_spec_descs(
    layer_num: int,
    layer_compress_ratios: Sequence[int],
    fp8_kv: bool = False,
    h_head_dim: int = 512,
    d_latent_dim: int = 576,
    indexer_head_dim: int = 128,
    *,
    nvfp4_kv: bool = False,
) -> list[list[KVCacheSpecDesc]]:
    """Per-layer descs: H = ``[hca_kv, hca_state, swa_kv]``, D = ``[d_kv, indexer]``.

    Layers past the end of ``layer_compress_ratios`` are treated as H layers.
    """
    if layer_num <= 0:
        raise ValueError(
            f"ernie55 kv cache descs require layer_num > 0, got {layer_num}"
        )
    if fp8_kv and nvfp4_kv:
        raise ValueError("ernie55 kv cache cannot enable both fp8_kv and nvfp4_kv")
    if nvfp4_kv and (h_head_dim % 16 != 0 or d_latent_dim != 576):
        raise ValueError(
            f"ernie55 nvfp4_kv requires h_head_dim%16==0 and d_latent_dim==576, got {(h_head_dim, d_latent_dim)}"
        )

    nope = d_latent_dim - 64
    h_latent_bytes = _nvfp4_or_bf16_bytes(h_head_dim, nvfp4_kv)
    d_latent_bytes = (
        nope // 2 + nope // 16 + 128
        if nvfp4_kv
        else (nope + 16 + 128 if fp8_kv else 2 * d_latent_dim)
    )
    u8 = DataType.TYPE_UINT8
    hca_kv = _make_desc(
        HCA_KV_TAG, _COMPRESSED_KV_KIND, h_latent_bytes, u8, HCA_LAYER_COMPRESS_RATIO
    )
    hca_state = _make_desc(
        HCA_STATE_TAG, _FIXED_STATE_KIND, 2 * h_head_dim, DataType.TYPE_FP32
    )
    swa_kv = _make_desc(SWA_KV_TAG, _SLIDING_WINDOW_KV_KIND, h_latent_bytes, u8)
    # The 576 B MLA alignment applies to the BF16 latent only; FP8/NVFP4 use
    # explicit byte-stride math.
    d_kv = _make_desc(
        D_KV_TAG,
        _COMPRESSED_KV_KIND,
        d_latent_bytes,
        u8,
        mla_align=not fp8_kv and not nvfp4_kv,
    )
    indexer_kv = _make_desc(
        INDEXER_KV_TAG, _COMPRESSED_KV_KIND, indexer_head_dim + 4, u8
    )

    ratios = list(layer_compress_ratios)
    layer_descs: list[list[KVCacheSpecDesc]] = []
    for layer_id in range(layer_num):
        ratio = ratios[layer_id] if layer_id < len(ratios) else HCA_LAYER_COMPRESS_RATIO
        if ratio == HCA_LAYER_COMPRESS_RATIO:
            layer_descs.append([hca_kv, hca_state, swa_kv])
        elif ratio == D_LAYER_COMPRESS_RATIO:
            layer_descs.append([d_kv, indexer_kv])
        else:
            raise ValueError(
                f"ERNIE-5.5 only supports compress ratios 128 (H) and -2 (D), "
                f"got {ratio} at layer {layer_id}"
            )
    return layer_descs


def build_ernie55_dspark_kv_cache_spec_descs(
    layer_num: int, h_head_dim: int = 512, *, nvfp4_kv: bool = False
) -> list[list[KVCacheSpecDesc]]:
    """Per-layer ``swa_kv``-only descriptors for the ERNIE-5.5 DSpARK draft."""
    if layer_num <= 0:
        raise ValueError(
            f"ernie55 dspark kv cache descs require layer_num > 0, got {layer_num}"
        )
    if nvfp4_kv and h_head_dim % 16 != 0:
        raise ValueError(
            f"ernie55 dspark nvfp4_kv requires h_head_dim % 16 == 0, got {h_head_dim}"
        )
    swa_kv = _make_desc(
        SWA_KV_TAG,
        _SLIDING_WINDOW_KV_KIND,
        _nvfp4_or_bf16_bytes(h_head_dim, nvfp4_kv),
        DataType.TYPE_UINT8,
    )
    return [[swa_kv] for _ in range(layer_num)]


def resolve_ernie55_tokens_per_block(
    tokens_per_block: int, framework_default: int = 64
) -> Optional[int]:
    """Promote the physical block size to 256 (dsv4 convention) from the default."""
    return TOKENS_PER_BLOCK if tokens_per_block == framework_default else None
