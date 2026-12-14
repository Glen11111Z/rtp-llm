"""Hy4-flash heterogeneous KV cache spec descriptors (hy_kv, indexer_kv, swa_kv, dfly_anchor)."""

from typing import Optional

from rtp_llm.ops import (
    CacheCapacityPolicyDesc,
    CacheGroupType,
    CacheReusePolicyDesc,
    CacheTailPolicyDesc,
    DataType,
    HybridAttentionType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)

HY_KV_TAG = "hy_kv"
INDEXER_KV_TAG = "indexer_kv"
SWA_KV_TAG = "swa_kv"
DFLY_ANCHOR_TAG = "dfly_anchor"

HY_KV_ENTRY_ELEMS = 576
HY_KV_ENTRY_BYTES_FP8 = 656
HY_KV_ENTRY_BYTES_NVFP4 = 432
HY_INDEXER_KV_ENTRY_ELEMS = 128
HY_INDEXER_KV_ENTRY_BYTES_FP8 = 132
HY_INDEXER_KV_ENTRY_BYTES_NVFP4 = 80
HY_KV_BLOCK_STRIDE_ALIGNMENT = 4608
HY_CACHE_KEY_HASH_SEED = 0x485934464C415348

_DEFAULT_TOKENS_PER_BLOCK = 64
_DEFAULT_SWA_ACTIVE_TAIL_BLOCKS = 2


def hy4_opt(d: dict, key: str, default=None):
    """Dict lookup with default (shared by the hy4flash config helpers)."""
    return d[key] if key in d else default


def hy4_cfg_compressed_indexer(cfg: dict) -> bool:
    """Whether a hy4 text config selects the compressed indexer layout."""
    if "use_compressed_indexer" in cfg:
        return bool(cfg["use_compressed_indexer"])
    return any(
        k in cfg
        for k in (
            "compressed_indexer_compress_ratio",
            "compressed_indexer_group_topk",
            "compressed_indexer_num_attention_heads",
            "compressed_indexer_head_dim",
        )
    )


def _hy4_desc(tag: str, entry_elems: int, dtype: DataType):
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.dtype = desc.entry_dtype = dtype
    desc.entry_elems = entry_elems
    desc.cache_type = KVCacheSpecType.OPAQUE_KV
    desc.is_state_cache = False
    desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
    desc.compression_ratio = 1
    desc.block_stride_bytes_alignment = (
        HY_KV_BLOCK_STRIDE_ALIGNMENT
        if dtype != DataType.TYPE_UINT8 and entry_elems == HY_KV_ENTRY_ELEMS
        else 0
    )
    return desc


def _tokens_per_block(tokens_per_block: int) -> int:
    return (
        int(tokens_per_block)
        if int(tokens_per_block) > 0
        else _DEFAULT_TOKENS_PER_BLOCK
    )


def _anchor_window(gen_num_per_cycle: int) -> int:
    return max(2, max(0, int(gen_num_per_cycle)) + 2)


def _apply_tail_swa_policy(
    desc: KVCacheSpecDesc,
    *,
    active_tail_blocks: int,
    enable_prefix_reuse: bool,
    explicit_pool_blocks: Optional[int],
    min_pool_blocks: int = 2,
) -> None:
    desc.group_type = CacheGroupType.SWA
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = enable_prefix_reuse
    desc.reuse = reuse
    tail = CacheTailPolicyDesc()
    tail.active_tail_blocks = int(active_tail_blocks)
    tail.validate_tail_blocks = True
    desc.tail = tail
    if explicit_pool_blocks is not None and int(explicit_pool_blocks) > 0:
        capacity = CacheCapacityPolicyDesc()
        capacity.explicit_block_num = max(
            int(min_pool_blocks), int(explicit_pool_blocks)
        )
        capacity.charge_to_paged_budget = True
        desc.capacity = capacity
    else:
        desc.capacity = None


def dfly_anchor_shard_elems(hidden_size: int, num_draft_layers: int) -> int:
    """Bf16 elements per layer in DFLY's sharded paged anchor store (padded to 64)."""
    n = max(1, int(num_draft_layers))
    shard = (int(hidden_size) + n - 1) // n
    return max(64, ((shard + 63) // 64) * 64)


def compute_swa_active_tail_blocks(
    sliding_window_size: int, tokens_per_block: int
) -> int:
    if sliding_window_size <= 0 or tokens_per_block <= 0:
        return _DEFAULT_SWA_ACTIVE_TAIL_BLOCKS
    window_blocks = (int(sliding_window_size) - 1 + int(tokens_per_block) - 1) // int(
        tokens_per_block
    )
    return max(_DEFAULT_SWA_ACTIVE_TAIL_BLOCKS, window_blocks + 1)


def _apply_swa_policy(
    desc: KVCacheSpecDesc,
    sliding_window_size: int,
    tokens_per_block: int,
    explicit_pool_blocks: Optional[int],
) -> None:
    _apply_tail_swa_policy(
        desc,
        active_tail_blocks=compute_swa_active_tail_blocks(
            sliding_window_size, tokens_per_block
        ),
        enable_prefix_reuse=True,
        explicit_pool_blocks=explicit_pool_blocks,
    )


def _apply_dfly_anchor_policy(
    desc,
    gen_num_per_cycle: int,
    tokens_per_block: int,
    explicit_pool_blocks: Optional[int] = None,
) -> None:
    _apply_tail_swa_policy(
        desc,
        active_tail_blocks=compute_swa_active_tail_blocks(
            _anchor_window(gen_num_per_cycle), tokens_per_block
        ),
        enable_prefix_reuse=False,
        explicit_pool_blocks=explicit_pool_blocks,
        min_pool_blocks=compute_swa_active_tail_blocks(
            _anchor_window(gen_num_per_cycle), tokens_per_block
        ),
    )


def _resolve_kv_entry(
    use_nvfp4: bool,
    use_fp8: bool,
    nvfp4_bytes: int,
    fp8_bytes: int,
    default_elems: int,
    default_dtype: DataType,
):
    if use_nvfp4:
        return nvfp4_bytes, DataType.TYPE_UINT8
    if use_fp8:
        return fp8_bytes, DataType.TYPE_UINT8
    return int(default_elems), default_dtype


def build_hy4_kv_cache_spec_descs(
    layer_types,
    dtype: DataType = DataType.TYPE_BF16,
    indexer_types=None,
    indexer_entry_elems: int = HY_INDEXER_KV_ENTRY_ELEMS,
    *,
    sliding_window_size: int = 0,
    tokens_per_block: int = 0,
    swa_pool_blocks: Optional[int] = None,
    is_mtp: bool = False,
    gen_num_per_cycle: int = 5,
    dfly_anchor_pool_blocks: Optional[int] = None,
    fp8_kv: bool = False,
    fp8_indexer_kv: Optional[bool] = None,
    nvfp4_kv: bool = False,
    nvfp4_indexer_kv: Optional[bool] = None,
):
    if nvfp4_kv and fp8_kv:
        raise ValueError(
            "HY4_KV_MODE_CONFLICT: fp8_kv and nvfp4_kv cannot both be True"
        )
    mla_elems, mla_dtype = _resolve_kv_entry(
        nvfp4_kv,
        fp8_kv,
        HY_KV_ENTRY_BYTES_NVFP4,
        HY_KV_ENTRY_BYTES_FP8,
        HY_KV_ENTRY_ELEMS,
        dtype,
    )
    hy_kv = _hy4_desc(HY_KV_TAG, mla_elems, mla_dtype)
    eff_tpb = _tokens_per_block(tokens_per_block)
    if is_mtp:
        anchor_desc = _hy4_desc(DFLY_ANCHOR_TAG, int(indexer_entry_elems), dtype)
        eff_anchor = (
            max(2, int(dfly_anchor_pool_blocks))
            if dfly_anchor_pool_blocks is not None and int(dfly_anchor_pool_blocks) > 0
            else None
        )
        _apply_dfly_anchor_policy(anchor_desc, gen_num_per_cycle, eff_tpb, eff_anchor)
        return [[hy_kv, anchor_desc] for _ in layer_types]

    std_idx = int(indexer_entry_elems) == HY_INDEXER_KV_ENTRY_ELEMS
    use_nvfp4_idx = (
        bool(nvfp4_kv and std_idx)
        if nvfp4_indexer_kv is None
        else bool(nvfp4_indexer_kv)
    )
    use_fp8_idx = (
        bool(not use_nvfp4_idx and fp8_kv and std_idx)
        if fp8_indexer_kv is None
        else bool(fp8_indexer_kv)
    )
    idx_elems, idx_dtype = _resolve_kv_entry(
        use_nvfp4_idx,
        use_fp8_idx,
        HY_INDEXER_KV_ENTRY_BYTES_NVFP4,
        HY_INDEXER_KV_ENTRY_BYTES_FP8,
        indexer_entry_elems,
        dtype,
    )
    indexer_kv = _hy4_desc(INDEXER_KV_TAG, idx_elems, idx_dtype)
    swa_kv = _hy4_desc(SWA_KV_TAG, mla_elems, mla_dtype)
    eff_swa = (
        max(2, int(swa_pool_blocks))
        if swa_pool_blocks is not None and int(swa_pool_blocks) > 0
        else None
    )
    _apply_swa_policy(swa_kv, int(sliding_window_size), eff_tpb, eff_swa)
    descs = []
    for i, lt in enumerate(layer_types):
        if lt != "indexed_attention":
            descs.append([swa_kv])
        elif (
            indexer_types is None
            or i >= len(indexer_types)
            or str(indexer_types[i]) == "full"
        ):
            descs.append([hy_kv, indexer_kv])
        else:
            descs.append([hy_kv])
    return descs


def _parse_kv_mode_str(val: str) -> Optional[str]:
    s = val.strip().lower()
    if s in ("nvfp4", "fp4", "modelopt_nvfp4"):
        return "nvfp4"
    if s == "fp8":
        return "fp8"
    if s in ("bf16", "base", "bfloat16"):
        return "bf16"
    return None


def resolve_hy4_kv_cache_mode(model_config, kv_cache_config=None) -> str:
    """Resolve effective Hy4-Flash KV cache mode: ``'nvfp4'``, ``'fp8'``, or ``'bf16'``."""
    from rtp_llm.ops import KvCacheDataType

    hy4 = dict(model_config.hy4_config or {})
    explicit = _parse_kv_mode_str(str(hy4_opt(hy4, "kv_cache_dtype", "") or ""))
    if explicit is not None:
        return explicit
    attn_cfg = model_config.attn_config
    if (kv_cache_config is not None and bool(kv_cache_config.fp8_kv_cache)) or (
        attn_cfg is not None and attn_cfg.kv_cache_dtype == KvCacheDataType.FP8
    ):
        return "fp8"
    qcfg = model_config.quant_config
    algo_mode = _parse_kv_mode_str(
        str((qcfg.kv_cache_quant_algo if qcfg is not None else "") or "")
    )
    if algo_mode is not None:
        return algo_mode
    if (
        attn_cfg is not None
        and int(attn_cfg.kv_lora_rank or 0) == 512
        and int(attn_cfg.rope_head_dim or 0) == 64
    ):
        return "fp8"
    return "bf16"


def configure_hy4_kv_cache(model_config, kv_cache_config=None):
    from rtp_llm.models.hy4flash.weight import _layer_type
    from rtp_llm.ops import KvCacheDataType

    kv_mode = resolve_hy4_kv_cache_mode(model_config, kv_cache_config)
    if kv_mode == "fp8":
        model_config.attn_config.kv_cache_dtype = KvCacheDataType.FP8
    fp8_kv, nvfp4_kv = kv_mode == "fp8", kv_mode == "nvfp4"
    if fp8_kv or nvfp4_kv:
        lora = int(model_config.attn_config.kv_lora_rank or 0)
        rope = int(model_config.attn_config.rope_head_dim or 0)
        if lora != 512 or rope != 64:
            prefix, label = (
                ("HY4_NVFP4_KV_GEOMETRY_UNSUPPORTED", "NVFP4 432B")
                if nvfp4_kv
                else ("HY4_FP8_KV_GEOMETRY_UNSUPPORTED", "FlashMLA 656B FP8")
            )
            raise ValueError(
                f"{prefix}: {label} KV cache requires kv_lora_rank=512, "
                f"rope_head_dim=64, got ({lora}, {rope})"
            )
    hy4 = dict(model_config.hy4_config or {})
    n_layers = int(model_config.num_layers)
    raw_lt = hy4_opt(hy4, "layer_types") or ["sliding_attention"] * n_layers
    layer_types = [_layer_type(raw_lt, idx) for idx in range(n_layers)]
    raw_it = hy4_opt(hy4, "indexer_types")
    indexer_types = [str(x) for x in raw_it[:n_layers]] if raw_it else None
    is_mtp = bool(model_config.is_mtp)
    idx_dim = int(
        hy4_opt(hy4, "compressed_indexer_head_dim") or HY_INDEXER_KV_ENTRY_ELEMS
    )
    idx_ok = (
        (not is_mtp)
        and bool(
            hy4_opt(
                hy4,
                "use_compressed_indexer",
                "compressed_indexer_compress_ratio" in hy4
                or "compressed_indexer_group_topk" in hy4,
            )
        )
        and idx_dim == HY_INDEXER_KV_ENTRY_ELEMS
    )
    sliding_window_size = int(
        model_config.attn_config.sliding_window or hy4_opt(hy4, "sliding_window") or 0
    )
    tokens_per_block = int(
        (kv_cache_config.seq_size_per_block if kv_cache_config else 0)
        or model_config.attn_config.tokens_per_block
        or _DEFAULT_TOKENS_PER_BLOCK
    )
    gen_num_per_cycle = max(1, int(model_config.gen_num_per_cycle or 5))
    swa_pool_override = (
        int(kv_cache_config.swa_pool_blocks or 0) if kv_cache_config else 0
    )
    swa_pool_blocks = max(2, swa_pool_override) if swa_pool_override > 0 else 0
    model_config.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * n_layers
    model_config.kv_cache_spec_descs = build_hy4_kv_cache_spec_descs(
        layer_types,
        DataType.TYPE_BF16,
        indexer_types=indexer_types,
        indexer_entry_elems=(
            dfly_anchor_shard_elems(int(model_config.hidden_size), n_layers)
            if is_mtp
            else HY_INDEXER_KV_ENTRY_ELEMS
        ),
        sliding_window_size=sliding_window_size,
        tokens_per_block=tokens_per_block,
        swa_pool_blocks=swa_pool_blocks,
        is_mtp=is_mtp,
        gen_num_per_cycle=gen_num_per_cycle,
        dfly_anchor_pool_blocks=swa_pool_blocks if is_mtp else None,
        fp8_kv=fp8_kv,
        fp8_indexer_kv=bool(fp8_kv and idx_ok),
        nvfp4_kv=nvfp4_kv,
        nvfp4_indexer_kv=bool(nvfp4_kv and idx_ok),
    )
    model_config.cache_min_replay_tokens = 1
    model_config.cache_key_hash_seed = HY_CACHE_KEY_HASH_SEED
