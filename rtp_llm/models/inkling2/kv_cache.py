"""Inkling-2 / Inkling-2-Loop logical layer schedule and KV+sconv cache descriptors.

Both Inkling-2-Small (48 physical layers) and Inkling-2-Mini (24 physical layers
with 3 passes over the 12-layer core [6, 18)) unroll into 48 logical layers:
local layers cache ``swa_kv`` (MHA, SWA window 1024) + ``sconv_state``, global
layers cache ``full_kv`` (MHA, FULL) + ``sconv_state``. ``sconv_state``
(OPAQUE_STATE, kernel-1 BF16 lag slots) packs four causal short-conv histories:
``k_sconv [0, kv)``, ``v_sconv [kv, 2kv)``, ``attn_sconv [2kv, 2kv + hidden)``,
``mlp_sconv [2kv + hidden, 2kv + 2 hidden)`` with ``kv = local_kv_heads * head_dim``.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from rtp_llm.ops import (
    CacheGroupType,
    CacheReusePolicyDesc,
    CacheTailPolicyDesc,
    DataType,
    HybridAttentionType,
    KvCacheDataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
    TpCacheTransferMode,
)

SWA_KV_TAG = "swa_kv"
FULL_KV_TAG = "full_kv"
SCONV_STATE_TAG = "sconv_state"

# Distinct cache layout seed so Inkling-2 prefix blocks never alias other models.
INKLING2_CACHE_KEY_HASH_SEED = 0x494E4B4C494E4732  # "INKLING2"

DEFAULT_SLIDING_WINDOW_SIZE = 1024
DEFAULT_SCONV_KERNEL_SIZE = 4
DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK = 6
DEFAULT_SEQ_SIZE_PER_BLOCK = 64


def cfg_opt(mapping: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """``mapping[key]`` when present, else ``default``."""
    return mapping[key] if key in mapping else default


def _positive(**values: int) -> None:
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class Inkling2LayerStep:
    """One logical execution step in the unrolled Inkling-2 layer schedule."""

    logical_idx: int
    physical_idx: int
    pass_idx: int
    loop_layer_idx: Optional[int]
    is_local: bool
    is_block_boundary: bool


def build_inkling2_logical_schedule(
    num_physical_layers: int,
    local_layer_ids: Sequence[int],
    loop_config: Optional[Mapping[str, Any]] = None,
    n_layers_per_attn_res_block: int = DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK,
) -> List[Inkling2LayerStep]:
    """Build the unrolled logical-to-physical schedule.

    Non-loop: logical == physical. Loop: ``[0, core_start)`` once,
    ``[core_start, core_end)`` ``num_passes`` times, ``[core_end, N)`` once.
    """
    _positive(
        num_physical_layers=num_physical_layers,
        n_layers_per_attn_res_block=n_layers_per_attn_res_block,
    )
    local_set = {int(layer_id) for layer_id in local_layer_ids}
    invalid_local = sorted(i for i in local_set if not 0 <= i < num_physical_layers)
    if invalid_local:
        raise ValueError(
            f"local_layer_ids out of range [0, {num_physical_layers}): {invalid_local}"
        )

    steps: List[Inkling2LayerStep] = []

    def _append(
        physical_idx: int, pass_idx: int = 0, loop_layer_idx: Optional[int] = None
    ) -> None:
        steps.append(
            Inkling2LayerStep(
                logical_idx=len(steps),
                physical_idx=physical_idx,
                pass_idx=pass_idx,
                loop_layer_idx=loop_layer_idx,
                is_local=physical_idx in local_set,
                is_block_boundary=(physical_idx % n_layers_per_attn_res_block == 0),
            )
        )

    if not loop_config:
        for physical_idx in range(num_physical_layers):
            _append(physical_idx)
        return steps
    if bool(cfg_opt(loop_config, "is_varloop", False)):
        raise ValueError(
            "Inkling-2 variable-loop (loop_config.is_varloop=True) is not supported"
        )

    core_start = int(loop_config["core_start"])
    core_end = int(loop_config["core_end"])
    num_passes = int(loop_config["num_passes"])
    if not (0 <= core_start < core_end <= num_physical_layers):
        raise ValueError(
            f"Invalid loop core range [{core_start}, {core_end}) for "
            f"num_physical_layers={num_physical_layers}"
        )
    if num_passes < 1:
        raise ValueError(f"loop_config.num_passes must be >= 1, got {num_passes}")

    for physical_idx in range(core_start):
        _append(physical_idx)
    for pass_idx in range(num_passes):
        for loop_idx, physical_idx in enumerate(range(core_start, core_end)):
            _append(physical_idx, pass_idx, loop_idx)
    for physical_idx in range(core_end, num_physical_layers):
        _append(physical_idx)
    return steps


def get_inkling2_config(model_config: Any) -> Dict[str, Any]:
    """Retrieve the structured Inkling-2 config dict from a ``ModelConfig``."""
    cfg = model_config.inkling2_config
    if cfg:
        return cfg
    mm_cfg = model_config.mm_related_params.config
    return cfg_opt(mm_cfg, "inkling2_config") or {}


def get_inkling2_logical_schedule(model_config: Any) -> List[Inkling2LayerStep]:
    """Build or reconstruct the ``Inkling2LayerStep`` schedule from ``ModelConfig``."""
    cfg = get_inkling2_config(model_config)
    return build_inkling2_logical_schedule(
        num_physical_layers=int(
            cfg_opt(cfg, "num_physical_layers", model_config.num_layers)
        ),
        local_layer_ids=cfg_opt(cfg, "local_layer_ids", []),
        loop_config=cfg_opt(cfg, "loop_config"),
        n_layers_per_attn_res_block=int(
            cfg_opt(
                cfg, "n_layers_per_attn_res_block", DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK
            )
        ),
    )


def resolve_local_kv_heads(head_num_kv: int, tp_size: int = 1) -> int:
    """Resolve rank-local KV head count matching C++ MHAKVCacheSpec sharding."""
    _positive(head_num_kv=head_num_kv, tp_size=tp_size)
    if head_num_kv >= tp_size:
        if head_num_kv % tp_size != 0:
            raise ValueError(
                f"head_num_kv={head_num_kv} must be divisible by tp_size={tp_size}"
            )
        return head_num_kv // tp_size
    if tp_size % head_num_kv != 0:
        raise ValueError(
            f"tp_size={tp_size} must be divisible by head_num_kv={head_num_kv}"
        )
    return 1


def sconv_state_entry_elems(
    head_num_kv: int, head_dim: int, hidden_size: int, tp_size: int = 1
) -> int:
    """Number of BF16 elements per lag slot in the packed sconv state."""
    _positive(head_dim=head_dim, hidden_size=hidden_size)
    local_kv_dim = resolve_local_kv_heads(head_num_kv, tp_size) * head_dim
    return 2 * local_kv_dim + 2 * hidden_size


def compute_swa_active_tail_blocks(
    sliding_window_size: int, tokens_per_block: int
) -> int:
    """Minimum active SWA tail blocks needed to keep the full sliding window."""
    _positive(
        sliding_window_size=sliding_window_size, tokens_per_block=tokens_per_block
    )
    window_blocks = (sliding_window_size - 1 + tokens_per_block - 1) // tokens_per_block
    return max(2, window_blocks + 1)


def resolve_kv_cache_data_type(kv_cache_dtype: KvCacheDataType) -> DataType:
    """Map ``KvCacheDataType`` to C++ ``DataType``."""
    if kv_cache_dtype == KvCacheDataType.FP8:
        return DataType.TYPE_FP8_E4M3
    return DataType.TYPE_BF16


def _with_policies(
    desc: KVCacheSpecDesc, active_tail_blocks: Optional[int]
) -> KVCacheSpecDesc:
    """Enable prefix reuse and optionally set the active-tail policy."""
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = True
    desc.reuse = reuse
    if active_tail_blocks is not None:
        tail = CacheTailPolicyDesc()
        tail.active_tail_blocks = active_tail_blocks
        desc.tail = tail
    return desc


def _mha_kv_desc(
    tag: str,
    group_type: CacheGroupType,
    kv_dtype: DataType,
    active_tail_blocks: Optional[int] = None,
) -> KVCacheSpecDesc:
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.cache_type = KVCacheSpecType.MHA
    desc.is_state_cache = False
    desc.dtype = kv_dtype
    desc.group_type = group_type
    desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS
    return _with_policies(desc, active_tail_blocks)


def _sconv_state_desc(entry_elems: int, explicit_entry_count: int) -> KVCacheSpecDesc:
    """OPAQUE_STATE ``sconv_state`` desc (BF16 entries, FULL group, no tail)."""
    desc = KVCacheSpecDesc()
    desc.tag = SCONV_STATE_TAG
    desc.cache_type = KVCacheSpecType.OPAQUE_STATE
    desc.is_state_cache = True
    desc.dtype = DataType.TYPE_BF16
    desc.entry_dtype = DataType.TYPE_BF16
    desc.entry_elems = entry_elems
    desc.entry_count_mode = OpaqueBlockEntryCountMode.EXPLICIT
    desc.explicit_entry_count = explicit_entry_count
    desc.group_type = CacheGroupType.FULL
    # sconv_state mixes TP-sharded k/v streams with replicated attn/mlp streams.
    desc.tp_transfer_mode = TpCacheTransferMode.LEGACY
    return _with_policies(desc, 0)


def build_inkling2_kv_cache_spec_descs(
    schedule: Sequence[Inkling2LayerStep],
    head_num_kv: int,
    head_dim: int,
    hidden_size: int,
    kv_dtype: DataType = DataType.TYPE_BF16,
    sliding_window_size: int = DEFAULT_SLIDING_WINDOW_SIZE,
    sconv_kernel_size: int = DEFAULT_SCONV_KERNEL_SIZE,
    tokens_per_block: int = DEFAULT_SEQ_SIZE_PER_BLOCK,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    """Build per-logical-layer ``KVCacheSpecDesc`` lists for Inkling-2."""
    if not schedule:
        raise ValueError("schedule must be non-empty")
    swa_desc = _mha_kv_desc(
        SWA_KV_TAG,
        CacheGroupType.SWA,
        kv_dtype,
        compute_swa_active_tail_blocks(sliding_window_size, tokens_per_block),
    )
    full_desc = _mha_kv_desc(FULL_KV_TAG, CacheGroupType.FULL, kv_dtype)
    if sconv_kernel_size - 1 <= 0:
        raise ValueError(f"sconv_kernel_size must be >= 2, got {sconv_kernel_size}")
    sconv_desc = _sconv_state_desc(
        sconv_state_entry_elems(head_num_kv, head_dim, hidden_size, tp_size),
        sconv_kernel_size - 1,
    )
    return [[swa_desc if step.is_local else full_desc, sconv_desc] for step in schedule]


def _tokens_per_block(model_config: Any, kv_cache_config: Any) -> int:
    return int(
        model_config.attn_config.tokens_per_block
        or (kv_cache_config.seq_size_per_block if kv_cache_config is not None else 0)
        or DEFAULT_SEQ_SIZE_PER_BLOCK
    )


def _install_descs(
    model_config: Any, descs: List[List[KVCacheSpecDesc]], num_layers: int
) -> List[List[KVCacheSpecDesc]]:
    model_config.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * num_layers
    model_config.kv_cache_spec_descs = descs
    model_config.cache_min_replay_tokens = 1
    model_config.cache_key_hash_seed = INKLING2_CACHE_KEY_HASH_SEED
    return descs


def configure_inkling2_kv_cache(
    model_config: Any,
    kv_cache_config: Any = None,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    """Configure Inkling-2's 48-logical-layer MHA + sconv KV cache specs."""
    cfg = get_inkling2_config(model_config)
    schedule = get_inkling2_logical_schedule(model_config)
    attn = model_config.attn_config
    sliding_window_size = int(
        cfg_opt(
            cfg,
            "sliding_window_size",
            attn.sliding_window or DEFAULT_SLIDING_WINDOW_SIZE,
        )
    )
    descs = build_inkling2_kv_cache_spec_descs(
        schedule=schedule,
        head_num_kv=int(attn.kv_head_num),
        head_dim=int(attn.size_per_head),
        hidden_size=int(model_config.hidden_size),
        kv_dtype=resolve_kv_cache_data_type(attn.kv_cache_dtype),
        sliding_window_size=sliding_window_size,
        sconv_kernel_size=int(
            cfg_opt(cfg, "sconv_kernel_size", DEFAULT_SCONV_KERNEL_SIZE)
        ),
        tokens_per_block=_tokens_per_block(model_config, kv_cache_config),
        tp_size=tp_size,
    )
    attn.sliding_window = sliding_window_size
    return _install_descs(model_config, descs, len(schedule))


def build_inkling2_mtp_kv_cache_spec_descs(
    num_layers: int,
    hidden_size: int,
    kv_dtype: DataType = DataType.TYPE_BF16,
    tokens_per_block: int = DEFAULT_SEQ_SIZE_PER_BLOCK,
) -> List[List[KVCacheSpecDesc]]:
    """Build per-layer cache specs for Inkling-2 MTP (DFlash / RNN-Markov).

    C++ ``CacheConfig::mergeMTPModule`` requires every declared draft group tag to
    match a target group tag and cover every draft layer ``0..L-1``: ``full_kv``
    covers all ``L`` layers (no SWA eviction) and ``sconv_state`` stores per-token
    ``f_rnn`` vectors (``explicit_entry_count = tokens_per_block``,
    ``entry_elems = hidden_size``).
    """
    _positive(
        num_layers=num_layers,
        hidden_size=hidden_size,
        tokens_per_block=tokens_per_block,
    )
    full_desc = _mha_kv_desc(FULL_KV_TAG, CacheGroupType.FULL, kv_dtype)
    frnn_desc = _sconv_state_desc(int(hidden_size), int(tokens_per_block))
    return [[full_desc, frnn_desc] for _ in range(int(num_layers))]


def configure_inkling2_mtp_kv_cache(
    model_config: Any,
    kv_cache_config: Any = None,
    tp_size: int = 1,
) -> List[List[KVCacheSpecDesc]]:
    """Configure Inkling-2 MTP's draft KV + f_rnn state cache specs."""
    del tp_size
    num_layers = int(model_config.num_layers)
    descs = build_inkling2_mtp_kv_cache_spec_descs(
        num_layers=num_layers,
        hidden_size=int(model_config.hidden_size),
        kv_dtype=resolve_kv_cache_data_type(model_config.attn_config.kv_cache_dtype),
        tokens_per_block=_tokens_per_block(model_config, kv_cache_config),
    )
    return _install_descs(model_config, descs, num_layers)
