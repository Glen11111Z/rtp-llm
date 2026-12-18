"""PPU FA3 generation-prefill graph for B request slots and one scratch slot."""

import itertools
import logging
import os
from typing import Optional

import torch

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flashinfer_rotary_emb import (
    MhaRotaryEmbeddingOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.kv_cache_write_op import (
    KVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
    _check_fa3_available,
    _import_fa3_interface,
)
from rtp_llm.ops import AttentionConfigs, KvCacheDataType, ParallelismConfig, RopeStyle
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, rtp_llm_ops


def _host_i32(tensor, ndim):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.int32
        and tensor.ndim == ndim
        and tensor.is_contiguous()
    )


def _validate_metadata(config, inputs):
    if (
        config is None
        or inputs is None
        or not inputs.is_prefill
        or inputs.is_target_verify
        or inputs.cache_store_inputs is not None
        or getattr(inputs, "headwise_config", None) is not None
        or getattr(config, "sliding_window", 0) != 0
        or (inputs.combo_position_ids is not None and inputs.combo_position_ids.numel())
        or config.use_mla
        or config.is_sparse
        or config.use_sparse_gqa_fmha
        or not config.is_causal
        or config.use_logn_attn
        or not config.need_rope_kv_cache
        or config.dtype != torch.bfloat16
        or config.kv_cache_dtype != KvCacheDataType.BASE
        or config.rope_config.style != RopeStyle.Base
        or config.rope_config.dim != config.size_per_head
        or config.size_per_head != 128
        or config.kernel_tokens_per_block != 64
        or config.head_num <= 0
        or config.kv_head_num <= 0
        or config.head_num % config.kv_head_num
        or config.q_scaling != 1.0
        or config.softmax_extra_scale != 1.0
    ):
        raise ValueError(
            "unsupported PPU FA3 generation-prefill graph configuration or inputs"
        )
    if not _host_i32(inputs.input_lengths, 1) or inputs.input_lengths.numel() < 2:
        raise ValueError(
            "input_lengths must be a contiguous CPU int32 vector with at least two slots"
        )
    lengths = inputs.input_lengths.tolist()
    slots, capacity = len(lengths), sum(lengths)
    if min(lengths) < 0 or not 0 < capacity <= config.max_seq_len:
        raise ValueError(
            "invalid lengths or token capacity for PPU FA3 generation-prefill graph"
        )
    prefix = inputs.prefix_lengths
    if not _host_i32(prefix, 1) or prefix.numel() != slots or prefix.any().item():
        raise ValueError("prefix_lengths must contain one CPU int32 zero per slot")
    # The generation runner also allocates an unused S-element decode vector
    # for its padded dtype probe, bucket capture and replay. No prefix or KV
    # length is derived from it: only input_lengths drives this prefill planner.
    sequence = inputs.sequence_lengths
    if not _host_i32(sequence, 1) or (
        sequence.numel() and not (inputs.is_s_padded and sequence.numel() == slots)
    ):
        raise ValueError("invalid sequence_lengths for generation prefill")
    cu = inputs.cu_seqlens
    if not _host_i32(cu, 1) or cu.tolist() != [0, *itertools.accumulate(lengths)]:
        raise ValueError(
            "cu_seqlens must contain the CPU int32 cumulative input lengths"
        )
    table = inputs.kv_cache_kernel_block_id
    if (
        not _host_i32(table, 2)
        or table.size(0) != slots
        or table.size(1) * config.kernel_tokens_per_block < capacity
        or table.min().item() < 0
    ):
        raise ValueError(
            "invalid CPU int32 page table for PPU FA3 generation-prefill graph"
        )
    return lengths, capacity, table


def _reserve_cache_params(
    params, inputs, slots, capacity, page_size, empty_sequence_lengths
):
    # Every occupied slot needs one page even for a single token. Putting all
    # remaining tokens into one slot maximizes the total number of rounded pages.
    active = min(slots, capacity)
    lengths = torch.zeros_like(inputs.input_lengths)
    lengths[:active] = 1
    lengths[active - 1] = capacity - active + 1
    params.fill_params(
        inputs.prefix_lengths,
        empty_sequence_lengths,
        lengths,
        inputs.kv_cache_kernel_block_id,
        page_size,
        False,
    )
    # The next fill reuses the planner's pinned staging allocation.
    torch.cuda.current_stream().synchronize()


class PpuFa3CaptureModel:
    """Delegate model calls and configure only newly created capture backends."""

    def __init__(self, model, query_limit: Optional[int] = None):
        self._model = model
        self._query_limit = query_limit
        self.supported = None

    def __getattr__(self, name):
        return getattr(self._model, name)

    def prepare_fmha_impl(self, *args, **kwargs):
        result = self._model.prepare_fmha_impl(*args, **kwargs)
        backends = tuple(result.values()) if isinstance(result, dict) else (result,)
        # A single incompatible tag or bucket disqualifies the entire model.
        supported = bool(backends) and all(
            getattr(impl, "supports_ppu_fa3_profiles", False) is True
            for impl in backends
        )
        self.supported = supported and self.supported is not False
        if self._query_limit is not None:
            if not self.supported:
                raise RuntimeError("PPU FA3 profile requires compatible attention backends")
            for impl in backends:
                impl.configure_ppu_fa3_profile(self._query_limit)
        return result


class PpuFA3PagedFullPrefillGraphImpl(FMHAImplBase):
    """Fixed slots, token capacity, table shape and FA3 launch arguments.

    Prepare and replay run in stream order. Before the next prepare, the runner
    waits for the previous forward so the planner's pinned buffers and our pinned
    table can be reused. Standalone callers must observe the same ordering.
    """

    accepts_fmha_config = False
    supports_ppu_fa3_profiles = True
    cuda_graph_selection_modes = {CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH}

    @staticmethod
    def _capture_metadata(config, inputs):
        if (
            not getattr(inputs, "is_cuda_graph", False)
            or os.environ.get("PPU_USE_FA3_FULL_PREFILL_GRAPH", "0") != "1"
            or os.environ.get("PPU_USE_FA3_PREFILL", "1") == "0"
            or not torch.cuda.is_available()
            or get_device_type() != DeviceType.Ppu
            or not _check_fa3_available()
        ):
            raise ValueError(
                "PPU FA3 generation-prefill graph is unavailable or disabled"
            )
        lengths, capacity, table = _validate_metadata(config, inputs)
        if lengths[-1] != capacity:
            raise ValueError(
                "capture requires the [0, ..., 0, capacity] scratch layout"
            )
        return len(lengths), capacity, table

    @classmethod
    def support(cls, config: AttentionConfigs, inputs: PyAttentionInputs) -> bool:
        try:
            cls._capture_metadata(config, inputs)
        except ValueError:
            return False
        return True

    @classmethod
    def support_parallelism_config(cls, config: Optional[ParallelismConfig]) -> bool:
        return config is None or (
            config.tp_size == 1
            and config.get_attn_tp_size() == 1
            and not config.prefill_cp_config.is_enabled()
        )

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        if not self.support_parallelism_config(parallelism_config):
            raise ValueError(
                "PPU FA3 generation-prefill graph requires TP1 and no prefill CP"
            )
        self.slots, self.token_capacity, table = self._capture_metadata(
            attn_configs, attn_inputs
        )
        self.config = attn_configs
        self.table_shape = tuple(table.shape)
        self.page_table_host = torch.empty_like(table, pin_memory=True)
        self.page_table = torch.empty_like(table, device="cuda")
        self.fa3 = _import_fa3_interface()
        self.params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.empty_sequence_lengths = torch.empty(0, dtype=torch.int32, device="cpu")
        self.rope = MhaRotaryEmbeddingOp(attn_configs)
        # The process-wide RoPE cache keeps the size of its first model. The
        # capture scratch slot and a full real slot can both index up to T - 1.
        rope_cache = self.rope.cos_sin_cache
        if rope_cache is not None and rope_cache.size(0) < self.token_capacity:
            raise ValueError(
                f"RoPE cache has {rope_cache.size(0)} rows, "
                f"but the PPU FA3 graph requires {self.token_capacity}"
            )
        self.rope.set_params(self.params)
        self.cache_writer = KVCacheWriteOp(
            attn_configs.kv_head_num,
            attn_configs.size_per_head,
            attn_configs.kernel_tokens_per_block,
        )
        self.cache_writer.set_params(self.params)
        _reserve_cache_params(
            self.params,
            attn_inputs,
            self.slots,
            self.token_capacity,
            attn_configs.kernel_tokens_per_block,
            self.empty_sequence_lengths,
        )
        # fill_params owns the pinned/device arrays; it writes [0, cumsum(lengths)]
        # on every fill, identical to the validated host cu_seqlens.
        self.cu_seqlens = self.params.qo_indptr_d
        self.fa3_lengths = self.params.kvlen_d
        self.scheduler_metadata = None
        self._scheduler_initialized = False
        self.launch_options = dict(
            max_seqlen_q=self.token_capacity,
            max_seqlen_k=self.token_capacity,
            causal=True,
            num_splits=1,
            pack_gqa=False,
        )
        self.prepare_cuda_graph(attn_inputs)
        logging.info(
            "PPU full prefill graph: backend=fa3, real_requests=%d, slots=%d, "
            "token_capacity=%d, scheduler=%s",
            self.slots - 1,
            self.slots,
            self.token_capacity,
            "None" if self.scheduler_metadata is None else "Tensor",
        )

    def configure_ppu_fa3_profile(self, limit: int) -> None:
        """Called once before warmup, never while replaying a graph."""
        if limit == self.token_capacity:
            return
        requests = self.slots - 1
        if not 0 < limit <= 64 or requests * limit < self.token_capacity:
            raise ValueError("invalid PPU FA3 short-query profile")

        # The capture-only RoPE/KV writer retains its single discarded scratch
        # sequence on reserved page zero. Only FA3 reads bounded segments of
        # those dummy tokens. Replay supplies identical real boundaries to both.
        count, rest = divmod(self.token_capacity, requests)
        lengths = [count + int(i < rest) for i in range(requests)] + [0]
        self.fa3_lengths = torch.tensor(
            lengths, dtype=torch.int32, device=self.page_table.device
        )
        self.cu_seqlens = torch.tensor(
            [0, *itertools.accumulate(lengths)],
            dtype=torch.int32,
            device=self.page_table.device,
        )
        self.launch_options["max_seqlen_q"] = limit
        self._scheduler_initialized = False
        self._refresh_scheduler()

    def supports_generation_prefill_cuda_graph(self) -> bool:
        return True

    def prepare_cuda_graph(self, inputs: PyAttentionInputs) -> None:
        # Replay callers can provide runtime metadata without the selection marker.
        lengths, capacity, table = _validate_metadata(self.config, inputs)
        if (
            len(lengths) != self.slots
            or max(lengths) > self.launch_options["max_seqlen_q"]
            or capacity != self.token_capacity
            or tuple(table.shape) != self.table_shape
        ):
            raise ValueError(
                "PPU FA3 replay cannot change captured slots, token capacity or page-table shape"
            )
        self.params.fill_params(
            inputs.prefix_lengths,
            self.empty_sequence_lengths,
            inputs.input_lengths,
            table,
            self.config.kernel_tokens_per_block,
            True,
        )
        # Detach the asynchronous H2D copy from the caller's page-table storage.
        self.page_table_host.copy_(table)
        self.page_table.copy_(self.page_table_host, non_blocking=True)
        if self.launch_options["max_seqlen_q"] < self.token_capacity:
            self.fa3_lengths.copy_(self.params.kvlen_d)
            self.cu_seqlens.copy_(self.params.qo_indptr_d)
        self._refresh_scheduler()

    def _refresh_scheduler(self) -> None:
        metadata = self.fa3.get_scheduler_metadata(
            batch_size=self.slots,
            num_heads_q=self.config.head_num,
            num_heads_kv=self.config.kv_head_num,
            headdim=self.config.size_per_head,
            cache_seqlens=self.fa3_lengths,
            qkv_dtype=torch.bfloat16,
            cu_seqlens_q=self.cu_seqlens,
            page_size=self.config.kernel_tokens_per_block,
            **self.launch_options,
        )
        if metadata is not None and (
            not isinstance(metadata, torch.Tensor)
            or metadata.device != self.page_table.device
        ):
            raise RuntimeError(
                "FA3 scheduler must return None or a tensor on the graph device"
            )
        if not self._scheduler_initialized:
            # The ZW610E vendor build returns None for this geometry. Preserve
            # its API contract for both capture and every subsequent replay.
            self.scheduler_metadata = None if metadata is None else metadata.clone()
            self._scheduler_initialized = True
        elif (metadata is None) != (self.scheduler_metadata is None):
            raise RuntimeError(
                "FA3 scheduler changed its captured None/tensor representation"
            )
        elif metadata is not None:
            if (
                metadata.shape != self.scheduler_metadata.shape
                or metadata.dtype != self.scheduler_metadata.dtype
            ):
                raise RuntimeError(
                    "FA3 scheduler metadata changed captured shape or dtype"
                )
            # Refresh the entire buffer, including the semaphore consumed by FA3.
            self.scheduler_metadata.copy_(metadata)

    def forward(
        self, qkv: torch.Tensor, kv_cache: Optional[LayerKVCache], layer_idx: int = 0
    ) -> torch.Tensor:
        if kv_cache is None or kv_cache.kv_cache_base is None:
            raise ValueError("PPU FA3 generation-prefill graph requires a KV cache")
        if (
            qkv.ndim < 2
            or qkv.shape[0] != self.token_capacity
            or qkv.dtype != torch.bfloat16
            or qkv.device != self.page_table.device
        ):
            raise ValueError(
                "PPU FA3 generation-prefill graph requires fixed-capacity BF16 QKV on the graph device"
            )
        paged = common.reshape_paged_kv_cache(
            kv_cache.kv_cache_base,
            self.config.kv_head_num,
            self.config.kernel_tokens_per_block,
            self.config.size_per_head,
        )
        # KVCacheWriteOp consumes a five-dimensional HND layer view.
        if kv_cache.kv_cache_base.ndim == 2:
            kv_cache = LayerKVCache(paged, self.config.kernel_tokens_per_block)
        query, key, value = self.rope.forward(qkv)
        self.cache_writer.forward(key, value, kv_cache)
        return self.fa3.flash_attn_with_kvcache(
            q=query,
            k_cache=paged[:, 0].transpose(1, 2),
            v_cache=paged[:, 1].transpose(1, 2),
            cache_seqlens=self.fa3_lengths,
            page_table=self.page_table,
            cu_seqlens_q=self.cu_seqlens,
            scheduler_metadata=self.scheduler_metadata,
            softmax_scale=self.config.size_per_head**-0.5,
            **self.launch_options,
        )
