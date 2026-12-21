"""Opt-in PPU ragged or paged FA2 graph for R request slots and one scratch slot."""

import itertools
import logging
import os
from typing import Optional

import torch
from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flashinfer_rotary_emb import (
    MhaRotaryEmbeddingOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.kv_cache_write_op import (
    KVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
    PyFlashinferPagedPrefillImpl,
    PyFlashinferPrefillPagedAttnOp,
    _compact_graph_workspace,
    get_py_flashinfer_workspace_buffer,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill import (
    PpuFlashinferFullPrefillGraphImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill_metadata import (
    _FusedPageIndices,
    _prefix_capture_limit,
    _reserve_prefix_cache_params,
    _reserve_cache_params,
    _validate_metadata,
    _validate_paged_config,
)
from rtp_llm.models_py.modules.factory.attention.register import (
    flashinfer_full_prefill_enabled,
)
from rtp_llm.ops import AttentionConfigs, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, rtp_llm_ops


class PpuFlashinferMultiSlotFullPrefillGraphImpl(PpuFlashinferFullPrefillGraphImpl):
    """Use the legacy graph selection, TP checks and workspace ownership.

    The graph runner waits for the previous forward before prepare. Standalone
    callers must do the same before reusing either planner's pinned buffers.
    Each instance owns its own scheduler and retains just its resident layout.
    """

    accepts_fmha_config = False
    ppu_prefix_backend = "flashinfer"

    @staticmethod
    def _capture_metadata(config, inputs):
        if (
            not flashinfer_full_prefill_enabled()
            or not getattr(inputs, "is_cuda_graph", False)
            or not torch.cuda.is_available()
            or get_device_type() != DeviceType.Ppu
        ):
            raise ValueError("PPU FlashInfer multi-slot prefill graph is disabled")
        lengths, capacity, table = _validate_metadata(config, inputs)
        if lengths[-1] != capacity:
            raise ValueError("capture requires [0, ..., 0, capacity] scratch layout")
        return len(lengths), capacity, tuple(table.shape)

    @classmethod
    def support(cls, config: AttentionConfigs, inputs: PyAttentionInputs) -> bool:
        try:
            cls._capture_metadata(config, inputs)
        except ValueError:
            return False
        return True

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        if not self.support_parallelism_config(parallelism_config):
            raise ValueError("PPU FlashInfer graph requires TP1 and no prefill CP")
        self.slots, self.token_capacity, self.table_shape = self._capture_metadata(
            attn_configs, attn_inputs
        )
        self.config = attn_configs
        self.prefix_limit = _prefix_capture_limit.get()
        self.params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.empty_sequence_lengths = torch.empty(0, dtype=torch.int32, device="cpu")
        self.rope = MhaRotaryEmbeddingOp(attn_configs)
        cache = self.rope.cos_sin_cache
        if cache is not None and cache.size(0) < max(
            self.token_capacity, self.prefix_limit
        ):
            raise ValueError("RoPE cache shorter than the graph token capacity")
        self.rope.set_params(self.params)
        self.cache_writer = KVCacheWriteOp(
            attn_configs.kv_head_num,
            attn_configs.size_per_head,
            attn_configs.kernel_tokens_per_block,
        )
        self.cache_writer.set_params(self.params)
        reserve = (
            _reserve_prefix_cache_params if self.prefix_limit else _reserve_cache_params
        )
        reserve(
            self.params,
            attn_inputs,
            self.slots,
            self.token_capacity,
            attn_configs.kernel_tokens_per_block,
            self.empty_sequence_lengths,
            *([self.prefix_limit] if self.prefix_limit else ()),
        )
        self._w8a8_pages = _FusedPageIndices(
            self.params,
            self.slots,
            self.token_capacity,
            attn_configs.kernel_tokens_per_block,
            self.prefix_limit,
        )
        self.workspace = get_py_flashinfer_workspace_buffer()
        # Paged planning needs a zero-query row, never passed to RoPE or the writer.
        plan_slots = self.slots + int(bool(self.prefix_limit))
        self.qo_indptr = torch.empty(plan_slots + 1, dtype=torch.int32, device="cuda")
        self.kv_indptr = torch.empty_like(self.qo_indptr)
        self.indptr_host = torch.empty_like(
            self.qo_indptr, device="cpu", pin_memory=True
        )
        self.output = torch.empty(
            self.token_capacity,
            attn_configs.head_num,
            attn_configs.size_per_head,
            dtype=torch.bfloat16,
            device=self.workspace.device,
        )
        if self.prefix_limit:
            from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

            self.page_offsets = torch.empty_like(self.indptr_host, pin_memory=True)
            self.last_page = torch.empty(plan_slots, dtype=torch.int32, pin_memory=True)
            # In this vendor scheduler explicit fixed splits turn off the valid
            # block mask unless *some* row has at least two chunks. Give the
            # planner one zero-Q row with extra dummy pages. It emits zero
            # tasks, while all actual rows (including padding) use one chunk.
            size = attn_configs.kernel_tokens_per_block
            self.chunk_pages = (
                max(self.token_capacity, self.prefix_limit) + size - 1
            ) // size
            self.plan_ids = torch.zeros(
                self._w8a8_pages.capacity + self.chunk_pages + 1,
                dtype=torch.int32,
                device="cuda",
            )
            self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
                self.workspace,
                "HND",
                use_cuda_graph=True,
                qo_indptr_buf=self.qo_indptr,
                paged_kv_indptr_buf=self.kv_indptr,
                paged_kv_indices_buf=self.plan_ids,
                paged_kv_last_page_len_buf=torch.empty_like(
                    self.last_page, device="cuda"
                ),
                backend="fa2",
            )
        else:
            self.wrapper = BatchPrefillWithRaggedKVCacheWrapper(
                self.workspace,
                "NHD",
                use_cuda_graph=True,
                qo_indptr_buf=self.qo_indptr,
                kv_indptr_buf=self.kv_indptr,
                backend="fa2",
            )
        self._plan_info = None
        self._resident_lengths = None
        self.prepare_cuda_graph(attn_inputs)
        compact = _compact_graph_workspace(
            self.wrapper,
            self.workspace,
            attn_configs.head_num,
            attn_configs.size_per_head,
        )
        if compact is not self.workspace:
            # reset_workspace_buffer changed the staging allocation. Finalize
            # a fresh plan before capture, even for the same scratch layout.
            self.workspace = compact
            self._resident_lengths = self._plan_info = None
            self.prepare_cuda_graph(attn_inputs)
        logging.info(
            "PPU full prefill graph: backend=flashinfer_%s_fa2, "
            "real_requests=%d, slots=%d, token_capacity=%d, workspace_bytes=%d, plan=%s",
            "paged" if self.prefix_limit else "ragged",
            self.slots - 1,
            self.slots,
            self.token_capacity,
            self.workspace.nbytes,
            self._plan_info,
        )

    def prepare_cuda_graph(self, inputs: PyAttentionInputs) -> None:
        limit = getattr(self, "prefix_limit", 0)
        lengths, capacity, table = _validate_metadata(
            self.config, inputs, prefix_context_limit=limit
        )
        if (
            len(lengths) != self.slots
            or capacity != self.token_capacity
            or tuple(table.shape) != self.table_shape
        ):
            raise ValueError("cannot change captured slots, tokens or page-table shape")
        # Page IDs can change even on a plan hit. Always refresh the cache
        # writer, independently of the ragged attention scheduler.
        self.params.fill_params(
            inputs.prefix_lengths,
            self.empty_sequence_lengths,
            inputs.input_lengths,
            table,
            self.config.kernel_tokens_per_block,
            True,
        )
        if getattr(self, "_w8a8_pages", None) is not None:
            self._w8a8_pages.check_replay(self.params)
        if limit:
            self._prepare_paged(inputs, lengths)
            return
        if lengths == self._resident_lengths:
            return
        self._resident_lengths = None
        self.indptr_host.copy_(inputs.cu_seqlens)
        # No prefix: Q and KV share boundaries. Keep the native graph planner's
        # valid-block mask for the padded grid. Never force disable_split_kv.
        self.wrapper.plan(
            self.indptr_host,
            self.indptr_host,
            self.config.head_num,
            self.config.kv_head_num,
            self.config.size_per_head,
            self.config.size_per_head,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.bfloat16,
        )
        plan = tuple(self.wrapper._plan_info)
        if self._plan_info is not None and plan != self._plan_info:
            raise RuntimeError("FlashInfer plan changed captured launch parameters")
        self._plan_info = plan
        self._resident_lengths = lengths

    def _prepare_paged(self, inputs, lengths):
        # Refresh the reader even when the schedule is resident. Never
        # append planner-only pages to the fused writer's packed metadata.
        if not self._w8a8_pages.matches(self.params):
            raise RuntimeError("FlashInfer paged graph metadata moved")
        ids = self.params.page_indice_d
        self.plan_ids[: ids.numel()].copy_(ids)
        prior = inputs.prefix_lengths.tolist()
        layout = (lengths, prior)
        if layout == self._resident_lengths:
            return
        self._resident_lengths = None
        page = self.config.kernel_tokens_per_block
        kv = [p + q for p, q in zip(prior, lengths)]
        counts = [(k + page - 1) // page for k in kv]
        offsets = [0, *itertools.accumulate(counts)]
        if offsets[-1] != self.params.page_indice_d.numel():
            raise RuntimeError("Inconsistent FlashInfer KV page count")
        offsets.append(offsets[-1] + self.chunk_pages + 1)
        self.plan_ids[ids.numel() : offsets[-1]].zero_()
        self.indptr_host[:-1].copy_(inputs.cu_seqlens)
        self.indptr_host[-1] = self.token_capacity
        self.page_offsets.copy_(torch.tensor(offsets, dtype=torch.int32, device="cpu"))
        self.last_page.copy_(
            torch.tensor(
                [1 + (k - 1) % page if k else 0 for k in kv] + [1],
                dtype=torch.int32,
                device="cpu",
            )
        )
        self.wrapper.plan(
            self.indptr_host,
            self.page_offsets,
            self.plan_ids[: offsets[-1]],
            self.last_page,
            self.config.head_num,
            self.config.kv_head_num,
            self.config.size_per_head,
            page,
            fixed_split_size=self.chunk_pages,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.bfloat16,
        )
        plan = tuple(self.wrapper._plan_info)
        # Vendor PrefillPlanInfo: block_valid_mask_offset and graph/split flags.
        if len(plan) != 15 or plan[12] <= 0 or plan[13:] != (1, 1):
            raise RuntimeError("FlashInfer paged graph requires a valid-block mask")
        if self._plan_info is not None and plan != self._plan_info:
            raise RuntimeError("FlashInfer paged schedule changed the captured launch")
        self._plan_info = plan
        self._resident_lengths = layout

    def forward_from_written_kv(self, qkv, paged):
        if not getattr(self, "prefix_limit", 0):
            return super().forward_from_written_kv(qkv, paged)
        q = qkv.view(-1, 32, 128)[:, :16].contiguous()
        return self.wrapper.run(q, paged, out=self.output)

    def forward(
        self, qkv: torch.Tensor, kv_cache: Optional[LayerKVCache], layer_idx: int = 0
    ) -> torch.Tensor:
        if kv_cache is None or kv_cache.kv_cache_base is None:
            raise ValueError("PPU FlashInfer prefill graph requires a KV cache")
        if (
            qkv.ndim < 2
            or qkv.shape[0] != self.token_capacity
            or qkv.dtype != torch.bfloat16
            or qkv.device != self.workspace.device
        ):
            raise ValueError("expected fixed-capacity BF16 QKV on the graph device")
        paged = common.reshape_paged_kv_cache(
            kv_cache.kv_cache_base,
            self.config.kv_head_num,
            self.config.kernel_tokens_per_block,
            self.config.size_per_head,
        )
        if kv_cache.kv_cache_base.ndim == 2:
            kv_cache = LayerKVCache(paged, self.config.kernel_tokens_per_block)
        if self.prefix_limit:
            query, key, value = self.rope.forward(qkv)
            self.cache_writer.forward(key, value, kv_cache)
            return self.wrapper.run(query.contiguous(), paged, out=self.output)
        return super().forward(qkv, kv_cache, layer_idx)


class _PpuPagedFA2Op(PyFlashinferPrefillPagedAttnOp):
    """Plan once per eager batch with the same single KV chunk as prefix graphs."""

    def _plan_prefill_wrapper(self, qo_indptr):
        params = self.fmha_params
        offsets = params.decode_page_indptr_d
        last = params.paged_kv_last_page_len_d
        if (
            self.enable_cuda_graph
            or offsets.numel() != qo_indptr.numel()
            or last.numel() + 1 != offsets.numel()
        ):
            raise ValueError("Expected matching eager prefill Q and KV batches")
        self.prefill_wrapper.plan(
            qo_indptr,
            offsets,
            params.page_indice_d,
            last,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.page_size,
            fixed_split_size=(self.max_seq_len + self.page_size - 1) // self.page_size,
            causal=True,
            q_data_type=self.q_dtype,
            kv_data_type=self.kv_dtype,
            o_data_type=self.dtype,
        )


class PpuFlashinferPrefixEagerImpl(PyFlashinferPagedPrefillImpl):
    """Keep Qwen3 W8A8 prefix writers and readers on paged FA2 on graph misses."""

    cuda_graph_selection_modes = {CudaGraphSelectionMode.EAGER}
    accepts_fmha_config = False

    @staticmethod
    def support_parallelism_config(config):
        return PpuFlashinferMultiSlotFullPrefillGraphImpl.support_parallelism_config(config)

    @staticmethod
    def support(config, inputs):
        # Zero-prefix batches can populate the cache for a later graph replay.
        # Match the explicit prefix router switch, not legacy ragged mode.
        if (
            os.getenv("PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH") != "1"
            or os.getenv("ENABLE_CUDA_GRAPH") != "1"
            or not os.getenv("GENERATION_PREFILL_CAPTURE_CONFIG")
            or os.getenv("PPU_QWEN3_W8A8_KERNEL_FUSION") != "all"
            or not (
                os.getenv("REUSE_CACHE") == "1"
                or os.getenv("ENABLE_REUSE_CACHE_IN_BATCH") == "1"
            )
            or get_device_type() != DeviceType.Ppu
        ):
            return False
        try:
            _validate_paged_config(config, inputs)
        except ValueError:
            return False
        seq = inputs.sequence_lengths
        table = inputs.kv_cache_kernel_block_id
        return (
            (config.head_num, config.kv_head_num) == (16, 8)
            and config.max_seq_len > 0
            and not inputs.is_cuda_graph
            and inputs.prefill_cuda_graph_copy_params is None
            and (seq is None or seq.numel() == 0)
            and table is not None
            and table.numel() > 0
            and inputs.cu_seqlens_device is not None
        )

    def support_cuda_graph(self):
        return False

    def _create_fmha_impl(self, attn_configs, attn_inputs):
        return _PpuPagedFA2Op(attn_configs, attn_inputs, backend="fa2")
