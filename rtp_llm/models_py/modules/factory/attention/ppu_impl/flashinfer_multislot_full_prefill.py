"""Opt-in PPU ragged FA2 graph for R request slots and one scratch slot."""

import logging
from typing import Optional

import torch
from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flashinfer_rotary_emb import (
    MhaRotaryEmbeddingOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.kv_cache_write_op import (
    KVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
    _compact_graph_workspace,
    get_py_flashinfer_workspace_buffer,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill import (
    PpuFlashinferFullPrefillGraphImpl,
)
from rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill_metadata import (
    _FusedPageIndices,
    _reserve_cache_params,
    _validate_metadata,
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
        self.params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.empty_sequence_lengths = torch.empty(0, dtype=torch.int32, device="cpu")
        self.rope = MhaRotaryEmbeddingOp(attn_configs)
        cache = self.rope.cos_sin_cache
        if cache is not None and cache.size(0) < self.token_capacity:
            raise ValueError("RoPE cache shorter than the graph token capacity")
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
        self._w8a8_pages = _FusedPageIndices(
            self.params, self.slots, self.token_capacity, attn_configs.kernel_tokens_per_block
        )
        self.workspace = get_py_flashinfer_workspace_buffer()
        self.qo_indptr = torch.empty(self.slots + 1, dtype=torch.int32, device="cuda")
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
            "PPU full prefill graph: backend=flashinfer_ragged_fa2, "
            "real_requests=%d, slots=%d, token_capacity=%d, workspace_bytes=%d, plan=%s",
            self.slots - 1,
            self.slots,
            self.token_capacity,
            self.workspace.nbytes,
            self._plan_info,
        )

    def prepare_cuda_graph(self, inputs: PyAttentionInputs) -> None:
        lengths, capacity, table = _validate_metadata(self.config, inputs)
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
        return super().forward(qkv, kv_cache, layer_idx)
