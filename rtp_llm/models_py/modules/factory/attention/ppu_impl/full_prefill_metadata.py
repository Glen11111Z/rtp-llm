"""Host metadata shared by PPU multi-slot generation-prefill graphs."""

import itertools
from contextvars import ContextVar

import torch

from rtp_llm.ops import KvCacheDataType, RopeStyle


# Scoped to one model factory call. Zero means the existing non-prefix backend.
_prefix_capture_limit = ContextVar("ppu_prefix_capture_limit", default=0)


class PpuPagedCaptureModel:
    """Only a single, known backend may own a shared zero/prefix runner."""

    def __init__(self, model, backend, prefix_limit):
        if backend not in ("fa3", "flashinfer") or prefix_limit <= 0:
            raise ValueError("Expected a supported PPU backend and a positive KV limit")
        self._model = model
        self._prefix_limit = prefix_limit
        self._backend = backend
        self.kernel_page_size = None

    def __getattr__(self, name):
        return getattr(self._model, name)

    def prepare_fmha_impl(self, *args, **kwargs):
        token = _prefix_capture_limit.set(self._prefix_limit)
        try:
            result = self._model.prepare_fmha_impl(*args, **kwargs)
        finally:
            _prefix_capture_limit.reset(token)
        backends = tuple(result.values()) if isinstance(result, dict) else (result,)
        impl = backends[0] if len(backends) == 1 else None
        if (
            getattr(impl, "ppu_prefix_backend", None) != self._backend
            or getattr(impl, "prefix_limit", 0) != self._prefix_limit
        ):
            raise RuntimeError("PPU prefix graph requires a dedicated paged backend")
        # Export the resolved size once at capture. The C++ selector has no
        # per-request page-size setting and must use this same layout.
        page = impl.config.kernel_tokens_per_block
        if self.kernel_page_size is not None and self.kernel_page_size != page:
            raise RuntimeError("PPU prefix graph page size changed during capture")
        self.kernel_page_size = page
        return result


def _host_i32(tensor, ndim):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.int32
        and tensor.ndim == ndim
        and tensor.is_contiguous()
    )


def _validate_paged_config(config, inputs):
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
        # The native planner rounds lengths up in signed int arithmetic.
        or config.kernel_tokens_per_block <= 0
        or config.kernel_tokens_per_block + config.max_seq_len > 2**31 - 1
        or config.tokens_per_block < config.kernel_tokens_per_block
        or config.tokens_per_block % config.kernel_tokens_per_block
        or config.head_num <= 0
        or config.kv_head_num <= 0
        or config.head_num % config.kv_head_num
        or config.q_scaling != 1.0
        or config.softmax_extra_scale != 1.0
    ):
        raise ValueError(
            "unsupported PPU generation-prefill graph configuration or inputs"
        )


def _validate_metadata(config, inputs, *, prefix_context_limit=0):
    _validate_paged_config(config, inputs)
    if not _host_i32(inputs.input_lengths, 1) or inputs.input_lengths.numel() < 2:
        raise ValueError(
            "input_lengths must be a contiguous CPU int32 vector with at least two slots"
        )
    lengths = inputs.input_lengths.tolist()
    slots, capacity = len(lengths), sum(lengths)
    if min(lengths) < 0 or not 0 < capacity <= config.max_seq_len:
        raise ValueError(
            "invalid lengths or token capacity for PPU generation-prefill graph"
        )
    prefix = inputs.prefix_lengths
    if not _host_i32(prefix, 1) or prefix.numel() != slots:
        raise ValueError("invalid CPU prefix vector")
    if prefix_context_limit:
        prior = prefix.tolist()
        if prior[-1] != 0 or any(
            p < 0
            or p % config.tokens_per_block
            or (p and not q)
            or p + q > prefix_context_limit
            for p, q in zip(prior[:-1], lengths[:-1])
        ):
            raise ValueError("invalid PPU prefix layout")
    elif prefix.any().item():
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
        or table.size(1) * config.kernel_tokens_per_block
        < max(capacity, prefix_context_limit)
        or table.min().item() < 0
    ):
        raise ValueError(
            "invalid CPU int32 page table for PPU generation-prefill graph"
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


def _reserve_prefix_cache_params(
    params, inputs, slots, capacity, page_size, empty_sequence_lengths, limit
):
    # Synthesize the maximum number of reused and total page indices together.
    # Only the metadata planner sees this layout. No model or cache write runs.
    table = inputs.kv_cache_kernel_block_id
    if (
        limit <= 0
        or (slots - 1) * limit + capacity > 2**31 - 1
        or table.size(1) * page_size < max(capacity, limit)
    ):
        raise ValueError("PPU prefix reservation exceeds the capture layout")
    prefix = torch.full_like(inputs.input_lengths, limit)
    prefix[-1] = 0
    params.fill_params(
        prefix,
        empty_sequence_lengths,
        inputs.input_lengths,
        torch.zeros_like(table),
        page_size,
        False,
    )
    # The normal prepare immediately restores the zero-prefix scratch layout.
    torch.cuda.current_stream().synchronize()


class _FusedPageIndices:
    """Keep the reserve-time extent for the W8A8 kernel's captured num_indices.

    fill_params changes the logical size of page_indice_d in place. A separate
    view retains the upper bound while sharing all future H2D updates. The
    current indptr still bounds each slot. Never use the backing storage size:
    the planner packs other arrays after this one.
    """

    def __init__(self, params, slots, tokens, page_size, prefix_limit=0):
        def pages(n):
            return (n + page_size - 1) // page_size

        active = min(slots, tokens)
        self.capacity = (
            (slots - 1) * pages(prefix_limit) + pages(tokens)
            if prefix_limit
            else active - 1 + pages(tokens - active + 1)
        )
        self.page_size = page_size
        self.slots = slots
        self.tokens = tokens
        self.active = False
        self.indices = params.page_indice_d.view(-1)
        self.addresses = self._addresses(params)

    @staticmethod
    def _addresses(params):
        return (
            params.page_indice_d.data_ptr(),
            params.positions_d.data_ptr(),
            params.batch_indice_d.data_ptr(),
            params.decode_page_indptr_d.data_ptr(),
        )

    def matches(self, params):
        return (
            self.indices.numel() == self.capacity
            and self.indices.data_ptr() == self.addresses[0]
            and 0 < params.page_indice_d.numel() <= self.capacity
            and params.positions_d.numel() == self.tokens
            and params.batch_indice_d.numel() == self.tokens
            and params.decode_page_indptr_d.numel() == self.slots + 1
            and self._addresses(params) == self.addresses
        )

    def check_replay(self, params):
        if self.active and not self.matches(params):
            raise RuntimeError("PPU fused KV graph metadata changed after capture")
