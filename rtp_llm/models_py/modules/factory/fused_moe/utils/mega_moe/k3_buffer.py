"""Symmetric-memory buffer and output caches for K3 MegaMoE (SiTU) kernels.

DeepGEMM's K3 SiTU backend uses a separate workspace ABI
(``get_symm_buffer_for_mega_moe_k3`` with ``mma_type="fp8xfp4"`` and optional
``shared_intermediate_hidden``) and token-alignment contract. Keeping its
buffer cache isolated from ``buffer.py`` ensures K3 never collides with or
alters SwiGLU MegaMoE arenas.
"""

from __future__ import annotations

import logging
import weakref

import torch

_MEGA_K3_BUF_CACHE: dict = {}
_MEGA_K3_SHARED_OUTPUT_CACHE: dict = {}
_MEGA_K3_GROUP_TOKENS: dict[int, tuple[weakref.ref, tuple[object, int]]] = {}
_MEGA_K3_GROUP_FINALIZERS: dict[tuple[object, int], weakref.finalize] = {}
_MEGA_K3_NEXT_GROUP_TOKEN: int = 0


def _evict_group_cache(group_key: tuple[object, int], group_id: int) -> None:
    stale = [key for key in _MEGA_K3_BUF_CACHE if key[0] == group_key]
    for key in stale:
        _MEGA_K3_BUF_CACHE.pop(key, None)
    _MEGA_K3_GROUP_FINALIZERS.pop(group_key, None)
    if group_id in _MEGA_K3_GROUP_TOKENS:
        entry = _MEGA_K3_GROUP_TOKENS[group_id]
        if entry[1] == group_key:
            _MEGA_K3_GROUP_TOKENS.pop(group_id, None)


def clear_mega_k3_caches() -> None:
    for fin in list(_MEGA_K3_GROUP_FINALIZERS.values()):
        fin.detach()
    _MEGA_K3_GROUP_FINALIZERS.clear()
    _MEGA_K3_GROUP_TOKENS.clear()
    _MEGA_K3_BUF_CACHE.clear()
    _MEGA_K3_SHARED_OUTPUT_CACHE.clear()


try:
    from rtp_llm.models_py.distributed.collective_torch import register_destroy_hook

    register_destroy_hook(clear_mega_k3_caches)
except ImportError:
    pass


def _group_cache_key(group):
    global _MEGA_K3_NEXT_GROUP_TOKEN
    group_id = id(group)
    if group_id in _MEGA_K3_GROUP_TOKENS:
        entry = _MEGA_K3_GROUP_TOKENS[group_id]
        if entry[0]() is group:
            return entry[1]
    try:
        base_name = group.group_name
    except AttributeError:
        base_name = group_id
    token = _MEGA_K3_NEXT_GROUP_TOKEN
    _MEGA_K3_NEXT_GROUP_TOKEN += 1
    group_key = (base_name, token)
    try:
        ref = weakref.ref(group)
        fin = weakref.finalize(group, _evict_group_cache, group_key, group_id)
    except TypeError:
        return (base_name, group_id)
    _MEGA_K3_GROUP_TOKENS[group_id] = (ref, group_key)
    _MEGA_K3_GROUP_FINALIZERS[group_key] = fin
    return group_key


def estimate_mega_moe_k3_symm_buffer_bytes(
    group_size: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str = "situ",
) -> int | None:
    try:
        import deep_gemm

        alignment = int(deep_gemm._C.get_token_alignment_for_mega_moe_k3())
        capacity = (num_max_tokens_per_rank + alignment - 1) // alignment * alignment
        return int(
            deep_gemm._C.get_symm_buffer_size_for_mega_moe_k3(
                group_size,
                num_experts,
                capacity,
                num_topk,
                hidden,
                intermediate_hidden,
                "fp8xfp4",
                activation,
            )[0]
        )
    except (ImportError, AttributeError, RuntimeError) as exc:
        logging.debug("[MegaMoE-K3] failed to estimate symm buffer size: %s", exc)
        return None


def _get_or_create_mega_k3_buf(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str = "situ",
    shared_intermediate_hidden: int | None = None,
):
    import deep_gemm

    key = (
        _group_cache_key(group),
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation,
        shared_intermediate_hidden,
    )
    buf = _MEGA_K3_BUF_CACHE[key] if key in _MEGA_K3_BUF_CACHE else None
    if buf is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE-K3 symmetric buffer must be allocated outside CUDA Graph capture"
            )
        try:
            group_size = int(group.size())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logging.warning("[MegaMoE-K3] failed to query process group size: %s", exc)
            group_size = 0
        estimated_bytes = (
            estimate_mega_moe_k3_symm_buffer_bytes(
                group_size=group_size,
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                activation=activation,
            )
            if group_size > 0 and shared_intermediate_hidden is None
            else None
        )
        allocation_kwargs = dict(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            mma_type="fp8xfp4",
            activation=activation,
        )
        if shared_intermediate_hidden is not None:
            allocation_kwargs["shared_intermediate_hidden"] = shared_intermediate_hidden
        from rtp_llm.models_py.distributed.symm_mem import symm_mem_rendezvous_env

        with symm_mem_rendezvous_env():
            buf = deep_gemm.get_symm_buffer_for_mega_moe_k3(**allocation_kwargs)
        if shared_intermediate_hidden is not None:
            expected = (int(buf.num_max_tokens_per_rank), shared_intermediate_hidden)
            if tuple(buf.shared_l2_acts.shape) != expected:
                raise RuntimeError(
                    "DeepGEMM returned the wrong shared workspace layout"
                )
        actual_bytes = None
        try:
            actual_bytes = int(buf.buffer.numel() * buf.buffer.element_size())
        except (AttributeError, RuntimeError, TypeError) as exc:
            logging.debug(
                "[MegaMoE-K3] unable to read allocated symm buffer size: %s", exc
            )
        if actual_bytes is not None:
            if estimated_bytes is not None:
                logging.info(
                    "[MegaMoE-K3] allocated symm buffer: group_size=%d "
                    "num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d "
                    "intermediate=%d actual=%.3f GiB estimated=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    actual_bytes / (1024**3),
                    estimated_bytes / (1024**3),
                )
            else:
                logging.info(
                    "[MegaMoE-K3] allocated symm buffer: group_size=%d "
                    "num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d "
                    "intermediate=%d shared_intermediate=%s actual=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    shared_intermediate_hidden,
                    actual_bytes / (1024**3),
                )
        _MEGA_K3_BUF_CACHE[key] = buf
    return buf


def _normalize_cuda_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _get_or_create_mega_k3_shared_outputs(
    capacity: int,
    latent: int,
    shared_hidden: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = _normalize_cuda_device(device)
    key = (device, capacity, latent, shared_hidden)
    outputs = (
        _MEGA_K3_SHARED_OUTPUT_CACHE[key]
        if key in _MEGA_K3_SHARED_OUTPUT_CACHE
        else None
    )
    if outputs is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE-K3 shared output buffers must be allocated outside CUDA Graph capture"
            )
        outputs = (
            torch.empty((capacity, latent), device=device, dtype=torch.bfloat16),
            torch.empty((capacity, shared_hidden), device=device, dtype=torch.bfloat16),
            torch.empty((capacity, shared_hidden), device=device, dtype=torch.bfloat16),
        )
        _MEGA_K3_SHARED_OUTPUT_CACHE[key] = outputs
    return outputs
