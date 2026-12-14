"""Exact MTP embedding, position mask and paired RMSNorm fusion."""

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn.modules import module as torch_module

from rtp_llm.utils.torch_extension_lock import locked_build_directory


def no_module_hooks(module):
    return not (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or torch_module._global_forward_hooks
        or torch_module._global_forward_pre_hooks
        or torch_module._global_backward_hooks
        or torch_module._global_backward_pre_hooks
        or module._compiled_call_impl is not None
    )


def _extension_identity(source_bytes, extra_cflags, extra_cuda_cflags):
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if not arch_list and torch.cuda.is_available():
        archs = tuple(
            sorted(
                {
                    torch.cuda.get_device_capability(i)
                    for i in range(torch.cuda.device_count())
                }
            )
        )
    else:
        archs = ()
    payload = (
        source_bytes,
        extra_cflags,
        extra_cuda_cflags,
        torch.__version__,
        torch.version.git_version or "",
        torch.version.cuda or "",
        arch_list,
        archs,
        os.environ.get("CXX", ""),
    )
    return hashlib.sha256(repr(payload).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def native():
    try:
        from torch.utils.cpp_extension import _get_build_directory, load

        source_path = Path(__file__).with_suffix(".cu")
        source_bytes = source_path.read_bytes()
        extra_cflags = ["-O3"]
        extra_cuda_cflags = ["-O3"]
        identity = _extension_identity(source_bytes, extra_cflags, extra_cuda_cflags)
        name = f"rtp_mtp_frontend_{identity}"
        with locked_build_directory(
            _get_build_directory(name, verbose=False)
        ) as build_directory:
            staged_source = build_directory / source_path.name
            if (
                not staged_source.is_file()
                or staged_source.read_bytes() != source_bytes
            ):
                staged_source.write_bytes(source_bytes)
            return load(
                name=name,
                sources=[str(staged_source)],
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                build_directory=str(build_directory),
                verbose=False,
            )
    except Exception:
        logging.exception("MTP frontend fusion unavailable; using existing path")
        return None


def try_mtp_frontend(native_op, embedding, hidden, e_norm, h_norm, ids, positions):
    if native_op is None or embedding.tp_size != 1 or torch.is_grad_enabled():
        return None
    if not all(no_module_hooks(module) for module in (embedding, e_norm, h_norm)):
        return None
    weight = embedding.weight
    if (
        not torch.is_tensor(positions)
        or hidden.ndim != 2
        or hidden.shape[1] != 6144
        or hidden.shape[0] == 0
        or weight.ndim != 2
        or weight.shape[1] != 6144
        or ids.ndim != 1
        or ids.numel() != hidden.shape[0]
        or positions.ndim != 1
        or positions.numel() != hidden.shape[0]
        or ids.dtype != torch.int32
        or positions.dtype != torch.int32
    ):
        return None
    tensors = (weight, hidden, e_norm.weight, h_norm.weight, ids, positions)
    if any(t.device != hidden.device or not t.is_contiguous() for t in tensors):
        return None
    if not hidden.is_cuda or any(t.dtype != torch.bfloat16 for t in tensors[:4]):
        return None
    if torch.cuda.current_device() != hidden.device.index:
        return None
    if e_norm.weight.shape != (6144,) or h_norm.weight.shape != (6144,):
        return None
    if e_norm.variance_epsilon != h_norm.variance_epsilon:
        return None
    pointers = tuple(t.data_ptr() for t in tensors)
    if (pointers[0] | pointers[1] | pointers[2] | pointers[3]) & 15:
        return None
    output = torch.empty(
        (hidden.shape[0], 12288), dtype=hidden.dtype, device=hidden.device
    )
    residual = torch.empty_like(hidden)
    native_op.launch(
        *pointers,
        output.data_ptr(),
        residual.data_ptr(),
        hidden.shape[0],
        6144,
        weight.shape[0],
        e_norm.variance_epsilon,
        torch.cuda.current_stream(hidden.device).cuda_stream,
    )
    return output, residual
