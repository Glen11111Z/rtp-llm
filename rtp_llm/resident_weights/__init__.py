"""Out-of-process resident weights and Host-RAM checkpoint shard cache (PEP 562)."""

import importlib

_WEIGHTS_EXPORTS = frozenset(
    "ResidentWeights RestoredTensor WeightDict checkpoint_digest prepare_host_for_cuda"
    " resident_init_scalar resident_init_tensors resident_weights_of retain_host_file"
    " should_consume_loaded uses_resident_weights writable_view".split()
)

__all__ = ["GLOBAL_SCOPE", *sorted(_WEIGHTS_EXPORTS)]


def __getattr__(name: str):
    if name == "GLOBAL_SCOPE":
        val = importlib.import_module("rtp_llm.resident_weights.store").GLOBAL_SCOPE
    elif name in _WEIGHTS_EXPORTS:
        val = vars(importlib.import_module("rtp_llm.resident_weights.weights"))[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = val
    return val
