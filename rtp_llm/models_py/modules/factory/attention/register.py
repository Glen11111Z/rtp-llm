"""Register the PPU FA3 attention backends with the open-source factory.

The attention package builds its device-specific implementation lists and then
passes them to the ``attention`` backend hook registered here.

The factory considers implementations in list order. FA3 inserts its backends
before the FlashInfer implementations. The factory checks each backend's
supported roles, model configuration, and runtime availability.

Every backend is env-gated: set PPU_USE_FA3_DECODE / PPU_USE_FA3_PREFILL /
PPU_USE_FA3_VERIFY to 0 to disable it.
Set PPU_USE_FA3_FULL_PREFILL_GRAPH=1 to opt into FA3 generation-prefill
graphs. This also requires PPU_USE_FA3_PREFILL to be enabled.
The graph implementation is placed before the regular FA3 paged prefill
implementation. The factory selects it only when its support checks pass;
otherwise it continues through the remaining prefill candidates.
"""

import logging

from rtp_llm.utils.backend_registry import register_backend_hook

_registered = False


def _register_impls(prefill_mha_imps, decode_mha_imps, **_ignored) -> None:
    from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill import (
        PpuFA3PagedFullPrefillGraphImpl,
    )
    from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
        FA3DecodeImpl,
        FA3PrefillPagedImpl,
        _check_fa3_available,
    )

    decode_mha_imps.insert(0, FA3DecodeImpl)
    prefill_mha_imps[:0] = [PpuFA3PagedFullPrefillGraphImpl, FA3PrefillPagedImpl]

    logging.info(
        "[ppu attn register] FA3 decode/prefill registered at highest priority "
        "(flash_attn_3 available: %s)",
        _check_fa3_available(),
    )


def install() -> None:
    """Record the registration hook. Must run before the factory is imported."""
    global _registered
    if _registered:
        return
    _registered = True
    register_backend_hook("attention", _register_impls)
    logging.info("[ppu attn register] Attention backend hook recorded")
