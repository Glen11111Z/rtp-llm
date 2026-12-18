"""Register the PPU FA3 attention backends with the open-source factory.

The open-source attention package picks its implementations in a
``get_device_type()`` branch, which must not grow a PPU arm. Instead it drains
the ``attention`` backend slot after building its lists, so register a hook
here and let it hand the lists over.

Ordering in those lists is priority: earlier wins. FA3 inserts at the front to
outrank the FlashInfer impls the open-source CUDA branch appends (PPU is not
ROCm, so it takes that branch). Each impl still self-filters via
``support_parallelism_config`` / its own availability check, so FA3 losing
flash_attn_3 falls back to FlashInfer rather than failing.

Every backend is env-gated: set PPU_USE_FA3_DECODE / PPU_USE_FA3_PREFILL /
PPU_USE_FA3_VERIFY to 0 to disable it.
Set PPU_USE_FA3_FULL_PREFILL_GRAPH=1 to opt into the dedicated PPU FA3
generation-prefill graph backend. It is checked before the regular FA3 paged
prefill backend and is selected only when its support checks pass; otherwise
the factory continues through the remaining prefill candidates. The graph
backend also requires PPU_USE_FA3_PREFILL to remain enabled.

PPU_FLASHINFER_FULL_PREFILL_MODE=ragged opts into multi-slot FlashInfer
for generation-prefill graphs only. Disable FA3 full-prefill and its profiles
when selecting this mode. Ordinary prefill, verify and decode are unchanged.
"""

import logging
import os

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

    mode = os.getenv("PPU_FLASHINFER_FULL_PREFILL_MODE", "off")
    if mode not in ("off", "ragged"):
        raise ValueError("PPU_FLASHINFER_FULL_PREFILL_MODE must be off or ragged")
    if mode == "ragged" and (
        os.getenv("PPU_USE_FA3_FULL_PREFILL_GRAPH") == "1"
        or os.getenv("PPU_FA3_FULL_PREFILL_GRAPH_PROFILES")
    ):
        raise ValueError("Disable FA3 full-prefill graphs and profiles for FlashInfer")

    decode_mha_imps.insert(0, FA3DecodeImpl)
    prefill_mha_imps[:0] = [PpuFA3PagedFullPrefillGraphImpl, FA3PrefillPagedImpl]

    if mode == "ragged":
        from rtp_llm.models_py.modules.factory.attention.ppu_impl.flashinfer_multislot_full_prefill import (
            PpuFlashinferMultiSlotFullPrefillGraphImpl,
        )

        prefill_mha_imps.insert(0, PpuFlashinferMultiSlotFullPrefillGraphImpl)
        logging.info("[ppu attn register] FlashInfer multi-slot generation-prefill graph enabled")

    logging.info(
        "[ppu attn register] FA3 decode/prefill registered "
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
