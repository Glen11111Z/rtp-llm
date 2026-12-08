"""Experimental PPU dense INT8 quantization fusion modes."""

import logging
import os

logger = logging.getLogger(__name__)

# Install the host-optimized Linear regardless of the fusion mode; otherwise
# PPU_INT8_QUANT_FUSION=off would silently fall back to the migrated host path
# and C-off/C-all would not isolate the fusion change.
try:
    from rtp_llm.device.device_type import is_ppu

    if is_ppu():
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            install_fast_linear,
        )

        install_fast_linear()
except Exception:  # noqa: BLE001 - configuration must stay usable
    logger.exception("PPU INT8 fast linear install failed; using the migrated implementation")


def get_int8_quant_fusion_mode() -> str:
    mode = os.environ.get("PPU_INT8_QUANT_FUSION", "off")
    if mode not in ("off", "silu", "norm", "all"):
        raise ValueError(f"PPU_INT8_QUANT_FUSION must be off, silu, norm, or all, got {mode!r}")
    return mode
