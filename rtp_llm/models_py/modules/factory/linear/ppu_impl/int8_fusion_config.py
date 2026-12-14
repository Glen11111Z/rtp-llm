"""Experimental PPU dense INT8 quantization fusion modes."""

import logging
import os

logger = logging.getLogger(__name__)


def get_int8_quant_fusion_mode() -> str:
    mode = os.environ.get("PPU_INT8_QUANT_FUSION", "off")
    if mode not in ("off", "silu", "norm", "all"):
        raise ValueError(f"PPU_INT8_QUANT_FUSION must be off, silu, norm, or all, got {mode!r}")
    return mode


def enable_ppu_int8_host_opt(mode: str) -> bool:
    # PPU_INT8_QUANT_FUSION is the single PPU INT8 switch: off must leave the
    # original LinearFactory untouched, non-off applies the host optimizations.
    if mode == "off":
        return False
    try:
        from rtp_llm.device.device_type import is_ppu

        if not is_ppu():
            return False
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.int8_deepgemm_linear_fast import (
            install_fast_linear,
        )

        return install_fast_linear()
    except Exception:  # noqa: BLE001 - configuration must stay usable
        logger.exception(
            "PPU INT8 fast linear install failed; using the migrated implementation"
        )
        return False
