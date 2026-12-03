"""Experimental PPU dense INT8 quantization fusion modes."""

import os


def get_int8_quant_fusion_mode() -> str:
    mode = os.environ.get("PPU_INT8_QUANT_FUSION", "off")
    if mode not in ("off", "silu", "norm", "all"):
        raise ValueError(f"PPU_INT8_QUANT_FUSION must be off, silu, norm, or all, got {mode!r}")
    return mode
