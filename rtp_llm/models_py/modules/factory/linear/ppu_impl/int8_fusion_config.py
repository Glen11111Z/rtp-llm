"""Qwen3 PPU W8A8 fusion policy. Resolve it before building any projections."""

import logging
import os

logger = logging.getLogger(__name__)


def get_int8_quant_fusion_mode() -> str:
    mode = os.environ.get("PPU_QWEN3_W8A8_KERNEL_FUSION", "off")
    if mode not in ("off", "silu", "norm", "all"):
        raise ValueError(f"PPU_QWEN3_W8A8_KERNEL_FUSION must be off, silu, norm, or all, got {mode!r}")
    return mode


def get_int8_gemm_backend() -> str:
    default = "acblaslt" if get_int8_quant_fusion_mode() == "all" else "deepgemm"
    return os.environ.get("PPU_INT8_GEMM_BACKEND", default).strip().lower()


def is_w8a8_config(quant_config) -> bool:
    method = getattr(quant_config, "get_method", None)
    if not callable(method):
        return False
    try:
        return method() == "W8A8_INT8_PER_CHANNEL_COMPRESSED"
    except Exception:
        return False


def resolve_qwen3_fusion_mode(quant_config) -> str:
    mode = get_int8_quant_fusion_mode()
    return mode if mode != "off" and is_w8a8_config(quant_config) else "off"


def use_zw610e_plans(device_name: str) -> bool:
    return device_name.strip().upper() in ("PPU-ZW610E", "ZW610E")


def enable_ppu_int8_host_opt(mode: str) -> bool:
    # Off must leave the original LinearFactory untouched.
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
