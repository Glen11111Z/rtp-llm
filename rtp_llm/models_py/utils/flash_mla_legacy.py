"""Resolve the FlashMLA runtime for existing MLA/DSv4 cache formats.

CUDA13 ships current V4.1 and legacy operators in one FlashMLA wheel. Prefer its
legacy namespace, then retain the separate legacy wheel and original top-level
API for platforms using older dependencies. V4.1 never imports this module.

Resolution happens per attribute access (``import_module`` consults
``sys.modules`` first), without caching a selected backend across calls.
"""

import importlib
from typing import Optional


def is_missing_libcuda_error(exc: BaseException) -> bool:
    """Return True only when an OSError chain is caused by missing libcuda.so."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if "libcuda.so" in str(cur):
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def get_legacy_flash_mla():
    try:
        return importlib.import_module("flash_mla.legacy")
    except ModuleNotFoundError as error:
        if error.name not in ("flash_mla", "flash_mla.legacy"):
            raise
    try:
        return importlib.import_module("flash_mla_legacy")
    except ModuleNotFoundError as error:
        if error.name != "flash_mla_legacy":
            raise
        return importlib.import_module("flash_mla")


def __getattr__(name):
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    return getattr(get_legacy_flash_mla(), name)
