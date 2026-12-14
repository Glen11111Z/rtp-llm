"""Load frozen SGLang kernels through RTP-owned, content-addressed JIT modules.

The source bundle retains its original FP4 Indexer directory for compatibility.
Model adapters select explicit symbols; this loader never imports SGLang Python.
"""

import hashlib
import importlib.metadata
import json
import logging
import os
import sysconfig
from functools import lru_cache
from pathlib import Path
from threading import Lock

_build_lock = Lock()


@lru_cache(maxsize=1)
def _source_bundle():
    root = Path(__file__).with_name("dsv4_ppu") / "fp4_indexer"
    manifest = json.loads((root / "source-manifest.json").read_text())
    digest = hashlib.sha256()
    for name, expected in sorted(manifest["sources"].items()):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"Modified frozen SGLang source: {name}")
        digest.update(name.encode())
        digest.update(data)
    return root, digest.hexdigest()[:16]


@lru_cache(maxsize=None)
def load_sglang_kernel(name, header, symbol, arch, extra_cuda_cflags=()):
    """Build one explicit entry point. Warm it up before graph capture."""
    from tvm_ffi.cpp import load_inline
    from tvm_ffi.module import load_module
    from tvm_ffi.utils import FileLock

    try:
        tvm_ffi_version = importlib.metadata.version("apache-tvm-ffi")
    except importlib.metadata.PackageNotFoundError:
        tvm_ffi_version = ""

    try:
        import torch

        torch_cuda = torch.version.cuda or ""
    except ImportError:
        torch_cuda = ""

    root, source_digest = _source_bundle()
    source = root / header
    flags = [
        f"-DSGL_CUDA_ARCH={arch[0] * 100 + arch[1] * 10}",
        "-std=c++20",
        "-O3",
        "--expt-relaxed-constexpr",
        *extra_cuda_cflags,
    ]
    signature = hashlib.sha256(
        json.dumps(
            [
                header,
                symbol,
                flags,
                sysconfig.get_config_var("SOABI") or "",
                tvm_ffi_version,
                os.environ.get("PPU_HOME", ""),
                torch_cuda,
            ]
        ).encode()
    ).hexdigest()[:12]
    module_name = f"rtp_sg_{name}_{arch[0]}{arch[1]}_{source_digest}_{signature}"
    cache_root = Path(
        os.environ.get("TVM_FFI_CACHE_DIR", "").strip() or "~/.cache/tvm-ffi"
    ).expanduser()
    build_dir = cache_root / module_name

    # TVM FFI otherwise invokes nvidia-smi, which is absent on PPU hosts.
    # Serialize check-or-build across processes with a dedicated lock file because
    # tvm_ffi.cpp.build_inline unconditionally takes build_dir / "lock" internally
    # and FileLock is non-reentrant across separate file descriptors.
    with _build_lock:
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / f"{module_name}.so"
        with FileLock(str(build_dir / ".rtp.lock")):
            if so_path.is_file():
                try:
                    return load_module(str(so_path), keep_module_alive=True)
                except Exception:
                    logging.warning(
                        "Cached TVM FFI module %s unusable; rebuilding",
                        so_path,
                        exc_info=True,
                    )
                    so_path.unlink(missing_ok=True)
            previous = os.environ.get("TVM_FFI_CUDA_ARCH_LIST")
            os.environ["TVM_FFI_CUDA_ARCH_LIST"] = f"{arch[0]}.{arch[1]}"
            try:
                return load_inline(
                    module_name,
                    cpp_sources=[],
                    cuda_sources=[
                        f'#include "{source}"',
                        f"TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, ({symbol}));",
                    ],
                    extra_cflags=["-std=c++20", "-O3"],
                    extra_cuda_cflags=flags,
                    extra_include_paths=[str(root / "compat"), str(root / "include")],
                    build_directory=str(build_dir),
                )
            finally:
                if previous is None:
                    os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)
                else:
                    os.environ["TVM_FFI_CUDA_ARCH_LIST"] = previous
