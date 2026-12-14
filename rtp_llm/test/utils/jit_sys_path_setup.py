"""
FlashInfer Path Setup Utility

This module ensures flashinfer is imported from the specified custom path
by inserting it at the beginning of sys.path before any imports.

This is particularly useful in testing environments where you want to use
a specific version of flashinfer different from the system-installed one.
"""

import hashlib
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from hashlib import sha256
from pathlib import Path

from filelock import FileLock, Timeout

from rtp_llm.utils import jit_cache_env as cache_env


def get_package_info(package_name):
    """Get the version, installation path, and RECORD fingerprint."""
    try:
        import importlib

        runfiles_dir = os.environ.get("RUNFILES_DIR") or os.environ.get("TEST_SRCDIR")
        meta_package_name = package_name
        if package_name == "tvm_ffi":
            meta_package_name = "apache-tvm-ffi"
        elif package_name == "flashinfer":
            # the wheel that provides the flashinfer module is flashinfer-python
            meta_package_name = "flashinfer-python"

        saved_path = list(sys.path)
        try:
            if runfiles_dir and os.path.exists(runfiles_dir):
                if runfiles_dir not in sys.path:
                    sys.path.insert(0, runfiles_dir)

                for item in os.listdir(runfiles_dir):
                    if item.startswith("pip_"):
                        pip_path = os.path.join(runfiles_dir, item, "site-packages")
                        if os.path.exists(pip_path) and pip_path not in sys.path:
                            sys.path.insert(0, pip_path)

            # Probe via metadata only: importing the module here would pin the
            # runfiles copy in sys.modules for the rest of the process, and any
            # JIT rules that process generates would then anchor include paths
            # to the per-action runfiles tree, which dangles for every other
            # consumer of the shared JIT workspace.
            dist = importlib.metadata.distribution(meta_package_name)
            version = dist.version
            package_path = dist.locate_file(package_name)
            record = dist.read_text("RECORD")
        finally:
            sys.path[:] = saved_path
        if Path(str(package_path)).exists():
            record_hash = (
                hashlib.sha256(record.encode("utf-8")).hexdigest() if record else None
            )
            return version, str(package_path), record_hash
        return None, None, None
    except Exception as e:
        logging.info(f"[Package Copy] Failed to get info for {package_name}: {e}")
        return None, None, None


def _build_variant(source_path):
    """The bazel external repo a package came from, e.g. pip_gpu_rocm_torch_torch.

    A version string is not a build identity. The same version is built per
    platform into separate external repos -- pip_gpu_cuda12_9_torch_torch,
    pip_gpu_rocm_torch_torch, the ppu and arm variants -- while the cache below
    lives in ~/.cache, shared by every job that lands on the host. Keyed on
    version alone, whichever job populates the cache first decides which build
    every later job on that host imports, and it does so silently, because the
    staged directory is prepended to sys.path.

    Returns None when the layout is unrecognised, in which case the caller keeps
    the old version-only key rather than guessing.
    """
    for part in Path(source_path).parts:
        if part.startswith("pip_"):
            return part
    return None


_PATCHED_SOURCE_SUFFIXES = {
    "flashinfer": (".py",),
    "deep_gemm": (".py", ".cuh", ".hpp", ".h"),
}


def _python_source_digest(source_path, suffixes=(".py",)):
    """Identify patched package sources independently of action paths and mtimes."""
    root = Path(source_path)
    digest = hashlib.sha256()
    for path in sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in suffixes
    ):
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _cache_key(package_name, version, source_path, record_hash):
    # The interpreter ABI is part of the build identity too: a host can serve
    # jobs running different Python versions from the same pip variant (the
    # 2026-10-23 ppu312 pool swap ran cp312 jobs alongside the cp310 bazel
    # lane), and a cached copy materialized under one interpreter breaks the
    # other (cp312-abi3 tvm_ffi core.abi3.so references Py_Version, undefined
    # on 3.10). Key on it so each interpreter stages its own copy.
    py_tag = "cp%d%d" % sys.version_info[:2]
    variant = _build_variant(source_path)
    key = f"{package_name}_python-{version}-{py_tag}"
    if variant is not None:
        key += f"__{variant}"
    # Wheel patches change RECORD while keeping the version and repo name.
    if record_hash is not None:
        key += f"__{record_hash}"
    if package_name in _PATCHED_SOURCE_SUFFIXES:
        # Wheel patches retain the upstream version and may patch JIT headers
        # without updating RECORD. Reusing an older stable copy would hide
        # patched kernels from the very tests using it.
        key += "__" + _python_source_digest(
            source_path, _PATCHED_SOURCE_SUFFIXES[package_name]
        )
    if package_name == "flashinfer_cubin":
        # Separate materialized headers from old symlink copies.
        source = Path(source_path)
        digest = sha256()
        for path in sorted(source.rglob("*.py")):
            digest.update(str(path.relative_to(source)).encode())
            digest.update(path.read_bytes())
        key += "__src_" + digest.hexdigest()[:16]
    return key


def _package_sources(package_name, source_path):
    """Keep a wheel's sibling packages beside the resolved package copy."""
    source = Path(source_path)
    sources = [source]
    for dist in importlib.metadata.distributions(path=[str(source.parent)]):
        names = (dist.read_text("top_level.txt") or "").split()
        if package_name not in names:
            continue
        for name in names:
            sibling = source.parent / name
            if name.isidentifier() and sibling != source and sibling.exists():
                sources.append(sibling)
        break
    names = [package_name] + [sibling.name for sibling in sources[1:]]
    for name in names:
        # deep_gemm_sm120 ships next to deep_gemm and its JIT resolves SM120
        # device headers via library_root.parent_path() / "deep_gemm_sm120".
        for suffix in (".libs", "_libs", "_sm120"):
            libraries = source.parent / f"{name}{suffix}"
            if libraries.is_dir():
                sources.append(libraries)
    return list(dict.fromkeys(sources))


def copy_package_with_lock(package_name, cache_dir):
    """
    Copy a Python package to cache directory with version in name.
    Uses file lock to prevent concurrent copies.
    Returns the path to the copied package's site-packages directory.
    """
    logging.info(f"[Package Copy] Processing {package_name}...")

    # Get package version and source path
    version, source_path, record_hash = get_package_info(package_name)
    if not version or not source_path:
        logging.info(f"[Package Copy] Package {package_name} not found, skipping")
        return None

    logging.info(f"[Package Copy] Found {package_name} v{version} at {source_path}")

    cache_key = _cache_key(package_name, version, source_path, record_hash)
    target_base = Path(cache_dir) / cache_key
    target_site_packages = target_base / "site-packages"
    target_package_path = target_site_packages / Path(source_path).name
    sources = _package_sources(package_name, source_path)
    targets = [target_site_packages / source.name for source in sources]

    # Lock file for this specific package and version
    lock_file = Path(cache_dir) / f".{cache_key}.lock"
    completion_marker = target_base / ".copy_complete"

    # Check if already copied and complete
    if completion_marker.exists() and all(target.exists() for target in targets):
        logging.info(
            f"[Package Copy] {package_name} v{version} already cached at {target_base}"
        )
        return str(target_site_packages)

    # Use file lock to prevent concurrent copies
    with FileLock(str(lock_file), timeout=300):
        # Double check after acquiring lock
        if completion_marker.exists() and all(target.exists() for target in targets):
            logging.info(
                f"[Package Copy] {package_name} v{version} already cached (confirmed after lock)"
            )
            return str(target_site_packages)

        logging.info(
            f"[Package Copy] Copying {package_name} to {target_package_path}..."
        )

        # Create target directories
        target_site_packages.mkdir(parents=True, exist_ok=True)

        # Copy the package
        try:
            for source, target in zip(sources, targets):
                if target.exists():
                    if completion_marker.exists():
                        continue
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                # Backfill newly bundled sibling packages without replacing a
                # completed main package that other tests may already be using.
                with tempfile.TemporaryDirectory(dir=target_site_packages) as temporary:
                    staged = Path(temporary) / source.name
                    if source.is_dir():
                        shutil.copytree(
                            source,
                            staged,
                            symlinks=package_name != "flashinfer_cubin",
                        )
                    else:
                        shutil.copy2(source, staged)
                    staged.rename(target)

            # Verify copy
            if not all(target.exists() for target in targets):
                raise RuntimeError(f"Copy verification failed for {package_name}")

            # Create completion marker
            completion_marker.write_text(f"{package_name}=={version}\n")

            logging.info(
                f"[Package Copy] Successfully copied {package_name} v{version}"
            )
            return str(target_site_packages)

        except Exception as e:
            logging.info(f"[Package Copy] Failed to copy {package_name}: {e}")
            # Clean up incomplete copy
            if not completion_marker.exists():
                for target in targets:
                    if target.is_dir():
                        shutil.rmtree(target, ignore_errors=True)
                    else:
                        with suppress(OSError):
                            target.unlink()
            return None


def modify_bazel_wrapper_pythonpath(wrapper_path):
    """
    Modify Bazel-generated wrapper to inject _JIT_CACHE_PATHS at the beginning of PYTHONPATH.

    Args:
        wrapper_path: Path to the Bazel-generated wrapper file
    """
    try:
        with open(wrapper_path, "r") as f:
            lines = f.readlines()
        # Find the line index where new_env['PYTHONPATH'] = python_path (line 479)
        target_line_idx = None
        for i, line in enumerate(lines):
            if "new_env['PYTHONPATH'] = python_path" in line:
                target_line_idx = i
                break
        if target_line_idx is None:
            logging.warning(
                f"[Package Setup] Could not find target line in wrapper: {wrapper_path}"
            )
            return False

        # Create injection code to insert before line 479
        injection_lines = [
            "  # Inject _JIT_CACHE_PATHS at the beginning of PYTHONPATH\n",
            "  jit_cache_paths = os.environ.get('_JIT_CACHE_PATHS', '')\n",
            "  if jit_cache_paths:\n",
            "    jit_cache_entries = jit_cache_paths.split(os.pathsep)\n",
            "    # Prepend cache paths to the beginning of python_path\n",
            "    python_path = os.pathsep.join(jit_cache_entries) + os.pathsep + python_path\n",
        ]

        # Insert the code before the target line
        lines[target_line_idx:target_line_idx] = injection_lines

        import stat

        if os.path.exists(wrapper_path):
            # Make file writable
            current_permissions = os.stat(wrapper_path).st_mode
            os.chmod(wrapper_path, current_permissions | stat.S_IWRITE)

        # Write back to file
        with open(wrapper_path, "w") as f:
            f.writelines(lines)

        logging.info(f"[Package Setup] Modified Bazel wrapper: {wrapper_path}")
        logging.info(
            f"[Package Setup] Injected _JIT_CACHE_PATHS at the beginning of PYTHONPATH"
        )
        return True

    except Exception as e:
        logging.warning(
            f"[Package Setup] Failed to modify Bazel wrapper {wrapper_path}: {e}"
        )
        return False


def _flashinfer_op_is_stale(op_dir: Path) -> bool:
    rules_path = op_dir / "build.ninja"
    try:
        rules = rules_path.read_text(errors="ignore")
    except OSError:
        return False
    # FlashInfer embeds the absolute include paths of the package instance that
    # generated the rules (both -I and -isystem forms). A bazel action's runfiles
    # tree only lives for that action, so rules anchored there dangle for every
    # later consumer of the shared workspace -- whether or not the tree still
    # exists at eviction time -- and only rules anchored to stable locations
    # (package-copy cache, toolkit dirs) are safe to keep.
    include_paths = re.findall(r"(?:-I|-isystem\s+)(/\S+)", rules)
    if any(".runfiles" in path for path in include_paths):
        return True
    if any(not Path(path).exists() for path in include_paths):
        return True
    # Ninja files survive changes to CC/CXX. FlashInfer reuses existing rules,
    # so a removed toolchain must invalidate them just like a missing header.
    compilers = re.findall(r"^\s*(?:cxx|nvcc)\s*=\s*(/\S+)", rules, re.MULTILINE)
    compilers += re.findall(r"-ccbin(?:=|\s+)(/\S+)", rules)
    if any(not Path(compiler).is_file() for compiler in compilers):
        return True
    src_link = op_dir / "src"
    return src_link.is_symlink() and not src_link.exists()


def _evict_dangling_flashinfer_ops(workspace: Path) -> None:
    """Drop cached FlashInfer ops whose build rules anchor to include paths that
    are not stable for later consumers of the shared workspace.

    FlashInfer's generated FMHA ninja rules embed the absolute include paths of the
    flashinfer package instance that generated them. A bazel test action's runfiles
    sandbox is per-action, so rules generated from a runfiles import dangle for every
    later action that reuses the shared workspace and fail with missing-header
    errors -- including when the generating action is still alive at eviction time,
    because its sandbox disappears when the action completes. Evicting the affected
    ops makes FlashInfer regenerate them against the current stable package copy.

    FlashInfer serializes each op's build and load with a FileLock at
    ``cached_ops/tmp/<op_name>.lock``; eviction takes that same lock and re-judges
    staleness only inside it, so it cannot delete an op directory that a concurrent
    compile or load is using or has just refreshed.

    The lock wait is deliberately near-non-blocking: a stale op left behind only
    costs its consumer one rebuild, while blocking behind a long compile here
    silently stalls test startup (observed as a 664s pre-test gap).
    """
    started = time.monotonic()
    stale_candidates = []
    # FlashInfer layout only: cached_ops/<op_name>/build.ninja. Scan that one
    # directory directly instead of walking the workspace tree: the workspace
    # root must never be treated as enumerable (a HOME-sized root once dragged
    # the whole FUSE-mounted model library into this scan).
    # flashinfer >= 0.6.9 nests the ops dir as
    # <workspace>/.cache/flashinfer/<version>/<arch>/cached_ops (jit/env.py),
    # so scan both layouts: missing the nested one is how poisoned
    # runfiles-anchored ops survived eviction in CI run 85083250.
    cached_ops_roots = [workspace / "cached_ops"]
    try:
        cached_ops_roots += sorted(
            (workspace / ".cache" / "flashinfer").glob("*/*/cached_ops")
        )
    except OSError:
        pass  # neighbor scope vanished or is not listable
    for cached_ops_root in cached_ops_roots:
        try:
            if not cached_ops_root.is_dir():
                continue
            op_dirs = sorted(cached_ops_root.iterdir())
        except OSError:
            continue  # cross-UID shared tree: neighbor scope not listable, or deleted mid-scan
        for op_dir in op_dirs:
            if (op_dir / "build.ninja").is_file() and _flashinfer_op_is_stale(op_dir):
                stale_candidates.append(op_dir)
    logging.info(
        f"[Package Setup] FlashInfer eviction scan found "
        f"{len(stale_candidates)} stale candidate(s) under {workspace}"
    )
    evicted = 0
    skipped = 0
    for op_dir in sorted(stale_candidates):
        lock_dir = op_dir.parent / "tmp"
        try:
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock = FileLock(str(lock_dir / f"{op_dir.name}.lock"), timeout=3)
            with lock:
                # Re-read the rules under the op's own lock: a compile that ran
                # since the first pass may have replaced the stale rules already.
                if _flashinfer_op_is_stale(op_dir):
                    shutil.rmtree(op_dir, ignore_errors=True)
                    evicted += 1
                    logging.info(
                        f"[Package Setup] Evicted stale FlashInfer cache op: {op_dir}"
                    )
        except Timeout:
            # Somebody else owns the op (likely recompiling it); leave it alone.
            skipped += 1
            logging.info(f"[Package Setup] Skipped eviction of {op_dir}: lock busy")
        except OSError as error:
            # Cross-UID shared tree: a neighbor scope with restrictive
            # permissions, or the tree was deleted by a concurrent
            # commit_restore. Skipping one candidate only costs a rebuild.
            skipped += 1
            logging.info(f"[Package Setup] Skipped eviction of {op_dir}: {error}")
    logging.info(
        f"[Package Setup] FlashInfer eviction done in "
        f"{time.monotonic() - started:.1f}s: evicted={evicted} skipped={skipped} "
        f"of {len(stale_candidates)} candidate(s)"
    )


def setup_jit_cache(cache_dir=None, packages=None):
    logging.info("[Package Setup] setup_jit_cache starting")
    base = Path(cache_dir) if cache_dir else _default_ut_jit_cache_root()
    base.mkdir(parents=True, exist_ok=True)

    package_dir = cache_env.ensure_writable_directory(base / "python_packages")
    if package_dir is None:
        package_dir = cache_env.ensure_writable_directory(
            cache_env.local_jit_fallback("python_packages")
        )
    if package_dir is None:
        raise OSError("no writable Python package cache directory")

    if packages is None:
        # flashinfer_cubin carries the flashInferMetaInfo.h / csrc headers that
        # fmha_gen ops embed as -I paths: without a stable package copy those
        # anchors point into per-action runfiles and poison the shared cache.
        packages = ["flashinfer", "flashinfer_cubin", "torch", "deep_gemm", "tvm_ffi"]

    # Copy packages to cache with file locking
    copied_paths = []
    copied_keys = {}
    for package_name in packages:
        site_packages_path = copy_package_with_lock(package_name, package_dir)
        if site_packages_path:
            copied_paths.append(site_packages_path)
            copied_keys[package_name] = Path(site_packages_path).parent.name

    if copied_keys:
        _touch_and_prune_package_copies(package_dir, copied_keys)

    _configure_ut_jit_cache_envs(base, copied_keys)

    if not copied_paths:
        logging.info("[Package Setup] Warning: No packages were successfully copied")
        return None

    # Store cached package paths in environment variable for bootstrap script
    os.environ["_JIT_CACHE_PATHS"] = ":".join(copied_paths)
    logging.info(
        f"[Package Setup] Set _JIT_CACHE_PATHS: {os.environ['_JIT_CACHE_PATHS']}"
    )
    return _inject_bazel_wrapper_pythonpath()


_UT_JIT_SCOPE_KEEP = 3
_CUTLASS_DSL_DISTS = (
    "nvidia-cutlass-dsl",
    "nvidia-cutlass-dsl-libs-base",
    "nvidia-cutlass-dsl-libs-core",
    "nvidia-cutlass-dsl-libs-cu13",
    "nvidia-cutlass-dsl-libs-cu12",
)
_TILELANG_DISTS = ("tilelang",)


def _inject_bazel_wrapper_pythonpath():
    runfiles_dir = os.environ.get("RUNFILES_DIR")
    test_binary = sys.argv[1] if len(sys.argv) > 1 else ""
    if not runfiles_dir or not test_binary:
        logging.warning(
            "[Package Setup] Bazel wrapper unavailable; skip cache path injection"
        )
        return None
    bazel_wrapper_path = Path(runfiles_dir) / "rtp_llm" / test_binary
    suffix = f"_new_{os.getpid()}"
    bazel_wrapper_path_new = bazel_wrapper_path.with_name(
        bazel_wrapper_path.name + suffix
    )
    try:
        bazel_wrapper_path_new.unlink(missing_ok=True)
        shutil.copy2(bazel_wrapper_path, bazel_wrapper_path_new)
        if not modify_bazel_wrapper_pythonpath(bazel_wrapper_path_new):
            raise OSError("wrapper injection failed")
    except Exception as error:
        with suppress(OSError):
            bazel_wrapper_path_new.unlink()
        logging.warning(f"[Package Setup] wrapper setup failed ({error})")
        return None
    logging.info(f"[Package Setup] Copied Bazel wrapper to: {bazel_wrapper_path_new}")
    sys.argv[1] = test_binary + suffix


def _default_ut_jit_cache_root() -> Path:
    hippo_workdir = os.environ.get("HIPPO_APP_WORKDIR", "").strip()
    if hippo_workdir:
        # Keep UT JIT cache strictly separate from $HIPPO_APP_WORKDIR/main/jit_cache
        # which stores server/smoke snapshot tarballs.
        candidate = Path(hippo_workdir) / "main" / "ut_jit_cache"
        safe = cache_env.safe_local_path(candidate)
        if safe is None:
            logging.warning(
                f"[Package Setup] Persistent UT JIT cache root {candidate} "
                "rejected as unsafe; falling back to HOME"
            )
        else:
            try:
                safe.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                logging.warning(
                    f"[Package Setup] Persistent UT JIT cache root {safe} "
                    f"unusable ({error}); falling back to HOME"
                )
            else:
                writable = cache_env.ensure_writable_directory(safe)
                if writable is not None:
                    logging.info(
                        f"[Package Setup] Using persistent UT JIT cache root: {writable}"
                    )
                    return writable
                logging.warning(
                    f"[Package Setup] Persistent UT JIT cache root {safe} "
                    "not writable; falling back to HOME"
                )
    return Path.home()


def _sanitize_scope_token(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._-")
    return cleaned or "unknown"


def _cuda_candidate_roots(nvcc_bin: str | None) -> list[Path]:
    roots = []
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(env_name, "").strip()
        if value:
            roots.append(Path(value))
    if nvcc_bin:
        nvcc_path = Path(nvcc_bin).resolve()
        if len(nvcc_path.parents) >= 2:
            roots.append(nvcc_path.parents[1])
    roots.append(Path("/usr/local/cuda"))
    unique = []
    seen = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _read_cuda_version_json(roots: list[Path]) -> str | None:
    import json

    for root in roots:
        version_json = root / "version.json"
        if not version_json.is_file():
            continue
        with suppress(AttributeError, KeyError, OSError, ValueError, TypeError):
            payload = json.loads(version_json.read_text(encoding="utf-8"))
            raw_version = payload["cuda"]["version"]
            version = raw_version.strip() if raw_version else ""
            if version:
                return _sanitize_scope_token(version)
    return None


def _probe_nvcc_version(roots: list[Path], nvcc_bin: str | None) -> str | None:
    compilers = [
        str(r / "bin" / "nvcc") for r in roots if (r / "bin" / "nvcc").is_file()
    ]
    if nvcc_bin and nvcc_bin not in compilers:
        compilers.append(nvcc_bin)
    for compiler in compilers:
        with suppress(OSError, subprocess.SubprocessError):
            output = subprocess.check_output(
                [compiler, "--version"],
                text=True,
                timeout=5,
                stderr=subprocess.PIPE,
            )
            match = re.search(r"V(\d+\.\d+(?:\.\d+)?)", output) or re.search(
                r"release\s+(\d+\.\d+)", output
            )
            if match:
                return _sanitize_scope_token(match.group(1))
    return None


def _detect_cuda_version() -> str:
    nvcc_bin = shutil.which("nvcc")
    roots = _cuda_candidate_roots(nvcc_bin)
    return (
        _read_cuda_version_json(roots)
        or _probe_nvcc_version(roots, nvcc_bin)
        or "unknown"
    )


def _detect_cxx_hash() -> str:
    import shlex

    raw = os.environ.get("CXX", "").strip() or "c++"
    try:
        parts = shlex.split(raw)
    except ValueError:
        parts = [raw]
    if not parts:
        parts = ["c++"]
    resolved = shutil.which(parts[0]) or parts[0]
    with suppress(OSError):
        if Path(resolved).exists():
            resolved = str(Path(resolved).resolve())
    version_line = ""
    with suppress(OSError, subprocess.SubprocessError):
        output = subprocess.check_output(
            [resolved, *parts[1:], "--version"],
            text=True,
            timeout=5,
            stderr=subprocess.PIPE,
        )
        lines = output.splitlines()
        if lines:
            version_line = lines[0].strip()
    identity = f"{resolved}\0{' '.join(parts[1:])}\0{version_line}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]


def _probe_package_cache_key(
    package_name: str, copied_keys: dict[str, str]
) -> str | None:
    if package_name in copied_keys:
        return copied_keys[package_name]
    version, source_path, record_hash = get_package_info(package_name)
    if not version or not source_path:
        return None
    return _cache_key(package_name, version, source_path, record_hash)


def _runfiles_pip_paths() -> list[str]:
    runfiles_dir = os.environ.get("RUNFILES_DIR") or os.environ.get("TEST_SRCDIR")
    if not runfiles_dir or not os.path.exists(runfiles_dir):
        return []
    paths = [runfiles_dir]
    for item in os.listdir(runfiles_dir):
        if item.startswith("pip_"):
            pip_path = os.path.join(runfiles_dir, item, "site-packages")
            if os.path.exists(pip_path):
                paths.append(pip_path)
    return paths


def _dist_fingerprint(dist_name: str) -> str | None:
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    record = dist.read_text("RECORD")
    record_hash = (
        hashlib.sha256(record.encode("utf-8")).hexdigest()[:16]
        if record
        else "norecord"
    )
    return f"{dist_name}={dist.version}@{record_hash}"


def _probe_dist_fingerprints(dist_names: tuple[str, ...]) -> list[str]:
    saved_path = list(sys.path)
    found = []
    try:
        for path in _runfiles_pip_paths():
            if path not in sys.path:
                sys.path.insert(0, path)
        for dist_name in dist_names:
            fp = _dist_fingerprint(dist_name)
            if fp is not None:
                found.append(fp)
    except OSError:
        return []
    finally:
        sys.path[:] = saved_path
    return found


def _make_component_scope(
    pkg_keys: list[str | None], py_abi: str, cuda_ver: str, cxx_hash: str
) -> str:
    normalized = [k for k in pkg_keys if k]
    if not normalized:
        return f"default_{py_abi}_cu{cuda_ver}_{cxx_hash}"
    digest = hashlib.sha256("\0".join(normalized).encode("utf-8")).hexdigest()[:16]
    return f"{py_abi}_{digest}_cu{cuda_ver}_{cxx_hash}"


def _scope_last_used_ns(scope_dir: Path) -> int:
    for candidate in (scope_dir / ".last_used", scope_dir):
        with suppress(OSError):
            return candidate.stat().st_mtime_ns
    return 0


def _touch_scope_marker(scope_dir: Path) -> None:
    with suppress(OSError):
        marker = scope_dir / ".last_used"
        marker.touch(exist_ok=True)
        os.utime(marker, None)


def _touch_and_prune_scopes(
    component_root: Path, active_scope: str, keep: int = _UT_JIT_SCOPE_KEEP
) -> None:
    import fcntl

    _touch_scope_marker(component_root / active_scope)
    if keep < 1:
        return
    lock_path = component_root / ".prune.lock"
    try:
        with lock_path.open("a+") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            try:
                candidates = [
                    (_scope_last_used_ns(entry), entry.name, entry)
                    for entry in component_root.iterdir()
                    if (
                        entry.name != active_scope
                        and not entry.name.startswith(".")
                        and entry.name not in ("cached_ops", "tmp")
                        and not entry.is_symlink()
                        and entry.is_dir()
                    )
                ]
                candidates.sort(reverse=True)
                for _, _, stale_dir in candidates[max(0, keep - 1) :]:
                    logging.info(
                        f"[Package Setup] Pruning stale UT JIT scope: {stale_dir}"
                    )
                    shutil.rmtree(stale_dir, ignore_errors=True)
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
    except OSError as error:
        logging.debug(
            f"[Package Setup] Skipped LRU pruning in {component_root}: {error}"
        )


def _prune_stale_package_dirs(
    package_dir: Path,
    entries: list[Path],
    pkg_name: str,
    active_key: str,
    keep: int,
) -> None:
    prefix = f"{pkg_name}_python-"
    siblings = [
        (_scope_last_used_ns(entry), entry.name, entry)
        for entry in entries
        if entry.name.startswith(prefix) and entry.name != active_key
    ]
    siblings.sort(reverse=True)
    for _, _, stale_dir in siblings[max(0, keep - 1) :]:
        pkg_lock = FileLock(str(package_dir / f".{stale_dir.name}.lock"), timeout=0)
        try:
            with pkg_lock:
                logging.info(f"[Package Setup] Pruning stale package copy: {stale_dir}")
                shutil.rmtree(stale_dir, ignore_errors=True)
        except (Timeout, OSError):
            continue


def _touch_and_prune_package_copies(
    package_dir: Path, copied_keys: dict[str, str], keep: int = _UT_JIT_SCOPE_KEEP
) -> None:
    import fcntl

    for cache_key in copied_keys.values():
        _touch_scope_marker(package_dir / cache_key)
    if keep < 1:
        return
    lock_path = package_dir / ".prune.lock"
    try:
        with lock_path.open("a+") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            try:
                entries = [
                    entry
                    for entry in package_dir.iterdir()
                    if not entry.name.startswith(".")
                    and not entry.is_symlink()
                    and entry.is_dir()
                ]
                for pkg_name, active_key in copied_keys.items():
                    _prune_stale_package_dirs(
                        package_dir, entries, pkg_name, active_key, keep
                    )
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
    except OSError as error:
        logging.debug(
            f"[Package Setup] Skipped package LRU pruning in {package_dir}: {error}"
        )


def _configure_ut_jit_cache_envs(base: Path, copied_keys: dict[str, str]) -> None:
    py_abi = "cp%d%d" % sys.version_info[:2]
    cuda_ver = _detect_cuda_version()
    cxx_hash = _detect_cxx_hash()
    abi_cuda = f"{py_abi}_cu{cuda_ver}"

    fi_scope = _make_component_scope(
        [
            _probe_package_cache_key("flashinfer", copied_keys),
            _probe_package_cache_key("flashinfer_cubin", copied_keys),
        ],
        py_abi,
        cuda_ver,
        cxx_hash,
    )
    dg_scope = _make_component_scope(
        [_probe_package_cache_key("deep_gemm", copied_keys)],
        py_abi,
        cuda_ver,
        cxx_hash,
    )
    cutlass_dsl_scope = _make_component_scope(
        _probe_dist_fingerprints(_CUTLASS_DSL_DISTS),
        py_abi,
        cuda_ver,
        cxx_hash,
    )
    tilelang_scope = _make_component_scope(
        _probe_dist_fingerprints(_TILELANG_DISTS),
        py_abi,
        cuda_ver,
        cxx_hash,
    )
    pytorch_kernel_scope = _make_component_scope(
        [_probe_package_cache_key("torch", copied_keys)],
        py_abi,
        cuda_ver,
        cxx_hash,
    )

    scoped_specs = (
        ("FLASHINFER_WORKSPACE_BASE", base / "flashinfer", fi_scope, "flashinfer"),
        ("DG_JIT_CACHE_DIR", base / "deep_gemm", dg_scope, "deep_gemm"),
        (
            "TRTLLM_DG_CACHE_DIR",
            base / "trtllm_deep_gemm",
            fi_scope,
            "trtllm_deep_gemm",
        ),
        ("TVM_FFI_CACHE_DIR", base / "tvm_ffi", abi_cuda, "tvm_ffi"),
        ("CUTE_DSL_CACHE_DIR", base / "cute_dsl", cutlass_dsl_scope, "cute_dsl"),
        ("TILELANG_CACHE_DIR", base / "tilelang", tilelang_scope, "tilelang"),
        (
            "PYTORCH_KERNEL_CACHE_PATH",
            base / "pytorch_kernel_cache",
            pytorch_kernel_scope,
            "pytorch_kernel_cache",
        ),
        (
            "TORCH_EXTENSIONS_DIR",
            base / "torch_extensions",
            abi_cuda,
            "torch_extensions",
        ),
    )
    for env_name, component_root, scope_name, fallback_name in scoped_specs:
        cache_env.configure_writable_cache_env(
            env_name, component_root / scope_name, fallback_name
        )
        configured = Path(os.environ[env_name])
        logging.info(f"[Package Setup] Set {env_name}: {configured}")
        with suppress(OSError):
            if configured.parent == component_root.resolve():
                _touch_and_prune_scopes(component_root, configured.name)

    # triton 自带内容寻址 key（kernel 源/constexpr/目标 arch），只需解释器 ABI
    # tag 目录（launcher 嵌入 CPython ABI，同机 cp310/cp312 lane 并存）。
    cache_env.configure_writable_cache_env(
        "TRITON_CACHE_DIR",
        base / "triton_disk" / py_abi,
        "triton",
    )
    logging.info(
        f"[Package Setup] Set TRITON_CACHE_DIR: {os.environ['TRITON_CACHE_DIR']}"
    )

    _evict_dangling_flashinfer_ops(Path(os.environ["FLASHINFER_WORKSPACE_BASE"]))
    # server 侧 jit_cache_manager 会把 flashinfer op 重定向到受管 v2 scope 工
    # 作区，上面的默认根扫描看不到它们：build.ninja 内嵌 per-action runfiles
    # include 路径的陈旧 op 会存活并毒化下一个冷启动消费者（run 85063732：
    # fused_moe_trtllm_sm100 从已销毁的 runfiles 树带出 include）。也扫每个
    # scope 的 flashinfer 工作区。树是跨 UID 共享的：邻居 scope 可能不可读或
    # 整树在扫描中被删，glob 有守卫。
    try:
        v2_scopes = sorted(Path("/tmp/rtp-llm/.jit_cache/v2").glob("*/flashinfer"))
    except OSError:
        v2_scopes = []
    for scope_workspace in v2_scopes:
        _evict_dangling_flashinfer_ops(scope_workspace)
