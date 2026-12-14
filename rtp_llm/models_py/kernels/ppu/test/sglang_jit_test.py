import fcntl
import importlib.util
import multiprocessing
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path


def _load_sglang_jit():
    path = Path(__file__).resolve().parents[1] / "jit" / "sglang_jit.py"
    spec = importlib.util.spec_from_file_location("sglang_jit_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FlockFileLock:
    """Advisory flock matching tvm_ffi.utils.FileLock semantics."""

    def __init__(self, lock_file_path):
        self.lock_file_path = lock_file_path
        self._fd = None

    def acquire(self):
        if self._fd is not None:
            return False
        fd = os.open(self.lock_file_path, os.O_WRONLY | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def blocking_acquire(self, timeout=None, poll_interval=0.01):
        start = time.monotonic()
        while not self.acquire():
            if timeout is not None and (time.monotonic() - start) > timeout:
                raise TimeoutError(f"Timed out waiting for lock: {self.lock_file_path}")
            time.sleep(poll_interval)
        return True

    def release(self):
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        self.blocking_acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


def _is_locked_by_another(lock_path):
    probe = _FlockFileLock(str(lock_path))
    if probe.acquire():
        probe.release()
        return False
    return True


def _install_fake_tvm_ffi(load_inline_fn, load_module_fn):
    tvm_ffi_mod = types.ModuleType("tvm_ffi")
    cpp_mod = types.ModuleType("tvm_ffi.cpp")
    module_mod = types.ModuleType("tvm_ffi.module")
    utils_mod = types.ModuleType("tvm_ffi.utils")

    cpp_mod.load_inline = load_inline_fn
    module_mod.load_module = load_module_fn
    utils_mod.FileLock = _FlockFileLock

    saved = {}
    updates = {
        "tvm_ffi": tvm_ffi_mod,
        "tvm_ffi.cpp": cpp_mod,
        "tvm_ffi.module": module_mod,
        "tvm_ffi.utils": utils_mod,
    }
    for key, val in updates.items():
        saved[key] = sys.modules.get(key)
        sys.modules[key] = val
    return saved


def _restore_modules(saved):
    for key, val in saved.items():
        if val is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = val


def _rank0_compile_worker(cache_dir, compiling_evt, finish_evt, result_queue):
    os.environ["TVM_FFI_CACHE_DIR"] = cache_dir
    sglang_jit = _load_sglang_jit()

    def fake_load_inline(name, **kwargs):
        build_dir = Path(kwargs["build_directory"])
        # Mirror tvm_ffi.cpp.build_inline acquiring build_dir / "lock" internally.
        inner_lock = _FlockFileLock(str(build_dir / "lock"))
        inner_lock.blocking_acquire(timeout=2.0)
        try:
            compiling_evt.set()
            if not finish_evt.wait(timeout=10.0):
                raise TimeoutError("Timed out waiting to finish compile")
            (build_dir / f"{name}.so").write_bytes(b"compiled-so")
        finally:
            inner_lock.release()
        return "compiled-by-rank0"

    def fake_load_module(path, keep_module_alive=True):
        raise AssertionError(f"rank0 should not load pre-existing module: {path}")

    saved = _install_fake_tvm_ffi(fake_load_inline, fake_load_module)
    try:
        res = sglang_jit.load_sglang_kernel(
            "test_kernel",
            "compat/c4_decode_v2.cuh",
            "dummy_symbol",
            (8, 0),
        )
        result_queue.put(("rank0", res))
    finally:
        _restore_modules(saved)


def _rank1_wait_worker(cache_dir, entered_evt, result_queue):
    os.environ["TVM_FFI_CACHE_DIR"] = cache_dir
    sglang_jit = _load_sglang_jit()

    def fake_load_inline(name, **kwargs):
        entered_evt.set()
        raise AssertionError("rank1 should reuse cached .so instead of compiling")

    def fake_load_module(path, keep_module_alive=True):
        entered_evt.set()
        return f"loaded:{Path(path).read_bytes().decode()}:{keep_module_alive}"

    saved = _install_fake_tvm_ffi(fake_load_inline, fake_load_module)
    try:
        res = sglang_jit.load_sglang_kernel(
            "test_kernel",
            "compat/c4_decode_v2.cuh",
            "dummy_symbol",
            (8, 0),
        )
        result_queue.put(("rank1", res))
    finally:
        _restore_modules(saved)


class SglangJitLockTest(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._prev_cache_dir = os.environ.get("TVM_FFI_CACHE_DIR")
        self._prev_arch_list = os.environ.get("TVM_FFI_CUDA_ARCH_LIST")
        os.environ["TVM_FFI_CACHE_DIR"] = self._tmpdir.name
        self.sglang_jit = _load_sglang_jit()

    def tearDown(self):
        if self._prev_cache_dir is None:
            os.environ.pop("TVM_FFI_CACHE_DIR", None)
        else:
            os.environ["TVM_FFI_CACHE_DIR"] = self._prev_cache_dir
        if self._prev_arch_list is None:
            os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)
        else:
            os.environ["TVM_FFI_CUDA_ARCH_LIST"] = self._prev_arch_list
        self._tmpdir.cleanup()

    def test_lock_held_and_env_restored_during_cold_build(self):
        os.environ["TVM_FFI_CUDA_ARCH_LIST"] = "9.0"
        observed = {}

        def fake_load_inline(name, **kwargs):
            build_dir = Path(kwargs["build_directory"])
            observed["outer_locked"] = _is_locked_by_another(build_dir / ".rtp.lock")
            observed["arch_list"] = os.environ.get("TVM_FFI_CUDA_ARCH_LIST")
            inner_lock = _FlockFileLock(str(build_dir / "lock"))
            inner_lock.blocking_acquire(timeout=1.0)
            inner_lock.release()
            return "compiled-module"

        def fake_load_module(path, keep_module_alive=True):
            raise AssertionError("load_module should not run on cold cache")

        saved = _install_fake_tvm_ffi(fake_load_inline, fake_load_module)
        try:
            result = self.sglang_jit.load_sglang_kernel(
                "cold_kernel",
                "compat/c4_decode_v2.cuh",
                "dummy_symbol",
                (8, 0),
            )
        finally:
            _restore_modules(saved)

        self.assertEqual(result, "compiled-module")
        self.assertTrue(observed["outer_locked"])
        self.assertEqual(observed["arch_list"], "8.0")
        self.assertEqual(os.environ.get("TVM_FFI_CUDA_ARCH_LIST"), "9.0")

    def test_env_restored_when_load_inline_raises(self):
        os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)

        def fake_load_inline(name, **kwargs):
            self.assertEqual(os.environ.get("TVM_FFI_CUDA_ARCH_LIST"), "8.9")
            raise RuntimeError("compile failed")

        saved = _install_fake_tvm_ffi(fake_load_inline, lambda *_a, **_kw: None)
        try:
            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                self.sglang_jit.load_sglang_kernel(
                    "failing_kernel",
                    "compat/c4_decode_v2.cuh",
                    "dummy_symbol",
                    (8, 9),
                )
        finally:
            _restore_modules(saved)

        self.assertNotIn("TVM_FFI_CUDA_ARCH_LIST", os.environ)

    def test_cache_hit_returns_early_without_load_inline(self):
        os.environ.pop("TVM_FFI_CUDA_ARCH_LIST", None)
        inline_calls = []

        def fake_load_inline(name, **kwargs):
            inline_calls.append(name)
            build_dir = Path(kwargs["build_directory"])
            (build_dir / f"{name}.so").write_bytes(b"so-v1")
            return "built"

        def fake_load_module(path, keep_module_alive=True):
            return f"cached:{Path(path).read_bytes().decode()}"

        saved = _install_fake_tvm_ffi(fake_load_inline, fake_load_module)
        try:
            first = self.sglang_jit.load_sglang_kernel(
                "cached_kernel",
                "compat/c4_decode_v2.cuh",
                "dummy_symbol",
                (8, 0),
            )
            self.sglang_jit.load_sglang_kernel.cache_clear()
            second = self.sglang_jit.load_sglang_kernel(
                "cached_kernel",
                "compat/c4_decode_v2.cuh",
                "dummy_symbol",
                (8, 0),
            )
        finally:
            _restore_modules(saved)

        self.assertEqual(first, "built")
        self.assertEqual(second, "cached:so-v1")
        self.assertEqual(len(inline_calls), 1)
        self.assertNotIn("TVM_FFI_CUDA_ARCH_LIST", os.environ)

    def test_unusable_cached_so_rebuilds_while_holding_lock(self):
        os.environ["TVM_FFI_CUDA_ARCH_LIST"] = "7.5"
        observed = {}

        def seed_load_inline(name, **kwargs):
            build_dir = Path(kwargs["build_directory"])
            (build_dir / f"{name}.so").write_bytes(b"corrupt")
            return "seeded"

        saved = _install_fake_tvm_ffi(seed_load_inline, lambda *_a, **_kw: None)
        try:
            self.sglang_jit.load_sglang_kernel(
                "rebuild_kernel",
                "compat/c4_decode_v2.cuh",
                "dummy_symbol",
                (8, 6),
            )
        finally:
            _restore_modules(saved)

        self.sglang_jit.load_sglang_kernel.cache_clear()

        def failing_load_module(path, keep_module_alive=True):
            raise OSError("corrupt shared object")

        def rebuild_load_inline(name, **kwargs):
            build_dir = Path(kwargs["build_directory"])
            observed["outer_locked"] = _is_locked_by_another(build_dir / ".rtp.lock")
            observed["stale_removed"] = not (build_dir / f"{name}.so").exists()
            observed["arch_list"] = os.environ.get("TVM_FFI_CUDA_ARCH_LIST")
            inner_lock = _FlockFileLock(str(build_dir / "lock"))
            inner_lock.blocking_acquire(timeout=1.0)
            inner_lock.release()
            return "rebuilt"

        saved = _install_fake_tvm_ffi(rebuild_load_inline, failing_load_module)
        try:
            with self.assertLogs(level="WARNING") as logs:
                result = self.sglang_jit.load_sglang_kernel(
                    "rebuild_kernel",
                    "compat/c4_decode_v2.cuh",
                    "dummy_symbol",
                    (8, 6),
                )
        finally:
            _restore_modules(saved)

        self.assertEqual(result, "rebuilt")
        self.assertTrue(observed["outer_locked"])
        self.assertTrue(observed["stale_removed"])
        self.assertEqual(observed["arch_list"], "8.6")
        self.assertEqual(os.environ.get("TVM_FFI_CUDA_ARCH_LIST"), "7.5")
        self.assertTrue(
            any(
                "Cached TVM FFI module" in msg and "unusable; rebuilding" in msg
                for msg in logs.output
            )
        )

    def test_second_rank_waits_on_lock_and_hits_cached_so(self):
        ctx = multiprocessing.get_context("spawn")
        compiling_evt = ctx.Event()
        finish_evt = ctx.Event()
        rank1_entered_evt = ctx.Event()
        result_queue = ctx.Queue()

        rank0 = ctx.Process(
            target=_rank0_compile_worker,
            args=(self._tmpdir.name, compiling_evt, finish_evt, result_queue),
        )
        rank1 = ctx.Process(
            target=_rank1_wait_worker,
            args=(self._tmpdir.name, rank1_entered_evt, result_queue),
        )
        rank0.start()
        try:
            self.assertTrue(
                compiling_evt.wait(timeout=10.0), "rank0 did not enter compile"
            )
            rank1.start()
            # Rank 1 must stay blocked on the outer FileLock until rank 0 finishes.
            self.assertFalse(
                rank1_entered_evt.wait(timeout=0.3),
                "rank1 bypassed lock before rank0 finished compile",
            )
            finish_evt.set()
            rank0.join(timeout=10.0)
            rank1.join(timeout=10.0)
            self.assertEqual(rank0.exitcode, 0)
            self.assertEqual(rank1.exitcode, 0)

            results = dict(
                [result_queue.get(timeout=5.0), result_queue.get(timeout=5.0)]
            )
            self.assertEqual(results["rank0"], "compiled-by-rank0")
            self.assertEqual(results["rank1"], "loaded:compiled-so:True")
        finally:
            finish_evt.set()
            for proc in (rank0, rank1):
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
