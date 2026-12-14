import fcntl
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from filelock import FileLock

from rtp_llm.test.utils import jit_sys_path_setup as setup


class FlashinferCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_same_version_patch_gets_a_distinct_stable_copy(self):
        source = self.root / "pip_cuda13_torch_flashinfer" / "flashinfer"
        source.mkdir(parents=True)
        kernel = source / "kernel.py"
        kernel.write_text("allocate = 'make_fragment'\n")
        cache = self.root / "cache"
        cache.mkdir()
        with patch.object(
            setup, "get_package_info", return_value=("0.6.9", str(source), None)
        ):
            old = Path(setup.copy_package_with_lock("flashinfer", cache))
            kernel.write_text("allocate = 'make_rmem_tensor'\n")
            new = Path(setup.copy_package_with_lock("flashinfer", cache))
            self.assertNotEqual(old, new)
            self.assertIn("make_fragment", (old / "flashinfer/kernel.py").read_text())
            self.assertIn(
                "make_rmem_tensor", (new / "flashinfer/kernel.py").read_text()
            )
            self.assertEqual(
                str(new), setup.copy_package_with_lock("flashinfer", cache)
            )

    def test_deep_gemm_cuh_patch_gets_a_distinct_stable_copy(self):
        source = self.root / "pip_cuda13_arm_torch_deep_gemm" / "deep_gemm"
        header = source / "include/deep_gemm/epilogue/sm100_dsv41_qkv.cuh"
        header.parent.mkdir(parents=True)
        header.write_text("kv_out = rounded;\n")
        cache = self.root / "cache"
        cache.mkdir()
        with patch.object(
            setup,
            "get_package_info",
            return_value=("2.8.2+55c12bf.cu132", str(source), None),
        ):
            old = Path(setup.copy_package_with_lock("deep_gemm", cache))
            header.write_text("kv_out = roundtripped;\n")
            new = Path(setup.copy_package_with_lock("deep_gemm", cache))
            self.assertNotEqual(old, new)
            self.assertIn(
                "rounded",
                (
                    old / "deep_gemm/include/deep_gemm/epilogue/sm100_dsv41_qkv.cuh"
                ).read_text(),
            )
            self.assertIn(
                "roundtripped",
                (
                    new / "deep_gemm/include/deep_gemm/epilogue/sm100_dsv41_qkv.cuh"
                ).read_text(),
            )
            self.assertEqual(str(new), setup.copy_package_with_lock("deep_gemm", cache))

    def test_source_identity_ignores_action_path_and_bytecode(self):
        sources = [
            self.root / action / "pip_flashinfer" / "flashinfer"
            for action in ("a", "b")
        ]
        for source in sources:
            source.mkdir(parents=True)
            (source / "kernel.py").write_text("allocate = 'make_rmem_tensor'\n")
        (sources[0] / "__pycache__").mkdir()
        (sources[0] / "__pycache__/kernel.pyc").write_bytes(b"cached")
        self.assertEqual(
            setup._cache_key("flashinfer", "0.6.9", sources[0], None),
            setup._cache_key("flashinfer", "0.6.9", sources[1], None),
        )

    def make_op(self, relative, compiler=None):
        op = self.root / relative
        op.mkdir(parents=True)
        (op / "build.ninja").write_text(
            f"cxx = {compiler or sys.executable}\ncflags = -I{self.root}\n"
        )
        return op

    def test_versioned_workspace_drops_removed_compiler_only(self):
        prefix = ".cache/flashinfer/0.6.9/100a/cached_ops"
        stale = self.make_op(f"{prefix}/stale", self.root / "removed-g++")
        valid = self.make_op(f"{prefix}/valid")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertFalse(stale.exists())
        self.assertTrue((valid / "build.ninja").exists())

    def test_resolved_workspace_drops_missing_nvcc_host_compiler(self):
        op = self.make_op("cached_ops/stale")
        with (op / "build.ninja").open("a") as f:
            f.write(f"cuda_cflags = -ccbin {self.root}/removed-gcc\n")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertFalse(op.exists())

    def test_keeps_busy_op(self):
        op = self.make_op("cached_ops/stale", self.root / "removed-g++")
        lock_path = op.parent / "tmp" / "stale.lock"
        lock_path.parent.mkdir()
        with FileLock(str(lock_path)):
            with patch.object(
                setup, "FileLock", side_effect=lambda p, **kw: FileLock(p, timeout=0)
            ):
                setup._evict_dangling_flashinfer_ops(self.root)
        self.assertTrue(op.exists())

    def test_does_not_scan_unrelated_directories(self):
        op = self.make_op("models/model/cached_ops/stale", self.root / "removed-g++")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertTrue(op.exists())

    def test_drops_runfiles_includes(self):
        op = self.make_op("cached_ops/stale")
        include = self.root / "action.runfiles" / "include"
        include.mkdir(parents=True)
        with (op / "build.ninja").open("a") as f:
            f.write(f"cflags = -isystem {include}\n")
        setup._evict_dangling_flashinfer_ops(self.root)
        self.assertFalse(op.exists())

    def test_patched_wheel_uses_its_own_cached_copy(self):
        paths = []
        cache = self.root / "cache"
        cache.mkdir()
        for contents in ("original", "patched"):
            runfiles = self.root / contents
            site = runfiles / "pip_gpu_cuda13_torch_flashinfer_python" / "site-packages"
            package = site / "flashinfer"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text(contents)
            metadata = site / "flashinfer_python-0.7.5.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text(
                "Name: flashinfer-python\nVersion: 0.7.5\n"
            )
            (metadata / "RECORD").write_text(f"flashinfer/__init__.py,{contents}\n")
            with patch.dict(os.environ, {"RUNFILES_DIR": str(runfiles)}):
                cached_site = Path(setup.copy_package_with_lock("flashinfer", cache))
            self.assertEqual(
                (cached_site / "flashinfer/__init__.py").read_text(), contents
            )
            paths.append(cached_site)
        self.assertNotEqual(*paths)


class UtJitCachePersistenceTest(unittest.TestCase):
    _CACHE_ENVS = (
        "FLASHINFER_WORKSPACE_BASE",
        "TRITON_CACHE_DIR",
        "DG_JIT_CACHE_DIR",
        "TRTLLM_DG_CACHE_DIR",
        "TVM_FFI_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "PYTORCH_KERNEL_CACHE_PATH",
        "TORCH_EXTENSIONS_DIR",
        "HIPPO_APP_WORKDIR",
        "REMOTE_JIT_DIR",
        "RUNFILES_DIR",
        "_JIT_CACHE_PATHS",
        setup.cache_env._AUTOMATIC_CACHE_ENVS,
    )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def _clean_env(self):
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in self._CACHE_ENVS:
            os.environ.pop(name, None)

    def test_default_root_uses_hippo_workdir_and_separates_from_smoke_cache(self):
        self._clean_env()
        hippo = self.root / "hippo_worker"
        hippo.mkdir()
        os.environ["HIPPO_APP_WORKDIR"] = str(hippo)
        py_abi = "cp%d%d" % sys.version_info[:2]

        with (
            patch.object(setup, "_detect_cuda_version", return_value="13.2.1"),
            patch.object(setup, "_detect_cxx_hash", return_value="deadbeef"),
            patch.object(setup, "get_package_info", return_value=(None, None, None)),
            patch.object(setup, "_probe_dist_fingerprints", return_value=[]),
        ):
            setup.setup_jit_cache(packages=[])

        expected_base = hippo / "main" / "ut_jit_cache"
        self.assertTrue(expected_base.is_dir())
        self.assertFalse((hippo / "main" / "jit_cache").exists())

        fi_dir = Path(os.environ["FLASHINFER_WORKSPACE_BASE"])
        trtllm_dir = Path(os.environ["TRTLLM_DG_CACHE_DIR"])
        dg_dir = Path(os.environ["DG_JIT_CACHE_DIR"])
        tvm_dir = Path(os.environ["TVM_FFI_CACHE_DIR"])
        cute_dir = Path(os.environ["CUTE_DSL_CACHE_DIR"])
        tilelang_dir = Path(os.environ["TILELANG_CACHE_DIR"])
        pytorch_kernel_dir = Path(os.environ["PYTORCH_KERNEL_CACHE_PATH"])
        torch_ext_dir = Path(os.environ["TORCH_EXTENSIONS_DIR"])
        triton_dir = Path(os.environ["TRITON_CACHE_DIR"])

        for configured in (
            fi_dir,
            trtllm_dir,
            dg_dir,
            tvm_dir,
            cute_dir,
            tilelang_dir,
            pytorch_kernel_dir,
            torch_ext_dir,
            triton_dir,
        ):
            self.assertTrue(configured.is_dir(), configured)
            self.assertIn(expected_base, configured.parents)

        self.assertEqual(fi_dir.parent, expected_base / "flashinfer")
        self.assertEqual(trtllm_dir.parent, expected_base / "trtllm_deep_gemm")
        self.assertEqual(trtllm_dir.name, fi_dir.name)
        self.assertEqual(dg_dir.parent, expected_base / "deep_gemm")
        self.assertEqual(tvm_dir, expected_base / "tvm_ffi" / f"{py_abi}_cu13.2.1")
        self.assertEqual(
            torch_ext_dir, expected_base / "torch_extensions" / f"{py_abi}_cu13.2.1"
        )
        self.assertEqual(cute_dir.parent, expected_base / "cute_dsl")
        self.assertEqual(tilelang_dir.parent, expected_base / "tilelang")
        self.assertEqual(
            pytorch_kernel_dir.parent, expected_base / "pytorch_kernel_cache"
        )
        self.assertEqual(triton_dir, expected_base / "triton_disk" / py_abi)

    def test_default_root_falls_back_to_home_when_hippo_unset_or_unwritable(self):
        self._clean_env()
        fake_home = self.root / "home"
        fake_home.mkdir()

        with patch.object(Path, "home", return_value=fake_home):
            self.assertEqual(setup._default_ut_jit_cache_root(), fake_home)

        hippo = self.root / "hippo_oserror"
        os.environ["HIPPO_APP_WORKDIR"] = str(hippo)
        with (
            patch.object(Path, "home", return_value=fake_home),
            patch.object(Path, "mkdir", side_effect=PermissionError("read-only")),
        ):
            self.assertEqual(setup._default_ut_jit_cache_root(), fake_home)

        symlink_hippo = self.root / "hippo_symlink"
        symlink_hippo.symlink_to(fake_home)
        os.environ["HIPPO_APP_WORKDIR"] = str(symlink_hippo)
        with patch.object(Path, "home", return_value=fake_home):
            self.assertEqual(setup._default_ut_jit_cache_root(), fake_home)

    def test_same_version_wheel_patches_get_distinct_flashinfer_and_deep_gemm_scopes(
        self,
    ):
        base = self.root / "ut_jit_cache"
        fi_src = self.root / "pip_gpu_cuda13_torch_flashinfer" / "flashinfer"
        dg_src = self.root / "pip_gpu_cuda13_torch_deep_gemm" / "deep_gemm"
        fi_src.mkdir(parents=True)
        dg_src.mkdir(parents=True)
        (fi_src / "ops.py").write_text("V = 1\n")
        (dg_src / "kernel.cuh").write_text("#define V 1\n")

        def run_once(record_tag):
            self._clean_env()

            def fake_pkg_info(name):
                if name == "flashinfer":
                    return ("0.7.6.post1", str(fi_src), f"fi_{record_tag}")
                if name == "deep_gemm":
                    return ("2.8.2", str(dg_src), f"dg_{record_tag}")
                return (None, None, None)

            with (
                patch.object(setup, "_detect_cuda_version", return_value="13.2.1"),
                patch.object(setup, "_detect_cxx_hash", return_value="11223344"),
                patch.object(setup, "get_package_info", side_effect=fake_pkg_info),
                patch.object(
                    setup,
                    "_probe_dist_fingerprints",
                    return_value=[f"nvidia-cutlass-dsl=4.4.2@{record_tag}"],
                ),
            ):
                setup.setup_jit_cache(
                    cache_dir=base, packages=["flashinfer", "deep_gemm"]
                )
            return {
                "fi": os.environ["FLASHINFER_WORKSPACE_BASE"],
                "trtllm": os.environ["TRTLLM_DG_CACHE_DIR"],
                "dg": os.environ["DG_JIT_CACHE_DIR"],
                "cute": os.environ["CUTE_DSL_CACHE_DIR"],
            }

        first = run_once("patchA")
        repeat = run_once("patchA")
        self.assertEqual(first, repeat)

        (fi_src / "ops.py").write_text("V = 2\n")
        (dg_src / "kernel.cuh").write_text("#define V 2\n")
        second = run_once("patchB")
        for key in ("fi", "trtllm", "dg", "cute"):
            self.assertNotEqual(first[key], second[key], key)

    def test_toolchain_changes_produce_distinct_scopes(self):
        base = self.root / "ut_jit_cache"

        def run_with_toolchain(cuda_ver, cxx_hash):
            self._clean_env()
            with (
                patch.object(setup, "_detect_cuda_version", return_value=cuda_ver),
                patch.object(setup, "_detect_cxx_hash", return_value=cxx_hash),
                patch.object(
                    setup, "get_package_info", return_value=(None, None, None)
                ),
                patch.object(setup, "_probe_dist_fingerprints", return_value=[]),
            ):
                setup.setup_jit_cache(cache_dir=base, packages=[])
            return (
                os.environ["FLASHINFER_WORKSPACE_BASE"],
                os.environ["DG_JIT_CACHE_DIR"],
                os.environ["TVM_FFI_CACHE_DIR"],
                os.environ["TORCH_EXTENSIONS_DIR"],
                os.environ["TILELANG_CACHE_DIR"],
                os.environ["PYTORCH_KERNEL_CACHE_PATH"],
            )

        a = run_with_toolchain("13.2.1", "aaaaaaaa")
        b = run_with_toolchain("13.2.1", "bbbbbbbb")
        c = run_with_toolchain("13.3.0", "aaaaaaaa")
        self.assertNotEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[3], b[3])
        self.assertNotEqual(a[4], b[4])
        self.assertNotEqual(a[5], b[5])
        for idx in range(6):
            self.assertNotEqual(a[idx], c[idx])

    def test_lru_pruning_keeps_three_newest_and_preserves_active_and_legacy_dirs(self):
        comp_root = self.root / "flashinfer"
        comp_root.mkdir()
        for idx, name in enumerate(("s1", "s2", "s3", "s4", "s5"), start=1):
            scope = comp_root / name
            scope.mkdir()
            marker = scope / ".last_used"
            marker.touch()
            os.utime(marker, (idx * 1000, idx * 1000))
        (comp_root / "cached_ops").mkdir()
        (comp_root / "tmp").mkdir()

        # Activate s1 (originally the oldest): s1 must be kept along with s5 and s4.
        setup._touch_and_prune_scopes(comp_root, active_scope="s1", keep=3)
        remaining = {p.name for p in comp_root.iterdir() if p.is_dir()}
        self.assertEqual(remaining, {"s1", "s4", "s5", "cached_ops", "tmp"})

    def test_lru_pruning_skips_when_prune_lock_is_busy(self):
        comp_root = self.root / "deep_gemm"
        comp_root.mkdir()
        for idx, name in enumerate(("s1", "s2", "s3", "s4", "s5"), start=1):
            scope = comp_root / name
            scope.mkdir()
            marker = scope / ".last_used"
            marker.touch()
            os.utime(marker, (idx * 1000, idx * 1000))

        with (comp_root / ".prune.lock").open("a+") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                setup._touch_and_prune_scopes(comp_root, active_scope="s5", keep=3)
            finally:
                fcntl.flock(held, fcntl.LOCK_UN)
        remaining = {p.name for p in comp_root.iterdir() if p.is_dir()}
        self.assertEqual(remaining, {"s1", "s2", "s3", "s4", "s5"})

    def test_package_copy_lru_pruning_isolates_packages_and_respects_busy_lock(self):
        pkg_dir = self.root / "python_packages"
        pkg_dir.mkdir()
        fi_keys = [f"flashinfer_python-0.7.{i}-cp310" for i in range(5)]
        torch_keys = [f"torch_python-2.13.{i}-cp310" for i in range(2)]
        for idx, key in enumerate(fi_keys, start=1):
            d = pkg_dir / key
            d.mkdir()
            marker = d / ".last_used"
            marker.touch()
            os.utime(marker, (idx * 1000, idx * 1000))
        for key in torch_keys:
            (pkg_dir / key).mkdir()

        # Hold the lock on fi_keys[0] (oldest) so only fi_keys[1] can be pruned.
        busy_lock = FileLock(str(pkg_dir / f".{fi_keys[0]}.lock"))
        with busy_lock:
            setup._touch_and_prune_package_copies(
                pkg_dir,
                {"flashinfer": fi_keys[4], "torch": torch_keys[1]},
                keep=3,
            )

        remaining = {p.name for p in pkg_dir.iterdir() if p.is_dir()}
        self.assertIn(fi_keys[0], remaining)  # skipped because lock was held
        self.assertNotIn(fi_keys[1], remaining)  # pruned
        self.assertTrue({fi_keys[2], fi_keys[3], fi_keys[4]}.issubset(remaining))
        self.assertTrue(set(torch_keys).issubset(remaining))


if __name__ == "__main__":
    unittest.main()
