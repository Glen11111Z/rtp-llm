import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path

from rtp_llm.utils.torch_extension_lock import (
    load_cached_extension,
    locked_build_directory,
)


def _hold_build_lock(root, ready, release):
    with locked_build_directory(root) as directory:
        (directory / "lock").write_text("active compiler")
        (directory / "artifact.so").write_bytes(b"preserved artifact")
        ready.send(str(directory))
        if not release.wait(timeout=30):
            raise TimeoutError("test did not release the build owner")


class TorchExtensionLockTest(unittest.TestCase):
    def test_reuses_artifacts_and_preserves_legacy_baton(self):
        with tempfile.TemporaryDirectory() as root:
            legacy = Path(root) / "lock"
            legacy.write_text("legacy builder")
            with locked_build_directory(root) as directory:
                (directory / "artifact.so").write_bytes(b"cached module")
                inode = (directory.parent / ".load.lock").stat().st_ino
            with locked_build_directory(root, timeout_seconds=0) as reused:
                self.assertEqual(reused, directory)
                self.assertEqual(
                    (reused / "artifact.so").read_bytes(), b"cached module"
                )
                self.assertEqual((reused.parent / ".load.lock").stat().st_ino, inode)
            self.assertEqual(legacy.read_text(), "legacy builder")

    def test_live_owner_is_protected_and_killed_owner_recovers(self):
        context = multiprocessing.get_context("spawn")
        reader, ready = context.Pipe(duplex=False)
        release = context.Event()
        with tempfile.TemporaryDirectory() as root:
            owner = context.Process(
                target=_hold_build_lock, args=(root, ready, release)
            )
            owner.start()
            try:
                self.assertTrue(
                    reader.poll(timeout=10), "build owner did not acquire lock"
                )
                directory = Path(reader.recv())
                with self.assertRaises(TimeoutError):
                    with locked_build_directory(root, timeout_seconds=0.15):
                        self.fail("entered while another process owns the build")
                self.assertEqual((directory / "lock").read_text(), "active compiler")
                owner.kill()
                owner.join(timeout=10)
                self.assertFalse(owner.is_alive())
                with locked_build_directory(root, timeout_seconds=1) as recovered:
                    self.assertNotEqual(recovered, directory)
                    self.assertFalse((recovered / "lock").exists())
                    self.assertEqual(
                        (directory / "artifact.so").read_bytes(), b"preserved artifact"
                    )
                    self.assertTrue((directory / "lock").exists())
            finally:
                if owner.is_alive():
                    owner.terminate()
                owner.join(timeout=10)
                reader.close()
                ready.close()

    def test_exception_releases_build_lock(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                with locked_build_directory(root):
                    raise RuntimeError("build failed")
            with locked_build_directory(root, timeout_seconds=0):
                pass

    def test_stale_baton_in_published_directory_does_not_wedge_subsequent_build(self):
        with tempfile.TemporaryDirectory() as root:
            with locked_build_directory(root) as initial:
                (initial / "artifact.so").write_bytes(b"v1")
            # Simulate a leftover PyTorch FileBaton (`lock`) inside the published
            # build directory after an abrupt SIGKILL.
            (initial / "lock").write_text("stale baton")
            with locked_build_directory(root, timeout_seconds=0) as recovered:
                self.assertNotEqual(recovered, initial)
                baton = recovered / "lock"
                self.assertFalse(os.path.lexists(baton))
                # Verify an exclusive FileBaton creation succeeds immediately.
                fd = os.open(baton, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
                baton.unlink()
                (recovered / "artifact.so").write_bytes(b"v2")
            with locked_build_directory(root, timeout_seconds=0) as reused:
                self.assertEqual(reused, recovered)
                self.assertEqual((reused / "artifact.so").read_bytes(), b"v2")

    def test_corrupt_current_pointer_and_broken_lock_symlink_recover(self):
        with tempfile.TemporaryDirectory() as root:
            with locked_build_directory(root) as initial:
                (initial / "artifact.so").write_bytes(b"v1")
            (initial / "lock").symlink_to(initial / "nonexistent-target")
            with locked_build_directory(root, timeout_seconds=0) as recovered:
                self.assertNotEqual(recovered, initial)
                self.assertFalse(os.path.lexists(recovered / "lock"))
            (Path(root) / "rtp_flock_v1" / "current").write_bytes(b"\xff\xfe")
            with locked_build_directory(root, timeout_seconds=0) as fresh:
                self.assertNotEqual(fresh, recovered)
                self.assertTrue(fresh.is_dir())

    def test_load_cached_extension_missing_and_corrupt_fail_open(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(load_cached_extension("missing_ext", root))
            corrupt = Path(root) / "corrupt_ext.so"
            corrupt.write_bytes(b"not-a-valid-elf-shared-object")
            with self.assertLogs(level="WARNING"):
                self.assertIsNone(load_cached_extension("corrupt_ext", root))


if __name__ == "__main__":
    unittest.main()
