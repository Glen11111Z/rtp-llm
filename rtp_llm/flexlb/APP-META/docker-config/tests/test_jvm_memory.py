"""Check the FlexLB JVM memory pools selected from container limits and explicit overrides."""

import os
import subprocess
import unittest
from pathlib import Path

SETENV = Path(__file__).resolve().parents[1] / "environment/common/bin/setenv.sh"


def jvm_sizes(container_mb, **overrides):
    result = subprocess.run(
        [
            "bash",
            "-ec",
            'source "$1"; configure_jvm_memory "$2"; '
            'echo "$SERVICE_JVM_XMS $SERVICE_JVM_XMX $maxDirectMemory $maxMetaspace $reservedCodeCache"',
            "test",
            str(SETENV),
            str(container_mb),
        ],
        env={"PATH": os.defpath, "SETENV_SETTED": "true", **overrides},
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return result.stdout.strip().split()


class JvmMemoryTest(unittest.TestCase):
    def test_default_heap_across_container_profiles(self):
        for container, heap in [
            (2048, 1310),
            (2049, 1311),
            (4096, 2621),
            (16383, 10485),
            (16384, 10485),
            (16385, 11265),
            (24576, 15728),
            (24577, 18432),
            (32768, 20971),
            (32769, 25601),
            (40960, 32768),
            (256000, 163840),
        ]:
            with self.subTest(container_mb=container):
                xms, xmx, direct, metaspace, code_cache = jvm_sizes(container)
                self.assertEqual((xms, xmx), (f"{heap}m", f"{heap}m"))
                off_heap = container - heap
                direct_mb = int(direct[:-1])
                metaspace_mb = int(metaspace[:-1])
                code_cache_mb = int(code_cache[:-1])
                native_headroom = off_heap - direct_mb - metaspace_mb - code_cache_mb
                if container > 2048:
                    native_reserve = container // 8
                    direct_limit = off_heap - metaspace_mb - code_cache_mb - native_reserve
                    self.assertEqual(direct, f"{min(off_heap // 2, direct_limit)}m")
                    self.assertGreaterEqual(native_headroom, native_reserve)
                else:
                    self.assertEqual(direct, f"{off_heap // 2}m")
                    self.assertGreater(native_headroom, 0)

        self.assertEqual(jvm_sizes(40960), ["32768m", "32768m", "2048m", "512m", "512m"])
        self.assertEqual(jvm_sizes(32769), ["25601m", "25601m", "2048m", "512m", "512m"])

    def test_explicit_direct_memory_limits_default_heap(self):
        self.assertEqual(
            jvm_sizes(40960, FLEXLB_JVM_MAX_DIRECT="8g"),
            ["26624m", "26624m", "8g", "512m", "512m"],
        )

    def test_explicit_direct_memory_can_exceed_half_the_off_heap_space(self):
        self.assertEqual(
            jvm_sizes(40960, FLEXLB_JVM_XMX="4g", FLEXLB_JVM_MAX_DIRECT="20g"),
            ["4g", "4g", "20g", "512m", "512m"],
        )

    def test_direct_memory_follows_explicit_max_heap(self):
        for container, xmx, direct, metaspace, code_cache in [
            (4096, "3g", "256m", "128m", "128m"),
            (16384, "12g", "1024m", "512m", "512m"),
            (40960, "33g", "1024m", "512m", "512m"),
            (40960, "4g", "18432m", "512m", "512m"),
        ]:
            with self.subTest(container_mb=container, xmx=xmx):
                sizes = jvm_sizes(container, FLEXLB_JVM_XMX=xmx)
                self.assertEqual(sizes[1:], [xmx, direct, metaspace, code_cache])

    def test_explicit_max_heap_leaving_no_direct_budget_is_rejected(self):
        for container, xmx in [
            (4096, "3328m"),
            (16384, "13312m"),
            (40960, "34g"),
        ]:
            with self.subTest(container_mb=container, xmx=xmx):
                with self.assertRaises(subprocess.CalledProcessError):
                    jvm_sizes(container, FLEXLB_JVM_XMX=xmx)

    def test_direct_memory_uses_final_small_container_pools(self):
        self.assertEqual(
            jvm_sizes(2048, FLEXLB_JVM_XMX="1408m"),
            ["1310m", "1408m", "320m", "128m", "64m"],
        )

    def test_explicit_initial_heap_does_not_change_direct_memory(self):
        self.assertEqual(
            jvm_sizes(40960, FLEXLB_JVM_XMS="4g"),
            ["4g", "32768m", "2048m", "512m", "512m"],
        )

    def test_oversized_overrides_are_rejected(self):
        for container, overrides in [
            (40960, {"FLEXLB_JVM_XMX": "32g", "FLEXLB_JVM_MAX_DIRECT": "8g"}),
            (40960, {"FLEXLB_JVM_XMX": "33g", "FLEXLB_JVM_MAX_DIRECT": "2g"}),
        ]:
            with self.subTest(container_mb=container, overrides=overrides):
                with self.assertRaises(subprocess.CalledProcessError):
                    jvm_sizes(container, **overrides)
