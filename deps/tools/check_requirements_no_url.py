#!/usr/bin/env python3
"""Enforce the rtp-opensource PyPI wheel policy across deps/ and arch_select.bzl.

Policy:
  1. Never reference retired ``rtp-maga.*`` or ``search-ad.*`` endpoints anywhere
     in dependency manifests, lock files, ``deps/http.bzl``, or ``arch_select.bzl``.
  2. Requirements manifests (``deps/requirements*.txt``, ``deps/requirements*.in``,
     ``deps/requirements_lock_*.txt``) and ``arch_config/arch_select.bzl`` wheel lists
     must resolve packages by ``name==version`` from PyPI indexes (uploading custom
     or mirrored wheels to ``oss://rtp-opensource/rtp_llm/<arch>/`` and rebuilding
     indexes via ``deps/tools/rebuild_pypi_index.py``), NEVER via direct HTTP(S) URLs,
     except explicit allowlisted non-wheel archives and PPU vendor SDK endpoints.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

URL_RE = re.compile(r"https?://[^\s\"'<>()`\\]+")
RETIRED_HOST_RE = re.compile(r"^https?://(?:[^/]*\.)?(?:rtp-maga|search-ad)\.", re.I)

# Intentional, reviewed non-wheel / vendor exceptions only.
ALLOWLIST_PREFIXES = (
    # Non-wheel source/binary archives:
    ("https://github.com/Dao-AILab/quack/archive/", None),
    ("https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/rocm/amd_smi.tar", None),
    # PPU vendor SDK repository (until mirrored to rtp-opensource):
    (
        "https://pkg.flytiger-eco.com/artifactory/pypi_generic/",
        {"requirements_torch_ppu.txt", "requirements_lock_torch_ppu.txt", "arch_select.bzl"},
    ),
)


def _is_allowlisted(url: str, filename: str) -> bool:
    for prefix, allowed_files in ALLOWLIST_PREFIXES:
        if url.startswith(prefix):
            if allowed_files is None or filename in allowed_files:
                return True
    return False


def _strip_full_line_comment(line: str) -> bool:
    return not line.lstrip() or line.lstrip().startswith("#")


def check_repo(deps_dir: Path, arch_select: Path) -> list[str]:
    violations: list[str] = []

    req_files = sorted(
        p
        for p in list(deps_dir.glob("requirements*.txt")) + list(deps_dir.glob("requirements*.in"))
        if p.is_file()
    )
    if not req_files:
        violations.append(f"{deps_dir}: no requirements*.txt/.in files found")
    if not arch_select.is_file():
        violations.append(f"{arch_select}: missing arch_select.bzl")

    bzl_http = deps_dir / "http.bzl"
    retired_scan = list(req_files) + ([bzl_http] if bzl_http.is_file() else [])
    if arch_select.is_file():
        retired_scan.append(arch_select)

    for path in retired_scan:
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            if _strip_full_line_comment(line):
                continue
            for url in URL_RE.findall(line):
                if RETIRED_HOST_RE.match(url):
                    violations.append(
                        f"{path}:{lineno}: retired endpoint forbidden: {url} "
                        "(mirror to oss://rtp-opensource + rebuild_pypi_index.py)"
                    )

    wheel_files = list(req_files) + ([arch_select] if arch_select.is_file() else [])
    for path in wheel_files:
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            if _strip_full_line_comment(line):
                continue
            for url in URL_RE.findall(line):
                if RETIRED_HOST_RE.match(url):
                    continue  # already reported above
                if not _is_allowlisted(url, path.name):
                    violations.append(
                        f"{path}:{lineno}: direct dependency URL forbidden outside allowlist: {url} "
                        "(upload wheel to oss://rtp-opensource/rtp_llm/<arch>/, run "
                        "deps/tools/rebuild_pypi_index.py, and pin pkg==version)"
                    )
    return violations


def _resolve_defaults(
    deps_marker: str | None = None, arch_rloc: str | None = None
) -> tuple[Path, Path]:
    srcdir = os.environ.get("TEST_SRCDIR")
    if srcdir and deps_marker and arch_rloc:
        return (Path(srcdir) / deps_marker).parent, Path(srcdir) / arch_rloc

    script_deps = Path(__file__).resolve().parent.parent
    arch_default = script_deps.parent / "arch_config" / "arch_select.bzl"
    if arch_default.is_file():
        return script_deps, arch_default

    if srcdir:
        for candidate_ws in (os.environ.get("TEST_WORKSPACE", ""), "rtp_llm", "_main", "__main__"):
            if not candidate_ws:
                continue
            d = Path(srcdir) / candidate_ws / "deps"
            a = Path(srcdir) / "arch_config" / "arch_select.bzl"
            if d.is_dir() and a.is_file():
                return d, a
    return script_deps, arch_default


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--arch-select", type=Path, default=None)
    ap.add_argument("--deps-marker", default=None, help="Bazel rlocationpath for deps/requirements_base.txt")
    ap.add_argument("--arch-select-rloc", default=None, help="Bazel rlocationpath for @arch_config//:arch_select.bzl")
    args = ap.parse_args(argv)

    def_deps, def_arch = _resolve_defaults(args.deps_marker, args.arch_select_rloc)
    deps_dir = args.deps_dir or def_deps
    arch_select = args.arch_select or def_arch

    violations = check_repo(deps_dir, arch_select)
    if violations:
        print("FAIL: dependency URL policy violations found:", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"OK: all dependency manifests under {deps_dir} and {arch_select} comply with rtp-opensource PyPI policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
