#!/usr/bin/env python3
"""Main-workspace entrypoint for rtp-opensource PyPI wheel policy check."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _locate_checker() -> Path:
    srcdir = os.environ.get("TEST_SRCDIR")
    if srcdir:
        for ws in ("rtp_deps", "rtp_llm", os.environ.get("TEST_WORKSPACE", "")):
            if not ws:
                continue
            p = Path(srcdir) / ws / "tools" / "check_requirements_no_url.py"
            if p.is_file():
                return p
    return Path(__file__).resolve().parents[2] / "deps" / "tools" / "check_requirements_no_url.py"


def main() -> int:
    checker = _locate_checker()
    proc = subprocess.run([sys.executable, str(checker), *sys.argv[1:]], check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
