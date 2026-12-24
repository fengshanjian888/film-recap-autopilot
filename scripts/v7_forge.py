#!/usr/bin/env python3
"""V7.0.0 Unified CLI Bridge (V6.0.1 + V6.1 + optional Rust `forge-media` acceleration).

Single entrypoint covering:
  - Optional Rust `forge-media` fast commands (set `FORGE_MEDIA_BIN` or place on `PATH`):
      status | scan | check | vo-lint | evidence | sub-check | dedup | encode | sheet | check-env | bench
  - All 7 V6.1 `v6_enhance.py` commands (with Rust pacing-report acceleration & V7 retention-lint upgrades):
      sidechain-mix | demucs-prep | pacing-report | score-window | export-srt | retention-lint | jlcut-audio
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ENHANCE_SCRIPT = HERE / "v6_enhance.py"

ENHANCE_COMMANDS = {
    "sidechain-mix",
    "demucs-prep",
    "pacing-report",
    "score-window",
    "export-srt",
    "retention-lint",
    "jlcut-audio",
}

REPO_ROOT = HERE.parent
DEFAULT_CANDIDATES = (
    os.environ.get("FORGE_MEDIA_BIN", "").strip(),
    str(REPO_ROOT / "rust" / "forge-media" / "target" / "release" / "forge-media.exe"),
    str(REPO_ROOT / "rust" / "forge-media" / "target" / "release" / "forge-media"),
    "forge-media.exe",
    "forge-media",
)


def find_forge_media() -> str | None:
    for cand in DEFAULT_CANDIDATES:
        if not cand:
            continue
        p = Path(cand)
        if p.is_file():
            return str(p)
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return None


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"status", "--version", "-v"}:
        exe = find_forge_media()
        info: dict[str, Any] = {
            "workflow_version": "7.0.0",
            "v6_enhance_present": ENHANCE_SCRIPT.is_file(),
            "forge_media_available": bool(exe),
            "forge_media_path": exe,
            "enhance_commands": sorted(ENHANCE_COMMANDS),
        }
        if exe:
            r = subprocess.run([exe, "--version"], text=True, capture_output=True)
            info["forge_media_version"] = (r.stdout or r.stderr).strip()
        print(json.dumps(info, ensure_ascii=False))
        return 0 if ENHANCE_SCRIPT.is_file() else 1

    # Forward all 7 V6.1 enhance commands directly to v6_enhance.py (Rust-accelerated when available)
    if args[0] in ENHANCE_COMMANDS:
        if not ENHANCE_SCRIPT.is_file():
            print(json.dumps({"ok": False, "error": f"Missing {ENHANCE_SCRIPT}"}, ensure_ascii=False), file=sys.stderr)
            return 2
        return subprocess.run([sys.executable, str(ENHANCE_SCRIPT), *args]).returncode

    exe = find_forge_media()
    if not exe:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "forge-media binary not found; set FORGE_MEDIA_BIN or add it to PATH (legacy Python commands remain available via v6_pipeline.py / v6_enhance.py)",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    return subprocess.run([exe, *args]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
