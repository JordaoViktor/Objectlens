#!/usr/bin/env python3
"""Explicit download of approved MediaPipe Tasks landmark assets with checksums."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from download_models import download_with_checksum  # noqa: E402
from objectlens.core.config import get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    settings.ensure_directories()
    meta = json.loads((settings.root / "models" / "landmarks.json").read_text(encoding="utf-8"))
    fetched = 0
    for key, asset in meta["assets"].items():
        destination = settings.model_dir_path / asset["filename"]
        if download_with_checksum(asset["url"], destination, asset["sha256"]):
            fetched += 1
        print(f"[ok] {key}: {asset['notes']}")
    print(json.dumps({"assets_fetched": fetched, "model_dir": str(settings.model_dir_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
