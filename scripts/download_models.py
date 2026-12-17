#!/usr/bin/env python3
"""Explicit allowlisted model download with SHA-256 verification (no startup downloads)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from objectlens.core.config import get_settings  # noqa: E402
from objectlens.vision.manifest import load_manifest, sha256_file  # noqa: E402


def download_with_checksum(url: str, destination: Path, expected_sha: str) -> bool:
    if destination.is_file():
        actual = sha256_file(destination)
        if actual == expected_sha:
            print(f"[ok] {destination.name} already present and verified")
            return False
        print(f"[warn] {destination.name} checksum mismatch; re-downloading")
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".download")
    print(f"[..] downloading {url} -> {destination}")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ObjectLens-model-fetch/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 (allowlisted manifest URL)
            digest = hashlib.sha256()
            size = 0
            with tmp.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > 512 * 1024 * 1024:
                        raise RuntimeError("download exceeded 512 MiB safety limit")
                    digest.update(chunk)
                    handle.write(chunk)
        actual = digest.hexdigest()
        if actual != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"checksum mismatch for {destination.name}: expected {expected_sha}, got {actual}"
            )
        os.chmod(tmp, 0o600)
        tmp.replace(destination)
        print(f"[ok] {destination.name} verified sha256={actual}")
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="only fetch this model id")
    args = parser.parse_args()
    settings = get_settings()
    settings.ensure_directories()
    manifest = load_manifest(settings.model_manifest_path)
    entries = list(manifest.models)
    if args.only:
        entries = [e for e in entries if e.id == args.only]
        if not entries:
            print(f"unknown approved model id: {args.only}", file=sys.stderr)
            return 2
    fetched = 0
    for entry in entries:
        for runtime, artifact in entry.runtimes.items():
            if runtime != "pytorch":
                continue
            if not artifact.url or not artifact.sha256:
                print(f"[skip] {entry.id}:{runtime} has no downloadable official artifact")
                continue
            destination = settings.model_dir_path / artifact.filename
            if download_with_checksum(artifact.url, destination, artifact.sha256):
                fetched += 1
            print(f"[license] {entry.id}: {entry.license.weights} - {entry.license.source}")
    print(json.dumps({"models_fetched": fetched, "model_dir": str(settings.model_dir_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
