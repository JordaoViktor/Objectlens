#!/usr/bin/env python3
"""Check local prerequisites and create a safe local .env without overwriting user changes."""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def version_of(command: list[str]) -> str:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return (completed.stdout or completed.stderr).strip().splitlines()[0] if (completed.stdout or completed.stderr) else ""
    except Exception as exc:  # noqa: BLE001
        return f"unavailable ({exc})"


def main() -> int:
    checks = [
        ("python3.12", ["python3.12", "--version"], True),
        ("uv", ["uv", "--version"], True),
        ("node", ["node", "--version"], True),
        ("pnpm", ["pnpm", "--version"], True),
        ("docker", ["docker", "--version"], True),
        ("docker compose", ["docker", "compose", "version"], False),
        ("ffmpeg", ["ffmpeg", "-version"], True),
        ("ffprobe", ["ffprobe", "-version"], True),
    ]
    missing: list[str] = []
    print("ObjectLens prerequisite check")
    for name, command, required in checks:
        path = shutil.which(command[0])
        status = "ok" if path else "missing"
        print(f"  {name:15s} {status:8s} {version_of(command) if path else ''}")
        if required and not path:
            missing.append(name)
    env_path = ROOT / ".env"
    if not env_path.exists():
        template = (ROOT / ".env.example").read_text(encoding="utf-8")
        secret = secrets.token_urlsafe(48)
        db_password = secrets.token_urlsafe(24)
        content = template.replace("SESSION_SECRET=GENERATE_LOCALLY", f"SESSION_SECRET={secret}")
        content = content.replace("CHANGE_ME_LOCAL_DB_PASSWORD", db_password)
        content = content.replace("CHANGE_ME_LOCAL_GRAFANA_PASSWORD", secrets.token_urlsafe(18))
        env_path.write_text(content, encoding="utf-8")
        os.chmod(env_path, 0o600)
        print("Created .env with generated local secrets (mode 0600).")
    else:
        print(".env already exists; leaving it untouched.")
    if missing:
        print(f"Missing required prerequisites: {', '.join(missing)}", file=sys.stderr)
        print("Install them and re-run `make bootstrap`.", file=sys.stderr)
        return 1
    print("Next steps: make up && make migrate && make models && make seed")
    print("For no-camera demo: make demo (after up/migrate/seed; no weights required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
