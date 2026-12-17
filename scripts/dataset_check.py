#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from objectlens.training.dataset import validate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a YOLO-format dataset")
    parser.add_argument("dataset", help="path to data.yaml")
    args = parser.parse_args()
    result = validate_dataset(Path(args.dataset))
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
