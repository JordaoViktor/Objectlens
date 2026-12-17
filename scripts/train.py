#!/usr/bin/env python3
"""CLI-only custom training experiment using an approved starting checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from objectlens.core.config import get_settings  # noqa: E402
from objectlens.training.dataset import validate_dataset  # noqa: E402
from objectlens.vision.manifest import load_manifest, resolve_model_file  # noqa: E402
from objectlens.vision.registry import local_export_registry_path  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "datasets" / "example" / "data.yaml"))
    parser.add_argument("--model", default="yolo11n")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=160)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="experiment")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    settings = get_settings()
    dataset_path = Path(args.dataset).resolve()
    validation = validate_dataset(dataset_path)
    if not validation["ok"]:
        print(json.dumps(validation, indent=2), file=sys.stderr)
        return 2
    if validation["splits"].get("test", 0) == 0:
        print("warning: dataset has no test split", file=sys.stderr)
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(args.model)
    if entry.family == "fake":
        print("cannot train from fake model", file=sys.stderr)
        return 2
    pt_path, pt_sha = resolve_model_file(
        entry, "pytorch", settings.model_dir_path, local_export_registry_path(settings)
    )
    device = args.device
    if device == "auto":
        try:
            import torch

            device = "mps" if torch.backends.mps.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            device = "cpu"
    from ultralytics import YOLO

    run_dir = settings.root / "runs" / "train" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Ultralytics resolves a relative `path` in data.yaml against cwd/its datasets dir;
    # write a resolved copy with an absolute root so CLI invocation from any cwd is deterministic.
    raw_data = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    dataset_root = Path(str(raw_data.get("path", ".")))
    if not dataset_root.is_absolute():
        dataset_root = (dataset_path.parent / dataset_root).resolve()
    raw_data["path"] = str(dataset_root)
    resolved_yaml = run_dir / "data.resolved.yaml"
    resolved_yaml.write_text(yaml.safe_dump(raw_data, sort_keys=False), encoding="utf-8")
    experiment_manifest = {
        "schema_version": 1,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "dataset_resolved": str(resolved_yaml),
        "dataset_validation": validation,
        "base_model": {"id": args.model, "sha256": pt_sha, "weights_path": str(pt_path)},
        "config": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": device,
            "seed": args.seed,
            "workers": args.workers,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "checkpoint": None,
    }
    manifest_path = run_dir / "experiment.json"
    manifest_path.write_text(json.dumps(experiment_manifest, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    try:
        model = YOLO(str(pt_path), task="detect")
        results = model.train(
            data=str(resolved_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            seed=args.seed,
            deterministic=True,
            workers=args.workers,
            project=str(settings.root / "runs" / "train"),
            name=args.name,
            exist_ok=True,
            plots=False,
            val=True,
            verbose=True,
        )
        save_dir = Path(model.trainer.save_dir) if model.trainer is not None else run_dir
        best = save_dir / "weights" / "best.pt"
        last = save_dir / "weights" / "last.pt"
        checkpoint = best if best.is_file() else last if last.is_file() else None
        experiment_manifest["status"] = "completed"
        experiment_manifest["completed_at"] = datetime.now(UTC).isoformat()
        experiment_manifest["wall_seconds"] = round(time.perf_counter() - started, 2)
        if checkpoint is not None:
            experiment_manifest["checkpoint"] = {
                "path": str(checkpoint),
                "sha256": sha256(checkpoint),
            }
        if results is not None and hasattr(results, "results_dict"):
            experiment_manifest["result_metrics"] = {
                k: float(v) for k, v in results.results_dict.items() if isinstance(v, (int, float))
            }
    except KeyboardInterrupt:
        experiment_manifest["status"] = "interrupted"
        experiment_manifest["completed_at"] = datetime.now(UTC).isoformat()
        manifest_path.write_text(json.dumps(experiment_manifest, indent=2) + "\n", encoding="utf-8")
        print("training interrupted; partial experiment manifest saved", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        experiment_manifest["status"] = "failed"
        experiment_manifest["error"] = str(exc)
        experiment_manifest["completed_at"] = datetime.now(UTC).isoformat()
        manifest_path.write_text(json.dumps(experiment_manifest, indent=2) + "\n", encoding="utf-8")
        print(f"training failed: {exc}", file=sys.stderr)
        return 1
    manifest_path.write_text(json.dumps(experiment_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(experiment_manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
