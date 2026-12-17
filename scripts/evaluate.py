#!/usr/bin/env python3
"""Evaluate an approved detector on a labeled YOLO-format split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

import cv2  # noqa: E402
import yaml  # noqa: E402

from objectlens.benchmarks.evaluation import evaluate_detections, load_yolo_labels  # noqa: E402
from objectlens.core.config import get_settings  # noqa: E402
from objectlens.domain.session_config import SessionConfig  # noqa: E402
from objectlens.training.dataset import _label_path_for, _resolve_split, validate_dataset  # noqa: E402
from objectlens.vision.manifest import load_manifest  # noqa: E402
from objectlens.vision.registry import build_detector  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n", help="approved model id")
    parser.add_argument("--dataset", default=str(ROOT / "datasets" / "example" / "data.yaml"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--runtime", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    validation = validate_dataset(dataset_path)
    if not validation["ok"]:
        print(json.dumps(validation, indent=2), file=sys.stderr)
        return 2
    data = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    root = Path(str(data.get("path", ".")))
    if not root.is_absolute():
        root = (dataset_path.parent / root).resolve()
    split_value = data.get(args.split)
    if not split_value:
        print(f"split {args.split!r} not defined in data.yaml", file=sys.stderr)
        return 2
    images = _resolve_split(root, str(split_value))
    settings = get_settings()
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(args.model)
    detector = build_detector(settings, model_id=args.model, runtime=args.runtime, device=args.device)
    config = SessionConfig(confidence=args.confidence, iou=args.iou, input_size=entry.input_size)
    det_config = config.to_detector_config()
    predictions = []
    ground_truths = []
    try:
        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            h, w = image.shape[:2]
            preds = detector.detect(image, det_config)
            gts = load_yolo_labels(_label_path_for(image_path), w, h)
            predictions.append(preds)
            ground_truths.append(gts)
    finally:
        detector.close()
    metrics = evaluate_detections(
        predictions,
        ground_truths,
        class_names=entry.labels,
        image_size=(1, 1),
    )
    report = {
        "model": args.model,
        "runtime": detector.runtime,
        "device": detector.device,
        "dataset": str(dataset_path),
        "split": args.split,
        "confidence_threshold": args.confidence,
        "iou_threshold": args.iou,
        "dataset_validation": validation,
        "metrics": metrics,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
