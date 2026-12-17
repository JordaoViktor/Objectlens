#!/usr/bin/env python3
"""Export an approved PyTorch checkpoint to ONNX, verify parity and record its checksum."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from objectlens.benchmarks.runner import _match_detections  # noqa: E402
from objectlens.core.config import get_settings  # noqa: E402
from objectlens.core.errors import CapabilityUnavailableError  # noqa: E402
from objectlens.domain.session_config import SessionConfig  # noqa: E402
from objectlens.vision.manifest import (  # noqa: E402
    LocalExportRegistry,
    load_manifest,
    resolve_model_file,
    sha256_file,
)
from objectlens.vision.onnx_detector import OnnxDetector  # noqa: E402
from objectlens.vision.registry import local_export_registry_path  # noqa: E402
from objectlens.vision.torch_detector import TorchYoloDetector  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n", help="approved model id in models/manifest.json")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--fixture", default="datasets/fixtures/bus.jpg")
    args = parser.parse_args()
    settings = get_settings()
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(args.model)
    if entry.family == "fake":
        print("cannot export fake model", file=sys.stderr)
        return 2
    if args.opset != (entry.export.opset if entry.export else 17):
        print(
            f"warning: exporting opset {args.opset} while manifest pins {entry.export.opset if entry.export else 17}",
            file=sys.stderr,
        )
    pt_path, pt_sha = resolve_model_file(
        entry, "pytorch", settings.model_dir_path, local_export_registry_path(settings)
    )
    try:
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        print(f"ultralytics unavailable: {exc}", file=sys.stderr)
        return 2
    model = YOLO(str(pt_path), task="detect")
    export_started = time.perf_counter()
    exported = model.export(
        format="onnx",
        opset=args.opset,
        imgsz=entry.input_size,
        dynamic=False,
        simplify=False,
        nms=False,
        half=False,
        device="cpu",
    )
    export_ms = (time.perf_counter() - export_started) * 1000.0
    exported_path = Path(str(exported))
    target = settings.model_dir_path / f"{Path(pt_path).stem}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if exported_path.resolve() != target.resolve():
        shutil.copy2(exported_path, target)
    os.chmod(target, 0o600)

    # Validate ONNX graph if onnx package is installed.
    try:
        import onnx

        onnx_model = onnx.load(str(target))
        onnx.checker.check_model(onnx_model)
    except ImportError:
        print("warning: onnx package not installed; skipping graph checker", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"ONNX graph validation failed: {exc}", file=sys.stderr)
        return 1

    fixture_path = settings.resolve_path(args.fixture)
    image = cv2.imread(str(fixture_path))
    if image is None:
        print(f"fixture not readable: {fixture_path}", file=sys.stderr)
        return 1
    config = SessionConfig(confidence=0.25, iou=0.5, input_size=entry.input_size, target_fps=8.0)
    det_config = config.to_detector_config()
    pt_detector = TorchYoloDetector(
        model_id=entry.id,
        checkpoint_path=pt_path,
        labels=tuple(entry.labels),
        device_preference="cpu",
        family=entry.family,
    )
    pt_detector.load()
    pt_detector.warmup(entry.input_size)
    pt_outputs = pt_detector.detect(image, det_config)
    pt_detector.close()
    onnx_detector = OnnxDetector(
        model_id=entry.id,
        onnx_path=target,
        labels=tuple(entry.labels),
        provider_preference="cpu",
        input_size=entry.input_size,
        nms_in_graph=False,
        has_objectness=False,
        family=entry.family,
    )
    onnx_detector.load()
    onnx_detector.warmup(entry.input_size)
    onnx_outputs = onnx_detector.detect(image, det_config)
    onnx_detector.close()
    parity = _match_detections(pt_outputs, onnx_outputs)
    passed = (
        (parity["matched_count"] > 0 and (parity["mean_iou"] or 0.0) >= 0.75 and parity["class_agreement"] >= 0.9)
        or (len(pt_outputs) == 0 and len(onnx_outputs) == 0)
    )
    onnx_sha = sha256_file(target)
    registry_path = local_export_registry_path(settings)
    registry = LocalExportRegistry()
    if registry_path.exists():
        try:
            registry = LocalExportRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            registry = LocalExportRegistry()
    registry.exports[f"{entry.id}:onnx"] = {
        "sha256": onnx_sha,
        "filename": target.name,
        "source_sha256": pt_sha,
        "opset": args.opset,
        "imgsz": entry.input_size,
        "dynamic": False,
        "simplify": False,
        "nms_in_graph": False,
        "precision": "fp32",
        "generated_at": datetime.now(UTC).isoformat(),
        "export_ms": round(export_ms, 2),
        "fixture": args.fixture,
        "parity": parity,
        "parity_passed": passed,
    }
    registry_path.write_text(registry.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.chmod(registry_path, 0o600)
    print(
        json.dumps(
            {
                "model": entry.id,
                "onnx_path": str(target),
                "sha256": onnx_sha,
                "export_ms": round(export_ms, 2),
                "parity": parity,
                "parity_passed": passed,
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
