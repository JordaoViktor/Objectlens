"""Measured benchmark suite runner for detector runtimes with parity checks."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import platform
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from objectlens.core.config import Settings
from objectlens.core.errors import AppError
from objectlens.domain.enums import BenchmarkStatus
from objectlens.domain.models import RawDetection
from objectlens.domain.session_config import SessionConfig
from objectlens.persistence.db import sync_session
from objectlens.persistence.models import BenchmarkRun
from objectlens.vision.manifest import load_manifest, resolve_model_file, sha256_file
from objectlens.vision.pipeline import VisionPipeline
from objectlens.vision.registry import build_detector, local_export_registry_path

logger = logging.getLogger(__name__)

DEFAULT_FIXTURE = "datasets/fixtures/bus.jpg"
DEFAULT_FIXTURE_PROVENANCE = (
    "Ultralytics sample image bus.jpg (https://ultralytics.com/images/bus.jpg), "
    "used under AGPL-3.0 with attribution to Ultralytics. Not private footage."
)


@dataclass(frozen=True)
class BenchmarkSpec:
    model_id: str = "yolo11n"
    runtimes: tuple[str, ...] = ("pytorch", "onnx")
    device: str = "auto"
    frames: int = 30
    warmup: int = 5
    input_size: int = 640
    confidence: float = 0.25
    iou: float = 0.5
    fixture: str = DEFAULT_FIXTURE
    compare_tolerance_iou: float = 0.75
    compare_tolerance_class: float = 0.9
    compare_tolerance_conf: float = 0.25


def _stats(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
            "throughput_fps": None,
        }
    ordered = sorted(values_ms)
    n = len(ordered)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return ordered[idx]

    mean = sum(ordered) / n
    return {
        "count": n,
        "mean_ms": round(mean, 3),
        "p50_ms": round(pct(0.50), 3),
        "p95_ms": round(pct(0.95), 3),
        "p99_ms": round(pct(0.99), 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "throughput_fps": round(1000.0 / mean, 2) if mean > 0 else None,
    }


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "os": platform.system(),
        "cpu_count": os.cpu_count(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    try:
        import torch

        env["torch_version"] = torch.__version__
        env["torch_mps_available"] = bool(torch.backends.mps.is_available())
        env["torch_mps_built"] = bool(torch.backends.mps.is_built())
    except Exception:
        pass
    try:
        import onnxruntime as ort

        env["onnxruntime_version"] = ort.__version__
        env["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception:
        pass
    with contextlib.suppress(Exception):
        env["opencv_version"] = cv2.__version__
    try:
        import ultralytics

        env["ultralytics_version"] = ultralytics.__version__
    except Exception:
        pass
    return env


def _fixture_manifest(settings: Settings, fixture: str, spec: BenchmarkSpec) -> tuple[Path, dict[str, Any]]:
    path = settings.resolve_path(fixture)
    if not path.is_file():
        raise AppError("fixture_missing", f"Benchmark fixture not found: {fixture}", status_code=422)
    image = cv2.imread(str(path))
    if image is None:
        raise AppError("fixture_invalid", f"Fixture could not be decoded: {fixture}", status_code=422)
    height, width = image.shape[:2]
    return path, {
        "path": fixture,
        "sha256": sha256_file(path),
        "width": width,
        "height": height,
        "frames": spec.frames,
        "warmup": spec.warmup,
        "sampling": "same decoded image repeated in memory; decode excluded from timed calls",
        "provenance": DEFAULT_FIXTURE_PROVENANCE,
        "license": "AGPL-3.0 (Ultralytics sample asset; see attribution in docs/models.md)",
    }


def _match_detections(reference: list[RawDetection], candidate: list[RawDetection]) -> dict[str, Any]:
    """Greedy class-aware IoU matching for runtime parity."""
    used: set[int] = set()
    ious: list[float] = []
    conf_diffs: list[float] = []
    matched_classes = 0
    for ref in reference:
        best_idx = -1
        best_iou = 0.0
        for idx, cand in enumerate(candidate):
            if idx in used or cand.class_id != ref.class_id:
                continue
            iou = ref.bbox.iou(cand.bbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= 0.3:
            used.add(best_idx)
            ious.append(best_iou)
            conf_diffs.append(abs(ref.confidence - candidate[best_idx].confidence))
            matched_classes += 1
    denom = max(len(reference), len(candidate), 1)
    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "matched_count": matched_classes,
        "class_agreement": round(matched_classes / denom, 4),
        "mean_iou": round(sum(ious) / len(ious), 4) if ious else None,
        "min_iou": round(min(ious), 4) if ious else None,
        "max_confidence_diff": round(max(conf_diffs), 4) if conf_diffs else None,
    }


def execute_benchmark(settings: Settings, spec: BenchmarkSpec) -> dict[str, Any]:
    fixture_path, fixture_manifest = _fixture_manifest(settings, spec.fixture, spec)
    image = cv2.imread(str(fixture_path))
    assert image is not None
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(spec.model_id)
    if entry.family == "fake":
        raise AppError("invalid_benchmark", "Fake detectors are not benchmarked", status_code=422)
    if spec.frames < 1 or spec.warmup < 0:
        raise AppError("invalid_benchmark", "frames must be >= 1 and warmup >= 0", status_code=422)

    runs: list[dict[str, Any]] = []
    reference_outputs: dict[str, list[RawDetection]] = {}
    config = SessionConfig(
        confidence=spec.confidence,
        iou=spec.iou,
        input_size=spec.input_size,
        target_fps=8.0,
    )
    for runtime in spec.runtimes:
        started = datetime.now(UTC)
        cold_start_start = time.perf_counter()
        detector = build_detector(settings, model_id=spec.model_id, runtime=runtime, device=spec.device)
        cold_start_ms = (time.perf_counter() - cold_start_start) * 1000.0
        det_config = config.to_detector_config()
        try:
            for _ in range(spec.warmup):
                detector.detect(image, det_config)
            import torch

            if detector.device == "mps":
                torch.mps.synchronize()
            detect_ms: list[float] = []
            outputs: list[RawDetection] = []
            for _ in range(spec.frames):
                t0 = time.perf_counter_ns()
                outputs = detector.detect(image, det_config)
                if detector.device == "mps":
                    torch.mps.synchronize()
                detect_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            reference_outputs[runtime] = outputs

            # Full pipeline measurement (tracker + zone engine, empty zones) for the same fixture.
            pipeline = VisionPipeline(detector=detector, config=config, zones=[], epoch=1)
            pipeline_ms: list[float] = []
            inference_vals: list[float] = []
            for i in range(max(1, min(spec.frames, 10))):
                t0 = time.perf_counter_ns()
                result = pipeline.process_frame(image, frame_id=i + 1, source_timestamp_ms=i * 125)
                pipeline_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                inference_vals.append(result.inference_ms)
            detections_last = len(outputs)
            labels_last = sorted({d.label for d in outputs})
            label_counts: dict[str, int] = {}
            for d in outputs:
                label_counts[d.label] = label_counts.get(d.label, 0) + 1

            weights_path, weights_sha = resolve_model_file(
                entry,
                "pytorch" if runtime == "pytorch" else "onnx",
                settings.model_dir_path,
                local_export_registry_path(settings),
            )
            run = {
                "runtime_requested": runtime,
                "runtime_actual": detector.runtime,
                "device_actual": detector.device,
                "provider": detector.capabilities().runtime,
                "model_id": spec.model_id,
                "weights_sha256": weights_sha,
                "weights_filename": weights_path.name,
                "cold_start_ms": round(cold_start_ms, 2),
                "detector_call": _stats(detect_ms),
                "pipeline_call": _stats(pipeline_ms),
                "pipeline_inference_ms_mean": round(sum(inference_vals) / len(inference_vals), 3),
                "outputs_last_frame": detections_last,
                "labels_last_frame": labels_last,
                "label_counts_last_frame": label_counts,
                "started_at": started.isoformat(),
                "completed_at": datetime.now(UTC).isoformat(),
                "fallback_reason": detector.capabilities().reason,
            }
            runs.append(run)
        finally:
            detector.close()

    parity: dict[str, Any] | None = None
    if len(reference_outputs) >= 2:
        names = list(reference_outputs.keys())
        base_name = names[0]
        comparisons: dict[str, Any] = {}
        all_passed = True
        for other in names[1:]:
            cmp = _match_detections(reference_outputs[base_name], reference_outputs[other])
            passed = True
            if cmp["matched_count"] > 0:
                passed = (
                    (cmp["mean_iou"] or 0.0) >= spec.compare_tolerance_iou
                    and cmp["class_agreement"] >= spec.compare_tolerance_class
                    and (cmp["max_confidence_diff"] or 0.0) <= spec.compare_tolerance_conf
                )
            else:
                passed = cmp["reference_count"] == 0 and cmp["candidate_count"] == 0
            cmp["tolerance"] = {
                "mean_iou_min": spec.compare_tolerance_iou,
                "class_agreement_min": spec.compare_tolerance_class,
                "max_confidence_diff_max": spec.compare_tolerance_conf,
            }
            cmp["passed"] = passed
            all_passed = all_passed and passed
            comparisons[f"{base_name}_vs_{other}"] = cmp
        parity = {
            "method": "class-aware greedy IoU>=0.3 matching on fixed fixture frame",
            "comparisons": comparisons,
            "passed": all_passed,
        }

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "model": {
            "id": spec.model_id,
            "family": entry.family,
            "task": entry.task,
            "license": entry.license.model_dump(),
            "labels": len(entry.labels),
        },
        "fixture": fixture_manifest,
        "config": {
            "frames": spec.frames,
            "warmup": spec.warmup,
            "input_size": spec.input_size,
            "confidence": spec.confidence,
            "iou": spec.iou,
            "device_preference": spec.device,
            "runtimes": list(spec.runtimes),
        },
        "environment": _environment(),
        "runs": runs,
        "parity": parity,
        "limitations": [
            "Latency is measured on one decoded fixture repeated in memory; decode is excluded.",
            "Detector call includes adapter preprocessing, inference and postprocessing/NMS.",
            "Parity compares outputs on one fixture frame, not dataset accuracy or mAP.",
            "Timing on Apple Silicon PyTorch MPS uses torch.mps.synchronize() around timed calls.",
        ],
    }
    return report


def submit_benchmark_sync(settings: Settings, report: dict[str, Any], report_path: Path) -> None:
    if not report_path.parent.exists():
        report_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.chmod(report_path, 0o600)


def run_benchmark_job(settings: Settings, benchmark_id: uuid.UUID) -> None:
    with sync_session(settings) as db:
        row = db.get(BenchmarkRun, benchmark_id)
        if row is None:
            return
        if row.status in {BenchmarkStatus.SUCCEEDED.value, BenchmarkStatus.FAILED.value}:
            return
        row.status = BenchmarkStatus.RUNNING.value
        row.started_at = row.started_at or datetime.now(UTC)
        config = dict(row.config)
        model_id = row.model_id
        device = row.device
    spec = BenchmarkSpec(
        model_id=model_id,
        runtimes=tuple(config.get("runtimes", ["pytorch", "onnx"])),
        device=device,
        frames=int(config.get("frames", 30)),
        warmup=int(config.get("warmup", 5)),
        input_size=int(config.get("input_size", 640)),
        confidence=float(config.get("confidence", 0.25)),
        iou=float(config.get("iou", 0.5)),
        fixture=str(config.get("fixture", DEFAULT_FIXTURE)),
    )
    report = execute_benchmark(settings, spec)
    report_file = settings.artifact_dir_path / "benchmarks" / f"{benchmark_id.hex}.json"
    submit_benchmark_sync(settings, report, report_file)
    with sync_session(settings) as db:
        row = db.get(BenchmarkRun, benchmark_id)
        if row is None:
            return
        if row.status != BenchmarkStatus.RUNNING.value:
            return
        row.status = BenchmarkStatus.SUCCEEDED.value
        row.metrics = report
        row.environment = report.get("environment", {})
        row.fixture_hash = report.get("fixture", {}).get("sha256", row.fixture_hash)
        row.report_path = str(report_file)
        row.finished_at = datetime.now(UTC)


def fail_benchmark_job(settings: Settings, benchmark_id: uuid.UUID, message: str) -> None:
    with sync_session(settings) as db:
        row = db.get(BenchmarkRun, benchmark_id)
        if row is None or row.status in {BenchmarkStatus.SUCCEEDED.value, BenchmarkStatus.FAILED.value}:
            return
        row.status = BenchmarkStatus.FAILED.value
        row.error_message = message[:2000]
        row.finished_at = datetime.now(UTC)
