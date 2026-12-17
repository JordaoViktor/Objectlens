"""Opt-in real checkpoint smoke and ONNX parity tests.

These require checksum-verified local artifacts (`make models`, `make export-onnx`).
They are marked slow/real_model and skipped automatically when artifacts are absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from objectlens.core.config import get_settings
from objectlens.domain.session_config import SessionConfig
from objectlens.vision.manifest import load_manifest, resolve_model_file, sha256_file
from objectlens.vision.registry import build_detector, local_export_registry_path

pytestmark = [pytest.mark.vision, pytest.mark.real_model, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "datasets" / "fixtures" / "bus.jpg"


def _weights_available() -> bool:
    settings = get_settings()
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find("yolo11n")
    try:
        resolve_model_file(entry, "pytorch", settings.model_dir_path, local_export_registry_path(settings))
        return True
    except Exception:
        return False


def _onnx_available() -> bool:
    settings = get_settings()
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find("yolo11n")
    try:
        resolve_model_file(entry, "onnx", settings.model_dir_path, local_export_registry_path(settings))
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _weights_available(), reason="approved yolo11n.pt not downloaded")
def test_real_pytorch_detector_smoke() -> None:
    settings = get_settings()
    image = cv2.imread(str(FIXTURE))
    assert image is not None
    detector = build_detector(settings, model_id="yolo11n", runtime="auto", device="auto")
    try:
        caps = detector.capabilities()
        assert caps.model_id == "yolo11n"
        if caps.device == "mps":
            assert caps.runtime == "pytorch-mps"
        results = detector.detect(image, SessionConfig(confidence=0.25).to_detector_config())
        labels = {d.label for d in results}
        assert len(results) >= 3
        assert "bus" in labels and "person" in labels
        for det in results:
            assert 0 <= det.confidence <= 1
            assert 0.0 <= det.bbox.x_min < det.bbox.x_max <= 1.0
            assert 0.0 <= det.bbox.y_min < det.bbox.y_max <= 1.0
    finally:
        detector.close()


@pytest.mark.skipif(
    not (_weights_available() and _onnx_available()),
    reason="approved PyTorch and ONNX artifacts not present",
)
def test_onnx_parity_with_pytorch_and_registry_checksum() -> None:
    from objectlens.benchmarks.runner import _match_detections

    settings = get_settings()
    image = cv2.imread(str(FIXTURE))
    assert image is not None
    config = SessionConfig(confidence=0.25, iou=0.5).to_detector_config()
    pt = build_detector(settings, model_id="yolo11n", runtime="pytorch", device="cpu")
    onnx = build_detector(settings, model_id="yolo11n", runtime="onnx", device="cpu")
    try:
        pt_out = pt.detect(image, config)
        onnx_out = onnx.detect(image, config)
    finally:
        pt.close()
        onnx.close()
    parity = _match_detections(pt_out, onnx_out)
    assert parity["matched_count"] >= 3
    assert parity["class_agreement"] >= 0.9
    assert parity["mean_iou"] >= 0.75
    assert (parity["max_confidence_diff"] or 0.0) <= 0.25
    registry = json.loads(local_export_registry_path(settings).read_text(encoding="utf-8"))
    record = registry["exports"]["yolo11n:onnx"]
    assert record["parity_passed"] is True
    assert sha256_file(settings.model_dir_path / "yolo11n.onnx") == record["sha256"]


@pytest.mark.skipif(not _weights_available(), reason="approved yolo11n.pt not downloaded")
def test_real_benchmark_report_has_required_manifest_fields() -> None:
    from objectlens.benchmarks.runner import BenchmarkSpec, execute_benchmark

    settings = get_settings()
    report = execute_benchmark(
        settings,
        BenchmarkSpec(model_id="yolo11n", runtimes=("pytorch",), frames=3, warmup=1),
    )
    assert report["fixture"]["sha256"]
    assert report["fixture"]["provenance"]
    assert report["model"]["license"]["weights"].startswith("AGPL-3.0")
    assert report["environment"]["python"]
    run = report["runs"][0]
    assert run["detector_call"]["count"] == 3
    assert run["detector_call"]["mean_ms"] > 0
    assert run["outputs_last_frame"] >= 1
    assert run["weights_sha256"]
