from __future__ import annotations

from pathlib import Path

import pytest

from objectlens.core.config import Settings
from objectlens.core.errors import CapabilityUnavailableError, ValidationAppError
from objectlens.vision.manifest import (
    load_manifest,
    resolve_model_file,
    sha256_file,
)
from objectlens.vision.registry import build_detector, probe_capabilities

pytestmark = pytest.mark.vision

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = ROOT / "models" / "manifest.json"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "app_env": "test",
        "session_secret": "vision_secret_abcdefghijklmnopqrstuvwxyz",
        "model_manifest": str(MANIFEST),
        "model_dir": str(tmp_path / "models"),
        "media_dir": str(tmp_path / "media"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "demo_mode": True,
    }
    values.update(overrides)
    return Settings(**values)


def test_manifest_structure_and_license_fields() -> None:
    manifest = load_manifest(MANIFEST)
    assert manifest.schema_version == 1
    assert "AGPL-3.0" in manifest.license_profile
    entry = manifest.find("yolo11n")
    assert entry.family == "ultralytics-yolo"
    assert entry.license.weights.startswith("AGPL-3.0")
    assert len(entry.labels) == 80
    assert entry.labels[0] == "person"
    assert entry.runtimes["pytorch"].sha256 == "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    assert entry.input_size == 640
    assert entry.export is not None and entry.export.opset == 17
    demo = manifest.find("demo-synthetic")
    assert demo.family == "fake" and demo.status == "demo-only"
    with pytest.raises(ValidationAppError):
        manifest.find("arbitrary-user-model")


def test_model_file_resolution_enforces_directory_and_checksum(tmp_path: Path) -> None:
    manifest = load_manifest(MANIFEST)
    entry = manifest.find("yolo11n")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    # Missing artifact gives a clear capability error.
    with pytest.raises(CapabilityUnavailableError) as exc:
        resolve_model_file(entry, "pytorch", model_dir)
    assert "missing" in exc.value.message.lower()
    # Wrong checksum is refused.
    (model_dir / "yolo11n.pt").write_bytes(b"fake weights")
    with pytest.raises(CapabilityUnavailableError) as exc:
        resolve_model_file(entry, "pytorch", model_dir)
    assert "checksum mismatch" in exc.value.message.lower()
    # ONNX without local export record refuses to load (no trusted checksum).
    (model_dir / "yolo11n.onnx").write_bytes(b"fake onnx")
    with pytest.raises(CapabilityUnavailableError):
        resolve_model_file(entry, "onnx", model_dir, tmp_path / "local-exports.json")
    # Recorded local export checksum allows loading only when matching.
    import json

    registry = tmp_path / "local-exports.json"
    digest = sha256_file(model_dir / "yolo11n.onnx")
    registry.write_text(
        json.dumps({"exports": {"yolo11n:onnx": {"sha256": digest}}}),
        encoding="utf-8",
    )
    path, verified = resolve_model_file(entry, "onnx", model_dir, registry)
    assert path == (model_dir / "yolo11n.onnx").resolve()
    assert verified == digest
    # Traversal filenames are rejected by manifest schema validation.
    bad = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad["models"][0]["runtimes"]["pytorch"]["filename"] = "../evil.pt"
    bad_path = tmp_path / "bad-manifest.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(CapabilityUnavailableError):
        load_manifest(bad_path)


def test_fake_detector_requires_demo_or_test_mode(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, demo_mode=True)
    detector = build_detector(settings, model_id="demo-synthetic", runtime="fake")
    try:
        assert detector.capabilities().runtime == "fake"
        assert detector.model_id == "demo-synthetic"
    finally:
        detector.close()
    blocked = make_settings(tmp_path, demo_mode=False, app_env="development")
    with pytest.raises(ValidationAppError):
        build_detector(blocked, model_id="demo-synthetic", runtime="fake", allow_fake=False)
    # yolo11n missing in temp dir produces a capability error, not a crash.
    with pytest.raises(CapabilityUnavailableError):
        build_detector(settings, model_id="yolo11n", runtime="pytorch", device="cpu")
    # The fake runtime is restricted to the explicit demo model.
    with pytest.raises(ValidationAppError):
        build_detector(settings, model_id="yolo11n", runtime="fake")


def test_capabilities_report_unavailable_providers_honestly(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, demo_mode=True)
    caps = probe_capabilities(settings)
    assert caps["runtime"]["pytorch"]["available"] is True
    assert "CPUExecutionProvider" in caps["runtime"]["onnxruntime_providers"]
    # Models list includes runtime existence/verified flags.
    by_id = {m["id"]: m for m in caps["models"]}
    assert "yolo11n" in by_id
    assert by_id["yolo11n"]["runtimes"]["pytorch"]["exists"] is False
    assert by_id["yolo11n"]["runtimes"]["pytorch"]["verified"] is False
    assert caps["landmarks"]["modes"]
    assert caps["limits"]["max_live_sessions"] == settings.max_live_sessions
