"""Approved model/runtime resolution and capability probing."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from objectlens.core.config import Settings, get_settings
from objectlens.core.errors import CapabilityUnavailableError, ValidationAppError
from objectlens.vision.fake import FakeDetector
from objectlens.vision.interfaces import Detector
from objectlens.vision.landmarks import (
    MediaPipeEstimator,
)
from objectlens.vision.manifest import (
    LocalExportRegistry,
    ModelEntry,
    ModelManifest,
    load_manifest,
    resolve_model_file,
    sha256_file,
)
from objectlens.vision.onnx_detector import OnnxDetector
from objectlens.vision.torch_detector import TorchYoloDetector


def local_export_registry_path(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.root / "models" / "local-exports.json"


def load_local_exports(settings: Settings) -> LocalExportRegistry:
    path = local_export_registry_path(settings)
    if not path.exists():
        return LocalExportRegistry()
    try:
        return LocalExportRegistry.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return LocalExportRegistry()


def _mediapipe_available() -> bool:
    return importlib.util.find_spec("mediapipe") is not None


def landmark_assets(settings: Settings) -> dict[str, Any]:
    """Load approved landmark asset metadata from models/landmarks.json."""
    path = settings.root / "models" / "landmarks.json"
    if not path.exists():
        return {"assets": {}, "mediapipe_installed": _mediapipe_available()}
    import json

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"assets": {}, "mediapipe_installed": _mediapipe_available()}
    if not isinstance(data, dict):
        data = {}
    data["mediapipe_installed"] = _mediapipe_available()
    return data


def resolve_landmark_asset(settings: Settings, key: str) -> Path:
    meta = landmark_assets(settings)
    assets = meta.get("assets", {})
    entry = assets.get(key) if isinstance(assets, dict) else None
    if not isinstance(entry, dict):
        raise CapabilityUnavailableError(f"Landmark asset {key!r} is not registered; run `make landmarks`")
    filename = entry.get("filename")
    checksum = entry.get("sha256")
    if not isinstance(filename, str) or not isinstance(checksum, str):
        raise CapabilityUnavailableError(f"Landmark asset {key!r} has invalid metadata")
    path = (settings.model_dir_path / filename).resolve()
    if path.parent != settings.model_dir_path.resolve():
        raise CapabilityUnavailableError("landmark asset path escapes model directory")
    if not path.is_file():
        raise CapabilityUnavailableError(f"Landmark asset {filename!r} missing; run `make landmarks`")
    if sha256_file(path) != checksum:
        raise CapabilityUnavailableError(f"Checksum mismatch for landmark asset {filename!r}")
    return path


def build_detector(
    settings: Settings,
    *,
    model_id: str,
    runtime: str = "auto",
    device: str | None = None,
    allow_fake: bool | None = None,
) -> Detector:
    manifest: ModelManifest = load_manifest(settings.model_manifest_path)
    entry: ModelEntry = manifest.find(model_id)
    device_pref = device or settings.inference_device
    fake_allowed = settings.demo_mode or settings.app_env == "test" if allow_fake is None else allow_fake

    if entry.family == "fake":
        if not fake_allowed:
            raise ValidationAppError("The synthetic demo detector requires DEMO_MODE=true or APP_ENV=test")
        fake_detector = FakeDetector(model_id=entry.id, labels=tuple(entry.labels))
        fake_detector.load()
        fake_detector.warmup(entry.input_size)
        return fake_detector

    requested = runtime if runtime != "auto" else settings.inference_runtime
    onnx_pref = "coreml" if requested == "onnx-coreml" else "cpu"

    def make_pytorch() -> Detector:
        path, _ = resolve_model_file(
            entry,
            "pytorch",
            settings.model_dir_path,
            local_export_registry_path(settings),
        )
        return TorchYoloDetector(
            model_id=entry.id,
            checkpoint_path=path,
            labels=tuple(entry.labels),
            device_preference=device_pref,
            family=entry.family,
        )

    def make_onnx() -> Detector:
        path, _ = resolve_model_file(
            entry,
            "onnx",
            settings.model_dir_path,
            local_export_registry_path(settings),
        )
        nms_in_graph = bool(entry.runtimes["onnx"].nms_in_graph)
        if entry.export is not None:
            nms_in_graph = entry.export.nms_in_graph
        return OnnxDetector(
            model_id=entry.id,
            onnx_path=path,
            labels=tuple(entry.labels),
            provider_preference=onnx_pref,
            input_size=entry.input_size,
            nms_in_graph=nms_in_graph,
            has_objectness=False,
            family=entry.family,
        )

    if requested == "fake":
        if entry.family != "fake":
            raise ValidationAppError("The fake runtime is only available for the explicit demo-synthetic model")
        if not fake_allowed:
            raise ValidationAppError("fake runtime requires demo/test mode")
        fake_detector = FakeDetector(model_id=entry.id, labels=tuple(entry.labels))
        fake_detector.load()
        fake_detector.warmup(entry.input_size)
        return fake_detector
    if requested == "pytorch":
        pt_detector = make_pytorch()
        pt_detector.load()
        pt_detector.warmup(entry.input_size)
        return pt_detector
    if requested in {"onnx", "onnx-coreml"}:
        onnx_detector = make_onnx()
        onnx_detector.load()
        onnx_detector.warmup(entry.input_size)
        return onnx_detector
    if requested != "auto":
        raise ValidationAppError(f"Unsupported runtime {requested!r}")

    # auto: prefer PyTorch (verified MPS on Apple Silicon, else CPU); fall back to ONNX if
    # PyTorch artifact is missing and ONNX is available.
    pt_error: Exception | None = None
    try:
        detector = make_pytorch()
        detector.load()
        detector.warmup(entry.input_size)
        return detector
    except Exception as exc:
        pt_error = exc
    try:
        detector = make_onnx()
        detector.load()
        detector.warmup(entry.input_size)
        return detector
    except Exception as exc:
        raise CapabilityUnavailableError(
            f"Could not load model {model_id!r}. PyTorch: {pt_error}; ONNX: {exc}"
        ) from exc


def build_landmark_estimator(settings: Settings, mode: str) -> Any | None:
    if mode == "detect":
        return None
    if mode not in {"pose", "hands", "pose+hands"}:
        raise ValidationAppError(f"Unsupported vision mode {mode!r}")
    if settings.app_env == "test" or settings.demo_mode:
        # Demo/test modes still use real MediaPipe when installed and assets exist;
        # otherwise deterministic empty/fixture estimates keep the UI functional.
        pass
    pose_path = None
    hand_path = None
    if mode in {"pose", "pose+hands"}:
        pose_path = resolve_landmark_asset(settings, "pose_landmarker_lite")
    if mode in {"hands", "pose+hands"}:
        hand_path = resolve_landmark_asset(settings, "hand_landmarker")
    estimator = MediaPipeEstimator(
        mode=mode,  # type: ignore[arg-type]
        pose_model_path=pose_path,
        hand_model_path=hand_path,
    )
    estimator.load()
    return estimator


def probe_capabilities(settings: Settings) -> dict[str, Any]:
    manifest: ModelManifest | None
    manifest_error: str | None = None
    try:
        manifest = load_manifest(settings.model_manifest_path)
    except CapabilityUnavailableError as exc:
        manifest = None
        manifest_error = exc.message

    ort_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except Exception:
        ort_providers = []

    torch_info: dict[str, Any] = {"available": False, "mps": False, "version": None}
    try:
        import torch

        torch_info = {
            "available": True,
            "mps": bool(torch.backends.mps.is_available()),
            "version": torch.__version__,
        }
    except Exception:
        pass

    local_exports = load_local_exports(settings)
    models_payload: list[dict[str, Any]] = []
    if manifest is not None:
        for entry in [*manifest.models, *manifest.demo_models]:
            if entry.family == "fake" and not (settings.demo_mode or settings.app_env == "test"):
                continue
            runtime_status: dict[str, dict[str, Any]] = {}
            for runtime, artifact in entry.runtimes.items():
                path = settings.model_dir_path / artifact.filename if artifact.filename else None
                exists = bool(path and path.is_file())
                expected = artifact.sha256
                if not expected and runtime == "onnx":
                    rec = local_exports.exports.get(f"{entry.id}:{runtime}")
                    if rec:
                        expected = str(rec.get("sha256", ""))
                verified = False
                if exists and expected and path is not None:
                    try:
                        verified = sha256_file(path) == expected
                    except OSError:
                        verified = False
                runtime_status[runtime] = {
                    "filename": artifact.filename,
                    "exists": exists,
                    "verified": verified,
                    "url": artifact.url,
                    "generated_by": artifact.generated_by,
                    "device_support": (
                        ["cpu", "mps", "cuda"]
                        if runtime == "pytorch"
                        else (["cpu", "coreml"] if runtime == "onnx" else ["cpu"])
                    ),
                }
            models_payload.append(
                {
                    "id": entry.id,
                    "display_name": entry.display_name,
                    "family": entry.family,
                    "task": entry.task,
                    "status": entry.status,
                    "input_size": entry.input_size,
                    "labels": entry.labels,
                    "license": entry.license.model_dump(),
                    "runtimes": runtime_status,
                    "export": entry.export.model_dump() if entry.export else None,
                    "benchmark_status": entry.benchmark_status,
                }
            )

    landmark_meta = landmark_assets(settings)
    landmarks_available: dict[str, bool] = {}
    for key in ("pose_landmarker_lite", "hand_landmarker"):
        landmark_entry = (
            landmark_meta.get("assets", {}).get(key) if isinstance(landmark_meta.get("assets"), dict) else None
        )
        ok = False
        if isinstance(landmark_entry, dict):
            path = settings.model_dir_path / str(landmark_entry.get("filename", ""))
            ok = path.is_file()
        landmarks_available[key] = ok and _mediapipe_available()

    return {
        "models": models_payload,
        "manifest_error": manifest_error,
        "runtime": {
            "pytorch": torch_info,
            "onnxruntime_providers": ort_providers,
            "onnx_coreml_available": "CoreMLExecutionProvider" in ort_providers,
            "inference_runtime": settings.inference_runtime,
            "inference_device": settings.inference_device,
            "demo_mode": settings.demo_mode,
        },
        "landmarks": {
            "mediapipe_installed": _mediapipe_available(),
            "assets": landmarks_available,
            "modes": [
                m
                for m, ok in (
                    ("detect", True),
                    ("pose", landmarks_available.get("pose_landmarker_lite", False)),
                    ("hands", landmarks_available.get("hand_landmarker", False)),
                    (
                        "pose+hands",
                        landmarks_available.get("pose_landmarker_lite", False)
                        and landmarks_available.get("hand_landmarker", False),
                    ),
                )
                if ok
            ],
        },
        "limits": {
            "max_live_sessions": settings.max_live_sessions,
            "frame_queue_size": settings.frame_queue_size,
            "max_frame_bytes": settings.max_frame_bytes,
            "max_frame_width": settings.max_frame_width,
            "max_frame_height": settings.max_frame_height,
            "target_submit_fps": settings.target_submit_fps,
            "max_upload_bytes": settings.max_upload_bytes,
            "max_video_duration_seconds": settings.max_video_duration_seconds,
            "max_video_width": settings.max_video_width,
            "max_video_height": settings.max_video_height,
            "max_offline_jobs": settings.max_offline_jobs,
            "event_retention_days": settings.event_retention_days,
            "media_retention_hours": settings.media_retention_hours,
            "live_idle_timeout_seconds": settings.live_idle_timeout_seconds,
            "allowed_media_types": ["video/mp4", "video/quicktime", "video/webm"],
        },
    }
