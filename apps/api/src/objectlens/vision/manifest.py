"""Approved model manifest loading, checksum verification and trust boundaries."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from objectlens.core.errors import CapabilityUnavailableError, ValidationAppError


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LicenseInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    weights: str
    source: str
    notes: str | None = None


class RuntimeArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    url: str = ""
    sha256: str = ""
    size_bytes: int | None = None
    generated_by: str | None = None
    opset: int | None = None
    dynamic: bool | None = None
    nms_in_graph: bool | None = None
    notes: str | None = None
    device_support: list[str] = Field(default_factory=list)

    @field_validator("filename")
    @classmethod
    def _safe_filename(cls, value: str) -> str:
        if value == "":
            return value
        if os.path.basename(value) != value or value in {".", ".."}:
            raise ValueError("model filename must be a plain filename")
        if ".." in value or "/" in value or "\\" in value:
            raise ValueError("unsafe model filename")
        return value

    @field_validator("sha256")
    @classmethod
    def _hex_sha(cls, value: str) -> str:
        if value and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("sha256 must be 64 lowercase hex characters")
        return value


class ExportSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: str
    opset: int
    imgsz: int
    dynamic: bool
    simplify: bool
    nms_in_graph: bool
    precision: str = "fp32"


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    family: str
    task: str
    status: Literal["approved", "demo-only", "experimental"]
    input_size: int
    labels: list[str]
    license: LicenseInfo
    runtimes: dict[str, RuntimeArtifact]
    export: ExportSettings | None = None
    benchmark_status: str = "not measured"

    @field_validator("id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        if not value or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in value):
            raise ValueError("model id must be lowercase alphanumeric, dash or underscore")
        return value

    def runtime_available(self, runtime: str) -> bool:
        return runtime in self.runtimes


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    updated_at: str
    license_profile: str
    models: list[ModelEntry]
    demo_models: list[ModelEntry] = Field(default_factory=list)

    def find(self, model_id: str) -> ModelEntry:
        for entry in [*self.models, *self.demo_models]:
            if entry.id == model_id:
                return entry
        raise ValidationAppError(f"Model {model_id!r} is not in the approved manifest", code="model_not_allowed")


class LocalExportRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exports: dict[str, dict[str, Any]] = Field(default_factory=dict)


def load_manifest(path: Path) -> ModelManifest:
    if not path.exists():
        raise CapabilityUnavailableError(f"Model manifest not found at {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return ModelManifest.model_validate(data)
    except Exception as exc:
        raise CapabilityUnavailableError(f"Invalid model manifest: {exc}") from exc


def resolve_model_file(
    entry: ModelEntry,
    runtime: str,
    model_dir: Path,
    local_export_registry: Path | None = None,
    *,
    verify_checksum: bool = True,
) -> tuple[Path, str]:
    """Resolve and verify an approved model artifact inside model_dir.

    Returns (path, verified_sha256). Raises CapabilityUnavailableError when missing
    or when the checksum does not match the manifest/local export record.
    """
    artifact = entry.runtimes.get(runtime)
    if artifact is None:
        raise CapabilityUnavailableError(f"Model {entry.id!r} does not support runtime {runtime!r}")
    if not artifact.filename:
        raise CapabilityUnavailableError(f"Model {entry.id!r} runtime {runtime!r} has no artifact")
    base = model_dir.resolve()
    path = (base / artifact.filename).resolve()
    if base != path.parent:
        raise CapabilityUnavailableError("model path escapes model directory")
    if not path.is_file():
        raise CapabilityUnavailableError(
            f"Model artifact {artifact.filename!r} is missing. Run `make models` for approved weights"
            + (" or `make export-onnx` for ONNX." if runtime == "onnx" else ".")
        )
    expected = artifact.sha256
    if not expected and local_export_registry is not None and local_export_registry.exists():
        try:
            registry = LocalExportRegistry.model_validate_json(local_export_registry.read_text(encoding="utf-8"))
            record = registry.exports.get(f"{entry.id}:{runtime}")
            if record and isinstance(record.get("sha256"), str):
                expected = record["sha256"]
        except Exception:
            expected = ""
    if verify_checksum:
        if not expected:
            raise CapabilityUnavailableError(
                f"No approved checksum recorded for {entry.id}:{runtime}. Refusing to load unverified weights."
            )
        actual = sha256_file(path)
        if actual != expected:
            raise CapabilityUnavailableError(
                f"Checksum mismatch for {artifact.filename}: expected {expected}, got {actual}"
            )
        return path, actual
    return path, expected


def safe_model_filename(name: str) -> str:
    if os.path.basename(name) != name or name in {"", ".", ".."}:
        raise ValidationAppError("invalid model filename")
    return name
