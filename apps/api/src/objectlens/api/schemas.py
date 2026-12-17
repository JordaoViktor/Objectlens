"""Pydantic request/response contracts with strict validation."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from objectlens.domain.session_config import SessionConfig


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)


class UserOut(BaseModel):
    id: str
    email: str
    display_name: str | None = None


class LoginResponse(BaseModel):
    user: UserOut
    csrf_token: str
    expires_at: datetime


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, max_length=120)
    source_type: Literal["live", "demo", "video"] = "live"
    transport: Literal["ws", "webrtc"] = "ws"
    mode: Literal["detect", "pose", "hands", "pose+hands"] = "detect"
    model_id: str | None = Field(default=None, max_length=64)
    runtime: str | None = Field(default=None, max_length=32)
    device: str | None = Field(default=None, max_length=16)
    config: SessionConfig | None = None


class SessionOut(BaseModel):
    id: str
    name: str
    source_type: str
    transport: str
    mode: str
    status: str
    model_id: str
    runtime: str | None
    device: str | None
    config_revision: int
    track_epoch: int
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    last_error: str | None
    config: SessionConfig | None = None
    live: dict[str, Any] | None = None


class SessionListOut(BaseModel):
    items: list[SessionOut]
    total: int
    limit: int
    offset: int


class ConfigPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1)
    config: SessionConfig


class ConfigResponse(BaseModel):
    session_id: str
    revision: int
    track_epoch: int
    config: SessionConfig


class ZoneCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["zone", "tripwire"]
    name: str = Field(default="Zone", min_length=1, max_length=120)
    points: list[list[float]] = Field(min_length=2, max_length=32)
    direction: Literal["both", "neg_to_pos", "pos_to_neg"] = "both"
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ZonePatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    points: list[list[float]] | None = Field(default=None, min_length=2, max_length=32)
    direction: Literal["both", "neg_to_pos", "pos_to_neg"] | None = None
    active: bool | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class JobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(default="yolo11n", max_length=64)
    runtime: str | None = Field(default=None, max_length=32)
    device: str | None = Field(default=None, max_length=16)
    mode: Literal["detect", "pose", "hands", "pose+hands"] = "detect"
    config: SessionConfig | None = None
    zones: list[ZoneCreateRequest] = Field(default_factory=list, max_length=32)
    annotated_export: bool = False


class BenchmarkCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(default="yolo11n", max_length=64)
    runtimes: list[Literal["pytorch", "onnx", "onnx-coreml"]] = Field(
        default=["pytorch", "onnx"], min_length=1, max_length=4
    )
    device: Literal["auto", "mps", "cpu"] = "auto"
    frames: int = Field(default=30, ge=1, le=1000)
    warmup: int = Field(default=5, ge=0, le=100)
    input_size: int = Field(default=640, ge=128, le=1920)
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    fixture: str = Field(default="datasets/fixtures/bus.jpg", max_length=200)

    @field_validator("fixture")
    @classmethod
    def _safe_fixture(cls, value: str) -> str:
        if value.startswith("/") or ".." in value.split("/"):
            raise ValueError("fixture must be a relative path without traversal")
        return value

    @field_validator("runtimes")
    @classmethod
    def _unique_runtimes(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class BenchmarkOut(BaseModel):
    id: str
    status: str
    model_id: str
    runtime: str
    device: str
    config: dict[str, Any]
    fixture_hash: str
    environment: dict[str, Any]
    metrics: dict[str, Any]
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
