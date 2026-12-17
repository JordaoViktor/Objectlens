"""Validated, versioned session configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from objectlens.domain.enums import VisionMode
from objectlens.vision.interfaces import DetectorConfig
from objectlens.vision.tracker import TrackerConfig


class TrackerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    high_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    low_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    new_track_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    match_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    track_buffer: int = Field(default=30, ge=1, le=300)

    @field_validator("low_threshold")
    @classmethod
    def _validate_pair(cls, value: float, info: object) -> float:
        data = getattr(info, "data", {})
        high = data.get("high_threshold", 0.5)
        if value > high:
            raise ValueError("low_threshold must be <= high_threshold")
        return value


class ZoneSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anchor: Literal["bottom_center", "center"] = "bottom_center"
    hysteresis_frames: int = Field(default=2, ge=1, le=30)
    cooldown_ms: int = Field(default=1000, ge=0, le=60000)
    min_track_age: int = Field(default=1, ge=0, le=300)
    emit_initial_entry: bool = False
    dwell_event_threshold_ms: int = Field(default=1000, ge=0, le=3_600_000)
    track_timeout_ms: int = Field(default=2000, ge=100, le=600000)


class SessionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    classes: list[int] | None = None
    max_detections: int = Field(default=100, ge=1, le=300)
    input_size: int = Field(default=640, ge=128, le=1920)
    mode: VisionMode = VisionMode.DETECT
    tracker: TrackerSettings = Field(default_factory=TrackerSettings)
    zones: ZoneSettings = Field(default_factory=ZoneSettings)
    mirror: bool = False
    orientation: int = 0
    target_fps: float = Field(default=8.0, gt=0.0, le=60.0)

    @field_validator("input_size")
    @classmethod
    def _validate_input_size(cls, value: int) -> int:
        if value % 32 != 0:
            raise ValueError("input_size must be a multiple of 32")
        return value

    @field_validator("orientation")
    @classmethod
    def _validate_orientation(cls, value: int) -> int:
        if value not in (0, 90, 180, 270):
            raise ValueError("orientation must be 0, 90, 180 or 270")
        return value

    @field_validator("classes")
    @classmethod
    def _validate_classes(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if any(c < 0 for c in value):
            raise ValueError("class ids must be non-negative")
        return sorted(set(value))

    def to_detector_config(self) -> DetectorConfig:
        return DetectorConfig(
            confidence=self.confidence,
            iou=self.iou,
            classes=tuple(self.classes) if self.classes is not None else None,
            max_detections=self.max_detections,
            input_size=self.input_size,
        )

    def to_tracker_config(self) -> TrackerConfig:
        return TrackerConfig(
            high_threshold=self.tracker.high_threshold,
            low_threshold=self.tracker.low_threshold,
            new_track_threshold=self.tracker.new_track_threshold,
            match_threshold=self.tracker.match_threshold,
            track_buffer=self.tracker.track_buffer,
        )
