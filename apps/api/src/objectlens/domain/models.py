"""Validated domain data structures."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


class BBox(BaseModel):
    """Normalized bounding box [x_min, y_min, x_max, y_max] in [0, 1]."""

    model_config = ConfigDict(frozen=True)

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @field_validator("x_min", "y_min", "x_max", "y_max")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        return _finite(v, "bbox coordinate")

    @model_validator(mode="after")
    def _check_order(self) -> BBox:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bbox must have positive area")
        if min(self.x_min, self.y_min) < 0.0 or max(self.x_max, self.y_max) > 1.0:
            raise ValueError("bbox coordinates must be normalized to [0, 1]")
        return self

    @classmethod
    def from_xyxy(
        cls,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        width: float,
        height: float,
        clamp: bool = True,
    ) -> BBox:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        nx1, nx2 = sorted((x1 / width, x2 / width))
        ny1, ny2 = sorted((y1 / height, y2 / height))
        if clamp:
            nx1 = min(max(nx1, 0.0), 1.0)
            ny1 = min(max(ny1, 0.0), 1.0)
            nx2 = min(max(nx2, 0.0), 1.0)
            ny2 = min(max(ny2, 0.0), 1.0)
        nx2 = max(nx2, min(nx1 + 1e-6, 1.0))
        ny2 = max(ny2, min(ny1 + 1e-6, 1.0))
        if nx2 <= nx1:
            nx1 = max(0.0, nx2 - 1e-6)
        if ny2 <= ny1:
            ny1 = max(0.0, ny2 - 1e-6)
        return cls(x_min=nx1, y_min=ny1, x_max=nx2, y_max=ny2)

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2.0, self.y_max)

    def anchor(self, mode: Literal["bottom_center", "center"]) -> tuple[float, float]:
        return self.bottom_center if mode == "bottom_center" else self.center

    def iou(self, other: BBox) -> float:
        ix1 = max(self.x_min, other.x_min)
        iy1 = max(self.y_min, other.y_min)
        ix2 = min(self.x_max, other.x_max)
        iy2 = min(self.y_max, other.y_max)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


class Detection(BaseModel):
    model_config = ConfigDict(frozen=True)

    class_id: int = Field(ge=0)
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BBox
    track_id: str | None = None
    track_age: int = 0

    @field_validator("confidence")
    @classmethod
    def _check_conf(cls, v: float) -> float:
        return _finite(v, "confidence")


class RawDetection(BaseModel):
    model_config = ConfigDict(frozen=True)

    class_id: int = Field(ge=0)
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BBox

    @field_validator("confidence")
    @classmethod
    def _check_conf(cls, v: float) -> float:
        return _finite(v, "confidence")


class Landmark(BaseModel):
    model_config = ConfigDict(frozen=True)

    x: float
    y: float
    z: float = 0.0
    visibility: float | None = None
    presence: float | None = None

    @field_validator("x", "y", "z", "visibility", "presence")
    @classmethod
    def _check_finite(cls, v: float | None) -> float | None:
        if v is None:
            return v
        return _finite(v, "landmark coordinate")


class LandmarkSet(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["pose", "hand"]
    landmarks: list[Landmark]
    handedness: Literal["Left", "Right", "Unknown"] | None = None
    score: float | None = None
    label: str | None = None


class GestureResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    gesture: Literal["open_palm", "closed_fist", "unknown"]
    handedness: Literal["Left", "Right", "Unknown"] | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class ZoneEventModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_key: str
    event_type: str
    zone_key: str
    zone_revision: int
    zone_kind: str
    track_id: str
    class_id: int
    label: str
    confidence: float
    timestamp_ms: int
    dwell_ms: int | None = None
    direction: str | None = None
    reason: str | None = None
    sequence: int = 0
    payload: dict[str, Any] = Field(default_factory=dict)


class ProcessingResult(BaseModel):
    frame_id: int
    source_timestamp_ms: int
    source_width: int
    source_height: int
    detections: list[Detection]
    events: list[ZoneEventModel]
    landmarks: list[LandmarkSet] = Field(default_factory=list)
    gestures: list[GestureResult] = Field(default_factory=list)
    inference_ms: float
    processing_ms: float
    active_tracks: int
    unique_tracks: int
    class_counts: dict[str, int]
    dropped_frames: int = 0
    exercise: dict[str, Any] | None = None

    @field_validator("inference_ms", "processing_ms")
    @classmethod
    def _check_timing(cls, v: float) -> float:
        return _finite(v, "timing")
