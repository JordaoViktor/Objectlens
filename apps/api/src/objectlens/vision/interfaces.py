"""Small protocols separating detectors, trackers and landmark estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from objectlens.domain.models import Detection, LandmarkSet, RawDetection


@dataclass(frozen=True)
class DetectorConfig:
    confidence: float = 0.45
    iou: float = 0.5
    classes: tuple[int, ...] | None = None
    max_detections: int = 100
    input_size: int = 640

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not 0.0 <= self.iou <= 1.0:
            raise ValueError("iou must be in [0, 1]")
        if self.input_size < 32 or self.input_size > 1920:
            raise ValueError("input_size out of range")
        if not 1 <= self.max_detections <= 300:
            raise ValueError("max_detections out of range")


@dataclass(frozen=True)
class DetectorCapabilities:
    model_id: str
    family: str
    runtime: str
    device: str
    labels: tuple[str, ...]
    ready: bool
    reason: str | None = None


@runtime_checkable
class Detector(Protocol):
    model_id: str

    @property
    def runtime(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def labels(self) -> tuple[str, ...]: ...

    def load(self) -> None: ...

    def warmup(self, input_size: int) -> None: ...

    def detect(self, frame_bgr: np.ndarray, config: DetectorConfig) -> list[RawDetection]: ...

    def capabilities(self) -> DetectorCapabilities: ...

    def close(self) -> None: ...


@runtime_checkable
class Tracker(Protocol):
    @property
    def epoch(self) -> int: ...

    @property
    def unique_track_count(self) -> int: ...

    def update(self, detections: list[RawDetection], timestamp_ms: int) -> list[Detection]: ...

    def reset(self, epoch: int | None = None) -> None: ...


@runtime_checkable
class LandmarkEstimator(Protocol):
    mode: str

    def load(self) -> None: ...

    def estimate(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[LandmarkSet]: ...

    def close(self) -> None: ...
