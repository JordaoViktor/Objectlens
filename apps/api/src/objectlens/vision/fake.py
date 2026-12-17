"""Deterministic fake detector for explicit demo/test modes only."""

from __future__ import annotations

import cv2
import numpy as np

from objectlens.domain.models import BBox, RawDetection
from objectlens.vision.interfaces import DetectorCapabilities, DetectorConfig

_DEMO_LABELS = ("person", "car", "bicycle")
# Pure color markers used by the synthetic demo scene (BGR).
_COLOR_RANGES: tuple[tuple[int, str, tuple[int, int, int], tuple[int, int, int]], ...] = (
    (0, "person", (0, 0, 180), (80, 80, 255)),  # red -> person
    (1, "car", (0, 150, 0), (90, 255, 100)),  # green -> car
    (2, "bicycle", (150, 0, 0), (255, 90, 90)),  # blue -> bicycle
)


class FakeDetector:
    """Detects saturated red/green/blue rectangles or replays scripted detections."""

    def __init__(
        self,
        *,
        model_id: str = "demo-synthetic",
        labels: tuple[str, ...] = _DEMO_LABELS,
        scripted: list[list[RawDetection]] | None = None,
    ) -> None:
        self.model_id = model_id
        self._labels = labels
        self._scripted = scripted
        self._frame_index = 0
        self._loaded = False

    @property
    def runtime(self) -> str:
        return "fake"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    def load(self) -> None:
        self._loaded = True

    def warmup(self, input_size: int) -> None:
        del input_size
        if not self._loaded:
            self.load()
        self.detect(np.zeros((64, 64, 3), dtype=np.uint8), DetectorConfig())

    def detect(self, frame_bgr: np.ndarray, config: DetectorConfig) -> list[RawDetection]:
        if not self._loaded:
            self.load()
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame must be HxWx3 BGR")
        if self._scripted is not None:
            if not self._scripted:
                return []
            script = self._scripted[self._frame_index % len(self._scripted)]
            self._frame_index += 1
            return self._filter(script, config)
        self._frame_index += 1
        height, width = frame_bgr.shape[:2]
        detections: list[RawDetection] = []
        for class_id, label, lo, hi in _COLOR_RANGES:
            if config.classes is not None and class_id not in config.classes:
                continue
            mask = cv2.inRange(frame_bgr, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            if int(mask.sum()) < 255 * 200:
                continue
            ys, xs = np.where(mask > 0)
            if xs.size == 0:
                continue
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            bbox = BBox.from_xyxy(x1, y1, x2, y2, width=float(width), height=float(height))
            detections.append(RawDetection(class_id=class_id, label=label, confidence=0.95, bbox=bbox))
        return self._filter(detections, config)

    @staticmethod
    def _filter(detections: list[RawDetection], config: DetectorConfig) -> list[RawDetection]:
        out = [
            d
            for d in detections
            if d.confidence >= config.confidence and (config.classes is None or d.class_id in config.classes)
        ]
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out[: config.max_detections]

    def capabilities(self) -> DetectorCapabilities:
        return DetectorCapabilities(
            model_id=self.model_id,
            family="fake",
            runtime="fake",
            device="cpu",
            labels=self._labels,
            ready=True,
            reason="demo/test mode only; never used for quality claims",
        )

    def close(self) -> None:
        self._loaded = False
