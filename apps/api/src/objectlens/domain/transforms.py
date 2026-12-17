"""Image geometry helpers: letterboxing, coordinate inversion and rotation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from objectlens.domain.models import BBox


@dataclass(frozen=True)
class LetterboxTransform:
    src_width: int
    src_height: int
    input_size: int
    scale: float
    new_width: int
    new_height: int
    pad_x: float
    pad_y: float

    @classmethod
    def compute(cls, src_width: int, src_height: int, input_size: int) -> LetterboxTransform:
        if src_width <= 0 or src_height <= 0 or input_size <= 0:
            raise ValueError("dimensions must be positive")
        scale = min(input_size / src_width, input_size / src_height)
        new_width = max(1, round(src_width * scale))
        new_height = max(1, round(src_height * scale))
        pad_x = float((input_size - new_width) // 2)
        pad_y = float((input_size - new_height) // 2)
        return cls(
            src_width=src_width,
            src_height=src_height,
            input_size=input_size,
            scale=scale,
            new_width=new_width,
            new_height=new_height,
            pad_x=pad_x,
            pad_y=pad_y,
        )

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame_bgr, (self.new_width, self.new_height), interpolation=cv2.INTER_LINEAR)
        top = int(self.pad_y)
        left = int(self.pad_x)
        bottom = self.input_size - self.new_height - top
        right = self.input_size - self.new_width - left
        return cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

    def invert_xyxy(self, x1: float, y1: float, x2: float, y2: float, *, clamp: bool = True) -> BBox:
        """Map model-input pixel coordinates back to a normalized source bbox."""
        sx1 = (x1 - self.pad_x) / self.scale
        sy1 = (y1 - self.pad_y) / self.scale
        sx2 = (x2 - self.pad_x) / self.scale
        sy2 = (y2 - self.pad_y) / self.scale
        return BBox.from_xyxy(
            sx1,
            sy1,
            sx2,
            sy2,
            width=float(self.src_width),
            height=float(self.src_height),
            clamp=clamp,
        )


def rotate_image(frame: np.ndarray, degrees: int) -> np.ndarray:
    normalized = degrees % 360
    if normalized == 0:
        return frame
    if normalized == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if normalized == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError("orientation must be 0, 90, 180 or 270")


def rotate_bbox_to_original(bbox: BBox, degrees: int) -> BBox:
    """Convert a bbox drawn on a rotated frame back to original frame coordinates."""
    normalized = degrees % 360
    if normalized == 0:
        return bbox
    x1, y1, x2, y2 = bbox.xyxy
    if normalized == 90:
        # Rotated image: x' = 1 - y, y' = x -> inverse: x = y', y = 1 - x'
        nx1, ny1 = y1, 1.0 - x2
        nx2, ny2 = y2, 1.0 - x1
    elif normalized == 180:
        nx1, ny1, nx2, ny2 = 1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1
    else:
        # 270 clockwise: x' = y, y' = 1 - x -> inverse: x = 1 - y', y = x'
        nx1, ny1 = 1.0 - y2, x1
        nx2, ny2 = 1.0 - y1, x2
    nx1, nx2 = sorted((nx1, nx2))
    ny1, ny2 = sorted((ny1, ny2))
    return BBox(x_min=nx1, y_min=ny1, x_max=nx2, y_max=ny2)
