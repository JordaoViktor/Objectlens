"""Optional MediaPipe Tasks pose/hand landmark estimators with rule-based gestures."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from objectlens.core.errors import CapabilityUnavailableError
from objectlens.domain.models import GestureResult, Landmark, LandmarkSet

logger = logging.getLogger(__name__)


def classify_hand_gesture(landmarks: list[Landmark]) -> Literal["open_palm", "closed_fist", "unknown"]:
    """Heuristic open palm / closed fist classification from 21 normalized hand landmarks.

    Landmark indices follow the MediaPipe Hands topology: wrist=0, thumb=(1,2,3,4),
    index=(5,6,7,8), middle=(9,10,11,12), ring=(13,14,15,16), pinky=(17,18,19,20).
    """
    if len(landmarks) < 21:
        return "unknown"
    wrist = landmarks[0]
    finger_pairs = ((4, 2), (8, 6), (12, 10), (16, 14), (20, 18))
    extended = 0
    for tip_idx, pip_idx in finger_pairs:
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        tip_d = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        pip_d = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
        if tip_d > pip_d * 1.15:
            extended += 1
    if extended >= 4:
        return "open_palm"
    if extended <= 1:
        return "closed_fist"
    return "unknown"


class FakeLandmarkEstimator:
    """Deterministic landmark source for tests and demo mode."""

    def __init__(self, mode: str, frames: list[list[LandmarkSet]] | None = None) -> None:
        self.mode = mode
        self._frames = frames or []
        self._index = 0
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def estimate(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[LandmarkSet]:
        del frame_bgr, timestamp_ms
        if not self._loaded:
            self.load()
        if not self._frames:
            return []
        result = self._frames[self._index % len(self._frames)]
        self._index += 1
        return result

    def close(self) -> None:
        self._loaded = False


class MediaPipeEstimator:
    """Official MediaPipe Tasks IMAGE/VIDEO runner for pose and/or hand landmarks."""

    def __init__(
        self,
        *,
        mode: Literal["pose", "hands", "pose+hands"],
        pose_model_path: Path | None,
        hand_model_path: Path | None,
        min_pose_confidence: float = 0.5,
        min_hand_confidence: float = 0.5,
    ) -> None:
        self.mode = mode
        self._pose_model_path = pose_model_path
        self._hand_model_path = hand_model_path
        self._min_pose_confidence = min_pose_confidence
        self._min_hand_confidence = min_hand_confidence
        self._pose: Any | None = None
        self._hands: Any | None = None
        self._loaded = False
        self._last_ts = -1

    def load(self) -> None:
        if self._loaded:
            return
        try:
            import mediapipe as mp  # type: ignore[import-untyped]
            from mediapipe.tasks import python as mp_python  # type: ignore[import-untyped]
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import-untyped]
        except Exception as exc:
            raise CapabilityUnavailableError(f"MediaPipe Tasks unavailable: {exc}") from exc
        self._mp = mp
        self._mp_vision = mp_vision
        if self.mode in {"pose", "pose+hands"}:
            if self._pose_model_path is None or not self._pose_model_path.is_file():
                raise CapabilityUnavailableError("Pose landmarker asset missing; run `make landmarks`")
            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self._pose_model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self._min_pose_confidence,
                min_tracking_confidence=self._min_pose_confidence,
            )
            self._pose = mp_vision.PoseLandmarker.create_from_options(options)
        if self.mode in {"hands", "pose+hands"}:
            if self._hand_model_path is None or not self._hand_model_path.is_file():
                raise CapabilityUnavailableError("Hand landmarker asset missing; run `make landmarks`")
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self._hand_model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=self._min_hand_confidence,
                min_hand_presence_confidence=self._min_hand_confidence,
                min_tracking_confidence=self._min_hand_confidence,
            )
            self._hands = mp_vision.HandLandmarker.create_from_options(options)
        self._loaded = True

    def _next_timestamp(self, timestamp_ms: int) -> int:
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        return ts

    def estimate(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[LandmarkSet]:
        if not self._loaded:
            self.load()
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = self._next_timestamp(timestamp_ms)
        results: list[LandmarkSet] = []
        if self._pose is not None:
            pose_result = self._pose.detect_for_video(mp_image, ts)
            for pose in pose_result.pose_landmarks:
                lms = [
                    Landmark(
                        x=float(p.x),
                        y=float(p.y),
                        z=float(p.z),
                        visibility=float(getattr(p, "visibility", 0.0)),
                        presence=float(getattr(p, "presence", 0.0)),
                    )
                    for p in pose
                ]
                results.append(LandmarkSet(kind="pose", landmarks=lms, score=1.0))
        if self._hands is not None:
            hand_result = self._hands.detect_for_video(mp_image, ts)
            for idx, hand in enumerate(hand_result.hand_landmarks):
                lms = [
                    Landmark(
                        x=float(p.x),
                        y=float(p.y),
                        z=float(p.z),
                        visibility=1.0,
                        presence=1.0,
                    )
                    for p in hand
                ]
                handedness: Literal["Left", "Right", "Unknown"] = "Unknown"
                score: float | None = None
                if idx < len(hand_result.handedness) and hand_result.handedness[idx]:
                    category = hand_result.handedness[idx][0]
                    name = str(category.category_name or "Unknown")
                    if name in {"Left", "Right"}:
                        handedness = name  # type: ignore[assignment]
                    score = float(category.score)
                gesture = classify_hand_gesture(lms)
                results.append(
                    LandmarkSet(
                        kind="hand",
                        landmarks=lms,
                        handedness=handedness,
                        score=score,
                        label=gesture,
                    )
                )
        return results

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
        if self._hands is not None:
            self._hands.close()
        self._pose = None
        self._hands = None
        self._loaded = False


def gesture_from_sets(sets: list[LandmarkSet]) -> list[GestureResult]:
    results: list[GestureResult] = []
    for item in sets:
        if item.kind != "hand":
            continue
        gesture = classify_hand_gesture(item.landmarks)
        confidence = 0.75 if gesture != "unknown" else 0.3
        results.append(GestureResult(gesture=gesture, handedness=item.handedness, confidence=confidence))
    return results
