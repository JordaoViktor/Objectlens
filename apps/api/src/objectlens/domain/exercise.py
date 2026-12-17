"""Experimental joint-angle repetition counter with hysteresis and state machine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from objectlens.domain.models import Landmark

# MediaPipe Pose landmark indices.
POSE_LANDMARKS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass(frozen=True)
class JointTriple:
    a: int
    b: int
    c: int


@dataclass(frozen=True)
class ExercisePreset:
    name: str
    left: JointTriple
    right: JointTriple
    extended_angle: float
    flexed_angle: float
    min_state_ms: int = 250
    min_visibility: float = 0.5


EXERCISE_PRESETS: dict[str, ExercisePreset] = {
    "biceps_curl": ExercisePreset(
        name="biceps_curl",
        left=JointTriple(11, 13, 15),
        right=JointTriple(12, 14, 16),
        extended_angle=160.0,
        flexed_angle=70.0,
    ),
    "squat": ExercisePreset(
        name="squat",
        left=JointTriple(23, 25, 27),
        right=JointTriple(24, 26, 28),
        extended_angle=160.0,
        flexed_angle=95.0,
    ),
}


def joint_angle(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Angle at joint b in degrees between vectors b->a and b->c."""
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-9 or n2 < 1e-9:
        raise ValueError("degenerate joint positions")
    cosine = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


@dataclass
class _JointState:
    phase: Literal["unknown", "extended", "flexed"] = "unknown"
    phase_since_ms: int = 0
    pending: Literal["unknown", "extended", "flexed"] = "unknown"
    pending_count: int = 0


@dataclass
class ExerciseCounter:
    """Counts full repetitions (extended -> flexed -> extended) per side.

    Experimental only: not medical advice and not identity inference.
    """

    exercise: str = "biceps_curl"
    min_visibility: float | None = None
    min_confirm_frames: int = 1
    reps: int = 0
    side_reps: dict[str, int] = field(default_factory=lambda: {"left": 0, "right": 0})
    _states: dict[str, _JointState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.exercise not in EXERCISE_PRESETS:
            raise ValueError(f"unknown exercise preset: {self.exercise}")
        self.preset = EXERCISE_PRESETS[self.exercise]
        for side in ("left", "right"):
            self._states[side] = _JointState()

    def reset(self) -> None:
        self.reps = 0
        self.side_reps = {"left": 0, "right": 0}
        for side in ("left", "right"):
            self._states[side] = _JointState()

    def _valid(self, lms: list[Landmark], triple: JointTriple) -> bool:
        threshold = self.min_visibility if self.min_visibility is not None else self.preset.min_visibility
        for idx in (triple.a, triple.b, triple.c):
            if idx >= len(lms):
                return False
            lm = lms[idx]
            if lm.visibility is not None and lm.visibility < threshold:
                return False
        return True

    def update(self, landmarks: list[Landmark], timestamp_ms: int) -> int:
        """Process one pose frame; returns the cumulative repetition count."""
        for side in ("left", "right"):
            triple = self.preset.left if side == "left" else self.preset.right
            if not self._valid(landmarks, triple):
                state = self._states[side]
                state.pending = "unknown"
                state.pending_count = 0
                continue
            try:
                angle = joint_angle(landmarks[triple.a], landmarks[triple.b], landmarks[triple.c])
            except ValueError:
                continue
            state = self._states[side]
            candidate: Literal["unknown", "extended", "flexed"] = "unknown"
            if angle >= self.preset.extended_angle:
                candidate = "extended"
            elif angle <= self.preset.flexed_angle:
                candidate = "flexed"
            if candidate == "unknown":
                state.pending = "unknown"
                state.pending_count = 0
                continue
            if candidate != state.pending:
                state.pending = candidate
                state.pending_count = 1
            else:
                state.pending_count += 1
            if state.pending_count < self.min_confirm_frames:
                continue
            if candidate == state.phase:
                continue
            if timestamp_ms - state.phase_since_ms < self.preset.min_state_ms:
                continue
            previous = state.phase
            state.phase = candidate
            state.phase_since_ms = timestamp_ms
            state.pending = "unknown"
            state.pending_count = 0
            if previous == "flexed" and candidate == "extended":
                self.side_reps[side] += 1
                self.reps = max(self.side_reps.values())
        return self.reps
