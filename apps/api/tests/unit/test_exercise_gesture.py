from __future__ import annotations

import math

from objectlens.domain.exercise import ExerciseCounter, joint_angle
from objectlens.domain.models import Landmark, LandmarkSet
from objectlens.vision.landmarks import FakeLandmarkEstimator, classify_hand_gesture, gesture_from_sets


def pose_with_elbow(angle_deg: float, visibility: float = 0.9) -> list[Landmark]:
    lms = [Landmark(x=0.5, y=0.5, visibility=visibility) for _ in range(33)]
    # shoulder at (0.5, 0.2); elbow at (0.5, 0.5); wrist placed at given angle from elbow.
    lms[11] = Landmark(x=0.5, y=0.2, visibility=visibility)
    lms[12] = Landmark(x=0.5, y=0.2, visibility=visibility)
    lms[13] = Landmark(x=0.5, y=0.5, visibility=visibility)
    lms[14] = Landmark(x=0.5, y=0.5, visibility=visibility)
    rad = math.radians(angle_deg)
    wx = 0.5 + 0.3 * math.sin(rad)
    wy = 0.5 - 0.3 * math.cos(rad)
    lms[15] = Landmark(x=wx, y=wy, visibility=visibility)
    lms[16] = Landmark(x=wx, y=wy, visibility=visibility)
    return lms


def hand(extended_fingers: int) -> list[Landmark]:
    lms = [Landmark(x=0.5, y=0.5) for _ in range(21)]
    lms[0] = Landmark(x=0.5, y=0.9)  # wrist
    finger_pairs = [(4, 2), (8, 6), (12, 10), (16, 14), (20, 18)]
    for index, (tip_idx, pip_idx) in enumerate(finger_pairs):
        y_tip = 0.1 if index < extended_fingers else 0.85
        y_pip = 0.4
        lms[tip_idx] = Landmark(x=0.5 + 0.05 * index, y=y_tip)
        lms[pip_idx] = Landmark(x=0.5 + 0.05 * index, y=y_pip)
    return lms


def test_joint_angle_and_counter_hysteresis() -> None:
    lms = pose_with_elbow(180)
    assert (
        joint_angle(lms[11], lms[13], lms[15]) == 180.0 or abs(joint_angle(lms[11], lms[13], lms[15]) - 180) < 1e-6
    )
    lms90 = pose_with_elbow(90)
    assert abs(joint_angle(lms90[11], lms90[13], lms90[15]) - 90) < 1e-6

    counter = ExerciseCounter("biceps_curl")
    # extended -> flexed -> extended counts one rep after min_state_ms hysteresis.
    assert counter.update(pose_with_elbow(175), 0) == 0
    assert counter.update(pose_with_elbow(175), 300) == 0
    assert counter.update(pose_with_elbow(50), 600) == 0
    # Too soon to count transition back (min_state_ms=250 blocks at 700).
    assert counter.update(pose_with_elbow(175), 700) == 0
    assert counter.update(pose_with_elbow(175), 1000) >= 1
    assert counter.side_reps["left"] == 1
    # Angle in ambiguous middle band does not change phase.
    assert counter.update(pose_with_elbow(120), 1300) >= 1
    assert counter.update(pose_with_elbow(120), 1600) >= 1
    # Low visibility joints skipped gracefully.
    hidden = pose_with_elbow(175, visibility=0.1)
    assert counter.update(hidden, 1900) >= 1
    # Missing landmarks (short list) skipped gracefully.
    assert counter.update(hidden[:5], 2200) >= 1
    counter.reset()
    assert counter.reps == 0


def test_gesture_classification_and_fake_estimator() -> None:
    assert classify_hand_gesture(hand(5)) == "open_palm"
    assert classify_hand_gesture(hand(0)) == "closed_fist"
    assert classify_hand_gesture(hand(2)) == "unknown"
    assert classify_hand_gesture(hand(5)[:5]) == "unknown"
    sets = [
        LandmarkSet(kind="hand", landmarks=hand(5), handedness="Left", score=0.9, label="open_palm"),
        LandmarkSet(kind="pose", landmarks=[Landmark(x=0.1, y=0.1)]),
    ]
    gestures = gesture_from_sets(sets)
    assert len(gestures) == 1
    assert gestures[0].gesture == "open_palm"
    assert gestures[0].handedness == "Left"
    estimator = FakeLandmarkEstimator("hands", frames=[sets])
    estimator.load()
    import numpy as np

    assert len(estimator.estimate(np.zeros((10, 10, 3), dtype=np.uint8), 0)) == 2
    estimator.close()
