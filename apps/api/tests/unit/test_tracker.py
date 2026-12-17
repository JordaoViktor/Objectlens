from __future__ import annotations

from objectlens.domain.models import BBox, RawDetection
from objectlens.vision.tracker import ByteTrack, TrackerConfig, iou_matrix, linear_sum_assignment


def raw(cx: float, cy: float, w: float = 0.1, h: float = 0.2, *, cls: int = 0, conf: float = 0.9) -> RawDetection:
    return RawDetection(
        class_id=cls,
        label="person" if cls == 0 else "car",
        confidence=conf,
        bbox=BBox(x_min=cx - w / 2, y_min=cy - h / 2, x_max=cx + w / 2, y_max=cy + h / 2),
    )


def test_hungarian_and_iou_basics() -> None:
    cost = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
    rows, cols = linear_sum_assignment(cost)
    assert sorted(zip(rows.tolist(), cols.tolist(), strict=False)) == [(0, 1), (1, 0), (2, 2)]
    iou = iou_matrix(
        __import__("numpy").array([[0, 0, 1, 1]], dtype=float),
        __import__("numpy").array([[0, 0, 1, 1], [1, 1, 2, 2]], dtype=float),
    )
    assert iou[0, 0] == 1.0
    assert iou[0, 1] == 0.0


def test_new_track_and_duplicate_frames_keep_id() -> None:
    tracker = ByteTrack(TrackerConfig(high_threshold=0.5, low_threshold=0.1))
    first = tracker.update([raw(0.2, 0.5)], 0)
    assert len(first) == 1 and first[0].track_id == "1"
    for i in range(1, 10):
        again = tracker.update([raw(0.2, 0.5)], i * 100)
        assert len(again) == 1 and again[0].track_id == "1"
        assert again[0].track_age == i + 1
    assert tracker.unique_track_count == 1


def test_two_objects_cross_and_keep_ids() -> None:
    tracker = ByteTrack(TrackerConfig(high_threshold=0.5, low_threshold=0.1, match_threshold=0.8))
    # Two same-class objects move towards each other and cross. Their boxes overlap at crossing;
    # Kalman velocity should keep IDs consistent with the trajectories.
    id_left = id_right = None
    for step in range(21):
        t = step / 20
        left_x = 0.2 + 0.6 * t
        right_x = 0.8 - 0.6 * t
        tracked = tracker.update([raw(left_x, 0.5), raw(right_x, 0.5)], step * 33)
        assert len(tracked) == 2
        # Track boxes are matched to detections; identify by nearest x to intended positions
        by_x = sorted(tracked, key=lambda d: d.bbox.center[0])
        if step == 0:
            left = min(tracked, key=lambda d: d.bbox.center[0])
            right = max(tracked, key=lambda d: d.bbox.center[0])
            id_left, id_right = left.track_id, right.track_id
        if step < 8:
            # before overlap, nearest left detection should keep left id
            mapped_left = min(by_x, key=lambda d: abs(d.bbox.center[0] - left_x))
            assert mapped_left.track_id == id_left
        if step > 12:
            mapped_left = min(by_x, key=lambda d: abs(d.bbox.center[0] - left_x))
            assert mapped_left.track_id == id_left
            mapped_right = min(by_x, key=lambda d: abs(d.bbox.center[0] - right_x))
            assert mapped_right.track_id == id_right
    assert tracker.unique_track_count == 2


def test_short_occlusion_retains_id_long_occlusion_reissues() -> None:
    tracker = ByteTrack(TrackerConfig(high_threshold=0.5, low_threshold=0.1, track_buffer=5, match_threshold=0.8))
    t = tracker.update([raw(0.3, 0.5)], 0)
    assert t[0].track_id == "1"
    # 4 frames occluded (empty detections) -> still within track_buffer 5.
    for i in range(4):
        assert tracker.update([], (i + 1) * 100) == []
    reappeared = tracker.update([raw(0.31, 0.5)], 500)
    assert len(reappeared) == 1 and reappeared[0].track_id == "1"
    # Long occlusion beyond buffer -> new ID issued.
    for i in range(8):
        assert tracker.update([], 600 + i * 100) == []
    new = tracker.update([raw(0.31, 0.5)], 1500)
    assert len(new) == 1 and new[0].track_id == "2"
    assert tracker.unique_track_count == 2


def test_low_confidence_second_association_and_noise_handling() -> None:
    tracker = ByteTrack(TrackerConfig(high_threshold=0.5, low_threshold=0.1, new_track_threshold=0.6))
    high = tracker.update([raw(0.5, 0.5, conf=0.9)], 0)
    assert high[0].track_id == "1"
    # Low confidence detection (0.3) should associate in stage two with existing track.
    low = tracker.update([raw(0.5, 0.5, conf=0.3)], 100)
    assert len(low) == 1 and low[0].track_id == "1"
    # Very low confidence below low_threshold is ignored.
    assert tracker.update([raw(0.5, 0.5, conf=0.05)], 200) == []
    # Highish detection below new_track_threshold without a track is not created.
    tracker2 = ByteTrack(TrackerConfig(high_threshold=0.5, new_track_threshold=0.7))
    assert tracker2.update([raw(0.2, 0.5, conf=0.55)], 0) == []
    assert tracker2.unique_track_count == 0


def test_empty_out_of_order_and_instances_are_isolated() -> None:
    a = ByteTrack()
    b = ByteTrack()
    assert a.update([], 0) == []
    a_tracks = a.update([raw(0.2, 0.5)], 100)
    b_tracks = b.update([raw(0.8, 0.5)], 100)
    assert a_tracks[0].track_id == "1"
    assert b_tracks[0].track_id == "1"
    # Out-of-order timestamp does not crash or reset state.
    again = a.update([raw(0.2, 0.5)], 50)
    assert again[0].track_id == "1"
    a.reset(epoch=2)
    assert a.epoch == 2
    assert a.unique_track_count == 0
    assert a.update([raw(0.2, 0.5)], 200)[0].track_id == "1"


def test_class_isolation_prevents_swap() -> None:
    tracker = ByteTrack(TrackerConfig(high_threshold=0.5, low_threshold=0.1, new_track_threshold=0.3))
    first = tracker.update([raw(0.5, 0.5, cls=0), raw(0.5, 0.5, cls=1)], 0)
    assert len(first) == 2
    ids = {d.label: d.track_id for d in first}
    second = tracker.update([raw(0.5, 0.5, cls=0), raw(0.5, 0.5, cls=1)], 100)
    assert {d.label: d.track_id for d in second} == ids
