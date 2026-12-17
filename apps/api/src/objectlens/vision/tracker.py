"""Session-local ByteTrack-style multi-object tracker.

Implements the two-stage high/low confidence association from ByteTrack
(Zhang et al., 2022) with a constant-velocity Kalman filter and Hungarian
assignment. No global mutable state: every tracker instance owns its IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from objectlens.domain.models import BBox, Detection, RawDetection


class TrackState(Enum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass(frozen=True)
class TrackerConfig:
    high_threshold: float = 0.5
    low_threshold: float = 0.1
    new_track_threshold: float = 0.6
    match_threshold: float = 0.8
    track_buffer: int = 30
    frame_rate: float = 30.0
    min_box_area: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_threshold <= self.high_threshold <= 1.0:
            raise ValueError("require 0 <= low_threshold <= high_threshold <= 1")
        if not 0.0 <= self.new_track_threshold <= 1.0:
            raise ValueError("new_track_threshold must be in [0, 1]")
        if not 0.0 < self.match_threshold <= 1.0:
            raise ValueError("match_threshold must be in (0, 1]")
        if self.track_buffer < 1:
            raise ValueError("track_buffer must be >= 1")
        if self.frame_rate <= 0:
            raise ValueError("frame_rate must be positive")


class KalmanFilterXYAH:
    """8-state constant velocity Kalman filter over [cx, cy, aspect, height]."""

    def __init__(self) -> None:
        self._motion_mat = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._motion_mat[i, i + 4] = 1.0
        self._update_mat = np.eye(4, 8, dtype=np.float64)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.concatenate([measurement, np.zeros(4, dtype=np.float64)])
        h = max(float(measurement[3]), 1e-3)
        std = np.array(
            [
                2 * self._std_weight_position * h,
                2 * self._std_weight_position * h,
                1e-2,
                2 * self._std_weight_position * h,
                10 * self._std_weight_velocity * h,
                10 * self._std_weight_velocity * h,
                1e-5,
                10 * self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )
        covariance = np.diag(std**2)
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(float(mean[3]), 1e-3)
        std_pos = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-2,
                self._std_weight_position * h,
            ]
        )
        std_vel = np.array(
            [
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                1e-5,
                self._std_weight_velocity * h,
            ]
        )
        motion_cov = np.diag(np.concatenate([std_pos, std_vel]) ** 2)
        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(float(mean[3]), 1e-3)
        std = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-2,
                self._std_weight_position * h,
            ]
        )
        innovation_cov = np.diag(std**2)
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        return projected_mean, projected_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        projected_mean, projected_cov = self.project(mean, covariance)
        kalman_gain = covariance @ self._update_mat.T @ np.linalg.inv(projected_cov)
        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_covariance = covariance - kalman_gain @ self._update_mat @ covariance
        return new_mean, new_covariance


def _bbox_to_xyah(bbox: BBox) -> np.ndarray:
    w = max(bbox.width, 1e-6)
    h = max(bbox.height, 1e-6)
    cx = (bbox.x_min + bbox.x_max) / 2.0
    cy = (bbox.y_min + bbox.y_max) / 2.0
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(mean: np.ndarray) -> np.ndarray:
    cx, cy, a, h = float(mean[0]), float(mean[1]), max(float(mean[2]), 1e-6), max(float(mean[3]), 1e-6)
    w = a * h
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float64)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between arrays of xyxy boxes [N, 4] and [M, 4]."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy Hungarian algorithm for rectangular minimum-cost assignment."""
    c = np.asarray(cost, dtype=np.float64)
    if c.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    transposed = False
    if c.shape[0] > c.shape[1]:
        c = c.T
        transposed = True
    n, m = c.shape
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows: list[int] = []
    cols: list[int] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    if transposed:
        return np.asarray(cols, dtype=int), np.asarray(rows, dtype=int)
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def _associate(
    tracks: list[Track], detections: list[RawDetection], threshold: float, frame_index: int
) -> tuple[list[tuple[Track, RawDetection]], list[Track], list[RawDetection]]:
    if not tracks or not detections:
        return [], list(tracks), list(detections)
    track_boxes = np.asarray([t.predicted_xyxy for t in tracks], dtype=np.float64)
    det_boxes = np.asarray([d.bbox.xyxy for d in detections], dtype=np.float64)
    iou = iou_matrix(track_boxes, det_boxes)
    cost = 1.0 - iou
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            if track.class_id != det.class_id:
                cost[ti, di] = 1.0
            if det.bbox.area < 1e-9:
                cost[ti, di] = 1.0
    rows, cols = linear_sum_assignment(cost)
    matched: list[tuple[Track, RawDetection]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    for r, c in zip(rows, cols, strict=False):
        if cost[r, c] <= threshold:
            matched.append((tracks[int(r)], detections[int(c)]))
            matched_tracks.add(int(r))
            matched_dets.add(int(c))
    unmatched_tracks = [t for i, t in enumerate(tracks) if i not in matched_tracks]
    unmatched_dets = [d for i, d in enumerate(detections) if i not in matched_dets]
    return matched, unmatched_tracks, unmatched_dets


class Track:
    def __init__(
        self,
        track_id: int,
        detection: RawDetection,
        frame_index: int,
        kalman: KalmanFilterXYAH,
    ) -> None:
        self.track_id = track_id
        self.class_id = detection.class_id
        self.label = detection.label
        self.score = detection.confidence
        measurement = _bbox_to_xyah(detection.bbox)
        self.mean, self.covariance = kalman.initiate(measurement)
        self.state = TrackState.TRACKED
        self.start_frame = frame_index
        self.frame_index = frame_index
        self.lost_frames = 0
        self.age = 1
        self.bbox = detection.bbox
        self.predicted_xyxy = np.asarray(detection.bbox.xyxy, dtype=np.float64)

    def predict(self, kalman: KalmanFilterXYAH) -> None:
        self.mean, self.covariance = kalman.predict(self.mean, self.covariance)
        self.predicted_xyxy = _xyah_to_xyxy(self.mean)

    def update(self, detection: RawDetection, frame_index: int, kalman: KalmanFilterXYAH) -> None:
        measurement = _bbox_to_xyah(detection.bbox)
        self.mean, self.covariance = kalman.update(self.mean, self.covariance, measurement)
        self.bbox = detection.bbox
        self.score = detection.confidence
        self.class_id = detection.class_id
        self.label = detection.label
        self.frame_index = frame_index
        self.lost_frames = 0
        self.age += 1
        self.state = TrackState.TRACKED
        self.predicted_xyxy = _xyah_to_xyxy(self.mean)


class ByteTrack:
    """Per-session ByteTrack tracker with deterministic monotonic IDs."""

    def __init__(self, config: TrackerConfig | None = None, *, epoch: int = 1) -> None:
        self.config = config or TrackerConfig()
        self._epoch = epoch
        self._kalman = KalmanFilterXYAH()
        self._next_id = 1
        self._frame_index = 0
        self._tracked: list[Track] = []
        self._lost: list[Track] = []
        self._unique_ids: set[int] = set()

    def update_config(self, config: TrackerConfig) -> None:
        self.config = config

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def unique_track_count(self) -> int:
        return len(self._unique_ids)

    def reset(self, epoch: int | None = None) -> None:
        self._epoch = epoch if epoch is not None else self._epoch + 1
        self._next_id = 1
        self._frame_index = 0
        self._tracked = []
        self._lost = []
        self._unique_ids = set()

    def _new_track(self, detection: RawDetection) -> Track:
        track_id = self._next_id
        self._next_id += 1
        self._unique_ids.add(track_id)
        return Track(track_id, detection, self._frame_index, self._kalman)

    def update(self, detections: list[RawDetection], timestamp_ms: int) -> list[Detection]:
        del timestamp_ms  # Timestamps drive dwell/crossing logic in the zone engine.
        self._frame_index += 1
        valid = [
            d
            for d in detections
            if np.isfinite([d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max]).all()
            and d.confidence >= self.config.low_threshold
            and d.bbox.area >= self.config.min_box_area
        ]
        high = [d for d in valid if d.confidence >= self.config.high_threshold]
        low = [d for d in valid if d.confidence < self.config.high_threshold]

        pool = [*self._tracked, *self._lost]
        for track in pool:
            track.predict(self._kalman)
        for track in pool:
            if track.state == TrackState.LOST:
                track.predicted_xyxy = _xyah_to_xyxy(track.mean)

        matched_high, unmatched_pool, unmatched_high = _associate(
            pool, high, self.config.match_threshold, self._frame_index
        )
        newly_tracked: list[Track] = []
        for track, det in matched_high:
            track.update(det, self._frame_index, self._kalman)
            newly_tracked.append(track)

        unmatched_tracked = [t for t in unmatched_pool if t.state == TrackState.TRACKED]
        unmatched_lost = [t for t in unmatched_pool if t.state == TrackState.LOST]

        matched_low, still_unmatched_tracked, _ = _associate(
            unmatched_tracked, low, self.config.match_threshold, self._frame_index
        )
        for track, det in matched_low:
            track.update(det, self._frame_index, self._kalman)
            newly_tracked.append(track)

        for track in unmatched_tracked:
            track.state = TrackState.LOST
            track.lost_frames += 1
            track.predicted_xyxy = _xyah_to_xyxy(track.mean)
        for track in unmatched_lost:
            track.lost_frames += 1
            track.predicted_xyxy = _xyah_to_xyxy(track.mean)
        lost_pool = [
            t for t in [*unmatched_lost, *still_unmatched_tracked] if t.lost_frames <= self.config.track_buffer
        ]

        for det in unmatched_high:
            if det.confidence >= self.config.new_track_threshold:
                track = self._new_track(det)
                newly_tracked.append(track)

        self._tracked = newly_tracked
        self._lost = lost_pool

        outputs: list[Detection] = []
        for track in self._tracked:
            outputs.append(
                Detection(
                    class_id=track.class_id,
                    label=track.label,
                    confidence=float(track.score),
                    bbox=track.bbox,
                    track_id=str(track.track_id),
                    track_age=track.age,
                )
            )
        return outputs


TrackerConfigModel = TrackerConfig
