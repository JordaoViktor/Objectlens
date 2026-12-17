"""Frame processing pipeline: detector -> tracker -> zones/landmarks -> typed result."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from objectlens.core import metrics
from objectlens.domain.enums import VisionMode
from objectlens.domain.exercise import ExerciseCounter
from objectlens.domain.geometry import ZoneDefinition, ZoneEngine, ZoneEngineConfig
from objectlens.domain.models import (
    Detection,
    LandmarkSet,
    ProcessingResult,
)
from objectlens.domain.session_config import SessionConfig
from objectlens.vision.interfaces import Detector, DetectorConfig, LandmarkEstimator
from objectlens.vision.landmarks import gesture_from_sets
from objectlens.vision.tracker import ByteTrack


class VisionPipeline:
    """Serializes all mutable state for one session and tracking epoch."""

    def __init__(
        self,
        *,
        detector: Detector,
        config: SessionConfig,
        zones: list[ZoneDefinition] | None = None,
        landmark_estimator: LandmarkEstimator | None = None,
        epoch: int = 1,
    ) -> None:
        self.detector = detector
        self.config = config
        self.epoch = epoch
        self.tracker = ByteTrack(config.to_tracker_config(), epoch=epoch)
        self.zone_engine = ZoneEngine(
            zones or [],
            self._zone_config(config),
            epoch=epoch,
        )
        self.landmark_estimator = landmark_estimator
        self.exercise_counter: ExerciseCounter | None = None
        if config.mode == VisionMode.POSE_HANDS:
            self.exercise_counter = ExerciseCounter("biceps_curl")
        self._model_id = detector.model_id

    @staticmethod
    def _zone_config(config: SessionConfig) -> ZoneEngineConfig:
        z = config.zones
        return ZoneEngineConfig(
            anchor=z.anchor,
            hysteresis_frames=z.hysteresis_frames,
            cooldown_ms=z.cooldown_ms,
            min_track_age=z.min_track_age,
            emit_initial_entry=z.emit_initial_entry,
            dwell_event_threshold_ms=z.dwell_event_threshold_ms,
            track_timeout_ms=z.track_timeout_ms,
        )

    @property
    def mode(self) -> VisionMode:
        return self.config.mode

    def update_config(
        self, config: SessionConfig, zones: list[ZoneDefinition], *, reset_tracker: bool = False
    ) -> None:
        self.config = config
        if reset_tracker:
            self.epoch += 1
            self.tracker.reset(epoch=self.epoch)
        else:
            self.tracker.update_config(config.to_tracker_config())
        self.zone_engine = ZoneEngine(zones, self._zone_config(config), epoch=self.epoch)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: int,
        source_timestamp_ms: int,
        dropped_frames: int = 0,
    ) -> ProcessingResult:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("decoded frame must be HxWx3 BGR")
        height, width = frame_bgr.shape[:2]
        start = time.perf_counter()
        detections: list[Detection] = []
        inference_ms = 0.0

        run_detector = self.config.mode in {VisionMode.DETECT, VisionMode.POSE_HANDS}
        if run_detector:
            det_config: DetectorConfig = self.config.to_detector_config()
            t0 = time.perf_counter()
            raw = self.detector.detect(frame_bgr, det_config)
            inference_ms = (time.perf_counter() - t0) * 1000.0
            metrics.inference_duration_seconds.labels(runtime=self.detector.runtime, model=self._model_id).observe(
                inference_ms / 1000.0
            )
            tracked = self.tracker.update(raw, source_timestamp_ms)
            detections = tracked

        events = self.zone_engine.update(detections, source_timestamp_ms)

        landmark_sets: list[LandmarkSet] = []
        gestures = []
        exercise_payload: dict[str, Any] | None = None
        if self.landmark_estimator is not None and self.config.mode in {
            VisionMode.POSE,
            VisionMode.HANDS,
            VisionMode.POSE_HANDS,
        }:
            landmark_sets = self.landmark_estimator.estimate(frame_bgr, source_timestamp_ms)
            if self.config.mode in {VisionMode.HANDS, VisionMode.POSE_HANDS}:
                gestures = gesture_from_sets(landmark_sets)
            if self.exercise_counter is not None:
                pose_sets = [ls for ls in landmark_sets if ls.kind == "pose"]
                if pose_sets:
                    reps = self.exercise_counter.update(pose_sets[0].landmarks, source_timestamp_ms)
                    exercise_payload = {
                        "exercise": self.exercise_counter.exercise,
                        "reps": reps,
                        "left_reps": self.exercise_counter.side_reps["left"],
                        "right_reps": self.exercise_counter.side_reps["right"],
                        "experimental": True,
                    }

        class_counts: dict[str, int] = {}
        for det in detections:
            class_counts[det.label] = class_counts.get(det.label, 0) + 1

        processing_ms = (time.perf_counter() - start) * 1000.0
        metrics.frame_processing_duration_seconds.labels(mode=self.config.mode.value).observe(
            processing_ms / 1000.0
        )
        return ProcessingResult(
            frame_id=frame_id,
            source_timestamp_ms=source_timestamp_ms,
            source_width=int(width),
            source_height=int(height),
            detections=detections,
            events=events,
            landmarks=landmark_sets,
            gestures=gestures,
            inference_ms=round(inference_ms, 3),
            processing_ms=round(processing_ms, 3),
            active_tracks=len(detections),
            unique_tracks=self.tracker.unique_track_count,
            class_counts=class_counts,
            dropped_frames=dropped_frames,
            exercise=exercise_payload,
        )

    def close(self) -> None:
        self.detector.close()
        if self.landmark_estimator is not None:
            self.landmark_estimator.close()
