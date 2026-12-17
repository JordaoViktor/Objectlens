from __future__ import annotations

import cv2
import numpy as np

from objectlens.domain.enums import ZoneKind
from objectlens.domain.geometry import ZoneDefinition
from objectlens.domain.session_config import SessionConfig
from objectlens.vision.fake import FakeDetector
from objectlens.vision.pipeline import VisionPipeline


def synthetic_frame(frame_index: int = 0) -> np.ndarray:
    frame = np.full((360, 640, 3), 32, dtype=np.uint8)
    t = (frame_index % 24) / 23
    px = int((0.05 + 0.8 * t) * 640)
    py = int(0.30 * 360)
    cv2.rectangle(frame, (px, py), (px + 56, py + 110), (0, 0, 255), -1)  # person
    cx = int((0.85 - 0.65 * t) * 640)
    cy = int(0.68 * 360)
    cv2.rectangle(frame, (cx, cy), (cx + 110, cy + 54), (0, 220, 0), -1)  # car
    bx, by = int(0.08 * 640), int(0.72 * 360)
    cv2.rectangle(frame, (bx, by), (bx + 42, by + 40), (255, 0, 0), -1)  # bicycle
    return frame


def test_fake_detector_color_segmentation_and_filtering() -> None:
    detector = FakeDetector()
    detector.load()
    detections = detector.detect(synthetic_frame(0), SessionConfig().to_detector_config())
    labels = {d.label for d in detections}
    assert labels == {"person", "car", "bicycle"}
    assert all(0.0 <= d.bbox.x_min < d.bbox.x_max <= 1.0 for d in detections)
    assert detector.detect(np.zeros((100, 100, 3), dtype=np.uint8), SessionConfig().to_detector_config()) == []
    filtered = detector.detect(
        synthetic_frame(0),
        SessionConfig(classes=[1]).to_detector_config(),
    )
    assert [d.label for d in filtered] == ["car"]
    assert detector.detect(synthetic_frame(0), SessionConfig(confidence=0.99).to_detector_config()) == []
    caps = detector.capabilities()
    assert caps.runtime == "fake" and "demo" in (caps.reason or "")
    detector.close()


def test_scripted_fake_detector_and_pipeline_tracking_zones() -> None:
    from objectlens.domain.models import BBox, RawDetection

    script = []
    for step in range(20):
        cx = 0.2 + 0.025 * step
        script.append(
            [
                RawDetection(
                    class_id=0,
                    label="person",
                    confidence=0.95,
                    bbox=BBox(x_min=cx - 0.04, y_min=0.3, x_max=cx + 0.04, y_max=0.6),
                )
            ]
        )
    detector = FakeDetector(scripted=script)
    detector.load()
    zone = ZoneDefinition.create(
        zone_key="z1",
        revision=1,
        kind=ZoneKind.ZONE,
        name="Center",
        points=[(0.4, 0.2), (0.6, 0.2), (0.6, 0.7), (0.4, 0.7)],
    )
    wire = ZoneDefinition.create(
        zone_key="w1",
        revision=1,
        kind=ZoneKind.TRIPWIRE,
        name="Line",
        points=[(0.5, 0.1), (0.5, 0.9)],
    )
    config = SessionConfig(confidence=0.3)
    config = config.model_copy(
        update={
            "zones": config.zones.model_copy(
                update={"hysteresis_frames": 1, "cooldown_ms": 0, "emit_initial_entry": True}
            )
        }
    )
    pipeline = VisionPipeline(detector=detector, config=config, zones=[zone, wire], epoch=1)
    ids = set()
    event_types = []
    for i in range(20):
        result = pipeline.process_frame(synthetic_frame(0), frame_id=i + 1, source_timestamp_ms=i * 100)
        assert result.source_width == 640 and result.source_height == 360
        assert result.active_tracks == 1 and result.unique_tracks == 1
        ids.update(d.track_id for d in result.detections if d.track_id)
        event_types.extend(e.event_type for e in result.events)
        assert result.processing_ms >= 0 and result.inference_ms >= 0
    assert ids == {"1"}
    assert "zone_enter" in event_types
    assert "line_cross" in event_types
    pipeline.close()

    # Landmark-only mode does not run detector; exercise/gesture messages come from estimator.
    from objectlens.domain.models import Landmark, LandmarkSet
    from objectlens.vision.landmarks import FakeLandmarkEstimator

    landmarks = [Landmark(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
    estimator = FakeLandmarkEstimator("pose", frames=[[LandmarkSet(kind="pose", landmarks=landmarks)]])
    pose_config = SessionConfig(mode="pose")
    pipeline2 = VisionPipeline(detector=FakeDetector(), config=pose_config, landmark_estimator=estimator, epoch=1)
    result2 = pipeline2.process_frame(synthetic_frame(0), frame_id=1, source_timestamp_ms=0)
    assert result2.detections == []
    assert len(result2.landmarks) == 1
    pipeline2.close()
