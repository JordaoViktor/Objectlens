from __future__ import annotations

import numpy as np
import pytest

from objectlens.domain.models import BBox
from objectlens.domain.transforms import LetterboxTransform, rotate_bbox_to_original, rotate_image
from objectlens.vision.nms import decode_yolo_output, nms_indices


def test_letterbox_roundtrip_and_clamp() -> None:
    transform = LetterboxTransform.compute(1280, 720, 640)
    assert transform.scale == 0.5
    assert transform.new_width == 640
    assert transform.new_height == 360
    assert transform.pad_y == 140.0
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas = transform.apply(frame)
    assert canvas.shape == (640, 640, 3)
    # A bbox covering the content region maps back to full source width.
    box = transform.invert_xyxy(0, 140, 640, 500)
    assert box.x_min == pytest.approx(0.0, abs=1e-6)
    assert box.x_max == pytest.approx(1.0, abs=1e-6)
    assert box.y_min == pytest.approx(0.0, abs=1e-6)
    assert box.y_max == pytest.approx(1.0, abs=1e-6)
    # Out-of-content coords clamp safely.
    clamped = transform.invert_xyxy(-50, -50, 900, 900)
    assert clamped.x_min == 0.0 and clamped.y_min == 0.0
    assert clamped.x_max == 1.0 and clamped.y_max == 1.0
    with pytest.raises(ValueError):
        LetterboxTransform.compute(0, 100, 640)


def test_rotation_helpers() -> None:
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    rotated = rotate_image(image, 90)
    assert rotated.shape == (3, 2, 3)
    assert np.array_equal(rotate_image(rotated, 270), image)
    with pytest.raises(ValueError):
        rotate_image(image, 45)
    bbox = BBox(x_min=0.1, y_min=0.2, x_max=0.4, y_max=0.6)
    rotated_bbox = rotate_bbox_to_original(bbox, 90)
    back = rotate_bbox_to_original(rotated_bbox, 270)
    assert back.x_min == pytest.approx(bbox.x_min)
    assert back.y_min == pytest.approx(bbox.y_min)
    assert back.x_max == pytest.approx(bbox.x_max)
    assert back.y_max == pytest.approx(bbox.y_max)


def test_nms_and_yolo_decoding() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    assert nms_indices(boxes, scores, 0.5) == [0, 2]
    assert nms_indices(np.zeros((0, 4)), np.zeros(0), 0.5) == []
    with pytest.raises(ValueError):
        nms_indices(np.zeros((1, 3)), np.ones(1), 0.5)

    # YOLOv8/YOLO11 layout [1, 4+nc, N] without in-graph NMS.
    num_classes = 3
    anchors = 5
    pred = np.zeros((1, 4 + num_classes, anchors), dtype=np.float32)
    # One strong person at center (100,100), w=40,h=80 -> xyxy 80,60,120,140
    pred[0, :4, 0] = [100, 100, 40, 80]
    pred[0, 4, 0] = 0.9
    # Duplicate overlapping lower confidence
    pred[0, :4, 1] = [101, 100, 40, 80]
    pred[0, 5, 1] = 0.6
    # A car elsewhere
    pred[0, :4, 2] = [300, 200, 50, 40]
    pred[0, 5, 2] = 0.8
    boxes_out, scores_out, cls_out = decode_yolo_output(
        pred,
        input_size=640,
        confidence_threshold=0.4,
        iou_threshold=0.5,
        num_classes=num_classes,
        max_detections=10,
    )
    assert len(scores_out) == 2
    assert cls_out.tolist() == [0, 1]
    assert scores_out.tolist() == pytest.approx([0.9, 0.8])
    assert boxes_out[0].tolist() == pytest.approx([80, 60, 120, 140])

    # Class filtering and max detections.
    _boxes_f, scores_f, cls_f = decode_yolo_output(
        pred,
        input_size=640,
        confidence_threshold=0.4,
        iou_threshold=0.5,
        num_classes=num_classes,
        max_detections=1,
        classes=(1,),
    )
    assert len(scores_f) == 1 and cls_f.tolist() == [1]
    # NMS-in-graph mode [1, N, 6]
    nms_out = np.array([[[10, 10, 20, 20, 0.9, 2], [30, 30, 40, 40, 0.2, 0]]], dtype=np.float32)
    _b2, s2, c2 = decode_yolo_output(
        nms_out,
        input_size=640,
        confidence_threshold=0.4,
        iou_threshold=0.5,
        num_classes=num_classes,
        max_detections=10,
        nms_in_graph=True,
    )
    assert s2.tolist() == pytest.approx([0.9]) and c2.tolist() == [2]
    with pytest.raises(ValueError):
        decode_yolo_output(
            np.zeros((1, 2, 2)),
            input_size=640,
            confidence_threshold=0.4,
            iou_threshold=0.5,
            num_classes=num_classes,
            max_detections=10,
        )
