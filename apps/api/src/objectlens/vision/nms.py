"""Pure NumPy non-maximum suppression and YOLO output decoding."""

from __future__ import annotations

import numpy as np


def nms_indices(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS returning kept indices ordered by descending score."""
    if boxes_xyxy.size == 0:
        return []
    if boxes_xyxy.shape[1] != 4:
        raise ValueError("boxes must be [N, 4] xyxy")
    order = scores.argsort()[::-1]
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float32)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def decode_yolo_output(
    output: np.ndarray,
    *,
    input_size: int,
    confidence_threshold: float,
    iou_threshold: float,
    num_classes: int,
    max_detections: int,
    classes: tuple[int, ...] | None = None,
    has_objectness: bool = False,
    nms_in_graph: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode common YOLO ONNX outputs into pixel xyxy boxes, scores and class ids.

    Supports:
      - [1, 4+nc, N] (YOLOv8/YOLO11 export without NMS)
      - [1, N, 4+nc]
      - [1, N, 6] when nms_in_graph=True: x1,y1,x2,y2,score,class
      - [1, N, 5+nc] with objectness (YOLOv5 style)

    Returns raw boxes in model-input pixel coordinates before clipping.
    """
    arr = np.asarray(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unsupported YOLO output shape: {output.shape}")

    if nms_in_graph:
        if arr.shape[1] < 6:
            raise ValueError("NMS output must have at least 6 columns")
        boxes = arr[:, :4].astype(np.float32)
        scores = arr[:, 4].astype(np.float32)
        cls = arr[:, 5].astype(np.int32)
        mask = scores >= confidence_threshold
        if classes is not None:
            mask &= np.isin(cls, np.asarray(classes))
        boxes, scores, cls = boxes[mask], scores[mask], cls[mask]
        order = np.argsort(-scores)[:max_detections]
        return boxes[order], scores[order], cls[order]

    # Orient to [features, anchors]
    if arr.shape[0] == 4 + num_classes or arr.shape[0] == 5 + num_classes:
        preds = arr.T
    elif arr.shape[1] == 4 + num_classes or arr.shape[1] == 5 + num_classes:
        preds = arr
    elif arr.shape[0] < arr.shape[1] and (arr.shape[0] - 4) in (num_classes, num_classes + 1):
        preds = arr.T
    else:
        raise ValueError(f"cannot infer YOLO layout for shape {output.shape} with {num_classes} classes")

    boxes_cxcywh = preds[:, :4].astype(np.float32)
    if preds.shape[1] == 5 + num_classes or has_objectness:
        obj = preds[:, 4:5].astype(np.float32)
        class_scores = preds[:, 5:].astype(np.float32)
        # Some YOLOv5 exports already multiply obj*cls; using product on raw logits is
        # standard only after sigmoid, so keep documented expectation that outputs are post-sigmoid.
        scores_all = obj * class_scores
    else:
        scores_all = preds[:, 4 : 4 + num_classes].astype(np.float32)

    if scores_all.shape[1] != num_classes:
        raise ValueError(
            f"expected {num_classes} classes, got {scores_all.shape[1]} in output shape {output.shape}"
        )
    cls = np.argmax(scores_all, axis=1).astype(np.int32)
    scores = scores_all[np.arange(scores_all.shape[0]), cls]
    mask = scores >= confidence_threshold
    if classes is not None:
        mask &= np.isin(cls, np.asarray(classes))
    boxes_xyxy = xywh_to_xyxy(boxes_cxcywh[mask])
    scores = scores[mask]
    cls = cls[mask]
    if boxes_xyxy.shape[0] == 0:
        return boxes_xyxy, scores, cls
    keep = nms_indices(boxes_xyxy, scores, iou_threshold)
    keep = keep[:max_detections]
    return boxes_xyxy[keep], scores[keep], cls[keep]
