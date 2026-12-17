"""Small documented YOLO-format detection evaluator (precision, recall, mAP)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from objectlens.domain.models import BBox, RawDetection


@dataclass(frozen=True)
class GroundTruth:
    class_id: int
    bbox: BBox


def load_yolo_labels(label_path: Path, image_width: int, image_height: int) -> list[GroundTruth]:
    if not label_path.is_file():
        return []
    out: list[GroundTruth] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = (float(p) for p in parts[1:])
        if not all(np.isfinite([cx, cy, w, h])) or w <= 0 or h <= 0:
            continue
        x1 = max(0.0, cx - w / 2.0)
        y1 = max(0.0, cy - h / 2.0)
        x2 = min(1.0, cx + w / 2.0)
        y2 = min(1.0, cy + h / 2.0)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(GroundTruth(class_id=cls_id, bbox=BBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2)))
    return out


def _iou(a: BBox, b: BBox) -> float:
    return a.iou(b)


def _ap_from_pr(precisions: np.ndarray, recalls: np.ndarray) -> float:
    """101-point interpolated AP (VOC/COCO-style)."""
    if precisions.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        idx = int(np.searchsorted(mrec, t, side="left"))
        if idx < len(mpre):
            ap += float(mpre[idx])
    return ap / 101.0


def evaluate_detections(
    predictions: list[list[RawDetection]],
    ground_truths: list[list[GroundTruth]],
    *,
    class_names: list[str],
    image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute precision, recall, mAP@0.5 and mAP@0.5:0.95 per class.

    Predictions must be normalized BBoxes; ground truths use YOLO normalized xywh converted
    on load. Matching is per-class greedy by highest-confidence prediction with IoU >= threshold.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground truths must have the same length")
    iou_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    classes_present = sorted(
        {gt.class_id for gts in ground_truths for gt in gts}
        | {pred.class_id for preds in predictions for pred in preds}
    )
    per_class: dict[str, Any] = {}
    ap50_list: list[float] = []
    ap_all_list: list[float] = []
    for cls_id in classes_present:
        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        n_gt = sum(1 for gts in ground_truths for gt in gts if gt.class_id == cls_id)
        ap_by_thr: list[float] = []
        precision_at_05 = 0.0
        recall_at_05 = 0.0
        for thr in iou_thresholds:
            records: list[tuple[float, int, bool]] = []
            matched: list[set[int]] = [set() for _ in ground_truths]
            for img_idx, preds in enumerate(predictions):
                cls_preds = [p for p in preds if p.class_id == cls_id]
                cls_preds.sort(key=lambda p: p.confidence, reverse=True)
                for pred in cls_preds:
                    best_gt = -1
                    best_iou = 0.0
                    for gt_idx, gt in enumerate(ground_truths[img_idx]):
                        if gt.class_id != cls_id or gt_idx in matched[img_idx]:
                            continue
                        iou = _iou(pred.bbox, gt.bbox)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt = gt_idx
                    is_tp = best_gt >= 0 and best_iou >= thr
                    if is_tp:
                        matched[img_idx].add(best_gt)
                    records.append((pred.confidence, img_idx, is_tp))
            records.sort(key=lambda r: r[0], reverse=True)
            tp = np.cumsum([1 if r[2] else 0 for r in records])
            fp = np.cumsum([0 if r[2] else 1 for r in records])
            if n_gt == 0:
                ap_by_thr.append(0.0)
                continue
            recalls = tp / n_gt if len(tp) else np.array([])
            precisions = tp / np.maximum(tp + fp, 1)
            ap = _ap_from_pr(precisions.astype(float), recalls.astype(float))
            ap_by_thr.append(ap)
            if thr == 0.5:
                precision_at_05 = float(precisions[-1]) if len(precisions) else 0.0
                recall_at_05 = float(recalls[-1]) if len(recalls) else 0.0
        per_class[name] = {
            "support": n_gt,
            "precision_at_0_5": round(precision_at_05, 4),
            "recall_at_0_5": round(recall_at_05, 4),
            "ap_0_5": round(ap_by_thr[0], 4),
            "ap_0_5_0_95": round(float(np.mean(ap_by_thr)), 4),
        }
        if n_gt > 0:
            ap50_list.append(ap_by_thr[0])
            ap_all_list.append(float(np.mean(ap_by_thr)))
    return {
        "images": len(predictions),
        "classes": per_class,
        "map_0_5": round(float(np.mean(ap50_list)), 4) if ap50_list else None,
        "map_0_5_0_95": round(float(np.mean(ap_all_list)), 4) if ap_all_list else None,
        "total_gt": sum(len(g) for g in ground_truths),
        "total_predictions": sum(len(p) for p in predictions),
        "evaluator": (
            "ObjectLens greedy per-class matching, 101-point interpolated AP, IoU thresholds 0.50:0.95 step 0.05"
        ),
        "limitations": "No crowd/ignore flags; predictions must come from one documented confidence threshold.",
    }
