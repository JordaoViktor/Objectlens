from __future__ import annotations

from pathlib import Path

import pytest

from objectlens.benchmarks.evaluation import GroundTruth, evaluate_detections
from objectlens.benchmarks.runner import _match_detections, _stats
from objectlens.domain.models import BBox, RawDetection
from objectlens.training.dataset import validate_dataset


def pred(cls: int, box: tuple[float, float, float, float], conf: float = 0.9) -> RawDetection:
    return RawDetection(
        class_id=cls,
        label=str(cls),
        confidence=conf,
        bbox=BBox(x_min=box[0], y_min=box[1], x_max=box[2], y_max=box[3]),
    )


def test_detection_evaluator_perfect_and_imperfect() -> None:
    gts = [[GroundTruth(0, BBox(x_min=0.1, y_min=0.1, x_max=0.3, y_max=0.3))]]
    perfect = evaluate_detections([[pred(0, (0.1, 0.1, 0.3, 0.3))]], gts, class_names=["person", "car"])
    assert perfect["map_0_5"] == 1.0
    assert perfect["map_0_5_0_95"] == 1.0
    assert perfect["classes"]["person"]["support"] == 1
    imperfect = evaluate_detections([[pred(0, (0.5, 0.5, 0.7, 0.7))]], gts, class_names=["person"])
    assert imperfect["map_0_5"] == 0.0
    assert imperfect["classes"]["person"]["recall_at_0_5"] == 0.0
    empty = evaluate_detections(
        [[]], [[GroundTruth(1, BBox(x_min=0.1, y_min=0.1, x_max=0.2, y_max=0.2))]], class_names=["person", "car"]
    )
    assert empty["map_0_5"] == 0.0
    no_classes = evaluate_detections([[pred(0, (0.1, 0.1, 0.2, 0.2))]], [[]], class_names=["person"])
    assert no_classes["map_0_5"] is None
    assert empty["classes"]["car"]["support"] == 1
    with pytest.raises(ValueError):
        evaluate_detections([], [[]], class_names=["person"])


def test_benchmark_stats_and_parity() -> None:
    stats = _stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["count"] == 5
    assert stats["mean_ms"] == 30.0
    assert stats["p50_ms"] == 30.0
    assert stats["p95_ms"] == 50.0
    assert stats["p99_ms"] == 50.0
    assert stats["throughput_fps"] == pytest.approx(33.33)
    empty = _stats([])
    assert empty["mean_ms"] is None
    ref = [pred(0, (0.1, 0.1, 0.3, 0.3), 0.9), pred(1, (0.5, 0.5, 0.7, 0.7), 0.8)]
    cand = [pred(0, (0.105, 0.1, 0.305, 0.3), 0.88), pred(1, (0.5, 0.5, 0.7, 0.7), 0.81)]
    parity = _match_detections(ref, cand)
    assert parity["matched_count"] == 2
    assert parity["class_agreement"] == 1.0
    assert parity["mean_iou"] > 0.9
    assert parity["max_confidence_diff"] == pytest.approx(0.02, abs=1e-6)


def test_example_dataset_validates_and_detects_leakage(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[4] / "datasets" / "example"
    result = validate_dataset(root / "data.yaml")
    assert result["ok"] is True
    assert result["splits"] == {"train": 12, "val": 3, "test": 3}
    assert result["license"].startswith("CC0")
    # Create a tiny dataset with a duplicate image across splits and a malformed label.
    ds = tmp_path / "ds"
    (ds / "images" / "train").mkdir(parents=True)
    (ds / "images" / "val").mkdir(parents=True)
    (ds / "labels" / "train").mkdir(parents=True)
    (ds / "labels" / "val").mkdir(parents=True)
    import cv2
    import numpy as np

    img = np.zeros((20, 20, 3), dtype=np.uint8)
    cv2.imwrite(str(ds / "images" / "train" / "a.png"), img)
    cv2.imwrite(str(ds / "images" / "val" / "b.png"), img)  # duplicate content across splits
    (ds / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (ds / "labels" / "val" / "b.txt").write_text("5 0.5 0.5 0.2 0.2\nbad line\n", encoding="utf-8")
    (ds / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: person\n", encoding="utf-8"
    )
    bad = validate_dataset(ds / "data.yaml")
    assert not bad["ok"]
    assert bad["split_leakage_detected"] is True
    assert any("class id 5" in e for e in bad["errors"])
    assert any("missing label" in w or "manifest" in w for w in bad["warnings"])
