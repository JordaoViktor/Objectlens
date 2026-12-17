#!/usr/bin/env python3
"""Generate deterministic licensed synthetic fixtures and the small example dataset."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from objectlens.media.video import AnnotatedVideoWriter  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_synthetic_demo_video(path: Path) -> None:
    width, height, fps, frames = 640, 360, 8, 24
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = AnnotatedVideoWriter(path, width=width, height=height, fps=fps)
    try:
        for i in range(frames):
            t = i / (frames - 1)
            frame = np.full((height, width, 3), 32, dtype=np.uint8)
            # subtle background grid for visual orientation
            for gx in range(0, width, 80):
                cv2.line(frame, (gx, 0), (gx, height), (48, 48, 48), 1)
            for gy in range(0, height, 60):
                cv2.line(frame, (0, gy), (width, gy), (48, 48, 48), 1)
            # red person moves left -> right
            px = int((0.05 + 0.8 * t) * width)
            py = int(0.30 * height)
            cv2.rectangle(frame, (px, py), (px + 56, py + 110), (0, 0, 255), -1)
            # green car moves right -> left
            cx = int((0.85 - 0.65 * t) * width)
            cy = int(0.68 * height)
            cv2.rectangle(frame, (cx, cy), (cx + 110, cy + 54), (0, 220, 0), -1)
            # blue bicycle roughly stationary
            bx = int(0.08 * width)
            by = int(0.72 * height)
            cv2.rectangle(frame, (bx, by), (bx + 42, by + 40), (255, 0, 0), -1)
            writer.write(frame)
    finally:
        writer.close()


def make_demo_bus_video(path: Path) -> bool:
    source = ROOT / "datasets" / "fixtures" / "bus.jpg"
    if not source.is_file():
        print("bus.jpg missing; skipping demo-bus.mp4")
        return False
    image = cv2.imread(str(source))
    if image is None:
        return False
    h, w = image.shape[:2]
    out_w, out_h, fps, frames = 480, 640, 8, 16
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = AnnotatedVideoWriter(path, width=out_w, height=out_h, fps=fps)
    try:
        for i in range(frames):
            t = i / max(1, frames - 1)
            crop_w = int(w * 0.78)
            crop_h = int(crop_w * out_h / out_w)
            crop_h = min(crop_h, h)
            max_x = max(0, w - crop_w)
            max_y = max(0, h - crop_h)
            x0 = int(max_x * (0.15 + 0.5 * t))
            y0 = int(max_y * 0.2)
            crop = image[y0 : y0 + crop_h, x0 : x0 + crop_w]
            frame = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
    finally:
        writer.close()
    return True


def make_example_dataset(root: Path) -> None:
    """Create a tiny synthetic YOLO-format dataset split by unique scene id."""
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261217)
    classes = ["person", "car", "bicycle"]
    splits = {"train": 12, "val": 3, "test": 3}
    entries = []
    scene_id = 0
    for split, count in splits.items():
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            scene_id += 1
            width, height = 320, 240
            frame = np.full((height, width, 3), 35 + rng.randint(0, 25), dtype=np.uint8)
            cv2.line(frame, (rng.randint(0, width), 0), (rng.randint(0, width), height), (70, 70, 70), 1)
            lines = []
            n_objects = rng.randint(1, 3)
            for _ in range(n_objects):
                cls_id = rng.randrange(len(classes))
                if cls_id == 0:
                    color = (0, 0, 255)
                    bw, bh = rng.randint(28, 48), rng.randint(64, 100)
                elif cls_id == 1:
                    color = (0, 220, 0)
                    bw, bh = rng.randint(64, 100), rng.randint(34, 52)
                else:
                    color = (255, 0, 0)
                    bw, bh = rng.randint(30, 46), rng.randint(30, 46)
                x1 = rng.randint(4, max(5, width - bw - 4))
                y1 = rng.randint(4, max(5, height - bh - 4))
                cv2.rectangle(frame, (x1, y1), (x1 + bw, y1 + bh), color, -1)
                cx = (x1 + bw / 2) / width
                cy = (y1 + bh / 2) / height
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}")
            name = f"scene_{scene_id:03d}"
            image_path = images_dir / f"{name}.png"
            label_path = labels_dir / f"{name}.txt"
            cv2.imwrite(str(image_path), frame)
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            entries.append({"scene": name, "split": split, "image": str(image_path.relative_to(root))})
    yaml_text = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
        "  1: car\n"
        "  2: bicycle\n"
    )
    (root / "data.yaml").write_text(yaml_text, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "name": "objectlens-synthetic-example",
        "license": "CC0-1.0 (generated by ObjectLens scripts/make_fixtures.py)",
        "description": (
            "Tiny synthetic YOLO-format dataset of colored rectangles. Intended only for "
            "validating dataset checks, training CLI and evaluation plumbing - not for quality claims."
        ),
        "split_strategy": "Each image is a unique generated scene; no frame/scene appears in multiple splits.",
        "seed": 20261217,
        "classes": classes,
        "scenes": entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    fixtures = ROOT / "datasets" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    synthetic = fixtures / "synthetic-demo.mp4"
    make_synthetic_demo_video(synthetic)
    print(f"[ok] {synthetic} ({synthetic.stat().st_size} bytes) sha256={sha256(synthetic)}")
    bus_clip = fixtures / "demo-bus.mp4"
    if make_demo_bus_video(bus_clip):
        print(f"[ok] {bus_clip} ({bus_clip.stat().st_size} bytes) sha256={sha256(bus_clip)}")
    example = ROOT / "datasets" / "example"
    make_example_dataset(example)
    print(f"[ok] example dataset at {example}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
