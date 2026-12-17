"""YOLO-format dataset validation with split leakage detection."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_split(root: Path, value: str) -> list[Path]:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.is_file():
        if candidate.suffix.lower() == ".txt":
            lines = [line.strip() for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
            paths = []
            for line in lines:
                p = Path(line)
                paths.append(p if p.is_absolute() else candidate.parent / p)
            return paths
        if candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return [candidate]
        return []
    if candidate.is_dir():
        return sorted(p for p in candidate.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return []


def _label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def validate_dataset(data_yaml: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not data_yaml.is_file():
        return {"ok": False, "errors": [f"data yaml not found: {data_yaml}"], "warnings": []}
    try:
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "errors": [f"invalid YAML: {exc}"], "warnings": []}
    if not isinstance(data, dict):
        return {"ok": False, "errors": ["data.yaml must be a mapping"], "warnings": []}
    root_value = data.get("path", ".")
    root = Path(str(root_value))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    names_raw = data.get("names")
    names: list[str] = []
    if isinstance(names_raw, dict):
        try:
            names = [str(names_raw[i]) for i in sorted(names_raw, key=int)]
        except Exception:
            errors.append("names mapping keys must be contiguous integers from 0")
    elif isinstance(names_raw, list):
        names = [str(n) for n in names_raw]
    else:
        errors.append("names must be a list or mapping")
    if not names:
        errors.append("dataset must define at least one class")
    split_values: dict[str, str] = {}
    for split in ("train", "val", "test"):
        if data.get(split):
            split_values[split] = str(data[split])
    if "train" not in split_values or "val" not in split_values:
        errors.append("dataset must define train and val splits")

    counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    leakage: list[str] = []
    class_support: Counter[str] = Counter()
    for split, value in split_values.items():
        images = _resolve_split(root, value)
        counts[split] = len(images)
        annotations = 0
        if not images:
            errors.append(f"split {split!r} has no readable images")
        for image_path in images:
            if not image_path.is_file():
                errors.append(f"missing image: {image_path}")
                continue
            digest = _sha256(image_path)
            if digest in hashes and hashes[digest] != split:
                leakage.append(f"duplicate image content in {hashes[digest]} and {split}: {image_path.name}")
            hashes.setdefault(digest, split)
            label_path = _label_path_for(image_path)
            if not label_path.is_file():
                warnings.append(f"missing label file (treated as background): {image_path.name}")
                continue
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    errors.append(f"{label_path.name}:{line_no} expected 5 values")
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    errors.append(f"{label_path.name}:{line_no} non-numeric values")
                    continue
                if not 0 <= cls_id < len(names):
                    errors.append(f"{label_path.name}:{line_no} class id {cls_id} out of range")
                if any(not 0.0 <= c <= 1.0 for c in coords):
                    errors.append(f"{label_path.name}:{line_no} coordinates must be normalized")
                if coords[2] <= 0 or coords[3] <= 0:
                    errors.append(f"{label_path.name}:{line_no} width/height must be positive")
                annotations += 1
                class_support[names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)] += 1
        label_counts[split] = annotations
    if leakage:
        errors.extend(leakage)
    manifest_path = data_yaml.parent / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            import json

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            warnings.append("manifest.json exists but could not be parsed")
    else:
        warnings.append("no manifest.json with dataset license/attribution found")
    return {
        "ok": not errors,
        "dataset": str(data_yaml),
        "root": str(root),
        "classes": names,
        "splits": counts,
        "annotations_per_split": label_counts,
        "class_support": dict(class_support),
        "license": manifest.get("license"),
        "split_leakage_detected": bool(leakage),
        "errors": errors,
        "warnings": warnings,
    }
