#!/usr/bin/env python3
"""Run measured detector benchmarks and write JSON/CSV reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from objectlens.benchmarks.runner import BenchmarkSpec, execute_benchmark  # noqa: E402
from objectlens.core.config import get_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n")
    parser.add_argument("--runtimes", default="pytorch,onnx")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--fixture", default="datasets/fixtures/bus.jpg")
    parser.add_argument("--out", default=str(ROOT / "docs" / "benchmarks" / "latest.json"))
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    settings = get_settings()
    spec = BenchmarkSpec(
        model_id=args.model,
        runtimes=tuple(r.strip() for r in args.runtimes.split(",") if r.strip()),
        device=args.device,
        frames=args.frames,
        warmup=args.warmup,
        input_size=args.input_size,
        confidence=args.confidence,
        iou=args.iou,
        fixture=args.fixture,
    )
    report = execute_benchmark(settings, spec)
    if args.label:
        report["label"] = args.label
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "runtime_requested", "runtime_actual", "device_actual", "model",
                "mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_fps",
                "cold_start_ms", "outputs_last_frame", "weights_sha256",
            ]
        )
        for run in report["runs"]:
            stats = run["detector_call"]
            writer.writerow(
                [
                    run["runtime_requested"], run["runtime_actual"], run["device_actual"],
                    run["model_id"], stats["mean_ms"], stats["p50_ms"], stats["p95_ms"],
                    stats["p99_ms"], stats["throughput_fps"], run["cold_start_ms"],
                    run["outputs_last_frame"], run["weights_sha256"],
                ]
            )
    print(f"Wrote {out_path} and {csv_path}")
    for run in report["runs"]:
        stats = run["detector_call"]
        print(
            f"{run['runtime_requested']:12s} actual={run['runtime_actual']:14s} "
            f"device={run['device_actual']:6s} mean={stats['mean_ms']}ms "
            f"p95={stats['p95_ms']}ms fps={stats['throughput_fps']} "
            f"outputs={run['outputs_last_frame']}"
        )
    if report.get("parity"):
        print(json.dumps(report["parity"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
