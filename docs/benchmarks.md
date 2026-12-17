# Benchmarks and measured results

## Methodology

- Fixture: `datasets/fixtures/bus.jpg` (810×1080, SHA-256 `c02019c4…bc63`), Ultralytics sample
  under AGPL-3.0 with attribution. Pre-decoded once with OpenCV and repeated in memory; decode time
  is excluded from timed detector calls.
- Model: `yolo11n` PyTorch checkpoint SHA-256 `0ebbc80d…4ee1`; ONNX export SHA-256 `9da35bd8…f5f0`,
  opset 17, static 640, fp32, no NMS in graph.
- Config: input 640, confidence 0.25, IoU 0.50, 5 warmup iterations, 30 timed iterations
  (`time.perf_counter_ns`), PyTorch MPS synchronised with `torch.mps.synchronize()` around timed
  calls. Detector call includes adapter preprocessing + inference + postprocessing/NMS. A separate
  10-iteration pipeline loop adds empty-zone tracker/zone engine wrapping (`pipeline_call`).
- Parity: class-aware greedy IoU≥0.3 matching on the fixture frame; tolerances mean IoU ≥0.75,
  class agreement ≥0.9, max |Δconf| ≤0.25 (documented due to preprocessing interpolation and NMS
  ordering differences between Ultralytics PyTorch path and manual ONNX decode).
- Environment recorded with every report: OS, machine, Python, PyTorch, ONNX Runtime + providers,
  OpenCV, Ultralytics, CPU count, timestamp; model/fixture hashes included.

## Actual measured results — Apple M4 Pro, 2026-12-17

Artifacts: `docs/benchmarks/m4pro-benchmark.json`, `.csv` (CLI `--frames 30 --warmup 5
--runtimes pytorch,onnx,onnx-coreml`). Environment: macOS 27.2.1 arm64, 14 cores, Python 3.12.16,
PyTorch 2.15.0 (MPS available/built), ONNX Runtime 1.32.0 (CoreML, Azure, CPU providers reported),
OpenCV 5.1.0, Ultralytics 8.4.244. Note: AzureExecutionProvider is reported by ONNX Runtime but was
not used; `onnx-coreml` uses CoreMLExecutionProvider + CPU fallback.

| Runtime requested | Actual runtime / device | Mean ms | p50 ms | p95 ms | p99 ms | FPS | Cold start ms | Outputs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| pytorch | pytorch-mps / mps | 8.942 | 8.765 | 10.531 | 11.021 | 111.84 | 2505.86 | 5 |
| onnx | onnx-cpu / cpu | 22.194 | 21.968 | 23.096 | 23.590 | 45.06 | 96.28 | 5 |
| onnx-coreml | onnx-coreml / coreml | 6.654 | 6.654 | 6.938 | 6.956 | 150.28 | 2027.89 | 5 |

Pipeline wrapper (tracker + empty zone engine, 10 frames): PyTorch MPS mean 9.286 ms / p95 10.518
ms / 107.69 FPS; ONNX CPU mean 22.173 ms / p95 22.323 ms / 45.10 FPS; ONNX CoreML mean 6.884 ms /
p95 7.106 ms / 145.26 FPS. Outputs last frame for all: 5 detections (`bus`, 4× `person`).

Parity: PyTorch vs ONNX CPU 5/5 matched, class agreement 1.0, mean IoU 0.9711, min IoU 0.9394,
max |Δconf| 0.225 → **passed**; PyTorch vs ONNX CoreML 5/5, class agreement 1.0, mean IoU 0.9701,
min IoU 0.9378, max |Δconf| 0.2181 → **passed**.

## What these numbers do and do not mean

- These are fixed-fixture detector latency/throughput measurements, **not** end-to-end camera
  latency, not 30 FPS promises and not mAP/accuracy. Camera end-to-end additionally includes
  capture, JPEG encode/transfer, queueing, tracking/zones, overlay; the UI reports input FPS,
  server processed FPS, inference/processing latency and browser-clock E2E estimate separately.
- Earlier ad-hoc shell runs (~11 ms MPS, ~19.5 ms CPU) differed from the 30-iteration report; the
  committed report is the authoritative measured result for this run.
- CoreML cold start is ~2 s; first request after model load may be higher than steady-state.
- ONNX output confidence differs slightly from Ultralytics PyTorch postprocessing even though boxes
  match (IoU ~0.97); tolerance is documented, not hidden. Exact tensor equality is not required.
- CPU numbers from Docker/Linux VM were not benchmarked in this run; CPU baseline is reproducible
  with the Compose path or `make benchmark RUNTIME=onnx RUNTIME_DEVICE=cpu` on native.

## Evaluation metrics

`docs/benchmarks/example-dataset-eval.json` records `make evaluate --model yolo11n` on
`datasets/example` test split: 3 images, 7 GT annotations, 0 predictions, mAP@0.5 = 0.0,
mAP@0.5:0.95 = 0.0. Synthetic colored rectangles are out-of-distribution for COCO-trained YOLO11n;
this zero is reported honestly as plumbing/evaluator verification, not a real model quality result.
No labeled real detection dataset was downloaded/used in this run, so no mAP for real COCO data is
claimed. Tracking metrics (IDF1/HOTA/identity switches) are not computed because no labeled tracking
dataset was available; guidance is in `docs/models.md`/README rather than fabricated numbers.

## Reproducing

```bash
make models
make export-onnx MODEL=yolo11n
make benchmark MODEL=yolo11n RUNTIME=pytorch,onnx,onnx-coreml
# or via API/worker/dashboard: POST /api/v1/benchmarks (see /benchmarks page)
```

The benchmark API creates a `benchmark_runs` row + outbox event; the Celery `benchmarks` queue runs
the same runner and stores the report JSON under `.local/artifacts/benchmarks/` with measured
metrics/environment/fixture hash in the row. `scripts/capture_screenshots.mjs` captures actual UI
screenshots for docs.
