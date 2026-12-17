# Models, runtimes, export and evaluation

## Model manifest (`models/manifest.json`)

| Field | `yolo11n` |
|---|---|
| id / family / task | `yolo11n` / `ultralytics-yolo` / `detect` |
| labels | COCO 80 classes (class id -> name, versioned in manifest; weights names validated at load) |
| input size | 640×640 (letterboxed internally by Ultralytics; manual letterbox for ONNX) |
| PyTorch artifact | official `v8.3.0/yolo11n.pt`, SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, 5,613,764 bytes |
| license | code & weights AGPL-3.0 (`docs/decisions/0001-model-licensing.md`) |
| ONNX export | local from approved PyTorch checkpoint: opset 17, static [1,3,640,640], fp32, no simplify, no in-graph NMS; output `[1,84,8400]`; checksum recorded in `models/local-exports.json` (current local export SHA-256 `9da35bd857ebe5383414b81bcc388178b9981dbb0b018d868068f1b8d9fcf5f0`, export 974.66 ms) |
| runtimes | `pytorch` (CPU/MPS/CUDA where available), `onnx` (CPUExecutionProvider baseline), `onnx-coreml` (CoreMLExecutionProvider when reported available) |
| benchmark status | measured on Apple M4 Pro; see `docs/benchmarks.md` |

`demo-synthetic` (family `fake`, status `demo-only`) is only available when `DEMO_MODE=true` or
`APP_ENV=test`; it detects pure colour rectangles for the synthetic demo/fixtures and is never
benchmarked or used for quality claims.

## Detector adapter details

- **PyTorch (`TorchYoloDetector`)**: resolves/verifies checkpoint; environment `YOLO_OFFLINE=true`
  to avoid update/network behavior; validates `model.names` equals manifest labels; loads model;
  runs a 320×320 smoke inference on selected device (`auto` picks MPS only if `torch.backends.mps`
  available, and falls back to CPU with logged reason if smoke fails); warmup at input size;
  inference inside `torch.inference_mode()`, `half=False`, `max_det`, classes, conf, iou; MPS
  synchronized after inference so timing is real; boxes returned by Ultralytics are mapped from
  source pixels to normalized bboxes with clamp/finite checks.
- **ONNX (`OnnxDetector`)**: resolves/verifies ONNX artifact (manifest SHA or local export
  registry); provider probe: CPU baseline; `onnx-coreml` requests CoreML with CPU fallback, smoke
  run verifies actual inference (fallback reason reported if CoreML fails); own letterbox (BGR->RGB,
  /255, NCHW) with precise inverse transform; raw output decoding supports `[1,4+nc,N]`,
  `[1,N,4+nc]` and in-graph NMS `[1,N,6]`, class filtering, confidence/IoU/max detections, greedy
  NMS in NumPy; rejects non-finite and out-of-range ids. `input_size` must match static ONNX input.
- **Fake (`FakeDetector`)**: colour segmentation or scripted detections for tests/explicit demo; no
  model quality claims.
- No untrusted `.pt`/`.onnx`/Python modules/remote URLs; loading is startup/on-demand with explicit
  allowlist and warmup; one detector context per live session/offline job; close on stop/finish.

## Export (`make export-onnx MODEL=yolo11n`)

`scripts/export_onnx.py` runs Ultralytics ONNX export with pinned settings, copies output into
`MODEL_DIR/yolo11n.onnx` (0600), validates graph with `onnx.checker`, runs both PyTorch CPU and
ONNX CPU on `datasets/fixtures/bus.jpg` (conf 0.25, IoU 0.5) and records parity + checksum in
`models/local-exports.json`. Observed: 5/5 detections matched, class agreement 1.0, mean IoU
0.9711, min IoU 0.9394, max confidence difference 0.225 (adapter preprocessing interpolation/NMS
ordering differences; documented tolerance `max_confidence_diff <= 0.25`, mean IoU >= 0.75,
class agreement >= 0.9). No in-graph NMS is used; NMS happens in our decoder for both paths.

## Evaluation (`make evaluate MODEL=... DATASET=...`)

`benchmarks/evaluation.py` implements per-class greedy matching by descending confidence, IoU
thresholds 0.50:0.95 step 0.05, 101-point interpolated AP, precision/recall at 0.5, per-class
support, and documents its limitations (no crowd/ignore flags; fixed confidence threshold). It is
used by `scripts/evaluate.py` with a detector adapter (PyTorch or ONNX) on a YOLO-format split.
Actual evaluation on `datasets/example` synthetic rectangles: mAP@0.5 = 0.0 and mAP@0.5:0.95 = 0.0
with 0 predictions (yolo11n is trained on real COCO objects, not synthetic rectangles; 7 GT
annotations). This is an honest zero, not a claim about COCO performance. Evaluator correctness is
covered by unit tests on synthetic perfect/imperfect predictions.

## Dataset validation and training workflow

- `make dataset-check DATASET=datasets/example/data.yaml` validates YAML, class names, normalized
  labels, class bounds, image/label pairing, manifest/license presence and duplicate-content split
  leakage. Example result: 12/3/3 train/val/test images, 24/7/7 annotations, CC0-1.0 license, no
  leakage.
- `make train DATASET=... MODEL=yolo11n EPOCHS=... IMGSZ=...` validates dataset, resolves approved
  PyTorch checkpoint (checksum verified), selects MPS if available else CPU, uses deterministic
  seed, `workers=0` default, writes `runs/train/<name>/experiment.json` with dataset validation,
  config, environment, timing, status (completed/interrupted/failed), checkpoint path + SHA-256 and
  Ultralytics metrics if present. CLI-only — no public train endpoint. Interrupt (Ctrl+C) saves an
  `interrupted` manifest.
- Dataset licensing/attribution: use only licensed datasets; commit `manifest.json` with license,
  provenance, split-by-scene policy. Example dataset is CC0 synthetic; not for quality claims.
- `docs/verification.md` records whether the training smoke was executed; full real-dataset
  training/test evaluation is not claimed.

## MediaPipe landmarks (optional)

`models/landmarks.json` pins official Google MediaPipe Tasks assets:
`pose_landmarker_lite.task` SHA-256 `59929e1d…574a` and `hand_landmarker.task` SHA-256
`fbc2a300…cde1` (Apache-2.0). `make landmarks` installs the optional extra and downloads/verifies
assets. `MediaPipeEstimator` runs Tasks VIDEO mode with `detect_for_video` and strictly increasing
timestamps, outputs normalized landmarks with visibility/presence and handedness/score. Gestures
are rule-based open palm/closed fist from finger extension heuristics. The exercise counter computes
joint angles via dot product (clamped cosine) with extended/flexed thresholds, minimum state
duration and per-side state machine for `biceps_curl` (shoulder-elbow-wrist) and optional `squat`
(hip-knee-ankle). Experimental only — not medical advice or biometric identity recognition.
