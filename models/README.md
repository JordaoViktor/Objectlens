# Models

`manifest.json` is the approved model allowlist. Application startup never downloads models.
Use `make models` for official weights (SHA-256 verified) and `make export-onnx` for local ONNX
exports (graph checked and parity-compatible with PyTorch on the fixture, checksum recorded in
`models/local-exports.json`, ignored by git).

## Approved model: yolo11n

- Family: Ultralytics YOLO11n (COCO 80 classes), task detect, input 640×640.
- PyTorch checkpoint: official Ultralytics release `v8.3.0/yolo11n.pt`,
  SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, 5,613,764 bytes.
- License: code and weights AGPL-3.0; ONNX export remains AGPL-3.0.
- ONNX export settings: opset 17, static (batch 1, 3×640×640), no in-graph NMS, fp32, no
  simplification. Output layout `[1, 84, 8400]` decoded by `vision/nms.py` with class-aware NMS.
- Supported runtimes: PyTorch (CPU/MPS/CUDA where available), ONNX Runtime (CPU baseline, optional
  CoreML provider if host reports it).

## Demo model

`demo-synthetic` is a deterministic colour-marker detector (pure red=person, green=car,
blue=bicycle) used only when `DEMO_MODE=true` or `APP_ENV=test`. It is explicitly labelled as
simulated and is never benchmarked or used for quality claims.

## Landmarks

`models/landmarks.json` registers official MediaPipe Tasks float16 assets:
- `pose_landmarker_lite.task` (Apache-2.0)
- `hand_landmarker.task` (Apache-2.0)
Run `make landmarks` to install the optional `landmarks` extra and download checksum-verified
assets. If MediaPipe is unavailable or assets are absent, `/api/v1/capabilities` reports the
unavailable modes and detection continues to work.

## Licensing & trust boundary

- Only entries in the manifest are loadable. Paths must stay inside `MODEL_DIR`; filenames are
  validated as plain filenames; checksums are verified before using weights. ONNX files generated
  locally require a recorded checksum in `models/local-exports.json`.
- Never place untrusted `.pt`/`.onnx` files in the model directory and add them to the manifest.
  Ultralytics `.pt` is a zip/pickle-based checkpoint; the trusted CLI path is intended for official
  or owner-vetted checkpoints only.
