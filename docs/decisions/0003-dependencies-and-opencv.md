# ADR 0003 — Dependencies, Python version and OpenCV wheel resolution

- **Status:** Accepted
- **Date:** 2026-12-17

## Decision

- Python **3.12.16** selected (verified arm64 wheels for torch 2.15.0, torchvision 0.29.2,
  onnxruntime 1.32.0, opencv-python 5.1.0, av 19.1.0, aiortc 1.17.2, mediapipe 1.4.0 on macOS;
  Linux CPU wheels resolved in `apps/api/uv.lock`).
- Base dependencies include `opencv-python==5.1.0.95` (used by Ultralytics).
- MediaPipe Tasks are optional (`uv sync --extra landmarks` / `make landmarks`) because MediaPipe
  pulls `opencv-contrib-python==5.1.0.95` alongside `opencv-python`. Both distributions share the
  `cv2/` package directory. `make landmarks` runs `uv pip install --force-reinstall --no-deps
  opencv-contrib-python` after sync so the contrib build's files are the ones present; `cv2`
  reports 5.1.0 and MediaPipe initialises. Do **not** uninstall `opencv-python` after installing
  contrib without reinstalling contrib — pip removal deletes shared `cv2/` files (observed during
  verification).
- If MediaPipe/wheels are incompatible or unavailable on a platform, the baseline detection app
  still runs; `/capabilities` reports `mediapipe_installed=false` and available landmark modes;
  landmark estimator build raises a clear capability error if mode requires unavailable assets.
- One OpenCV variant per installed environment in practice: base uses `opencv-python`; landmarks
  extra follows the contrib reinstall procedure above. No `opencv-python-headless` is added.
- Node 24.22.2 with pnpm 12.29.0 was used; CI uses Node 22 + pnpm 12.29.0 (lockfile committed).
  TypeScript 5.9.3 is pinned rather than the newest 7.x for Next.js/tooling compatibility.
- PyAV and OpenCV bundle FFmpeg shared libraries; on macOS both load and emit a duplicate
  `libavdevice` class warning at import time (`AVFFrameReceiver`/`AVFAudioReceiver`). It does not
  break decoding/encoding in tests; documented as a known local-import warning. In containers the
  system FFmpeg is installed for ffprobe.
- Next.js 15.5.31 + React 19.1.0 + Tailwind 3.4.19 chosen for stable App Router + shadcn-style
  component conventions; Vitest 3.2.7, Testing Library 16.3.3, Playwright 1.66.0.

## Pinning

`apps/api/uv.lock` and `pnpm-lock.yaml` are committed. `uv sync --locked`/`--frozen` and
`pnpm install --frozen-lockfile` are used in CI. Model and landmark assets are pinned in
`models/manifest.json` and `models/landmarks.json` with SHA-256 and license metadata.
