# Verification log

Date: 2026-12-17 (local time) · Environment: Apple M4 Pro (arm64, 14 cores), macOS 27.2.1
(platform string `macOS-27.2.1-arm64-arm-64bit`), Python 3.12.16, uv 0.13.16, Node 24.22.2,
pnpm 12.29.0, Docker 28.3.0, FFmpeg/ffprobe 8.1, PostgreSQL 16 (Compose + Testcontainers),
Redis 7 (Compose + Testcontainers). Native inference used PyTorch 2.15.0 MPS + ONNX Runtime 1.32.0
(CoreML/CPU); OpenCV 5.1.0; Ultralytics 8.4.244.

## Automated checks actually executed

| Command | Actual result |
|---|---|
| `make lint` | Passed: Ruff format check (`87 files already formatted`), Ruff lint (`All checks passed!`), ESLint (`eslint .` clean). |
| `make typecheck` | Passed: mypy strict `Success: no issues found in 68 source files`; `tsc --noEmit` clean. |
| `make test` (unit + contract + fast fake-mode vision; no Docker) | **49 passed, 3 deselected** (real-model opt-in tests) in 1.78s. Includes geometry/zones/tripwire finite-line logic, letterbox/NMS/YOLO decode, tracker crossing/occlusion/low-conf/class isolation, frame protocol malformed/oversized/version mismatch, exercise/gesture state machines, config/state transitions, storage traversal/permissions, bounded live runtime mailbox ordering/drop/decode error recovery, evaluator math, dataset leakage, OpenAPI snapshot/required routes/error/WS JSON Schema, manifest checksum/path trust, fake detector gating. |
| `make test-vision` | Included in `make test`; `tests/vision/test_vision.py` **4 passed** (manifest/license fields, traversal/checksum refusal, fake gating, capability provider honesty). |
| `make test-integration` (Testcontainers PostgreSQL 16 + Redis 7) | **23 passed** (17 integration + 6 security) in 9.39s. Covers auth/CSRF/rate limit, session lifecycle/config revisions/capacity, ownership isolation between two users, zone revisions, live WS detections/tracking/zones/events/analytics/export, protocol errors/heartbeat/reconnect guards, two-session isolation/no track leakage, offline upload validation, job success/duplicate-delivery idempotency/opt-in annotated export/artifact downloads/delete, queued+running cancellation cleanup, outbox retry/backoff, stale lease requeue/fail, retention cleanup, empty-DB migration upgrade→downgrade→upgrade, unauthorized REST/WS/RTC/jobs/artifacts, bad WS Origin, token revocation, upload/body limits, metrics protection, log redaction. |
| `make test-real-models` (opt-in local weights) | **3 passed**: real `yolo11n.pt` PyTorch detector (MPS auto-selected, 5 detections incl. bus/person), PyTorch↔ONNX CPU parity & checksum, real benchmark report manifest fields. |
| `pnpm --filter @objectlens/web test` | **14 passed** (3 files): overlay content-rect letterbox, mirror-x-once box/point mapping, pointer inversion/black-bar rejection, frame header network byte order/capture sizing, Zod WS contracts (valid/invalid/version mismatch), UI primitives/switch/synthetic scene. |
| `pnpm --filter @objectlens/web build` | Production Next.js build succeeded (11 routes, type/lint check passed). |
| Playwright chromium project | **6 passed** (8.7s): demo live stream + pause/resume + zone draw/save + demo zones + line_cross/zone_enter events + session history event table + CSV download + delete; camera permission denied UX with no false active state; fake camera stream with explicit demo model (no weights); mobile layout; video upload/queue/progress/SUCCEEDED/artifacts/report JSON download/cancel/delete; benchmark run + parity display. |
| Playwright mobile-chromium project | **1 passed** (mobile live/settings layout, no horizontal overflow). |
| `make migrate` / `make models` / `make dataset-check` | Executed targets successfully; migrations applied; `yolo11n.pt` verified present; example dataset valid (12/3/3, license CC0, no leakage). |
| `docker compose --profile cpu config --quiet` | Compose configuration valid (API/worker/web CPU profile + observability). |

### Actual local model / fixture outputs

- Model download (`scripts/download_models.py`): `yolo11n.pt` checksum
  `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` (5,613,764 bytes) verified.
- ONNX export (`scripts/export_onnx.py --model yolo11n`): opset 17, static 640, fp32, no NMS;
  export 974.66 ms; graph checked (`onnx.checker`); file 10.2 MB; SHA-256
  `9da35bd857ebe5383414b81bcc388178b9981dbb0b018d868068f1b8d9fcf5f0`; parity 5/5, class agreement
  1.0, mean IoU 0.9711, min IoU 0.9394, max |Δconf| 0.225 → passed; recorded in
  `models/local-exports.json`.
- Benchmark (`docs/benchmarks/m4pro-benchmark.json`, 30 frames/warmup 5, fixture bus.jpg):
  PyTorch MPS mean 8.942 ms / p95 10.531 ms / 111.84 FPS / cold 2505.86 ms; ONNX CPU mean 22.194 ms
  / p95 23.096 ms / 45.06 FPS / cold 96.28 ms; ONNX CoreML mean 6.654 ms / p95 6.938 ms / 150.28
  FPS / cold 2027.89 ms. Both parity comparisons passed.
- Evaluation (`make evaluate`, synthetic example dataset test split): 3 images, 7 GT, 0
  predictions, mAP@0.5 = 0.0, mAP@0.5:0.95 = 0.0. Honest out-of-distribution result; evaluator
  verified separately with synthetic predicted boxes (unit tests).
- Training smoke (`make train EPOCHS=1 IMGSZ=160 BATCH=4 NAME=smoke`): completed in 13.55 s on
  PyTorch MPS, deterministic seed 42, checkpoint `runs/train/smoke/weights/best.pt` SHA-256
  `3b7dddb2df8e35d049b1c12597a64401e991123f1d5ab770ba9bb85ff9b34f81`; Ultralytics synthetic-dataset
  validation metrics: precision 0.746, recall 0.222, mAP50 0.274, mAP50-95 0.047 (1 epoch on 12
  synthetic shape images; not a quality claim). First attempt failed because Ultralytics resolved
  `path: .` relative to cwd; fixed by writing a resolved absolute `data.resolved.yaml` next to the
  experiment manifest before training.
- MediaPipe smoke (earlier run with `make landmarks` extra installed, official asset checksums
  verified): pose estimator returned 1 pose set on `datasets/fixtures/bus.jpg`; hands returned 0
  sets (no hand in photo); pose+hands returned 1 pose set. Optional extra is not installed in the
  final base .venv; `make landmarks` reproduces it. Synthetic gesture and exercise state-machine
  tests pass (unit suite).

### Live stress test (10 minutes)

See `docs/benchmarks/live-stress-10min.json` (actual output) and summary below. Command:
`STRESS_EMAIL=... STRESS_PASSWORD=... API_URL=http://127.0.0.1:18010 python scripts/stress_live.py --duration 600 --fps 8 --pid <api_pid> --out docs/benchmarks/live-stress-10min.json`.

**Actual result** (`docs/benchmarks/live-stress-10min.json`, 600.03 s, 8 target FPS, WS JPEG,
synthetic demo scene + deterministic fake detector): **4,800 frames sent, 4,800 detections
messages received (delivery ratio 1.0), 0 dropped frames, 0 errors, processed FPS steady at 8.0**,
mean inference 3.168 ms / processing 3.602 ms (fake detector; this exercises the real WS framing,
decode bounds, mailbox/thread, tracking, zone engine and persistence writer path, not real-model
latency). API RSS samples every 10 s: first 334,320 KiB, max 338,976 KiB, min 186,144 KiB, last
195,824 KiB (growth first→last −138,496 KiB; no unbounded growth; transient peak ~339 MiB,
post-run lower due to Python/allocator release). Stop returned HTTP 200. Bounded mailbox was not
overwhelmed because the client honored one outstanding frame credit at 8 FPS; the mailbox
overwrite/stale-drop path is additionally verified by deterministic unit tests.

### Dependency / supply-chain checks (local)

- `uv export --frozen --no-dev --no-hashes --no-emit-project` + `uvx --python 3.12 pip-audit -r ...`:
  **No known vulnerabilities found** in runtime Python dependencies.
- `pnpm audit`: initially found advisories in Zod 3, Vitest 3/tinypool, PostCSS transitive via Next.
  Remediated by upgrading `zod` 3.25.76 → **4.6.7** (adapted `z.record` calls and re-verified
  typecheck/tests/E2E), `vitest` 3.2.7 → **4.1.12**, and pinning PostCSS **8.5.35** / tinypool
  **2.2.0** via pnpm overrides. Remaining audit: **1 moderate** `glob <=14.0.5` pulled only by
  ESLint 8's dev/file-cache chain (`rimraf > glob`), not shipped in runtime; triaged as dev-tooling
  only (would upgrade ESLint to 9 flat config to eliminate; deferred, documented).
- `gitleaks detect --source .` on committed tree: 1 commit scanned, **no leaks found**; working-tree
  scan (`--no-git`) of `apps/api/src`, `apps/web/app` and `scripts`: **no leaks found**. `.env` /
  `.local` are gitignored and untracked; `.env.example` contains placeholders only.
- GitHub Actions workflow `.github/workflows/ci.yml` committed; **not executed remotely** (no push
  authorized). Local equivalents above passed.

## Unverified / manual verification checklist

1. **Physical webcam on M4 Pro (Chrome/Safari):** open `http://localhost:<WEB_PORT>/live`, grant
   camera permission, select Front/Rear, start with `yolo11n`; confirm live boxes align with preview
   (including mirror + letterbox), runtime shows `pytorch-mps`, pause/resume/stop release the camera
   indicator, denied permission shows the error and no active indicator. Not exercised physically in
   this headless run; fake-camera path with demo model and permission-denied path were automated.
2. **Safari / iOS / Android LAN HTTPS:** follow `docs/runbooks/mobile-camera.md`; verify local CA
   trust, `getUserMedia` over HTTPS, `playsInline`, front/rear switch, cookie Secure/WSS, firewall.
3. **Full browser↔aiortc WebRTC media session:** create session transport `webrtc`, verify offer/
   answer, ICE connected state, `ACTIVE · WebRTC media`, metadata overlay expiry, fallback on
   failure, cleanup after stop/navigation. Automated tests cover endpoint auth/CSRF/ownership and
   malformed SDP; no successful media session was verified on hardware here.
4. **MediaPipe real hand/exercise video:** run with `make landmarks`, test a licensed hand photo
   (open palm/fist) and authorized exercise clip; verify landmarks/handedness overlay, gesture
   labels, experimental repetition counter and graceful missing-joint behavior. Synthetic landmark
   sequences and pose smoke are verified.
5. **10-minute live stress** (recorded above) uses the deterministic fake detector over the real
   WS/decode/mailbox/tracking/zones/persistence path; real-model 10-minute stress on camera remains
   optional manual/profiling work. Memory growth tolerance is documented in the report.
6. **Docker CPU end-to-end build/run:** compose config validated (`docker compose --profile cpu
   config --quiet`). A local `docker build -f infra/docker/Dockerfile.api` attempt failed in this
   environment while extracting the Linux `torch==2.15.0` manylinux wheel with Docker overlayfs
   `input/output error` and host disk at 97% capacity (not an application build error); full
   `docker compose --profile cpu up --build` was not completed. Dockerfiles are multi-stage,
   non-root, CPU-only; verify on a Linux/Docker host and record actual outputs.
7. **Remote CI:** workflow not run on GitHub; SCA/audit/SBOM/secret scans run locally as above.

## Known limitations / failures observed during development

- PyAV/OpenCV duplicate FFmpeg dylib warning at macOS import time (harmless; decoding/encoding
  tests pass).
- `uv sync --extra landmarks` installs `opencv-contrib-python` alongside `opencv-python`; both share
  `cv2/`. Do not uninstall `opencv-python` without force-reinstalling contrib (deleted shared files
  during verification). `make landmarks` force-reinstalls contrib; ADR 0003 documents resolution.
- Training smoke initially failed due to Ultralytics `path: .` resolution; fixed in `scripts/train.py`
  by writing resolved data YAML. Recorded above.
- E2E local reruns hit the default login rate limit (10/min) after many test logins; E2E runner
  overrides `LOGIN_RATE_LIMIT_PER_MINUTE=100` (documented in local runbook); default remains 10.
- PyAV 19 deprecation warnings for `VideoStream.thread_type/width/height/pix_fmt/options`; code
  works today; future migration to `stream.cctx` fields recommended.
- Benchmark numbers are fixed-fixture detector measurements, not end-to-end camera FPS or mAP.
- No remote push/commit was performed; repository remains on the local branch state.
