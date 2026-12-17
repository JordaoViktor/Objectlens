# ObjectLens implementation plan and milestone checklist

Date: 2026-12-17 · Platform verified locally: Apple M4 Pro (arm64), macOS, Python 3.12.16,
Node 24.22.2, pnpm 12.29.0, Docker 28.3.0, FFmpeg 8.1.

Build strategy: vertical slice first (browser/demo -> bounded WS -> Python inference -> overlay),
then tracking/zones/persistence, offline pipeline, WebRTC, landmarks, ONNX/benchmarks, training
workflow and hardening. Every milestone below was implemented with code, tests and documentation.
Status vocabulary: **verified** (automated/local execution), **partial** (implemented with listed
unverified surfaces), **planned** (not implemented).

| Milestone | Status | Evidence / notes |
|---|---|---|
| M0 — Repository & deterministic foundation | **verified** | Monorepo (`apps/api`, `apps/web`, `packages/contracts`), uv/pnpm lockfiles, Compose (`postgres`, `redis`, CPU profile, observability profile), Makefile, `.env.example`, ADRs (`docs/decisions/`), AGPL-3.0 LICENSE + notices, model manifest, Alembic migration (upgrade/downgrade verified on empty DB), local seed, fake detector, synthetic fixtures. `make test` 50 unit/contract/vision fast tests pass. |
| M1 — Real detection vertical slice | **verified** (fixture + fake camera), physical webcam manual step | Real `yolo11n.pt` checksum verified; PyTorch MPS smoke & detection (5 classes on bus.jpg) and ONNX CPU/CoreML verified; bounded JPEG WS end-to-end through live session runtime; Canvas overlay aligned by normalized bbox/content-rect tests; permission denied UX tested with Playwright; fake camera stream tested with demo model; runtime/confidence/FPS/latency displayed; simulated mode labelled. Physical M4 Pro built-in webcam not exercised headlessly (manual step in `docs/verification.md`). |
| M2 — Tracking, counting, persistence | **verified** | Session-scoped ByteTrack-style tracker (Kalman + two-stage high/low IoU + Hungarian), epoch reset, stable IDs, occlusion/reappearance tests; zone/tripwire state machine (finite segment intersection, hysteresis, cooldown, lost-track exits, deterministic event keys); revisioned zones API; event/metric persistence & analytics; CSV/JSON exports; ownership tests; two-session isolation; WS live demo E2E shows enter/line_cross/events persisted and exported. |
| M3 — Offline video pipeline | **verified** | Bounded streamed upload + ffprobe validation, opaque private storage (0600), outbox dispatcher with backoff, Celery worker (`offline`/`benchmarks`/`maintenance` queues), job leases/CAS/progress/cancel, idempotent event keys, JSON/CSV reports + opt-in annotated MP4, retention cleanup, full deletion. Integration tests cover success, duplicate delivery, queued/running cancel cleanup, retry/backoff, stale lease recovery, deletion. Real local Celery worker + Redis executed the E2E video flow. |
| M4 — WebRTC and mobile experience | **partial** | aiortc offer/answer endpoint with authenticated ownership/CSRF, recvonly transceiver, frame conversion into the same bounded mailbox, RTC metadata over authenticated WS, explicit automatic WS JPEG fallback in UI, non-trickle ICE gathering wait, peer/track cleanup on stop, connection-state monitoring. Malformed SDP and auth tests pass; mobile responsive E2E layout passes; HTTPS LAN guide written. A full successful browser↔aiortc media session, Safari and physical phone LAN/WSS were **not** verified on hardware in this run (manual steps in `docs/verification.md`). |
| M5 — Hand and pose modes | **partial** | MediaPipe Tasks Pose/Hand landmarker integration (optional extra), checksum-verified official assets, VIDEO mode with monotonic timestamps, normalized landmarks/visibility/handedness rendering, rule-based open-palm/closed-fist classification, experimental biceps-curl/squat joint-angle hysteresis state machine, synthetic tests, live `landmarks` WS message, UI mode controls. Local smoke: Pose found a pose on bus.jpg; hand landmarks not captured on a real hand sample in this run. Exercise counting tested synthetically only. |
| M6 — ONNX and benchmarking | **verified** | `make export-onnx` produced ONNX (opset 17, static 640, fp32, no NMS), graph checker validated, fixture parity: 5/5 matched, class agreement 1.0, mean IoU 0.971, passed; benchmark suite measured PyTorch MPS / ONNX CPU / ONNX CoreML with warmup, p50/p95/p99, throughput, cold start, environment and manifest; benchmarks API/worker/UI + CLI; detector evaluator (mAP@0.5, mAP@0.5:0.95, P/R, support) tested; example dataset evaluation recorded (0.0 on synthetic shapes — model trained for real classes, honest result). |
| M7 — Custom training experiment | **partial** | Dataset validator (YAML, classes, labels, duplicate-content split leakage, manifest license), CLI-only training using approved checkpoint (`scripts/train.py`), experiment manifest with dataset/validation/env/checkpoint hash, evaluate CLI using own evaluator, ONNX export/registration path via CLI export + local export checksum registry. Training smoke may be run locally; full training/test accuracy on a licensed real dataset was not performed (no huge download; synthetic tiny dataset only). Check `docs/verification.md` for the exact smoke result. |
| M8 — Hardening and portfolio release | **partial** | Argon2id local auth, opaque HMAC-hashed server-side sessions, CSRF, cookie flags, WS origin + ownership checks, rate limiting, request-body streaming limits, private storage & checksum model allowlist, metrics protection, log redaction, retention cleanup, bounded session/job capacity, Prometheus/Grafana provisioning, OTel optional, CI workflow, docs/runbooks, actual screenshots and benchmark reports. Remote GitHub Actions has not been run (no push authorized); manual Safari/mobile/WebRTC checks remain. |

## Unresolved / deferred items

- Physical webcam permission/real scene check on M4 Pro, Safari, iOS/Android LAN HTTPS + WebRTC
  need manual verification (documented steps).
- WebRTC media path has unit/security validation and code-level cleanup tests but no successful
  browser media E2E in this run; WS JPEG transport is the verified path.
- MediaPipe hand landmarks on a real hand photo and repetition counting on real exercise video are
  not verified; only synthetic landmark sequences and a pose smoke on bus.jpg.
- Full custom training/evaluation on a licensed real dataset is not performed; M7 is plumbing +
  synthetic smoke only.
- 10-minute live stress test completed with 4,800/4,800 frames, 0 drops/errors at 8 FPS and
  bounded API RSS (first 334 MB, max 339 MB, last 196 MB); recorded in `docs/verification.md`
  and `docs/benchmarks/live-stress-10min.json` (fake detector exercises the bounded pipeline path).
- Docker CPU image build was attempted locally but failed due host Docker overlayfs I/O error /
  low free disk while extracting Linux torch wheel; Compose config is validated. Re-run
  `docker compose --profile cpu up --build` on a host with adequate Docker storage.
- No public cloud deployment, paid services or remote pushes were performed by design.
