# ObjectLens — Real-Time Object Detection & Tracking

> Implementation specification for Claude Code. This is an engineering brief, not a claim that the software already exists. Build incrementally, execute tests, and report actual results.

**Repository:** `objectlens`  
**Tagline:** Detect. Track. Count. Understand.  
**Goal:** a local-first computer vision platform with a responsive dashboard, camera detection, tracking, zone analytics, offline video analysis, pose/hand tracking, custom model experiments and reproducible benchmarks.  
**Target environment:** Apple Silicon macOS (including M4 Pro / 48 GB), plus a reproducible Linux CPU container path. No paid cloud or inference API is required.

## 1. Instructions for the implementation agent

- Read this file completely before writing code. Inspect the existing repository; preserve useful work, avoid overwriting user changes and never expose credentials.
- Create `docs/implementation-plan.md`, `docs/decisions/` and a milestone checklist. Record compatibility decisions, actual version pins, assumptions and unresolved issues.
- Build the vertical slice first: a browser camera or demo clip -> Python inference -> bounding boxes -> dashboard. Do not begin with elaborate infrastructure.
- Implement all milestones in order. Each milestone must have working code, real tests, documentation and a runnable demonstration before being marked complete.
- Do not silently skip features, substitute mock production inference, invent performance results, or claim a feature works without verification. Fake detectors are allowed only in explicit demo/test modes.
- Use strict typing, separation of concerns, dependency injection, small interfaces, clear errors, structured logs and explicit configuration. Avoid speculative abstractions or needless microservices.
- Never provision paid services, upload footage to a third party, publish credentials, push commits or alter remote infrastructure without the user's authorization.
- Prefer simple, auditable implementations and local tools. Pin compatible versions with lockfiles rather than blindly selecting the newest versions. Verify ARM64 wheels and Linux packages before locking.
- Run the appropriate lint/typecheck/test commands after each phase and update `docs/verification.md` with commands, environment, date, actual output summary and remaining limitations.

## 2. Product scope

### 2.1 Live camera dashboard

- Explicit Start camera button; browser permission prompt, front/rear camera selector, camera switch, pause/resume, stop, confidence slider, class filter, model selector and input resolution selector.
- Stream frames from a browser webcam or mobile browser; no requirement to directly access a phone camera from Docker.
- Render a local video preview with synchronized bounding boxes, class labels, confidence, anonymous track IDs, and optional zone outlines.
- Display input FPS, processed FPS, inference latency, end-to-end latency where measurable, dropped frames, active tracks and class counts. Clearly distinguish each measurement.
- Support a prerecorded demo clip or synthetic frames to demonstrate the interface without a camera. Label simulated mode prominently.
- Explain unknown objects, occlusion, poor lighting, false positives and confidence thresholds; never claim universal recognition.

### 2.2 Tracking and analytics

- Associate detections across frames via ByteTrack. Track IDs are scoped to a session and may change after occlusion, restart or loss.
- Count current visible objects separately from unique observed tracks and directional line crossings.
- Provide a polygon zone editor and a directional tripwire editor with normalized coordinates. Compute entry, exit, dwell time and line-crossing events with hysteresis/debounce.
- Show counts per class, session trends, zone activity and event history. Export event-level CSV/JSON without raw images by default.

### 2.3 Offline video analysis

- Upload an authorized MP4/MOV/WebM clip within configured limits. Queue processing, display progress, support cancellation, and return a timeline, per-class statistics and events.
- Preserve video timestamps and frame sampling metadata. Optional annotated export is explicit opt-in, with controlled retention and separate authorization.

### 2.4 Pose and hands

- Separate MediaPipe pose and hand modes; optional combined mode only after performance tests.
- Render landmarks/skeleton with visibility and handedness where provided. Simple gesture examples: open palm, closed fist, or a gesture supported by the chosen official model.
- Optional exercise counter (e.g. squat or biceps curl) using joint-angle hysteresis and a state machine. Label it an experimental counter, not medical advice or biometric identity recognition.

### 2.5 Model experiments

- Run baseline YOLO object detection, compare native PyTorch and ONNX Runtime for the same compatible model, and expose runtime/provider configuration.
- Add a custom-model training workflow using licensed datasets and offline artifacts. A small example dataset and evaluation instructions are enough; no need to download huge datasets automatically.
- Benchmark latency, throughput, accuracy and tracking behavior from fixed inputs. Display measured results, not fabricated numbers.

### 2.6 Non-goals

No facial recognition, identity re-identification, license plate lookup, covert camera activation, biometric profiling, tracking across cameras, emotion/health inference, safety-critical decisions, surveillance integrations, or default recording. Do not train on user footage without explicit permission. No automated deployment to paid cloud.

## 3. Technology stack and compatibility

| Layer | Technology | Responsibilities |
|---|---|---|
| Language | Python 3.11 or 3.12 (select based on verified wheels) | vision engine, backend, jobs |
| API | FastAPI, Pydantic v2, Uvicorn | REST, auth, schemas, lifecycle, WebSockets |
| Vision | OpenCV, NumPy | decoding, resize, geometry, overlay utilities |
| Detector | Ultralytics YOLO lightweight detection checkpoint, PyTorch | object detection and baseline export |
| Inference | ONNX Runtime | optimized alternative; CPU baseline, provider probing |
| Tracking | ByteTrack | session-local multi-object association |
| Landmarks | MediaPipe Tasks | hand, pose, optional gestures |
| Media | WebRTC / aiortc, PyAV, FFmpeg/ffprobe | live media, timestamps, safe offline decoding |
| Real-time control | WebSockets | detection metadata, state, event delivery |
| Persistence | PostgreSQL, SQLAlchemy 2, Psycopg 3, Alembic | sessions, events, aggregates, job metadata |
| Job execution | Celery + Redis | offline analysis and benchmark jobs |
| Frontend | Next.js, React, TypeScript, pnpm | responsive dashboard |
| UI | Tailwind, shadcn/ui, Canvas 2D, Recharts | controls, boxes, statistics |
| Client data | TanStack Query, Zod | typed server state, contract validation |
| Observability | Prometheus, Grafana, OpenTelemetry (optional collector/Jaeger) | metrics, traces, diagnostics |
| Backend quality | pytest, pytest-asyncio, pytest-cov, Testcontainers, Ruff, mypy | automated checks |
| Frontend quality | Vitest, Testing Library, Playwright, ESLint, tsc | component, contract and E2E tests |
| Infrastructure | Docker Compose, Make, uv, GitHub Actions | reproducibility and CI |

Use one compatible OpenCV wheel distribution per environment; avoid installing conflicting `opencv-python` and `opencv-python-headless` variants. Document the resolution if MediaPipe or Ultralytics brings a different OpenCV distribution. Keep landmark dependencies optional if a platform has incompatible wheels; report availability through capabilities. Use native arm64 dependencies where possible. Pin model IDs, versions, checksums and licenses in a manifest. Never use arbitrary user-supplied model binaries or unsafe pickle loading.

### 3.1 License decision (mandatory before first model download)

The default proposed open-source profile uses Ultralytics YOLO under AGPL-3.0; choose an appropriate AGPL-3.0 project license and include source and third-party notices as required. Do not label a combined Ultralytics-based application MIT-only. Verify the exact package and weights terms, including exports and datasets. If the owner wants a permissively licensed or closed-source application, implement a separately vetted detector adapter with compatible code and weight licenses, or obtain the required license explicitly. Do not assume ONNX conversion changes license obligations. Document this decision in `docs/decisions/0001-model-licensing.md`. Use only licensed demo media and datasets; preserve attribution. No paid license purchase without explicit approval.

## 4. Architecture

```mermaid
flowchart TD
    B[Browser camera or demo clip] -->|WebSocket JPEG MVP or WebRTC| A[FastAPI session gateway]
    A --> Q[Bounded latest-frame queue]
    Q --> V[Vision runtime: OpenCV and detector]
    V --> T[ByteTrack per session]
    V --> M[Optional MediaPipe mode]
    T --> E[Zone and counting engine]
    T --> R[Normalized detection results]
    M --> R
    E --> R
    R -->|WebSocket metadata| B
    E --> P[(PostgreSQL events and aggregates)]
    U[Authorized video upload] --> S[Private local storage]
    U --> P
    P --> D[Outbox dispatcher]
    D --> C[Redis and Celery]
    C --> W[Offline vision worker]
    S --> W
    W --> P
    W --> S
    P --> F[Next.js analytics]
    A --> O[Prometheus metrics]
    W --> O
    O --> G[Grafana]
```

Start with a modular monolith plus a separate offline worker. Live inference is not a Celery task per frame. Use a dedicated bounded executor or process and an async session coordinator; avoid blocking the ASGI event loop. Separate live and offline capacity. Live state is process-local initially; run a single live gateway worker or implement explicit session affinity before horizontal scaling. Redis is not a raw-video transport or an unbounded frame store.

### 4.1 Repository structure

```text
objectlens/
├── apps/
│   ├── api/
│   │   ├── pyproject.toml
│   │   ├── uv.lock
│   │   ├── alembic/
│   │   ├── src/objectlens/
│   │   │   ├── api/              # routes, auth, contracts
│   │   │   ├── core/             # configuration, errors, logging
│   │   │   ├── domain/           # entities, events, geometry
│   │   │   ├── services/         # sessions, analytics, jobs
│   │   │   ├── vision/           # detector, preprocessing, tracking
│   │   │   ├── media/            # WS/WebRTC, decoding, storage
│   │   │   ├── persistence/      # repositories and migrations
│   │   │   ├── workers/          # Celery and outbox dispatcher
│   │   │   ├── benchmarks/       # fixtures, timing, metrics
│   │   │   └── main.py
│   │   └── tests/{unit,integration,security,vision}/
│   └── web/
│       ├── app/
│       ├── components/{camera,vision,analytics,ui}/
│       ├── features/{sessions,videos,zones,models,benchmarks}/
│       ├── lib/
│       └── tests/
├── packages/contracts/           # OpenAPI export, generated TS types, WS JSON schemas
├── models/                       # manifests; weights ignored
├── datasets/                     # dataset manifest; media ignored
├── scripts/                      # download, seed, export, train, benchmark
├── infra/{docker,prometheus,grafana,otel}/
├── docs/{decisions,runbooks,architecture,verification}/
├── tests/e2e/
├── .github/workflows/
├── compose.yaml
├── Makefile
├── .env.example
├── .gitignore
├── README.md
├── IMPLEMENTATION.md
└── LICENSE
```

Keep monorepo workspace scripts consistent. Provide a root pnpm workspace, Python package lock, and a single canonical configuration schema. Ignore downloaded weights, private media, generated reports with user data, secrets and database volumes.

## 5. Local setup and runtime profiles

### 5.1 Required commands

Implement these commands; the final README must describe actual prerequisites and ports, not merely copy the intended interface.

```bash
make bootstrap     # check Python, uv, pnpm, Docker, ffmpeg; initialize .env safely
make up            # postgres, redis; optional observability profile
make migrate       # apply Alembic migrations
make seed          # demo users/zones and synthetic metadata
make models        # explicit approved model download, checksum verification
make api           # native FastAPI/vision runtime
make worker        # native or container offline worker, depending on profile
make web           # Next.js dev server
make demo          # explicit fake/deterministic demo, no webcam or weights required
make test          # unit and contract tests
make test-integration
make test-e2e
make lint
make typecheck
make benchmark
make down          # stop without destroying persisted volumes
```

Provide `docker compose --profile cpu up --build` (or equivalent) for the full CPU path. Keep local port bindings at loopback; use an explicit LAN profile for phone testing. Configure healthchecks, retries and named volumes. Document which services are native and which containerized. Do not mount the Docker socket or use privileged containers.

### 5.2 macOS native acceleration

- Prefer native Python/uv on macOS for PyTorch MPS, with `torch.backends.mps.is_available()` and actual small inference smoke test. Never assume MPS works for every op or exported model.
- The Linux VM used by Docker Desktop must be treated as CPU inference by default; do not promise passthrough of Apple Metal. Keep PostgreSQL, Redis and observability in Compose while running the inference process on the host.
- Start with `device=auto`: verified MPS where supported, else CPU. Log the selected runtime and fallback reason. CUDA is an optional separately tested Linux profile only.
- Probe ONNX Runtime available execution providers and actual inference. CPUExecutionProvider is the portable baseline; CoreML is optional and must be benchmarked if available. Do not call CoreML the same thing as PyTorch MPS.
- Limit concurrency and avoid oversubscribing CPU/Metal resources; one loaded model per execution context; use explicit locks or isolated sessions where needed.

### 5.3 Camera and phone support

Use `navigator.mediaDevices.getUserMedia({video: ..., audio: false})` only after explicit user action. `localhost` on the computer normally qualifies as a secure context; a phone accessing a LAN IP over plain HTTP generally does not. Provide an opt-in locally trusted HTTPS setup with Caddy or equivalent, instructions for installing/trusting a local CA on the phone, secure cookies, correct WS/WSS scheme, and firewall guidance. Never disable browser security. Mobile `localhost` refers to the phone itself. Do not expose the service publicly by default. Document Safari/Chrome permission and `playsInline` behavior, camera facing modes, and permission failure recovery.

## 6. Live media protocol and concurrency

### 6.1 Phase A: bounded WebSocket transport

Build a functional MVP before implementing WebRTC. Browser displays its own camera locally and submits sampled JPEG frames from a canvas/offscreen canvas. Binary payloads use a versioned fixed header plus image bytes (network byte order): uint32 frame sequence, uint64 capture timestamp in ms on the client monotonic timeline, then JPEG bytes. Validate length, declared format and decode limits. Frame dimensions come from decoded data and are validated; do not trust client metadata.

- Suggested defaults: capture 720p where supported, inference letterbox size 640, 5-10 submitted FPS initially, max encoded frame 1 MiB, max decoded dimensions 1920x1080, queue length 1 per session. Tune with real benchmarks.
- Browser enforces sampling and checks `WebSocket.bufferedAmount`; if busy, skip the frame. Use at most one outstanding frame credit per session in the MVP, with a timeout/reset path.
- Server uses a latest-frame mailbox, drops stale frames, limits simultaneous sessions, and processes frames in monotonic sequence order. Do not spawn unbounded tasks or queues. Return `busy`/`dropped` counters and handle them in UI.
- Use one receiver task and one result sender task; avoid concurrent unsynchronized sends. Stop on disconnect and cancel/clean all work. Close idle sessions; heartbeat and reconnect with exponential backoff.
- Model/tracker state belongs to one session; never share mutable ByteTrack instances between clients. A shared model may serve bounded isolated contexts if safe. Reset state explicitly when source/model changes or stream restarts.
- Run blocking decode/inference in a bounded thread/process executor with admission control. Threads are not forcibly cancellable; discard results for stopped sessions, keep capacity reserved until the call actually finishes. Use process isolation for hard resource/time limits.

### 6.2 Phase B: WebRTC

Implement aiortc with a browser `RTCPeerConnection` and FastAPI offer/answer endpoints. Use trickle ICE only if correctly implemented; a non-trickle offer/answer with complete candidates is acceptable for the first local implementation. Browser publishes video-only track. Python consumes via `MediaStreamTrack.recv()`, decodes frames using PyAV and submits to the bounded mailbox; metadata remains on authenticated WebSocket. Do not send duplicate image frames over WebSocket when RTC is active. WebRTC DTLS/SRTP protects media in transit; signaling still requires authentication and HTTPS.

Implement connection/ICE state monitoring, disconnect cleanup, timeouts, an explicit transport fallback to bounded JPEG WS, and per-session ownership checks. On LAN document ICE/UDP connectivity, macOS native runtime, firewall and candidate issues; remote NAT traversal would require separately configured STUN/TURN, no public paid relay required for local demo. Close peer connections and stop media tracks on navigation, disconnect or session stop.

Browser-side frame timestamps and RTC media PTS are different clock domains. For WS correlate frame IDs; for RTC preserve source PTS and explicitly document synchronization/approximation of local preview overlays. Avoid displaying stale boxes as if they belonged to the latest frame. If correspondence cannot be verified, label latency estimated, expire overlays, and optionally support server-returned annotated preview in a later phase. Never subtract server wall-clock from browser monotonic time.

### 6.3 Metadata contract

Use JSON schema with versioned message types; no frames or secrets in logs.

```json
{
  "v": 1,
  "type": "detections",
  "session_id": "uuid",
  "frame_id": 124,
  "source_timestamp_ms": 4133,
  "source_width": 1280,
  "source_height": 720,
  "model_id": "baseline-detector",
  "runtime": "pytorch-mps",
  "inference_ms": 25.3,
  "processing_ms": 34.1,
  "detections": [
    {"class_id": 0, "label": "person", "confidence": 0.91,
     "bbox": [0.12, 0.20, 0.48, 0.85], "track_id": "12"}
  ],
  "metrics": {"processed_fps": 8.1, "dropped_frames": 2}
}
```

All example values are synthetic. Bounding box format `[x_min,y_min,x_max,y_max]` normalized to original source frame in [0,1], not resized letterbox coordinates. Include separate messages for `landmarks`, `zone_event`, `session_state`, `error`, `heartbeat`, and config acknowledgments. Specify required/optional fields, size limits and error codes. Use source orientation and mirror metadata, model version, revision and monotonic frame ordering. Generate frontend types and validate incoming data. Never execute instructions embedded in class labels or metadata.

## 7. Computer vision engine

### 7.1 Detector interfaces

Define `Detector` protocol: load/warmup, detect(frame, config) -> typed detections, capabilities, close. Define `Tracker` and `LandmarkEstimator` separately; normalize all outputs in a domain layer. Provide `FakeDetector` for deterministic tests, `TorchYoloDetector` and `OnnxDetector` with manifest-based configuration. Model loading is startup/on-demand with an explicit allowlist. No untrusted `.pt`, `.onnx`, Python module or remote URLs accepted by the application.

- Convert decoded BGR to expected RGB, respect EXIF/video rotation and orientation, resize/letterbox consistently, normalize values and preserve aspect ratio. Record transform and invert it precisely. Clamp coordinates and reject non-finite values.
- Use the selected model's expected input shape/layout/dtype and documented output schema. For raw ONNX predictions implement appropriate confidence/class decoding and NMS; avoid double NMS when export already includes it. Do not assume all YOLO versions share the same tensor layout.
- Load class names from versioned model metadata, not a mismatched generic list. Support confidence/IoU configuration validated to [0,1], class allowlist and max detections. Retain confidence and model identity with every result.
- Wrap PyTorch inference in inference mode, use eval mode, warm up, and measure actual execution. Model precision changes must be tested; no blanket FP16 support assumption.
- Compare Torch vs ONNX on fixed fixtures with numerical tolerances, class agreement and box IoU; record preprocessing and NMS differences rather than requiring exact tensor equality.
- Manifest includes model id, family, task, checkpoint URL from approved official source, SHA-256, input size, label map, code/weight license, supported runtimes, export settings, and benchmark status. Provide `make models` and `make export-onnx`; no hidden auto-download at server startup.

### 7.2 Tracking

Use ByteTrack either as a documented integration from the chosen model stack or a verified separately licensed implementation. Configure high/low detection thresholds, matching threshold, lost track buffer and frame-rate assumptions. If using an integrated track method, ensure detections and tracker use identical preprocessing and persistent state; do not accidentally reset on every frame. For ONNX adapt detections into the tracker API, with explicit coordinate convention and timestamps.

- Use actual elapsed timestamps when deriving motion/dwell; do not assume the camera is fixed 30 FPS when frames are sampled/dropped.
- IDs scoped to `(session_id, track_epoch, track_id)`; increment epoch after reset. Track ID is not a person identity. No cross-session re-identification.
- Unit tests: two objects crossing, short occlusion, disappeared track, reappearance, duplicate frames, out-of-order frames, empty results, low confidence. Use synthetic trajectories plus at least one licensed real clip.
- Explain that count accuracy can degrade with occlusion or detector/tracker failures.

### 7.3 Zones and line counting

Zones are immutable revisions of simple normalized polygons; validate 3-32 points, finite coordinates, nonzero area and no self-intersection. Tripwires have distinct endpoints and configured direction. Use bottom-center of bounding box as default anchor for ground-like scenes; allow center mode with documented behavior. Use point-in-polygon and signed line side tests. Crossing requires segment intersection with finite tripwire, side transition and configurable minimum confidence/age, not merely crossing an infinite line.

Implement hysteresis or consecutive observations and cooldown. Track last known zone state, dwell entry timestamp, and last counted crossing; handle timeout/lost tracks with explicit reason. Avoid counting initial appearance inside a zone as entry unless policy says so. Store event revision, track epoch, track ID and deterministic event sequence for idempotency. Never persist every frame by default; use batched aggregate snapshots and event-level rows.

### 7.4 MediaPipe landmarks and exercise counter

Use official Tasks API with selected IMAGE/VIDEO/LIVE_STREAM mode; ensure monotonically increasing timestamps and correct model asset. Run pose/hand task separately from detector, with independent capacity and UI mode. Render normalized coordinates, optional visibility/presence, handedness and landmark index. Use confidence gating and handle missing/out-of-frame joints. For a demo biceps curl, compute angle between shoulder/elbow/wrist vectors with dot product, clamp cosine, require valid joint positions, state machine extended -> flexed -> extended, configurable thresholds and minimum duration. Test synthetic landmark sequences and avoid identity/health judgments.

## 8. API, authentication and contracts

Use `/api/v1` REST, OpenAPI generation, pagination, typed validation errors and structured error envelopes. Prefer same-origin reverse proxy/BFF for browser auth and WebSockets, ensuring upgrades and streaming work; alternatively explicit origin allowlists. Use UUIDs and UTC timestamps. API must enforce ownership, not rely on frontend filters.

| Method | Route | Purpose |
|---|---|---|
| POST | /auth/login | local account login |
| POST | /auth/logout | revoke session |
| GET | /auth/me | current user |
| GET | /capabilities | available detectors/runtimes/landmark modes |
| GET | /models | registered model manifest metadata |
| POST | /sessions | create live/video/demo session |
| GET | /sessions | paginate owned sessions |
| GET | /sessions/{id} | status and metrics |
| PATCH | /sessions/{id}/config | validated revisioned configuration |
| POST | /sessions/{id}/start | begin session |
| POST | /sessions/{id}/stop | idempotently stop and release resources |
| POST | /sessions/{id}/rtc/offer | authorized WebRTC SDP negotiation |
| WS | /sessions/{id}/stream | binary frames (WS mode), metadata and control |
| GET/POST | /sessions/{id}/zones | list/create zone revisions |
| PATCH/DELETE | /sessions/{id}/zones/{zone_id} | revise/disable zone |
| GET | /sessions/{id}/events | paginated events and filters |
| GET | /sessions/{id}/analytics | time-bucketed counts, latency |
| GET | /sessions/{id}/export | authorized CSV/JSON |
| POST | /videos | bounded multipart upload |
| POST | /videos/{id}/jobs | queue offline analysis |
| GET | /jobs/{id} | status, progress, failure reason |
| POST | /jobs/{id}/cancel | cancellation request |
| GET | /videos/{id}/artifacts | list authorized generated exports |
| DELETE | /videos/{id} | delete media and dependent artifacts |
| POST/GET | /benchmarks | start/list local benchmark runs |
| GET | /benchmarks/{id} | measured comparison and manifest |
| DELETE | /sessions/{id} | delete session metadata/events |

Expose `/health/live`, `/health/ready` and a protected/local `/metrics`. A model being unavailable should be reflected as a capability/degraded state, not crash auth or the demo.

Use a local login with Argon2id hashes, secure opaque server-side sessions or carefully scoped signed tokens, expiration/revocation, CSRF defense for cookie mutations, explicit WebSocket origin checks and short-lived session-bound handshake authorization. Never put reusable bearer tokens in query strings. Seed a development user through explicit setup with a generated password; no public default password. Separate local demonstration login from any future public auth provider. Avoid claiming production auth certification.

Session lifecycle: CREATED -> STARTING -> ACTIVE -> STOPPING -> STOPPED, with ERROR and EXPIRED terminal handling. Enforce legal transitions, idempotent stop, transactional ownership checks and optimistic config revision. Session restart after stop creates a new tracking epoch. Job lifecycle: QUEUED -> RUNNING -> SUCCEEDED / FAILED / CANCELED; progress is monotonic, terminal states immutable except explicit retry creates a new attempt.

## 9. Persistence and migrations

Use PostgreSQL for metadata and private filesystem/volume for media. No image blobs or frame streams in Redis/PostgreSQL. Design tables with UUID primary keys, created_at/updated_at where relevant, foreign keys and explicit ownership constraints. Use indexed `(owner_id, created_at)` and session/time composite indexes for event queries. Retention is configurable; use UTC throughout.

| Table | Key fields / constraints |
|---|---|
| users | id, email unique, password_hash, active |
| auth_sessions | token_hash, user_id, expires_at, revoked_at |
| vision_sessions | owner_id, source_type, transport, status, model_id, runtime, config_revision, started_at, ended_at |
| session_config_revisions | session_id, revision unique, thresholds, class filters, mode, input resolution |
| zones | session_id, zone_id, revision, kind, geometry, direction, active; unique revision |
| detection_events | owner/session, epoch, track_id, event_key unique, event type, class, timestamp, zone revision, confidence, dwell_ms |
| metric_buckets | session_id, bucket_start, class_id, metric counters and aggregates; unique bucket dimensions |
| videos | owner_id, storage_key unique, size, checksum, status, duration, retention deadline |
| analysis_jobs | owner_id, video_id, session_id, status, config snapshot, attempt, progress, lease/version, error code |
| outbox | event_id unique, job_id, payload, available_at, attempts, sent_at |
| artifacts | owner_id, job_id, storage_key, format, checksum, size, expires_at |
| benchmark_runs | owner_id, model/runtime/device/config, fixture hash, environment, metrics, report path |

Model label version can be stored with session/benchmark or referenced via a registry table. Use constraints for valid percentages, nonnegative counters, valid states, and per-owner access. No unrestricted SQL execution. Avoid SQLAlchemy session sharing across tasks. Store normalized geometry in JSONB with application schema validation. Use migrations and rollback notes; test empty database migration and upgrade. For live events, use bounded writer queues and batch inserts; surface persistence errors and don't claim durable events if not committed.

## 10. Offline jobs and safe media processing

- Accept only allowlisted media formats after bounded multipart streaming and ffprobe verification. Enforce byte, duration, frame dimension, frame count and processing time limits. Suggested starting limits: 100 MiB, 5 minutes, 1920x1080, 2 simultaneous offline jobs; make configurable.
- Store under generated opaque keys in private storage, never concatenate user filenames into filesystem paths or commands. Reject symlinks/path traversal. File permissions restrictive. Never invoke shell with user input; use argv, fixed flags, restricted decoder environment, no remote network protocols, timeouts and process resource limits.
- Validate real media stream; reject invalid, truncated, oversized, malformed or unsupported files. Isolate decoder/worker from credentials and unnecessary network. Don't claim sandbox guarantees without testing; use resource-restricted non-root containers where possible.
- Create job and outbox record in same PostgreSQL transaction; dispatcher claims rows with locking/lease, publishes task to Redis and marks sent. Duplicate delivery is expected. Worker claims job with atomic state/version checks; idempotent writes and deterministic event/artifact keys. Reconcile stale leases and outbox rows after crashes.
- Celery `prefetch_multiplier=1`, bounded queues and time limits; long media jobs on separate queue from benchmark jobs. Use late ack only with idempotent recovery. Retry transient failures with exponential backoff/jitter and cap attempts; validation failures do not retry. No arbitrary code execution or dynamic task names from user input.
- Worker streams frames sequentially, samples by source PTS, records effective frame rate and tracks. Progress based on known duration/decoded frames, never fake progress. Check cancellation between batches; atomically publish completed outputs; delete partial artifacts on cancel/failure. Terminal updates use compare-and-swap to avoid cancellation races.
- Optional annotated MP4 via safe FFmpeg/PyAV encoding and fixed codec settings; apply retention. Default output is metadata and JSON/CSV only. Owner can delete footage and associated artifacts; worker must respect deletion/cancellation. Do not expose private storage paths in URLs. Download via authenticated route with safe content disposition.

## 11. Frontend UX and accessibility

Build a polished responsive interface with an English default and optional Portuguese strings. Use accessible controls, clear keyboard focus, reduced-motion support, non-color-only status indicators, text equivalents of analytics and descriptive errors. No deceptive camera state: show a visible active indicator only when the stream is actually active.

Routes:
- `/` overview: active sessions, recent videos, class counts, health and performance.
- `/live`: camera/device selector, Start/Stop, mode, model, confidence, class filters, transport, preview, FPS and latency, active track list.
- `/sessions/[id]`: timeline, zone analytics, export, delete.
- `/videos`: upload, jobs, progress, cancel, reports and optional annotated video.
- `/models`: capabilities, selected model, license and runtime availability; no arbitrary upload.
- `/benchmarks`: real measured comparison with environment/config and reports.
- `/settings`: privacy/retention, limits, demo mode, diagnostics.

Canvas overlay must use actual video intrinsic dimensions and displayed content rectangle, respecting letterboxing/object-fit, CSS resize, high-DPI canvas scaling, device rotation and optional mirrored selfie preview. Normalize bbox before drawing; mirror x once only. Pointer mapping for zone editor must invert exactly the display transform; avoid zones in black bars. Use `ResizeObserver`, cleanup event listeners and media resources. Video is previewed locally in live mode; do not rerender React state at camera frame rate. Use Canvas draw loop and refs; update aggregate charts at bounded frequency. Avoid leaking stream on route change or camera switch. Render safe text labels, not HTML from model output. Show loading, empty, errors, permission denied, unsupported browser, disconnected and degraded states. No autoplay without consent.

## 12. Security, privacy and retention

Threat-model untrusted browser frames, uploaded media, model files, session hijacking, cross-origin WebSockets, resource exhaustion, unsafe deserialization, dependency risks and accidental footage disclosure. Record mitigations in `docs/security.md`.

- Explicit camera permission, no background capture, no microphone, no recording by default. Display local-only status and stop controls. Respect browser permission revocation and release tracks on stop/unmount.
- No facial identity, persistent biometric identifiers, demographic inference or hidden monitoring. Object classes such as person are anonymous detections only. Do not link IDs across sessions or cameras. Require consent/authorization for all demo footage; avoid private images in repository.
- Authentication, ownership checks on REST/WS/RTC/jobs/exports, CSRF, origin validation, rate limits, request size/time limits and maximum active sessions. Do not allow unauthenticated camera streaming on LAN.
- Validate binary frame header and JPEG/decoded dimensions before expensive allocation where possible. Protect against decompression bombs; keep decoder in resource-limited process where feasible. Reject invalid media safely; no arbitrary URLs, remote ingestion or RTSP in MVP.
- Never load arbitrary untrusted models. Restrict model paths, approved download sources, checksums and trusted formats; document risks of model deserialization. No shell injection, no arbitrary filesystem paths.
- Log operational metadata only: no raw frames, full SDP with network details, tokens, passwords, raw images or personally identifying payloads. Redact headers. Restrict metrics and dashboard access. Avoid high-cardinality IDs in Prometheus labels.
- Configurable retention defaults: live event metadata 7 days, uploaded video and optional generated artifacts 24 hours (example defaults). No live video saved. Deletion must remove media files, events, derived artifacts and stale queued jobs; backups and retention limitations must be documented. Use cleanup worker with retries and audit count (not content). Provide opt-in retention override, clear confirmation and safe deletion semantics.
- Secrets via local env excluded from git; `.env.example` placeholders only. Local services bind loopback, least privileges for DB user and worker. Add dependency and secret scans in CI. Security headers and HTTPS for LAN. No external telemetry by default.

## 13. Benchmarks and model evaluation

Create a versioned benchmark manifest: fixture provenance/license/hash, frame count, dimensions, sampling, model weights/checksum, detector/runtime version, execution provider, hardware, OS, Python version, input resolution, thresholds, warmup iterations, timed iterations, batch size and concurrency. Save JSON/CSV reports and render comparisons. Use a monotonic clock (`perf_counter_ns`), warmup, and accelerator synchronization where supported (e.g. MPS synchronization around timing when relevant). Clearly separate model-only latency from decoding/preprocessing/postprocessing/transport/overlay latency. Track p50/p95/p99, mean, throughput, input/processed FPS, dropped frames, peak memory where measured, cold-start time and output counts. Don't claim end-to-end camera latency from incompatible clocks; use correlated WS round-trip or explicit experimental measurement.

### 13.1 Evaluation metrics

- Detection: precision, recall, mAP@0.5 and mAP@0.5:0.95 on labeled held-out images with documented evaluator, class mapping and IoU; report sample sizes and per-class support.
- Tracking: identity switches, IDF1/HOTA or documented subset via a vetted evaluator when labeled tracks are available; do not fabricate tracking metrics for unlabeled footage.
- Counting: absolute count error and event precision/recall against annotated line/zone events with time tolerance.
- Pose/gestures: landmark validity and task-specific repetition/gesture accuracy on authorized labeled samples; report limitations.
- Runtime comparisons: same checkpoint/export, fixture, thresholds, input size and hardware where feasible. If differences are intentional, disclose them. Run CPU baseline in CI using small deterministic test model or fake mode; actual model benchmark is optional local command.

### 13.2 Performance goals (targets, not promises)

- Responsive UI at typical browser refresh rate; overlay and charts do not block camera controls.
- Live pipeline initially aim for >= 8 processed FPS on a lightweight detector with 640 input on the target Mac; record actual throughput. Attempt 15+ FPS as stretch only after profiling. Never promise 30 FPS or 24 ms based on concept art.
- At least 10 minutes live stress test with stable bounded queues and no unbounded memory growth. Document memory sampling and acceptable tolerance instead of claiming zero growth.
- API non-inference endpoints remain responsive during live and offline workload; measure p95 under a reproducible test scenario.
- Graceful fallback when model/accelerator is unavailable. Display actual provider and degradation reason.

## 14. Custom training and export

Provide a CLI-only training experiment (not a public upload-and-train endpoint). Use a small licensed object dataset or authorized annotated data. Document annotation in YOLO format, class mapping, train/validation/test split, deterministic seed, split by source video/scene to prevent frame leakage, augmentation settings, dataset license and attribution. Never use validation/test data for tuning final reported test scores.

```bash
make dataset-check DATASET=path/to/data.yaml
make train DATASET=path/to/data.yaml MODEL=approved-baseline
make evaluate MODEL=path/to/approved-checkpoint
make export-onnx MODEL=approved-model-id
make benchmark MODEL=approved-model-id RUNTIME=onnx
```

Commands are intended interfaces; implement and test before documenting as supported. Choose small training defaults, CPU/MPS where compatible, bounded epochs, image size and batch, checkpoint path, experiment manifest and graceful interruption. No GPU/paid cloud requirement. Export ONNX with pinned opset and explicitly record static/dynamic shapes, NMS mode, simplification and precision. Validate exported graph and compare output with reference on fixtures. Register a checkpoint only via trusted CLI after license, hash and schema checks. Report training/evaluation output honestly; if full training not run, mark it unverified.

## 15. Observability and reliability

Prometheus metrics with bounded labels such as runtime, mode and outcome: `objectlens_frames_received_total`, `objectlens_frames_dropped_total{reason}`, `objectlens_inference_duration_seconds`, `objectlens_frame_processing_duration_seconds`, `objectlens_active_sessions`, `objectlens_queue_depth`, `objectlens_jobs_total{status}`, `objectlens_job_duration_seconds`, `objectlens_decode_errors_total`, `objectlens_event_write_errors_total`, API latency/errors. Use correct histogram units and buckets. Do not label with session IDs, paths, user IDs, or model filenames supplied by users.

Provide provisioned Grafana dashboards and optional OpenTelemetry traces for API/session setup, inference batches (sampled), offline job lifecycle and persistence. Correlate with internal request IDs in structured logs without content. Avoid tracing every frame by default. Expose worker metrics separately or via a documented collection approach; don't assume single process counters include Celery children. Health/readiness checks distinguish DB/Redis dependency and optional vision capabilities. Implement graceful shutdown: stop accepting sessions/jobs, drain bounded queues, close peer connections and executors, release model resources, flush metrics and close pools. Test restart during job, worker death, Redis interruption, DB errors and stale sessions.

## 16. Test strategy

Use pytest and strict typing for the Python domain, integration tests with PostgreSQL/Redis containers, Vitest and Testing Library for browser components, Playwright for end-to-end flows. Keep test fixtures synthetic or licensed and small. CI must be deterministic, not require a physical camera or paid credentials, and avoid downloading large model weights by default. Add separately labeled local real-model smoke tests. Coverage is a guide, not a substitute for critical scenario coverage.

| Layer | Required verification |
|---|---|
| Unit | Coordinate transforms, letterbox inversion, box normalization, NMS adapter, malformed frames, confidence filtering, tracker lifecycle, polygon/tripwire geometry, dwell/count rules, gesture state machine, state transitions, retention and idempotency |
| Contract | OpenAPI schemas, generated frontend types, binary header parser, WS JSON schemas, error codes, version mismatch, payload size limits |
| API integration | Auth, ownership isolation, CRUD sessions, config revisions, migrations, export, job/outbox delivery, retry, cancellation, cleanup, concurrent updates |
| Streaming | Fake frames -> actual gateway -> detections; stale frame drop, mailbox boundedness, disconnect cleanup, heartbeat, camera stop, reconnect, no cross-session track leakage |
| Security | Unauthorized REST/WS/RTC/job access, cross-origin requests, CSRF, token revocation, malicious media names, corrupted/oversized frames and videos, rate limits, invalid paths, deletion and log redaction |
| Vision | Deterministic synthetic tracks, real licensed fixture smoke, PyTorch/ONNX parity within documented tolerance, landmark validation, model startup fallback |
| Frontend | Camera permission denied/unavailable, settings, class filters, responsive layout, overlay coordinate mapping, mirrored/letterboxed images, accessibility, permission and cleanup states |
| E2E | Demo mode, fake camera stream, session history, zone edit, video upload/progress/result, cancel, exports, deletion, benchmark display |
| Performance | 10-minute bounded stream, simultaneous session admission, offline job contention, API responsiveness, memory and latency reporting |

For Playwright Chromium use fake media flags and an authorized fixture where supported; don't rely on real hardware. Mock browser camera errors explicitly and test actual browser permission paths where possible. Add manual Safari/macOS and iOS/Android LAN HTTPS/WebRTC checks to `docs/verification.md`. Browser support must reflect actual tested platforms. Verify session authorization with two test users; verify negative cases, not just success responses. Use a deterministic stub for most CI and at least one real checkpoint inference in a documented opt-in smoke job after checksum and license verification. Never represent fake results as model quality.

## 17. CI/CD and supply-chain quality

Implement GitHub Actions workflows with minimal permissions and no production credentials for pull requests. Pin action revisions according to security policy, use dependency caches keyed by lockfiles, and separate backend, frontend, integration and E2E jobs. Use explicit CI timeouts and upload test reports even on failure. No automatic deployment.

- Python: `uv sync --locked`, Ruff format check, Ruff lint, mypy strict, pytest with coverage and JUnit reports. Run Testcontainers integration on a Linux runner with Docker available.
- Frontend: `pnpm install --frozen-lockfile`, ESLint, `tsc --noEmit`, Vitest, production Next.js build, Playwright with installed browser dependencies.
- Contract check: regenerate OpenAPI/TS contracts and fail on unexpected diff. Validate Alembic migrations and compose configuration.
- Build CPU images; use non-root runtime users and multi-stage builds. Add dependency audit (`pip-audit` or equivalent, pnpm audit), secret scanning and optional SBOM/container scan. Triage failures explicitly; do not ignore every vulnerability.
- License inventory: code, weights, exported models, datasets, demo fixtures and fonts/icons; include attribution and distribution conditions. Don't check in model weights or private footage by default.
- Protect main with required checks if the repository owner chooses; no claims of CI passing until actual workflow runs are verified.

## 18. Implementation milestones and acceptance criteria

### M0 — Repository and deterministic foundation

- [ ] Initialize monorepo, lockfiles, local Compose, Makefile, environment validation, ADRs, license and model manifest.
- [ ] Start PostgreSQL/Redis, apply migrations, seed local demo, run API and Next.js dashboard.
- [ ] Provide fake detector and synthetic fixtures for predictable CI.
- Gate: fresh checkout instructions work without camera, weights or paid accounts; tests execute successfully.

### M1 — Real detection vertical slice

- [ ] Implement native/CPU detector adapter, approved weight download, warmup, image normalization and normalized boxes.
- [ ] Browser webcam permission flow, bounded JPEG WebSocket, frame/result correlation, Canvas overlay and controls.
- [ ] Display actual runtime, confidence, FPS and latency. Demo mode clearly labeled.
- Gate: real webcam detects at least several supported classes on an authorized scene; boxes align with video; denied permission, model absence and disconnect handled. No fabricated metrics.

### M2 — Tracking, counting, persistence

- [ ] ByteTrack per session, track epoch, current vs unique counts, zone editor and finite directional line crossing.
- [ ] Persist events/aggregates with ownership, session history, exports and deletion.
- Gate: synthetic fixture produces expected counts without repeated crossings; two sessions are isolated; stored history matches emitted events; restart cleanup works.

### M3 — Offline video pipeline

- [ ] Private bounded upload, validated decoding, outbox, Celery/Redis, leases, progress, retry and cancel.
- [ ] Reports and optional annotated export, retention and full deletion.
- Gate: authorized demo clip completes end-to-end; invalid media rejected; duplicate delivery doesn't duplicate events; worker interruption recovers; cancel leaves no accessible partial artifacts.

### M4 — WebRTC and mobile experience

- [ ] aiortc offer/answer, ICE connectivity and bounded processing; result metadata WS, explicit fallback.
- [ ] HTTPS LAN guide, camera facing selection and mobile layout.
- Gate: live streaming works on tested desktop browser; phone path manually verified if device available, otherwise document unverified status and exact reproduction steps. No active stream after stop or navigation.

### M5 — Hand and pose modes

- [ ] MediaPipe Tasks with approved assets, normalized landmarks, simple gesture and repetition counter.
- Gate: prerecorded authorized samples produce valid landmarks and synthetic counter tests pass; missing joints or occlusion handled gracefully. UI distinguishes modes and their capabilities.

### M6 — ONNX and benchmarking

- [ ] Export verified compatible model to ONNX; compare baseline, ONNX CPU and supported macOS providers.
- [ ] Benchmark CLI, report dashboard and quality evaluation on documented labeled data.
- Gate: actual runs record hardware, model hash, metrics, warmup and fixture; parity tolerances tested; unavailable providers displayed accurately.

### M7 — Custom training experiment

- [ ] Dataset validator, CLI training/evaluation, manifest, export/registration and reproducibility docs.
- Gate: small licensed sample dataset and repeatable command; actual training smoke if resources permit; disclose whether full training/test evaluation was completed.

### M8 — Hardening and portfolio release

- [ ] Complete auth and isolation checks, retention, bounded capacity, failure/recovery tests, observability dashboards and CI.
- [ ] Finish docs, license review, screenshots from actual app, benchmark artifacts, demo recording with authorized media and an interview guide.
- Gate: local E2E + integration + quality checks pass; no unresolved critical security issues; feature matrix explicitly marks verified, partially verified or planned; setup reproduces from clean checkout.

Do not mark future milestones completed solely because interfaces were scaffolded. If a dependency blocks a milestone, implement a documented safe fallback, record what is unavailable and continue with independent work.

## 19. Configuration and environment contract

Create typed configuration with validated ranges and fail-fast errors. Use `.env.example` with placeholders and documented defaults. Never commit actual passwords, CA private keys or tokens.

```dotenv
APP_ENV=development
API_HOST=127.0.0.1
API_PORT=8000
WEB_PORT=3000
DATABASE_URL=postgresql+psycopg://objectlens:CHANGE_ME@127.0.0.1:5432/objectlens
REDIS_URL=redis://127.0.0.1:6379/0
SESSION_SECRET=GENERATE_LOCALLY
ALLOWED_ORIGINS=http://localhost:3000
MODEL_MANIFEST=models/manifest.json
MODEL_DIR=.local/models
MEDIA_DIR=.local/media
INFERENCE_RUNTIME=auto
INFERENCE_DEVICE=auto
DEMO_MODE=false
MAX_LIVE_SESSIONS=2
FRAME_QUEUE_SIZE=1
MAX_FRAME_BYTES=1048576
MAX_FRAME_WIDTH=1920
MAX_FRAME_HEIGHT=1080
INFERENCE_SIZE=640
TARGET_SUBMIT_FPS=8
DEFAULT_CONFIDENCE=0.45
MAX_UPLOAD_BYTES=104857600
MAX_VIDEO_DURATION_SECONDS=300
MAX_OFFLINE_JOBS=1
LIVE_IDLE_TIMEOUT_SECONDS=30
EVENT_RETENTION_DAYS=7
MEDIA_RETENTION_HOURS=24
OTEL_ENABLED=false
```

Adapt hostnames for Compose internal networking rather than using host loopback from inside a container. Validate secrets on non-demo startup. Use secure-cookie and allowed-origin settings appropriate to localhost development or explicit HTTPS LAN profile. Ensure port conflicts are configurable. Report current limits in `/capabilities` and document how to adjust safely. The environment values above are initial proposals, not pre-benchmarked optimal settings.

## 20. Documentation deliverables

The implementation must include a clean public `README.md` and retain this implementation brief as `IMPLEMENTATION.md`. README is for recruiters and contributors, not a duplicate of the entire spec.

Required README sections:
1. Name, tagline, short product explanation and screenshot/GIF from the actual application.
2. Features and status (implemented vs planned), including limits of the detector and track IDs.
3. Architecture diagram and why WebSockets MVP -> WebRTC, bounded concurrency, native MPS vs Docker CPU.
4. Tech stack and exact prerequisites, setup, commands, demo without camera, browser permission and phone HTTPS guide.
5. Model manifest and licensing, third-party credits, privacy and authorized camera/video use.
6. Benchmark table populated only from actual measured reports, including hardware, fixture, model and runtime. No fictional FPS or accuracy.
7. Test commands, CI status only if verified, known limitations and roadmap.

Additional docs:
- `docs/architecture.md`: component diagram, sequence diagrams, data and concurrency flows, contracts.
- `docs/security.md`: threat model, auth/session model, media sandboxing, privacy and data retention.
- `docs/runbooks/local-setup.md`: native macOS and Docker CPU, model downloads and troubleshooting.
- `docs/runbooks/mobile-camera.md`: permission/HTTPS/ICE troubleshooting.
- `docs/runbooks/operations.md`: failures, worker leases, stale sessions, migrations and backup limitations.
- `docs/models.md`: detector capabilities, licenses, ONNX export settings, training and evaluation.
- `docs/benchmarks.md`: methodology, actual measured results and limitations.
- `docs/verification.md`: commands, real outputs, platform/browser coverage and unresolved work.
- `docs/interview-guide.md`: architectural tradeoffs, backpressure, detection vs tracking, count reliability, MPS vs CPU, WebRTC, model licensing, security, testing and what would change for production.

## 21. Definition of done and final report

The implementation agent must return a concise final handoff containing:
- Completed milestone matrix with links to relevant code and documentation.
- Actual test counts, coverage if measured, and exact verification commands; explain any failures or skipped tests.
- Actual device/runtime and benchmark measurements; no fabricated claims or copied concept metrics.
- Setup instructions for Mac and CPU Compose, required explicit model downloads, demo credentials setup and known limits.
- Security decisions, license profile, dependency compatibility and unresolved risks.
- List of features not tested on real hardware (especially phone camera or MPS) and manual verification steps.

Minimum functional release: webcam detection with a real approved model, session-scoped tracking and counting, private authorized video analysis, dashboard/history, local setup, tests and docs. Extended release: WebRTC, hand/pose, ONNX benchmark and custom training workflow. If any extended feature is incomplete, state it prominently rather than claiming the full release.

## 22. GitHub repository setup

- Name: `objectlens`
- Description: `Local-first real-time object detection and tracking platform using Python, FastAPI, OpenCV, YOLO, ONNX Runtime, WebRTC and Next.js.`
- Topics: `python`, `fastapi`, `opencv`, `computer-vision`, `object-detection`, `object-tracking`, `yolo`, `pytorch`, `onnxruntime`, `bytetrack`, `mediapipe`, `webrtc`, `websocket`, `nextjs`, `typescript`, `docker`, `pytest`, `playwright`, `mlops`, `benchmarking`.
- Default branch: `main`; public portfolio repository only if the owner authorizes publication and the chosen license is compatible. For the default Ultralytics profile, use AGPL-3.0 and the appropriate third-party notices, not MIT-only.
- No private footage, credentials, large weights, personal datasets or unverified benchmark claims in commits.

## 23. Official technical references

Use current official documentation when verifying version-specific APIs and dependency compatibility:

- Ultralytics license: https://www.ultralytics.com/license
- Ultralytics tracking: https://docs.ultralytics.com/modes/track
- Ultralytics ONNX export: https://docs.ultralytics.com/integrations/onnx
- PyTorch MPS: https://docs.pytorch.org/docs/stable/notes/mps.html
- Apple PyTorch acceleration: https://developer.apple.com/metal/pytorch/
- ONNX Runtime: https://onnxruntime.ai/docs/
- aiortc: https://aiortc.readthedocs.io/en/latest/
- MediaPipe vision tasks: https://developers.google.com/edge/mediapipe/solutions/vision
- MediaPipe gesture recognition: https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer
- Browser camera API: https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia
- FastAPI: https://fastapi.tiangolo.com/
- OpenCV: https://docs.opencv.org/
- Celery: https://docs.celeryq.dev/
- Playwright: https://playwright.dev/docs/intro

## 24. Prompt for Claude Code

```text
Read IMPLEMENTATION.md completely and inspect the repository before modifying files.
Implement ObjectLens incrementally, following all milestones, architecture, data
contracts, local-first requirements, safety and privacy constraints, testing and
acceptance criteria. Start with the working webcam-to-detector-to-overlay slice.
Use Python/FastAPI, OpenCV, YOLO/PyTorch, ByteTrack, ONNX Runtime, MediaPipe,
WebRTC, WebSockets, PostgreSQL, Redis/Celery and Next.js as specified.
Verify model and dependency licenses before downloading or distributing anything.
Use native macOS MPS only when detected and tested, with reproducible Docker CPU
and deterministic demo fallbacks. Never require a paid service or upload footage.
Run real tests at each milestone. Do not stop at scaffolding and do not invent
benchmark measurements or mark unverified work complete. Produce the final
README, architecture docs, tests, actual benchmark reports and verification log.
Do not push or provision external resources without explicit authorization.
```
