# ObjectLens

**Detect. Track. Count. Understand.**

Local-first real-time object detection and tracking platform with a responsive dashboard, explicit
browser camera consent, session-scoped tracking, normalized zone/tripwire analytics, private
offline video analysis, optional pose/hands landmarks, ONNX Runtime comparison and reproducible
benchmarks. Built for Apple Silicon macOS (native PyTorch MPS) with a reproducible Linux CPU
Compose path. No paid cloud, no external inference API, no footage upload by default.

![ObjectLens live demo with synthetic simulated scene](docs/assets/live-demo.png)

*Actual screenshot from the running app in explicit simulated demo mode (synthetic shapes + fake
detector; never used for quality claims). See `docs/assets/overview.png` too.*

## Features and honest status

| Area | Status | Notes |
|---|---|---|
| Live camera + demo dashboard | **Verified (fixture/fake camera)** | Explicit Start, front/rear + device selector, pause/resume/stop, model/runtime/mode/resolution, confidence slider, class filter, WS JPEG and WebRTC selector. Physical webcam manual check listed in `docs/verification.md`. |
| Real detector (YOLO11n) | **Verified locally** | Official AGPL-3.0 checkpoint, checksum-pinned; PyTorch MPS verified with smoke inference and fallback to CPU; ONNX Runtime CPU/CoreML compared on fixed fixture. |
| Tracking & counting | **Verified** | ByteTrack-style session-local tracker (Kalman + two-stage high/low confidence association + Hungarian matching), epoch scoping, active vs unique counts, current class counts. Track IDs are anonymous and can change after occlusion, loss or restart — not identities. |
| Zones & tripwires | **Verified** | Revisioned normalized polygon zones (3–32 points, finite, non-self-intersecting) and finite directional tripwires; bottom-center/center anchor; entry/exit/dwell/crossing events with hysteresis, cooldown, track-loss reason and deterministic event keys. |
| Offline video pipeline | **Verified** | Bounded streamed upload, ffprobe validation, opaque private storage (0600), transactional outbox -> Redis/Celery, leases/CAS progress, cancellation, retry/backoff, stale-lease recovery, metadata-only JSON/CSV artifacts, explicit opt-in annotated MP4, retention cleanup and full deletion. |
| WebRTC | **Partial** | aiortc offer/answer, ownership/CSRF validation, recvonly video into the same bounded mailbox, metadata over authenticated WS, connection monitoring, cleanup, explicit fallback to JPEG WS. Full browser media session / Safari / phone LAN HTTPS not verified on hardware in this run. |
| Pose & hands | **Partial** | Optional MediaPipe Tasks (official checksummed assets), landmark canvas, rule-based open palm/fist, experimental curl/squat counter with joint-angle hysteresis. Synthetic tests + pose smoke on bus.jpg; real hand/exercise video not verified. |
| ONNX & benchmarks | **Verified locally** | Export, graph check, PyTorch/ONNX parity on fixture, measured latency/throughput reports via CLI, worker/API and dashboard. |
| Custom training workflow | **Partial** | Dataset validator, CLI training/evaluation, experiment manifests, export/registration path. No full real-dataset training/evaluation claim; synthetic example only. |
| Hardening & docs | **Partial** | Auth, CSRF, ownership, limits, retention, metrics, log redaction, CI workflow, runbooks. CI workflow not executed remotely; manual browser/mobile checks pending. |

**Limits:** detector classes are the 80 COCO classes only; unknown objects may be missed or
mislabeled. Low confidence, occlusion, motion blur, poor lighting and tiny objects reduce quality.
Counts degrade when the detector/tracker fails. Detection confidence is not a calibrated
probability. Zone/tripwire counts are event-based, not a guarantee of physical accuracy. This is not
a safety-critical system; see `docs/interview-guide.md`.

## Architecture

```mermaid
flowchart LR
  B[Browser camera / demo scene] -->|WS JPEG packets or WebRTC RTP| G[FastAPI live gateway]
  G --> M[Latest-frame mailbox\nsize 1 + in-flight guard]
  M --> W[Per-session worker thread\nbounded by MAX_LIVE_SESSIONS]
  W --> D[Approved detector\nPyTorch MPS / ONNX Runtime]
  D --> T[Session ByteTrack\nepoch scoped]
  T --> Z[Zone & tripwire engine]
  T --> L[Optional MediaPipe landmarks]
  W -->|JSON metadata WS| B
  W --> P[(PostgreSQL\nsessions, events, buckets)]
  U[Authorized video upload] --> S[Private local storage\nopaque keys, 0600]
  U --> P
  P --> O[Outbox dispatcher\nFOR UPDATE SKIP LOCKED]
  O --> R[(Redis queues)]
  R --> C[Celery worker\noffline / benchmarks / maintenance]
  C --> S
  C --> P
  P --> F[Next.js dashboard]
```

**Why WebSockets MVP first:** the browser already displays its own camera locally; sampled JPEG
frames + versioned binary header + JSON metadata over the authenticated WS gives a simple,
auditable loop with one-credit backpressure and bounded server memory. **Why WebRTC:** when it
works it avoids re-encoding JPEG and uses DTLS/SRTP, but needs signaling, ICE and clock-domain
handling; it is implemented as an opt-in transport with explicit fallback to bounded WS JPEG and no
duplicate frames on both transports. **Why bounded concurrency:** one mailbox slot + one in-flight
frame per session, one worker thread per session, max 2 live sessions, max 1 offline job by
default; stale frames are dropped with reasons and counted instead of creating unbounded queues.
**Native MPS vs Docker CPU:** native macOS `uv` runs PyTorch MPS after a real smoke inference
(fallback logged); Docker Desktop's Linux VM cannot use Apple Metal, so Compose is explicitly a
CPU inference profile. ONNX Runtime CoreML is separate from PyTorch MPS and benchmarked separately.

More detail: `docs/architecture.md`, ADRs in `docs/decisions/`.

## Tech stack & prerequisites

- Python **3.12** (locked wheels verified for arm64 macOS; 3.11/3.12 acceptable), `uv 0.13.x`
- FastAPI, Pydantic v2, SQLAlchemy 2 (async API + sync worker), psycopg 3, Alembic
- OpenCV 5.1.0 (one wheel distribution; see `docs/decisions/0003-dependencies-and-opencv.md`)
- Ultralytics YOLO 8.4.244 + PyTorch 2.15.0 (MPS), ONNX Runtime 1.32.0
- ByteTrack-style tracker implemented in-repo, NumPy Hungarian/Kalman
- MediaPipe 1.4.0 Tasks (optional `landmarks` extra), aiortc 1.17.2, PyAV 19.1.0, FFmpeg 8.1
- PostgreSQL 16, Redis 7, Celery 5.4
- Next.js 15.5.31, React 19.1, TypeScript 5.9, Tailwind 3.4, Recharts, TanStack Query, Zod
- Prometheus/Grafana/OTel optional; pytest/Ruff/mypy, Vitest/Testing Library, Playwright

Local tools used for verification: Apple M4 Pro (14-core, arm64), macOS, Python 3.12.16, uv
0.13.16, Node 24.22.2, pnpm 12.29.0, Docker 28.3.0, FFmpeg 8.1, PostgreSQL 16 container, Redis 7
container. Port defaults in `.env.example`: API `127.0.0.1:8000`, web `127.0.0.1:3000`, Postgres
`127.0.0.1:5432`, Redis `127.0.0.1:6379`; all are configurable (`API_PORT`, `WEB_PORT`,
`DB_HOST_PORT`, `REDIS_HOST_PORT`, ...). Local bindings are loopback by default.

## Local setup (macOS native + PostgreSQL/Redis in Docker)

```bash
# 1. Check prerequisites, create .env with generated local secrets (0600)
make bootstrap

# 2. Start PostgreSQL 16 + Redis 7 on loopback
make up

# 3. Apply Alembic migrations (empty DB upgrade verified; downgrade tested)
make migrate

# 4. Explicit approved model download (checksum verified, no startup downloads)
make models

# 5. Seed a local account with a generated password (no default public password)
make seed                      # prints credentials and writes .local/seed-credentials.txt (0600)
# deterministic dev seeding: SEED_EMAIL=... SEED_PASSWORD=... make seed

# 6. Run API (native PyTorch MPS when verified) and dashboard in separate terminals
make api                       # http://127.0.0.1:8000
make web                       # http://localhost:3000 (Next.js proxy -> API)

# 7. Offline jobs & benchmarks (separate terminal)
make worker
```

Open `http://localhost:3000`, sign in with the seeded account, then:
- **Live** -> choose Simulated demo (requires demo mode) or Camera/phone -> Start.
- **Videos** -> upload `datasets/fixtures/synthetic-demo.mp4` (or an authorized clip) -> Analyze.
- **Benchmarks** -> run comparison (requires worker + exported ONNX artifact).

### Demo without camera or weights

```bash
make up && make migrate && make seed
make demo        # API with DEMO_MODE=true + dashboard; prints URL
```

Choose **Simulated demo** on `/live`. It streams a synthetic scene of colored shapes through the
real bounded WebSocket pipeline with a deterministic fake detector. It is prominently labelled
`SIMULATED · fake detector`; it is not real recognition or model quality. No weights are needed.
The synthetic fixture also demonstrates offline jobs (`datasets/fixtures/synthetic-demo.mp4`).

### ONNX export & benchmarks

```bash
make export-onnx MODEL=yolo11n   # opset 17, static 640, graph check + fixture parity; records checksum
make benchmark MODEL=yolo11n RUNTIME=pytorch,onnx,onnx-coreml
```

### Tests

```bash
make test                 # unit + contract + fast fake-mode vision tests (no Docker)
make test-vision          # vision adapter tests (no real weights required)
make test-real-models     # opt-in real checkpoint smoke / ONNX parity (needs make models + export-onnx)
make test-integration     # PostgreSQL + Redis Testcontainers integration + security suites (Docker)
make test-e2e             # Playwright; requires running API (DEMO_MODE=true), web, worker & seeded E2E user
make lint && make typecheck
```

Actual results from the verification run are in `docs/verification.md` (commands, counts, caveats).

### Full CPU Compose path

```bash
make bootstrap
make models                     # host .local/models is mounted read-only into containers
docker compose --profile cpu up --build
# optional observability: docker compose --profile observability up -d
make down                       # stops without destroying named volumes
```

Inside Compose, API/worker use `postgres:5432` and `redis:6379` service names, media/artifacts use
named volumes, and inference is CPU (Linux VM cannot use Apple Metal). Port bindings remain
loopback. No Docker socket mount, no privileged containers. Prometheus scraping uses
`METRICS_ALLOW_PRIVATE=true` only on the internal Compose network; native default blocks non-local
`/metrics` without auth.

### Phone camera over LAN (HTTPS requirement)

`localhost` is a secure context on the computer, but a phone opening `http://<LAN-IP>:3000` is not;
browsers block `getUserMedia` on plain HTTP LAN origins and secure cookies/WSS need TLS. Use an
opt-in locally trusted HTTPS setup (Caddy reverse proxy with a local CA trusted on the phone) —
never disable browser security. Exact steps, firewall/ICE notes, iOS/Android caveats and recovery
from denied permissions are in `docs/runbooks/mobile-camera.md`.

Safari/Chrome notes: camera starts only on the explicit Start click, uses `audio: false`,
`muted`, `playsInline`, releases tracks on stop/unmount, and displays errors for permission denial,
missing device, busy camera and insecure context. Mirroring is a local preview transform mirrored
once in overlay mapping; the image sent to the server is unmirrored.

## Model manifest, licensing, privacy

- **Application license: AGPL-3.0-or-later** (`LICENSE`). Ultralytics YOLO code and official
  weights are AGPL-3.0; ONNX export does not change license obligations. See
  `docs/decisions/0001-model-licensing.md` and `docs/THIRD_PARTY_NOTICES.md`.
- `models/manifest.json` pins id, family, task, official URL, SHA-256, input size, COCO label map,
  license, runtimes, export settings and benchmark status. `models/landmarks.json` pins MediaPipe
  assets. Only manifest entries under `MODEL_DIR` with matching checksums can load; arbitrary
  user-supplied model binaries/URLs are refused. No hidden model download at startup.
- Demo/test fake detector requires explicit `DEMO_MODE=true` or `APP_ENV=test` and is restricted to
  the `demo-synthetic` model id.
- Authorized demo media: `datasets/fixtures/bus.jpg` (Ultralytics AGPL sample, attributed) and
  `demo-bus.mp4` derivative; synthetic fixtures/datasets generated by this project are CC0-1.0.
  No private footage is included.
- Privacy defaults: no microphone, no background capture, no recording by default; live sessions
  store metadata events/aggregates only (never raw frames). Uploaded videos use opaque keys in
  private local storage (`0600`); retention defaults: live events 7 days, media/artifacts 24 hours.
  Optional annotated export is explicit opt-in and expires with the source video. Deletion removes
  media, events, derived artifacts and stale jobs. No face recognition, re-identification,
  demographic inference, license plate lookup or cross-camera tracking. No external telemetry by
  default. Retention/backup limitations are documented in `docs/security.md` and
  `docs/runbooks/operations.md`.

## Actual measured benchmarks (Apple M4 Pro, 2026-12-17)

Source: `docs/benchmarks/m4pro-benchmark.json` / `.csv` (generated by `scripts/benchmark.py`).
Model: `yolo11n` (SHA-256 `0ebbc80d…4ee1`), ONNX SHA-256 `9da35bd8…f5f0`; fixture:
`datasets/fixtures/bus.jpg` (810×1080, SHA-256 `c02019c4…bc63`), 30 timed iterations, 5 warmup,
input 640, conf 0.25, IoU 0.50, image pre-decoded and repeated in memory (decode excluded), PyTorch
MPS synchronised around timed calls. Hardware: Apple M4 Pro, 14 cores, arm64, macOS; Python
3.12.16, PyTorch 2.15.0, ONNX Runtime 1.32.0, OpenCV 5.1.0, Ultralytics 8.4.244.

| Runtime | Device | Mean ms | p50 ms | p95 ms | p99 ms | Throughput FPS | Cold start ms | Outputs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch (MPS) | mps | 8.94 | 8.77 | 10.53 | 11.02 | 111.84 | 2505.9 | 5 (bus + 4 person) |
| ONNX Runtime (CPU) | cpu | 22.19 | 21.97 | 23.10 | 23.59 | 45.06 | 96.3 | 5 |
| ONNX Runtime (CoreML) | coreml | 6.65 | 6.65 | 6.94 | 6.96 | 150.28 | 2027.9 | 5 |

Parity on fixture (class-aware greedy IoU≥0.3 matching, reference PyTorch): PyTorch vs ONNX CPU:
100% class agreement, mean IoU 0.9711, min IoU 0.9394, max |Δconf| 0.225 (preprocessing interpolation
and NMS ordering differences; within documented tolerances) — passed. PyTorch vs ONNX CoreML: 100%
class agreement, mean IoU 0.9701, max |Δconf| 0.2181 — passed.

These are detector benchmark numbers measured on one decoded fixture, **not** camera end-to-end
latency or dataset mAP/accuracy. Earlier quick shell runs and other hardware will differ; no
fictional FPS or accuracy claims. Methodology/limitations: `docs/benchmarks.md`.

## Documentation map

- `docs/architecture.md` — components, sequences, concurrency, contracts
- `docs/security.md` — threat model, auth, sandboxing, retention, privacy
- `docs/runbooks/local-setup.md`, `mobile-camera.md`, `operations.md`
- `docs/models.md`, `docs/benchmarks.md`, `docs/implementation-plan.md`, `docs/verification.md`
- `docs/interview-guide.md` — tradeoffs and what would change for production
- `docs/decisions/` — ADRs (licensing, architecture/concurrency, dependencies/OpenCV)
- `docs/THIRD_PARTY_NOTICES.md`, `models/README.md`, `datasets/manifest.json`, `packages/contracts/`

## Known limitations & roadmap

- Physical webcam on target Mac, Safari, iOS/Android LAN HTTPS and a full browser↔aiortc media
  session are manual verification items (see `docs/verification.md`).
- Hand landmarks on real hand samples and exercise counting on real video are unverified;
  experimental counters are not medical advice or identity recognition.
- Full custom training/evaluation on a licensed real dataset is not performed; dataset validator,
  CLI training/evaluation manifests, export/registration path and synthetic smoke are provided.
- Live session state is process-local (single gateway worker). Horizontal scaling requires session
  affinity or a coordinator; only the offline worker scales independently today.
- Backups/restore are local-volume operator responsibilities; AGPL source disclosure obligations
  apply if a modified service is exposed over a network.
- CI workflow is committed but not executed on GitHub from this environment (no remote push).
