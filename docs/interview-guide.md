# Interview guide — ObjectLens design tradeoffs

## 1. Overall shape: why a modular monolith + one worker?

Streaming live vision and offline batch media have very different resource and failure profiles.
Live frames must never be Celery tasks per frame (broker/worker overhead and unbounded queue risk),
so live sessions live in the FastAPI process with a bounded per-session runtime. Offline jobs are
long-running, crash-recoverable and need leases/retries, which Celery + Redis + an outbox handle
well. Shared domain/vision code is pure Python modules; PostgreSQL is the single source of truth.
This keeps operational surface small (no unnecessary microservices) while separating capacity.

## 2. Backpressure and bounded concurrency

Browser submits sampled JPEG frames only after an explicit Start; one outstanding frame credit is
enforced client-side (`bufferedAmount` check + timeout). Server validates header/size/sequence
before touching a decoder, then puts the frame into a latest-frame mailbox (one pending + one
in-flight). If a newer frame arrives while one is pending, the older is dropped and counted with a
reason instead of growing a queue. Each live session owns one worker thread bounded by
`MAX_LIVE_SESSIONS` admission control; inference runs off the ASGI event loop so REST/health stay
responsive. Stop waits for in-flight work to finish before closing the detector (threads cannot be
forcibly cancelled); results for stopped sessions are discarded and persistence is flushed through
a bounded writer queue. This is the core "bounded memory under overload" story.

## 3. Detection vs tracking

Detection gives per-frame boxes with class/confidence. Tracking associates detections across time
with a Kalman constant-velocity filter + ByteTrack-style two-stage association (high-confidence
first, low-confidence second) using Hungarian assignment and IoU/class consistency. Track IDs are
scoped to `(session_id, track_epoch, track_id)`, are anonymous and may change after occlusion/loss
or restart — they are not person identities and no re-identification is done. We report visible
active objects separately from unique observed tracks and directional line/zone events; these
numbers answer different questions and can legitimately differ.

## 4. Count reliability

Zone counting uses the bbox bottom-center by default (ground-like scenes) or center; polygon
validation rejects degenerate/self-intersecting normalized shapes. Entry/exit requires consecutive
observations (hysteresis) and cooldown debounce; initial appearance inside a zone is not counted as
an entry by default; lost tracks emit an explicit exit with reason `track_lost`; tripwires require
a finite segment intersection with side transition, not merely crossing an infinite line. Dwell
uses source timestamps, not assumed 30 FPS. Counts still degrade with detector/tracker failures,
occlusion, and wrong anchor choice; deterministic event keys make offline retries idempotent and
tests use synthetic trajectories for crossing/occlusion/reappearance. No claim of universal
recognition or calibrated probabilities.

## 5. PyTorch MPS vs ONNX Runtime vs Docker CPU

Apple Silicon MPS is fast and native (measured 8.94 ms/frame mean detector call for yolo11n at 640
on M4 Pro). We only enable it after `torch.backends.mps.is_available()` and an actual smoke
inference; failures fall back to CPU and log the reason. ONNX Runtime CPU is the portable baseline
(22.19 ms measured); CoreML EP was available here (6.65 ms) but is distinct from MPS and separately
benchmarked/fallback-guarded. Docker Desktop runs a Linux VM without Apple Metal, so Compose is a
CPU profile by design; we don't promise Metal passthrough. Every report records provider/device,
hardware, hashes, warmup and iterations; parity checks compare class agreement/IoU/confidence on a
fixed fixture rather than requiring exact tensor equality.

## 6. WebSockets vs WebRTC

WS JPEG MVP was built first: easy auth, versioned binary framing, frame_id correlation, browser
clock E2E measurement, trivial fallback. WebRTC adds media efficiency/privacy in transit (SRTP) but
brings SDP/ICE/clock-domain complexity. Our aiortc path consumes `track.recv()` frames into the same
mailbox while metadata stays on the authenticated WS; duplicate JPEG WS frames are disabled when
RTC is active; ICE gathering is complete before returning the answer; failures cleanly fall back to
WS with a new epoch. Clock domains differ: WS overlays correlate by frame_id; RTC overlays expire
after 1.5 s and RTC latency is labelled N/A. This was intentionally scoped—full browser RTC media
verification remains a manual step, and we say so instead of claiming it.

## 7. Model licensing

Ultralytics YOLO code/weights are AGPL-3.0. The initial MIT license was incompatible, so before
downloading/distributing weights we switched the project to AGPL-3.0-or-later, documented third-
party notices and output/source obligations, and noted that ONNX export does not change licensing.
A closed-source owner would need a separately vetted permissive detector adapter/weights or a
commercial license. Models are allowlisted by manifest with SHA-256, plain filenames confined to
`MODEL_DIR`; arbitrary `.pt`/`.onnx` upload/loading is refused; no startup downloads. Test-only fake
detector is gated to explicit demo/test mode and never presented as quality.

## 8. Security and privacy

Threat model includes untrusted frames/media/models, CSRF/cross-origin WS, resource exhaustion and
accidental footage disclosure. Mitigations: Argon2id, opaque HMAC-hashed server sessions, cookie
flags, CSRF double-submit verified server-side, Origin checks on WS, ownership checks everywhere
(404 for cross-user), rate limits, streaming body limits, PIL dimension checks before JPEG decode,
ffprobe allowlists + file-only PyAV protocol whitelist + opaque 0600 storage, bounded queues,
metrics protection and log redaction. Defaults store metadata only (no live frames), retention 7
days events / 24 h media, deletion removes files/rows, opt-in annotated export explicit. Non-goals
(face recognition, re-identification, covert capture, emotion/health inference, safety-critical
decisions) are explicit. We avoid claiming kernel sandboxing; containers are non-root, resource
isolation is runtime responsibility.

## 9. Testing strategy

- Unit: geometry/hysteresis/cooldown/finite tripwire, letterbox inverse/rotation, NMS/YOLO decode,
  tracker crossing/occlusion/low-confidence/instance isolation, exercise state machine, landmarks
  gesture, frames malformed/oversized, storage traversal/permissions, state transitions, evaluator
  math, dataset leakage, bounded runtime mailbox/worker ordering.
- Contract: OpenAPI snapshot drift check, required routes, error envelope, JSON Schema validation
  of WS messages; frontend Zod rejects malformed/unknown/version-mismatch payloads; binary frame
  protocol tests on both sides.
- Integration (Testcontainers Postgres 16 + Redis 7): auth/CSRF/rate-limit, lifecycle + revisions,
  ownership, zones revisions, live WS fake frames -> tracking/zones/events/analytics/export,
  cross-session isolation, outbox retry/backoff, worker success/duplicate delivery/cancel/annotated
  export/deletion, stale lease recovery, retention, empty-DB migration up/down/up.
- Security: unauthorized REST/WS/RTC/jobs/artifacts, cross-user resources, bad Origin, token
  revocation, upload/body limits, metrics protection, log redaction.
- Frontend: Vitest/Testing Library for overlay coordinate mapping (letterbox, mirror once, pointer
  inversion), frame header packing, Zod schemas, UI primitives; Playwright E2E demo live/zone edit/
  events/export/delete, camera permission denied, fake camera, video upload/progress/report/cancel/
  delete, benchmark display, mobile layout. Real-model tests are opt-in (`real_model` marker) and
  skipped when weights are absent so CI stays deterministic.
- Gaps are documented (physical webcam/Safari/phone/RTC/manual, real hand/exercise video, full
  training on real dataset, remote CI execution).

## 10. What would change for production?

- Auth: OIDC/SSO, MFA, external secrets manager, short-lived signed session + refresh rotation,
  audit log; HTTPS everywhere; per-user quotas; HSTS/CSP at reverse proxy.
- Live scaling: move session state to a coordinator/Redis + sticky WS routing or dedicated media
  servers; worker pools with GPU autoscaling; explicit admission/queue policies; load shedding.
- Offline: object storage with server-side encryption, signed download URLs with short TTL,
  antivirus/content scanning, isolated decoder containers with seccomp/cgroups, resumable uploads,
  job priority/quota per user, dead-letter queues and alerting; backup/restore automation.
- Observability: worker OpenTelemetry metrics/tracing, dashboards for queue depth/lease age,
  structured alerting, redaction tests in CI.
- Vision: calibrated evaluation on licensed datasets, per-class metrics, drift monitoring, model
  registry/signing, quantized/tensorrt/CoreML benchmark matrix, deterministic tracking benchmarks
  (HOTA/IDF1) on labeled tracks, privacy-preserving on-device-only mode with explicit retention
  controls.
- License/compliance: legal review, SBOM, provenance for datasets/models, AGPL source offering
  mechanism for any hosted network deployment.
