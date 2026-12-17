# Architecture

## Components

```mermaid
flowchart TD
  subgraph Browser[Next.js dashboard]
    UI[App routes / React Query / Zod]
    CAM[Local video preview + Canvas overlay]
    CAP[Capture loop / optional RTCPeerConnection]
  end
  subgraph API[FastAPI modular monolith]
    R[REST /api/v1 + auth/CSRF]
    WS[WS /sessions/{id}/stream]
    RTC[POST /sessions/{id}/rtc/offer]
    MGR[LiveSessionManager\nadmission + sweeper]
    RT[LiveSessionRuntime\nmailbox + worker thread]
    PIPE[VisionPipeline\ndetector + ByteTrack + zones + landmarks]
    PW[PersistenceWriter\nbounded queue]
  end
  subgraph Storage
    PG[(PostgreSQL 16)]
    FILES[Private local storage\nmedia/ + artifacts/]
    REDIS[(Redis)]
  end
  subgraph Offline
    OUT[Outbox dispatcher]
    CEL[Celery workers\noffline / benchmarks / maintenance]
  end

  UI --> R
  CAM --> CAP -->|versioned binary frames| WS
  CAP -->|SDP| RTC
  RTC --> RT
  WS --> RT
  RT --> PIPE
  PIPE -->|metadata JSON| WS
  RT --> PW --> PG
  R --> PG
  R --> FILES
  R -->|upload| PG
  PG --> OUT --> REDIS --> CEL --> FILES
  CEL --> PG
```

## Live session sequence

```mermaid
sequenceDiagram
  participant B as Browser
  participant A as API
  participant L as LiveSessionRuntime
  participant P as Pipeline

  B->>A: POST /sessions (CSRF) -> CREATED rev1
  B->>A: POST /sessions/{id}/start
  A->>A: begin_start -> STARTING (epoch++ on restart)
  A->>A: build detector (checksum verified) + optional landmarks; warmup
  A->>L: create runtime (thread + mailbox)
  A->>A: status ACTIVE, store actual runtime/device
  A-->>B: session (ACTIVE)
  B->>A: WS /sessions/{id}/stream (cookie + Origin check)
  A->>L: subscribe queue
  L-->>B: session_state
  loop one outstanding credit
    B->>A: binary packet seq/ts/JPEG
    A->>L: validate header/size/seq -> latest-frame mailbox
    L->>P: process (thread, pipeline lock)
    P-->>L: detections, events, landmarks, latencies
    L-->>B: detections + metrics (frame_id)
    L-->>B: zone_event / landmarks messages
    L->>L: bounded persistence writer (events + metric buckets)
  end
  B->>A: PATCH config (expected_revision) -> config_ack
  B->>A: POST stop / WS close / idle timeout
  A->>L: stop -> finish in-flight, flush, close peers/detector
  A->>A: STOPPED/EXPIRED (expired only for idle timeout)
```

- One receiver loop and one sender task per WS connection; sender reads a per-subscriber queue.
- The runtime uses a thread-safe `Condition` mailbox (size 1 + in-flight frame). New frames
  replace a pending frame and increment `dropped_frames` with reason `overwritten`; invalid header,
  stale/duplicate sequence and size violations are rejected before inference.
- Frame dimensions always come from decoded pixels, never client metadata. Decoded coordinates are
  mapped to normalized `[x_min,y_min,x_max,y_max]` in the original source frame.
- Credentials/ownership are checked before accept; bad origin closes `4403`, missing/revoked auth
  `4401`, other user's session `4404`, inactive session `4409`, idle timeout `4408`.
- Stop waits for in-flight work and closes persistence/peers/detector; capacity remains reserved
  until the call actually returns. Results for stopped sessions are discarded.
- Live config updates (revisioned, optimistic concurrency) apply live: confidence/classes update
  detector filtering; tracker reset only on mode/input size/orientation changes with epoch bump;
  zone edits create new immutable revisions and rebuild the zone engine.

## Offline job sequence

```mermaid
sequenceDiagram
  participant U as Browser
  participant A as API
  participant DB as PostgreSQL
  participant O as Outbox dispatcher
  participant W as Celery worker
  participant S as Private storage

  U->>A: POST /videos (streamed, bounded, ffprobe validated)
  A->>S: write opaque key 0600
  A->>DB: Video READY + retention deadline
  U->>A: POST /videos/{id}/jobs
  A->>DB: Session + config rev + zones + Job QUEUED + Outbox (one txn)
  O->>DB: claim outbox rows FOR UPDATE SKIP LOCKED
  O->>W: publish analyze_job to offline queue (retry/backoff on failure)
  W->>DB: claim Job (lease, version CAS) / idempotent duplicate check
  W->>S: open media via PyAV (file protocol whitelist)
  loop sampled by source PTS
    W->>W: pipeline.process_frame (ByteTrack + zones)
    W->>DB: idempotent events (event_key unique) + metric buckets
    W->>DB: monotonic progress + lease renewal + cancel check
  end
  W->>S: write report JSON/CSV (+ optional annotated MP4) atomically
  W->>DB: artifacts + Job SUCCEEDED (CAS) or CANCELED/FAILED cleanup
```

- Cancel of QUEUED jobs is immediate; cancel of RUNNING sets `cancel_requested`, checked with
  progress updates and after processing; cancel/failure removes partial artifacts and derived
  events/metrics for the offline session. Terminal updates use CAS so cancellation cannot race a
  success commit.
- Stale RUNNING leases (worker crash) are requeued with capped attempts and jittered backoff; after
  max attempts job is FAILED `lease_expired`. Outbox publish failure increments attempts and
  schedules backoff. Tasks are idempotent via unique `event_key` and unique job lease ownership.
- `prefetch_multiplier=1`, `acks_late`, bounded queues; offline and benchmark queues are separate.

## Data model & contracts

- UUID primary keys, UTC timestamps, ownership constraints; indexes `(owner_id, created_at)` and
  `(session_id, timestamp_ms)`; status/range checks; `zones` unique `(zone_key, revision)`;
  `metric_buckets` unique `(session_id, bucket_start, class_id)`; `detection_events.event_key`
  unique; `outbox.event_id` unique; `artifacts.storage_key` unique; `videos.storage_key` unique.
- `metric_buckets` uses `class_id = -1` for session-level aggregate and per-class buckets for
  detections; buckets are 5 s aligned, additive sums plus greatest max active tracks/unique tracks.
- REST envelope: `{"error":{"code","message","details","request_id"}}`; validation errors return
  422 with field paths; pagination uses `limit/offset` + `total`.
- WebSocket JSON Schema v1: `packages/contracts/ws-messages.schema.json`; TypeScript Zod runtime
  validation in `apps/web/lib/schemas.ts`; OpenAPI snapshot + generated TS types in
  `packages/contracts/`. Binary frame header (network byte order):
  `u8 version=1 | u32 frame_id | u64 capture_timestamp_ms | JPEG bytes` (13-byte header).
- Track identity is `(session_id, track_epoch, track_id)`; epoch increments on restart and on
  mode/input-size/orientation changes; no cross-session IDs/re-identification.

## Concurrency & failure handling

| Area | Mechanism |
|---|---|
| Live capacity | `MAX_LIVE_SESSIONS=2` admission; one worker thread + detector per session; no unbounded tasks |
| Backpressure | latest-frame mailbox size 1, one outstanding frame credit client-side, `bufferedAmount` check, timeouts/credit reset |
| Persistence | bounded queue 256, batches up to 50, errors counted/logged and surfaced in metrics |
| Offline jobs | `MAX_OFFLINE_JOBS=1`; lease + version CAS; `FOR UPDATE SKIP LOCKED`; retry/backoff |
| Shutdown | stop accepting starts, stop/drain active sessions, join workers, flush writers, close pools, stop sweeper |
| Startup fallback | model missing -> capability/degraded state, auth/demo unaffected; MPS smoke failure -> CPU fallback logged |
| Runtime selection | `auto` only after smoke test; ONNX CPU baseline; CoreML separately probed; capabilities report actual providers |

## WebRTC synchronization notes

- JSF/WS frames correlate by `frame_id`; estimated end-to-end uses browser `performance.now()` on
  capture and receipt (same monotonic clock) and never subtracts server wall-clock.
- RTC media PTS is in a different clock domain than browser capture monotonic time. The server
  forwards source PTS from the incoming RTC frame; the browser overlay cannot correlate by
  `frame_id` to its local preview, so overlays are drawn as latest metadata and expire after 1.5 s
  of no detections. End-to-end latency is labeled N/A (PTS) for RTC; no false precision.
- When RTC is active, the browser does not send JPEG frames over WS (no duplicate media). Fallback
  to WS JPEG creates a fresh session/epoch explicitly.
