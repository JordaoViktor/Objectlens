# ADR 0002 — Modular monolith, bounded live runtime and job queues

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

ObjectLens must run live camera inference with bounded memory/latency while also running offline
video analysis and benchmarks on the same local machine. It must work on Apple Silicon (native
PyTorch MPS) and in a reproducible Linux CPU Compose path, without paid cloud services.

## Decision

1. **Modular monolith + separate offline worker.** FastAPI hosts REST, WebSocket live sessions,
   WebRTC signaling and process-local live runtime. Celery workers consume Redis queues for offline
   media (`offline`), benchmark suites (`benchmarks`), and maintenance (`maintenance`) with
   `prefetch_multiplier=1`, late ack and job-level leases/version CAS. Live inference is not a
   Celery task per frame.
2. **Bounded latest-frame mailbox.** Each live session accepts one pending frame plus one in-flight
   frame. New frames replace pending frames and increment `dropped_frames` with an explicit reason;
   out-of-order/duplicate sequence numbers and oversized/corrupt packets are rejected before
   inference. Frame credit is one outstanding frame per browser.
3. **Dedicated session worker thread.** Every active session owns one worker thread (admission
   controlled by `MAX_LIVE_SESSIONS=2` by default) and one detector instance. Blocking decode,
   inference, tracking and zone updates never run on the ASGI event loop. Stop sets a stop flag,
   waits for in-flight work to finish, flushes the bounded persistence writer, closes RTC peers
   and closes the pipeline; results for stopped sessions are discarded. Threads are not force
   killed.
4. **Per-session mutable state.** ByteTrack state is per session/epoch; track IDs reset on restart
   (`track_epoch` increments). No shared mutable tracker. Shared weights remain on disk and each
   session loads its own detector context (acceptable for the two-session cap; scaling out live
   sessions horizontally requires session affinity or an external coordinator, out of scope).
5. **WebSocket JPEG first, WebRTC as media alternative.** The browser sends versioned binary
   packets `[u8 version=1][be u32 seq][be u64 monotonic_ms][JPEG]`; metadata remains JSON over the
   authenticated WebSocket. WebRTC (aiortc) uses the same mailbox and metadata WS, sends no
   duplicate JPEG frames, and explicitly falls back to WS JPEG on negotiation/ICE failure. Hybrid
   browser visuals are synchronized by frame_id for WS; RTC metadata uses server PTS and overlays
   expire after 1.5 s rather than displaying stale boxes.
6. **Persistence.** PostgreSQL is the source of truth for users, sessions, config revisions, zones,
   events, metric buckets, videos, jobs, outbox, artifacts and benchmarks. Private local storage
   holds opaque-key media/artifacts with 0600 files. No frames are stored in PostgreSQL/Redis by
   default. Live persistence runs in a bounded writer queue (256 results, 50-row batches); failures
   are counted and surfaced; events are durable only after commit.
7. **Offline pipeline.** Upload streams into bounded private storage, is verified by ffprobe
   (container/codec/duration/dimension limits), and creates video + session + job + outbox in one
   transaction. Outbox dispatcher uses `FOR UPDATE SKIP LOCKED` and backoff. Worker claims jobs with
   lease/version CAS, samples frames by source PTS, writes idempotent `event_key` rows, monotonic
   progress, checks cancellation between batches, removes partial artifacts on cancel/failure, and
   finalizes with CAS to avoid cancellation races. Stale leases are requeued with capped attempts.
8. **Runtime device selection.** `device=auto` tries PyTorch MPS only after an actual smoke
   inference and falls back to CPU with a logged reason. ONNX Runtime uses CPUExecutionProvider as
   portable baseline; CoreMLExecutionProvider is optional and separately benchmarked, never called
   PyTorch MPS. Docker Desktop Linux VM is treated as CPU inference.

## Consequences

- Single live gateway process per deployment. Offline worker can scale independently.
- Live session state is lost on process crash; stale sessions are expired by cleanup.
- Browser RTC latency is not comparable across clock domains and is labelled accordingly.
