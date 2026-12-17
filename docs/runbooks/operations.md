# Runbook — operations, failures, leases, retention, backup limits

## Service topology & ports

- Native profile: API (`uvicorn`, single live gateway process), Celery worker + embedded beat,
  Next.js; dependencies Postgres/Redis from `make up`. Bind loopback by default.
- Compose CPU profile: `api`, `worker`, `web`, `postgres`, `redis` (+ `prometheus`, `grafana` in
  the `cpu`/`observability` profiles, `otel-collector`/`jaeger` in observability). Named volumes:
  `objectlens_pgdata`, `objectlens_redis`, `objectlens_media`, `objectlens_artifacts`,
  `objectlens_prometheus`, `objectlens_grafana`. Host `.local/models` mounted read-only.
- Health: `/health/live` liveness; `/health/ready` reports database and Redis separately (503 if DB
  down, 200 with `redis.ok=false` degraded). Missing vision model is a capability/degradation state,
  not a crash. `/metrics` is protected/local by default; Compose enables private-network scraping.

## Live session failures

- **Stale ACTIVE session after crash:** runtime state is process-local; cleanup marks stale
  live/demo sessions EXPIRED after `LIVE_IDLE_TIMEOUT_SECONDS + 5` (maintenance task every 300 s).
  API start on an ACTIVE session without runtime returns `stale_session_state`; POST `/stop` then
  restart (increments tracking epoch).
- **Worker thread inference exception:** frame error message emitted; decode/processing error
  counters incremented; session remains alive for subsequent frames. If detector fails fatally,
  stop session and inspect logs; service remains responsive.
- **Persistence failure:** `LivePersistenceWriter` catches DB errors, increments
  `objectlens_event_write_errors_total{kind="db_error"}` and surfaces `persistence_errors` in
  detections metrics; events are only durable after commit. Check Postgres health/credentials.
- **Idle timeout:** WS receiver timeout closes with 4408, session EXPIRED; sweeper also stops
  sessions with no activity. Pings from UI keep paused sessions alive while connected.
- **WebSocket auth/origin errors:** 4401 missing/expired/revoked auth, 4403 bad Origin, 4404 not
  owner, 4409 session not active. Check `ALLOWED_ORIGINS`, cookie hostname, session TTL/revocation.
- **MPS fallback:** logs include `accelerator_fallback` with reason; `/capabilities` reports actual
  PyTorch/MPS state and ONNX providers.

## Offline jobs, outbox and leases

- Job states: QUEUED -> RUNNING -> SUCCEEDED / FAILED / CANCELED. Terminal states immutable; retry
  via stale lease recovery creates/increments attempt (max `MAX_JOB_ATTEMPTS=3`) and a new outbox
  row with exponential backoff + jitter.
- Outbox dispatcher (Celery beat `dispatch_outbox_task` every 2 s, or `python -m
  objectlens.workers.outbox --loop`) claims unsent rows with `FOR UPDATE SKIP LOCKED`, publishes to
  `offline`/`benchmarks` queues, marks sent; failures increment attempts and schedule backoff (max
  8 attempts, last_error kept). Duplicate delivery is expected and safe (worker claim returns no-op
  for already terminal/running leased jobs).
- Worker crash / stale lease: `recover_stale_jobs_task` every 30 s finds RUNNING jobs with expired
  lease (`JOB_LEASE_SECONDS=120`, renewed on progress), cancels if `cancel_requested`, otherwise
  requeues or FAILED `lease_expired` after max attempts. Worker progress is monotonic via
  `greatest(progress, new)`; retries restart from source and deterministic `event_key` unique
  constraint prevents duplicate events (derived events/metrics for the offline session are cleared
  before each attempt).
- Redis interruption: worker cannot consume; outbox rows stay pending with backoff; readiness shows
  `redis.ok=false`; live inference continues; API non-inference endpoints remain responsive.
- DB interruption: readiness 503; API errors use 500 envelope; worker/outbox transactions rollback;
  recovery after DB returns (pool pre-ping). No data claim is made for uncommitted writes.
- Cancel: queued -> terminal CANCELED immediately; running -> sets `cancel_requested`, worker checks
  between batches and on final CAS; partial artifacts/events/metrics removed; worker also checks
  cancellation before finalize (`finalize_job_sync` requires not-cancelled for success).
- Video deletion while job runs: cancels/deletes job/session; worker sees missing rows/cancel and
  stops; storage files removed; artifact download returns 404.

## Retention & cleanup

- Celery beat `cleanup_retention_task` every 300 s (or `python -m objectlens.services.retention
  --loop`): expired videos + dependent jobs/sessions/artifacts/files; expired standalone artifacts;
  stale active live sessions -> EXPIRED; events and metric buckets older than
  `EVENT_RETENTION_DAYS`; expired auth sessions; sent outbox rows older than 2 days; temp artifact
  files older than 1 hour. Returns counts only, never content.
- Adjust retention via env (`EVENT_RETENTION_DAYS`, `MEDIA_RETENTION_HOURS`); upload can request
  `retention_hours` within validated range. Deleting data is immediate at DB/file level; backups and
  volume snapshots are operator-managed and not covered by app cleanup — apply same retention to
  backups and document any legal hold limitations.

## Migrations, backups and rollback

- Migrations via Alembic (`make migrate`). Upgrade from empty DB, downgrade to base and upgrade
  again are covered by integration test `test_empty_database_migration_upgrade_downgrade_upgrade`.
  Rollback notes: initial migration was generated with full table/constraint/index drops in
  `downgrade()` (destroys data); take a `pg_dump` before downgrading in non-test environments.
- Backup: `pg_dump` of `objectlens` DB + the media/artifacts directories/volumes; model weights can
  be re-downloaded via `make models` and ONNX re-exported (verify checksums). No automatic backup is
  configured. Redis holds transient queues/outbox dispatch state; Postgres outbox is source of truth.
- Verify backup restore by running migrations/ready check and a sample offline job.

## Observability

- Prometheus metrics: frames received/dropped (bounded reasons), inference/processing histograms
  (runtime/model/mode labels), active sessions gauge, jobs total/duration, decode errors, event
  write errors, API latency/errors by route template and status. Worker metrics are scraped from a
  separate process if exposing worker metrics is added; default deployment relies on API metrics +
  Celery logs; do not assume main-process counters include worker children. Grafana dashboard
  provisioned in `infra/grafana/dashboards/objectlens.json`; OTel optional via `OTEL_ENABLED=true`
  with collector/Jaeger profile (API requests only, not per-frame traces).
- Graceful shutdown: lifespan stops sweeper, stops active sessions (waits in-flight work, flushes
  writers, closes peers/detectors), disposes async engine. Celery warm shutdown drains current task
  then stops; `acks_late` + leases recover interrupted jobs.
