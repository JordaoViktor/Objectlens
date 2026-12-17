# Security, privacy and retention

ObjectLens is a local-first single-user/small-team local application. It does not claim production
auth certification; the threat model below covers the local deployment and explicit opt-in LAN
HTTPS profile.

## Threat model and mitigations

| Threat | Mitigation |
|---|---|
| Untrusted browser frames / decompression bombs | Fixed 13-byte versioned header; max encoded frame 1 MiB; PIL verifies JPEG format/dimensions before decode; max W×H 1920×1080 and hard JPEG dimension cap 8192; non-JPEG or mismatched header rejected; decode errors are recoverable and counted; decode+inference run off the ASGI loop in bounded per-session worker threads. |
| Uploaded media attacks | Extension + content-type allowlist and ffprobe validation (single video stream, allowed container/codec, duration/dimension/frame caps); request body stream bounded by middleware and storage writer; opaque storage keys (original filename never used in paths); `0600` files, `0700` dirs; path traversal guard; FFmpeg/PyAV file-only protocol whitelist, no shell invocation, fixed argv, restricted environment, timeouts; symlink/partial cleanup; no remote URLs/RTSP. |
| Untrusted model files / pickle | Only manifest allowlist entries; artifact paths constrained inside `MODEL_DIR`; plain-filename validation; SHA-256 verification for PyTorch and ONNX (ONNX requires recorded local export checksum); no startup downloads; no arbitrary model upload; fake detector restricted to explicit demo/test mode and only `demo-synthetic`. |
| Session hijacking / CSRF / XSS | Argon2id password hashing; opaque 32-byte session token stored as HMAC-SHA256 hash server-side, `HttpOnly`/`SameSite=Lax`/`Secure` when configured, 12 h TTL, revocation on logout; separate non-HttpOnly CSRF cookie + `X-CSRF-Token` header double-submit verified against server-stored hash for mutations; WS origin allowlist + cookie auth + ownership; React escapes labels; Zod validates incoming messages; no HTML rendering of model labels; no bearer tokens in query strings. |
| Cross-origin WebSockets / CSRF signaling | Explicit `ALLOWED_ORIGINS` check on WS upgrade (bad origin closes 4403), RTC offer requires authenticated CSRF-protected same-origin request and ownership; WebSocket cookies same host; no credentials in logs. |
| Resource exhaustion | Bounded upload 100 MiB, live frame 1 MiB, max live sessions 2, max offline jobs 1, max video duration 300 s / 1920×1080 / 18k frames, job time limit, `prefetch_multiplier=1`, request body streaming limit (1 MB general, upload + 1 MB overhead), login rate limit, bounded writer queues, bounded subscriber queues, idle session expiration. Threads/processes not force-killed; stop waits for in-flight work. |
| Ownership / IDOR | Every session, zone, event, analytics, export, video, job, artifact, benchmark route enforces `owner_id` (returns 404 for other users); tests cover two users and negative cases. |
| Log leakage / high cardinality | JSON logs contain route/status/request_id/session_id metadata only; sensitive keys (`password`, `token`, `authorization`, `cookie`, `secret`, ...) redacted; no raw frames, SDP bodies, tokens or passwords; Prometheus labels bounded (`runtime`, `model`, `reason`, `status`, `route`, mode); no user/session IDs in metric labels. |
| Metrics exposure | `/metrics` allowed from loopback or authenticated session; non-local unauthenticated requests get 401 unless an operator explicitly enables `METRICS_ALLOW_PRIVATE=true` for the isolated Compose network. Dashboard/Grafana admin password is local and generated/placeholder in env, never committed. |
| Retention / accidental disclosure | Default live event metadata 7 days; uploaded media + artifacts 24 h; no raw live video saved; opt-in annotated export separate explicit checkbox and expires with source video; deletion removes media, jobs, events, artifacts and files; stale sessions expire; cleanup worker counts but never logs content; backups/volumes are operator-managed and must follow same privacy policy. |

## Non-goals / deliberately excluded

No facial recognition, face embeddings, identity re-identification, license plate lookup, emotion or
health inference, demographic inference, covert camera activation, cross-camera tracking, safety
critical decisions, surveillance integrations or default recording. Do not train on user footage
without explicit permission. The experimental exercise counter is not medical advice.

## Auth/session model details

- Local accounts are seeded explicitly (`make seed`) with a generated password printed/saved once
  to `.local/seed-credentials.txt` (`0600`, gitignored); there is no public default password and no
  public registration endpoint. `SEED_PASSWORD` can override for automated dev/test only.
- Session token is never stored plaintext in DB; `resolve_session` checks revocation, expiry, active
  user. Logout revokes server-side and clears cookies. WS uses the same cookie over same host and
  validates Origin; short-lived session-bound authorization is the session itself (scoped to
  owner). Re-authentication is required after revocation.
- CSRF token is bound to the auth session hash and cookie; mutating requests require matching
  header and cookie. `SameSite=Lax` reduces cross-site cookie sends; CORS restricts origins with
  credentials to `ALLOWED_ORIGINS`.

## Media sandboxing limits

- Uploads: validated, stored privately, decoded by PyAV with file-only protocol whitelist, max
  frames/duration/dimensions and processing timeout. Worker is containerizable as non-root in
  Compose. We do **not** claim a kernel sandbox: native runs share the user account; process
  resource isolation (cgroups/seccomp) is the operator's container runtime responsibility.
- Demo mode's fake detector operates on pixel colours only; not a security boundary. It is disabled
  unless `DEMO_MODE=true` or `APP_ENV=test`.

## Retention defaults and limitations

- `EVENT_RETENTION_DAYS=7`, `MEDIA_RETENTION_HOURS=24` (configurable, validated ranges).
- Cleanup runs as a Celery beat maintenance task (`cleanup_retention_task`, 300 s) and can run from
  CLI (`python -m objectlens.services.retention`); it removes expired videos/jobs/sessions/events/
  buckets/artifacts/files, expires stale active live sessions, clears expired auth sessions and old
  outbox rows, and cleans temp artifact files older than 1 hour. Counts only are logged.
- Retention is enforced at API download/list boundaries by deletion; there is no legal hold or
  immutable audit log. Backups/snapshots of Postgres or volumes taken by an operator may outlive
  retention and deletion requests — operators must apply the same retention to backups.
- In-flight jobs when a video is deleted are cancelled/deleted; worker checks job/video existence
  and treat missing rows as stop. Cancellation/failure removes partial artifacts and derived
  events/metrics for that offline session.

## Secrets and configuration

- `.env` is gitignored; `.env.example` contains placeholders only. `make bootstrap` generates
  `SESSION_SECRET`, DB password and Grafana password locally (0600). Production requires explicit
  `SESSION_SECRET` (>=24 chars); non-demo startup validates ranges and fail-fast errors.
- CI uses minimal permissions, no deployment credentials; no automatic deploy.
