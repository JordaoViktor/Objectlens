# Runbook — local setup (macOS native)

## Prerequisites

- Python 3.12 (`python3.12 --version`), `uv` (0.13.x), Node 22+ / pnpm 12 (corepack), Docker
  Desktop or Engine with Compose, FFmpeg/ffprobe on PATH. Verify with `make bootstrap`.
- Apple Silicon macOS is the primary native profile. Linux CPU works via Compose or native Python.
- Ports default: API 8000, Web 3000, PostgreSQL 5432, Redis 6379; configure via `.env`. Keep
  loopback bindings unless using the HTTPS LAN profile.

## Setup

```bash
make bootstrap          # checks versions, creates .env with generated secrets (0600) if missing
make up                 # postgres:16-alpine + redis:7-alpine on loopback, named volumes + healthchecks
make migrate            # Alembic upgrade head
make models             # downloads official yolo11n.pt and verifies SHA-256
make seed               # creates local user + seeded demo session/zones; prints generated password
make api                # terminal 1: FastAPI + live runtime (native PyTorch MPS if verified)
make web                # terminal 2: Next.js on WEB_PORT
make worker             # terminal 3 (optional): Celery worker + beat for offline/benchmarks/maintenance
```

Open `http://localhost:<WEB_PORT>`. On macOS, use `localhost` (not `127.0.0.1`) if your `.env`
sets `NEXT_PUBLIC_WS_BASE=ws://localhost:<API_PORT>` and cookies are host-scoped; the frontend
automatically aligns localhost/127.0.0.1 hostnames for the WS URL when possible.

Seed credentials: printed by `make seed` and stored in `.local/seed-credentials.txt` (0600,
gitignored). There is no default password. For deterministic dev/CI:

```bash
SEED_EMAIL=dev@objectlens.local SEED_PASSWORD="<choose-a-dev-password>" make seed
```

## Model downloads & ONNX

```bash
make models                          # PyTorch checkpoint only (manifest checksum)
make export-onnx MODEL=yolo11n       # local ONNX export (requires ultralytics), graph check + parity check
# recorded checksum: models/local-exports.json; artifact: .local/models/yolo11n.onnx
```

No model downloads happen at API startup. Missing model => `/capabilities` shows not verified and
session start returns a `capability_unavailable` error; demo/auth still work.

## MediaPipe landmarks (optional)

```bash
make landmarks   # uv sync --extra landmarks + force-reinstall opencv-contrib-python + download assets
```

This installs MediaPipe (extra) and both OpenCV distributions share `cv2/`; the force reinstall of
contrib keeps the contrib build active (see ADR 0003). If MediaPipe is unavailable on your
platform, skip this target; capabilities reports landmark modes unavailable.

## Tests & benchmarks

```bash
make test                 # no Docker; unit/contract/fast vision tests
make test-integration     # Testcontainers PostgreSQL 16 + Redis 7 (Docker daemon required)
make test-real-models     # real yolo11n smoke + ONNX parity (requires models + export-onnx)
make benchmark MODEL=yolo11n RUNTIME=pytorch,onnx,onnx-coreml   # writes docs/benchmarks/latest.{json,csv}
make test-e2e             # needs API (DEMO_MODE=true), web, worker, worker, seeded E2E account
```

For E2E locally:
```bash
set -a; . ./.env; set +a
export DEMO_MODE=true LOGIN_RATE_LIMIT_PER_MINUTE=100
make api & make worker & make web &
E2E_EMAIL=dev@objectlens.local E2E_PASSWORD=<seed password> make test-e2e
```
(Use separate terminals; `make demo` starts API+web with `DEMO_MODE=true` for manual demo.)

## Troubleshooting

- **Ports already in use:** change `API_PORT`, `WEB_PORT`, `DB_HOST_PORT`, `REDIS_HOST_PORT` in
  `.env`; Compose publishes loopback host ports from those variables; containers still use
  `postgres:5432`/`redis:6379` internally.
- **MPS not used:** capabilities shows `runtime.pytorch.mps`; startup logs `accelerator_fallback`
  with reason if MPS smoke test fails and CPU is used. Never assume MPS works for every op/export.
- **ONNX missing checksum error:** run `make export-onnx`; it records `models/local-exports.json`.
- **`greenlet`/async SQLAlchemy errors:** run `uv sync --frozen` (sqlalchemy[asyncio] includes it).
- **Alembic connects to wrong DB:** settings load root `.env`; verify `.env` in repo root or export
  `DATABASE_URL` and re-run `make migrate`.
- **ffprobe missing:** uploads fail with `ffprobe_unavailable`; install FFmpeg.
- **Next proxy 401 after login:** use the same hostname for browser and WS (`localhost`), and make
  sure `ALLOWED_ORIGINS` contains your web origin.
