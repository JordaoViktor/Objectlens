#!/usr/bin/env bash
# Explicit deterministic demo: API with DEMO_MODE=true + Next.js dashboard. No camera or weights required.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
export DEMO_MODE=true
export API_INTERNAL_URL="http://127.0.0.1:${API_PORT}"
export NEXT_PUBLIC_WS_BASE="${NEXT_PUBLIC_WS_BASE:-ws://localhost:${API_PORT}}"
export ALLOWED_ORIGINS="${ALLOWED_ORIGINS:-http://localhost:${WEB_PORT},http://127.0.0.1:${WEB_PORT}}"

cleanup() {
  if [ -n "${API_PID:-}" ]; then kill "$API_PID" 2>/dev/null || true; fi
  if [ -n "${WEB_PID:-}" ]; then kill "$WEB_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM

(
  cd apps/api
  exec uv run uvicorn objectlens.main:app --host "${API_HOST:-127.0.0.1}" --port "${API_PORT}"
) &
API_PID=$!

for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${API_PORT}/health/live" >/dev/null 2>&1; then break; fi
  sleep 0.5
done

echo "ObjectLens demo mode running:"
echo "  Dashboard: http://localhost:${WEB_PORT}/live (choose Simulated demo)"
echo "  API:       http://127.0.0.1:${API_PORT}"
echo "  Sign in with the local account created by \`make seed\`."
echo "  Controls:  Ctrl+C stops API and dashboard."

(
  exec pnpm --filter @objectlens/web dev
) &
WEB_PID=$!
wait "$WEB_PID"
