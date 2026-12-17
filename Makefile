SHELL := /bin/bash

.PHONY: bootstrap up up-observability down migrate seed models landmarks export-onnx api worker web demo \
	test test-vision test-real-models test-integration test-e2e lint typecheck benchmark \
	dataset-example dataset-check train evaluate contracts build-web check

define run_env
@set -a; if [ -f .env ]; then . ./.env; else echo "Missing .env. Run: make bootstrap"; exit 1; fi; set +a; $(1)
endef

bootstrap:
	@python3.12 scripts/bootstrap.py

up:
	@docker compose up -d postgres redis

up-observability:
	@docker compose --profile observability up -d

down:
	@docker compose down

migrate:
	$(call run_env,cd apps/api && uv run alembic upgrade head)

seed:
	$(call run_env,cd apps/api && uv run python ../../scripts/seed.py)

models:
	$(call run_env,uv run --project apps/api python scripts/download_models.py)

landmarks:
	$(call run_env,cd apps/api && uv sync --extra landmarks --frozen && uv pip install --force-reinstall --no-deps opencv-contrib-python && uv run python ../../scripts/download_landmarks.py)

export-onnx:
	$(call run_env,cd apps/api && uv run python ../../scripts/export_onnx.py --model $${MODEL:-yolo11n})

api:
	$(call run_env,cd apps/api && uv run uvicorn objectlens.main:app --host "$$API_HOST" --port "$$API_PORT")

worker:
	$(call run_env,cd apps/api && uv run celery -A objectlens.workers.celery_app:celery_app worker -B -Q offline,benchmarks,maintenance --concurrency=1 --prefetch-multiplier=1 --loglevel=INFO)

web:
	$(call run_env,export API_INTERNAL_URL="http://127.0.0.1:$${API_PORT}"; export NEXT_PUBLIC_WS_BASE="$${NEXT_PUBLIC_WS_BASE:-ws://localhost:$${API_PORT}}"; pnpm --filter @objectlens/web dev)

demo:
	@bash scripts/run_demo.sh

test:
	$(call run_env,cd apps/api && uv run pytest tests/unit tests/contract tests/vision -m "not integration and not security and not real_model" -q)

test-vision:
	$(call run_env,cd apps/api && uv run pytest tests/vision -m "vision and not real_model" -q)

test-real-models:
	$(call run_env,cd apps/api && uv run pytest tests/vision -m "real_model" -q)

test-integration:
	$(call run_env,cd apps/api && uv run pytest tests/integration tests/security -m "integration or security" -q)

test-e2e:
	$(call run_env,export E2E_WEB_PORT="$${WEB_PORT}"; export E2E_EMAIL="$${E2E_EMAIL:-$${SEED_EMAIL:-dev@objectlens.local}}"; export E2E_PASSWORD="$${E2E_PASSWORD:-$${SEED_PASSWORD:-}}"; if [ -z "$$E2E_PASSWORD" ] && [ -f .local/seed-credentials.txt ]; then export E2E_PASSWORD="$$(sed -n 's/^password=//p' .local/seed-credentials.txt)"; export E2E_EMAIL="$$(sed -n 's/^email=//p' .local/seed-credentials.txt)"; fi; if [ -z "$$E2E_PASSWORD" ]; then echo "Set E2E_EMAIL/E2E_PASSWORD or run make seed"; exit 1; fi; pnpm --filter @objectlens/web exec playwright test -c ../../tests/e2e/playwright.config.ts --project=chromium --reporter=list)

lint:
	$(call run_env,cd apps/api && uv run ruff format --check src tests && uv run ruff check src tests && cd ../.. && pnpm --filter @objectlens/web lint)

typecheck:
	$(call run_env,cd apps/api && uv run mypy src/objectlens && cd ../.. && pnpm --filter @objectlens/web typecheck)

benchmark:
	$(call run_env,cd apps/api && uv run python ../../scripts/benchmark.py --model $${MODEL:-yolo11n} --runtimes $${RUNTIME:-pytorch,onnx} --out $${OUT:-../../docs/benchmarks/latest.json})

dataset-example:
	$(call run_env,cd apps/api && uv run python ../../scripts/make_fixtures.py)

dataset-check:
	$(call run_env,cd apps/api && uv run python ../../scripts/dataset_check.py "$${DATASET:-../../datasets/example/data.yaml}")

train:
	$(call run_env,cd apps/api && uv run python ../../scripts/train.py --dataset "$${DATASET:-../../datasets/example/data.yaml}" --model $${MODEL:-yolo11n} --epochs $${EPOCHS:-2} --imgsz $${IMGSZ:-160} --batch $${BATCH:-4} --device $${DEVICE:-auto} --name $${NAME:-experiment})

evaluate:
	$(call run_env,cd apps/api && uv run python ../../scripts/evaluate.py --model $${MODEL:-yolo11n} --dataset "$${DATASET:-../../datasets/example/data.yaml}" --split $${SPLIT:-test} --runtime $${RUNTIME:-auto} --out "$${OUT:-../../docs/benchmarks/example-dataset-eval.json}")

contracts:
	$(call run_env,cd apps/api && uv run python ../../scripts/export_contracts.py && cd ../.. && pnpm exec openapi-typescript packages/contracts/openapi.json -o packages/contracts/openapi-types.ts)

build-web:
	$(call run_env,export API_INTERNAL_URL="http://127.0.0.1:$${API_PORT}"; export NEXT_PUBLIC_WS_BASE="$${NEXT_PUBLIC_WS_BASE:-ws://localhost:$${API_PORT}}"; pnpm --filter @objectlens/web build)

check: lint typecheck test
