# ObjectLens contracts

- `openapi.json` — deterministic OpenAPI snapshot exported from the FastAPI app (`scripts/export_contracts.py`).
- `openapi-types.ts` — generated TypeScript types (`openapi-typescript`) from the OpenAPI snapshot.
- `ws-messages.schema.json` — JSON Schema (draft 2020-12) for version 1 WebSocket metadata messages.
- Frontend runtime validation lives in `apps/web/lib/schemas.ts` (Zod); server schemas are Pydantic models.

Contract tests compare the live generated OpenAPI schema to `openapi.json`, check required routes,
and validate sample and runtime-produced WebSocket messages against the JSON Schema. CI regenerates
both files and fails on an unexpected diff.
