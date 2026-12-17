"""Benchmark submission and measured report routes."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from objectlens.api.deps import AuthDep, CsrfAuthDep, DbDep, SettingsDep
from objectlens.api.schemas import BenchmarkCreateRequest, BenchmarkOut
from objectlens.api.serializers import serialize_benchmark
from objectlens.core.errors import NotFoundError, ValidationAppError
from objectlens.persistence.models import BenchmarkRun, Outbox
from objectlens.vision.manifest import load_manifest, sha256_file

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])


@router.post("", status_code=201, response_model=BenchmarkOut)
async def create(
    payload: BenchmarkCreateRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    settings: SettingsDep,
) -> dict[str, object]:
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(payload.model_id)
    if entry.family == "fake":
        raise ValidationAppError("Fake detectors are not benchmarked")
    for runtime in payload.runtimes:
        manifest_runtime = "pytorch" if runtime == "pytorch" else "onnx"
        if manifest_runtime not in entry.runtimes:
            raise ValidationAppError(f"Model {payload.model_id!r} does not declare runtime {runtime!r}")
    fixture_path = settings.resolve_path(payload.fixture)
    if not fixture_path.is_file():
        raise ValidationAppError("Benchmark fixture not found", code="fixture_missing")
    fixture_hash = sha256_file(fixture_path)
    row = BenchmarkRun(
        owner_id=auth.user.id,
        status="QUEUED",
        model_id=payload.model_id,
        runtime=",".join(payload.runtimes),
        device=payload.device,
        config={
            "runtimes": payload.runtimes,
            "frames": payload.frames,
            "warmup": payload.warmup,
            "input_size": payload.input_size,
            "confidence": payload.confidence,
            "iou": payload.iou,
            "fixture": payload.fixture,
        },
        fixture_hash=fixture_hash,
        environment={},
        metrics={},
    )
    db.add(row)
    await db.flush()
    db.add(
        Outbox(
            event_id=uuid.uuid4(),
            kind="benchmark",
            payload={"benchmark_id": str(row.id)},
            available_at=datetime.now(UTC),
        )
    )
    await db.commit()
    await db.refresh(row)
    return serialize_benchmark(row)


@router.get("")
async def list_(
    auth: AuthDep,
    db: DbDep,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    total = int(
        (
            await db.execute(
                select(func.count()).select_from(BenchmarkRun).where(BenchmarkRun.owner_id == auth.user.id)
            )
        ).scalar_one()
    )
    rows = (
        (
            await db.execute(
                select(BenchmarkRun)
                .where(BenchmarkRun.owner_id == auth.user.id)
                .order_by(BenchmarkRun.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        )
        .scalars()
        .all()
    )
    return {"items": [serialize_benchmark(r) for r in rows], "total": total, "limit": limit, "offset": offset}


@router.get("/{benchmark_id}", response_model=BenchmarkOut)
async def get(benchmark_id: uuid.UUID, auth: AuthDep, db: DbDep) -> dict[str, object]:
    row = (
        await db.execute(
            select(BenchmarkRun).where(BenchmarkRun.id == benchmark_id, BenchmarkRun.owner_id == auth.user.id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Benchmark run not found")
    return serialize_benchmark(row)
