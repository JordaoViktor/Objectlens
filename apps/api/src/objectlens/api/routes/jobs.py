"""Offline job status, listing and cancellation routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query

from objectlens.api.deps import AuthDep, CsrfAuthDep, DbDep
from objectlens.services.jobs import (
    get_owned_job,
    list_jobs,
    request_cancel_job,
    serialize_job,
)

router = APIRouter(tags=["jobs"])


@router.get("/jobs")
async def list_(
    auth: AuthDep,
    db: DbDep,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    rows, total = await list_jobs(db, auth.user.id, limit=limit, offset=offset)
    return {"items": [serialize_job(row) for row in rows], "total": total, "limit": limit, "offset": offset}


@router.get("/jobs/{job_id}")
async def get(job_id: uuid.UUID, auth: AuthDep, db: DbDep) -> dict[str, object]:
    job = await get_owned_job(db, job_id, auth.user.id)
    return serialize_job(job)


@router.post("/jobs/{job_id}/cancel")
async def cancel(job_id: uuid.UUID, auth: CsrfAuthDep, db: DbDep) -> dict[str, object]:
    job = await get_owned_job(db, job_id, auth.user.id)
    await request_cancel_job(db, job)
    await db.commit()
    await db.refresh(job)
    return serialize_job(job)
