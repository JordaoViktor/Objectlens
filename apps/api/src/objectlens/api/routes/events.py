"""Session event queries, analytics and metadata exports."""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse, Response

from objectlens.api.deps import AuthDep, DbDep
from objectlens.services.events import (
    events_to_csv,
    fetch_all_events_for_export,
    query_events,
    serialize_event,
    session_analytics,
)
from objectlens.services.sessions import get_owned_session

router = APIRouter(prefix="/sessions/{session_id}", tags=["events"])


@router.get("/events")
async def list_events(
    session_id: uuid.UUID,
    auth: AuthDep,
    db: DbDep,
    event_type: str | None = None,
    label: str | None = None,
    track_id: str | None = None,
    zone_id: uuid.UUID | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    rows, total = await query_events(
        db,
        session_id=session.id,
        event_type=event_type,
        label=label,
        track_id=track_id,
        zone_key=zone_id,
        since=since,
        until=until,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [serialize_event(row) for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/analytics")
async def analytics(
    session_id: uuid.UUID,
    auth: AuthDep,
    db: DbDep,
    since: datetime | None = None,
    until: datetime | None = None,
    bucket_seconds: int = Query(default=60, ge=5, le=3600),
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    return await session_analytics(
        db,
        session_id=session.id,
        since=since,
        until=until,
        bucket_seconds=bucket_seconds,
    )


@router.get("/export")
async def export(
    session_id: uuid.UUID,
    auth: AuthDep,
    db: DbDep,
    format: str = Query(default="csv", pattern="^(csv|json)$"),
) -> Response:
    session = await get_owned_session(db, session_id, auth.user.id)
    rows = await fetch_all_events_for_export(db, session.id)
    if format == "csv":
        content = events_to_csv(rows)
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="objectlens-session-{session.id.hex[:8]}-events.csv"'
            },
        )
    payload = {
        "schema_version": 1,
        "session_id": str(session.id),
        "exported_at": datetime.now().astimezone().isoformat(),
        "contains_raw_images": False,
        "events": [serialize_event(row) for row in rows],
    }
    return JSONResponse(
        content=payload,
        headers={
            "Content-Disposition": f'attachment; filename="objectlens-session-{session.id.hex[:8]}-events.json"'
        },
    )
