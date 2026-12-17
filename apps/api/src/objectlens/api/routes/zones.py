"""Zone and tripwire revision routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter

from objectlens.api.deps import AuthDep, CsrfAuthDep, DbDep, ManagerDep
from objectlens.api.schemas import ZoneCreateRequest, ZonePatchRequest
from objectlens.services.sessions import get_latest_config, get_owned_session
from objectlens.services.zones import (
    active_zone_definitions,
    create_zone,
    disable_zone,
    list_zones,
    revise_zone,
    serialize_zone,
)

router = APIRouter(prefix="/sessions/{session_id}/zones", tags=["zones"])


async def _sync_runtime(
    session_id: uuid.UUID,
    manager: ManagerDep,
    db: DbDep,
) -> None:
    from sqlalchemy import select

    from objectlens.persistence.models import VisionSession

    row = (await db.execute(select(VisionSession).where(VisionSession.id == session_id))).scalar_one_or_none()
    if row is None:
        return
    config, _ = await get_latest_config(db, row)
    zones = await active_zone_definitions(db, session_id)
    await manager.update_config(
        session_id,
        config,
        zones,
        reset_tracker=False,
        config_revision=row.config_revision,
    )


@router.get("")
async def list_(
    session_id: uuid.UUID,
    auth: AuthDep,
    db: DbDep,
    include_inactive: bool = False,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    rows = await list_zones(db, session.id, include_inactive=include_inactive)
    return {"items": [serialize_zone(row) for row in rows]}


@router.post("", status_code=201)
async def create(
    session_id: uuid.UUID,
    payload: ZoneCreateRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    row = await create_zone(
        db,
        session,
        kind=payload.kind,
        name=payload.name,
        points=payload.points,
        direction=payload.direction,
        min_confidence=payload.min_confidence,
    )
    await db.commit()
    await db.refresh(row)
    await _sync_runtime(session.id, manager, db)
    return serialize_zone(row)


@router.patch("/{zone_id}")
async def patch(
    session_id: uuid.UUID,
    zone_id: uuid.UUID,
    payload: ZonePatchRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    row = await revise_zone(
        db,
        session,
        zone_id,
        expected_revision=payload.expected_revision,
        name=payload.name,
        points=payload.points,
        direction=payload.direction,
        active=payload.active,
        min_confidence=payload.min_confidence,
    )
    await db.commit()
    await db.refresh(row)
    await _sync_runtime(session.id, manager, db)
    return serialize_zone(row)


@router.delete("/{zone_id}")
async def delete(
    session_id: uuid.UUID,
    zone_id: uuid.UUID,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    row = await disable_zone(db, session, zone_id)
    await db.commit()
    await db.refresh(row)
    await _sync_runtime(session.id, manager, db)
    return serialize_zone(row)
