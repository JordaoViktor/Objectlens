"""Session CRUD, lifecycle, revisions and deletion routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query
from sqlalchemy import select

from objectlens.api.deps import (
    AuthDep,
    CsrfAuthDep,
    DbDep,
    ManagerDep,
    SettingsDep,
)
from objectlens.api.schemas import (
    ConfigPatchRequest,
    ConfigResponse,
    SessionCreateRequest,
    SessionListOut,
    SessionOut,
)
from objectlens.api.serializers import serialize_session
from objectlens.core.errors import AppError, ConflictError
from objectlens.domain.enums import SessionStatus
from objectlens.persistence.models import VisionSession
from objectlens.services.sessions import (
    begin_start,
    begin_stop,
    create_session,
    get_latest_config,
    get_owned_session,
    list_sessions,
    mark_active,
    mark_error,
    mark_stopped,
)
from objectlens.services.sessions import update_config as update_session_config
from objectlens.services.zones import active_zone_definitions

router = APIRouter(prefix="/sessions", tags=["sessions"])


async def _live_info(request_manager: ManagerDep, session: VisionSession) -> dict[str, object] | None:
    runtime = request_manager.get_runtime(session.id)
    if runtime is None:
        return None
    return {
        "active": runtime.active,
        "actual_runtime": runtime.actual_runtime,
        "actual_device": runtime.actual_device,
        "track_epoch": runtime.epoch,
        "dropped_frames": runtime.dropped_frames,
        "queue_depth": runtime.queue_depth,
        "connections": runtime.connection_count,
    }


@router.post("", response_model=SessionOut, status_code=201)
async def create(
    payload: SessionCreateRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    settings: SettingsDep,
) -> dict[str, object]:
    session = await create_session(
        db,
        owner_id=auth.user.id,
        settings=settings,
        name=payload.name,
        source_type=payload.source_type,
        transport=payload.transport,
        mode=payload.mode,
        model_id=payload.model_id,
        runtime=payload.runtime,
        device=payload.device,
        config=payload.config,
    )
    await db.commit()
    await db.refresh(session)
    config, _ = await get_latest_config(db, session)
    return serialize_session(session, config=config)


@router.get("", response_model=SessionListOut)
async def list_(
    auth: AuthDep,
    db: DbDep,
    manager: ManagerDep,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    sessions, total = await list_sessions(db, auth.user.id, limit=limit, offset=offset)
    items = []
    for session in sessions:
        config, _ = await get_latest_config(db, session)
        items.append(serialize_session(session, config=config, live=await _live_info(manager, session)))
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{session_id}", response_model=SessionOut)
async def get(
    session_id: uuid.UUID,
    auth: AuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    config, _ = await get_latest_config(db, session)
    return serialize_session(session, config=config, live=await _live_info(manager, session))


@router.patch("/{session_id}/config", response_model=ConfigResponse)
async def patch_config(
    session_id: uuid.UUID,
    payload: ConfigPatchRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
    settings: SettingsDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    new_config, reset_tracker = await update_session_config(
        db,
        session,
        payload.config,
        expected_revision=payload.expected_revision,
        settings=settings,
    )
    await db.commit()
    await db.refresh(session)
    zones = await active_zone_definitions(db, session.id)
    await manager.update_config(
        session.id,
        new_config,
        zones,
        reset_tracker=reset_tracker,
        config_revision=session.config_revision,
    )
    return {
        "session_id": str(session.id),
        "revision": session.config_revision,
        "track_epoch": session.track_epoch,
        "config": new_config,
    }


@router.post("/{session_id}/start", response_model=SessionOut)
async def start(
    session_id: uuid.UUID,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
    settings: SettingsDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    current = SessionStatus(session.status)
    if current == SessionStatus.ACTIVE:
        if manager.get_runtime(session.id) is not None:
            config, _ = await get_latest_config(db, session)
            return serialize_session(session, config=config, live=await _live_info(manager, session))
        raise ConflictError(
            "Session is marked active but has no runtime; stop it before starting again",
            code="stale_session_state",
        )
    await begin_start(db, session)
    await db.commit()
    await db.refresh(session)
    config, _ = await get_latest_config(db, session)
    zones = await active_zone_definitions(db, session.id)
    try:
        runtime = await manager.start_session(session=session, config=config, zones=zones)
    except AppError as exc:
        await mark_error(db, session, exc.message)
        await db.commit()
        raise
    except Exception as exc:
        await mark_error(db, session, str(exc))
        await db.commit()
        raise AppError("session_start_failed", str(exc), status_code=500) from exc
    await mark_active(db, session, runtime=runtime.actual_runtime, device=runtime.actual_device)
    await db.commit()
    await db.refresh(session)
    return serialize_session(session, config=config, live=await _live_info(manager, session))


@router.post("/{session_id}/stop", response_model=SessionOut)
async def stop(
    session_id: uuid.UUID,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, object]:
    session = await get_owned_session(db, session_id, auth.user.id)
    if SessionStatus(session.status) in {SessionStatus.STOPPED, SessionStatus.EXPIRED}:
        config, _ = await get_latest_config(db, session)
        return serialize_session(session, config=config)
    needs_runtime = await begin_stop(db, session)
    await db.commit()
    if needs_runtime:
        await manager.stop_session(session.id, reason="stop")
        result = await db.execute(select(VisionSession).where(VisionSession.id == session.id))
        session = result.scalar_one()
        if session.status != SessionStatus.STOPPED.value:
            await mark_stopped(db, session)
            await db.commit()
    await db.refresh(session)
    config, _ = await get_latest_config(db, session)
    return serialize_session(session, config=config)


@router.delete("/{session_id}")
async def delete(
    session_id: uuid.UUID,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, bool]:
    session = await get_owned_session(db, session_id, auth.user.id)
    if manager.get_runtime(session.id) is not None:
        await manager.stop_session(session.id, reason="deleted")
        result = await db.execute(select(VisionSession).where(VisionSession.id == session.id))
        session = result.scalar_one()
    await db.delete(session)
    await db.commit()
    return {"deleted": True}
