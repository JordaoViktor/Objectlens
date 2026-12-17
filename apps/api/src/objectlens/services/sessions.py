"""Vision session CRUD, lifecycle transitions and config revisions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from objectlens.core.config import Settings
from objectlens.core.errors import ConflictError, NotFoundError, ValidationAppError
from objectlens.domain.enums import (
    SessionStatus,
    SourceType,
    Transport,
    VisionMode,
    can_transition_session,
)
from objectlens.domain.session_config import SessionConfig
from objectlens.persistence.models import SessionConfigRevision, VisionSession
from objectlens.vision.manifest import load_manifest


async def get_owned_session(db: AsyncSession, session_id: uuid.UUID, owner_id: uuid.UUID) -> VisionSession:
    result = await db.execute(
        select(VisionSession).where(VisionSession.id == session_id, VisionSession.owner_id == owner_id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise NotFoundError("Session not found")
    return session


async def get_latest_config(db: AsyncSession, session: VisionSession) -> tuple[SessionConfig, dict[str, Any]]:
    result = await db.execute(
        select(SessionConfigRevision)
        .where(
            SessionConfigRevision.session_id == session.id,
            SessionConfigRevision.revision == session.config_revision,
        )
        .limit(1)
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise ValidationAppError("Session configuration revision is missing")
    return SessionConfig.model_validate(row.config), row.config


def _validate_model_choice(
    settings: Settings, model_id: str, runtime: str | None, classes: list[int] | None
) -> None:
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(model_id)
    is_fake = entry.family == "fake"
    if is_fake and not (settings.demo_mode or settings.app_env == "test"):
        raise ValidationAppError("Demo detector is only available when DEMO_MODE=true")
    requested_runtime = runtime or settings.inference_runtime
    if requested_runtime in {"pytorch", "onnx", "onnx-coreml"} and not entry.runtime_available(
        "pytorch" if requested_runtime == "pytorch" else "onnx"
    ):
        raise ValidationAppError(f"Model {model_id!r} does not support runtime {requested_runtime!r}")
    if classes:
        for cid in classes:
            if cid >= len(entry.labels):
                raise ValidationAppError(f"Class id {cid} is outside model label range 0..{len(entry.labels) - 1}")


async def create_session(
    db: AsyncSession,
    *,
    owner_id: uuid.UUID,
    settings: Settings,
    name: str | None = None,
    source_type: str = SourceType.LIVE.value,
    transport: str = Transport.WS.value,
    mode: str = VisionMode.DETECT.value,
    model_id: str | None = None,
    runtime: str | None = None,
    device: str | None = None,
    config: SessionConfig | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> VisionSession:
    if source_type not in {s.value for s in SourceType}:
        raise ValidationAppError("Invalid source_type")
    if transport not in {t.value for t in Transport}:
        raise ValidationAppError("Invalid transport")
    if mode not in {m.value for m in VisionMode}:
        raise ValidationAppError("Invalid mode")
    if config is None:
        config = SessionConfig(
            confidence=settings.default_confidence,
            input_size=settings.inference_size,
            target_fps=settings.target_submit_fps,
            mode=VisionMode(mode),
        )
    else:
        config = config.model_copy(update={"mode": VisionMode(mode)})
    if model_id is None:
        model_id = "demo-synthetic" if source_type == SourceType.DEMO.value else "yolo11n"
    _validate_model_choice(settings, model_id, runtime, config.classes)
    requested_runtime = runtime or settings.inference_runtime
    session = VisionSession(
        owner_id=owner_id,
        name=name or f"{source_type.title()} session",
        source_type=source_type,
        transport=transport,
        mode=mode,
        status=SessionStatus.CREATED.value,
        model_id=model_id,
        runtime=requested_runtime,
        device=device or settings.inference_device,
        config_revision=1,
        track_epoch=1,
        source_metadata=source_metadata or {},
    )
    db.add(session)
    await db.flush()
    db.add(
        SessionConfigRevision(
            session_id=session.id,
            revision=1,
            config=config.model_dump(mode="json"),
        )
    )
    await db.flush()
    return session


async def list_sessions(
    db: AsyncSession, owner_id: uuid.UUID, *, limit: int = 20, offset: int = 0
) -> tuple[list[VisionSession], int]:
    total_result = await db.execute(
        select(func.count()).select_from(VisionSession).where(VisionSession.owner_id == owner_id)
    )
    total = int(total_result.scalar_one())
    result = await db.execute(
        select(VisionSession)
        .where(VisionSession.owner_id == owner_id)
        .order_by(VisionSession.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def update_config(
    db: AsyncSession,
    session: VisionSession,
    new_config: SessionConfig,
    *,
    expected_revision: int,
    settings: Settings,
) -> tuple[SessionConfig, bool]:
    if expected_revision != session.config_revision:
        raise ConflictError("Configuration revision conflict", code="config_revision_conflict")
    current, _ = await get_latest_config(db, session)
    _validate_model_choice(settings, session.model_id, session.runtime, new_config.classes)
    reset_tracker = (
        current.mode != new_config.mode
        or current.input_size != new_config.input_size
        or current.orientation != new_config.orientation
    )
    new_revision = session.config_revision + 1
    session.config_revision = new_revision
    session.mode = new_config.mode.value
    if reset_tracker:
        session.track_epoch += 1
    db.add(
        SessionConfigRevision(
            session_id=session.id,
            revision=new_revision,
            config=new_config.model_dump(mode="json"),
        )
    )
    await db.flush()
    return new_config, reset_tracker


async def begin_start(db: AsyncSession, session: VisionSession) -> int:
    current = SessionStatus(session.status)
    if current == SessionStatus.ACTIVE:
        raise ConflictError("Session is already active", code="session_already_active")
    if current in {SessionStatus.CREATED, SessionStatus.STOPPED}:
        if current == SessionStatus.STOPPED:
            session.track_epoch += 1
    elif current == SessionStatus.ERROR:
        session.track_epoch += 1
    elif current in {SessionStatus.EXPIRED}:
        raise ConflictError("Expired sessions cannot be restarted", code="session_expired")
    if not can_transition_session(current, SessionStatus.STARTING):
        raise ConflictError(f"Illegal session transition {current} -> STARTING")
    session.status = SessionStatus.STARTING.value
    session.started_at = datetime.now(UTC)
    session.ended_at = None
    session.last_error = None
    await db.flush()
    return session.track_epoch


async def mark_active(
    db: AsyncSession,
    session: VisionSession,
    *,
    runtime: str | None,
    device: str | None,
) -> None:
    session.status = SessionStatus.ACTIVE.value
    if runtime:
        session.runtime = runtime
    if device:
        session.device = device
    await db.flush()


async def begin_stop(db: AsyncSession, session: VisionSession) -> bool:
    """Transition toward STOPPED; returns True when runtime shutdown is needed."""
    current = SessionStatus(session.status)
    if current in {SessionStatus.STOPPED, SessionStatus.EXPIRED}:
        return False
    if current == SessionStatus.CREATED:
        session.status = SessionStatus.STOPPED.value
        session.ended_at = datetime.now(UTC)
        await db.flush()
        return False
    if current in {SessionStatus.ACTIVE, SessionStatus.STARTING, SessionStatus.ERROR}:
        session.status = SessionStatus.STOPPING.value
        await db.flush()
        return True
    await db.flush()
    return True


async def mark_stopped(db: AsyncSession, session: VisionSession) -> None:
    session.status = SessionStatus.STOPPED.value
    session.ended_at = datetime.now(UTC)
    await db.flush()


async def mark_error(db: AsyncSession, session: VisionSession, message: str) -> None:
    session.status = SessionStatus.ERROR.value
    session.last_error = message[:1000]
    session.ended_at = datetime.now(UTC)
    await db.flush()
