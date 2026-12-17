"""Offline analysis job lifecycle, transactional outbox and stale lease recovery."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from objectlens.core.config import Settings
from objectlens.core.errors import CapacityError, ConflictError, NotFoundError, ValidationAppError
from objectlens.domain.enums import (
    Direction,
    JobStatus,
    SourceType,
    VisionMode,
    ZoneKind,
    can_transition_job,
)
from objectlens.domain.session_config import SessionConfig
from objectlens.persistence.models import (
    AnalysisJob,
    Outbox,
    SessionConfigRevision,
    Video,
    VisionSession,
)
from objectlens.vision.manifest import load_manifest

logger = logging.getLogger(__name__)


async def _active_job_count(db: AsyncSession) -> int:
    result = await db.execute(
        select(func.count())
        .select_from(AnalysisJob)
        .where(AnalysisJob.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]))
    )
    return int(result.scalar_one())


async def create_offline_job(
    db: AsyncSession,
    *,
    owner_id: uuid.UUID,
    video: Video,
    settings: Settings,
    model_id: str = "yolo11n",
    runtime: str | None = None,
    device: str | None = None,
    mode: str = VisionMode.DETECT.value,
    config: SessionConfig | None = None,
    zones: list[dict[str, Any]] | None = None,
    annotated_export: bool = False,
) -> tuple[AnalysisJob, VisionSession]:
    if video.owner_id != owner_id:
        raise NotFoundError("Video not found")
    if video.status != "READY":
        raise ConflictError("Video is not ready for analysis", code="video_not_ready")
    active = await _active_job_count(db)
    if active >= settings.max_offline_jobs:
        raise CapacityError(f"Maximum concurrent offline jobs reached ({settings.max_offline_jobs})")
    manifest = load_manifest(settings.model_manifest_path)
    entry = manifest.find(model_id)
    if entry.family == "fake" and not (settings.demo_mode or settings.app_env == "test"):
        raise ValidationAppError("Demo detector is only available when DEMO_MODE=true")
    if mode not in {m.value for m in VisionMode}:
        raise ValidationAppError("Invalid mode")
    cfg = config or SessionConfig(
        confidence=settings.default_confidence,
        input_size=settings.inference_size,
        target_fps=settings.target_submit_fps,
        mode=VisionMode(mode),
    )
    if cfg.classes:
        for cid in cfg.classes:
            if cid >= len(entry.labels):
                raise ValidationAppError("class id outside model label range")
    requested_runtime = runtime or settings.inference_runtime
    now = datetime.now(UTC)
    session = VisionSession(
        owner_id=owner_id,
        name=f"Video analysis {video.id.hex[:8]}",
        source_type=SourceType.VIDEO.value,
        transport="ws",
        mode=mode,
        status="CREATED",
        model_id=model_id,
        runtime=requested_runtime,
        device=device or settings.inference_device,
        config_revision=1,
        track_epoch=1,
        source_metadata={"video_id": str(video.id)},
    )
    db.add(session)
    await db.flush()
    db.add(
        SessionConfigRevision(
            session_id=session.id,
            revision=1,
            config=cfg.model_dump(mode="json"),
        )
    )
    from objectlens.persistence.models import Zone

    zone_snapshot: list[dict[str, Any]] = []
    for raw_zone in zones or []:
        kind = str(raw_zone.get("kind", ZoneKind.ZONE.value))
        if kind not in {z.value for z in ZoneKind}:
            raise ValidationAppError("Invalid zone kind")
        points = raw_zone.get("points", [])
        try:
            from objectlens.domain.geometry import ZoneDefinition

            zone_key = uuid.uuid4()
            definition = ZoneDefinition.create(
                zone_key=str(zone_key),
                revision=1,
                kind=ZoneKind(kind),
                name=str(raw_zone.get("name", "Zone"))[:120],
                points=[(float(p[0]), float(p[1])) for p in points],
                direction=str(raw_zone.get("direction", Direction.BOTH.value)),
                min_confidence=float(raw_zone.get("min_confidence", 0.0)),
            )
        except (ValueError, TypeError, IndexError) as exc:
            raise ValidationAppError(f"Invalid zone: {exc}") from exc
        row = Zone(
            zone_key=zone_key,
            session_id=session.id,
            revision=1,
            kind=definition.kind.value,
            name=definition.name,
            geometry={"points": [list(p) for p in definition.points]},
            direction=definition.direction.value,
            active=True,
            min_confidence=definition.min_confidence,
        )
        db.add(row)
        zone_snapshot.append(
            {
                "zone_key": str(zone_key),
                "kind": definition.kind.value,
                "name": definition.name,
                "points": [list(p) for p in definition.points],
                "direction": definition.direction.value,
                "min_confidence": definition.min_confidence,
            }
        )
    await db.flush()
    job = AnalysisJob(
        owner_id=owner_id,
        video_id=video.id,
        session_id=session.id,
        status=JobStatus.QUEUED.value,
        config_snapshot={
            "model_id": model_id,
            "runtime": requested_runtime,
            "device": device or settings.inference_device,
            "mode": mode,
            "session_config": cfg.model_dump(mode="json"),
            "annotated_export": bool(annotated_export),
            "sampling_fps": cfg.target_fps,
            "zones": zone_snapshot,
            "video": {
                "duration_seconds": video.duration_seconds,
                "fps": video.fps,
                "width": video.width,
                "height": video.height,
                "checksum_sha256": video.checksum_sha256,
            },
            "model_license": entry.license.model_dump(),
        },
        attempt=1,
        progress=0.0,
        version=1,
    )
    db.add(job)
    await db.flush()
    db.add(
        Outbox(
            event_id=uuid.uuid4(),
            kind="offline_job",
            job_id=job.id,
            payload={"job_id": str(job.id), "attempt": job.attempt},
            available_at=now,
        )
    )
    await db.flush()
    return job, session


async def get_owned_job(db: AsyncSession, job_id: uuid.UUID, owner_id: uuid.UUID) -> AnalysisJob:
    result = await db.execute(
        select(AnalysisJob).where(AnalysisJob.id == job_id, AnalysisJob.owner_id == owner_id)
    )
    job = result.scalar_one_or_none()
    if job is None:
        raise NotFoundError("Job not found")
    return job


async def list_jobs(
    db: AsyncSession, owner_id: uuid.UUID, *, limit: int = 20, offset: int = 0
) -> tuple[list[AnalysisJob], int]:
    total = int(
        (
            await db.execute(select(func.count()).select_from(AnalysisJob).where(AnalysisJob.owner_id == owner_id))
        ).scalar_one()
    )
    result = await db.execute(
        select(AnalysisJob)
        .where(AnalysisJob.owner_id == owner_id)
        .order_by(AnalysisJob.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def cancel_job_record(db: AsyncSession, job: AnalysisJob) -> AnalysisJob:
    current = JobStatus(job.status)
    if current in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELED}:
        return job
    if current == JobStatus.QUEUED:
        job.status = JobStatus.CANCELED.value
        job.finished_at = datetime.now(UTC)
        job.version += 1
        job.progress = max(job.progress, 0.0)
    elif current == JobStatus.RUNNING:
        job.cancel_requested = True
    await db.flush()
    return job


async def request_cancel_job(db: AsyncSession, job: AnalysisJob) -> AnalysisJob:
    if not can_transition_job(JobStatus(job.status), JobStatus.CANCELED):
        if JobStatus(job.status) == JobStatus.RUNNING:
            job.cancel_requested = True
            await db.flush()
            return job
        return job
    return await cancel_job_record(db, job)


def serialize_job(job: AnalysisJob) -> dict[str, Any]:
    return {
        "id": str(job.id),
        "video_id": str(job.video_id),
        "session_id": str(job.session_id) if job.session_id else None,
        "status": job.status,
        "attempt": job.attempt,
        "progress": round(job.progress, 2),
        "version": job.version,
        "cancel_requested": job.cancel_requested,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "config": {
            "model_id": job.config_snapshot.get("model_id"),
            "runtime": job.config_snapshot.get("runtime"),
            "mode": job.config_snapshot.get("mode"),
            "annotated_export": job.config_snapshot.get("annotated_export"),
            "sampling_fps": job.config_snapshot.get("sampling_fps"),
        },
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


def claim_job_sync(
    db: Session,
    *,
    job_id: uuid.UUID,
    worker_id: str,
    lease_seconds: float = 120.0,
) -> AnalysisJob | None:
    job = db.execute(
        select(AnalysisJob).where(AnalysisJob.id == job_id).with_for_update(skip_locked=True)
    ).scalar_one_or_none()
    if job is None:
        return None
    now = datetime.now(UTC)
    if job.status == JobStatus.QUEUED.value:
        job.status = JobStatus.RUNNING.value
        job.lease_owner = worker_id
        job.lease_expires_at = now + timedelta(seconds=lease_seconds)
        job.started_at = job.started_at or now
        job.error_code = None
        job.error_message = None
        job.version += 1
        return job
    if job.status == JobStatus.RUNNING.value:
        lease = job.lease_expires_at
        if lease is not None and lease.tzinfo is None:
            lease = lease.replace(tzinfo=UTC)
        if lease is None or lease < now:
            if job.cancel_requested:
                job.status = JobStatus.CANCELED.value
                job.finished_at = now
                job.version += 1
                return None
            job.lease_owner = worker_id
            job.lease_expires_at = now + timedelta(seconds=lease_seconds)
            job.version += 1
            return job
        return None
    return None


def update_job_progress_sync(
    db: Session,
    *,
    job_id: uuid.UUID,
    worker_id: str,
    progress: float,
    lease_seconds: float = 120.0,
) -> bool:
    """Monotonic progress + lease renewal; returns False when cancellation is requested."""
    now = datetime.now(UTC)
    stmt = (
        update(AnalysisJob)
        .where(
            AnalysisJob.id == job_id,
            AnalysisJob.status == JobStatus.RUNNING.value,
            AnalysisJob.lease_owner == worker_id,
        )
        .values(
            progress=func.greatest(AnalysisJob.progress, max(0.0, min(progress, 99.9))),
            lease_expires_at=now + timedelta(seconds=lease_seconds),
            version=AnalysisJob.version + 1,
        )
        .returning(AnalysisJob.cancel_requested)
    )
    row = db.execute(stmt).first()
    if row is None:
        return False
    return not bool(row[0])


def renew_and_check_cancel_sync(
    db: Session, *, job_id: uuid.UUID, worker_id: str, lease_seconds: float = 120.0
) -> tuple[bool, bool]:
    """Returns (still_owned, cancel_requested)."""
    now = datetime.now(UTC)
    row = db.execute(
        select(AnalysisJob.status, AnalysisJob.lease_owner, AnalysisJob.cancel_requested).where(
            AnalysisJob.id == job_id
        )
    ).first()
    if row is None:
        return False, False
    status, owner, cancel_requested = row
    if status != JobStatus.RUNNING.value or owner != worker_id:
        return False, bool(cancel_requested)
    db.execute(
        update(AnalysisJob)
        .where(AnalysisJob.id == job_id, AnalysisJob.lease_owner == worker_id)
        .values(lease_expires_at=now + timedelta(seconds=lease_seconds))
    )
    return True, bool(cancel_requested)


def finalize_job_sync(
    db: Session,
    *,
    job_id: uuid.UUID,
    worker_id: str,
    status: JobStatus,
    error_code: str | None = None,
    error_message: str | None = None,
    require_not_cancelled: bool = True,
) -> bool:
    if status not in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELED}:
        raise ValueError("finalize requires terminal status")
    filters = [
        AnalysisJob.id == job_id,
        AnalysisJob.status == JobStatus.RUNNING.value,
        AnalysisJob.lease_owner == worker_id,
    ]
    if status == JobStatus.SUCCEEDED and require_not_cancelled:
        filters.append(AnalysisJob.cancel_requested.is_(False))
    if status == JobStatus.CANCELED:
        filters = [
            AnalysisJob.id == job_id,
            AnalysisJob.status.in_([JobStatus.RUNNING.value, JobStatus.QUEUED.value]),
        ]
    values: dict[str, Any] = {
        "status": status.value,
        "finished_at": datetime.now(UTC),
        "version": AnalysisJob.version + 1,
    }
    if status == JobStatus.SUCCEEDED:
        values["progress"] = 100.0
        values["lease_expires_at"] = None
    if error_code is not None:
        values["error_code"] = error_code
    if error_message is not None:
        values["error_message"] = error_message[:2000]
    result = db.execute(update(AnalysisJob).where(*filters).values(**values))
    return bool(getattr(result, "rowcount", 0))


def recover_stale_jobs_sync(db: Session, *, max_attempts: int = 3, lease_seconds: float = 120.0) -> dict[str, int]:
    now = datetime.now(UTC)
    stale = (
        db.execute(
            select(AnalysisJob)
            .where(
                AnalysisJob.status == JobStatus.RUNNING.value,
                AnalysisJob.lease_expires_at.is_not(None),
                AnalysisJob.lease_expires_at < now,
            )
            .with_for_update(skip_locked=True)
        )
        .scalars()
        .all()
    )
    requeued = 0
    failed = 0
    canceled = 0
    for job in stale:
        if job.cancel_requested:
            job.status = JobStatus.CANCELED.value
            job.finished_at = now
            job.version += 1
            canceled += 1
            continue
        if job.attempt < max_attempts:
            job.status = JobStatus.QUEUED.value
            job.attempt += 1
            job.lease_owner = None
            job.lease_expires_at = None
            job.version += 1
            db.add(
                Outbox(
                    event_id=uuid.uuid4(),
                    kind="offline_job",
                    job_id=job.id,
                    payload={"job_id": str(job.id), "attempt": job.attempt, "recovered": True},
                    available_at=now,
                )
            )
            requeued += 1
        else:
            job.status = JobStatus.FAILED.value
            job.error_code = "lease_expired"
            job.error_message = "Worker lease expired after maximum attempts"
            job.finished_at = now
            job.version += 1
            failed += 1
    db.flush()
    return {"requeued": requeued, "failed": failed, "canceled": canceled}
