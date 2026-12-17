"""Bounded private video upload, validation, artifact storage and deletion."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from objectlens.core.config import Settings
from objectlens.core.errors import (
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaError,
    ValidationAppError,
)
from objectlens.media.storage import PrivateStorage, StorageError
from objectlens.media.video import VideoProbe, probe_video
from objectlens.persistence.models import AnalysisJob, Artifact, Video, VisionSession
from objectlens.services.jobs import cancel_job_record

logger = logging.getLogger(__name__)

ALLOWED_UPLOAD_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_CONTENT_TYPES = {"video/mp4", "video/quicktime", "video/webm"}


def video_storage(settings: Settings) -> PrivateStorage:
    return PrivateStorage(settings.media_dir_path, subdir="videos")


def artifact_storage(settings: Settings) -> PrivateStorage:
    return PrivateStorage(settings.artifact_dir_path, subdir="artifacts")


def _extension_for_probe(probe: VideoProbe) -> str:
    if "webm" in probe.container or "matroska" in probe.container:
        return ".webm"
    if "mp4" in probe.container or "mov" in probe.container:
        return ".mp4"
    return ".media"


def validate_upload_hint(filename: str | None, content_type: str | None) -> None:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise UnsupportedMediaError("Only MP4, MOV and WebM video uploads are accepted")
    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedMediaError("Unsupported video content type")


def probe_video_sync(path: Path, settings: Settings) -> VideoProbe:
    from objectlens.media.video import probe_video_ffprobe

    return probe_video_ffprobe(path, settings)


async def store_video_upload(
    *,
    db: AsyncSession,
    owner_id: uuid.UUID,
    fileobj: BinaryIO,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
    retention_hours: int | None = None,
) -> Video:
    validate_upload_hint(filename, content_type)
    storage = video_storage(settings)
    temp_key = storage.new_key("upload", ".part")
    try:

        def chunks() -> Iterator[bytes]:
            while True:
                chunk = fileobj.read(1024 * 1024)
                if not chunk:
                    break
                yield chunk

        stored = await asyncio.to_thread(
            storage.write_stream, temp_key, chunks(), max_bytes=settings.max_upload_bytes
        )
    except StorageError as exc:
        storage.delete(temp_key)
        raise PayloadTooLargeError(str(exc)) from exc
    except Exception:
        storage.delete(temp_key)
        raise
    try:
        probe = await probe_video(stored.path, settings)
    except Exception:
        storage.delete(temp_key)
        raise
    final_key = storage.new_key("video", _extension_for_probe(probe))
    final_path = storage.path_for(final_key)
    try:
        final_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        await asyncio.to_thread(stored.path.replace, final_path)
    except OSError as exc:
        storage.delete(temp_key)
        raise ValidationAppError("Unable to persist uploaded media", code="storage_error") from exc
    hours = retention_hours if retention_hours is not None else settings.media_retention_hours
    if not 1 <= hours <= 8760:
        storage.delete(final_key)
        raise ValidationAppError("retention_hours must be between 1 and 8760")
    now = datetime.now(UTC)
    video = Video(
        owner_id=owner_id,
        storage_key=final_key,
        content_type=content_type or "video/mp4",
        size_bytes=stored.size_bytes,
        checksum_sha256=stored.checksum_sha256,
        status="READY",
        duration_seconds=probe.duration_seconds,
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        retention_deadline=now + timedelta(hours=hours),
    )
    db.add(video)
    await db.flush()
    return video


async def get_owned_video(db: AsyncSession, video_id: uuid.UUID, owner_id: uuid.UUID) -> Video:
    result = await db.execute(select(Video).where(Video.id == video_id, Video.owner_id == owner_id))
    video = result.scalar_one_or_none()
    if video is None:
        raise NotFoundError("Video not found")
    return video


async def list_videos(
    db: AsyncSession, owner_id: uuid.UUID, *, limit: int = 20, offset: int = 0
) -> tuple[list[Video], int]:
    from sqlalchemy import func

    total = int(
        (await db.execute(select(func.count()).select_from(Video).where(Video.owner_id == owner_id))).scalar_one()
    )
    result = await db.execute(
        select(Video)
        .where(Video.owner_id == owner_id)
        .order_by(Video.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def list_video_artifacts(db: AsyncSession, video_id: uuid.UUID, owner_id: uuid.UUID) -> list[Artifact]:
    await get_owned_video(db, video_id, owner_id)
    result = await db.execute(
        select(Artifact)
        .where(Artifact.video_id == video_id, Artifact.owner_id == owner_id)
        .order_by(Artifact.created_at.desc())
    )
    return list(result.scalars().all())


async def get_owned_artifact(db: AsyncSession, artifact_id: uuid.UUID, owner_id: uuid.UUID) -> Artifact:
    result = await db.execute(select(Artifact).where(Artifact.id == artifact_id, Artifact.owner_id == owner_id))
    artifact = result.scalar_one_or_none()
    if artifact is None:
        raise NotFoundError("Artifact not found")
    return artifact


def serialize_video(video: Video) -> dict[str, object]:
    return {
        "id": str(video.id),
        "status": video.status,
        "content_type": video.content_type,
        "size_bytes": video.size_bytes,
        "checksum_sha256": video.checksum_sha256,
        "duration_seconds": video.duration_seconds,
        "width": video.width,
        "height": video.height,
        "fps": video.fps,
        "retention_deadline": video.retention_deadline.isoformat() if video.retention_deadline else None,
        "created_at": video.created_at.isoformat() if video.created_at else None,
    }


def serialize_artifact(artifact: Artifact) -> dict[str, object]:
    return {
        "id": str(artifact.id),
        "job_id": str(artifact.job_id) if artifact.job_id else None,
        "video_id": str(artifact.video_id) if artifact.video_id else None,
        "kind": artifact.kind,
        "format": artifact.format,
        "size_bytes": artifact.size_bytes,
        "checksum_sha256": artifact.checksum_sha256,
        "expires_at": artifact.expires_at.isoformat() if artifact.expires_at else None,
        "metadata": artifact.meta,
        "created_at": artifact.created_at.isoformat() if artifact.created_at else None,
        "download_url": f"/api/v1/artifacts/{artifact.id}/download",
    }


async def delete_video_fully(db: AsyncSession, *, video: Video, settings: Settings) -> dict[str, int]:
    """Cancel jobs, remove private media and dependent artifacts/metadata."""
    jobs_result = await db.execute(select(AnalysisJob).where(AnalysisJob.video_id == video.id))
    jobs = list(jobs_result.scalars().all())
    for job in jobs:
        job.cancel_requested = True
        await cancel_job_record(db, job)
    artifacts_result = await db.execute(select(Artifact).where(Artifact.video_id == video.id))
    artifacts = list(artifacts_result.scalars().all())
    artifact_store = artifact_storage(settings)
    media_store = video_storage(settings)
    removed_files = 0
    for artifact in artifacts:
        if artifact_store.delete(artifact.storage_key):
            removed_files += 1
        await db.delete(artifact)
    await db.flush()
    if media_store.delete(video.storage_key):
        removed_files += 1
    session_ids = [job.session_id for job in jobs if job.session_id]
    for job in jobs:
        await db.delete(job)
    for sid in session_ids:
        session = await db.get(VisionSession, sid)
        if session is not None:
            await db.delete(session)
    await db.delete(video)
    await db.flush()
    return {"removed_files": removed_files, "removed_jobs": len(jobs), "removed_artifacts": len(artifacts)}
