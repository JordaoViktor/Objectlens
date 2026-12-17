"""Configurable retention cleanup: media, artifacts, events, stale sessions and auth."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select

from objectlens.core.config import Settings, get_settings
from objectlens.domain.enums import SessionStatus
from objectlens.persistence.db import sync_session
from objectlens.persistence.models import (
    AnalysisJob,
    Artifact,
    AuthSession,
    DetectionEvent,
    MetricBucket,
    Outbox,
    Video,
    VisionSession,
)
from objectlens.services.videos import artifact_storage, video_storage

logger = logging.getLogger(__name__)


def cleanup_retention(settings: Settings | None = None) -> dict[str, int]:
    settings = settings or get_settings()
    now = datetime.now(UTC)
    video_store = video_storage(settings)
    artifact_store = artifact_storage(settings)
    counts = {
        "videos_removed": 0,
        "artifacts_removed": 0,
        "files_removed": 0,
        "events_removed": 0,
        "metric_buckets_removed": 0,
        "sessions_expired": 0,
        "auth_sessions_removed": 0,
        "outbox_removed": 0,
    }
    with sync_session(settings) as db:
        # Expired videos and all dependent metadata/artifacts.
        videos = db.execute(select(Video).where(Video.retention_deadline < now)).scalars().all()
        for video in videos:
            jobs = db.execute(select(AnalysisJob).where(AnalysisJob.video_id == video.id)).scalars().all()
            artifacts = db.execute(select(Artifact).where(Artifact.video_id == video.id)).scalars().all()
            for artifact in artifacts:
                if artifact_store.delete(artifact.storage_key):
                    counts["files_removed"] += 1
                db.delete(artifact)
                counts["artifacts_removed"] += 1
            db.flush()
            if video_store.delete(video.storage_key):
                counts["files_removed"] += 1
            session_ids = {job.session_id for job in jobs if job.session_id}
            for job in jobs:
                db.delete(job)
            for sid in session_ids:
                session = db.get(VisionSession, sid)
                if session is not None:
                    db.delete(session)
            db.delete(video)
            counts["videos_removed"] += 1

        # Expired generated artifacts not tied to a deleted video.
        expired_artifacts = db.execute(select(Artifact).where(Artifact.expires_at < now)).scalars().all()
        for artifact in expired_artifacts:
            if artifact_store.delete(artifact.storage_key):
                counts["files_removed"] += 1
            db.delete(artifact)
            counts["artifacts_removed"] += 1

        # Stale live sessions after crashes/restarts.
        stale_sessions = (
            db.execute(
                select(VisionSession).where(
                    VisionSession.source_type.in_(["live", "demo"]),
                    VisionSession.status.in_(
                        [
                            SessionStatus.ACTIVE.value,
                            SessionStatus.STARTING.value,
                            SessionStatus.STOPPING.value,
                        ]
                    ),
                )
            )
            .scalars()
            .all()
        )
        for session in stale_sessions:
            reference = session.started_at or session.updated_at or session.created_at
            if reference is not None and reference.tzinfo is None:
                reference = reference.replace(tzinfo=UTC)
            if reference is not None and now - reference > timedelta(
                seconds=settings.live_idle_timeout_seconds + 5
            ):
                session.status = SessionStatus.EXPIRED.value
                session.ended_at = now
                counts["sessions_expired"] += 1

        # Event retention.
        cutoff = now - timedelta(days=settings.event_retention_days)
        result = db.execute(delete(DetectionEvent).where(DetectionEvent.created_at < cutoff))
        counts["events_removed"] = int(getattr(result, "rowcount", 0) or 0)
        result = db.execute(delete(MetricBucket).where(MetricBucket.bucket_start < cutoff))
        counts["metric_buckets_removed"] = int(getattr(result, "rowcount", 0) or 0)

        # Expired auth sessions.
        auth_result = db.execute(
            delete(AuthSession).where((AuthSession.expires_at < now) | (AuthSession.revoked_at.is_not(None)))
        )
        counts["auth_sessions_removed"] = int(getattr(auth_result, "rowcount", 0) or 0)

        # Old dispatched outbox rows.
        outbox_cutoff = now - timedelta(days=2)
        outbox_result = db.execute(
            delete(Outbox).where(Outbox.sent_at.is_not(None), Outbox.sent_at < outbox_cutoff)
        )
        counts["outbox_removed"] = int(getattr(outbox_result, "rowcount", 0) or 0)

    # Remove stale temporary artifact files older than one hour.
    tmp_dir = settings.artifact_dir_path / "tmp"
    if tmp_dir.is_dir():
        for path in tmp_dir.iterdir():
            try:
                if path.is_file() and now.timestamp() - path.stat().st_mtime > 3600:
                    path.unlink()
            except OSError:
                continue
    return counts


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="ObjectLens retention cleanup")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval", type=float, default=300.0)
    args = parser.parse_args()
    if args.loop:
        while True:
            try:
                logger.info("retention_cleanup", extra={"extra_fields": cleanup_retention()})
            except Exception as exc:
                logger.error("retention_cleanup_failed", extra={"extra_fields": {"error": str(exc)}})
            time.sleep(args.interval)
    else:
        print(cleanup_retention())


if __name__ == "__main__":
    main()
