"""Offline analysis, benchmark, outbox and maintenance Celery tasks."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import random
import socket
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from objectlens.core import metrics
from objectlens.core.config import Settings, get_settings
from objectlens.core.errors import AppError, CapabilityUnavailableError
from objectlens.domain.enums import JobStatus, SessionStatus, VisionMode
from objectlens.domain.session_config import SessionConfig
from objectlens.media.storage import PrivateStorage
from objectlens.media.video import (
    AnnotatedVideoWriter,
    draw_detections,
    iter_video_frames,
)
from objectlens.persistence.db import sync_session
from objectlens.persistence.models import (
    AnalysisJob,
    Artifact,
    DetectionEvent,
    MetricBucket,
    Outbox,
    Video,
    VisionSession,
)
from objectlens.services.events import (
    persist_events_sync,
    record_metric_result_sync,
)
from objectlens.services.jobs import (
    claim_job_sync,
    finalize_job_sync,
    recover_stale_jobs_sync,
    update_job_progress_sync,
)
from objectlens.services.videos import artifact_storage, video_storage
from objectlens.services.zones import active_zone_definitions_sync
from objectlens.vision.pipeline import VisionPipeline
from objectlens.vision.registry import build_detector, build_landmark_estimator
from objectlens.workers.celery_app import celery_app
from objectlens.workers.outbox import dispatch_outbox_once

logger = logging.getLogger(__name__)


class JobCanceledError(Exception):
    pass


class JobValidationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class TransientJobError(Exception):
    pass


def _cleanup_files(artifact_store: PrivateStorage, keys: list[str]) -> None:
    for key in keys:
        artifact_store.delete(key)


def _clear_offline_derived(db: Session, session_id: uuid.UUID, *, job_id: uuid.UUID | None = None) -> None:
    db.execute(delete(DetectionEvent).where(DetectionEvent.session_id == session_id))
    db.execute(delete(MetricBucket).where(MetricBucket.session_id == session_id))
    if job_id is not None:
        db.execute(delete(Artifact).where(Artifact.job_id == job_id))


def _load_zones(db: Session, session_id: uuid.UUID) -> list[Any]:
    return active_zone_definitions_sync(db, session_id)


def _update_session_status(
    db: Session,
    *,
    session_id: uuid.UUID,
    status: str,
    runtime: str | None = None,
    device: str | None = None,
    error: str | None = None,
) -> None:
    session = db.get(VisionSession, session_id)
    if session is None:
        return
    now = datetime.now(UTC)
    session.status = status
    if runtime:
        session.runtime = runtime
    if device:
        session.device = device
    if status == SessionStatus.ACTIVE.value and session.started_at is None:
        session.started_at = now
    if status in {SessionStatus.STOPPED.value, SessionStatus.ERROR.value, SessionStatus.STOPPED.value}:
        session.ended_at = now
    if error:
        session.last_error = error[:1000]


@celery_app.task(name="objectlens.tasks.analyze_job", bind=True)
def analyze_job(self: Any, job_id: str) -> str:
    del self
    settings = get_settings()
    worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    job_uuid = uuid.UUID(job_id)
    try:
        with sync_session(settings) as db:
            job = claim_job_sync(
                db,
                job_id=job_uuid,
                worker_id=worker_id,
                lease_seconds=settings.job_lease_seconds,
            )
            if job is None:
                return "noop"
            job_data = {
                "id": job.id,
                "owner_id": job.owner_id,
                "video_id": job.video_id,
                "session_id": job.session_id,
                "attempt": job.attempt,
                "config_snapshot": dict(job.config_snapshot),
            }
        if job_data["session_id"] is None:
            raise JobValidationError("invalid_job", "Offline job has no analysis session")
        return _run_analysis(settings, job_data, worker_id)
    except JobValidationError as exc:
        _fail_or_cleanup(settings, job_uuid, worker_id, exc.code, exc.message)
        return f"failed:{exc.code}"
    except TransientJobError as exc:
        _retry_or_fail(settings, job_uuid, worker_id, str(exc))
        return "retry"
    except Exception as exc:
        logger.exception("offline_job_unhandled_error", extra={"extra_fields": {"job_id": job_id}})
        _fail_or_cleanup(settings, job_uuid, worker_id, "internal_error", str(exc))
        return "failed:internal_error"


def _run_analysis(settings: Settings, job: dict[str, Any], worker_id: str) -> str:
    job_id: uuid.UUID = job["id"]
    owner_id: uuid.UUID = job["owner_id"]
    video_id: uuid.UUID = job["video_id"]
    session_id: uuid.UUID = job["session_id"]
    snapshot = job["config_snapshot"]
    attempt = int(job.get("attempt", 1))
    artifact_store = artifact_storage(settings)
    video_store = video_storage(settings)

    config = SessionConfig.model_validate(snapshot.get("session_config", {}))
    mode = str(snapshot.get("mode", "detect"))
    config = config.model_copy(update={"mode": VisionMode(mode)})
    model_id = str(snapshot.get("model_id", "yolo11n"))
    runtime = str(snapshot.get("runtime", "auto"))
    device = str(snapshot.get("device", "auto"))
    annotated_export = bool(snapshot.get("annotated_export", False))

    with sync_session(settings) as db:
        video = db.get(Video, video_id)
        if video is None or video.status != "READY":
            raise JobValidationError("video_unavailable", "Video is missing or deleted")
        storage_key = video.storage_key
        duration = float(video.duration_seconds or 0.0)
        source_fps = float(video.fps or config.target_fps)
        retention_deadline = video.retention_deadline
        zones = _load_zones(db, session_id)
        _clear_offline_derived(db, session_id)
        _update_session_status(db, session_id=session_id, status=SessionStatus.ACTIVE.value)

    video_path = video_store.path_for(storage_key)
    if not video_path.is_file():
        raise JobValidationError("video_missing", "Stored media file is missing")

    try:
        detector = build_detector(settings, model_id=model_id, runtime=runtime, device=device)
    except (CapabilityUnavailableError, AppError, Exception) as exc:
        raise JobValidationError("model_unavailable", str(exc)) from exc
    try:
        landmark_estimator = build_landmark_estimator(settings, mode)
    except Exception as exc:
        detector.close()
        raise JobValidationError("landmarks_unavailable", str(exc)) from exc

    pipeline = VisionPipeline(
        detector=detector,
        config=config,
        zones=zones,
        landmark_estimator=landmark_estimator,
        epoch=1,
    )
    actual_runtime = detector.runtime
    actual_device = detector.device

    temp_dir = settings.artifact_dir_path / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_annotated = temp_dir / f"annotated-{job_id.hex}.mp4"
    writer: AnnotatedVideoWriter | None = None
    created_files: list[str] = []
    frames_processed = 0
    label_counts: dict[str, int] = {}
    track_ids_by_label: dict[str, set[str]] = {}
    event_type_counts: dict[str, int] = {}
    event_label_counts: dict[str, int] = {}
    first_pts_ms: int | None = None
    last_pts_ms = 0
    inference_sum = 0.0
    processing_sum = 0.0
    started = time.perf_counter()
    deadline = started + settings.max_job_processing_seconds
    last_progress_commit = 0.0
    last_progress_pct = 0.0
    out_fps = max(1.0, min(config.target_fps, source_fps))

    try:
        with sync_session(settings) as db:
            _update_session_status(
                db,
                session_id=session_id,
                status=SessionStatus.ACTIVE.value,
                runtime=actual_runtime,
                device=actual_device,
            )
            for pts, frame_bgr in iter_video_frames(
                video_path,
                target_fps=config.target_fps,
                max_frames=settings.max_video_frames,
            ):
                now = time.perf_counter()
                if now > deadline:
                    raise JobValidationError(
                        "processing_timeout", "Video analysis exceeded the processing time limit"
                    )
                pts_ms = round(pts * 1000.0)
                if first_pts_ms is None:
                    first_pts_ms = pts_ms
                last_pts_ms = pts_ms
                frames_processed += 1
                result = pipeline.process_frame(
                    frame_bgr,
                    frame_id=frames_processed,
                    source_timestamp_ms=pts_ms,
                    dropped_frames=0,
                )
                inference_sum += result.inference_ms
                processing_sum += result.processing_ms
                for det in result.detections:
                    label_counts[det.label] = label_counts.get(det.label, 0) + 1
                    if det.track_id is not None:
                        track_ids_by_label.setdefault(det.label, set()).add(det.track_id)
                for event in result.events:
                    event_type_counts[event.event_type] = event_type_counts.get(event.event_type, 0) + 1
                    event_label_counts[event.label] = event_label_counts.get(event.label, 0) + 1
                if result.events:
                    persist_events_sync(
                        db,
                        owner_id=owner_id,
                        session_id=session_id,
                        epoch=1,
                        events=result.events,
                    )
                record_metric_result_sync(
                    db,
                    session_id=session_id,
                    result=result,
                    happened_at=datetime.now(UTC),
                )
                if annotated_export:
                    if writer is None:
                        height, width = frame_bgr.shape[:2]
                        writer = AnnotatedVideoWriter(
                            temp_annotated,
                            width=width,
                            height=height,
                            fps=out_fps,
                        )
                    annotated = draw_detections(
                        frame_bgr,
                        [
                            {
                                "bbox": list(det.bbox.xyxy),
                                "label": det.label,
                                "confidence": det.confidence,
                                "track_id": det.track_id or "",
                            }
                            for det in result.detections
                        ],
                        zones=[
                            {
                                "kind": z.kind.value,
                                "points": [list(p) for p in z.points],
                            }
                            for z in zones
                        ],
                    )
                    writer.write(annotated)
                now_mono = time.perf_counter()
                if now_mono - last_progress_commit >= 0.5:
                    pct = min(99.9, (pts / max(duration, 0.001)) * 100.0)
                    last_progress_pct = max(last_progress_pct, pct)
                    still_ok = update_job_progress_sync(
                        db,
                        job_id=job_id,
                        worker_id=worker_id,
                        progress=last_progress_pct,
                        lease_seconds=settings.job_lease_seconds,
                    )
                    db.commit()
                    last_progress_commit = now_mono
                    if not still_ok:
                        raise JobCanceledError("job was canceled")
            # Flush lost-track exits using the final timestamp plus timeout.
            final_ts = last_pts_ms + config.zones.track_timeout_ms + 1
            tail_events = pipeline.zone_engine.expire_stale(final_ts, set())
            if tail_events:
                persist_events_sync(
                    db,
                    owner_id=owner_id,
                    session_id=session_id,
                    epoch=1,
                    events=tail_events,
                )
                for event in tail_events:
                    event_type_counts[event.event_type] = event_type_counts.get(event.event_type, 0) + 1
                    event_label_counts[event.label] = event_label_counts.get(event.label, 0) + 1
            db.commit()
            if writer is not None:
                writer.close()
                writer = None
            still_ok = update_job_progress_sync(
                db,
                job_id=job_id,
                worker_id=worker_id,
                progress=99.5,
                lease_seconds=settings.job_lease_seconds,
            )
            db.commit()
            if not still_ok:
                raise JobCanceledError("job was canceled")

            # Build report artifacts.
            elapsed = max(time.perf_counter() - started, 0.001)
            effective_fps = frames_processed / elapsed
            event_rows = (
                db.execute(
                    select(DetectionEvent)
                    .where(DetectionEvent.session_id == session_id)
                    .order_by(DetectionEvent.created_at.asc(), DetectionEvent.sequence.asc())
                )
                .scalars()
                .all()
            )
            report = {
                "schema_version": 1,
                "job_id": str(job_id),
                "session_id": str(session_id),
                "video_id": str(video_id),
                "attempt": attempt,
                "model": {
                    "id": model_id,
                    "runtime": actual_runtime,
                    "device": actual_device,
                    "license": snapshot.get("model_license"),
                },
                "config": snapshot.get("session_config"),
                "sampling": {
                    "source_fps": source_fps,
                    "target_fps": config.target_fps,
                    "effective_processed_fps": round(effective_fps, 3),
                    "frames_processed": frames_processed,
                    "first_source_pts_ms": first_pts_ms,
                    "last_source_pts_ms": last_pts_ms,
                    "duration_seconds": duration,
                    "source_width": video.width,
                    "source_height": video.height,
                },
                "timings": {
                    "wall_seconds": round(elapsed, 3),
                    "avg_inference_ms": round(inference_sum / frames_processed, 3) if frames_processed else None,
                    "avg_processing_ms": round(processing_sum / frames_processed, 3) if frames_processed else None,
                },
                "statistics": {
                    "detections_by_label": label_counts,
                    "unique_tracks_by_label": {k: len(v) for k, v in track_ids_by_label.items()},
                    "events_by_type": event_type_counts,
                    "events_by_label": event_label_counts,
                    "events_total": len(event_rows),
                },
                "events": [
                    {
                        "event_key": e.event_key,
                        "event_type": e.event_type,
                        "label": e.label,
                        "track_id": e.track_id,
                        "timestamp_ms": e.timestamp_ms,
                        "zone_key": str(e.zone_key) if e.zone_key else None,
                        "zone_revision": e.zone_revision,
                        "dwell_ms": e.dwell_ms,
                        "direction": e.direction,
                        "reason": e.reason,
                        "confidence": e.confidence,
                    }
                    for e in event_rows
                ],
                "limitations": [
                    "Detections and track IDs depend on model and tracker quality; occlusion can break IDs.",
                    "Annotated export, when requested, is sampled at the configured processing FPS.",
                ],
            }
            report_bytes = json.dumps(report, indent=2).encode("utf-8")
            report_key = artifact_store.new_key("report", ".json")
            report_stored = artifact_store.write_bytes(report_key, report_bytes)
            created_files.append(report_key)

            import csv as csv_module
            import io

            buffer = io.StringIO()
            csv_writer = csv_module.writer(buffer)
            csv_writer.writerow(
                [
                    "event_key",
                    "event_type",
                    "track_id",
                    "label",
                    "confidence",
                    "timestamp_ms",
                    "zone_key",
                    "zone_revision",
                    "dwell_ms",
                    "direction",
                    "reason",
                ]
            )
            for e in event_rows:
                csv_writer.writerow(
                    [
                        e.event_key,
                        e.event_type,
                        e.track_id,
                        e.label,
                        f"{e.confidence:.4f}",
                        e.timestamp_ms,
                        e.zone_key or "",
                        e.zone_revision if e.zone_revision is not None else "",
                        e.dwell_ms if e.dwell_ms is not None else "",
                        e.direction or "",
                        e.reason or "",
                    ]
                )
            csv_key = artifact_store.new_key("report", ".csv")
            csv_stored = artifact_store.write_bytes(csv_key, buffer.getvalue().encode("utf-8"))
            created_files.append(csv_key)

            artifacts_to_add: list[Artifact] = [
                Artifact(
                    owner_id=owner_id,
                    job_id=job_id,
                    video_id=video_id,
                    storage_key=report_stored.key,
                    kind="report_json",
                    format="json",
                    checksum_sha256=report_stored.checksum_sha256,
                    size_bytes=report_stored.size_bytes,
                    expires_at=retention_deadline,
                    meta={"frames_processed": frames_processed},
                ),
                Artifact(
                    owner_id=owner_id,
                    job_id=job_id,
                    video_id=video_id,
                    storage_key=csv_stored.key,
                    kind="report_csv",
                    format="csv",
                    checksum_sha256=csv_stored.checksum_sha256,
                    size_bytes=csv_stored.size_bytes,
                    expires_at=retention_deadline,
                    meta={"events": len(event_rows)},
                ),
            ]
            if annotated_export and temp_annotated.is_file():
                annotated_key = artifact_store.new_key("annotated", ".mp4")
                annotated_final = artifact_store.path_for(annotated_key)
                annotated_final.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                temp_annotated.replace(annotated_final)
                os.chmod(annotated_final, 0o600)
                created_files.append(annotated_key)
                digest = hashlib.sha256(annotated_final.read_bytes()).hexdigest()
                artifacts_to_add.append(
                    Artifact(
                        owner_id=owner_id,
                        job_id=job_id,
                        video_id=video_id,
                        storage_key=annotated_key,
                        kind="annotated_video",
                        format="mp4",
                        checksum_sha256=digest,
                        size_bytes=annotated_final.stat().st_size,
                        expires_at=retention_deadline,
                        meta={"fps": out_fps, "frames": frames_processed},
                    )
                )
            for artifact in artifacts_to_add:
                db.add(artifact)
            _update_session_status(
                db,
                session_id=session_id,
                status=SessionStatus.STOPPED.value,
                runtime=actual_runtime,
                device=actual_device,
            )
            finalized = finalize_job_sync(
                db,
                job_id=job_id,
                worker_id=worker_id,
                status=JobStatus.SUCCEEDED,
            )
            if not finalized:
                db.rollback()
                _cleanup_files(artifact_store, created_files)
                with sync_session(settings) as cleanup_db:
                    _clear_offline_derived(cleanup_db, session_id, job_id=job_id)
                    _update_session_status(cleanup_db, session_id=session_id, status=SessionStatus.STOPPED.value)
                    finalize_job_sync(
                        cleanup_db,
                        job_id=job_id,
                        worker_id=worker_id,
                        status=JobStatus.CANCELED,
                        require_not_cancelled=False,
                    )
                metrics.jobs_total.labels(status="canceled").inc()
                return "canceled"
            db.commit()
            metrics.jobs_total.labels(status="succeeded").inc()
            metrics.job_duration_seconds.observe(elapsed)
            return "succeeded"
    except JobCanceledError:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close()
            writer = None
        with contextlib.suppress(OSError):
            temp_annotated.unlink(missing_ok=True)
        _cleanup_files(artifact_store, created_files)
        with sync_session(settings) as db:
            _clear_offline_derived(db, session_id, job_id=job_id)
            _update_session_status(db, session_id=session_id, status=SessionStatus.STOPPED.value)
            finalize_job_sync(
                db,
                job_id=job_id,
                worker_id=worker_id,
                status=JobStatus.CANCELED,
                require_not_cancelled=False,
            )
        metrics.jobs_total.labels(status="canceled").inc()
        return "canceled"
    except Exception as exc:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close()
            writer = None
        with contextlib.suppress(OSError):
            temp_annotated.unlink(missing_ok=True)
        _cleanup_files(artifact_store, created_files)
        if isinstance(exc, JobValidationError):
            raise
        if isinstance(exc, (OSError, TimeoutError)):
            raise TransientJobError(str(exc)) from exc
        if exc.__class__.__module__.startswith("av"):
            raise JobValidationError("decode_failed", f"Media decoding failed: {exc}") from exc
        raise
    finally:
        pipeline.close()


def _cleanup_partial(settings: Settings, job_id: uuid.UUID) -> None:
    artifact_store = artifact_storage(settings)
    with sync_session(settings) as db:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            return
        if job.session_id:
            artifacts = db.execute(select(Artifact).where(Artifact.job_id == job.id)).scalars().all()
            for artifact in artifacts:
                artifact_store.delete(artifact.storage_key)
                db.delete(artifact)
            _clear_offline_derived(db, job.session_id)
            _update_session_status(
                db, session_id=job.session_id, status=SessionStatus.ERROR.value, error="job failed"
            )


def _fail_or_cleanup(settings: Settings, job_id: uuid.UUID, worker_id: str, code: str, message: str) -> None:
    _cleanup_partial(settings, job_id)
    with sync_session(settings) as db:
        finalize_job_sync(
            db,
            job_id=job_id,
            worker_id=worker_id,
            status=JobStatus.FAILED,
            error_code=code,
            error_message=message,
            require_not_cancelled=False,
        )
    metrics.jobs_total.labels(status="failed").inc()


def _retry_or_fail(settings: Settings, job_id: uuid.UUID, worker_id: str, message: str) -> None:
    _cleanup_partial(settings, job_id)
    with sync_session(settings) as db:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            return
        if job.attempt < settings.max_job_attempts and not job.cancel_requested:
            job.status = JobStatus.QUEUED.value
            job.attempt += 1
            job.lease_owner = None
            job.lease_expires_at = None
            job.version += 1
            backoff = min(60.0, 2.0**job.attempt) + random.uniform(0, 0.5)  # noqa: S311
            db.add(
                Outbox(
                    event_id=uuid.uuid4(),
                    kind="offline_job",
                    job_id=job.id,
                    payload={"job_id": str(job.id), "attempt": job.attempt, "retry": True},
                    available_at=datetime.now(UTC) + timedelta(seconds=backoff),
                )
            )
            metrics.jobs_total.labels(status="retry").inc()
        else:
            terminal = JobStatus.CANCELED if job.cancel_requested else JobStatus.FAILED
            finalize_job_sync(
                db,
                job_id=job_id,
                worker_id=worker_id,
                status=terminal,
                error_code=None if terminal == JobStatus.CANCELED else "transient_failure",
                error_message=None if terminal == JobStatus.CANCELED else message,
                require_not_cancelled=False,
            )
            metrics.jobs_total.labels(status=terminal.value.lower()).inc()


@celery_app.task(name="objectlens.tasks.run_benchmark", bind=True)
def run_benchmark(self: Any, benchmark_id: str) -> str:
    del self
    settings = get_settings()
    from objectlens.benchmarks.runner import run_benchmark_job

    try:
        run_benchmark_job(settings, uuid.UUID(benchmark_id))
        return "succeeded"
    except Exception as exc:
        logger.exception("benchmark_job_failed", extra={"extra_fields": {"benchmark_id": benchmark_id}})
        from objectlens.benchmarks.runner import fail_benchmark_job

        fail_benchmark_job(settings, uuid.UUID(benchmark_id), str(exc))
        return "failed"


@celery_app.task(name="objectlens.tasks.dispatch_outbox_task")
def dispatch_outbox_task() -> dict[str, int]:
    return dispatch_outbox_once(get_settings())


@celery_app.task(name="objectlens.tasks.recover_stale_jobs_task")
def recover_stale_jobs_task() -> dict[str, int]:
    settings = get_settings()
    with sync_session(settings) as db:
        counts = recover_stale_jobs_sync(
            db, max_attempts=settings.max_job_attempts, lease_seconds=settings.job_lease_seconds
        )
    return counts


@celery_app.task(name="objectlens.tasks.cleanup_retention_task")
def cleanup_retention_task() -> dict[str, int]:
    from objectlens.services.retention import cleanup_retention

    return cleanup_retention(get_settings())
