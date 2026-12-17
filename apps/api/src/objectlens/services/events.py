"""Event persistence, metric bucket aggregation, queries, analytics and export."""

from __future__ import annotations

import csv
import io
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from objectlens.domain.models import ProcessingResult, ZoneEventModel
from objectlens.persistence.models import DetectionEvent, MetricBucket


def _zone_uuid(value: str | None) -> uuid.UUID | None:
    if not value:
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


def _event_values(
    *,
    owner_id: uuid.UUID,
    session_id: uuid.UUID,
    epoch: int,
    event: ZoneEventModel,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    return {
        "id": uuid.uuid4(),
        "owner_id": owner_id,
        "session_id": session_id,
        "epoch": epoch,
        "track_id": event.track_id,
        "event_key": event.event_key,
        "sequence": event.sequence,
        "event_type": event.event_type,
        "class_id": event.class_id,
        "label": event.label,
        "confidence": event.confidence,
        "timestamp_ms": event.timestamp_ms,
        "zone_key": _zone_uuid(event.zone_key),
        "zone_revision": event.zone_revision,
        "dwell_ms": event.dwell_ms,
        "direction": event.direction,
        "reason": event.reason,
        "payload": event.payload,
        "created_at": created_at or datetime.now(UTC),
    }


async def persist_events_async(
    db: AsyncSession,
    *,
    owner_id: uuid.UUID,
    session_id: uuid.UUID,
    epoch: int,
    events: list[ZoneEventModel],
) -> int:
    if not events:
        return 0
    values = [
        _event_values(owner_id=owner_id, session_id=session_id, epoch=epoch, event=event) for event in events
    ]
    stmt = (
        pg_insert(DetectionEvent)
        .values(values)
        .on_conflict_do_nothing(index_elements=["event_key"])
        .returning(DetectionEvent.id)
    )
    result = await db.execute(stmt)
    return len(list(result.scalars().all()))


def persist_events_sync(
    db: Session,
    *,
    owner_id: uuid.UUID,
    session_id: uuid.UUID,
    epoch: int,
    events: list[ZoneEventModel],
) -> int:
    if not events:
        return 0
    values = [
        _event_values(owner_id=owner_id, session_id=session_id, epoch=epoch, event=event) for event in events
    ]
    stmt = (
        pg_insert(DetectionEvent)
        .values(values)
        .on_conflict_do_nothing(index_elements=["event_key"])
        .returning(DetectionEvent.id)
    )
    result = db.execute(stmt)
    return len(list(result.scalars().all()))


def _bucket_start(timestamp: datetime, seconds: int = 5) -> datetime:
    ts = timestamp.astimezone(UTC)
    epoch = int(ts.timestamp())
    return datetime.fromtimestamp(epoch - (epoch % seconds), tz=UTC)


async def record_metric_result_async(
    db: AsyncSession,
    *,
    session_id: uuid.UUID,
    result: ProcessingResult,
    happened_at: datetime,
) -> None:
    """Upsert session-level (class_id=-1) and per-class aggregate buckets."""
    bucket = _bucket_start(happened_at)
    dims: dict[int, dict[str, float]] = {
        -1: {
            "detections": float(len(result.detections)),
            "max_active_tracks": float(result.active_tracks),
            "unique_tracks": float(result.unique_tracks),
        }
    }
    class_counts: dict[int, int] = defaultdict(int)
    for det in result.detections:
        class_counts[det.class_id] += 1
    for cid, count in class_counts.items():
        dims[cid] = {
            "detections": float(count),
            "max_active_tracks": float(count),
            "unique_tracks": float(result.unique_tracks),
        }
    rows = []
    for class_id, extra in dims.items():
        rows.append(
            {
                "id": uuid.uuid4(),
                "session_id": session_id,
                "bucket_start": bucket,
                "class_id": class_id,
                "frames_processed": 1,
                "frames_dropped": int(result.dropped_frames),
                "detections": int(extra["detections"]),
                "max_active_tracks": int(extra["max_active_tracks"]),
                "unique_tracks": int(extra["unique_tracks"]),
                "inference_ms_sum": float(result.inference_ms),
                "processing_ms_sum": float(result.processing_ms),
                "samples": 1,
            }
        )
    stmt = pg_insert(MetricBucket).values(rows)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_metric_bucket",
        set_={
            "frames_processed": MetricBucket.frames_processed + stmt.excluded.frames_processed,
            "frames_dropped": MetricBucket.frames_dropped + stmt.excluded.frames_dropped,
            "detections": MetricBucket.detections + stmt.excluded.detections,
            "max_active_tracks": func.greatest(MetricBucket.max_active_tracks, stmt.excluded.max_active_tracks),
            "unique_tracks": func.greatest(MetricBucket.unique_tracks, stmt.excluded.unique_tracks),
            "inference_ms_sum": MetricBucket.inference_ms_sum + stmt.excluded.inference_ms_sum,
            "processing_ms_sum": MetricBucket.processing_ms_sum + stmt.excluded.processing_ms_sum,
            "samples": MetricBucket.samples + stmt.excluded.samples,
        },
    )
    await db.execute(stmt)


def record_metric_result_sync(
    db: Session,
    *,
    session_id: uuid.UUID,
    result: ProcessingResult,
    happened_at: datetime,
) -> None:
    bucket = _bucket_start(happened_at)
    class_counts: dict[int, int] = defaultdict(int)
    for det in result.detections:
        class_counts[det.class_id] += 1
    dims: dict[int, tuple[int, int]] = {
        -1: (len(result.detections), result.active_tracks),
    }
    for cid, count in class_counts.items():
        dims[cid] = (count, count)
    rows = [
        {
            "id": uuid.uuid4(),
            "session_id": session_id,
            "bucket_start": bucket,
            "class_id": class_id,
            "frames_processed": 1,
            "frames_dropped": int(result.dropped_frames),
            "detections": int(det_count),
            "max_active_tracks": int(active),
            "unique_tracks": int(result.unique_tracks),
            "inference_ms_sum": float(result.inference_ms),
            "processing_ms_sum": float(result.processing_ms),
            "samples": 1,
        }
        for class_id, (det_count, active) in dims.items()
    ]
    stmt = pg_insert(MetricBucket).values(rows)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_metric_bucket",
        set_={
            "frames_processed": MetricBucket.frames_processed + stmt.excluded.frames_processed,
            "frames_dropped": MetricBucket.frames_dropped + stmt.excluded.frames_dropped,
            "detections": MetricBucket.detections + stmt.excluded.detections,
            "max_active_tracks": func.greatest(MetricBucket.max_active_tracks, stmt.excluded.max_active_tracks),
            "unique_tracks": func.greatest(MetricBucket.unique_tracks, stmt.excluded.unique_tracks),
            "inference_ms_sum": MetricBucket.inference_ms_sum + stmt.excluded.inference_ms_sum,
            "processing_ms_sum": MetricBucket.processing_ms_sum + stmt.excluded.processing_ms_sum,
            "samples": MetricBucket.samples + stmt.excluded.samples,
        },
    )
    db.execute(stmt)


def serialize_event(row: DetectionEvent) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "session_id": str(row.session_id),
        "epoch": row.epoch,
        "track_id": row.track_id,
        "event_key": row.event_key,
        "sequence": row.sequence,
        "event_type": row.event_type,
        "class_id": row.class_id,
        "label": row.label,
        "confidence": row.confidence,
        "timestamp_ms": row.timestamp_ms,
        "zone_key": str(row.zone_key) if row.zone_key else None,
        "zone_revision": row.zone_revision,
        "dwell_ms": row.dwell_ms,
        "direction": row.direction,
        "reason": row.reason,
        "payload": row.payload,
        "created_at": row.created_at.isoformat(),
    }


async def query_events(
    db: AsyncSession,
    *,
    session_id: uuid.UUID,
    event_type: str | None = None,
    label: str | None = None,
    track_id: str | None = None,
    zone_key: uuid.UUID | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[DetectionEvent], int]:
    filters = [DetectionEvent.session_id == session_id]
    if event_type:
        filters.append(DetectionEvent.event_type == event_type)
    if label:
        filters.append(DetectionEvent.label == label)
    if track_id:
        filters.append(DetectionEvent.track_id == track_id)
    if zone_key:
        filters.append(DetectionEvent.zone_key == zone_key)
    if since:
        filters.append(DetectionEvent.created_at >= since)
    if until:
        filters.append(DetectionEvent.created_at <= until)
    total_result = await db.execute(select(func.count()).select_from(DetectionEvent).where(*filters))
    total = int(total_result.scalar_one())
    result = await db.execute(
        select(DetectionEvent)
        .where(*filters)
        .order_by(DetectionEvent.created_at.desc(), DetectionEvent.sequence.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def fetch_all_events_for_export(db: AsyncSession, session_id: uuid.UUID) -> list[DetectionEvent]:
    result = await db.execute(
        select(DetectionEvent)
        .where(DetectionEvent.session_id == session_id)
        .order_by(DetectionEvent.created_at.asc(), DetectionEvent.sequence.asc())
    )
    return list(result.scalars().all())


def events_to_csv(rows: list[DetectionEvent]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "event_id",
            "event_key",
            "event_type",
            "session_id",
            "epoch",
            "track_id",
            "sequence",
            "class_id",
            "label",
            "confidence",
            "timestamp_ms",
            "zone_key",
            "zone_revision",
            "dwell_ms",
            "direction",
            "reason",
            "created_at",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.id,
                row.event_key,
                row.event_type,
                row.session_id,
                row.epoch,
                row.track_id,
                row.sequence,
                row.class_id,
                row.label,
                f"{row.confidence:.4f}",
                row.timestamp_ms,
                row.zone_key or "",
                row.zone_revision if row.zone_revision is not None else "",
                row.dwell_ms if row.dwell_ms is not None else "",
                row.direction or "",
                row.reason or "",
                row.created_at.isoformat(),
            ]
        )
    return buffer.getvalue()


async def session_analytics(
    db: AsyncSession,
    *,
    session_id: uuid.UUID,
    since: datetime | None = None,
    until: datetime | None = None,
    bucket_seconds: int = 60,
) -> dict[str, Any]:
    now = datetime.now(UTC)
    until = until or now
    since = since or (until - timedelta(hours=1))
    bucket_seconds = max(5, min(bucket_seconds, 3600))
    metric_result = await db.execute(
        select(MetricBucket)
        .where(
            MetricBucket.session_id == session_id,
            MetricBucket.bucket_start >= since,
            MetricBucket.bucket_start <= until,
        )
        .order_by(MetricBucket.bucket_start.asc())
    )
    metric_rows = list(metric_result.scalars().all())
    event_result = await db.execute(
        select(DetectionEvent)
        .where(
            DetectionEvent.session_id == session_id,
            DetectionEvent.created_at >= since,
            DetectionEvent.created_at <= until,
        )
        .order_by(DetectionEvent.created_at.asc())
    )
    event_rows = list(event_result.scalars().all())

    buckets: dict[datetime, dict[str, Any]] = {}

    def bucket_for(ts: datetime) -> datetime:
        ts = ts.astimezone(UTC)
        epoch = int(ts.timestamp())
        return datetime.fromtimestamp(epoch - (epoch % bucket_seconds), tz=UTC)

    for row in metric_rows:
        if row.class_id != -1:
            continue
        key = bucket_for(row.bucket_start)
        slot = buckets.setdefault(
            key,
            {
                "bucket_start": key.isoformat(),
                "frames_processed": 0,
                "frames_dropped": 0,
                "detections": 0,
                "max_active_tracks": 0,
                "unique_tracks": 0,
                "inference_ms_sum": 0.0,
                "processing_ms_sum": 0.0,
                "samples": 0,
                "events": 0,
            },
        )
        slot["frames_processed"] += row.frames_processed
        slot["frames_dropped"] += row.frames_dropped
        slot["detections"] += row.detections
        slot["max_active_tracks"] = max(slot["max_active_tracks"], row.max_active_tracks)
        slot["unique_tracks"] = max(slot["unique_tracks"], row.unique_tracks)
        slot["inference_ms_sum"] += row.inference_ms_sum
        slot["processing_ms_sum"] += row.processing_ms_sum
        slot["samples"] += row.samples

    event_breakdown: dict[str, int] = defaultdict(int)
    class_event_breakdown: dict[str, int] = defaultdict(int)
    zone_breakdown: dict[str, int] = defaultdict(int)
    for ev in event_rows:
        event_breakdown[ev.event_type] += 1
        class_event_breakdown[ev.label] += 1
        if ev.zone_key:
            zone_breakdown[str(ev.zone_key)] += 1
        key = bucket_for(ev.created_at)
        slot = buckets.setdefault(
            key,
            {
                "bucket_start": key.isoformat(),
                "frames_processed": 0,
                "frames_dropped": 0,
                "detections": 0,
                "max_active_tracks": 0,
                "unique_tracks": 0,
                "inference_ms_sum": 0.0,
                "processing_ms_sum": 0.0,
                "samples": 0,
                "events": 0,
            },
        )
        slot["events"] += 1

    timeline = []
    total_frames = 0
    total_samples = 0
    total_inference = 0.0
    total_processing = 0.0
    for key in sorted(buckets):
        slot = buckets[key]
        samples = slot["samples"]
        total_frames += slot["frames_processed"]
        total_samples += samples
        total_inference += slot["inference_ms_sum"]
        total_processing += slot["processing_ms_sum"]
        timeline.append(
            {
                **slot,
                "avg_inference_ms": round(slot["inference_ms_sum"] / samples, 3) if samples else None,
                "avg_processing_ms": round(slot["processing_ms_sum"] / samples, 3) if samples else None,
            }
        )
    return {
        "session_id": str(session_id),
        "since": since.isoformat(),
        "until": until.isoformat(),
        "bucket_seconds": bucket_seconds,
        "timeline": timeline,
        "events_by_type": dict(event_breakdown),
        "events_by_label": dict(class_event_breakdown),
        "events_by_zone": dict(zone_breakdown),
        "totals": {
            "frames_processed": total_frames,
            "samples": total_samples,
            "avg_inference_ms": round(total_inference / total_samples, 3) if total_samples else None,
            "avg_processing_ms": round(total_processing / total_samples, 3) if total_samples else None,
            "events": len(event_rows),
        },
    }
