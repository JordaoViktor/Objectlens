"""API serialization helpers for ORM models."""

from __future__ import annotations

from typing import Any

from objectlens.domain.session_config import SessionConfig
from objectlens.persistence.models import (
    BenchmarkRun,
    VisionSession,
)


def serialize_user(user: Any) -> dict[str, Any]:
    return {
        "id": str(user.id),
        "email": user.email,
        "display_name": user.display_name,
    }


def serialize_session(
    session: VisionSession,
    *,
    config: SessionConfig | None = None,
    live: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": str(session.id),
        "name": session.name,
        "source_type": session.source_type,
        "transport": session.transport,
        "mode": session.mode,
        "status": session.status,
        "model_id": session.model_id,
        "runtime": session.runtime,
        "device": session.device,
        "config_revision": session.config_revision,
        "track_epoch": session.track_epoch,
        "created_at": session.created_at,
        "started_at": session.started_at,
        "ended_at": session.ended_at,
        "last_error": session.last_error,
        "config": config,
        "live": live,
    }
    return payload


def serialize_benchmark(row: BenchmarkRun) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "status": row.status,
        "model_id": row.model_id,
        "runtime": row.runtime,
        "device": row.device,
        "config": row.config,
        "fixture_hash": row.fixture_hash,
        "environment": row.environment,
        "metrics": row.metrics,
        "error_message": row.error_message,
        "created_at": row.created_at,
        "started_at": row.started_at,
        "finished_at": row.finished_at,
    }
