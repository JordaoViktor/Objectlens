"""Transactional outbox dispatcher with leasing, retries and backoff."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select

from objectlens.core.config import Settings, get_settings
from objectlens.persistence.db import sync_session
from objectlens.persistence.models import Outbox

logger = logging.getLogger(__name__)


def default_publisher(task_name: str, args: list[str], queue: str) -> str:
    from objectlens.workers.celery_app import celery_app

    result = celery_app.send_task(task_name, args=args, queue=queue)
    return str(result.id)


def _task_for(kind: str, payload: dict[str, Any]) -> tuple[str, list[str], str]:
    if kind == "offline_job":
        return "objectlens.tasks.analyze_job", [str(payload["job_id"])], "offline"
    if kind == "benchmark":
        return "objectlens.tasks.run_benchmark", [str(payload["benchmark_id"])], "benchmarks"
    raise ValueError(f"unknown outbox kind {kind!r}")


def dispatch_outbox_once(
    settings: Settings | None = None,
    *,
    publisher: Callable[[str, list[str], str], str] | None = None,
    batch_size: int = 20,
    max_attempts: int = 8,
) -> dict[str, int]:
    settings = settings or get_settings()
    publish = publisher or default_publisher
    dispatched = 0
    failed = 0
    now = datetime.now(UTC)
    with sync_session(settings) as db:
        rows = (
            db.execute(
                select(Outbox)
                .where(Outbox.sent_at.is_(None), Outbox.available_at <= now)
                .order_by(Outbox.created_at.asc())
                .limit(batch_size)
                .with_for_update(skip_locked=True)
            )
            .scalars()
            .all()
        )
        for row in rows:
            if row.attempts >= max_attempts:
                # Stop hot-looping; keep row observable with last_error.
                continue
            try:
                task_name, args, queue = _task_for(row.kind, row.payload)
                publish(task_name, args, queue)
                row.sent_at = datetime.now(UTC)
                row.attempts += 1
                row.last_error = None
                dispatched += 1
            except Exception as exc:
                row.attempts += 1
                row.last_error = str(exc)[:500]
                backoff = min(60.0, 2.0**row.attempts)
                row.available_at = datetime.now(UTC) + timedelta(seconds=backoff)
                failed += 1
                logger.warning(
                    "outbox_publish_failed",
                    extra={"extra_fields": {"outbox_id": str(row.id), "attempts": row.attempts}},
                )
    return {"dispatched": dispatched, "failed": failed}


def run_dispatcher_forever(interval_seconds: float = 1.0) -> None:
    while True:
        try:
            counts = dispatch_outbox_once()
            if counts["dispatched"] or counts["failed"]:
                logger.info("outbox_dispatch", extra={"extra_fields": counts})
        except Exception as exc:
            logger.error("outbox_dispatch_error", extra={"extra_fields": {"error": str(exc)}})
        time.sleep(interval_seconds)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="ObjectLens outbox dispatcher")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.loop:
        run_dispatcher_forever(args.interval)
    else:
        print(dispatch_outbox_once())


if __name__ == "__main__":
    main()
