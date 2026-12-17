"""Celery application with bounded queues and scheduled maintenance tasks."""

from __future__ import annotations

import os

from celery import Celery

from objectlens.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "objectlens",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["objectlens.workers.tasks"],
)

celery_app.conf.update(
    task_default_queue="offline",
    task_acks_late=True,
    task_acks_on_failure_or_timeout=True,
    worker_prefetch_multiplier=1,
    worker_concurrency=int(os.environ.get("CELERY_CONCURRENCY", "1")),
    task_track_started=True,
    task_soft_time_limit=int(settings.max_job_processing_seconds),
    task_time_limit=int(settings.max_job_processing_seconds) + 30,
    broker_connection_retry_on_startup=True,
    task_always_eager=os.environ.get("CELERY_TASK_ALWAYS_EAGER", "false").lower() == "true",
    task_eager_propagates=True,
    task_routes={
        "objectlens.tasks.analyze_job": {"queue": "offline"},
        "objectlens.tasks.run_benchmark": {"queue": "benchmarks"},
        "objectlens.tasks.dispatch_outbox_task": {"queue": "maintenance"},
        "objectlens.tasks.recover_stale_jobs_task": {"queue": "maintenance"},
        "objectlens.tasks.cleanup_retention_task": {"queue": "maintenance"},
    },
    beat_schedule={
        "dispatch-outbox": {
            "task": "objectlens.tasks.dispatch_outbox_task",
            "schedule": 2.0,
            "options": {"queue": "maintenance"},
        },
        "recover-stale-jobs": {
            "task": "objectlens.tasks.recover_stale_jobs_task",
            "schedule": 30.0,
            "options": {"queue": "maintenance"},
        },
        "cleanup-retention": {
            "task": "objectlens.tasks.cleanup_retention_task",
            "schedule": 300.0,
            "options": {"queue": "maintenance"},
        },
    },
)
