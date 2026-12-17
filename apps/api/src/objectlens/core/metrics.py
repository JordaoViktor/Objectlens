"""Prometheus metrics with bounded label sets."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry()

frames_received_total = Counter(
    "objectlens_frames_received_total",
    "Frames accepted by a live session transport.",
    ["transport"],
    registry=REGISTRY,
)

frames_dropped_total = Counter(
    "objectlens_frames_dropped_total",
    "Frames dropped before inference.",
    ["reason"],
    registry=REGISTRY,
)

inference_duration_seconds = Histogram(
    "objectlens_inference_duration_seconds",
    "Detector inference duration in seconds.",
    ["runtime", "model"],
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)

frame_processing_duration_seconds = Histogram(
    "objectlens_frame_processing_duration_seconds",
    "Full frame processing duration in seconds.",
    ["mode"],
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)

active_sessions = Gauge(
    "objectlens_active_sessions",
    "Active live sessions in this process.",
    registry=REGISTRY,
)

queue_depth = Gauge(
    "objectlens_queue_depth",
    "Current mailbox depth across live sessions.",
    registry=REGISTRY,
)

jobs_total = Counter(
    "objectlens_jobs_total",
    "Offline analysis jobs by terminal or current status.",
    ["status"],
    registry=REGISTRY,
)

job_duration_seconds = Histogram(
    "objectlens_job_duration_seconds",
    "Offline job duration in seconds.",
    buckets=(0.1, 0.5, 1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0),
    registry=REGISTRY,
)

decode_errors_total = Counter(
    "objectlens_decode_errors_total",
    "Frame or media decode errors.",
    ["kind"],
    registry=REGISTRY,
)

event_write_errors_total = Counter(
    "objectlens_event_write_errors_total",
    "Persistence failures while writing events or aggregates.",
    ["kind"],
    registry=REGISTRY,
)

api_request_duration_seconds = Histogram(
    "objectlens_api_request_duration_seconds",
    "API request duration in seconds.",
    ["method", "route", "status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)

api_errors_total = Counter(
    "objectlens_api_errors_total",
    "API error responses.",
    ["status"],
    registry=REGISTRY,
)


def render_metrics() -> bytes:
    return generate_latest(REGISTRY)
