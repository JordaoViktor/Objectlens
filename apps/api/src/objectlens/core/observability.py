"""Optional OpenTelemetry wiring controlled by OTEL_ENABLED."""

from __future__ import annotations

import logging

from objectlens.core.config import Settings

logger = logging.getLogger(__name__)


def configure_otel(app: object, settings: Settings) -> None:
    if not settings.otel_enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "objectlens-api"}))
        exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_endpoint + "/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)  # type: ignore[arg-type]
        logger.info("otel_enabled", extra={"extra_fields": {"endpoint": settings.otel_exporter_endpoint}})
    except Exception as exc:
        logger.warning("otel_setup_failed", extra={"extra_fields": {"error": str(exc)}})
