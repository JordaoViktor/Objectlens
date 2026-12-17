"""FastAPI application factory, lifecycle, middleware and error envelopes."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from objectlens import __version__
from objectlens.api.routes import (
    auth,
    benchmarks,
    capabilities,
    events,
    health,
    jobs,
    sessions,
    stream,
    videos,
    zones,
)
from objectlens.core.config import Settings, get_settings
from objectlens.core.errors import AppError
from objectlens.core.logging import configure_logging, get_request_id, set_request_id
from objectlens.core.metrics import api_errors_total, api_request_duration_seconds
from objectlens.core.observability import configure_otel
from objectlens.persistence.db import get_async_engine, reset_engines
from objectlens.services.live import LiveSessionManager

logger = logging.getLogger(__name__)


class _BodyTooLarge(Exception):
    pass


class BodyLimitMiddleware:
    """Bound request bodies while streaming, before endpoints process them."""

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    def _limit_for(self, path: str, method: str) -> int:
        if path.rstrip("/") == "/api/v1/videos" and method == "POST":
            return self.settings.max_upload_bytes + 1_000_000
        return 1_000_000

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET"))
        limit = self._limit_for(path, method)
        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        content_length = headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > limit:
            await self._send_413(send)
            return
        received = 0
        started = False

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received += len(body)
                if received > limit:
                    raise _BodyTooLarge()
            return message

        async def send_wrapper(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, send_wrapper)
        except _BodyTooLarge:
            if not started:
                await self._send_413(send)

    @staticmethod
    async def _send_413(send: Send) -> None:
        body = b'{"error":{"code":"payload_too_large","message":"Request body exceeds configured limit"}}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _error_response(
    *, status_code: int, code: str, message: str, details: Any = None, headers: dict[str, str] | None = None
) -> JSONResponse:
    payload: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "details": details if details is not None else {},
            "request_id": get_request_id(),
        }
    }
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    configure_logging("DEBUG" if settings.app_env == "test" else "INFO")
    settings.ensure_directories()
    manager = LiveSessionManager(settings)
    manager.start_sweeper()
    app.state.live_manager = manager
    configure_otel(app, settings)
    logger.info(
        "api_starting",
        extra={"extra_fields": {"env": settings.app_env, "version": __version__}},
    )
    try:
        yield
    finally:
        await manager.stop_all()
        try:
            engine = get_async_engine(settings)
            await engine.dispose()
        except Exception:
            pass
        reset_engines()
        logger.info("api_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="ObjectLens API",
        version=__version__,
        description="Local-first real-time object detection, tracking and analytics API.",
        lifespan=lifespan,
        docs_url="/docs" if settings.app_env != "production" else None,
        redoc_url=None,
    )
    app.state.settings = settings

    app.add_middleware(BodyLimitMiddleware, settings=settings)
    if settings.origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-CSRF-Token", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
        )

    @app.middleware("http")
    async def observability_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Any]],
    ) -> Any:
        request_id = request.headers.get("X-Request-ID")
        if not request_id or len(request_id) > 64 or not request_id.isascii():
            request_id = uuid.uuid4().hex
        set_request_id(request_id)
        start = time.perf_counter()
        status_code = 500
        response: Any = None
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except AppError as exc:
            status_code = exc.status_code
            response = _error_response(
                status_code=exc.status_code,
                code=exc.code,
                message=exc.message,
                details=exc.details,
                headers=exc.headers,
            )
            return response
        except HTTPException as exc:
            status_code = exc.status_code
            return _error_response(
                status_code=exc.status_code,
                code=f"http_{exc.status_code}",
                message=str(exc.detail),
            )
        except RequestValidationError as exc:
            status_code = 422
            return _error_response(
                status_code=422,
                code="validation_error",
                message="Request validation failed",
                details=[
                    {"loc": list(err.get("loc", [])), "msg": err.get("msg", ""), "type": err.get("type", "")}
                    for err in exc.errors()
                ],
            )
        except Exception:
            logger.exception("unhandled_api_error")
            status_code = 500
            return _error_response(
                status_code=500,
                code="internal_error",
                message="Internal server error",
            )
        finally:
            duration = time.perf_counter() - start
            route = request.scope.get("route")
            route_path = getattr(route, "path", "unmatched")
            method = request.method
            api_request_duration_seconds.labels(
                method=method, route=str(route_path), status=str(status_code)
            ).observe(duration)
            if status_code >= 400:
                api_errors_total.labels(status=str(status_code)).inc()
            logger.info(
                "http_request",
                extra={
                    "request_id": request_id,
                    "duration_ms": round(duration * 1000, 2),
                    "route": route_path,
                    "status_code": status_code,
                },
            )
            if response is not None:
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Content-Type-Options"] = "nosniff"
                response.headers["X-Frame-Options"] = "DENY"
                response.headers["Referrer-Policy"] = "no-referrer"
                response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
                response.headers["Cache-Control"] = "no-store"
                if settings.cookie_secure:
                    response.headers["Strict-Transport-Security"] = "max-age=31536000"

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        del request
        return _error_response(
            status_code=422,
            code="validation_error",
            message="Request validation failed",
            details=[
                {"loc": list(err.get("loc", [])), "msg": err.get("msg", ""), "type": err.get("type", "")}
                for err in exc.errors()
            ],
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        del request
        code = "not_found" if exc.status_code == 404 else f"http_{exc.status_code}"
        return _error_response(status_code=exc.status_code, code=code, message=str(exc.detail))

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        del request
        return _error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        del request
        logger.exception("unhandled_exception")
        return _error_response(status_code=500, code="internal_error", message="Internal server error")

    app.include_router(health.router)
    prefix = "/api/v1"
    app.include_router(auth.router, prefix=prefix)
    app.include_router(capabilities.router, prefix=prefix)
    app.include_router(sessions.router, prefix=prefix)
    app.include_router(zones.router, prefix=prefix)
    app.include_router(events.router, prefix=prefix)
    app.include_router(stream.router, prefix=prefix)
    app.include_router(videos.router, prefix=prefix)
    app.include_router(jobs.router, prefix=prefix)
    app.include_router(benchmarks.router, prefix=prefix)
    return app


app = create_app()
