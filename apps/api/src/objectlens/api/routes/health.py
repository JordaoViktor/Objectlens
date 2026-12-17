"""Health, readiness, metrics and capabilities-safe diagnostics."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import text

from objectlens.api.deps import SESSION_COOKIE, get_app_settings
from objectlens.core.metrics import render_metrics
from objectlens.persistence.db import get_async_engine
from objectlens.services.auth import resolve_session

router = APIRouter(tags=["health"])


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    return {"status": "ok", "service": "objectlens-api"}


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    settings = get_app_settings(request)
    db_ok = False
    redis_ok = False
    db_error: str | None = None
    redis_error: str | None = None
    try:
        engine = get_async_engine(settings)
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        db_error = exc.__class__.__name__
    try:
        import redis.asyncio as redis_async

        client = redis_async.from_url(settings.redis_url, socket_timeout=1.0, socket_connect_timeout=1.0)
        try:
            await client.ping()
            redis_ok = True
        finally:
            await client.aclose()  # type: ignore[attr-defined]
    except Exception as exc:
        redis_error = exc.__class__.__name__
    status = "ready" if db_ok else "not_ready"
    code = 200 if db_ok else 503
    return JSONResponse(
        status_code=code,
        content={
            "status": status,
            "database": {"ok": db_ok, **({"error": db_error} if db_error else {})},
            "redis": {"ok": redis_ok, **({"error": redis_error} if redis_error else {})},
            "demo_mode": settings.demo_mode,
        },
    )


def _is_local(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


def _is_private_network(request: Request) -> bool:
    import ipaddress

    host = request.client.host if request.client else ""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_private and not addr.is_loopback


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    settings = get_app_settings(request)
    allowed = _is_local(request) or (settings.metrics_allow_private and _is_private_network(request))
    if not allowed:
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            return JSONResponse(
                status_code=401, content={"error": {"code": "unauthorized", "message": "Authentication required"}}
            )
        from objectlens.persistence.db import get_async_sessionmaker

        factory = get_async_sessionmaker(settings)
        async with factory() as db:
            auth = await resolve_session(db, token, settings)
            if auth is None:
                return JSONResponse(
                    status_code=401,
                    content={"error": {"code": "unauthorized", "message": "Authentication required"}},
                )
    return Response(content=render_metrics(), media_type="text/plain; version=0.0.4; charset=utf-8")
