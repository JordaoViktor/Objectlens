"""FastAPI dependencies for authentication, CSRF, settings and live manager."""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from objectlens.core.config import Settings, get_settings
from objectlens.core.errors import ForbiddenError, UnauthorizedError
from objectlens.core.security import SlidingWindowRateLimiter
from objectlens.persistence.db import get_db
from objectlens.services.auth import AuthContext, resolve_session, verify_csrf
from objectlens.services.live import LiveSessionManager

SESSION_COOKIE = "ol_session"
CSRF_COOKIE = "ol_csrf"
CSRF_HEADER = "X-CSRF-Token"


def get_app_settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


def get_live_manager(request: Request) -> LiveSessionManager:
    manager = getattr(request.app.state, "live_manager", None)
    if manager is None:
        raise RuntimeError("live session manager is not initialized")
    return cast(LiveSessionManager, manager)


async def get_auth(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AuthContext:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise UnauthorizedError()
    auth = await resolve_session(db, token, settings)
    if auth is None:
        raise UnauthorizedError("Session expired or invalid")
    return auth


async def require_csrf(
    request: Request,
    auth: Annotated[AuthContext, Depends(get_auth)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AuthContext:
    cookie_token = request.cookies.get(CSRF_COOKIE)
    header_token = request.headers.get(CSRF_HEADER)
    if not verify_csrf(settings, auth, cookie_token, header_token):
        raise ForbiddenError("CSRF validation failed")
    if auth.auth_session.csrf_hash is None:
        raise ForbiddenError("CSRF validation failed")
    return auth


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    limiter = getattr(request.app.state, "login_rate_limiter", None)
    if not isinstance(limiter, SlidingWindowRateLimiter):
        settings = get_app_settings(request)
        limiter = SlidingWindowRateLimiter(settings.login_rate_limit_per_minute)
        request.app.state.login_rate_limiter = limiter
    return limiter


def client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def set_auth_cookies(
    response: JSONResponse,
    *,
    session_token: str,
    csrf_token: str,
    settings: Settings,
) -> None:
    max_age = settings.session_ttl_hours * 3600
    response.set_cookie(
        SESSION_COOKIE,
        session_token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        CSRF_COOKIE,
        csrf_token,
        httponly=False,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )


def clear_auth_cookies(response: JSONResponse, *, settings: Settings) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")


DbDep = Annotated[AsyncSession, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
AuthDep = Annotated[AuthContext, Depends(get_auth)]
CsrfAuthDep = Annotated[AuthContext, Depends(require_csrf)]
ManagerDep = Annotated[LiveSessionManager, Depends(get_live_manager)]
