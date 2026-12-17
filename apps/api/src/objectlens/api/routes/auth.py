"""Local authentication routes."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from objectlens.api.deps import (
    AuthDep,
    CsrfAuthDep,
    DbDep,
    SettingsDep,
    clear_auth_cookies,
    client_ip,
    get_rate_limiter,
    set_auth_cookies,
)
from objectlens.api.schemas import LoginRequest, LoginResponse, UserOut
from objectlens.api.serializers import serialize_user
from objectlens.core.errors import RateLimitError, UnauthorizedError
from objectlens.core.security import hash_password  # noqa: F401  (kept for service imports)
from objectlens.services.auth import authenticate, revoke_session

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    db: DbDep,
    settings: SettingsDep,
) -> JSONResponse:
    limiter = get_rate_limiter(request)
    key = f"{client_ip(request)}:{payload.email.strip().lower()}"
    decision = limiter.check(key)
    if not decision.allowed:
        raise RateLimitError("Too many login attempts; try again later")
    result = await authenticate(db, payload.email, payload.password, settings)
    if result is None:
        raise UnauthorizedError("Invalid email or password")
    await db.commit()
    response = JSONResponse(
        content=LoginResponse(
            user=UserOut(**serialize_user(result.user)),
            csrf_token=result.csrf_token,
            expires_at=result.expires_at,
        ).model_dump(mode="json")
    )
    set_auth_cookies(
        response,
        session_token=result.session_token,
        csrf_token=result.csrf_token,
        settings=settings,
    )
    return response


@router.post("/logout")
async def logout(auth: CsrfAuthDep, db: DbDep, settings: SettingsDep) -> JSONResponse:
    await revoke_session(db, auth.auth_session.id)
    await db.commit()
    response = JSONResponse({"ok": True})
    clear_auth_cookies(response, settings=settings)
    return response


@router.get("/me", response_model=UserOut)
async def me(auth: AuthDep) -> dict[str, object]:
    return serialize_user(auth.user)
