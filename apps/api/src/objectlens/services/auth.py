"""Local account authentication, opaque server-side sessions and CSRF checks."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from objectlens.core.config import Settings
from objectlens.core.security import (
    constant_time_equals,
    generate_token,
    hash_password,
    hash_token,
    verify_password,
)
from objectlens.persistence.models import AuthSession, User


@dataclass(frozen=True)
class AuthContext:
    user: User
    auth_session: AuthSession


@dataclass(frozen=True)
class LoginResult:
    user: User
    session_token: str
    csrf_token: str
    expires_at: datetime


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    normalized = email.strip().lower()
    result = await db.execute(select(User).where(User.email == normalized))
    return result.scalar_one_or_none()


async def create_user(db: AsyncSession, email: str, password: str, display_name: str | None = None) -> User:
    if "@" not in email or len(email) > 320:
        raise ValueError("invalid email address")
    normalized = email.strip().lower()
    user = User(
        email=normalized,
        password_hash=hash_password(password),
        display_name=display_name,
        active=True,
    )
    db.add(user)
    await db.flush()
    return user


async def authenticate(db: AsyncSession, email: str, password: str, settings: Settings) -> LoginResult | None:
    user = await get_user_by_email(db, email)
    if user is None or not user.active:
        # Run a dummy verification to reduce timing differences.
        verify_password(
            password, "$argon2id$v=19$m=65536,t=2,p=1$c29tZXNhbHQ$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        )
        return None
    if not verify_password(password, user.password_hash):
        return None
    secret = settings.effective_session_secret()
    session_token = generate_token(32)
    csrf_token = generate_token(24)
    now = datetime.now(UTC)
    auth_session = AuthSession(
        token_hash=hash_token(secret, session_token),
        csrf_hash=hash_token(secret, csrf_token),
        user_id=user.id,
        expires_at=now + timedelta(hours=settings.session_ttl_hours),
        last_seen_at=now,
    )
    db.add(auth_session)
    await db.flush()
    return LoginResult(
        user=user,
        session_token=session_token,
        csrf_token=csrf_token,
        expires_at=auth_session.expires_at,
    )


async def resolve_session(db: AsyncSession, session_token: str, settings: Settings) -> AuthContext | None:
    if not session_token or len(session_token) > 256:
        return None
    secret = settings.effective_session_secret()
    token_hash = hash_token(secret, session_token)
    result = await db.execute(
        select(AuthSession, User)
        .join(User, User.id == AuthSession.user_id)
        .where(AuthSession.token_hash == token_hash)
    )
    row = result.first()
    if row is None:
        return None
    auth_session, user = row
    now = datetime.now(UTC)
    expires = auth_session.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    if auth_session.revoked_at is not None or expires <= now or not user.active:
        return None
    return AuthContext(user=user, auth_session=auth_session)


async def revoke_session(db: AsyncSession, auth_session_id: uuid.UUID) -> None:
    await db.execute(
        update(AuthSession).where(AuthSession.id == auth_session_id).values(revoked_at=datetime.now(UTC))
    )


def verify_csrf(settings: Settings, auth: AuthContext, cookie_token: str | None, header_token: str | None) -> bool:
    if not cookie_token or not header_token:
        return False
    if not constant_time_equals(cookie_token, header_token):
        return False
    secret = settings.effective_session_secret()
    return constant_time_equals(hash_token(secret, header_token), auth.auth_session.csrf_hash)


async def purge_expired_auth_sessions(db: AsyncSession) -> int:
    now = datetime.now(UTC)
    result = await db.execute(
        select(AuthSession).where((AuthSession.expires_at < now) | (AuthSession.revoked_at.is_not(None)))
    )
    rows = result.scalars().all()
    for row in rows:
        await db.delete(row)
    return len(rows)
