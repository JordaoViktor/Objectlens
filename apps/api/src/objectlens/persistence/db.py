"""Database engine/session factories for async API and sync worker contexts."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from objectlens.core.config import Settings, get_settings

_async_engine: AsyncEngine | None = None
_async_factory: async_sessionmaker[AsyncSession] | None = None
_sync_engine = None
_sync_factory: sessionmaker[Session] | None = None


def reset_engines() -> None:
    global _async_engine, _async_factory, _sync_engine, _sync_factory
    _async_engine = None
    _async_factory = None
    _sync_engine = None
    _sync_factory = None


def get_async_engine(settings: Settings | None = None) -> AsyncEngine:
    global _async_engine
    if _async_engine is None:
        settings = settings or get_settings()
        _async_engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
        )
    return _async_engine


def get_async_sessionmaker(settings: Settings | None = None) -> async_sessionmaker[AsyncSession]:
    global _async_factory
    if _async_factory is None:
        _async_factory = async_sessionmaker(get_async_engine(settings), expire_on_commit=False, autoflush=False)
    return _async_factory


async def get_db() -> AsyncIterator[AsyncSession]:
    factory = get_async_sessionmaker()
    async with factory() as session:
        yield session


def get_sync_engine(settings: Settings | None = None):  # type: ignore[no-untyped-def]
    global _sync_engine
    if _sync_engine is None:
        settings = settings or get_settings()
        _sync_engine = create_engine(settings.database_url, pool_pre_ping=True, pool_size=5)
    return _sync_engine


def get_sync_sessionmaker(settings: Settings | None = None) -> sessionmaker[Session]:
    global _sync_factory
    if _sync_factory is None:
        _sync_factory = sessionmaker(get_sync_engine(settings), expire_on_commit=False, autoflush=False)
    return _sync_factory


@contextmanager
def sync_session(settings: Settings | None = None) -> Iterator[Session]:
    factory = get_sync_sessionmaker(settings)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
