"""Shared test defaults. Integration tests override DB/Redis with containers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("DEMO_MODE", "true")
os.environ.setdefault("SESSION_SECRET", "test_session_secret_abcdefghijklmnopqrstuvwxyz")
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://objectlens:invalid@127.0.0.1:1/objectlens_test")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:1/0")
os.environ.setdefault("ALLOWED_ORIGINS", "http://testserver,http://localhost:3000")
_tmp = Path(tempfile.mkdtemp(prefix="objectlens-unit-"))
os.environ.setdefault("MEDIA_DIR", str(_tmp / "media"))
os.environ.setdefault("ARTIFACT_DIR", str(_tmp / "artifacts"))

from objectlens.core.config import clear_settings_cache

clear_settings_cache()

# --- Integration / security test infrastructure (containers start lazily) ---
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest


@dataclass(frozen=True)
class IntegrationEnvironment:
    database_url: str
    redis_url: str
    media_dir: Path
    artifact_dir: Path
    model_dir: Path


@pytest.fixture(scope="session")
def integration_env() -> Iterator[IntegrationEnvironment]:
    from testcontainers.community.postgres import PostgresContainer
    from testcontainers.community.redis import RedisContainer

    postgres = PostgresContainer(
        "postgres:16-alpine",
        username="objectlens",
        password="objectlens_test_password",
        dbname="objectlens",
    )
    redis = RedisContainer("redis:7-alpine")
    postgres.start()
    redis.start()
    base_tmp = Path(tempfile.mkdtemp(prefix="objectlens-integration-"))
    try:
        pg_host = postgres.get_container_host_ip()
        pg_port = postgres.get_exposed_port(5432)
        redis_host = redis.get_container_host_ip()
        redis_port = redis.get_exposed_port(6379)
        env = IntegrationEnvironment(
            database_url=f"postgresql+psycopg://objectlens:objectlens_test_password@{pg_host}:{pg_port}/objectlens",
            redis_url=f"redis://{redis_host}:{redis_port}/0",
            media_dir=base_tmp / "media",
            artifact_dir=base_tmp / "artifacts",
            model_dir=base_tmp / "models",
        )
        original = {
            key: os.environ.get(key)
            for key in [
                "APP_ENV",
                "DEMO_MODE",
                "SESSION_SECRET",
                "DATABASE_URL",
                "REDIS_URL",
                "ALLOWED_ORIGINS",
                "MEDIA_DIR",
                "ARTIFACT_DIR",
                "MODEL_DIR",
                "MODEL_MANIFEST",
                "MAX_LIVE_SESSIONS",
                "MAX_OFFLINE_JOBS",
                "LOGIN_RATE_LIMIT_PER_MINUTE",
            ]
        }
        os.environ.update(
            {
                "APP_ENV": "test",
                "DEMO_MODE": "true",
                "SESSION_SECRET": "integration_session_secret_abcdefghijklmnopqrstuvwxyz",
                "DATABASE_URL": env.database_url,
                "REDIS_URL": env.redis_url,
                "ALLOWED_ORIGINS": "http://testserver,http://localhost:13010,http://localhost:3000",
                "MEDIA_DIR": str(env.media_dir),
                "ARTIFACT_DIR": str(env.artifact_dir),
                "MODEL_DIR": str(env.model_dir),
                "MODEL_MANIFEST": str(Path(__file__).resolve().parents[3] / "models" / "manifest.json"),
                "MAX_LIVE_SESSIONS": "2",
                "MAX_OFFLINE_JOBS": "1",
                "LOGIN_RATE_LIMIT_PER_MINUTE": "50",
            }
        )
        clear_settings_cache()
        from objectlens.persistence.db import reset_engines

        reset_engines()
        from alembic import command
        from alembic.config import Config

        api_root = Path(__file__).resolve().parents[1]
        alembic_cfg = Config(str(api_root / "alembic.ini"))
        alembic_cfg.set_main_option("script_location", str(api_root / "alembic"))
        command.upgrade(alembic_cfg, "head")
        yield env
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        clear_settings_cache()
        reset_engines()
    finally:
        postgres.stop()
        redis.stop()
        shutil.rmtree(base_tmp, ignore_errors=True)


@pytest.fixture(scope="session")
def integration_settings(integration_env: IntegrationEnvironment) -> Any:
    from objectlens.core.config import get_settings

    clear_settings_cache()
    settings = get_settings()
    settings.ensure_directories()
    return settings


@pytest.fixture()
def app(integration_settings: Any) -> Any:
    clear_settings_cache()
    from objectlens.main import create_app

    return create_app(integration_settings)


@pytest.fixture()
def client(app: Any) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@dataclass(frozen=True)
class Actor:
    cookie: str
    csrf: str
    user_id: str
    email: str

    def headers(self, *, csrf: bool = False, json_content: bool = True) -> dict[str, str]:
        headers = {"Cookie": self.cookie}
        if csrf:
            headers["X-CSRF-Token"] = self.csrf
        if json_content:
            headers["Content-Type"] = "application/json"
        return headers


@pytest.fixture()
def user_factory(integration_settings: Any, client: Any) -> Any:
    import uuid

    from sqlalchemy import select

    from objectlens.core.security import hash_password
    from objectlens.persistence.db import sync_session
    from objectlens.persistence.models import User

    counter = [0]

    def create_and_login(email: str | None = None, password: str = "test-password-123") -> Actor:
        counter[0] += 1
        final_email = (email or f"user{counter[0]}@objectlens.test").lower()
        with sync_session(integration_settings) as db:
            existing = db.execute(select(User).where(User.email == final_email)).scalar_one_or_none()
            if existing is None:
                user = User(
                    id=uuid.uuid4(),
                    email=final_email,
                    password_hash=hash_password(password),
                    active=True,
                    display_name="Test User",
                )
                db.add(user)
                db.flush()
                user_id = str(user.id)
            else:
                existing.password_hash = hash_password(password)
                user_id = str(existing.id)
        client.cookies.clear()
        response = client.post(
            "/api/v1/auth/login",
            json={"email": final_email, "password": password},
            headers={"Origin": "http://localhost:13010"},
        )
        assert response.status_code == 200, response.text
        session_token = client.cookies.get("ol_session")
        csrf = client.cookies.get("ol_csrf")
        assert session_token and csrf
        client.cookies.clear()
        return Actor(
            cookie=f"ol_session={session_token}; ol_csrf={csrf}", csrf=csrf, user_id=user_id, email=final_email
        )

    return create_and_login
