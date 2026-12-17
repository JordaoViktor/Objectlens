"""Typed application configuration with fail-fast validation."""

from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def repo_root() -> Path:
    """Resolve the repository root from the package location or the working directory."""
    env_root = os.environ.get("OBJECTLENS_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for candidate in (here.parents[5], Path.cwd()):
        if (candidate / "IMPLEMENTATION.md").exists() or (candidate / "apps" / "api").exists():
            return candidate
    return Path.cwd().resolve()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=(repo_root() / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "test", "production"] = "development"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    web_port: int = Field(default=3000, ge=1, le=65535)

    database_url: str = "postgresql+psycopg://objectlens:objectlens@127.0.0.1:5432/objectlens"
    redis_url: str = "redis://127.0.0.1:6379/0"

    session_secret: str = ""
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cookie_secure: bool = False
    session_ttl_hours: int = Field(default=12, ge=1, le=168)

    model_manifest: str = "models/manifest.json"
    model_dir: str = ".local/models"
    media_dir: str = ".local/media"
    artifact_dir: str = ".local/artifacts"

    inference_runtime: Literal["auto", "pytorch", "onnx", "onnx-coreml", "fake"] = "auto"
    inference_device: Literal["auto", "mps", "cpu", "cuda"] = "auto"

    demo_mode: bool = False
    max_live_sessions: int = Field(default=2, ge=1, le=32)
    frame_queue_size: int = Field(default=1, ge=1, le=8)
    max_frame_bytes: int = Field(default=1_048_576, ge=1024, le=10_485_760)
    max_frame_width: int = Field(default=1920, ge=160, le=3840)
    max_frame_height: int = Field(default=1080, ge=120, le=2160)
    inference_size: int = Field(default=640, ge=128, le=1920)
    target_submit_fps: float = Field(default=8.0, gt=0, le=60)
    default_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    live_idle_timeout_seconds: float = Field(default=30.0, ge=3.0, le=3600.0)
    inference_timeout_seconds: float = Field(default=15.0, ge=0.5, le=120.0)

    max_upload_bytes: int = Field(default=104_857_600, ge=1024)
    max_video_duration_seconds: float = Field(default=300.0, gt=0)
    max_video_width: int = Field(default=1920, ge=160)
    max_video_height: int = Field(default=1080, ge=120)
    max_video_frames: int = Field(default=18000, ge=1)
    max_offline_jobs: int = Field(default=1, ge=1, le=16)
    max_job_processing_seconds: float = Field(default=900.0, gt=0)
    max_job_attempts: int = Field(default=3, ge=1, le=10)
    job_lease_seconds: float = Field(default=120.0, ge=10, le=3600)

    event_retention_days: int = Field(default=7, ge=1, le=3650)
    media_retention_hours: int = Field(default=24, ge=1, le=8760)

    login_rate_limit_per_minute: int = Field(default=10, ge=1, le=1000)
    max_sessions_per_user: int = Field(default=100, ge=1)

    otel_enabled: bool = False
    otel_exporter_endpoint: str = "http://127.0.0.1:4318"
    metrics_allow_private: bool = False

    @field_validator("allowed_origins")
    @classmethod
    def _validate_origins(cls, value: str) -> str:
        origins = [o.strip() for o in value.split(",") if o.strip()]
        for origin in origins:
            if not origin.startswith(("http://", "https://")):
                raise ValueError(f"allowed origin must include scheme: {origin!r}")
        return ",".join(origins)

    @field_validator("session_secret")
    @classmethod
    def _validate_secret(cls, value: str) -> str:
        if value in {"", "GENERATE_LOCALLY", "CHANGE_ME"}:
            return ""
        if len(value) < 24:
            raise ValueError("SESSION_SECRET must be at least 24 characters")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Settings:
        if self.app_env == "production" and not self.session_secret:
            raise ValueError("SESSION_SECRET is required in production")
        if self.max_frame_width * self.max_frame_height > 8_500_000:
            raise ValueError("MAX_FRAME_WIDTH * MAX_FRAME_HEIGHT exceeds decode limit")
        if self.artifact_dir and not self.media_dir:
            raise ValueError("ARTIFACT_DIR requires MEDIA_DIR")
        return self

    @property
    def origins(self) -> list[str]:
        return [o for o in self.allowed_origins.split(",") if o]

    @property
    def root(self) -> Path:
        return repo_root()

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    @property
    def model_manifest_path(self) -> Path:
        return self.resolve_path(self.model_manifest)

    @property
    def model_dir_path(self) -> Path:
        return self.resolve_path(self.model_dir)

    @property
    def media_dir_path(self) -> Path:
        return self.resolve_path(self.media_dir)

    @property
    def artifact_dir_path(self) -> Path:
        return self.resolve_path(self.artifact_dir)

    def ensure_directories(self) -> None:
        self.model_dir_path.mkdir(parents=True, exist_ok=True)
        self.media_dir_path.mkdir(parents=True, exist_ok=True)
        self.artifact_dir_path.mkdir(parents=True, exist_ok=True)

    def effective_session_secret(self) -> str:
        """Return the configured secret or an ephemeral secret for local demo/test runs."""
        if self.session_secret:
            return self.session_secret
        if self.app_env == "production":
            raise RuntimeError("SESSION_SECRET is required in production")
        return _EPHEMERAL_SECRET


_EPHEMERAL_SECRET = secrets.token_urlsafe(48)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
