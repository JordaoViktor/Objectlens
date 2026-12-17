from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import inspect, select

from objectlens.core.config import clear_settings_cache
from objectlens.media.storage import PrivateStorage
from objectlens.persistence.db import reset_engines, sync_session
from objectlens.persistence.models import (
    AnalysisJob,
    Artifact,
    AuthSession,
    DetectionEvent,
    MetricBucket,
    Outbox,
    User,
    Video,
    VisionSession,
)
from objectlens.services.retention import cleanup_retention

pytestmark = pytest.mark.integration

FIXTURE_VIDEO = Path(__file__).resolve().parents[4] / "datasets" / "fixtures" / "synthetic-demo.mp4"


def test_retention_cleanup_removes_media_artifacts_events_and_stale_sessions(
    integration_settings, tmp_path
) -> None:
    from objectlens.core.security import hash_password

    now = datetime.now(UTC)
    # Build a user, uploaded video and successful job with artifacts via worker.
    sync_settings = integration_settings
    # Use a small app client would require app; use direct worker pipeline via API-like helper is heavy.
    # Reuse the storage + DB service functions directly.
    media_store = PrivateStorage(sync_settings.media_dir_path, subdir="videos")
    artifact_store = PrivateStorage(sync_settings.artifact_dir_path, subdir="artifacts")
    with sync_session(sync_settings) as db:
        user = User(
            id=uuid.uuid4(),
            email=f"retention-{uuid.uuid4().hex[:8]}@objectlens.test",
            password_hash=hash_password("test-password-123"),
            active=True,
        )
        db.add(user)
        db.flush()
        video_key = media_store.new_key("video", ".mp4")
        # Copy fixture bytes into private storage.
        media_store.write_bytes(video_key, FIXTURE_VIDEO.read_bytes())
        video = Video(
            owner_id=user.id,
            storage_key=video_key,
            content_type="video/mp4",
            size_bytes=FIXTURE_VIDEO.stat().st_size,
            checksum_sha256="0" * 64,
            status="READY",
            duration_seconds=3.0,
            width=640,
            height=360,
            fps=8.0,
            retention_deadline=now - timedelta(hours=1),
        )
        db.add(video)
        db.flush()
        session = VisionSession(
            owner_id=user.id,
            name="expired video session",
            source_type="video",
            transport="ws",
            mode="detect",
            status="STOPPED",
            model_id="demo-synthetic",
            runtime="fake",
            device="cpu",
        )
        db.add(session)
        db.flush()
        job = AnalysisJob(
            owner_id=user.id,
            video_id=video.id,
            session_id=session.id,
            status="SUCCEEDED",
            config_snapshot={},
            progress=100.0,
        )
        db.add(job)
        db.flush()
        artifact_key = artifact_store.new_key("report", ".json")
        artifact_store.write_bytes(artifact_key, b'{"ok": true}')
        artifact = Artifact(
            owner_id=user.id,
            job_id=job.id,
            video_id=video.id,
            storage_key=artifact_key,
            kind="report_json",
            format="json",
            checksum_sha256="0" * 64,
            size_bytes=12,
            expires_at=now + timedelta(hours=2),
        )
        db.add(artifact)
        # Separate artifact whose own deadline expired while its video is still valid.
        valid_video = Video(
            owner_id=user.id,
            storage_key=media_store.new_key("video", ".mp4"),
            content_type="video/mp4",
            size_bytes=10,
            checksum_sha256="0" * 64,
            status="READY",
            duration_seconds=1.0,
            width=160,
            height=120,
            fps=8.0,
            retention_deadline=now + timedelta(hours=24),
        )
        media_store.write_bytes(valid_video.storage_key, b"0123456789")
        db.add(valid_video)
        db.flush()
        expired_artifact_key = artifact_store.new_key("report", ".csv")
        artifact_store.write_bytes(expired_artifact_key, b"a,b\n1,2\n")
        db.add(
            Artifact(
                owner_id=user.id,
                video_id=valid_video.id,
                storage_key=expired_artifact_key,
                kind="report_csv",
                format="csv",
                checksum_sha256="0" * 64,
                size_bytes=8,
                expires_at=now - timedelta(hours=1),
            )
        )
        # Old events and metric buckets
        db.add(
            DetectionEvent(
                owner_id=user.id,
                session_id=session.id,
                epoch=1,
                track_id="1",
                event_key=f"old-{uuid.uuid4()}",
                sequence=1,
                event_type="zone_enter",
                class_id=0,
                label="person",
                confidence=0.9,
                timestamp_ms=100,
                created_at=now - timedelta(days=30),
            )
        )
        db.add(
            MetricBucket(
                session_id=session.id,
                bucket_start=now - timedelta(days=30),
                class_id=-1,
                frames_processed=5,
            )
        )
        # Stale active live session (crash leftover)
        stale_session = VisionSession(
            owner_id=user.id,
            name="stale live",
            source_type="live",
            transport="ws",
            mode="detect",
            status="ACTIVE",
            model_id="demo-synthetic",
            runtime="fake",
            device="cpu",
            started_at=now - timedelta(hours=1),
        )
        db.add(stale_session)
        # Expired auth session and old sent outbox row
        db.add(
            AuthSession(
                token_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                csrf_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                user_id=user.id,
                expires_at=now - timedelta(hours=1),
            )
        )
        db.add(
            Outbox(
                event_id=uuid.uuid4(),
                kind="offline_job",
                payload={},
                sent_at=now - timedelta(days=5),
                available_at=now - timedelta(days=5),
            )
        )
        db.flush()
        cleanup_snapshot = {
            "user_id": user.id,
            "video_id": video.id,
            "artifact_id": artifact.id,
            "video_key": video_key,
            "artifact_key": artifact_key,
            "expired_artifact_key": expired_artifact_key,
            "stale_session_id": stale_session.id,
            "valid_video_id": valid_video.id,
            "session_id": session.id,
            "job_id": job.id,
        }
    assert media_store.exists(cleanup_snapshot["video_key"])
    assert artifact_store.exists(cleanup_snapshot["artifact_key"])
    counts = cleanup_retention(sync_settings)
    assert counts["videos_removed"] >= 1
    assert counts["artifacts_removed"] >= 2
    assert counts["events_removed"] >= 1
    assert counts["metric_buckets_removed"] >= 1
    assert counts["sessions_expired"] >= 1
    assert counts["auth_sessions_removed"] >= 1
    assert counts["outbox_removed"] >= 1
    # Expired video and its dependent files/rows are gone.
    assert not media_store.exists(cleanup_snapshot["video_key"])
    assert not artifact_store.exists(cleanup_snapshot["artifact_key"])
    # Expired standalone artifact file is gone; video remains.
    assert not artifact_store.exists(cleanup_snapshot["expired_artifact_key"])
    with sync_session(sync_settings) as db:
        assert db.get(Video, cleanup_snapshot["video_id"]) is None
        assert db.get(AnalysisJob, cleanup_snapshot["job_id"]) is None
        assert db.get(VisionSession, cleanup_snapshot["session_id"]) is None
        assert db.get(VisionSession, cleanup_snapshot["stale_session_id"]).status == "EXPIRED"
        assert db.get(Video, cleanup_snapshot["valid_video_id"]) is not None
        remaining_events = (
            db.execute(select(DetectionEvent).where(DetectionEvent.session_id == cleanup_snapshot["session_id"]))
            .scalars()
            .all()
        )
        assert remaining_events == []
        # Re-running cleanup is safe and idempotent (no errors, counts may be zero).
        second = cleanup_retention(sync_settings)
        assert isinstance(second, dict)


def test_empty_database_migration_upgrade_downgrade_upgrade(integration_env) -> None:
    import psycopg
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    base_url = make_url(integration_env.database_url)
    maintenance_url = base_url.set(database="postgres")
    db_name = f"objectlens_mig_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(
        host=maintenance_url.host,
        port=maintenance_url.port or 5432,
        user=maintenance_url.username,
        password=maintenance_url.password,
        dbname="postgres",
        autocommit=True,
    ) as conn:
        conn.execute(f'CREATE DATABASE "{db_name}"')
    alt_url = base_url.set(database=db_name)
    original = os.environ.get("DATABASE_URL")
    api_root = Path(__file__).resolve().parents[2]
    try:
        os.environ["DATABASE_URL"] = alt_url.render_as_string(hide_password=False)
        clear_settings_cache()
        reset_engines()
        cfg = Config(str(api_root / "alembic.ini"))
        cfg.set_main_option("script_location", str(api_root / "alembic"))
        command.upgrade(cfg, "head")
        engine = create_engine(alt_url.render_as_string(hide_password=False))
        tables = set(inspect(engine).get_table_names())
        expected = {
            "users",
            "auth_sessions",
            "vision_sessions",
            "session_config_revisions",
            "zones",
            "detection_events",
            "metric_buckets",
            "videos",
            "analysis_jobs",
            "outbox",
            "artifacts",
            "benchmark_runs",
            "alembic_version",
        }
        assert expected.issubset(tables)
        command.downgrade(cfg, "base")
        tables_after_down = set(inspect(engine).get_table_names())
        assert "vision_sessions" not in tables_after_down
        assert "users" not in tables_after_down
        # Upgrade again from empty schema (rollback notes verified).
        command.upgrade(cfg, "head")
        tables_again = set(inspect(engine).get_table_names())
        assert expected.issubset(tables_again)
        # Verify constraints exist (status enum checks) via inspector.
        checks = inspect(engine).get_check_constraints("vision_sessions")
        assert any("status" in check["name"] for check in checks)
        engine.dispose()
    finally:
        if original is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = original
        clear_settings_cache()
        reset_engines()
        with psycopg.connect(
            host=maintenance_url.host,
            port=maintenance_url.port or 5432,
            user=maintenance_url.username,
            password=maintenance_url.password,
            dbname="postgres",
            autocommit=True,
        ) as conn:
            conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (db_name,),
            )
            conn.execute(f'DROP DATABASE IF EXISTS "{db_name}"')
