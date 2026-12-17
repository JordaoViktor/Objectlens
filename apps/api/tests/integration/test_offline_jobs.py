from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

pytestmark = pytest.mark.integration

FIXTURE_VIDEO = Path(__file__).resolve().parents[4] / "datasets" / "fixtures" / "synthetic-demo.mp4"


def multipart_headers(actor) -> dict[str, str]:
    return {"Cookie": actor.cookie, "X-CSRF-Token": actor.csrf}


def upload_fixture(client, actor) -> dict:
    with FIXTURE_VIDEO.open("rb") as handle:
        response = client.post(
            "/api/v1/videos",
            headers=multipart_headers(actor),
            files={"file": ("synthetic-demo.mp4", handle, "video/mp4")},
        )
    assert response.status_code == 201, response.text
    return response.json()


def job_payload(**overrides) -> dict:
    payload = {
        "model_id": "demo-synthetic",
        "runtime": "fake",
        "device": "cpu",
        "mode": "detect",
        "config": {
            "confidence": 0.3,
            "iou": 0.5,
            "classes": None,
            "max_detections": 100,
            "input_size": 640,
            "mode": "detect",
            "mirror": False,
            "orientation": 0,
            "target_fps": 8,
        },
        "zones": [
            {
                "kind": "zone",
                "name": "Center zone",
                "points": [[0.35, 0.2], [0.65, 0.2], [0.65, 0.8], [0.35, 0.8]],
            },
            {
                "kind": "tripwire",
                "name": "Vertical tripwire",
                "points": [[0.5, 0.1], [0.5, 0.9]],
                "direction": "both",
            },
        ],
        "annotated_export": False,
    }
    payload.update(overrides)
    return payload


def test_upload_validation_rejections(client, user_factory, integration_settings) -> None:
    actor = user_factory("uploader@objectlens.test")
    # Wrong extension
    response = client.post(
        "/api/v1/videos",
        headers=multipart_headers(actor),
        files={"file": ("evil.txt", b"not a video", "text/plain")},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media"
    # Path traversal filename never becomes a filesystem path but media must validate via ffprobe.
    response = client.post(
        "/api/v1/videos",
        headers=multipart_headers(actor),
        files={"file": ("../../evil.mp4", b"not a real mp4", "video/mp4")},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media"
    # Valid upload with a weird original filename still uses an opaque storage key.
    response = client.post(
        "/api/v1/videos",
        headers=multipart_headers(actor),
        files={"file": ("../../my private clip.mp4", FIXTURE_VIDEO.read_bytes(), "video/mp4")},
    )
    assert response.status_code == 201, response.text
    video = response.json()
    assert video["width"] == 640 and video["height"] == 360
    assert video["duration_seconds"] == pytest.approx(3.0, abs=0.2)
    assert len(video["checksum_sha256"]) == 64
    media_files = list((integration_settings.media_dir_path / "videos").rglob("*"))
    assert all("evil" not in path.name and "private clip" not in path.name for path in media_files)
    # Delete works and removes the stored file.
    stored_key_files = [p for p in (integration_settings.media_dir_path / "videos").iterdir() if p.is_file()]
    response = client.delete(f"/api/v1/videos/{video['id']}", headers=actor.headers(csrf=True))
    assert response.status_code == 200
    assert response.json()["deleted"] is True
    assert all(not p.exists() for p in stored_key_files)
    response = client.get(f"/api/v1/videos/{video['id']}", headers=actor.headers())
    assert response.status_code == 404


def test_offline_job_end_to_end_artifacts_idempotency_annotated_delete(
    client, user_factory, integration_settings
) -> None:
    from objectlens.services.events import events_to_csv  # noqa: F401
    from objectlens.workers import tasks
    from objectlens.workers.outbox import dispatch_outbox_once

    actor = user_factory("offline@objectlens.test")
    video = upload_fixture(client, actor)
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs", json=job_payload(), headers=actor.headers(csrf=True)
    )
    assert response.status_code == 201, response.text
    job = response.json()
    job_id = job["id"]
    session_id = job["session_id"]
    assert job["status"] == "QUEUED" and job["progress"] == 0

    # Outbox row exists in the same transaction and dispatch publishes to the offline queue.
    published: list[tuple[str, list[str], str]] = []

    def fake_publish(task_name: str, args: list[str], queue: str) -> str:
        published.append((task_name, args, queue))
        return str(uuid.uuid4())

    dispatched = dispatch_outbox_once(integration_settings, publisher=fake_publish)
    assert dispatched["dispatched"] >= 1
    assert any(
        task == "objectlens.tasks.analyze_job" and args == [job_id] and queue == "offline"
        for task, args, queue in published
    )
    # Running the same outbox dispatch again does not re-publish the already-sent row.
    published.clear()
    dispatch_outbox_once(integration_settings, publisher=fake_publish)
    assert all(job_id not in args for _, args, _ in published)

    # Execute worker task in-process (the same code Celery runs).
    result = tasks.analyze_job.apply(args=[job_id])
    assert result.get() == "succeeded", result.result

    response = client.get(f"/api/v1/jobs/{job_id}", headers=actor.headers())
    assert response.status_code == 200
    done = response.json()
    assert done["status"] == "SUCCEEDED" and done["progress"] == 100.0
    assert done["finished_at"] is not None
    assert done["cancel_requested"] is False

    # Artifacts: JSON + CSV reports; no annotated video unless explicitly opted in.
    response = client.get(f"/api/v1/videos/{video['id']}/artifacts", headers=actor.headers())
    assert response.status_code == 200
    artifacts = {item["kind"]: item for item in response.json()["items"]}
    assert set(artifacts) == {"report_json", "report_csv"}
    response = client.get(artifacts["report_json"]["download_url"], headers=actor.headers())
    assert response.status_code == 200
    report = response.json()
    assert report["model"]["id"] == "demo-synthetic"
    assert report["sampling"]["frames_processed"] >= 15
    assert report["sampling"]["duration_seconds"] == pytest.approx(3.0, abs=0.2)
    assert report["sampling"]["target_fps"] == 8
    assert report["sampling"]["effective_processed_fps"] > 0
    assert report["statistics"]["detections_by_label"].get("person", 0) > 0
    assert report["statistics"]["events_by_type"].get("line_cross", 0) >= 1
    assert report["statistics"]["events_by_type"].get("zone_enter", 0) >= 1
    assert len(report["events"]) == report["statistics"]["events_total"]
    # Source PTS preserved in event timestamps (ms) and monotonic.
    timestamps = [event["timestamp_ms"] for event in report["events"]]
    assert timestamps == sorted(timestamps)
    assert all(0 <= ts <= 3500 for ts in timestamps)
    response = client.get(artifacts["report_csv"]["download_url"], headers=actor.headers())
    assert response.status_code == 200
    assert "event_key,event_type,track_id" in response.text
    # Artifacts have restrictive private storage and expire with the video retention deadline.
    artifact_files = list((integration_settings.artifact_dir_path / "artifacts").rglob("*.json"))
    assert artifact_files
    assert all((file.stat().st_mode & 0o777) == 0o600 for file in artifact_files)
    assert artifacts["report_json"]["expires_at"] == video["retention_deadline"]

    # Stored events match report and are visible through the session API.
    response = client.get(f"/api/v1/sessions/{session_id}/events?limit=200", headers=actor.headers())
    assert response.status_code == 200
    events_total = response.json()["total"]
    assert events_total == report["statistics"]["events_total"]
    response = client.get(f"/api/v1/sessions/{session_id}/analytics", headers=actor.headers())
    assert response.status_code == 200
    assert response.json()["totals"]["frames_processed"] == report["sampling"]["frames_processed"]

    # Duplicate delivery is idempotent: job already succeeded -> noop, no duplicate events.
    duplicate_result = tasks.analyze_job.apply(args=[job_id])
    assert duplicate_result.get() == "noop"
    response = client.get(f"/api/v1/sessions/{session_id}/events?limit=200", headers=actor.headers())
    assert response.json()["total"] == events_total

    # Opt-in annotated export creates an MP4 artifact only when explicitly requested.
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs",
        json=job_payload(annotated_export=True),
        headers=actor.headers(csrf=True),
    )
    assert response.status_code == 201, response.text
    annotated_job = response.json()
    result = tasks.analyze_job.apply(args=[annotated_job["id"]])
    assert result.get() == "succeeded", result.result
    response = client.get(f"/api/v1/videos/{video['id']}/artifacts", headers=actor.headers())
    kinds = {item["kind"] for item in response.json()["items"]}
    assert kinds == {"report_json", "report_csv", "annotated_video"}
    annotated = next(item for item in response.json()["items"] if item["kind"] == "annotated_video")
    assert annotated["size_bytes"] > 1000
    response = client.get(annotated["download_url"], headers=actor.headers())
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    assert len(response.content) == annotated["size_bytes"]
    # Deleting the video removes media, artifacts, jobs and offline session rows/files.
    artifact_paths = list((integration_settings.artifact_dir_path / "artifacts").rglob("*"))
    media_files = [p for p in (integration_settings.media_dir_path / "videos").iterdir() if p.is_file()]
    response = client.delete(f"/api/v1/videos/{video['id']}", headers=actor.headers(csrf=True))
    assert response.status_code == 200, response.text
    assert response.json()["removed_artifacts"] == 5  # two jobs x (json+csv) + annotated video
    assert response.json()["removed_jobs"] == 2
    assert all(not p.is_file() for p in artifact_paths)
    assert all(not p.exists() for p in media_files)
    response = client.get(f"/api/v1/videos/{video['id']}/artifacts", headers=actor.headers())
    assert response.status_code == 404
    response = client.get(annotated["download_url"], headers=actor.headers())
    assert response.status_code == 404


def test_job_capacity_cancel_queued_and_running_cleanup(
    client, user_factory, integration_settings, monkeypatch
) -> None:
    from objectlens.persistence.db import sync_session
    from objectlens.persistence.models import AnalysisJob, Artifact
    from objectlens.workers import tasks

    actor = user_factory("cancel@objectlens.test")
    video = upload_fixture(client, actor)
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs", json=job_payload(), headers=actor.headers(csrf=True)
    )
    assert response.status_code == 201
    first_job = response.json()
    # Capacity: max_offline_jobs=1, another queued/running job is rejected.
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs", json=job_payload(), headers=actor.headers(csrf=True)
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "capacity_exceeded"
    # Cancel a queued job -> terminal CANCELED; worker is a no-op if later delivered.
    response = client.post(f"/api/v1/jobs/{first_job['id']}/cancel", headers=actor.headers(csrf=True))
    assert response.status_code == 200 and response.json()["status"] == "CANCELED"
    response = client.post(f"/api/v1/jobs/{first_job['id']}/cancel", headers=actor.headers(csrf=True))
    assert response.status_code == 200 and response.json()["status"] == "CANCELED"
    result = tasks.analyze_job.apply(args=[first_job["id"]])
    assert result.get() == "noop"
    response = client.get(f"/api/v1/jobs/{first_job['id']}", headers=actor.headers())
    assert response.json()["status"] == "CANCELED"

    # Cancel during processing: simulate worker seeing cancellation between frames.
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs", json=job_payload(), headers=actor.headers(csrf=True)
    )
    assert response.status_code == 201
    running_job = response.json()
    original_iter = tasks.iter_video_frames

    def cancel_after_first(path, **kwargs):
        first = True
        for pts, frame in original_iter(path, **kwargs):
            if first and pts >= 0:
                first = False
                with sync_session(integration_settings) as db:
                    job_row = db.get(AnalysisJob, uuid.UUID(running_job["id"]))
                    assert job_row is not None
                    job_row.cancel_requested = True
            yield pts, frame

    monkeypatch.setattr(tasks, "iter_video_frames", cancel_after_first)
    result = tasks.analyze_job.apply(args=[running_job["id"]])
    assert result.get() == "canceled", result.result
    response = client.get(f"/api/v1/jobs/{running_job['id']}", headers=actor.headers())
    final = response.json()
    assert final["status"] == "CANCELED"
    # No accessible partial artifacts or events remain for the canceled job.
    response = client.get(f"/api/v1/videos/{video['id']}/artifacts", headers=actor.headers())
    assert all(item["job_id"] != running_job["id"] for item in response.json()["items"])
    response = client.get(f"/api/v1/sessions/{running_job['session_id']}/events", headers=actor.headers())
    assert response.json()["total"] == 0
    with sync_session(integration_settings) as db:
        assert (
            db.execute(select(Artifact).where(Artifact.job_id == uuid.UUID(running_job["id"]))).scalars().all()
            == []
        )
    monkeypatch.setattr(tasks, "iter_video_frames", original_iter)


def test_outbox_retry_backoff_and_stale_lease_recovery(client, user_factory, integration_settings) -> None:
    from objectlens.persistence.db import sync_session
    from objectlens.persistence.models import AnalysisJob, Outbox, Video, VisionSession
    from objectlens.services.jobs import recover_stale_jobs_sync
    from objectlens.workers.outbox import dispatch_outbox_once

    actor = user_factory("outbox@objectlens.test")
    video = upload_fixture(client, actor)
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs", json=job_payload(), headers=actor.headers(csrf=True)
    )
    job_id = uuid.UUID(response.json()["id"])

    # Publisher failure: row stays pending, attempts increments, backoff applied.
    def failing_publish(task_name: str, args: list[str], queue: str) -> str:
        raise ConnectionError("redis unavailable")

    first = dispatch_outbox_once(integration_settings, publisher=failing_publish)
    assert first["failed"] >= 1
    with sync_session(integration_settings) as db:
        row = db.execute(select(Outbox).where(Outbox.job_id == job_id)).scalar_one()
        assert row.sent_at is None and row.attempts >= 1
        assert row.available_at > datetime.now(UTC)
        assert "redis unavailable" in (row.last_error or "")
        # Not retried until backoff expires.
        row.available_at = datetime.now(UTC) + timedelta(minutes=5)
        db.flush()
    published: list[list[str]] = []

    def ok_publish(task_name: str, args: list[str], queue: str) -> str:
        published.append(args)
        return "task-id"

    _second = dispatch_outbox_once(integration_settings, publisher=ok_publish)
    assert all(args != [str(job_id)] for args in published)
    # Make row available now and retry succeeds.
    with sync_session(integration_settings) as db:
        row = db.execute(select(Outbox).where(Outbox.job_id == job_id)).scalar_one()
        row.available_at = datetime.now(UTC) - timedelta(seconds=1)
    _third = dispatch_outbox_once(integration_settings, publisher=ok_publish)
    assert [str(job_id)] in published
    with sync_session(integration_settings) as db:
        row = db.execute(select(Outbox).where(Outbox.job_id == job_id)).scalar_one()
        assert row.sent_at is not None
    # Cancel the queued job so later capacity is free.
    client.post(f"/api/v1/jobs/{job_id}/cancel", headers=actor.headers(csrf=True))

    # Stale running lease recovery: requeues up to max attempts, then fails.
    with sync_session(integration_settings) as db:
        job = db.get(AnalysisJob, job_id)
        assert job is not None
        job.status = "RUNNING"
        job.attempt = 1
        job.lease_owner = "dead-worker"
        job.lease_expires_at = datetime.now(UTC) - timedelta(minutes=2)
    with sync_session(integration_settings) as db:
        counts = recover_stale_jobs_sync(db, max_attempts=3)
        assert counts["requeued"] >= 1
        job = db.get(AnalysisJob, job_id)
        assert job is not None and job.status == "QUEUED" and job.attempt == 2
        outbox_rows = (
            db.execute(select(Outbox).where(Outbox.job_id == job_id, Outbox.sent_at.is_(None))).scalars().all()
        )
        assert outbox_rows, "stale recovery should enqueue a new outbox row"
    with sync_session(integration_settings) as db:
        job = db.get(AnalysisJob, job_id)
        assert job is not None
        job.status = "RUNNING"
        job.attempt = 3
        job.lease_owner = "dead-worker-2"
        job.lease_expires_at = datetime.now(UTC) - timedelta(minutes=2)
    with sync_session(integration_settings) as db:
        counts = recover_stale_jobs_sync(db, max_attempts=3)
        assert counts["failed"] >= 1
        job = db.get(AnalysisJob, job_id)
        assert job is not None and job.status == "FAILED" and job.error_code == "lease_expired"
    del Video, VisionSession
