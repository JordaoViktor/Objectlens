from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import pytest
from starlette.websockets import WebSocketDisconnect

pytestmark = [pytest.mark.security, pytest.mark.integration]

FIXTURE_VIDEO = Path(__file__).resolve().parents[4] / "datasets" / "fixtures" / "synthetic-demo.mp4"


def test_unauthenticated_endpoints_and_admin_surfaces(client) -> None:
    client.cookies.clear()
    protected = [
        ("get", "/api/v1/auth/me"),
        ("get", "/api/v1/capabilities"),
        ("get", "/api/v1/models"),
        ("get", "/api/v1/sessions"),
        ("post", "/api/v1/sessions"),
        ("get", "/api/v1/videos"),
        ("post", "/api/v1/videos"),
        ("get", "/api/v1/jobs"),
        ("get", "/api/v1/benchmarks"),
        ("post", "/api/v1/benchmarks"),
        ("get", f"/api/v1/sessions/{uuid.uuid4()}"),
        ("post", f"/api/v1/sessions/{uuid.uuid4()}/rtc/offer"),
        ("get", f"/api/v1/jobs/{uuid.uuid4()}"),
        ("get", f"/api/v1/artifacts/{uuid.uuid4()}/download"),
    ]
    for method, path in protected:
        response = getattr(client, method)(path)
        assert response.status_code == 401, f"{method} {path} -> {response.status_code}"
        assert response.json()["error"]["code"] == "unauthorized"


def test_auth_cookie_attributes_csrf_and_session_revocation(client, user_factory) -> None:
    actor = user_factory("cookies@objectlens.test")
    # Perform a raw login to inspect Set-Cookie flags.
    client.cookies.clear()
    response = client.post(
        "/api/v1/auth/login",
        json={"email": actor.email, "password": "test-password-123"},
    )
    assert response.status_code == 200
    set_cookie_headers = response.headers.get_list("set-cookie")
    session_cookie = next(h for h in set_cookie_headers if h.startswith("ol_session="))
    csrf_cookie = next(h for h in set_cookie_headers if h.startswith("ol_csrf="))
    assert "HttpOnly" in session_cookie
    assert "SameSite=lax" in session_cookie.replace("samesite", "SameSite")
    assert "HttpOnly" not in csrf_cookie
    # Never expose reusable bearer tokens in URLs (no token field in JSON except csrf helper)
    body = response.json()
    assert set(body) == {"user", "csrf_token", "expires_at"}
    # Mutations require CSRF header matching the cookie + server-side hash.
    client.cookies.clear()
    response = client.post(
        "/api/v1/sessions",
        json={"source_type": "demo", "model_id": "demo-synthetic"},
        headers=actor.headers(csrf=False),
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"
    # Revoke and confirm both REST and WS reject the old session token.
    response = client.post("/api/v1/auth/logout", headers=actor.headers(csrf=True))
    assert response.status_code == 200
    response = client.get("/api/v1/auth/me", headers=actor.headers())
    assert response.status_code == 401
    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect(f"/api/v1/sessions/{uuid.uuid4()}/stream", headers={"Cookie": actor.cookie}),
    ):
        pass
    assert exc_info.value.code == 4401


def test_websocket_origin_and_csrf_protected_signaling(client, user_factory) -> None:
    alice = user_factory("ws-origin-alice@objectlens.test")
    bob = user_factory("ws-origin-bob@objectlens.test")
    response = client.post(
        "/api/v1/sessions",
        json={
            "name": "origin",
            "source_type": "demo",
            "transport": "webrtc",
            "mode": "detect",
            "model_id": "demo-synthetic",
        },
        headers=alice.headers(csrf=True),
    )
    sid = response.json()["id"]
    assert client.post(f"/api/v1/sessions/{sid}/start", headers=alice.headers(csrf=True)).status_code == 200
    # Bad Origin is rejected before accept.
    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect(
            f"/api/v1/sessions/{sid}/stream",
            headers={"Cookie": alice.cookie, "Origin": "http://evil.example"},
        ),
    ):
        pass
    assert exc_info.value.code == 4403
    # Missing cookie is rejected.
    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect(f"/api/v1/sessions/{sid}/stream", headers={"Origin": "http://localhost:13010"}),
    ):
        pass
    assert exc_info.value.code == 4401
    # RTC offer requires CSRF and ownership.
    response = client.post(
        f"/api/v1/sessions/{sid}/rtc/offer",
        json={"sdp": "v=0\r\ninvalid", "type": "offer"},
        headers={**alice.headers(csrf=False)},
    )
    assert response.status_code == 403
    response = client.post(
        f"/api/v1/sessions/{sid}/rtc/offer",
        json={"sdp": "v=0\r\ninvalid", "type": "offer"},
        headers=bob.headers(csrf=True),
    )
    assert response.status_code == 404
    # Malformed SDP on own session is rejected safely without leaking internals.
    response = client.post(
        f"/api/v1/sessions/{sid}/rtc/offer",
        json={"sdp": "v=0\r\nnot-a-valid-sdp", "type": "offer"},
        headers=alice.headers(csrf=True),
    )
    assert response.status_code in {422, 503}
    body = response.json()
    assert "error" in body
    assert "Traceback" not in response.text
    client.post(f"/api/v1/sessions/{sid}/stop", headers=alice.headers(csrf=True))


def test_cross_user_resources_video_job_artifact_benchmark(client, user_factory, integration_settings) -> None:
    from objectlens.workers import tasks

    alice = user_factory("sec-alice@objectlens.test")
    bob = user_factory("sec-bob@objectlens.test")
    # Alice uploads and completes an offline job.
    with FIXTURE_VIDEO.open("rb") as handle:
        response = client.post(
            "/api/v1/videos",
            headers={"Cookie": alice.cookie, "X-CSRF-Token": alice.csrf},
            files={"file": ("clip.mp4", handle, "video/mp4")},
        )
    assert response.status_code == 201
    video = response.json()
    response = client.post(
        f"/api/v1/videos/{video['id']}/jobs",
        json={
            "model_id": "demo-synthetic",
            "runtime": "fake",
            "mode": "detect",
            "config": {
                "confidence": 0.3,
                "iou": 0.5,
                "max_detections": 50,
                "input_size": 640,
                "mode": "detect",
                "mirror": False,
                "orientation": 0,
                "target_fps": 8,
            },
        },
        headers=alice.headers(csrf=True),
    )
    assert response.status_code == 201, response.text
    job = response.json()
    assert tasks.analyze_job.apply(args=[job["id"]]).get() == "succeeded"
    response = client.get(f"/api/v1/videos/{video['id']}/artifacts", headers=alice.headers())
    artifact = response.json()["items"][0]
    artifact_url = artifact["download_url"]
    # Bob cannot access or mutate any Alice resource.
    checks = [
        ("get", f"/api/v1/videos/{video['id']}", {}),
        ("post", f"/api/v1/videos/{video['id']}/jobs", {"json": {"model_id": "demo-synthetic"}}),
        ("get", f"/api/v1/videos/{video['id']}/artifacts", {}),
        ("delete", f"/api/v1/videos/{video['id']}", {}),
        ("get", f"/api/v1/jobs/{job['id']}", {}),
        ("post", f"/api/v1/jobs/{job['id']}/cancel", {}),
        ("get", artifact_url, {}),
    ]
    for method, path, kwargs in checks:
        response = getattr(client, method)(path, headers=bob.headers(csrf=True), **kwargs)
        assert response.status_code == 404, f"{method} {path} -> {response.status_code}"
    # Alice can still download the artifact.
    response = client.get(artifact_url, headers=alice.headers())
    assert response.status_code == 200
    assert "attachment" in response.headers.get("content-disposition", "")
    # Benchmark ownership: Bob cannot read Alice's benchmark run.
    response = client.post(
        "/api/v1/benchmarks",
        json={"model_id": "yolo11n", "runtimes": ["onnx"], "frames": 1, "warmup": 0},
        headers=alice.headers(csrf=True),
    )
    assert response.status_code == 201, response.text
    benchmark_id = response.json()["id"]
    response = client.get(f"/api/v1/benchmarks/{benchmark_id}", headers=bob.headers())
    assert response.status_code == 404
    response = client.get(f"/api/v1/benchmarks/{benchmark_id}", headers=alice.headers())
    assert response.status_code == 200


def test_upload_size_limit_and_body_limit_and_metrics_protection(app, user_factory) -> None:
    from fastapi.testclient import TestClient

    from objectlens.main import create_app

    actor = user_factory("limits@objectlens.test")
    settings = app.state.settings.model_copy(update={"max_upload_bytes": 2048, "metrics_allow_private": False})
    limited = create_app(settings)
    with TestClient(limited) as limited_client:
        # Upload of a valid but over-limit clip is rejected and leaves no stored file.
        with FIXTURE_VIDEO.open("rb") as handle:
            response = limited_client.post(
                "/api/v1/videos",
                headers={"Cookie": actor.cookie, "X-CSRF-Token": actor.csrf},
                files={"file": ("clip.mp4", handle, "video/mp4")},
            )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"
        # Oversized JSON request bodies are bounded while streaming.
        big = b'{"email":"' + b"a" * (1_200_000) + b'","password":"x"}'
        response = limited_client.post(
            "/api/v1/auth/login",
            content=big,
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 413
    # Non-local /metrics requires authentication when private-network access is disabled.
    non_local = TestClient(app, client=("203.0.113.50", 55555), raise_server_exceptions=False)
    with non_local:
        response = non_local.get("/metrics")
        assert response.status_code == 401
        response = non_local.get("/metrics", headers={"Cookie": actor.cookie})
        assert response.status_code == 200
        assert "objectlens_frames_received_total" in response.text
    # Health endpoints remain public.
    with TestClient(app) as local:
        assert local.get("/health/live").status_code == 200
        assert local.get("/health/ready").status_code == 200


def test_log_redaction_never_includes_secrets() -> None:
    from objectlens.core.logging import JsonFormatter

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request",
        args=(),
        exc_info=None,
    )
    record.extra_fields = {
        "password": "super-secret-password",
        "token": "secret-token-value",
        "authorization": "Bearer abc",
        "note": "safe",
    }
    line = JsonFormatter().format(record)
    parsed = json.loads(line)
    assert parsed["password"] == "[redacted]"
    assert parsed["token"] == "[redacted]"
    assert parsed["authorization"] == "[redacted]"
    assert parsed["note"] == "safe"
    assert "super-secret-password" not in line
    assert "secret-token-value" not in line
