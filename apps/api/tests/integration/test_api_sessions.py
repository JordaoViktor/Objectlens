from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_auth_flow_revocation_and_csrf(client, user_factory) -> None:
    actor = user_factory()
    # me works with cookie
    r = client.get("/api/v1/auth/me", headers=actor.headers())
    assert r.status_code == 200 and r.json()["email"] == actor.email
    # Unauthenticated
    client.cookies.clear()
    assert client.get("/api/v1/auth/me").status_code == 401
    # Mutations without CSRF header are rejected.
    payload = {
        "name": "x",
        "source_type": "demo",
        "transport": "ws",
        "mode": "detect",
        "model_id": "demo-synthetic",
    }
    r = client.post("/api/v1/sessions", json=payload, headers=actor.headers(csrf=False))
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden"
    r = client.post(
        "/api/v1/sessions", json=payload, headers={**actor.headers(csrf=True), "X-CSRF-Token": "wrong"}
    )
    assert r.status_code == 403
    # Logout requires CSRF and revokes session.
    r = client.post("/api/v1/auth/logout", headers=actor.headers(csrf=False))
    assert r.status_code == 403
    r = client.post("/api/v1/auth/logout", headers=actor.headers(csrf=True))
    assert r.status_code == 200
    # Old cookie no longer authenticates.
    r = client.get("/api/v1/auth/me", headers=actor.headers())
    assert r.status_code == 401


def test_login_invalid_credentials_and_rate_limit(app) -> None:
    from fastapi.testclient import TestClient

    settings = app.state.settings.model_copy(update={"login_rate_limit_per_minute": 2})
    from objectlens.main import create_app

    limited_app = create_app(settings)
    with TestClient(limited_app) as limited_client:
        for _ in range(2):
            r = limited_client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@objectlens.test", "password": "wrong-password"},
            )
            assert r.status_code == 401
            assert r.json()["error"]["code"] == "unauthorized"
        r = limited_client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@objectlens.test", "password": "wrong-password"},
        )
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "rate_limited"


def test_capabilities_and_models(client, user_factory) -> None:
    actor = user_factory()
    r = client.get("/api/v1/capabilities", headers=actor.headers())
    assert r.status_code == 200
    caps = r.json()
    assert caps["runtime"]["demo_mode"] is True
    ids = {m["id"] for m in caps["models"]}
    assert "demo-synthetic" in ids and "yolo11n" in ids
    assert caps["limits"]["max_live_sessions"] == 2
    assert caps["landmarks"]["mediapipe_installed"] in (True, False)
    r = client.get("/api/v1/models", headers=actor.headers())
    assert r.status_code == 200
    assert r.json()["license_profile"] == "AGPL-3.0-or-later"


def test_session_crud_lifecycle_config_revisions_and_deletion(client, user_factory) -> None:
    actor = user_factory()
    create_payload = {
        "name": "Lifecycle test",
        "source_type": "demo",
        "transport": "ws",
        "mode": "detect",
        "model_id": "demo-synthetic",
        "runtime": "fake",
        "config": {
            "confidence": 0.4,
            "iou": 0.5,
            "classes": [0],
            "max_detections": 50,
            "input_size": 640,
            "mode": "detect",
            "mirror": False,
            "orientation": 0,
            "target_fps": 8,
        },
    }
    r = client.post("/api/v1/sessions", json=create_payload, headers=actor.headers(csrf=True))
    assert r.status_code == 201, r.text
    session = r.json()
    sid = session["id"]
    assert session["status"] == "CREATED"
    assert session["config_revision"] == 1
    assert session["config"]["confidence"] == 0.4 and session["config"]["classes"] == [0]

    # List includes it and pagination total is at least 1
    r = client.get("/api/v1/sessions?limit=50", headers=actor.headers())
    assert r.status_code == 200
    assert any(item["id"] == sid for item in r.json()["items"])

    # Patch config revision with optimistic concurrency
    new_config = {
        "confidence": 0.6,
        "iou": 0.45,
        "classes": None,
        "max_detections": 100,
        "input_size": 640,
        "mode": "detect",
        "mirror": True,
        "orientation": 0,
        "target_fps": 8,
    }
    r = client.patch(
        f"/api/v1/sessions/{sid}/config",
        json={"expected_revision": 1, "config": new_config},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 200, r.text
    assert r.json()["revision"] == 2
    # Stale expected revision conflicts
    r = client.patch(
        f"/api/v1/sessions/{sid}/config",
        json={"expected_revision": 1, "config": new_config},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "config_revision_conflict"

    # Start / stop / restart lifecycle and tracking epochs
    r = client.post(f"/api/v1/sessions/{sid}/start", headers=actor.headers(csrf=True))
    assert r.status_code == 200, r.text
    started = r.json()
    assert started["status"] == "ACTIVE"
    assert started["runtime"] == "fake" and started["device"] == "cpu"
    assert started["live"]["active"] is True
    # Starting an already active session is idempotent-ish and returns active session.
    r = client.post(f"/api/v1/sessions/{sid}/start", headers=actor.headers(csrf=True))
    assert r.status_code == 200 and r.json()["status"] == "ACTIVE"
    # Stop is idempotent.
    r = client.post(f"/api/v1/sessions/{sid}/stop", headers=actor.headers(csrf=True))
    assert r.status_code == 200 and r.json()["status"] == "STOPPED"
    r = client.post(f"/api/v1/sessions/{sid}/stop", headers=actor.headers(csrf=True))
    assert r.status_code == 200 and r.json()["status"] == "STOPPED"
    # Restart after stop increments tracking epoch.
    r = client.post(f"/api/v1/sessions/{sid}/start", headers=actor.headers(csrf=True))
    assert r.status_code == 200 and r.json()["track_epoch"] == 2
    assert client.post(f"/api/v1/sessions/{sid}/stop", headers=actor.headers(csrf=True)).status_code == 200
    # Delete removes metadata and returns 404 afterwards.
    r = client.delete(f"/api/v1/sessions/{sid}", headers=actor.headers(csrf=True))
    assert r.status_code == 200 and r.json()["deleted"] is True
    r = client.get(f"/api/v1/sessions/{sid}", headers=actor.headers())
    assert r.status_code == 404


def test_capacity_limit_and_validation_errors(client, user_factory) -> None:
    actor = user_factory()
    base = {
        "source_type": "demo",
        "transport": "ws",
        "mode": "detect",
        "model_id": "demo-synthetic",
        "runtime": "fake",
    }
    created = []
    for i in range(2):
        r = client.post("/api/v1/sessions", json={**base, "name": f"cap {i}"}, headers=actor.headers(csrf=True))
        assert r.status_code == 201
        sid = r.json()["id"]
        created.append(sid)
        r = client.post(f"/api/v1/sessions/{sid}/start", headers=actor.headers(csrf=True))
        assert r.status_code == 200, r.text
    # Third active session exceeds max_live_sessions=2.
    r = client.post("/api/v1/sessions", json={**base, "name": "overflow"}, headers=actor.headers(csrf=True))
    assert r.status_code == 201
    overflow_id = r.json()["id"]
    r = client.post(f"/api/v1/sessions/{overflow_id}/start", headers=actor.headers(csrf=True))
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "capacity_exceeded"
    # The failed start marks the session ERROR.
    r = client.get(f"/api/v1/sessions/{overflow_id}", headers=actor.headers())
    assert r.json()["status"] == "ERROR"
    for sid in created:
        client.post(f"/api/v1/sessions/{sid}/stop", headers=actor.headers(csrf=True))
    # Invalid config validation
    r = client.post(
        "/api/v1/sessions",
        json={**base, "config": {"confidence": 2}},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"
    # Unknown model rejected by manifest allowlist.
    r = client.post(
        "/api/v1/sessions", json={**base, "model_id": "untrusted-model"}, headers=actor.headers(csrf=True)
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "model_not_allowed"


def test_ownership_isolation_between_users(client, user_factory) -> None:
    alice = user_factory("alice@objectlens.test")
    bob = user_factory("bob@objectlens.test")
    payload = {
        "name": "Alice session",
        "source_type": "demo",
        "transport": "ws",
        "mode": "detect",
        "model_id": "demo-synthetic",
    }
    r = client.post("/api/v1/sessions", json=payload, headers=alice.headers(csrf=True))
    assert r.status_code == 201
    sid = r.json()["id"]
    # Alice can create a zone; Bob cannot see or mutate the session or its zones.
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={"kind": "zone", "name": "Z", "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]},
        headers=alice.headers(csrf=True),
    )
    assert r.status_code == 201
    zone_id = r.json()["id"]
    for method, path, kwargs in [
        ("get", f"/api/v1/sessions/{sid}", {}),
        ("get", f"/api/v1/sessions/{sid}/zones", {}),
        (
            "post",
            f"/api/v1/sessions/{sid}/zones",
            {"json": {"kind": "zone", "name": "Z2", "points": [[0, 0], [1, 0], [1, 1]]}},
        ),
        ("patch", f"/api/v1/sessions/{sid}/zones/{zone_id}", {"json": {"expected_revision": 1, "name": "hacked"}}),
        ("delete", f"/api/v1/sessions/{sid}/zones/{zone_id}", {}),
        ("post", f"/api/v1/sessions/{sid}/start", {}),
        ("post", f"/api/v1/sessions/{sid}/stop", {}),
        ("get", f"/api/v1/sessions/{sid}/events", {}),
        ("get", f"/api/v1/sessions/{sid}/analytics", {}),
        ("get", f"/api/v1/sessions/{sid}/export?format=csv", {}),
        (
            "patch",
            f"/api/v1/sessions/{sid}/config",
            {"json": {"expected_revision": 1, "config": {"confidence": 0.5}}},
        ),
        ("delete", f"/api/v1/sessions/{sid}", {}),
    ]:
        r = getattr(client, method)(path, headers=bob.headers(csrf=True), **kwargs)
        assert r.status_code == 404, f"{method} {path} -> {r.status_code} {r.text}"
    # Alice still owns the session and the zone is untouched.
    r = client.get(f"/api/v1/sessions/{sid}", headers=alice.headers())
    assert r.status_code == 200 and r.json()["name"] == "Alice session"
    r = client.get(f"/api/v1/sessions/{sid}/zones", headers=alice.headers())
    assert [zone["name"] for zone in r.json()["items"]] == ["Z"]
    # Bob's session list doesn't contain Alice's session.
    r = client.get("/api/v1/sessions?limit=100", headers=bob.headers())
    assert all(item["id"] != sid for item in r.json()["items"])


def test_zone_revisions_validation_and_disable(client, user_factory) -> None:
    actor = user_factory()
    r = client.post(
        "/api/v1/sessions",
        json={
            "name": "Zones",
            "source_type": "demo",
            "transport": "ws",
            "mode": "detect",
            "model_id": "demo-synthetic",
        },
        headers=actor.headers(csrf=True),
    )
    sid = r.json()["id"]
    # Invalid self-intersecting polygon rejected.
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={"kind": "zone", "name": "bad", "points": [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]]},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 422
    # Valid zone.
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={"kind": "zone", "name": "Center", "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 201
    zone = r.json()
    zid = zone["id"]
    assert zone["revision"] == 1 and zone["active"] is True
    # Revise with expected revision.
    r = client.patch(
        f"/api/v1/sessions/{sid}/zones/{zid}",
        json={
            "expected_revision": 1,
            "name": "Center updated",
            "points": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
        },
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 200 and r.json()["revision"] == 2 and r.json()["name"] == "Center updated"
    # Stale revision conflict.
    r = client.patch(
        f"/api/v1/sessions/{sid}/zones/{zid}",
        json={"expected_revision": 1, "name": "stale"},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "zone_revision_conflict"
    # Tripwire requires distinct normalized endpoints.
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={"kind": "tripwire", "name": "w", "points": [[0.5, 0.5], [0.5, 0.5]]},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 422
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={"kind": "tripwire", "name": "Gate", "points": [[0.5, 0.1], [0.5, 0.9]], "direction": "neg_to_pos"},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 201
    wire_id = r.json()["id"]
    # Disable zone creates inactive revision and hides it from active listing.
    r = client.delete(f"/api/v1/sessions/{sid}/zones/{zid}", headers=actor.headers(csrf=True))
    assert r.status_code == 200 and r.json()["active"] is False and r.json()["revision"] == 3
    r = client.get(f"/api/v1/sessions/{sid}/zones", headers=actor.headers())
    assert [z["id"] for z in r.json()["items"]] == [wire_id]
    r = client.get(f"/api/v1/sessions/{sid}/zones?include_inactive=true", headers=actor.headers())
    assert len(r.json()["items"]) == 2
