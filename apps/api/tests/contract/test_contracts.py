from __future__ import annotations

import json
from pathlib import Path

import jsonschema
from fastapi.testclient import TestClient

from objectlens.main import create_app

ROOT = Path(__file__).resolve().parents[4]
CONTRACTS = ROOT / "packages" / "contracts"
WS_SCHEMA = json.loads((CONTRACTS / "ws-messages.schema.json").read_text(encoding="utf-8"))


def test_openapi_snapshot_is_current() -> None:
    app = create_app()
    live = json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"
    committed = (CONTRACTS / "openapi.json").read_text(encoding="utf-8")
    assert live == committed, "OpenAPI contract drift: run scripts/export_contracts.py"


def test_required_routes_exist() -> None:
    app = create_app()
    paths = app.openapi()["paths"]
    required = {
        "/api/v1/auth/login": {"post"},
        "/api/v1/auth/logout": {"post"},
        "/api/v1/auth/me": {"get"},
        "/api/v1/capabilities": {"get"},
        "/api/v1/models": {"get"},
        "/api/v1/sessions": {"post", "get"},
        "/api/v1/sessions/{session_id}": {"get", "delete"},
        "/api/v1/sessions/{session_id}/config": {"patch"},
        "/api/v1/sessions/{session_id}/start": {"post"},
        "/api/v1/sessions/{session_id}/stop": {"post"},
        "/api/v1/sessions/{session_id}/rtc/offer": {"post"},
        "/api/v1/sessions/{session_id}/zones": {"get", "post"},
        "/api/v1/sessions/{session_id}/zones/{zone_id}": {"patch", "delete"},
        "/api/v1/sessions/{session_id}/events": {"get"},
        "/api/v1/sessions/{session_id}/analytics": {"get"},
        "/api/v1/sessions/{session_id}/export": {"get"},
        "/api/v1/videos": {"post", "get"},
        "/api/v1/videos/{video_id}/jobs": {"post"},
        "/api/v1/jobs/{job_id}": {"get"},
        "/api/v1/jobs/{job_id}/cancel": {"post"},
        "/api/v1/videos/{video_id}/artifacts": {"get"},
        "/api/v1/videos/{video_id}": {"delete"},
        "/api/v1/benchmarks": {"post", "get"},
        "/api/v1/benchmarks/{benchmark_id}": {"get"},
        "/health/live": {"get"},
        "/health/ready": {"get"},
        "/metrics": {"get"},
    }
    for path, methods in required.items():
        assert path in paths, f"missing route {path}"
        assert methods.issubset(paths[path].keys()), f"missing methods on {path}"
    # Session list uses the collection path; OpenAPI also includes websocket route? HTTP schema excludes WS.
    assert "/api/v1/sessions/{session_id}/stream" not in paths  # WebSocket route is not an OpenAPI HTTP op


def test_error_envelope_and_validation_errors() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/v1/sessions")
    assert response.status_code == 401
    body = response.json()
    assert set(body["error"]) >= {"code", "message", "details", "request_id"}
    assert body["error"]["code"] == "unauthorized"
    # Validation error shape without DB dependency (login schema)
    response = client.post("/api/v1/auth/login", json={"email": "x"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert isinstance(body["error"]["details"], list)
    # Unknown route still uses an error code
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_ws_json_schema_accepts_runtime_examples() -> None:
    detections = {
        "v": 1,
        "type": "detections",
        "session_id": "00000000-0000-0000-0000-000000000001",
        "frame_id": 124,
        "source_timestamp_ms": 4133,
        "source_width": 1280,
        "source_height": 720,
        "model_id": "yolo11n",
        "runtime": "pytorch-mps",
        "inference_ms": 25.3,
        "processing_ms": 34.1,
        "detections": [
            {
                "class_id": 0,
                "label": "person",
                "confidence": 0.91,
                "bbox": [0.12, 0.2, 0.48, 0.85],
                "track_id": "12",
                "track_age": 4,
            }
        ],
        "metrics": {
            "processed_fps": 8.1,
            "dropped_frames": 2,
            "active_tracks": 1,
            "unique_tracks": 3,
            "class_counts": {"person": 1},
            "persistence_errors": 0,
            "echo": False,
        },
    }
    zone_event = {
        "v": 1,
        "type": "zone_event",
        "session_id": "s",
        "frame_id": 3,
        "source_timestamp_ms": 300,
        "event": {
            "event_key": "e1:z:r1:1:line_cross:1",
            "event_type": "line_cross",
            "zone_key": "z",
            "zone_revision": 1,
            "zone_kind": "tripwire",
            "track_id": "1",
            "class_id": 0,
            "label": "person",
            "confidence": 0.9,
            "timestamp_ms": 300,
            "direction": "neg_to_pos",
            "sequence": 1,
            "payload": {"from_side": -1, "to_side": 1},
        },
    }
    landmarks = {
        "v": 1,
        "type": "landmarks",
        "session_id": "s",
        "frame_id": 1,
        "source_timestamp_ms": 100,
        "model_id": "yolo11n",
        "sets": [
            {
                "kind": "hand",
                "handedness": "Right",
                "score": 0.92,
                "label": "open_palm",
                "landmarks": [{"x": 0.5, "y": 0.6, "z": 0.0, "visibility": 1.0, "presence": 1.0}],
            }
        ],
        "gestures": [{"gesture": "open_palm", "handedness": "Right", "confidence": 0.75}],
        "exercise": {"exercise": "biceps_curl", "reps": 2, "left_reps": 2, "right_reps": 1, "experimental": True},
    }
    session_state = {
        "v": 1,
        "type": "session_state",
        "session_id": "s",
        "status": "ACTIVE",
        "track_epoch": 1,
        "model_id": "yolo11n",
        "runtime": "pytorch-mps",
        "device": "mps",
        "mode": "detect",
        "config_revision": 1,
        "transport": "ws",
    }
    error = {"v": 1, "type": "error", "code": "frame_dropped", "message": "dropped", "recoverable": True}
    heartbeat = {"v": 1, "type": "heartbeat", "session_id": "s", "status": "ACTIVE", "train_epoch": 1}
    heartbeat.pop("train_epoch")
    config_ack = {
        "v": 1,
        "type": "config_ack",
        "session_id": "s",
        "config_revision": 2,
        "track_epoch": 1,
        "config": {"confidence": 0.5},
    }
    for message in [detections, zone_event, landmarks, session_state, error, heartbeat, config_ack]:
        jsonschema.validate(instance=message, schema=WS_SCHEMA)
    # Invalid oversized payload rejected by schema.
    bad = dict(detections)
    bad["detections"] = [
        {"class_id": 0, "label": "person", "confidence": 1.5, "bbox": [0, 0, 1, 1], "track_id": None}
    ]
    try:
        jsonschema.validate(instance=bad, schema=WS_SCHEMA)
    except jsonschema.ValidationError:
        pass
    else:
        raise AssertionError("schema should reject confidence > 1")


def test_openapi_typescript_contract_present() -> None:
    text = (CONTRACTS / "openapi-types.ts").read_text(encoding="utf-8")
    assert "export interface paths" in text
    assert "/api/v1/sessions" in text
