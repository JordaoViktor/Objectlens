from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from objectlens.media.frames import pack_frame_packet

pytestmark = pytest.mark.integration


def make_scene_jpeg(person_cx: float = 0.5, include_car: bool = True) -> bytes:
    width, height = 640, 360
    frame = np.full((height, width, 3), 32, dtype=np.uint8)
    px = int((person_cx - 0.05) * width)
    py = int(0.25 * height)
    cv2.rectangle(frame, (px, py), (px + 60, py + 120), (0, 0, 255), -1)
    if include_car:
        cx = int(0.75 * width)
        cy = int(0.7 * height)
        cv2.rectangle(frame, (cx, cy), (cx + 100, cy + 50), (0, 220, 0), -1)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    return encoded.tobytes()


def wait_for_status(client, actor, sid: str, expected: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/sessions/{sid}", headers=actor.headers())
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] == expected:
            return last
        time.sleep(0.1)
    raise AssertionError(f"session did not reach {expected}; last={last}")


def create_and_start(client, actor, *, name: str = "stream") -> str:
    r = client.post(
        "/api/v1/sessions",
        json={
            "name": name,
            "source_type": "demo",
            "transport": "ws",
            "mode": "detect",
            "model_id": "demo-synthetic",
            "runtime": "fake",
        },
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    r = client.post(f"/api/v1/sessions/{sid}/start", headers=actor.headers(csrf=True))
    assert r.status_code == 200, r.text
    return sid


def recv_type(ws, wanted: set[str], max_messages: int = 80):
    collected = []
    for _ in range(max_messages):
        message = ws.receive_json()
        collected.append(message)
        if message.get("type") in wanted:
            return message, collected
    raise AssertionError(f"did not receive {wanted}; got {[m.get('type') for m in collected]}")


def test_websocket_detection_tracking_zones_events_persistence_export(client, user_factory) -> None:
    actor = user_factory()
    sid = create_and_start(client, actor, name="stream events")
    # Add a center zone and vertical tripwire; these apply live to the runtime.
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={
            "kind": "zone",
            "name": "Center",
            "points": [[0.35, 0.2], [0.65, 0.2], [0.65, 0.85], [0.35, 0.85]],
            "min_confidence": 0.0,
        },
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 201, r.text
    r = client.post(
        f"/api/v1/sessions/{sid}/zones",
        json={"kind": "tripwire", "name": "Gate", "points": [[0.5, 0.1], [0.5, 0.9]], "direction": "both"},
        headers=actor.headers(csrf=True),
    )
    assert r.status_code == 201, r.text

    detections_seen = []
    event_types = []
    with client.websocket_connect(
        f"/api/v1/sessions/{sid}/stream",
        headers={"Cookie": actor.cookie, "Origin": "http://localhost:13010"},
    ) as ws:
        first = ws.receive_json()
        assert first["type"] == "session_state"
        assert first["session_id"] == sid and first["status"] == "ACTIVE"
        assert first["runtime"] == "fake"
        # Send frames across the zone and tripwire. Timestamps advance 600 ms per frame so
        # hysteresis (2 frames) and cooldown/debounce windows are exercised.
        positions = [round(0.2 + 0.04 * index, 3) for index in range(16)]
        for index, cx in enumerate(positions):
            packet = pack_frame_packet(index + 1, 1000 + index * 600, make_scene_jpeg(cx))
            ws.send_bytes(packet)
            if index % 2 == 0:
                time.sleep(0.02)
        # Gather messages until we've seen the final frame detections and at least one line_cross.
        seen_final = False
        for _ in range(120):
            message = ws.receive_json()
            mtype = message["type"]
            if mtype == "detections":
                detections_seen.append(message)
                if message["frame_id"] == len(positions):
                    seen_final = True
                assert message["source_width"] == 640 and message["source_height"] == 360
                assert message["session_id"] == sid
                assert all(0 <= value <= 1 for det in message["detections"] for value in det["bbox"])
            elif mtype == "zone_event":
                event_types.append(message["event"]["event_type"])
            if seen_final and "line_cross" in event_types and "zone_enter" in event_types:
                break
        assert detections_seen, "no detections messages received"
        track_ids = {
            det["track_id"]
            for message in detections_seen
            for det in message["detections"]
            if det["label"] == "person"
        }
        assert "1" in track_ids
        assert len(track_ids) == 1, f"track ID should stay stable across frames, got {track_ids}"
        assert "line_cross" in event_types
        assert "zone_enter" in event_types
        # Detections carry real runtime metrics and normalized boxes.
        last = detections_seen[-1]
        assert last["inference_ms"] >= 0 and last["processing_ms"] >= 0
        assert last["metrics"]["active_tracks"] >= 1
        labels = {det["label"] for message in detections_seen for det in message["detections"]}
        assert "person" in labels and "car" in labels

    # Disconnect stops the session and flushes persistence writer.
    stopped = wait_for_status(client, actor, sid, "STOPPED")
    assert stopped["live"] is None or stopped["live"]["active"] is False
    # Events are persisted and queryable with filters, analytics and exports.
    time.sleep(0.6)
    r = client.get(f"/api/v1/sessions/{sid}/events?limit=200", headers=actor.headers())
    assert r.status_code == 200
    events_payload = r.json()
    assert events_payload["total"] >= 3
    persisted_types = {item["event_type"] for item in events_payload["items"]}
    assert {"zone_enter", "line_cross"}.issubset(persisted_types)
    line_events = [item for item in events_payload["items"] if item["event_type"] == "line_cross"]
    assert line_events and line_events[0]["direction"] in {"neg_to_pos", "pos_to_neg"}
    assert line_events[0]["zone_revision"] == 1
    # Filter by event type
    r = client.get(f"/api/v1/sessions/{sid}/events?event_type=line_cross", headers=actor.headers())
    assert r.json()["items"] and all(i["event_type"] == "line_cross" for i in r.json()["items"])
    # Analytics timeline includes processed frames and latency averages.
    r = client.get(f"/api/v1/sessions/{sid}/analytics?bucket_seconds=15", headers=actor.headers())
    assert r.status_code == 200
    analytics = r.json()
    assert analytics["totals"]["frames_processed"] >= len(positions)
    assert analytics["totals"]["avg_inference_ms"] is not None
    assert analytics["events_by_type"].get("line_cross", 0) >= 1
    assert analytics["timeline"]
    # Exports contain metadata only (no raw images).
    r = client.get(f"/api/v1/sessions/{sid}/export?format=csv", headers=actor.headers())
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    assert "attachment;" in r.headers["content-disposition"]
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("event_id,event_key,event_type")
    assert len(lines) >= 2
    r = client.get(f"/api/v1/sessions/{sid}/export?format=json", headers=actor.headers())
    assert r.status_code == 200
    body = r.json()
    assert body["contains_raw_images"] is False
    assert len(body["events"]) >= 3


def test_websocket_protocol_errors_and_heartbeat(client, user_factory) -> None:
    actor = user_factory()
    sid = create_and_start(client, actor, name="protocol")
    with client.websocket_connect(
        f"/api/v1/sessions/{sid}/stream",
        headers={"Cookie": actor.cookie, "Origin": "http://localhost:13010"},
    ) as ws:
        assert ws.receive_json()["type"] == "session_state"
        # text ping -> heartbeat
        ws.send_text('{"type":"ping"}')
        message, _ = recv_type(ws, {"heartbeat"})
        assert message["session_id"] == sid
        # Unknown control message returns recoverable error
        ws.send_text("not json")
        message, _ = recv_type(ws, {"error"})
        assert message["code"] == "invalid_control" and message["recoverable"] is True
        ws.send_text('{"type":"config"}')
        message, _ = recv_type(ws, {"error"})
        assert message["code"] == "use_rest_config"
        # Truncated header is rejected without killing the connection
        ws.send_bytes(b"\x01\x00")
        message, _ = recv_type(ws, {"error"})
        assert message["code"] == "frame_dropped" and message["reason"] == "header_truncated"
        # Corrupted JPEG with valid header -> recoverable worker error
        ws.send_bytes(pack_frame_packet(1, 100, b"\xff\xd8\xff\x00broken"))
        message, _ = recv_type(ws, {"error"})
        assert message["code"] == "invalid_jpeg" and message["recoverable"] is True
        # Valid frame then out-of-order frame
        ws.send_bytes(pack_frame_packet(5, 200, make_scene_jpeg(0.5)))
        message, _ = recv_type(ws, {"detections"})
        assert message["frame_id"] == 5
        ws.send_bytes(pack_frame_packet(4, 150, make_scene_jpeg(0.5)))
        message, _ = recv_type(ws, {"error"})
        assert message["reason"] == "out_of_order"
        # Oversized frame rejected before submission
        ws.send_bytes(b"\x01" + b"\x00" * (1024 * 1024 + 100))
        message, _ = recv_type(ws, {"error"})
        assert message["code"] == "frame_too_large"
    wait_for_status(client, actor, sid, "STOPPED")


def test_two_sessions_isolated_and_no_track_leakage(client, user_factory) -> None:
    actor = user_factory()
    sid_a = create_and_start(client, actor, name="A")
    sid_b = create_and_start(client, actor, name="B")
    with (
        client.websocket_connect(f"/api/v1/sessions/{sid_a}/stream", headers={"Cookie": actor.cookie}) as ws_a,
        client.websocket_connect(f"/api/v1/sessions/{sid_b}/stream", headers={"Cookie": actor.cookie}) as ws_b,
    ):
        assert ws_a.receive_json()["type"] == "session_state"
        assert ws_b.receive_json()["type"] == "session_state"
        ws_a.send_bytes(pack_frame_packet(1, 1000, make_scene_jpeg(0.4, include_car=False)))
        ws_b.send_bytes(pack_frame_packet(1, 1000, make_scene_jpeg(0.6, include_car=False)))
        msg_a, _ = recv_type(ws_a, {"detections"})
        msg_b, _ = recv_type(ws_b, {"detections"})
        assert msg_a["session_id"] == sid_a and msg_b["session_id"] == sid_b
        # IDs are session-scoped: both start at "1" independently.
        assert {d["track_id"] for d in msg_a["detections"]} == {"1"}
        assert {d["track_id"] for d in msg_b["detections"]} == {"1"}
        assert msg_a["metrics"]["unique_tracks"] == 1
        assert msg_b["metrics"]["unique_tracks"] == 1
        # Each session only sees its own source position.
        assert msg_a["detections"][0]["bbox"][0] < 0.5
        assert msg_b["detections"][0]["bbox"][0] > 0.5
    stopped_a = wait_for_status(client, actor, sid_a, "STOPPED")
    stopped_b = wait_for_status(client, actor, sid_b, "STOPPED")
    assert stopped_a["id"] != stopped_b["id"]
    # Events remain scoped to their own session (no cross-session leakage).
    r_a = client.get(f"/api/v1/sessions/{sid_a}/events", headers=actor.headers()).json()
    r_b = client.get(f"/api/v1/sessions/{sid_b}/events", headers=actor.headers()).json()
    assert all(item["session_id"] == sid_a for item in r_a["items"])
    assert all(item["session_id"] == sid_b for item in r_b["items"])
    assert r_a["items"] == [] and r_b["items"] == []


def test_websocket_requires_active_session_and_owner(client, user_factory) -> None:
    alice = user_factory("ws-alice@objectlens.test")
    bob = user_factory("ws-bob@objectlens.test")
    # Session created but not started
    r = client.post(
        "/api/v1/sessions",
        json={
            "name": "inactive",
            "source_type": "demo",
            "transport": "ws",
            "mode": "detect",
            "model_id": "demo-synthetic",
        },
        headers=alice.headers(csrf=True),
    )
    inactive_id = r.json()["id"]
    with client.websocket_connect(
        f"/api/v1/sessions/{inactive_id}/stream", headers={"Cookie": alice.cookie}
    ) as ws:
        first = ws.receive_json()
        assert first["type"] == "error" and first["code"] == "session_not_active"
    # Cross-user websocket: Bob's valid cookie cannot attach to Alice's active session.
    active_id = create_and_start(client, alice, name="alice active")
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/api/v1/sessions/{active_id}/stream", headers={"Cookie": bob.cookie}) as ws,
    ):
        ws.receive_json()
    # Alice can still attach.
    with client.websocket_connect(f"/api/v1/sessions/{active_id}/stream", headers={"Cookie": alice.cookie}) as ws:
        assert ws.receive_json()["type"] == "session_state"
    wait_for_status(client, alice, active_id, "STOPPED")
