from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from objectlens.core.config import Settings
from objectlens.domain.models import ProcessingResult
from objectlens.domain.session_config import SessionConfig
from objectlens.media.frames import pack_frame_packet
from objectlens.services.live import LiveSessionRuntime


def make_jpeg() -> bytes:
    image = np.full((120, 160, 3), 40, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


class SlowPipeline:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.processed: list[int] = []
        self.detector = SimpleNamespace(runtime="fake", device="cpu", model_id="demo-synthetic")
        self.config = SessionConfig()
        self.landmark_estimator = None
        self.epoch = 1
        self.closed = False

    def process_frame(self, frame_bgr, *, frame_id, source_timestamp_ms, dropped_frames=0):
        if frame_id == 1:
            self.started.set()
            self.release.wait(timeout=5)
        self.processed.append(frame_id)
        return ProcessingResult(
            frame_id=frame_id,
            source_timestamp_ms=source_timestamp_ms,
            source_width=frame_bgr.shape[1],
            source_height=frame_bgr.shape[0],
            detections=[],
            events=[],
            inference_ms=1.0,
            processing_ms=2.0,
            active_tracks=0,
            unique_tracks=0,
            class_counts={},
            dropped_frames=dropped_frames,
        )

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_latest_frame_mailbox_drops_overwritten_and_keeps_order() -> None:
    settings = Settings(app_env="test", session_secret="c" * 32, max_frame_bytes=200_000)
    pipeline = SlowPipeline()
    runtime = LiveSessionRuntime(
        session_id=__import__("uuid").uuid4(),
        owner_id=__import__("uuid").uuid4(),
        epoch=1,
        config=SessionConfig(),
        config_revision=1,
        zones=[],
        pipeline=pipeline,  # type: ignore[arg-type]
        settings=settings,
    )
    subscriber = runtime.subscribe()
    try:
        jpeg = make_jpeg()
        assert runtime.submit_packet(pack_frame_packet(1, 100, jpeg)) == "accepted"
        # Wait until worker is busy processing frame 1.
        for _ in range(100):
            if pipeline.started.is_set():
                break
            await asyncio.sleep(0.01)
        assert pipeline.started.is_set()
        assert runtime.submit_packet(pack_frame_packet(2, 200, jpeg)) == "accepted"
        # Latest frame arrives while busy -> replaces frame 2, counted as dropped/overwritten.
        assert runtime.submit_packet(pack_frame_packet(3, 300, jpeg)) == "accepted"
        assert runtime.queue_depth == 1
        assert runtime.dropped_frames == 1
        # Out-of-order and duplicate sequence numbers are rejected.
        assert runtime.submit_packet(pack_frame_packet(3, 300, jpeg)) == "out_of_order"
        assert runtime.submit_packet(pack_frame_packet(2, 200, jpeg)) == "out_of_order"
        pipeline.release.set()
        messages = []
        deadline = time.monotonic() + 3.0
        while len(messages) < 2 and time.monotonic() < deadline:
            try:
                msg = await asyncio.wait_for(subscriber.get(), timeout=0.5)
                if msg.get("type") == "detections":
                    messages.append(msg)
            except TimeoutError:
                continue
        assert [m["frame_id"] for m in messages] == [1, 3]
        assert messages[1]["metrics"]["dropped_frames"] == 3  # overwritten + 2 out-of-order
        assert pipeline.processed == [1, 3]
    finally:
        pipeline.release.set()
        await runtime.stop()
    assert pipeline.closed is True


@pytest.mark.asyncio
async def test_decode_error_is_reported_and_worker_continues() -> None:
    from starlette.websockets import WebSocketDisconnect  # noqa: F401

    from objectlens.domain.models import ProcessingResult
    from objectlens.services.live import LiveSessionRuntime as Runtime

    settings = Settings(app_env="test", session_secret="d" * 32, max_frame_bytes=200_000)
    pipeline = SlowPipeline()
    pipeline.started.set()
    pipeline.release.set()
    runtime = Runtime(
        session_id=__import__("uuid").uuid4(),
        owner_id=__import__("uuid").uuid4(),
        epoch=1,
        config=SessionConfig(),
        config_revision=1,
        zones=[],
        pipeline=pipeline,  # type: ignore[arg-type]
        settings=settings,
    )
    subscriber = runtime.subscribe()
    try:
        # Valid header but corrupted JPEG payload.
        bad = pack_frame_packet(1, 100, b"\xff\xd8\xff\x00garbage")
        assert runtime.submit_packet(bad) == "accepted"
        msg = await asyncio.wait_for(subscriber.get(), timeout=3.0)
        if msg["type"] == "session_state":
            msg = await asyncio.wait_for(subscriber.get(), timeout=3.0)
        assert msg["type"] == "error"
        assert msg["code"] == "invalid_jpeg"
        assert msg["recoverable"] is True
        # Worker still handles a valid frame afterwards.
        good = pack_frame_packet(2, 200, make_jpeg())
        assert runtime.submit_packet(good) == "accepted"
        msg = await asyncio.wait_for(subscriber.get(), timeout=3.0)
        assert msg["type"] == "detections" and msg["frame_id"] == 2
        del ProcessingResult
    finally:
        await runtime.stop()
