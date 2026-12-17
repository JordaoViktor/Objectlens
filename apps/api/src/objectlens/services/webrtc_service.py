"""aiortc offer/answer handling feeding decoded frames into the bounded mailbox."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

from objectlens.core.errors import AppError, CapabilityUnavailableError
from objectlens.services.live import LiveSessionRuntime

logger = logging.getLogger(__name__)


async def create_rtc_answer(
    runtime: LiveSessionRuntime, *, offer_sdp: str, offer_type: str = "offer"
) -> dict[str, str]:
    try:
        from aiortc import RTCPeerConnection, RTCSessionDescription
    except Exception as exc:
        raise CapabilityUnavailableError(f"aiortc unavailable: {exc}") from exc

    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="recvonly")
    track_tasks: list[asyncio.Task[Any]] = []
    gathering_done = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def on_gathering_state() -> None:  # type: ignore[no-untyped-def]
        if pc.iceGatheringState == "complete":
            gathering_done.set()

    async def consume_track(track: Any) -> None:
        try:
            while not runtime.stop_requested:
                try:
                    frame = await track.recv()
                except Exception:
                    break
                try:
                    bgr = frame.to_ndarray(format="bgr24")
                except Exception:
                    continue
                pts_ms = int(time.monotonic() * 1000)
                try:
                    if frame.pts is not None and frame.time_base is not None:
                        pts_ms = max(0, int(float(frame.pts * frame.time_base) * 1000.0))
                except Exception:
                    pass
                runtime.submit_ndarray(bgr, pts_ms=pts_ms, transport="webrtc")
        except asyncio.CancelledError:
            raise

    @pc.on("track")
    def on_track(track: Any) -> None:  # type: ignore[no-untyped-def]
        if track.kind == "video":
            task = asyncio.create_task(consume_track(track))
            track_tasks.append(task)

    @pc.on("connectionstatechange")
    async def on_state_change() -> None:  # type: ignore[no-untyped-def]
        state = pc.connectionState
        if state in {"failed", "closed"}:
            logger.info(
                "webrtc_peer_state",
                extra={"extra_fields": {"session_id": str(runtime.session_id), "state": state}},
            )
            for task in track_tasks:
                task.cancel()

    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        if pc.iceGatheringState != "complete":
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(gathering_done.wait(), timeout=5.0)
        local = pc.localDescription
        if local is None:
            raise CapabilityUnavailableError("WebRTC local description unavailable")
        runtime.register_rtc(pc, track_tasks)
        return {"sdp": local.sdp, "type": local.type}
    except Exception as exc:
        await pc.close()
        for task in track_tasks:
            task.cancel()
        raise AppError(
            "invalid_sdp",
            "Could not negotiate WebRTC offer/answer",
            status_code=422,
        ) from exc
