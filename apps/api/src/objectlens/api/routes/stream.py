"""Live WebSocket stream and WebRTC signaling routes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import anyio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy import select

from objectlens.api.deps import (
    SESSION_COOKIE,
    CsrfAuthDep,
    DbDep,
    ManagerDep,
    get_live_manager,
)
from objectlens.core.config import Settings
from objectlens.core.errors import AppError, NotFoundError
from objectlens.domain.enums import SessionStatus
from objectlens.persistence.db import get_async_sessionmaker
from objectlens.persistence.models import VisionSession
from objectlens.services.auth import resolve_session
from objectlens.services.webrtc_service import create_rtc_answer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["stream"])


class RtcOfferRequest(BaseModel):
    sdp: str = Field(min_length=10, max_length=80_000)
    type: str = Field(default="offer", max_length=16)


@router.post("/sessions/{session_id}/rtc/offer")
async def rtc_offer(
    session_id: uuid.UUID,
    payload: RtcOfferRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    manager: ManagerDep,
) -> dict[str, str]:
    if payload.type != "offer":
        raise AppError("invalid_sdp", "Only SDP offers are supported", status_code=422)
    session = (
        await db.execute(
            select(VisionSession).where(VisionSession.id == session_id, VisionSession.owner_id == auth.user.id)
        )
    ).scalar_one_or_none()
    if session is None:
        raise NotFoundError("Session not found")
    if session.status != SessionStatus.ACTIVE.value:
        raise AppError("session_not_active", "Session is not active", status_code=409)
    runtime = manager.get_runtime(session.id)
    if runtime is None or not runtime.active:
        raise AppError("session_not_active", "Session runtime is not active", status_code=409)
    answer = await create_rtc_answer(runtime, offer_sdp=payload.sdp, offer_type=payload.type)
    return answer


async def _authenticate_ws(websocket: WebSocket, settings: Settings) -> tuple[Any, VisionSession] | None:
    origin = websocket.headers.get("origin")
    if origin and origin not in settings.origins:
        await websocket.close(code=4403)
        return None
    token = websocket.cookies.get(SESSION_COOKIE)
    if not token:
        await websocket.close(code=4401)
        return None
    factory = get_async_sessionmaker(settings)
    async with factory() as db:
        auth = await resolve_session(db, token, settings)
        if auth is None:
            await websocket.close(code=4401)
            return None
        session_id_raw = websocket.path_params.get("session_id")
        try:
            session_id = uuid.UUID(str(session_id_raw))
        except ValueError:
            await websocket.close(code=4404)
            return None
        session = (
            await db.execute(
                select(VisionSession).where(
                    VisionSession.id == session_id,
                    VisionSession.owner_id == auth.user.id,
                )
            )
        ).scalar_one_or_none()
        if session is None:
            await websocket.close(code=4404)
            return None
        return auth, session


@router.websocket("/sessions/{session_id}/stream")
async def stream_websocket(websocket: WebSocket) -> None:
    settings: Settings = websocket.app.state.settings
    manager = get_live_manager(websocket)  # type: ignore[arg-type]
    auth_result = await _authenticate_ws(websocket, settings)
    if auth_result is None:
        return
    auth, session = auth_result
    await websocket.accept()
    runtime = manager.get_runtime(session.id)
    if runtime is None or not runtime.active:
        await websocket.send_json(
            {
                "v": 1,
                "type": "error",
                "code": "session_not_active",
                "message": "Start the session before connecting the stream",
                "recoverable": False,
            }
        )
        await websocket.close(code=4409)
        return
    if session.owner_id != auth.user.id:
        await websocket.close(code=4403)
        return
    subscriber = runtime.subscribe()

    async def sender_loop() -> None:
        try:
            while True:
                try:
                    message = await asyncio.wait_for(subscriber.get(), timeout=10.0)
                except TimeoutError:
                    message = {
                        "v": 1,
                        "type": "heartbeat",
                        "session_id": str(session.id),
                        "status": SessionStatus.ACTIVE.value,
                        "track_epoch": runtime.epoch,
                        "server_time": datetime.now(UTC).isoformat(),
                    }
                await websocket.send_json(message)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            return

    sender_task = asyncio.create_task(sender_loop())
    idle_timeout = settings.live_idle_timeout_seconds
    disconnect_reason = "disconnect"
    try:
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=idle_timeout)
            except TimeoutError:
                disconnect_reason = "idle_timeout"
                with contextlib.suppress(Exception):
                    await websocket.close(code=4408)
                break
            if message["type"] == "websocket.disconnect":
                break
            if message["type"] == "websocket.receive":
                runtime.mark_activity()
                data = message.get("bytes")
                text = message.get("text")
                if data is not None:
                    if len(data) > settings.max_frame_bytes + 64:
                        from objectlens.core import metrics

                        metrics.frames_dropped_total.labels(reason="frame_too_large").inc()
                        runtime.publish(
                            {
                                "v": 1,
                                "type": "error",
                                "code": "frame_too_large",
                                "message": "Encoded frame exceeds limit",
                                "recoverable": True,
                            }
                        )
                        continue
                    outcome = runtime.submit_packet(data, transport="ws")
                    if outcome not in {"accepted", "replaced"}:
                        runtime.publish(
                            {
                                "v": 1,
                                "type": "error",
                                "code": "frame_dropped",
                                "reason": outcome,
                                "message": "Frame was dropped by the bounded mailbox",
                                "recoverable": True,
                            }
                        )
                elif text is not None:
                    try:
                        control = json.loads(text)
                    except json.JSONDecodeError:
                        runtime.publish(
                            {
                                "v": 1,
                                "type": "error",
                                "code": "invalid_control",
                                "message": "Control messages must be JSON",
                                "recoverable": True,
                            }
                        )
                        continue
                    if isinstance(control, dict) and control.get("type") == "ping":
                        runtime.publish(
                            {
                                "v": 1,
                                "type": "heartbeat",
                                "session_id": str(session.id),
                                "status": SessionStatus.ACTIVE.value,
                                "track_epoch": runtime.epoch,
                                "server_time": datetime.now(UTC).isoformat(),
                            }
                        )
                    elif isinstance(control, dict) and control.get("type") == "config" and runtime.active:
                        runtime.publish(
                            {
                                "v": 1,
                                "type": "error",
                                "code": "use_rest_config",
                                "message": "Update configuration via PATCH /api/v1/sessions/{id}/config",
                                "recoverable": True,
                            }
                        )
                    else:
                        runtime.publish(
                            {
                                "v": 1,
                                "type": "error",
                                "code": "unsupported_control",
                                "message": "Unsupported control message",
                                "recoverable": True,
                            }
                        )
    except WebSocketDisconnect:
        disconnect_reason = "disconnect"
    finally:
        runtime.unsubscribe(subscriber)
        sender_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await sender_task
        if runtime.connection_count == 0 and runtime.active:
            # Shield cleanup from cancellation (e.g., server task group shutdown on disconnect).
            with anyio.CancelScope(shield=True):
                await manager.stop_session(session.id, reason=disconnect_reason)
