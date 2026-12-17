"""Bounded live-session runtime with thread-safe latest-frame mailbox and persistence."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from objectlens.core import metrics
from objectlens.core.config import Settings
from objectlens.core.errors import (
    AppError,
    CapabilityUnavailableError,
    CapacityError,
    NotFoundError,
)
from objectlens.domain.enums import SessionStatus, Transport
from objectlens.domain.geometry import ZoneDefinition
from objectlens.domain.models import ProcessingResult
from objectlens.domain.session_config import SessionConfig
from objectlens.media.frames import FrameDecodeError, parse_frame_packet
from objectlens.persistence.db import sync_session
from objectlens.persistence.models import VisionSession
from objectlens.services.events import persist_events_sync, record_metric_result_sync
from objectlens.vision.pipeline import VisionPipeline
from objectlens.vision.registry import build_detector, build_landmark_estimator

logger = logging.getLogger(__name__)


@dataclass
class QueuedFrame:
    data: bytes
    frame_id: int
    source_timestamp_ms: int
    transport: str
    received_at_monotonic: float
    ndarray: Any | None = None


class LivePersistenceWriter:
    """Bounded background writer for live events and metric buckets."""

    def __init__(
        self,
        *,
        settings: Settings,
        owner_id: uuid.UUID,
        session_id: uuid.UUID,
        epoch: int,
        maxsize: int = 256,
    ) -> None:
        self._settings = settings
        self._owner_id = owner_id
        self._session_id = session_id
        self._epoch = epoch
        self._queue: queue.Queue[tuple[ProcessingResult, datetime] | None] = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._run, name=f"ol-persist-{session_id.hex[:8]}", daemon=True)
        self.errors = 0
        self._closed = False
        self._thread.start()

    def submit(self, result: ProcessingResult) -> None:
        if self._closed:
            return
        try:
            self._queue.put_nowait((result, datetime.now(UTC)))
        except queue.Full:
            metrics.event_write_errors_total.labels(kind="writer_queue_full").inc()
            self.errors += 1

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                self._queue.task_done()
                return
            batch = [item]
            stop_after = False
            while len(batch) < 50:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop_after = True
                    break
                batch.append(nxt)
            self._flush(batch)
            for _ in range(len(batch)):
                self._queue.task_done()
            if stop_after:
                self._queue.task_done()
                return

    def _flush(self, batch: list[tuple[ProcessingResult, datetime]]) -> None:
        if not batch:
            return
        try:
            with sync_session(self._settings) as db:
                for result, happened_at in batch:
                    if result.events:
                        persist_events_sync(
                            db,
                            owner_id=self._owner_id,
                            session_id=self._session_id,
                            epoch=self._epoch,
                            events=result.events,
                        )
                    record_metric_result_sync(
                        db,
                        session_id=self._session_id,
                        result=result,
                        happened_at=happened_at,
                    )
        except Exception as exc:
            metrics.event_write_errors_total.labels(kind="db_error").inc()
            self.errors += 1
            logger.error(
                "live_event_write_failed",
                extra={"extra_fields": {"session_id": str(self._session_id), "error": str(exc)}},
            )

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(queue.Full):
            self._queue.put(None, timeout=1.0)
        self._thread.join(timeout=timeout)


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[dict[str, Any]]


class LiveSessionRuntime:
    """Coordinates one live session: mailbox, dedicated worker thread, publishers and persistence.

    A dedicated thread per active session (bounded by MAX_LIVE_SESSIONS admission control)
    ensures blocking decode/inference never touches the ASGI event loop. Stop waits for any
    in-flight frame to finish before closing the detector, so capacity stays reserved until
    the call actually returns. Results are discarded once the session stops.
    """

    def __init__(
        self,
        *,
        session_id: uuid.UUID,
        owner_id: uuid.UUID,
        epoch: int,
        config: SessionConfig,
        config_revision: int,
        zones: list[ZoneDefinition],
        pipeline: VisionPipeline,
        settings: Settings,
    ) -> None:
        self.session_id = session_id
        self.owner_id = owner_id
        self.epoch = epoch
        self.config = config
        self.config_revision = config_revision
        self.pipeline = pipeline
        self.settings = settings
        self._subscribers: list[_Subscriber] = []
        self._subscribers_lock = threading.Lock()
        self._condition = threading.Condition()
        self._pending: QueuedFrame | None = None
        self._stop_requested = False
        self._processing = False
        self._active = True
        self._pipeline_lock = threading.Lock()
        self._last_sequence = -1
        self._dropped_frames = 0
        self._processed_timestamps: deque[float] = deque(maxlen=120)
        self._persistence = LivePersistenceWriter(
            settings=settings, owner_id=owner_id, session_id=session_id, epoch=epoch
        )
        self._last_activity = time.monotonic()
        self._connection_count = 0
        self._rtc_peers: list[Any] = []
        self._rtc_tasks: list[asyncio.Task[Any]] = []
        self._worker_thread = threading.Thread(
            target=self._worker_main, name=f"ol-live-{session_id.hex[:8]}", daemon=True
        )
        self._worker_thread.start()

    @property
    def actual_runtime(self) -> str:
        return self.pipeline.detector.runtime

    @property
    def actual_device(self) -> str:
        return self.pipeline.detector.device

    @property
    def active(self) -> bool:
        return self._active

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    @property
    def last_activity(self) -> float:
        return self._last_activity

    @property
    def connection_count(self) -> int:
        return self._connection_count

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def queue_depth(self) -> int:
        with self._condition:
            return 1 if self._pending is not None else 0

    def mark_activity(self) -> None:
        self._last_activity = time.monotonic()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        subscriber = _Subscriber(loop=loop, queue=q)
        with self._subscribers_lock:
            self._subscribers.append(subscriber)
        self._connection_count += 1
        self._last_activity = time.monotonic()
        q.put_nowait(
            {
                "v": 1,
                "type": "session_state",
                "session_id": str(self.session_id),
                "status": SessionStatus.ACTIVE.value,
                "track_epoch": self.epoch,
                "model_id": self.pipeline.detector.model_id,
                "runtime": self.actual_runtime,
                "device": self.actual_device,
                "mode": self.config.mode.value,
                "config_revision": self.config_revision,
                "transport": "ws",
            }
        )
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._subscribers_lock:
            self._subscribers = [s for s in self._subscribers if s.queue is not q]
        self._connection_count = max(0, self._connection_count - 1)

    @staticmethod
    def _enqueue(subscriber: _Subscriber, message: dict[str, Any]) -> None:
        q = subscriber.queue
        if q.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                q.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            q.put_nowait(message)

    def publish(self, message: dict[str, Any]) -> None:
        with self._subscribers_lock:
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber.loop.call_soon_threadsafe(self._enqueue, subscriber, message)
            except RuntimeError:
                # Subscriber loop is closed.
                continue

    def publish_threadsafe(self, message: dict[str, Any]) -> None:
        self.publish(message)

    def submit_packet(self, data: bytes, *, transport: str = "ws") -> str:
        """Submit a binary packet to the latest-frame mailbox (called on the event loop)."""
        if self._stop_requested:
            return "stopped"
        self._last_activity = time.monotonic()
        from objectlens.media.frames import HEADER_SIZE, parse_header

        if len(data) < HEADER_SIZE:
            metrics.frames_dropped_total.labels(reason="header_truncated").inc()
            self._dropped_frames += 1
            return "header_truncated"
        try:
            header = parse_header(data)
        except FrameDecodeError as exc:
            metrics.frames_dropped_total.labels(reason=exc.code).inc()
            self._dropped_frames += 1
            return exc.code
        if header.frame_id <= self._last_sequence:
            metrics.frames_dropped_total.labels(reason="out_of_order").inc()
            self._dropped_frames += 1
            return "out_of_order"
        metrics.frames_received_total.labels(transport=transport).inc()
        self._last_sequence = header.frame_id
        frame = QueuedFrame(
            data=data,
            frame_id=header.frame_id,
            source_timestamp_ms=header.source_timestamp_ms,
            transport=transport,
            received_at_monotonic=time.monotonic(),
        )
        with self._condition:
            if self._pending is not None:
                metrics.frames_dropped_total.labels(reason="overwritten").inc()
                self._dropped_frames += 1
            self._pending = frame
            self._condition.notify()
        return "accepted"

    def submit_ndarray(self, frame_bgr: Any, *, pts_ms: int, transport: str = "webrtc") -> str:
        """Submit an already decoded frame (WebRTC path) to the same bounded mailbox."""
        if self._stop_requested:
            return "stopped"
        self._last_activity = time.monotonic()
        frame_id = self._last_sequence + 1
        self._last_sequence = frame_id
        metrics.frames_received_total.labels(transport=transport).inc()
        frame = QueuedFrame(
            data=b"",
            frame_id=frame_id,
            source_timestamp_ms=int(pts_ms),
            transport=transport,
            received_at_monotonic=time.monotonic(),
            ndarray=frame_bgr,
        )
        with self._condition:
            if self._pending is not None:
                metrics.frames_dropped_total.labels(reason="overwritten").inc()
                self._dropped_frames += 1
            self._pending = frame
            self._condition.notify()
        return "accepted"

    def _take_pending(self) -> QueuedFrame | None:
        with self._condition:
            frame = self._pending
            self._pending = None
            self._processing = frame is not None
            return frame

    def _process_packet_sync(self, frame: QueuedFrame) -> ProcessingResult:
        if frame.transport == "webrtc":
            frame_bgr = frame.ndarray
            if frame_bgr is None:
                raise FrameDecodeError("decode_failed", "missing decoded WebRTC frame")
        else:
            parsed = parse_frame_packet(
                frame.data,
                max_frame_bytes=self.settings.max_frame_bytes,
                max_width=self.settings.max_frame_width,
                max_height=self.settings.max_frame_height,
            )
            frame_bgr = parsed.frame_bgr
        with self._pipeline_lock:
            return self.pipeline.process_frame(
                frame_bgr,
                frame_id=frame.frame_id,
                source_timestamp_ms=frame.source_timestamp_ms,
                dropped_frames=self._dropped_frames,
            )

    def _build_detections_message(self, result: ProcessingResult) -> dict[str, Any]:
        now = time.monotonic()
        self._processed_timestamps.append(now)
        while self._processed_timestamps and now - self._processed_timestamps[0] > 2.0:
            self._processed_timestamps.popleft()
        processed_fps = 0.0
        if len(self._processed_timestamps) >= 2:
            span = self._processed_timestamps[-1] - self._processed_timestamps[0]
            if span > 0:
                processed_fps = (len(self._processed_timestamps) - 1) / span
        config = self.config
        return {
            "v": 1,
            "type": "detections",
            "session_id": str(self.session_id),
            "frame_id": result.frame_id,
            "source_timestamp_ms": result.source_timestamp_ms,
            "source_width": result.source_width,
            "source_height": result.source_height,
            "model_id": self.pipeline.detector.model_id,
            "runtime": self.actual_runtime,
            "device": self.actual_device,
            "track_epoch": self.epoch,
            "inference_ms": result.inference_ms,
            "processing_ms": result.processing_ms,
            "detections": [
                {
                    "class_id": d.class_id,
                    "label": d.label,
                    "confidence": round(d.confidence, 4),
                    "bbox": [
                        round(d.bbox.x_min, 6),
                        round(d.bbox.y_min, 6),
                        round(d.bbox.x_max, 6),
                        round(d.bbox.y_max, 6),
                    ],
                    "track_id": d.track_id,
                    "track_age": d.track_age,
                }
                for d in result.detections
            ],
            "metrics": {
                "processed_fps": round(processed_fps, 2),
                "dropped_frames": result.dropped_frames,
                "active_tracks": result.active_tracks,
                "unique_tracks": result.unique_tracks,
                "class_counts": result.class_counts,
                "persistence_errors": self._persistence.errors,
                "echo": False,
            },
            "config": {
                "confidence": config.confidence,
                "classes": config.classes,
                "mirror": config.mirror,
                "orientation": config.orientation,
            },
        }

    def _build_landmarks_message(self, result: ProcessingResult) -> dict[str, Any] | None:
        if not result.landmarks and not result.gestures and result.exercise is None:
            return None
        return {
            "v": 1,
            "type": "landmarks",
            "session_id": str(self.session_id),
            "frame_id": result.frame_id,
            "source_timestamp_ms": result.source_timestamp_ms,
            "model_id": self.pipeline.detector.model_id,
            "sets": [
                {
                    "kind": ls.kind,
                    "handedness": ls.handedness,
                    "score": ls.score,
                    "label": ls.label,
                    "landmarks": [
                        {
                            "x": round(lm.x, 5),
                            "y": round(lm.y, 5),
                            "z": round(lm.z, 5),
                            "visibility": lm.visibility,
                            "presence": lm.presence,
                        }
                        for lm in ls.landmarks
                    ],
                }
                for ls in result.landmarks
            ],
            "gestures": [g.model_dump() for g in result.gestures],
            "exercise": result.exercise,
        }

    def _worker_main(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stop_requested:
                    self._condition.wait(timeout=0.5)
                if self._stop_requested:
                    self._processing = False
                    return
                frame = self._pending
                self._pending = None
                self._processing = frame is not None
            if frame is None:
                continue
            try:
                result = self._process_packet_sync(frame)
            except FrameDecodeError as exc:
                metrics.decode_errors_total.labels(kind="frame").inc()
                self._dropped_frames += 1
                self.publish(
                    {
                        "v": 1,
                        "type": "error",
                        "code": exc.code,
                        "message": exc.message,
                        "frame_id": frame.frame_id,
                        "recoverable": True,
                    }
                )
                with self._condition:
                    self._processing = False
                continue
            except Exception as exc:
                metrics.decode_errors_total.labels(kind="processing").inc()
                logger.error(
                    "live_frame_processing_failed",
                    extra={"extra_fields": {"session_id": str(self.session_id), "error": str(exc)}},
                )
                self.publish(
                    {
                        "v": 1,
                        "type": "error",
                        "code": "processing_failed",
                        "message": "Frame processing failed",
                        "frame_id": frame.frame_id,
                        "recoverable": True,
                    }
                )
                with self._condition:
                    self._processing = False
                continue
            finally:
                with self._condition:
                    self._processing = False
            if self._stop_requested:
                continue
            self._persistence.submit(result)
            self.publish(self._build_detections_message(result))
            for event in result.events:
                self.publish(
                    {
                        "v": 1,
                        "type": "zone_event",
                        "session_id": str(self.session_id),
                        "frame_id": result.frame_id,
                        "source_timestamp_ms": result.source_timestamp_ms,
                        "event": event.model_dump(),
                    }
                )
            lm_message = self._build_landmarks_message(result)
            if lm_message is not None:
                self.publish(lm_message)

    def apply_config_sync(
        self,
        config: SessionConfig,
        zones: list[ZoneDefinition],
        *,
        reset_tracker: bool,
        config_revision: int,
    ) -> None:
        with self._pipeline_lock:
            old_mode = self.pipeline.config.mode
            if old_mode != config.mode:
                old_estimator = self.pipeline.landmark_estimator
                new_estimator = build_landmark_estimator(self.settings, config.mode.value)
                new_pipeline = VisionPipeline(
                    detector=self.pipeline.detector,
                    config=config,
                    zones=zones,
                    landmark_estimator=new_estimator,
                    epoch=self.pipeline.epoch + (1 if reset_tracker else 0),
                )
                if old_estimator is not None:
                    old_estimator.close()
                self.pipeline = new_pipeline
            else:
                self.pipeline.update_config(config, zones, reset_tracker=reset_tracker)
            self.config = config
            self.config_revision = config_revision
            self.epoch = self.pipeline.epoch

    async def apply_config(
        self,
        config: SessionConfig,
        zones: list[ZoneDefinition],
        *,
        reset_tracker: bool,
        config_revision: int,
    ) -> None:
        await asyncio.to_thread(
            self.apply_config_sync,
            config,
            zones,
            reset_tracker=reset_tracker,
            config_revision=config_revision,
        )
        self.publish(
            {
                "v": 1,
                "type": "config_ack",
                "session_id": str(self.session_id),
                "config_revision": config_revision,
                "track_epoch": self.epoch,
                "config": config.model_dump(mode="json"),
            }
        )

    def register_rtc(self, peer: Any, tasks: list[asyncio.Task[Any]]) -> None:
        self._rtc_peers.append(peer)
        self._rtc_tasks.extend(tasks)

    async def _close_rtc(self) -> None:
        for task in self._rtc_tasks:
            task.cancel()
        for task in self._rtc_tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._rtc_tasks.clear()
        peers = self._rtc_peers[:]
        self._rtc_peers.clear()
        for peer in peers:
            with contextlib.suppress(Exception):
                await peer.close()

    async def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        with self._condition:
            self._stop_requested = True
            self._condition.notify_all()
        await self._close_rtc()
        if self._worker_thread.is_alive():
            timeout = self.settings.inference_timeout_seconds + 5.0
            await asyncio.to_thread(self._worker_thread.join, timeout)
        self._persistence.close()
        with self._pipeline_lock:
            self.pipeline.close()
        self.publish(
            {
                "v": 1,
                "type": "session_state",
                "session_id": str(self.session_id),
                "status": SessionStatus.STOPPED.value,
                "track_epoch": self.epoch,
            }
        )


class LiveSessionManager:
    """Process-local coordinator for bounded live sessions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._runtimes: dict[uuid.UUID, LiveSessionRuntime] = {}
        self._lock = asyncio.Lock()
        self._sweeper: asyncio.Task[None] | None = None
        self._shutdown = False

    def start_sweeper(self) -> None:
        if self._sweeper is None:
            self._sweeper = asyncio.create_task(self._sweep_loop())

    async def _sweep_loop(self) -> None:
        try:
            while not self._shutdown:
                await asyncio.sleep(5.0)
                await self.expire_idle_sessions()
        except asyncio.CancelledError:
            pass

    async def expire_idle_sessions(self) -> None:
        now = time.monotonic()
        idle_limit = self.settings.live_idle_timeout_seconds
        stale: list[uuid.UUID] = []
        async with self._lock:
            for sid, rt in list(self._runtimes.items()):
                if now - rt.last_activity > idle_limit:
                    stale.append(sid)
            for sid in stale:
                self._runtimes.pop(sid, None)
        for sid in stale:
            await self._stop_and_mark(sid, reason="idle_timeout")

    async def _stop_and_mark(self, session_id: uuid.UUID, reason: str) -> None:
        runtime = self._runtimes.pop(session_id, None)
        if runtime is None:
            return

        def update_status() -> None:
            with sync_session(self.settings) as db:
                row = db.get(VisionSession, session_id)
                if row is not None and row.status in {
                    SessionStatus.ACTIVE.value,
                    SessionStatus.STARTING.value,
                    SessionStatus.STOPPING.value,
                }:
                    row.status = (
                        SessionStatus.EXPIRED.value if reason == "idle_timeout" else SessionStatus.STOPPED.value
                    )
                    row.ended_at = datetime.now(UTC)

        try:
            await runtime.stop()
        finally:
            metrics.active_sessions.set(len(self._runtimes))
            try:
                await asyncio.to_thread(update_status)
            except Exception as exc:
                logger.error(
                    "live_status_update_failed",
                    extra={"extra_fields": {"session_id": str(session_id), "error": str(exc)}},
                )

    async def start_session(
        self,
        *,
        session: VisionSession,
        config: SessionConfig,
        zones: list[ZoneDefinition],
    ) -> LiveSessionRuntime:
        async with self._lock:
            if self._shutdown:
                raise CapacityError("Server is shutting down")
            if session.id in self._runtimes:
                return self._runtimes[session.id]
            if len(self._runtimes) >= self.settings.max_live_sessions:
                raise CapacityError(f"Maximum active live sessions reached ({self.settings.max_live_sessions})")
        if session.transport not in {Transport.WS.value, Transport.RTC.value}:
            raise AppError("invalid_transport", "Unsupported live transport", status_code=422)
        detector = await asyncio.to_thread(
            build_detector,
            self.settings,
            model_id=session.model_id,
            runtime=session.runtime or "auto",
            device=session.device,
        )
        try:
            estimator = await asyncio.to_thread(build_landmark_estimator, self.settings, config.mode.value)
        except Exception as exc:
            await asyncio.to_thread(detector.close)
            raise CapabilityUnavailableError(str(exc)) from exc
        pipeline = VisionPipeline(
            detector=detector,
            config=config,
            zones=zones,
            landmark_estimator=estimator,
            epoch=max(1, session.track_epoch),
        )
        runtime = LiveSessionRuntime(
            session_id=session.id,
            owner_id=session.owner_id,
            epoch=pipeline.epoch,
            config=config,
            config_revision=session.config_revision,
            zones=zones,
            pipeline=pipeline,
            settings=self.settings,
        )
        async with self._lock:
            if len(self._runtimes) >= self.settings.max_live_sessions:
                await runtime.stop()
                raise CapacityError(f"Maximum active live sessions reached ({self.settings.max_live_sessions})")
            self._runtimes[session.id] = runtime
            metrics.active_sessions.set(len(self._runtimes))
        logger.info(
            "live_session_started",
            extra={
                "session_id": str(session.id),
                "extra_fields": {
                    "runtime": runtime.actual_runtime,
                    "device": runtime.actual_device,
                    "model_id": detector.model_id,
                },
            },
        )
        return runtime

    def get_runtime(self, session_id: uuid.UUID) -> LiveSessionRuntime | None:
        return self._runtimes.get(session_id)

    async def require_runtime(self, session_id: uuid.UUID) -> LiveSessionRuntime:
        runtime = self._runtimes.get(session_id)
        if runtime is None or not runtime.active:
            raise NotFoundError("Live session runtime is not active")
        return runtime

    async def update_config(
        self,
        session_id: uuid.UUID,
        config: SessionConfig,
        zones: list[ZoneDefinition],
        *,
        reset_tracker: bool,
        config_revision: int,
    ) -> None:
        runtime = self._runtimes.get(session_id)
        if runtime is None or not runtime.active:
            return
        await runtime.apply_config(
            config,
            zones,
            reset_tracker=reset_tracker,
            config_revision=config_revision,
        )

    async def stop_session(self, session_id: uuid.UUID, *, reason: str = "stop") -> None:
        await self._stop_and_mark(session_id, reason)

    async def stop_all(self) -> None:
        self._shutdown = True
        if self._sweeper is not None:
            self._sweeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sweeper
        async with self._lock:
            ids = list(self._runtimes.keys())
        for sid in ids:
            await self.stop_session(sid, reason="shutdown")
        metrics.active_sessions.set(0)
