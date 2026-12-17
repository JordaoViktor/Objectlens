"""Safe media probing, sequential PTS sampling, annotation and encoding helpers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from objectlens.core.config import Settings
from objectlens.core.errors import UnsupportedMediaError, ValidationAppError

logger = logging.getLogger(__name__)

ALLOWED_CONTAINERS = {"mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm"}
ALLOWED_CODECS = {"h264", "hevc", "vp8", "vp9", "av1", "mpeg4", "mjpeg"}


@dataclass(frozen=True)
class VideoProbe:
    duration_seconds: float
    width: int
    height: int
    fps: float
    codec: str
    container: str
    rotation: int = 0


def _ffprobe_argv(path: Path) -> list[str]:
    return [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]


def _safe_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/opt/homebrew/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LC_ALL": "C",
    }


def probe_video_ffprobe(path: Path, settings: Settings) -> VideoProbe:
    try:
        completed = subprocess.run(  # noqa: S603
            _ffprobe_argv(path),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env=_safe_env(),
        )
    except FileNotFoundError as exc:
        raise ValidationAppError("ffprobe is not installed", code="ffprobe_unavailable") from exc
    except subprocess.TimeoutExpired as exc:
        raise UnsupportedMediaError("ffprobe timed out") from exc
    if completed.returncode != 0:
        raise UnsupportedMediaError("media could not be parsed by ffprobe")
    try:
        info: dict[str, Any] = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise UnsupportedMediaError("ffprobe returned invalid metadata") from exc
    fmt = info.get("format", {})
    fmt_names = set(str(fmt.get("format_name", "")).split(","))
    if not fmt_names or not (fmt_names & ALLOWED_CONTAINERS):
        raise UnsupportedMediaError(f"unsupported container format: {fmt.get('format_name', 'unknown')}")
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if len(streams) != 1:
        raise UnsupportedMediaError("media must contain exactly one video stream")
    stream = streams[0]
    codec = str(stream.get("codec_name", "")).lower()
    if codec not in ALLOWED_CODECS:
        raise UnsupportedMediaError(f"unsupported video codec: {codec or 'unknown'}")
    try:
        duration = float(fmt.get("duration") or stream.get("duration") or 0)
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        fps = _parse_fps(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
    except (TypeError, ValueError) as exc:
        raise UnsupportedMediaError("invalid video metadata") from exc
    if duration <= 0 or width <= 0 or height <= 0:
        raise UnsupportedMediaError("video has invalid duration or dimensions")
    if duration > settings.max_video_duration_seconds + 0.5:
        raise ValidationAppError(
            f"video duration {duration:.1f}s exceeds limit {settings.max_video_duration_seconds:.0f}s",
            code="video_too_long",
        )
    if width > settings.max_video_width or height > settings.max_video_height:
        raise ValidationAppError(
            f"video dimensions {width}x{height} exceed limit "
            f"{settings.max_video_width}x{settings.max_video_height}",
            code="video_too_large",
        )
    rotation = 0
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            rotation = 0
    if rotation not in (0, 90, 180, 270):
        rotation = 0
    return VideoProbe(
        duration_seconds=duration,
        width=width,
        height=height,
        fps=fps if fps > 0 else 30.0,
        codec=codec,
        container=",".join(sorted(fmt_names)),
        rotation=rotation,
    )


async def probe_video(path: Path, settings: Settings) -> VideoProbe:
    return await asyncio.to_thread(probe_video_ffprobe, path, settings)


def _parse_fps(value: str) -> float:
    if "/" in value:
        num, den = value.split("/", 1)
        numerator = float(num)
        denominator = float(den)
        if denominator == 0:
            return 0.0
        return numerator / denominator
    return float(value)


def apply_rotation(frame: np.ndarray, rotation: int) -> np.ndarray:
    if rotation % 360 == 0:
        return frame
    import cv2

    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def iter_video_frames(
    path: Path,
    *,
    target_fps: float | None = None,
    max_frames: int = 18000,
    start_seconds: float = 0.0,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (pts_seconds, bgr_frame) sequentially using PyAV with file-only protocol."""
    import av

    container = av.open(str(path), mode="r", options={"protocol_whitelist": "file"})
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base else 0.0
        start_pts = stream.start_time if stream.start_time is not None else 0
        last_sampled = -1.0
        min_interval = 1.0 / target_fps if target_fps and target_fps > 0 else 0.0
        emitted = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                pts = float(frame.time) if frame.time is not None else last_sampled + min_interval
            else:
                pts = (float(frame.pts) - float(start_pts)) * time_base
            if pts < start_seconds - 1e-6:
                continue
            if min_interval > 0 and last_sampled >= 0 and (pts - last_sampled) < min_interval - 1e-6:
                continue
            last_sampled = pts
            bgr = frame.to_ndarray(format="bgr24")
            yield pts, bgr
            emitted += 1
            if emitted >= max_frames:
                break
    finally:
        container.close()


def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    *,
    zones: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    import cv2

    canvas = frame.copy()
    height, width = canvas.shape[:2]
    if zones:
        for zone in zones:
            pts = zone.get("points", [])
            if zone.get("kind") == "zone" and len(pts) >= 3:
                poly = np.array([[int(p[0] * width), int(p[1] * height)] for p in pts], dtype=np.int32)
                cv2.polylines(canvas, [poly], True, (0, 220, 255), 2)
            elif zone.get("kind") == "tripwire" and len(pts) == 2:
                p1 = (int(pts[0][0] * width), int(pts[0][1] * height))
                p2 = (int(pts[1][0] * width), int(pts[1][1] * height))
                cv2.line(canvas, p1, p2, (255, 160, 0), 2)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        px1, py1 = int(x1 * width), int(y1 * height)
        px2, py2 = int(x2 * width), int(y2 * height)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), (60, 220, 120), 2)
        label = f"{det.get('label', '')} {det.get('confidence', 0):.2f} #{det.get('track_id', '')}".strip()
        cv2.putText(
            canvas,
            label[:48],
            (max(4, px1), max(16, py1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


class AnnotatedVideoWriter:
    """Writes an MP4 using PyAV with fixed H.264/yuv420p settings."""

    def __init__(self, output_path: Path, *, width: int, height: int, fps: float) -> None:
        import av

        self._container = av.open(str(output_path), mode="w")
        self._stream = self._container.add_stream("libx264", rate=max(1, round(fps)))
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"preset": "veryfast", "crf": "26"}
        self._width = width
        self._height = height

    def write(self, frame_bgr: np.ndarray) -> None:
        import av

        if frame_bgr.shape[1] != self._width or frame_bgr.shape[0] != self._height:
            import cv2

            frame_bgr = cv2.resize(frame_bgr, (self._width, self._height))
        video_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        for packet in self._stream.encode(video_frame):
            self._container.mux(packet)

    def close(self) -> None:
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
        finally:
            self._container.close()
