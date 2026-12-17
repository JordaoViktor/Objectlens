"""Versioned binary WebSocket frame protocol and bounded JPEG decoding."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

FRAME_PROTOCOL_VERSION = 1
HEADER_STRUCT = struct.Struct("!BIQ")  # version, frame sequence, capture timestamp ms
HEADER_SIZE = HEADER_STRUCT.size
MAX_JPEG_DIMENSION = 8192


class FrameDecodeError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FrameHeader:
    version: int
    frame_id: int
    source_timestamp_ms: int


@dataclass(frozen=True)
class ParsedFrame:
    header: FrameHeader
    frame_bgr: np.ndarray
    width: int
    height: int


def pack_frame_packet(frame_id: int, timestamp_ms: int, jpeg_bytes: bytes) -> bytes:
    if frame_id < 0 or frame_id > 0xFFFFFFFF:
        raise ValueError("frame_id out of uint32 range")
    if timestamp_ms < 0 or timestamp_ms > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("timestamp_ms out of uint64 range")
    return HEADER_STRUCT.pack(FRAME_PROTOCOL_VERSION, frame_id, timestamp_ms) + jpeg_bytes


def parse_header(data: bytes) -> FrameHeader:
    if len(data) < HEADER_SIZE:
        raise FrameDecodeError("header_truncated", "frame header is incomplete")
    version, frame_id, timestamp_ms = HEADER_STRUCT.unpack(data[:HEADER_SIZE])
    if version != FRAME_PROTOCOL_VERSION:
        raise FrameDecodeError("unsupported_version", f"unsupported frame protocol version {version}")
    return FrameHeader(version=version, frame_id=int(frame_id), source_timestamp_ms=int(timestamp_ms))


def decode_jpeg_bounded(jpeg_bytes: bytes, *, max_width: int, max_height: int) -> np.ndarray:
    if len(jpeg_bytes) < 4 or jpeg_bytes[:3] != b"\xff\xd8\xff":
        raise FrameDecodeError("invalid_jpeg", "payload is not a JPEG image")
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as probe:
            probe.verify()
            width, height = probe.size
            fmt = probe.format
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise FrameDecodeError("invalid_jpeg", f"JPEG header validation failed: {exc}") from exc
    if fmt != "JPEG":
        raise FrameDecodeError("invalid_format", "only JPEG frames are accepted")
    if width <= 0 or height <= 0 or width > MAX_JPEG_DIMENSION or height > MAX_JPEG_DIMENSION:
        raise FrameDecodeError("invalid_dimensions", "JPEG dimensions are outside safe bounds")
    if width > max_width or height > max_height:
        raise FrameDecodeError(
            "invalid_dimensions",
            f"JPEG dimensions {width}x{height} exceed limit {max_width}x{max_height}",
        )
    buffer = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise FrameDecodeError("decode_failed", "JPEG could not be decoded")
    if frame.shape[1] != width or frame.shape[0] != height:
        raise FrameDecodeError("decode_mismatch", "decoded dimensions do not match JPEG header")
    return frame


def parse_frame_packet(
    data: bytes,
    *,
    max_frame_bytes: int,
    max_width: int,
    max_height: int,
) -> ParsedFrame:
    header = parse_header(data)
    payload = data[HEADER_SIZE:]
    if len(payload) == 0:
        raise FrameDecodeError("empty_payload", "frame payload is empty")
    if len(payload) > max_frame_bytes:
        raise FrameDecodeError("frame_too_large", "encoded frame exceeds configured limit")
    frame = decode_jpeg_bounded(payload, max_width=max_width, max_height=max_height)
    height, width = frame.shape[:2]
    return ParsedFrame(header=header, frame_bgr=frame, width=width, height=height)
