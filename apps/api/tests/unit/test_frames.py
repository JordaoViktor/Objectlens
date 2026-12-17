from __future__ import annotations

import cv2
import numpy as np
import pytest

from objectlens.media.frames import (
    HEADER_SIZE,
    FrameDecodeError,
    decode_jpeg_bounded,
    pack_frame_packet,
    parse_frame_packet,
    parse_header,
)


def make_jpeg(width: int = 320, height: int = 240) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (30, 120, 200)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_pack_and_parse_roundtrip() -> None:
    jpeg = make_jpeg()
    packet = pack_frame_packet(7, 1_234_567, jpeg)
    parsed = parse_frame_packet(packet, max_frame_bytes=2_000_000, max_width=1920, max_height=1080)
    assert parsed.header.version == 1
    assert parsed.header.frame_id == 7
    assert parsed.header.source_timestamp_ms == 1_234_567
    assert parsed.width == 320 and parsed.height == 240
    assert parsed.frame_bgr.shape == (240, 320, 3)


def test_header_network_byte_order() -> None:
    packet = pack_frame_packet(0x01020304, 0x0000000100000002, b"\xff\xd8\xff\xd9")
    assert len(packet) == HEADER_SIZE + 4
    assert packet[0] == 1
    assert packet[1:5] == b"\x01\x02\x03\x04"
    assert packet[5:13] == b"\x00\x00\x00\x01\x00\x00\x00\x02"
    header = parse_header(packet)
    assert header.frame_id == 0x01020304
    assert header.source_timestamp_ms == 0x0000000100000002


def test_rejects_malformed_packets() -> None:
    jpeg = make_jpeg()
    with pytest.raises(FrameDecodeError) as exc:
        parse_header(b"\x01\x00")
    assert exc.value.code == "header_truncated"
    bad_version = bytes([2]) + pack_frame_packet(1, 0, jpeg)[1:]
    with pytest.raises(FrameDecodeError) as exc:
        parse_frame_packet(bad_version, max_frame_bytes=100000, max_width=100, max_height=100)
    assert exc.value.code == "unsupported_version"
    with pytest.raises(FrameDecodeError) as exc:
        parse_frame_packet(
            pack_frame_packet(1, 0, b"not-a-jpeg"),
            max_frame_bytes=100000,
            max_width=100,
            max_height=100,
        )
    assert exc.value.code == "invalid_jpeg"
    with pytest.raises(FrameDecodeError) as exc:
        parse_frame_packet(
            pack_frame_packet(1, 0, jpeg),
            max_frame_bytes=100,
            max_width=1920,
            max_height=1080,
        )
    assert exc.value.code == "frame_too_large"
    with pytest.raises(FrameDecodeError) as exc:
        parse_frame_packet(
            pack_frame_packet(1, 0, jpeg),
            max_frame_bytes=100000,
            max_width=200,
            max_height=100,
        )
    assert exc.value.code == "invalid_dimensions"
    with pytest.raises(FrameDecodeError) as exc:
        parse_frame_packet(
            pack_frame_packet(1, 0, b""),
            max_frame_bytes=100000,
            max_width=1920,
            max_height=1080,
        )
    assert exc.value.code == "empty_payload"


def test_decompression_bomb_header_rejected_before_full_decode() -> None:
    # Tiny PNG masquerading in JPEG header should be rejected; PNG magic not JPEG.
    with pytest.raises(FrameDecodeError) as exc:
        decode_jpeg_bounded(b"\x89PNG\r\n\x1a\n" + b"0" * 50, max_width=100, max_height=100)
    assert exc.value.code == "invalid_jpeg"
