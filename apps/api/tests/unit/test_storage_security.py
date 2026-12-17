from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from objectlens.core.config import Settings, clear_settings_cache
from objectlens.core.security import (
    SlidingWindowRateLimiter,
    constant_time_equals,
    generate_password,
    generate_token,
    hash_password,
    hash_token,
    verify_password,
)
from objectlens.media.storage import PrivateStorage, StorageError
from objectlens.media.video import probe_video_ffprobe


def test_password_and_token_helpers() -> None:
    hashed = hash_password("correct horse battery staple")
    assert hashed.startswith("$argon2id$")
    assert verify_password("correct horse battery staple", hashed)
    assert not verify_password("wrong password", hashed)
    assert not verify_password("x", "not-a-hash")
    with pytest.raises(ValueError):
        hash_password("short")
    token = generate_token()
    assert len(token) > 30
    assert hash_token("secret", token) != hash_token("other", token)
    assert constant_time_equals("abc", "abc") and not constant_time_equals("abc", "abd")
    pwd = generate_password()
    assert len(pwd) == 20


def test_rate_limiter_window() -> None:
    limiter = SlidingWindowRateLimiter(max_events=2, window_seconds=60)
    assert limiter.check("k").allowed
    assert limiter.check("k").allowed
    denied = limiter.check("k")
    assert not denied.allowed
    assert denied.retry_after_seconds >= 1
    assert limiter.check("other").allowed


def test_private_storage_permissions_traversal_and_limits(tmp_path: Path) -> None:
    storage = PrivateStorage(tmp_path, subdir="files")
    key = storage.new_key("video", ".mp4")
    stored = storage.write_bytes(key, b"hello world")
    assert stored.size_bytes == 11
    assert stored.checksum_sha256
    mode = stat.S_IMODE(os.stat(stored.path).st_mode)
    assert mode == 0o600
    assert storage.exists(key)
    assert storage.open_read(key).read() == b"hello world"
    assert storage.checksum(key) == stored.checksum_sha256
    assert storage.delete(key)
    assert not storage.exists(key)
    with pytest.raises(StorageError):
        storage.write_bytes("../../escape.txt", b"x")
    with pytest.raises(StorageError):
        storage.path_for("/etc/passwd")
    with pytest.raises(StorageError):
        storage.write_stream(storage.new_key("x"), iter([b"12345", b"67890"]), max_bytes=6)
    # partial file should be cleaned up
    assert not list(Path(storage.base).rglob("*.part"))
    with pytest.raises(StorageError):
        storage.new_key("bad prefix!")
    with pytest.raises(StorageError):
        storage.new_key("ok", "no-dot")


def test_ffprobe_validation_rejects_bad_files(tmp_path: Path) -> None:
    settings = Settings(
        app_env="test",
        session_secret="b" * 32,
        max_upload_bytes=2048,
    )
    bogus = tmp_path / "bogus.mp4"
    bogus.write_bytes(b"not a video")
    from objectlens.core.errors import UnsupportedMediaError

    with pytest.raises(UnsupportedMediaError):
        probe_video_ffprobe(bogus, settings)
    fixture = Path(__file__).resolve().parents[4] / "datasets" / "fixtures" / "synthetic-demo.mp4"
    if fixture.is_file():
        probe = probe_video_ffprobe(fixture, settings)
        assert probe.width == 640 and probe.height == 360
        assert probe.duration_seconds == pytest.approx(3.0, abs=0.2)
        assert probe.codec == "h264"
    clear_settings_cache()
