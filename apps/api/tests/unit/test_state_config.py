from __future__ import annotations

import pytest
from pydantic import ValidationError

from objectlens.core.config import Settings
from objectlens.domain.enums import (
    JobStatus,
    SessionStatus,
    can_transition_job,
    can_transition_session,
)
from objectlens.domain.session_config import SessionConfig, TrackerSettings
from objectlens.vision.tracker import TrackerConfig


def test_session_and_job_state_transitions() -> None:
    assert can_transition_session(SessionStatus.CREATED, SessionStatus.STARTING)
    assert can_transition_session(SessionStatus.STARTING, SessionStatus.ACTIVE)
    assert can_transition_session(SessionStatus.ACTIVE, SessionStatus.STOPPING)
    assert can_transition_session(SessionStatus.STOPPING, SessionStatus.STOPPED)
    assert can_transition_session(SessionStatus.STOPPED, SessionStatus.STARTING)
    assert can_transition_session(SessionStatus.ACTIVE, SessionStatus.ERROR)
    assert can_transition_session(SessionStatus.ACTIVE, SessionStatus.EXPIRED)
    assert not can_transition_session(SessionStatus.CREATED, SessionStatus.ACTIVE)
    assert not can_transition_session(SessionStatus.EXPIRED, SessionStatus.STARTING)
    assert not can_transition_session(SessionStatus.STOPPED, SessionStatus.ACTIVE)

    assert can_transition_job(JobStatus.QUEUED, JobStatus.RUNNING)
    assert can_transition_job(JobStatus.RUNNING, JobStatus.SUCCEEDED)
    assert can_transition_job(JobStatus.RUNNING, JobStatus.CANCELED)
    assert can_transition_job(JobStatus.RUNNING, JobStatus.FAILED)
    assert not can_transition_job(JobStatus.SUCCEEDED, JobStatus.RUNNING)
    assert not can_transition_job(JobStatus.FAILED, JobStatus.CANCELED)
    assert not can_transition_job(JobStatus.QUEUED, JobStatus.SUCCEEDED)


def test_session_config_validation_and_adapters() -> None:
    cfg = SessionConfig(confidence=0.4, input_size=640, classes=[5, 2, 5], target_fps=8)
    assert cfg.classes == [2, 5]
    det = cfg.to_detector_config()
    assert det.confidence == 0.4 and det.classes == (2, 5)
    tracker = cfg.to_tracker_config()
    assert tracker.high_threshold == 0.5
    with pytest.raises(ValidationError):
        SessionConfig(confidence=1.5)
    with pytest.raises(ValidationError):
        SessionConfig(input_size=641)
    with pytest.raises(ValidationError):
        SessionConfig(orientation=45)
    with pytest.raises(ValidationError):
        SessionConfig(classes=[-1])
    with pytest.raises(ValidationError):
        TrackerSettings(high_threshold=0.3, low_threshold=0.5)
    with pytest.raises(ValueError):
        TrackerConfig(high_threshold=0.2, low_threshold=0.5)
    with pytest.raises(ValueError):
        TrackerConfig(match_threshold=0)
    with pytest.raises(ValueError):
        TrackerConfig(track_buffer=0)


def test_settings_validation() -> None:
    settings = Settings(
        app_env="test",
        allowed_origins="http://localhost:3000, https://example.local",
        session_secret="a" * 32,
        api_port=8000,
    )
    assert settings.origins == ["http://localhost:3000", "https://example.local"]
    with pytest.raises(ValidationError):
        Settings(app_env="production", session_secret="")
    with pytest.raises(ValidationError):
        Settings(app_env="test", session_secret="short")
    with pytest.raises(ValidationError):
        Settings(app_env="test", allowed_origins="localhost:3000")
    with pytest.raises(ValidationError):
        Settings(app_env="test", max_live_sessions=0)
    with pytest.raises(ValidationError):
        Settings(app_env="test", max_frame_width=10000, max_frame_height=1000)
