"""Domain enums shared by services, persistence and API contracts."""

from __future__ import annotations

from enum import StrEnum


class SessionStatus(StrEnum):
    CREATED = "CREATED"
    STARTING = "STARTING"
    ACTIVE = "ACTIVE"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"
    EXPIRED = "EXPIRED"


class SourceType(StrEnum):
    LIVE = "live"
    VIDEO = "video"
    DEMO = "demo"


class Transport(StrEnum):
    WS = "ws"
    RTC = "webrtc"


class VisionMode(StrEnum):
    DETECT = "detect"
    POSE = "pose"
    HANDS = "hands"
    POSE_HANDS = "pose+hands"


class ZoneKind(StrEnum):
    ZONE = "zone"
    TRIPWIRE = "tripwire"


class EventType(StrEnum):
    ZONE_ENTER = "zone_enter"
    ZONE_EXIT = "zone_exit"
    DWELL = "dwell"
    LINE_CROSS = "line_cross"


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELED = "CANCELED"


class VideoStatus(StrEnum):
    UPLOADED = "UPLOADED"
    READY = "READY"
    REJECTED = "REJECTED"
    DELETED = "DELETED"


class BenchmarkStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class Direction(StrEnum):
    BOTH = "both"
    NEG_TO_POS = "neg_to_pos"
    POS_TO_NEG = "pos_to_neg"


LEGAL_SESSION_TRANSITIONS: dict[SessionStatus, set[SessionStatus]] = {
    SessionStatus.CREATED: {
        SessionStatus.STARTING,
        SessionStatus.STOPPED,
        SessionStatus.ERROR,
        SessionStatus.EXPIRED,
    },
    SessionStatus.STARTING: {
        SessionStatus.ACTIVE,
        SessionStatus.STOPPING,
        SessionStatus.STOPPED,
        SessionStatus.ERROR,
    },
    SessionStatus.ACTIVE: {
        SessionStatus.STOPPING,
        SessionStatus.STOPPED,
        SessionStatus.ERROR,
        SessionStatus.EXPIRED,
    },
    SessionStatus.STOPPING: {SessionStatus.STOPPED, SessionStatus.ERROR},
    SessionStatus.STOPPED: {SessionStatus.STARTING},
    SessionStatus.ERROR: {SessionStatus.STARTING, SessionStatus.STOPPED, SessionStatus.EXPIRED},
    SessionStatus.EXPIRED: set(),
}

LEGAL_JOB_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELED, JobStatus.FAILED},
    JobStatus.RUNNING: {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELED},
    JobStatus.SUCCEEDED: set(),
    JobStatus.FAILED: set(),
    JobStatus.CANCELED: set(),
}


def can_transition_session(current: SessionStatus, target: SessionStatus) -> bool:
    return target in LEGAL_SESSION_TRANSITIONS[current]


def can_transition_job(current: JobStatus, target: JobStatus) -> bool:
    return target in LEGAL_JOB_TRANSITIONS[current]
