"""Normalized polygon zones, finite tripwires and event state machine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from objectlens.domain.enums import Direction, EventType, ZoneKind
from objectlens.domain.models import BBox, Detection, ZoneEventModel

Point = tuple[float, float]

_EPS = 1e-9


def _is_finite_point(p: Point) -> bool:
    return math.isfinite(p[0]) and math.isfinite(p[1])


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, c: Point) -> bool:
    return (
        min(a[0], b[0]) - _EPS <= c[0] <= max(a[0], b[0]) + _EPS
        and min(a[1], b[1]) - _EPS <= c[1] <= max(a[1], b[1]) + _EPS
    )


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Return True when two finite closed line segments intersect (including touching)."""
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    if ((d1 > _EPS and d2 < -_EPS) or (d1 < -_EPS and d2 > _EPS)) and (
        (d3 > _EPS and d4 < -_EPS) or (d3 < -_EPS and d4 > _EPS)
    ):
        return True
    if abs(d1) <= _EPS and _on_segment(q1, q2, p1):
        return True
    if abs(d2) <= _EPS and _on_segment(q1, q2, p2):
        return True
    if abs(d3) <= _EPS and _on_segment(p1, p2, q1):
        return True
    return bool(abs(d4) <= _EPS and _on_segment(p1, p2, q2))


def polygon_area(points: list[Point]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def validate_polygon(points: list[Point]) -> list[Point]:
    if not 3 <= len(points) <= 32:
        raise ValueError("polygon must have between 3 and 32 points")
    for p in points:
        if len(p) != 2 or not _is_finite_point(p):
            raise ValueError("polygon points must be finite pairs")
        if not (0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0):
            raise ValueError("polygon points must be normalized to [0, 1]")
    if polygon_area(points) <= 1e-6:
        raise ValueError("polygon must have non-zero area")
    n = len(points)
    for i in range(n):
        a1, a2 = points[i], points[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = points[j], points[(j + 1) % n]
            if segments_intersect(a1, a2, b1, b2):
                raise ValueError("polygon must not self-intersect")
    return points


def validate_tripwire(points: list[Point]) -> list[Point]:
    if len(points) != 2:
        raise ValueError("tripwire requires exactly 2 points")
    for p in points:
        if len(p) != 2 or not _is_finite_point(p):
            raise ValueError("tripwire points must be finite pairs")
        if not (0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0):
            raise ValueError("tripwire points must be normalized to [0, 1]")
    if math.dist(points[0], points[1]) <= 1e-4:
        raise ValueError("tripwire endpoints must be distinct")
    return points


def point_in_polygon(point: Point, polygon: list[Point]) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def line_side(point: Point, p1: Point, p2: Point) -> int:
    """Return sign of cross(p2-p1, point-p1): -1, 0 or +1."""
    value = (p2[0] - p1[0]) * (point[1] - p1[1]) - (p2[1] - p1[1]) * (point[0] - p1[0])
    if value > 1e-8:
        return 1
    if value < -1e-8:
        return -1
    return 0


@dataclass(frozen=True)
class ZoneDefinition:
    zone_key: str
    revision: int
    kind: ZoneKind
    name: str
    points: tuple[Point, ...]
    direction: Direction = Direction.BOTH
    active: bool = True
    min_confidence: float = 0.0

    @classmethod
    def create(
        cls,
        *,
        zone_key: str,
        revision: int,
        kind: ZoneKind,
        name: str,
        points: list[Point],
        direction: str = "both",
        active: bool = True,
        min_confidence: float = 0.0,
    ) -> ZoneDefinition:
        if kind == ZoneKind.ZONE:
            validated = validate_polygon(points)
            dir_value = Direction.BOTH
        else:
            validated = validate_tripwire(points)
            try:
                dir_value = Direction(direction)
            except ValueError as exc:
                raise ValueError("invalid tripwire direction") from exc
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be within [0, 1]")
        return cls(
            zone_key=zone_key,
            revision=revision,
            kind=kind,
            name=name,
            points=tuple(validated),
            direction=dir_value,
            active=active,
            min_confidence=min_confidence,
        )


@dataclass
class ZoneEngineConfig:
    anchor: Literal["bottom_center", "center"] = "bottom_center"
    hysteresis_frames: int = 2
    cooldown_ms: int = 1000
    min_track_age: int = 1
    min_confidence: float = 0.0
    track_timeout_ms: int = 2000
    emit_initial_entry: bool = False
    dwell_event_threshold_ms: int = 1000

    def __post_init__(self) -> None:
        if self.hysteresis_frames < 1:
            raise ValueError("hysteresis_frames must be >= 1")
        if self.cooldown_ms < 0 or self.track_timeout_ms <= 0:
            raise ValueError("invalid timing configuration")


@dataclass
class _TrackZoneState:
    inside: bool = False
    pending_inside: bool | None = None
    streak: int = 0
    pending_since_ms: int = 0
    dwell_start_ms: int | None = None
    last_seen_ms: int = 0
    last_emit_ms: dict[str, int] = field(default_factory=dict)
    occurrences: dict[str, int] = field(default_factory=dict)
    initialized: bool = False
    prev_anchor: Point | None = None
    prev_side: int = 0
    last_confirmed_anchor: Point | None = None
    last_detection: Detection | None = None


class ZoneEngine:
    """Deterministic zone/tripwire state machine with hysteresis and debounce."""

    def __init__(
        self,
        zones: list[ZoneDefinition],
        config: ZoneEngineConfig | None = None,
        *,
        epoch: int = 1,
    ) -> None:
        self.config = config or ZoneEngineConfig()
        self.epoch = epoch
        self.zones: dict[str, ZoneDefinition] = {z.zone_key: z for z in zones if z.active}
        self._states: dict[tuple[str, str], _TrackZoneState] = {}
        self._sequence = 0

    def current_zones(self) -> list[ZoneDefinition]:
        return list(self.zones.values())

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _event_key(self, state: _TrackZoneState, zone: ZoneDefinition, track_id: str, event_type: str) -> str:
        occurrence = state.occurrences.get(event_type, 0) + 1
        state.occurrences[event_type] = occurrence
        return f"e{self.epoch}:{zone.zone_key}:r{zone.revision}:{track_id}:{event_type}:{occurrence}"

    def _can_emit(self, state: _TrackZoneState, event_type: str, timestamp_ms: int) -> bool:
        last = state.last_emit_ms.get(event_type)
        if last is not None and timestamp_ms - last < self.config.cooldown_ms:
            return False
        state.last_emit_ms[event_type] = timestamp_ms
        return True

    def _make_event(
        self,
        *,
        state: _TrackZoneState,
        zone: ZoneDefinition,
        detection: Detection,
        event_type: EventType,
        timestamp_ms: int,
        dwell_ms: int | None = None,
        direction: str | None = None,
        reason: str | None = None,
        payload: dict[str, object] | None = None,
    ) -> ZoneEventModel:
        event_key = self._event_key(state, zone, detection.track_id or "0", event_type.value)
        sequence = self._next_sequence()
        return ZoneEventModel(
            event_key=event_key,
            event_type=event_type.value,
            zone_key=zone.zone_key,
            zone_revision=zone.revision,
            zone_kind=zone.kind.value,
            track_id=detection.track_id or "0",
            class_id=detection.class_id,
            label=detection.label,
            confidence=detection.confidence,
            timestamp_ms=timestamp_ms,
            dwell_ms=dwell_ms,
            direction=direction,
            reason=reason,
            sequence=sequence,
            payload=payload or {},
        )

    def update(self, detections: list[Detection], timestamp_ms: int) -> list[ZoneEventModel]:
        """Advance all zones with the current frame's tracked detections."""
        events: list[ZoneEventModel] = []
        seen: set[str] = set()
        tracked = [d for d in detections if d.track_id is not None]
        for det in tracked:
            if det.confidence < self.config.min_confidence:
                continue
            track_id = det.track_id or "0"
            seen.add(track_id)
            anchor = det.bbox.anchor(self.config.anchor)
            for zone in self.zones.values():
                if det.confidence < zone.min_confidence:
                    continue
                key = (track_id, zone.zone_key)
                state = self._states.setdefault(key, _TrackZoneState())
                state.last_seen_ms = timestamp_ms
                state.last_detection = det
                if zone.kind == ZoneKind.ZONE:
                    events.extend(self._update_zone(state, zone, det, anchor, timestamp_ms))
                else:
                    events.extend(self._update_tripwire(state, zone, det, anchor, timestamp_ms))
        events.extend(self.expire_stale(timestamp_ms, seen))
        return events

    def _update_zone(
        self,
        state: _TrackZoneState,
        zone: ZoneDefinition,
        det: Detection,
        anchor: Point,
        timestamp_ms: int,
    ) -> list[ZoneEventModel]:
        events: list[ZoneEventModel] = []
        raw_inside = point_in_polygon(anchor, list(zone.points))
        if not state.initialized:
            state.initialized = True
            state.inside = raw_inside
            state.pending_inside = None
            state.streak = 0
            if raw_inside:
                state.dwell_start_ms = timestamp_ms
                if (
                    self.config.emit_initial_entry
                    and det.track_age >= self.config.min_track_age
                    and self._can_emit(state, EventType.ZONE_ENTER.value, timestamp_ms)
                ):
                    events.append(
                        self._make_event(
                            state=state,
                            zone=zone,
                            detection=det,
                            event_type=EventType.ZONE_ENTER,
                            timestamp_ms=timestamp_ms,
                            reason="initial",
                        )
                    )
            return events

        if raw_inside == state.inside:
            state.pending_inside = None
            state.streak = 0
            if state.inside and state.dwell_start_ms is None:
                state.dwell_start_ms = timestamp_ms
            return events

        if state.pending_inside != raw_inside:
            state.pending_inside = raw_inside
            state.streak = 1
            state.pending_since_ms = timestamp_ms
        else:
            state.streak += 1

        if state.streak < self.config.hysteresis_frames:
            return events

        state.pending_inside = None
        state.streak = 0
        if raw_inside:
            state.inside = True
            state.dwell_start_ms = state.pending_since_ms or timestamp_ms
            if det.track_age < self.config.min_track_age:
                return events
            if self._can_emit(state, EventType.ZONE_ENTER.value, timestamp_ms):
                events.append(
                    self._make_event(
                        state=state,
                        zone=zone,
                        detection=det,
                        event_type=EventType.ZONE_ENTER,
                        timestamp_ms=timestamp_ms,
                    )
                )
        else:
            state.inside = False
            start = state.dwell_start_ms if state.dwell_start_ms is not None else timestamp_ms
            dwell_ms = max(0, timestamp_ms - start)
            state.dwell_start_ms = None
            if det.track_age < self.config.min_track_age:
                return events
            if self._can_emit(state, EventType.ZONE_EXIT.value, timestamp_ms):
                events.append(
                    self._make_event(
                        state=state,
                        zone=zone,
                        detection=det,
                        event_type=EventType.ZONE_EXIT,
                        timestamp_ms=timestamp_ms,
                        dwell_ms=dwell_ms,
                    )
                )
            if (
                self.config.dwell_event_threshold_ms > 0
                and dwell_ms >= self.config.dwell_event_threshold_ms
                and self._can_emit(state, EventType.DWELL.value, timestamp_ms)
            ):
                events.append(
                    self._make_event(
                        state=state,
                        zone=zone,
                        detection=det,
                        event_type=EventType.DWELL,
                        timestamp_ms=timestamp_ms,
                        dwell_ms=dwell_ms,
                    )
                )
        return events

    def _update_tripwire(
        self,
        state: _TrackZoneState,
        zone: ZoneDefinition,
        det: Detection,
        anchor: Point,
        timestamp_ms: int,
    ) -> list[ZoneEventModel]:
        events: list[ZoneEventModel] = []
        p1, p2 = zone.points[0], zone.points[1]
        side = line_side(anchor, p1, p2)
        if det.track_age < self.config.min_track_age:
            state.prev_anchor = anchor
            if side != 0:
                state.prev_side = side
            return events

        if state.prev_anchor is not None and state.prev_side != 0:
            crossed = (
                side != 0 and side != state.prev_side and segments_intersect(state.prev_anchor, anchor, p1, p2)
            )
            if crossed:
                direction = "neg_to_pos" if state.prev_side < 0 < side else "pos_to_neg"
                allowed = zone.direction == Direction.BOTH or zone.direction.value == direction
                if allowed and self._can_emit(state, EventType.LINE_CROSS.value, timestamp_ms):
                    events.append(
                        self._make_event(
                            state=state,
                            zone=zone,
                            detection=det,
                            event_type=EventType.LINE_CROSS,
                            timestamp_ms=timestamp_ms,
                            direction=direction,
                            payload={
                                "from_side": state.prev_side,
                                "to_side": side,
                                "from_point": list(state.prev_anchor),
                                "to_point": list(anchor),
                            },
                        )
                    )
        state.prev_anchor = anchor
        if side != 0:
            state.prev_side = side
        return events

    def expire_stale(self, timestamp_ms: int, seen_track_ids: set[str] | None = None) -> list[ZoneEventModel]:
        """Emit explicit lost-track exits and prune inactive track state."""
        if seen_track_ids is None:
            seen_track_ids = set()
        events: list[ZoneEventModel] = []
        stale_keys: list[tuple[str, str]] = []
        for (track_id, zone_key), state in self._states.items():
            if track_id in seen_track_ids:
                continue
            zone = self.zones.get(zone_key)
            if zone is None:
                continue
            age = timestamp_ms - state.last_seen_ms
            if age <= self.config.track_timeout_ms:
                continue
            if zone.kind == ZoneKind.ZONE and state.inside and zone.revision > 0:
                start = state.dwell_start_ms if state.dwell_start_ms is not None else state.last_seen_ms
                dwell_ms = max(0, timestamp_ms - start)
                last_det = state.last_detection or Detection(
                    class_id=0,
                    label="unknown",
                    confidence=0.0,
                    bbox=BBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0),
                    track_id=track_id,
                )
                if self._can_emit(state, EventType.ZONE_EXIT.value, timestamp_ms):
                    events.append(
                        self._make_event(
                            state=state,
                            zone=zone,
                            detection=last_det,
                            event_type=EventType.ZONE_EXIT,
                            timestamp_ms=timestamp_ms,
                            dwell_ms=dwell_ms,
                            reason="track_lost",
                        )
                    )
                state.inside = False
                state.dwell_start_ms = None
            stale_keys.append((track_id, zone_key))
        for key in stale_keys:
            self._states.pop(key, None)
        return events

    def reset(self) -> None:
        self._states.clear()
        self._sequence = 0
