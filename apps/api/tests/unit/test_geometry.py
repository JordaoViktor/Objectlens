from __future__ import annotations

import pytest

from objectlens.domain.enums import Direction, EventType, ZoneKind
from objectlens.domain.geometry import (
    ZoneDefinition,
    ZoneEngine,
    ZoneEngineConfig,
    line_side,
    point_in_polygon,
    segments_intersect,
    validate_polygon,
    validate_tripwire,
)
from objectlens.domain.models import BBox, Detection


def det(track_id: str, cx: float, y2: float, *, conf: float = 0.9, age: int = 5, cls: int = 0) -> Detection:
    return Detection(
        class_id=cls,
        label="person" if cls == 0 else "car",
        confidence=conf,
        bbox=BBox(x_min=cx - 0.05, y_min=max(0.0, y2 - 0.15), x_max=cx + 0.05, y_max=y2),
        track_id=track_id,
        track_age=age,
    )


SQUARE = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]


def test_polygon_validation_rules() -> None:
    assert validate_polygon(SQUARE) == SQUARE
    with pytest.raises(ValueError):
        validate_polygon([(0.1, 0.1), (0.2, 0.2)])
    with pytest.raises(ValueError):
        validate_polygon([(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)])  # self-intersect
    with pytest.raises(ValueError):
        validate_polygon([(0.0, 0.0), (0.5, 0.0), (0.5, 0.0)])  # zero area
    with pytest.raises(ValueError):
        validate_polygon([(-0.1, 0.0), (0.5, 0.0), (0.5, 0.5)])
    with pytest.raises(ValueError):
        validate_polygon([(float("nan"), 0.0), (0.5, 0.0), (0.5, 0.5)])


def test_tripwire_validation_and_segment_intersection_is_finite() -> None:
    assert validate_tripwire([(0.5, 0.1), (0.5, 0.9)])
    with pytest.raises(ValueError):
        validate_tripwire([(0.5, 0.5), (0.5, 0.5)])
    with pytest.raises(ValueError):
        validate_tripwire([(0.5, 0.1), (0.5, 0.2), (0.5, 0.3)])
    # Crossing the infinite line but far outside the finite segment must not intersect.
    assert segments_intersect((0.45, 0.7), (0.55, 0.7), (0.5, 0.6), (0.5, 0.9))
    assert not segments_intersect((0.45, 0.1), (0.55, 0.1), (0.5, 0.6), (0.5, 0.9))


def test_point_in_polygon_and_line_side() -> None:
    assert point_in_polygon((0.5, 0.5), SQUARE)
    assert not point_in_polygon((0.1, 0.5), SQUARE)
    assert line_side((0.4, 0.5), (0.5, 0.1), (0.5, 0.9)) == 1
    assert line_side((0.6, 0.5), (0.5, 0.1), (0.5, 0.9)) == -1
    assert line_side((0.5, 0.5), (0.5, 0.1), (0.5, 0.9)) == 0


def test_zone_enter_exit_dwell_with_hysteresis_and_debounce() -> None:
    zone = ZoneDefinition.create(zone_key="z1", revision=1, kind=ZoneKind.ZONE, name="Center", points=SQUARE)
    engine = ZoneEngine(
        [zone],
        ZoneEngineConfig(hysteresis_frames=2, cooldown_ms=500, dwell_event_threshold_ms=500),
    )
    # Starts outside.
    assert engine.update([det("1", 0.1, 0.5)], 1000) == []
    # Enters: one observation is pending, second confirms entry.
    assert engine.update([det("1", 0.5, 0.5)], 1100) == []
    events = engine.update([det("1", 0.5, 0.5)], 1200)
    assert [e.event_type for e in events] == [EventType.ZONE_ENTER.value]
    # Bounces out for one frame only: no exit due to hysteresis.
    assert engine.update([det("1", 0.1, 0.5)], 1300) == []
    assert engine.update([det("1", 0.5, 0.5)], 1400) == []
    # Confirmed exit after 2 outside observations -> exit + dwell events with dwell time.
    assert engine.update([det("1", 0.1, 0.5)], 1500) == []
    events = engine.update([det("1", 0.1, 0.5)], 2000)
    types = [e.event_type for e in events]
    assert EventType.ZONE_EXIT.value in types
    assert EventType.DWELL.value in types
    exit_event = next(e for e in events if e.event_type == EventType.ZONE_EXIT.value)
    assert exit_event.dwell_ms == 900  # dwell starts at first raw inside observation (1100) -> exit confirmed 2000
    assert exit_event.event_key.startswith("e1:z1:r1:1:zone_exit:")
    # Re-entering inside cooldown is debounced for the suppressible event type only if within cooldown.
    # Moves inside quickly: entry should be allowed after cooldown window from last enter.
    engine2 = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1, cooldown_ms=5000, emit_initial_entry=False))
    engine2.update([det("2", 0.1, 0.5)], 0)
    assert [e.event_type for e in engine2.update([det("2", 0.5, 0.5)], 100)] == ["zone_enter"]
    # Exit is allowed because cooldown is tracked per event type (last enter was at 100).
    assert [e.event_type for e in engine2.update([det("2", 0.1, 0.5)], 200)] == ["zone_exit"]
    # Re-entering at 300 is suppressed by the enter cooldown window.
    assert engine2.update([det("2", 0.5, 0.5)], 300) == []


def test_initial_inside_is_not_counted_by_default() -> None:
    zone = ZoneDefinition.create(zone_key="z", revision=1, kind=ZoneKind.ZONE, name="Z", points=SQUARE)
    engine = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1))
    assert engine.update([det("1", 0.5, 0.5)], 1000) == []
    # Leaving emits exit + dwell, not enter.
    events = engine.update([det("1", 0.1, 0.5)], 1500)
    assert [e.event_type for e in events] == ["zone_exit"]
    # Policy override emits initial entry on appearance.
    engine2 = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1, emit_initial_entry=True))
    events2 = engine2.update([det("1", 0.5, 0.5)], 1000)
    assert [e.event_type for e in events2] == ["zone_enter"]
    assert events2[0].reason == "initial"


def test_bottom_center_vs_center_anchor() -> None:
    # Top strip zone; bbox center inside but bottom-center outside.
    poly = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)]
    zone = ZoneDefinition.create(zone_key="top", revision=1, kind=ZoneKind.ZONE, name="Top", points=poly)
    bottom = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1, anchor="bottom_center"))
    center = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1, anchor="center"))
    d = det("1", 0.5, 0.7)  # bbox y 0.55..0.70: center 0.625 outside top too -> adjust
    d2 = Detection(
        class_id=0,
        label="person",
        confidence=0.9,
        bbox=BBox(x_min=0.45, y_min=0.35, x_max=0.55, y_max=0.65),
        track_id="1",
        track_age=5,
    )
    # Use y range 0.3..0.6: center 0.45 inside the top strip, bottom 0.6 outside.
    d3 = Detection(
        class_id=0,
        label="person",
        confidence=0.9,
        bbox=BBox(x_min=0.45, y_min=0.3, x_max=0.55, y_max=0.6),
        track_id="2",
        track_age=5,
    )
    del d, d2
    bottom_events = bottom.update([d3], 100)
    center_events = center.update([d3], 100)
    assert bottom_events == []
    assert [e.event_type for e in center_events] == []  # initial inside is not counted
    # Next frame confirms via exit for bottom? bottom is outside from start; center stays inside.
    # More direct check: leave zone via anchor change by moving bbox; bottom anchor outside, center still inside.
    moving = Detection(
        class_id=0,
        label="person",
        confidence=0.9,
        bbox=BBox(x_min=0.45, y_min=0.35, x_max=0.55, y_max=0.62),
        track_id="3",
        track_age=5,
    )
    bottom2 = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1, anchor="bottom_center"))
    center2 = ZoneEngine([zone], ZoneEngineConfig(hysteresis_frames=1, anchor="center", emit_initial_entry=True))
    assert bottom2.update([moving], 100) == []
    assert [e.event_type for e in center2.update([moving], 100)] == ["zone_enter"]


def test_tripwire_crossing_requires_segment_intersection_and_direction() -> None:
    wire = ZoneDefinition.create(
        zone_key="w1",
        revision=2,
        kind=ZoneKind.TRIPWIRE,
        name="Gate",
        points=[(0.5, 0.1), (0.5, 0.9)],
        direction=Direction.BOTH.value,
    )
    engine = ZoneEngine([wire], ZoneEngineConfig(hysteresis_frames=1, cooldown_ms=100))
    assert engine.update([det("1", 0.4, 0.5)], 0) == []
    events = engine.update([det("1", 0.6, 0.5)], 100)
    assert len(events) == 1
    assert events[0].event_type == EventType.LINE_CROSS.value
    assert events[0].direction == "pos_to_neg"
    assert events[0].event_key == "e1:w1:r2:1:line_cross:1"
    # Repeated same side does not re-count.
    assert engine.update([det("1", 0.65, 0.5)], 200) == []
    # Cross back after cooldown.
    events = engine.update([det("1", 0.4, 0.5)], 300)
    assert len(events) == 1 and events[0].direction == "neg_to_pos"
    # Crossing infinite line outside finite segment (above y=0.1) is not counted.
    engine2 = ZoneEngine([wire], ZoneEngineConfig(hysteresis_frames=1))
    engine2.update([det("2", 0.4, 0.04)], 0)
    assert engine2.update([det("2", 0.6, 0.04)], 100) == []


def test_tripwire_direction_filter_and_cooldown() -> None:
    wire = ZoneDefinition.create(
        zone_key="w",
        revision=1,
        kind=ZoneKind.TRIPWIRE,
        name="One way",
        points=[(0.5, 0.1), (0.5, 0.9)],
        direction=Direction.NEG_TO_POS.value,
    )
    engine = ZoneEngine([wire], ZoneEngineConfig(hysteresis_frames=1))
    engine.update([det("1", 0.4, 0.5)], 0)
    # pos_to_neg direction is filtered out.
    assert engine.update([det("1", 0.6, 0.5)], 100) == []
    # Cross back neg_to_pos -> counted (prev side updated to -1).
    events = engine.update([det("1", 0.4, 0.5)], 200)
    assert len(events) == 1 and events[0].direction == "neg_to_pos"


def test_lost_track_emits_explicit_exit_and_confidence_age_gating() -> None:
    zone = ZoneDefinition.create(zone_key="z", revision=1, kind=ZoneKind.ZONE, name="Z", points=SQUARE)
    engine = ZoneEngine(
        [zone],
        ZoneEngineConfig(
            hysteresis_frames=1,
            track_timeout_ms=500,
            min_track_age=2,
            cooldown_ms=0,
            emit_initial_entry=True,
        ),
    )
    # Too young: initial entry gated.
    assert engine.update([det("1", 0.5, 0.5, age=1)], 1000) == []
    assert engine.update([det("1", 0.5, 0.5, age=2)], 1100) == []
    # Low confidence ignored.
    assert engine.update([det("1", 0.5, 0.5, age=3, conf=0.1)], 1200) == []
    # Force inside state via confirmed observation then lose the track.
    engine2 = ZoneEngine(
        [zone],
        ZoneEngineConfig(hysteresis_frames=1, track_timeout_ms=500, cooldown_ms=0, emit_initial_entry=True),
    )
    engine2.update([det("5", 0.5, 0.5)], 1000)
    assert engine2.update([det("5", 0.5, 0.5)], 1100) == []  # still inside
    events = engine2.update([], 1700)
    assert len(events) == 1
    assert events[0].event_type == "zone_exit"
    assert events[0].reason == "track_lost"
    assert events[0].track_id == "5"


def test_zone_engine_reset_and_inactive_zones() -> None:
    zone = ZoneDefinition.create(zone_key="z", revision=1, kind=ZoneKind.ZONE, name="Z", points=SQUARE)
    inactive = zone.__class__(
        zone_key="off", revision=1, kind=ZoneKind.ZONE, name="Off", points=tuple(SQUARE), active=False
    )
    engine = ZoneEngine([zone, inactive], ZoneEngineConfig(hysteresis_frames=1, emit_initial_entry=True))
    assert len(engine.current_zones()) == 1
    events = engine.update([det("1", 0.5, 0.5)], 10)
    assert events
    engine.reset()
    assert engine.update([det("1", 0.5, 0.5)], 20)[0].sequence == 1
