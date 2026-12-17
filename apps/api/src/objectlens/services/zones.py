"""Immutable zone/tripwire revisions backed by validated geometry."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from objectlens.core.errors import ConflictError, NotFoundError, ValidationAppError
from objectlens.domain.enums import Direction, ZoneKind
from objectlens.domain.geometry import Point, ZoneDefinition
from objectlens.persistence.models import VisionSession, Zone


def _row_to_definition(row: Zone) -> ZoneDefinition:
    geometry = row.geometry if isinstance(row.geometry, dict) else {}
    raw_points = geometry.get("points", [])
    points: list[Point] = [(float(p[0]), float(p[1])) for p in raw_points]
    return ZoneDefinition.create(
        zone_key=str(row.zone_key),
        revision=row.revision,
        kind=ZoneKind(row.kind),
        name=row.name,
        points=points,
        direction=row.direction,
        active=row.active,
        min_confidence=row.min_confidence,
    )


async def list_zones(db: AsyncSession, session_id: uuid.UUID, *, include_inactive: bool = False) -> list[Zone]:
    result = await db.execute(
        select(Zone).where(Zone.session_id == session_id).order_by(Zone.zone_key, Zone.revision.desc())
    )
    rows = list(result.scalars().all())
    latest: dict[uuid.UUID, Zone] = {}
    for row in rows:
        latest.setdefault(row.zone_key, row)
    items = list(latest.values())
    if not include_inactive:
        items = [z for z in items if z.active]
    items.sort(key=lambda z: (z.created_at, str(z.zone_key)))
    return items


async def active_zone_definitions(db: AsyncSession, session_id: uuid.UUID) -> list[ZoneDefinition]:
    rows = await list_zones(db, session_id, include_inactive=False)
    return [_row_to_definition(row) for row in rows]


async def _latest_for_key(db: AsyncSession, session_id: uuid.UUID, zone_key: uuid.UUID) -> Zone | None:
    result = await db.execute(
        select(Zone)
        .where(Zone.session_id == session_id, Zone.zone_key == zone_key)
        .order_by(Zone.revision.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def create_zone(
    db: AsyncSession,
    session: VisionSession,
    *,
    kind: str,
    name: str,
    points: list[list[float]],
    direction: str = Direction.BOTH.value,
    min_confidence: float = 0.0,
) -> Zone:
    try:
        parsed_points: list[Point] = [(float(p[0]), float(p[1])) for p in points]
        # Validate via domain geometry before persisting.
        definition = ZoneDefinition.create(
            zone_key=str(uuid.uuid4()),
            revision=1,
            kind=ZoneKind(kind),
            name=name.strip()[:120] or "Zone",
            points=parsed_points,
            direction=direction,
            min_confidence=min_confidence,
        )
    except ValueError as exc:
        raise ValidationAppError(str(exc)) from exc
    row = Zone(
        zone_key=uuid.UUID(definition.zone_key),
        session_id=session.id,
        revision=1,
        kind=definition.kind.value,
        name=definition.name,
        geometry={"points": [list(p) for p in definition.points]},
        direction=definition.direction.value,
        active=True,
        min_confidence=definition.min_confidence,
    )
    db.add(row)
    await db.flush()
    return row


async def revise_zone(
    db: AsyncSession,
    session: VisionSession,
    zone_key: uuid.UUID,
    *,
    expected_revision: int,
    name: str | None = None,
    points: list[list[float]] | None = None,
    direction: str | None = None,
    active: bool | None = None,
    min_confidence: float | None = None,
) -> Zone:
    latest = await _latest_for_key(db, session.id, zone_key)
    if latest is None:
        raise NotFoundError("Zone not found")
    if latest.revision != expected_revision:
        raise ConflictError("Zone revision conflict", code="zone_revision_conflict")
    current_def = _row_to_definition(latest)
    new_points = [(float(p[0]), float(p[1])) for p in points] if points is not None else list(current_def.points)
    try:
        new_def = ZoneDefinition.create(
            zone_key=str(zone_key),
            revision=latest.revision + 1,
            kind=ZoneKind(latest.kind),
            name=(name if name is not None else latest.name).strip()[:120] or latest.name,
            points=new_points,
            direction=direction if direction is not None else latest.direction,
            active=active if active is not None else latest.active,
            min_confidence=(min_confidence if min_confidence is not None else latest.min_confidence),
        )
    except ValueError as exc:
        raise ValidationAppError(str(exc)) from exc
    row = Zone(
        zone_key=zone_key,
        session_id=session.id,
        revision=new_def.revision,
        kind=new_def.kind.value,
        name=new_def.name,
        geometry={"points": [list(p) for p in new_def.points]},
        direction=new_def.direction.value,
        active=new_def.active,
        min_confidence=new_def.min_confidence,
    )
    db.add(row)
    await db.flush()
    return row


async def disable_zone(db: AsyncSession, session: VisionSession, zone_key: uuid.UUID) -> Zone:
    latest = await _latest_for_key(db, session.id, zone_key)
    if latest is None:
        raise NotFoundError("Zone not found")
    if not latest.active:
        return latest
    return await revise_zone(
        db,
        session,
        zone_key,
        expected_revision=latest.revision,
        active=False,
    )


def serialize_zone(row: Zone) -> dict[str, Any]:
    geometry = row.geometry if isinstance(row.geometry, dict) else {}
    return {
        "id": str(row.zone_key),
        "zone_key": str(row.zone_key),
        "session_id": str(row.session_id),
        "revision": row.revision,
        "kind": row.kind,
        "name": row.name,
        "points": geometry.get("points", []),
        "direction": row.direction,
        "active": row.active,
        "min_confidence": row.min_confidence,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def active_zone_definitions_sync(db: object, session_id: uuid.UUID) -> list[ZoneDefinition]:
    """Synchronous variant for worker processes."""
    from sqlalchemy.orm import Session

    assert isinstance(db, Session)
    rows = (
        db.execute(
            select(Zone)
            .where(Zone.session_id == session_id, Zone.active.is_(True))
            .order_by(Zone.zone_key, Zone.revision.desc())
        )
        .scalars()
        .all()
    )
    latest: dict[uuid.UUID, Zone] = {}
    for row in rows:
        latest.setdefault(row.zone_key, row)
    return [_row_to_definition(row) for row in latest.values() if row.active]
