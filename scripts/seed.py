#!/usr/bin/env python3
"""Seed a local development user with a generated password and a demo session."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from sqlalchemy import select  # noqa: E402

from objectlens.core.config import get_settings  # noqa: E402
from objectlens.core.security import generate_password, hash_password  # noqa: E402
from objectlens.domain.session_config import SessionConfig  # noqa: E402
from objectlens.persistence.db import sync_session  # noqa: E402
from objectlens.persistence.models import (  # noqa: E402
    SessionConfigRevision,
    User,
    VisionSession,
    Zone,
)


def seed() -> dict[str, str]:
    settings = get_settings()
    email = os.environ.get("SEED_EMAIL", "dev@objectlens.local").strip().lower()
    password = os.environ.get("SEED_PASSWORD") or generate_password(20)
    generated_user = False
    with sync_session(settings) as db:
        user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
        if user is None:
            user = User(
                id=uuid.uuid4(),
                email=email,
                password_hash=hash_password(password),
                display_name="Local developer",
                active=True,
            )
            db.add(user)
            db.flush()
            generated_user = True
        elif os.environ.get("SEED_PASSWORD"):
            user.password_hash = hash_password(password)
            db.flush()
        else:
            password = "(unchanged - existing user)"
        demo_session = db.execute(
            select(VisionSession).where(
                VisionSession.owner_id == user.id,
                VisionSession.name == "Seeded demo session",
            )
        ).scalar_one_or_none()
        session_id: str | None = None
        if demo_session is None:
            config = SessionConfig(confidence=0.4, input_size=640, target_fps=8.0)
            demo_session = VisionSession(
                id=uuid.uuid4(),
                owner_id=user.id,
                name="Seeded demo session",
                source_type="demo",
                transport="ws",
                mode="detect",
                status="CREATED",
                model_id="demo-synthetic",
                runtime="fake",
                device="cpu",
                config_revision=1,
                track_epoch=1,
            )
            db.add(demo_session)
            db.flush()
            db.add(
                SessionConfigRevision(
                    session_id=demo_session.id,
                    revision=1,
                    config=config.model_dump(mode="json"),
                )
            )
            db.add(
                Zone(
                    zone_key=uuid.uuid4(),
                    session_id=demo_session.id,
                    revision=1,
                    kind="zone",
                    name="Center monitoring zone",
                    geometry={"points": [[0.35, 0.25], [0.75, 0.25], [0.75, 0.75], [0.35, 0.75]]},
                    direction="both",
                    active=True,
                    min_confidence=0.0,
                )
            )
            db.add(
                Zone(
                    zone_key=uuid.uuid4(),
                    session_id=demo_session.id,
                    revision=1,
                    kind="tripwire",
                    name="Horizontal tripwire",
                    geometry={"points": [[0.1, 0.55], [0.9, 0.55]]},
                    direction="both",
                    active=True,
                    min_confidence=0.0,
                )
            )
            session_id = str(demo_session.id)
        print(
            f"Seed complete: email={email} password={password} "
            f"demo_session={session_id or demo_session.id} generated={generated_user}"
        )
        if generated_user:
            creds_path = settings.root / ".local" / "seed-credentials.txt"
            creds_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            creds_path.write_text(
                f"email={email}\npassword={password}\ndemo_session_id={demo_session.id}\n",
                encoding="utf-8",
            )
            os.chmod(creds_path, 0o600)
        return {
            "email": email,
            "password": password,
            "demo_session_id": str(demo_session.id),
            "generated": str(generated_user).lower(),
        }


if __name__ == "__main__":
    import json

    result = seed()
    print(json.dumps({k: v for k, v in result.items() if k != "password"}))
