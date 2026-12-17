"""Capabilities and approved model registry routes."""

from __future__ import annotations

from fastapi import APIRouter

from objectlens.api.deps import AuthDep, SettingsDep
from objectlens.vision.registry import probe_capabilities

router = APIRouter(tags=["capabilities"])


@router.get("/capabilities")
async def capabilities(auth: AuthDep, settings: SettingsDep) -> dict[str, object]:
    del auth
    return probe_capabilities(settings)


@router.get("/models")
async def models(auth: AuthDep, settings: SettingsDep) -> dict[str, object]:
    del auth
    caps = probe_capabilities(settings)
    return {
        "models": caps["models"],
        "manifest_error": caps["manifest_error"],
        "license_profile": "AGPL-3.0-or-later",
    }
