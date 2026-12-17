"""Bounded video upload, listing, job submission and deletion routes."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse

from objectlens.api.deps import AuthDep, CsrfAuthDep, DbDep, SettingsDep
from objectlens.api.schemas import JobCreateRequest
from objectlens.core.errors import NotFoundError, PayloadTooLargeError
from objectlens.services.jobs import create_offline_job, serialize_job
from objectlens.services.videos import (
    artifact_storage,
    delete_video_fully,
    get_owned_artifact,
    get_owned_video,
    list_video_artifacts,
    list_videos,
    serialize_artifact,
    serialize_video,
    store_video_upload,
)

router = APIRouter(tags=["videos"])


@router.post("/videos", status_code=201)
async def upload_video(
    request: Request,
    auth: CsrfAuthDep,
    db: DbDep,
    settings: SettingsDep,
    file: UploadFile = File(...),
    retention_hours: Annotated[int | None, Form(ge=1, le=8760)] = None,
) -> dict[str, object]:
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > settings.max_upload_bytes + 1_000_000:
        # Multipart overhead is bounded; reject obviously oversized requests early.
        raise PayloadTooLargeError("Upload exceeds configured size limit")
    video = await store_video_upload(
        db=db,
        owner_id=auth.user.id,
        fileobj=file.file,
        filename=file.filename,
        content_type=file.content_type,
        settings=settings,
        retention_hours=retention_hours,
    )
    await db.commit()
    await db.refresh(video)
    return serialize_video(video)


@router.get("/videos")
async def list_(
    auth: AuthDep,
    db: DbDep,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    videos, total = await list_videos(db, auth.user.id, limit=limit, offset=offset)
    return {"items": [serialize_video(v) for v in videos], "total": total, "limit": limit, "offset": offset}


@router.get("/videos/{video_id}")
async def get_one(video_id: uuid.UUID, auth: AuthDep, db: DbDep) -> dict[str, object]:
    video = await get_owned_video(db, video_id, auth.user.id)
    return serialize_video(video)


@router.post("/videos/{video_id}/jobs", status_code=201)
async def create_job(
    video_id: uuid.UUID,
    payload: JobCreateRequest,
    auth: CsrfAuthDep,
    db: DbDep,
    settings: SettingsDep,
) -> dict[str, object]:
    video = await get_owned_video(db, video_id, auth.user.id)
    job, session = await create_offline_job(
        db,
        owner_id=auth.user.id,
        video=video,
        settings=settings,
        model_id=payload.model_id,
        runtime=payload.runtime,
        device=payload.device,
        mode=payload.mode,
        config=payload.config,
        zones=[z.model_dump() for z in payload.zones],
        annotated_export=payload.annotated_export,
    )
    await db.commit()
    await db.refresh(job)
    out = serialize_job(job)
    out["session_id"] = str(session.id)
    return out


@router.get("/videos/{video_id}/artifacts")
async def artifacts(video_id: uuid.UUID, auth: AuthDep, db: DbDep) -> dict[str, object]:
    rows = await list_video_artifacts(db, video_id, auth.user.id)
    return {"items": [serialize_artifact(row) for row in rows]}


@router.delete("/videos/{video_id}")
async def delete_video(
    video_id: uuid.UUID,
    auth: CsrfAuthDep,
    db: DbDep,
    settings: SettingsDep,
) -> dict[str, object]:
    video = await get_owned_video(db, video_id, auth.user.id)
    counts = await delete_video_fully(db, video=video, settings=settings)
    await db.commit()
    return {"deleted": True, **counts}


@router.get("/artifacts/{artifact_id}/download")
async def download_artifact(
    artifact_id: uuid.UUID,
    auth: AuthDep,
    db: DbDep,
    settings: SettingsDep,
) -> FileResponse:
    artifact = await get_owned_artifact(db, artifact_id, auth.user.id)
    store = artifact_storage(settings)
    path = store.path_for(artifact.storage_key)
    if not path.is_file():
        raise NotFoundError("Artifact file is no longer available")
    extension = artifact.format.lower().replace("/", "")
    if extension not in {"json", "csv", "mp4"}:
        extension = "bin"
    filename = f"objectlens-{artifact.kind}-{artifact.id.hex[:8]}.{extension}"
    media_type = {
        "json": "application/json",
        "csv": "text/csv",
        "mp4": "video/mp4",
    }.get(extension, "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=filename)
