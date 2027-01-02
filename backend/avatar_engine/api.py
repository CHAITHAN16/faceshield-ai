"""HTTP lifecycle and browser-rendered frame endpoints for the avatar engine."""

from __future__ import annotations

import logging
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.avatar_engine.capture import CameraSettings
from backend.avatar_engine.runtime import AvatarRuntime
from backend.avatar_engine.virtual_camera import VirtualCameraError, VirtualCameraOutput

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/avatar", tags=["avatar engine"])
runtime = AvatarRuntime()
virtual_camera = VirtualCameraOutput()


class AvatarStartRequest(BaseModel):
    device: str = "/dev/video0"
    width: int = Field(default=640, ge=1, le=4096)
    height: int = Field(default=480, ge=1, le=4096)
    fps: int = Field(default=30, ge=1, le=120)


@router.get("/status")
def avatar_status():
    return runtime.status()


@router.get("/state")
def avatar_state():
    return {"tracking": runtime.snapshot(), "runtime": runtime.status()}


@router.post("/start")
async def start_avatar(request: AvatarStartRequest):
    try:
        settings = CameraSettings(request.device, request.width, request.height, request.fps).validate()
        return await run_in_threadpool(runtime.start, settings)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Avatar tracking could not start")
        raise HTTPException(status_code=503, detail="Avatar tracking could not start. Check camera and model readiness.") from exc


@router.post("/stop")
async def stop_avatar():
    camera = await run_in_threadpool(virtual_camera.stop)
    tracking = await run_in_threadpool(runtime.stop)
    return {"tracking": tracking, "virtual_camera": camera}


@router.get("/virtual-camera/status")
def virtual_camera_status():
    return virtual_camera.status()


@router.post("/virtual-camera/start")
async def start_virtual_camera():
    try:
        return await run_in_threadpool(virtual_camera.start)
    except (VirtualCameraError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/virtual-camera/stop")
async def stop_virtual_camera():
    return await run_in_threadpool(virtual_camera.stop)


@router.post("/virtual-camera/frame")
async def submit_avatar_frame(
    request: Request,
    x_frame_timestamp_ms: float = Header(..., alias="X-Frame-Timestamp-Ms"),
    x_dropped_frames: int = Header(default=0, alias="X-Dropped-Frames"),
    x_canvas_capture_ms: float = Header(default=0.0, alias="X-Canvas-Capture-Ms"),
    x_jpeg_encode_ms: float = Header(default=0.0, alias="X-Jpeg-Encode-Ms"),
    x_previous_upload_rtt_ms: float = Header(default=0.0, alias="X-Previous-Upload-Rtt-Ms"),
    x_canvas_capture_fps: float = Header(default=0.0, alias="X-Canvas-Capture-Fps"),
):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "image/jpeg":
        raise HTTPException(status_code=415, detail="Virtual-camera frames must use image/jpeg.")
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Rendered frame exceeds the 8 MiB limit.")
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > 8 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Rendered frame exceeds the 8 MiB limit.")
    try:
        return await run_in_threadpool(
            virtual_camera.submit_jpeg,
            bytes(payload), x_frame_timestamp_ms, x_dropped_frames,
            canvas_capture_ms=x_canvas_capture_ms,
            jpeg_encode_ms=x_jpeg_encode_ms,
            previous_upload_rtt_ms=x_previous_upload_rtt_ms,
            canvas_capture_fps=x_canvas_capture_fps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VirtualCameraError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
