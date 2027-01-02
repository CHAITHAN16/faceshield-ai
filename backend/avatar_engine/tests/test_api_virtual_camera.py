import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.avatar_engine import api
from backend.avatar_engine.virtual_camera import VirtualCameraError, VirtualCameraOutput


def jpeg_bytes(width=64, height=48, color=(10, 20, 30)):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = color
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


class FakeRuntime:
    def __init__(self):
        self.settings = None
        self.stopped = False

    def start(self, settings):
        self.settings = settings
        return {"state": "running", "active": True, "device": settings.device}

    def stop(self):
        self.stopped = True
        return {"state": "stopped", "active": False}

    def status(self):
        return {"state": "running", "active": True}

    def snapshot(self):
        return {"face_detected": False, "sequence": 0}


class FakeVirtualCamera:
    def __init__(self):
        self.submitted = []
        self.stopped = False

    def start(self):
        return {"state": "starting", "active": True}

    def stop(self):
        self.stopped = True
        return {"state": "stopped", "active": False}

    def status(self):
        return {"state": "stopped", "active": False}

    def submit_jpeg(self, payload, timestamp, drops, **metrics):
        self.submitted.append((payload, timestamp, drops, metrics))
        return {"accepted": True}


def client(monkeypatch):
    runtime = FakeRuntime()
    virtual = FakeVirtualCamera()
    monkeypatch.setattr(api, "runtime", runtime)
    monkeypatch.setattr(api, "virtual_camera", virtual)
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app), runtime, virtual


def test_tracking_start_status_state_and_stop_routes(monkeypatch):
    http, runtime, virtual = client(monkeypatch)
    response = http.post("/api/avatar/start", json={"device": "/dev/video2", "width": 800, "height": 600, "fps": 25})
    assert response.status_code == 200
    assert response.json()["state"] == "running"
    assert runtime.settings.device == "/dev/video2"
    assert http.get("/api/avatar/status").json()["active"]
    assert http.get("/api/avatar/state").json()["tracking"]["face_detected"] is False
    assert http.post("/api/avatar/stop").status_code == 200
    assert runtime.stopped and virtual.stopped


def test_tracking_start_rejects_invalid_camera_path(monkeypatch):
    http, _, _ = client(monkeypatch)
    response = http.post("/api/avatar/start", json={"device": "camera0"})
    assert response.status_code == 422


def test_virtual_camera_frame_endpoint_validates_content_and_tracks_metrics(monkeypatch):
    http, _, virtual = client(monkeypatch)
    headers = {
        "Content-Type": "image/jpeg",
        "X-Frame-Timestamp-Ms": str(time.time() * 1000),
        "X-Dropped-Frames": "2",
        "X-Canvas-Capture-Ms": "1.25",
        "X-Jpeg-Encode-Ms": "3.5",
        "X-Previous-Upload-Rtt-Ms": "8.5",
        "X-Canvas-Capture-Fps": "29.5",
    }
    response = http.post("/api/avatar/virtual-camera/frame", content=jpeg_bytes(), headers=headers)
    assert response.status_code == 200
    payload, _, drops, metrics = virtual.submitted[0]
    assert payload.startswith(b"\xff\xd8")
    assert drops == 2
    assert metrics == {
        "canvas_capture_ms": 1.25,
        "jpeg_encode_ms": 3.5,
        "previous_upload_rtt_ms": 8.5,
        "canvas_capture_fps": 29.5,
    }
    bad_type = http.post("/api/avatar/virtual-camera/frame", content=b"x", headers={**headers, "Content-Type": "image/png"})
    assert bad_type.status_code == 415


def test_virtual_camera_output_latest_frame_queue_and_pipeline(monkeypatch):
    output = VirtualCameraOutput("/dev/video10", width=64, height=48, fps=30)
    pipeline = output.pipeline()
    assert pipeline[0] == "gst-launch-1.0"
    assert "format=rgb" in pipeline
    assert "video/x-raw,format=YUY2,width=64,height=48,framerate=30/1" in pipeline
    assert pipeline[-2:] == ["device=/dev/video10", "sync=false"]
    output._active = True
    output.submit_jpeg(jpeg_bytes(color=(255, 0, 0)), time.time() * 1000)
    output.submit_jpeg(jpeg_bytes(color=(0, 255, 0)), time.time() * 1000, 1)
    frame, timestamp = output._queue.get_nowait()
    assert frame.shape == (48, 64, 3)
    assert timestamp > 0
    assert output.status()["dropped_frames"] == 2


def test_virtual_camera_requires_existing_device_and_gstreamer(monkeypatch):
    with pytest.raises(ValueError):
        VirtualCameraOutput("/dev/camera")
    output = VirtualCameraOutput("/dev/video10")
    monkeypatch.setattr("backend.avatar_engine.virtual_camera.Path.exists", lambda _path: False)
    with pytest.raises(VirtualCameraError, match="missing"):
        output.start()
