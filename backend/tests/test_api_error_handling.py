from io import BytesIO
import asyncio

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.services.face_detection import FaceDetectionError
from backend.services.face_detection import FaceObservation


def encoded_image():
    stream = BytesIO()
    Image.new("RGB", (80, 60), (100, 120, 140)).save(stream, format="PNG")
    return stream.getvalue()


def fake_face():
    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    points[33] = (0.35, 0.35, 0.0)
    points[263] = (0.65, 0.35, 0.0)
    points[152] = (0.5, 0.75, 0.0)
    return FaceObservation(
        (10, 8, 70, 55),
        (0.125, 0.1333, 0.875, 0.9167),
        points,
        np.zeros((160, 160, 3), dtype=np.uint8),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )


def run_inline(function, *args, **kwargs):
    async def invoke():
        return function(*args, **kwargs)

    return asyncio.run(invoke())


def test_face_detector_internal_error_is_not_returned_to_client(monkeypatch):
    def fail(_image):
        raise FaceDetectionError("cannot load /private/models/face.task")

    monkeypatch.setattr(main, "detect_faces", fail)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    client = TestClient(main.app)
    response = client.post("/api/face/detect", files={"file": ("image.png", encoded_image(), "image/png")})

    assert response.status_code == 503
    assert response.json()["detail"] == "Face detection is temporarily unavailable."
    assert "/private/models" not in response.text


def test_protection_internal_error_is_logged_but_sanitized(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda _image: [fake_face()])
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)

    def fail(*_args, **_kwargs):
        raise RuntimeError("sensitive inference detail at /private/runtime")

    monkeypatch.setattr(main, "protect_image", fail)
    client = TestClient(main.app, raise_server_exceptions=False)
    response = client.post("/api/face/protect", files={"file": ("image.png", encoded_image(), "image/png")})

    assert response.status_code == 500
    assert response.json()["detail"] == "Protection inference failed. Please try again."
    assert "sensitive inference detail" not in response.text
    assert "/private/runtime" not in response.text
