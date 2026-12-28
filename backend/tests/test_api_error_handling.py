import asyncio
from io import BytesIO

import numpy as np
from httpx2 import ASGITransport, AsyncClient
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


async def post(path, *, file_name="image.png", contents=None):
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        return await client.post(
            path,
            files={"file": (file_name, contents if contents is not None else encoded_image(), "image/png")},
        )


async def run_inline(function, *args, **kwargs):
    return function(*args, **kwargs)


def test_image_inspect_keeps_its_existing_response_contract():
    response = asyncio.run(post("/api/image/inspect"))

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert response.json()["format"] == "PNG"
    assert response.json()["width"] == 80
    assert response.json()["height"] == 60
    assert response.json()["protection_applied"] is False


def test_face_detection_keeps_its_existing_response_contract(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda _image: [fake_face()])
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post("/api/face/detect"))

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["face_count"] == 1
    assert response.json()["faces"][0]["alignment"]["success"] is True


def test_face_protection_keeps_its_existing_response_contract(monkeypatch):
    from backend.services.identity_protection import ProtectionResult

    metrics = {
        "facenet_cosine_similarity": 0.7,
        "psnr_db": 38.0,
        "ssim": 0.98,
        "perturbation": {
            "epsilon_max_pixel_values": 8.0,
            "measured_linf_pixel_values": 0,
            "mean_absolute_pixel_values": 0.0,
        },
        "processing_time_seconds": 0.2,
        "interpretation": "Research metrics only.",
    }
    monkeypatch.setattr(main, "detect_faces", lambda _image: [fake_face()])
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    monkeypatch.setattr(
        main,
        "protect_image",
        lambda image, faces, **_kwargs: ProtectionResult(image.copy(), metrics, len(faces)),
    )
    monkeypatch.setattr(
        main,
        "evaluate_arcface",
        lambda *_args, **_kwargs: {"cosine_similarity": 0.8},
    )

    response = asyncio.run(post("/api/face/protect"))

    assert response.status_code == 200
    payload = response.json()
    assert payload["protection_applied"] is True
    assert payload["face_count"] == 1
    assert payload["protected_image"]["base64"]
    assert payload["metrics"]["facenet_cosine_similarity"] == 0.7
    assert payload["metrics"]["arcface_cosine_similarity"] == 0.8


def test_face_detector_internal_error_is_not_returned_to_client(monkeypatch):
    def fail(_image):
        raise FaceDetectionError("cannot load /private/models/face.task")

    monkeypatch.setattr(main, "detect_faces", fail)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post("/api/face/detect"))

    assert response.status_code == 503
    assert response.json()["detail"] == "Face detection is temporarily unavailable."
    assert "/private/models" not in response.text


def test_protection_internal_error_is_logged_but_sanitized(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda _image: [fake_face()])
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)

    def fail(*_args, **_kwargs):
        raise RuntimeError("sensitive inference detail at /private/runtime")

    monkeypatch.setattr(main, "protect_image", fail)
    response = asyncio.run(post("/api/face/protect"))

    assert response.status_code == 500
    assert response.json()["detail"] == "Protection inference failed. Please try again."
    assert "sensitive inference detail" not in response.text
    assert "/private/runtime" not in response.text
