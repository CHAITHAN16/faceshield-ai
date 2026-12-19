from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.services.face_detection import FaceObservation

client = TestClient(main.app)


def encoded_image(image_format="PNG", size=(80, 60)):
    stream = BytesIO()
    Image.new("RGB", size, (100, 120, 140)).save(stream, format=image_format)
    return stream.getvalue()


def fake_face(box=(10, 8, 70, 55)):
    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    points[33] = (0.35, 0.35, 0.0)
    points[263] = (0.65, 0.35, 0.0)
    points[152] = (0.5, 0.75, 0.0)
    aligned = np.zeros((160, 160, 3), dtype=np.uint8)
    return FaceObservation(box, (0.125, 0.1333, 0.875, 0.9167), points, aligned)


def upload(data, name="image.png", content_type="image/png"):
    return client.post("/api/face/detect", files={"file": (name, data, content_type)})


def test_detect_endpoint_returns_face_box_landmarks_and_aligned_crop(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda image: [fake_face()])
    response = upload(encoded_image())
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True and body["face_count"] == 1
    assert body["image"] == {"width": 80, "height": 60, "format": "RGB"}
    face = body["faces"][0]
    assert face["bounding_box"]["pixel"] == {"x_min": 10, "y_min": 8, "x_max": 70, "y_max": 55}
    assert face["landmarks"]["left_eye"]["normalized"]["x"] == 0.35
    assert face["alignment"]["success"] is True
    assert face["alignment"]["width"] == face["alignment"]["height"] == 160
    assert face["alignment"]["crop_base64"]


def test_detect_endpoint_returns_multiple_faces(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda image: [fake_face(), fake_face((2, 3, 30, 40))])
    response = upload(encoded_image())
    assert response.status_code == 200
    assert response.json()["face_count"] == 2


def test_detect_endpoint_handles_no_face(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda image: [])
    response = upload(encoded_image())
    assert response.status_code == 200
    assert response.json()["face_count"] == 0
    assert response.json()["message"] == "No faces detected"


def test_detect_endpoint_rejects_invalid_and_unsupported_images():
    assert upload(b"not an image").status_code == 400
    response = upload(encoded_image("BMP"), "image.bmp", "image/bmp")
    assert response.status_code == 415


def test_detector_validates_rgb_image_shape():
    from backend.services.face_detection import detect_faces
    import pytest

    with pytest.raises(ValueError, match="RGB"):
        detect_faces(np.zeros((20, 20), dtype=np.uint8))
