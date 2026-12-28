from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.services.image_deepfake import ImageDeepfakeError


def encoded_png():
    buffer = BytesIO()
    Image.new("RGB", (16, 16), (40, 80, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_analyze_reuses_validated_upload_and_returns_result(monkeypatch):
    expected = {
        "success": True,
        "prediction": "uncertain",
        "raw_model_score": 0.5,
        "score_interpretation": "Uncalibrated score, not confidence.",
        "thresholds": {"potentially_real_max": 0.35, "potentially_manipulated_min": 0.65},
        "face_count": 1,
        "face_scores": [0.5],
        "model": {"name": "test xception", "version": "test"},
        "processing_time_seconds": 0.01,
        "message": "test",
    }
    monkeypatch.setattr(main, "analyze_image", lambda rgb: expected if rgb.shape == (16, 16, 3) else None)

    with TestClient(main.app) as client:
        response = client.post("/api/image/analyze", files={"file": ("sample.png", encoded_png(), "image/png")})

    assert response.status_code == 200
    assert response.json() == expected


def test_image_analyze_returns_shared_upload_validation_error():
    with TestClient(main.app) as client:
        response = client.post("/api/image/analyze", files={"file": ("bad.png", b"not an image", "image/png")})
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a valid image"


def test_image_analyze_does_not_expose_internal_exception(monkeypatch):
    def fail(_image):
        raise ImageDeepfakeError("checkpoint failed at /home/private/xception.pth: secret trace")

    monkeypatch.setattr(main, "analyze_image", fail)
    with TestClient(main.app) as client:
        response = client.post("/api/image/analyze", files={"file": ("sample.png", encoded_png(), "image/png")})
    assert response.status_code == 503
    assert response.json()["detail"] == "Image manipulation analysis is temporarily unavailable. Check model readiness and try again."
    assert "private" not in response.text
    assert "secret trace" not in response.text
