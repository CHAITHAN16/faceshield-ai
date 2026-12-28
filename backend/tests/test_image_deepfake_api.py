from io import BytesIO

import asyncio
from PIL import Image
from httpx2 import ASGITransport, AsyncClient

from backend import main
from backend.services.image_deepfake import ImageDeepfakeError


def encoded_png():
    buffer = BytesIO()
    Image.new("RGB", (16, 16), (40, 80, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


async def post_analyze(contents=None):
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        return await client.post(
            "/api/image/analyze",
            files={"file": ("sample.png", contents if contents is not None else encoded_png(), "image/png")},
        )


async def run_inline(function, *args, **kwargs):
    return function(*args, **kwargs)


def test_image_analyze_reuses_validated_upload_and_returns_result(monkeypatch):
    expected = {
        "success": True,
        "prediction": "uncertain",
        "raw_model_score": 0.5,
        "score_interpretation": "Uncalibrated score, not confidence.",
        "score_aggregation": "Maximum fake-class score across detected faces.",
        "thresholds": {"potentially_real_max": 0.35, "potentially_manipulated_min": 0.65},
        "face_count": 1,
        "face_scores": [0.5],
        "model": {"name": "test xception", "version": "test"},
        "processing_time_seconds": 0.01,
        "message": "test",
    }
    monkeypatch.setattr(main, "analyze_image", lambda rgb: expected if rgb.shape == (16, 16, 3) else None)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)

    response = asyncio.run(post_analyze())

    assert response.status_code == 200
    assert response.json() == expected


def test_image_analyze_returns_shared_upload_validation_error():
    response = asyncio.run(post_analyze(b"not an image"))
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a valid image"


def test_image_analyze_does_not_expose_internal_exception(monkeypatch):
    def fail(_image):
        raise ImageDeepfakeError("checkpoint failed at /home/private/xception.pth: secret trace")

    monkeypatch.setattr(main, "analyze_image", fail)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post_analyze())
    assert response.status_code == 503
    assert response.json()["detail"] == "Image manipulation analysis is temporarily unavailable. Check model readiness and try again."
    assert "private" not in response.text
    assert "secret trace" not in response.text


def test_image_analyze_sanitizes_unexpected_inference_error(monkeypatch):
    def fail(_image):
        raise ValueError("private model tensor detail")

    monkeypatch.setattr(main, "analyze_image", fail)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post_analyze())
    assert response.status_code == 500
    assert response.json()["detail"] == "Image manipulation analysis failed. Please try again."
    assert "private model tensor detail" not in response.text
