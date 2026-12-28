from io import BytesIO

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.services.face_detection import FaceObservation
from backend.services.identity_protection import (
    ProtectionError,
    _face_mask,
    protect_image,
    validate_parameters,
)


class TinyEmbedding(torch.nn.Module):
    """Differentiable stand-in for unit tests; never used as evidence of protection."""

    def forward(self, tensor):
        values = torch.nn.functional.adaptive_avg_pool2d(tensor, (4, 4)).flatten(1)
        values = values.repeat(1, 11)[:, :512]
        return torch.nn.functional.normalize(values, dim=1)


def fixture_face(size=160):
    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    points[33] = (0.35, 0.36, 0.0)
    points[263] = (0.65, 0.36, 0.0)
    points[1] = (0.5, 0.5, 0.0)
    points[61] = (0.41, 0.62, 0.0)
    points[291] = (0.59, 0.62, 0.0)
    points[152] = (0.5, 0.78, 0.0)
    return FaceObservation((20, 20, 140, 145), (0.125, 0.125, 0.875, 0.906), points,
                           np.zeros((160, 160, 3), dtype=np.uint8), np.float32([[1, 0, 0], [0, 1, 0]]))


@pytest.mark.parametrize("values", [(0, 2, 1), (0.5, 2, 0.5), (17, 2, 1), (4, 0, 1), (4, 41, 1), (4, 3, 5)])
def test_protection_parameters_are_bounded(values):
    with pytest.raises(ValueError):
        validate_parameters(*values)


def test_mask_is_bounded_and_has_correct_shape():
    mask = _face_mask(fixture_face().landmarks)
    assert mask.shape == (160, 160, 1)
    assert np.all((mask >= 0) & (mask <= 1))
    assert mask.max() > 0.9 and mask.min() == 0


def test_perturbation_is_bounded_and_preserves_dimensions_and_rgb_format():
    image = np.random.default_rng(4).integers(20, 235, (160, 160, 3), dtype=np.uint8)
    result = protect_image(image, [fixture_face()], epsilon=4, steps=2, step_size=1,
                           facenet=TinyEmbedding())
    assert result.image.shape == image.shape
    assert result.image.dtype == np.uint8
    assert result.image.ndim == 3 and result.image.shape[2] == 3
    assert np.max(np.abs(result.image.astype(np.int16) - image.astype(np.int16))) <= 4
    assert result.metrics["perturbation"]["measured_linf_pixel_values"] <= 4
    assert result.face_count == 1
    assert 0 <= result.metrics["ssim"] <= 1
    assert np.isfinite(result.metrics["psnr_db"])


def test_protection_processes_multiple_faces_with_one_global_budget():
    image = np.random.default_rng(9).integers(30, 220, (160, 160, 3), dtype=np.uint8)
    result = protect_image(image, [fixture_face(), fixture_face()], epsilon=4, steps=1, step_size=1,
                           facenet=TinyEmbedding())
    assert result.face_count == 2
    assert len(result.metrics["face_metrics"]) == 2
    assert result.metrics["perturbation"]["measured_linf_pixel_values"] <= 4


def test_no_face_is_rejected_without_changing_input():
    image = np.full((64, 64, 3), 127, dtype=np.uint8)
    original = image.copy()
    with pytest.raises(ValueError, match="No face"):
        protect_image(image, [], facenet=TinyEmbedding())
    np.testing.assert_array_equal(image, original)


def encoded_image(fmt="PNG"):
    stream = BytesIO()
    Image.new("RGB", (160, 160), (120, 100, 80)).save(stream, format=fmt)
    return stream.getvalue()


def test_protect_api_returns_image_and_evaluation_metrics(monkeypatch):
    from backend.services.identity_protection import ProtectionResult

    monkeypatch.setattr(main, "detect_faces", lambda image: [fixture_face()])
    monkeypatch.setattr(main, "protect_image", lambda image, faces, **kwargs: ProtectionResult(
        image.copy(), {"facenet_cosine_similarity": 0.7, "arcface_cosine_similarity": 0.8,
                       "psnr_db": 38.0, "ssim": 0.98,
                       "perturbation": {"epsilon_max_pixel_values": 8, "measured_linf_pixel_values": 8,
                                        "mean_absolute_pixel_values": 0.4},
                       "processing_time_seconds": 0.2,
                       "interpretation": "Research metrics only."}, len(faces)))
    monkeypatch.setattr(main, "evaluate_arcface", lambda *args, **kwargs: {
        "model": "mock independent evaluator", "cosine_similarity": 0.8, "face_metrics": [],
        "interpretation": "Mocked evaluator only.",
    })
    response = TestClient(main.app).post("/api/face/protect", files={"file": ("face.png", encoded_image(), "image/png")})
    assert response.status_code == 200
    payload = response.json()
    assert payload["protection_applied"] is True
    assert payload["face_count"] == 1
    assert payload["protected_image"]["base64"]
    assert payload["metrics"]["facenet_cosine_similarity"] == 0.7
    assert payload["metrics"]["arcface_cosine_similarity"] == 0.8


@pytest.mark.parametrize("image_format,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_protect_api_preserves_encoded_image_format(monkeypatch, image_format, mime):
    from backend.services.identity_protection import ProtectionResult

    monkeypatch.setattr(main, "detect_faces", lambda image: [fixture_face()])
    metrics = {"facenet_cosine_similarity": 0.8, "arcface_cosine_similarity": 0.8,
               "psnr_db": 40.0, "ssim": 0.99,
               "perturbation": {"epsilon_max_pixel_values": 8, "measured_linf_pixel_values": 0,
                                "mean_absolute_pixel_values": 0.0},
               "processing_time_seconds": 0.1, "interpretation": "Test fixture."}
    monkeypatch.setattr(main, "protect_image", lambda image, faces, **kwargs: ProtectionResult(image.copy(), metrics, 1))
    monkeypatch.setattr(main, "evaluate_protected_image", lambda *args, **kwargs: metrics)
    monkeypatch.setattr(main, "evaluate_arcface", lambda *args, **kwargs: {
        "model": "mock independent evaluator", "cosine_similarity": 0.8, "face_metrics": [],
        "interpretation": "Mocked evaluator only.",
    })
    response = TestClient(main.app).post(
        "/api/face/protect", files={"file": (f"face.{image_format.lower()}", encoded_image(image_format), mime)}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["protected_image"]["format"] == mime
    output = Image.open(BytesIO(__import__("base64").b64decode(payload["protected_image"]["base64"])))
    assert output.format == image_format
    assert output.size == (160, 160)


def test_protect_api_returns_useful_no_face_message(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda image: [])
    response = TestClient(main.app).post("/api/face/protect", files={"file": ("none.png", encoded_image(), "image/png")})
    assert response.status_code == 422
    assert "No face" in response.json()["detail"]


def test_protect_api_surfaces_model_loading_failure(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda image: [fixture_face()])

    def unavailable(*args, **kwargs):
        raise ProtectionError("FaceNet checkpoint unavailable")

    monkeypatch.setattr(main, "protect_image", unavailable)
    response = TestClient(main.app).post("/api/face/protect", files={"file": ("face.png", encoded_image(), "image/png")})
    assert response.status_code == 503
    assert response.json()["detail"] == "The protection experiment is temporarily unavailable."


def test_invalid_parameter_is_reported_by_api(monkeypatch):
    monkeypatch.setattr(main, "detect_faces", lambda image: [fixture_face()])
    response = TestClient(main.app).post("/api/face/protect", data={"epsilon": 100},
                                        files={"file": ("face.png", encoded_image(), "image/png")})
    assert response.status_code == 422
    assert "epsilon" in response.json()["detail"]


def test_protect_api_rejects_invalid_and_unsupported_uploads():
    client = TestClient(main.app)
    invalid = client.post("/api/face/protect", files={"file": ("broken.png", b"not an image", "image/png")})
    assert invalid.status_code == 400
    unsupported = client.post("/api/face/protect", files={"file": ("image.bmp", encoded_image("BMP"), "image/bmp")})
    assert unsupported.status_code == 415
