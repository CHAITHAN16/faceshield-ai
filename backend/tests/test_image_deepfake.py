import numpy as np
import pytest
import torch

from backend.services import face_detection, image_deepfake


class FakeFace:
    def __init__(self, crop):
        self.aligned_crop = crop


class FixedModel:
    def __init__(self, logits):
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.seen = None

    def __call__(self, tensor):
        self.seen = tensor
        return self.logits[: tensor.shape[0]]


@pytest.fixture(autouse=True)
def reset_model(monkeypatch):
    monkeypatch.setattr(image_deepfake, "_MODEL", None)


def test_score_bands_return_three_way_outcome():
    assert image_deepfake._prediction(0.35) == "potentially_real"
    assert image_deepfake._prediction(0.5) == "uncertain"
    assert image_deepfake._prediction(0.65) == "potentially_manipulated"


def test_no_face_returns_uncertain_without_loading_classifier(monkeypatch):
    monkeypatch.setattr(face_detection, "detect_faces", lambda image: [])
    monkeypatch.setattr(image_deepfake, "load_model", lambda: pytest.fail("model should not load"))

    result = image_deepfake.analyze_image(np.zeros((32, 32, 3), dtype=np.uint8))

    assert result["prediction"] == "uncertain"
    assert result["raw_model_score"] is None
    assert result["face_count"] == 0
    assert result["processing_time_seconds"] >= 0


@pytest.mark.parametrize(
    ("logits", "expected_prediction"),
    [([[5.0, -5.0]], "potentially_real"), ([[0.0, 0.0]], "uncertain"), ([[-5.0, 5.0]], "potentially_manipulated")],
)
def test_mocked_inference_reports_raw_fake_class_score(monkeypatch, logits, expected_prediction):
    face = FakeFace(np.full((160, 160, 3), 127, dtype=np.uint8))
    model = FixedModel(logits)
    monkeypatch.setattr(face_detection, "detect_faces", lambda image: [face])
    monkeypatch.setattr(image_deepfake, "load_model", lambda: model)

    result = image_deepfake.analyze_image(np.zeros((256, 256, 3), dtype=np.uint8))

    assert result["prediction"] == expected_prediction
    assert result["raw_model_score"] == pytest.approx(torch.softmax(torch.tensor(logits[0]), dim=0)[1].item(), abs=1e-5)
    assert result["score_interpretation"].startswith("Uncalibrated softmax")
    assert result["model"]["version"] == image_deepfake.MODEL_VERSION
    assert result["face_scores"] == [result["raw_model_score"]]
    assert model.seen.shape == (1, 3, 256, 256)
    assert model.seen.min().item() == pytest.approx(-1 / 255, abs=0.01)


def test_multiple_faces_use_maximum_score_and_report_each(monkeypatch):
    faces = [FakeFace(np.zeros((160, 160, 3), dtype=np.uint8)) for _ in range(2)]
    model = FixedModel([[2.0, -2.0], [-2.0, 2.0]])
    monkeypatch.setattr(face_detection, "detect_faces", lambda image: faces)
    monkeypatch.setattr(image_deepfake, "load_model", lambda: model)

    result = image_deepfake.analyze_image(np.zeros((256, 256, 3), dtype=np.uint8))

    assert result["prediction"] == "potentially_manipulated"
    assert result["raw_model_score"] == max(result["face_scores"])
    assert len(result["face_scores"]) == 2


def test_missing_checkpoint_raises_safe_service_error(monkeypatch, tmp_path):
    image_deepfake._MODEL = None
    monkeypatch.setattr(image_deepfake, "CHECKPOINT_PATH", tmp_path / "missing.pth")

    with pytest.raises(image_deepfake.ImageDeepfakeError, match="checkpoint is missing"):
        image_deepfake.load_model()


def test_real_checkpoint_inference_smoke(monkeypatch):
    if not image_deepfake.CHECKPOINT_PATH.is_file() or image_deepfake.CHECKPOINT_PATH.stat().st_size != 87_763_531:
        pytest.skip("Optional local Xception checkpoint is not installed")
    monkeypatch.setattr(face_detection, "detect_faces", lambda image: [
        FakeFace(np.zeros((160, 160, 3), dtype=np.uint8))
    ])
    result = image_deepfake.analyze_image(np.zeros((256, 256, 3), dtype=np.uint8))
    assert 0 <= result["raw_model_score"] <= 1
    assert result["model"]["name"] == image_deepfake.MODEL_NAME
