from pathlib import Path

import numpy as np
import pytest

from backend.services.face_detection import FaceObservation
from backend.services import recognition_evaluation as evaluator


class FakeSession:
    class Input:
        name = "image"

    def get_inputs(self):
        return [self.Input()]

    def run(self, _outputs, inputs):
        features = inputs["image"].mean(axis=(2, 3))
        return [np.tile(features, (1, 171))[:, :512]]


def face_fixture():
    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    points[33] = (0.35, 0.36, 0.0)
    points[263] = (0.65, 0.36, 0.0)
    points[1] = (0.5, 0.5, 0.0)
    points[61] = (0.41, 0.62, 0.0)
    points[291] = (0.59, 0.62, 0.0)
    points[152] = (0.5, 0.78, 0.0)
    return FaceObservation((10, 10, 90, 90), (0.1, 0.1, 0.9, 0.9), points, np.zeros((160, 160, 3), dtype=np.uint8))


def test_independent_arcface_evaluation_uses_512d_cpu_model_output():
    image = np.empty((100, 100, 3), dtype=np.uint8)
    image[:] = (150, 125, 100)
    result = evaluator.evaluate_arcface(image, image.copy(), [face_fixture()], session=FakeSession())
    assert result["cosine_similarity"] == pytest.approx(1.0)
    assert result["face_metrics"][0]["cosine_similarity"] == pytest.approx(1.0)
    assert "independent" in result["interpretation"]


def test_missing_arcface_checkpoint_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator, "ARCFACE_CHECKPOINT", Path(tmp_path) / "missing.onnx")
    monkeypatch.setattr(evaluator, "_SESSION", None)
    with pytest.raises(evaluator.RecognitionEvaluationError, match="checkpoint is missing"):
        evaluator.load_arcface_session()
