from pathlib import Path
import sys
from types import SimpleNamespace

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


class ChannelSession:
    class Input:
        name = "image"

    def __init__(self):
        self.inputs = []

    def get_inputs(self):
        return [self.Input()]

    def run(self, _outputs, inputs):
        self.inputs.append(inputs["image"].copy())
        means = inputs["image"].mean(axis=(2, 3))
        vector = np.zeros((1, 512), dtype=np.float32)
        vector[:, :3] = means
        return [vector]


class OutputSession(FakeSession):
    def __init__(self, output):
        self.output = output

    def run(self, _outputs, _inputs):
        return [self.output]


def face_fixture():
    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    points[33] = (0.35, 0.36, 0.0)
    points[263] = (0.65, 0.36, 0.0)
    points[1] = (0.5, 0.5, 0.0)
    points[61] = (0.41, 0.62, 0.0)
    points[291] = (0.59, 0.62, 0.0)
    points[152] = (0.5, 0.78, 0.0)
    return FaceObservation((10, 10, 90, 90), (0.1, 0.1, 0.9, 0.9), points, np.zeros((160, 160, 3), dtype=np.uint8))


def test_independent_auraface_evaluation_uses_512d_cpu_model_output():
    image = np.empty((100, 100, 3), dtype=np.uint8)
    image[:] = (150, 125, 100)
    result = evaluator.evaluate_arcface(image, image.copy(), [face_fixture()], session=FakeSession())
    assert result["cosine_similarity"] == pytest.approx(1.0)
    assert result["face_metrics"][0]["cosine_similarity"] == pytest.approx(1.0)
    assert "independent" in result["interpretation"]
    assert result["model"] == "AuraFace ONNX (512-dimensional), ONNX Runtime CPUExecutionProvider"


def test_auraface_input_is_aligned_112_rgb_and_normalized():
    image = np.empty((100, 100, 3), dtype=np.uint8)
    image[:] = (255, 0, 127)
    session = ChannelSession()

    embedding = evaluator.arcface_embedding(session, image, face_fixture().landmarks)

    tensor = session.inputs[0]
    assert tensor.shape == (1, 3, 112, 112)
    assert tensor[0, :, 56, 56] == pytest.approx(np.array([1.0, -1.0, (127 - 127.5) / 127.5]))
    assert embedding.shape == (512,)
    assert np.isfinite(embedding).all()
    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "output",
    [
        np.zeros((1, 512), dtype=np.float32),
        np.full((1, 512), np.nan, dtype=np.float32),
        np.full((1, 512), np.inf, dtype=np.float32),
        np.ones((1, 511), dtype=np.float32),
    ],
    ids=["zero", "nan", "infinity", "wrong-dimension"],
)
def test_invalid_auraface_embeddings_are_rejected(output):
    image = np.full((100, 100, 3), 150, dtype=np.uint8)

    with pytest.raises(evaluator.RecognitionEvaluationError, match="invalid embedding|zero or non-finite"):
        evaluator.arcface_embedding(OutputSession(output), image, face_fixture().landmarks)


def test_evaluation_reports_cosine_similarity_for_aura_embeddings():
    original = np.empty((100, 100, 3), dtype=np.uint8)
    protected = np.empty_like(original)
    original[:] = (255, 127, 127)
    protected[:] = (127, 255, 127)
    result = evaluator.evaluate_arcface(original, protected, [face_fixture()], session=ChannelSession())

    assert len(result["face_metrics"]) == 1
    assert result["cosine_similarity"] == pytest.approx(result["face_metrics"][0]["cosine_similarity"])
    assert result["cosine_similarity"] < 0.1


def test_load_auraface_session_uses_cpu_and_caches_session(monkeypatch, tmp_path):
    checkpoint = tmp_path / "auraface.onnx"
    checkpoint.write_bytes(b"mock ONNX file")
    monkeypatch.setattr(evaluator, "AURAFACE_CHECKPOINT", checkpoint)
    monkeypatch.setattr(evaluator, "_SESSION", None)
    calls = []
    session = FakeSession()

    def create(path, *, providers):
        calls.append((path, providers))
        return session

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=create))

    assert evaluator.load_arcface_session() is session
    assert evaluator.load_arcface_session() is session
    assert calls == [(str(checkpoint), ["CPUExecutionProvider"])]


def test_missing_auraface_model_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator, "AURAFACE_CHECKPOINT", Path(tmp_path) / "missing.onnx")
    monkeypatch.setattr(evaluator, "_SESSION", None)
    with pytest.raises(evaluator.RecognitionEvaluationError, match="AuraFace ONNX model is missing"):
        evaluator.load_arcface_session()
