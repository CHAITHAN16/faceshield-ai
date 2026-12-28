import asyncio
from pathlib import Path

import pytest

from backend import main
from backend.services import face_detection, identity_protection, image_deepfake, model_readiness, recognition_evaluation


@pytest.fixture(autouse=True)
def reset_status_cache(monkeypatch):
    async def run_inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    # Keep these response-shape tests independent of AnyIO's worker-thread
    # scheduler; model loaders are mocked separately below.
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    model_readiness.clear_model_status_cache()
    yield
    model_readiness.clear_model_status_cache()


def request_status(*, refresh=False):
    return asyncio.run(main.models_status(refresh=refresh))


def model_files(tmp_path: Path):
    files = {
        "mediapipe_face_landmarker": tmp_path / "face_landmarker.task",
        "facenet_vggface2": tmp_path / "facenet.pt",
        "auraface": tmp_path / "auraface.onnx",
        "xception_ffpp_c23": tmp_path / "xception_best.pth",
    }
    for path in files.values():
        path.write_bytes(b"test fixture only")
    return files


def set_model_paths(monkeypatch, files):
    monkeypatch.setattr(face_detection, "MODEL_PATH", files["mediapipe_face_landmarker"])
    monkeypatch.setattr(identity_protection, "FACENET_CHECKPOINT", files["facenet_vggface2"])
    monkeypatch.setattr(recognition_evaluation, "AURAFACE_CHECKPOINT", files["auraface"])
    monkeypatch.setattr(image_deepfake, "CHECKPOINT_PATH", files["xception_ffpp_c23"])


def patch_loaders(monkeypatch, *, mediapipe=None, facenet=None, arcface=None, xception=None):
    monkeypatch.setattr(face_detection, "load_face_detector", mediapipe or (lambda: object()))
    monkeypatch.setattr(identity_protection, "load_facenet_model", facenet or (lambda: object()))
    monkeypatch.setattr(recognition_evaluation, "load_arcface_session", arcface or (lambda: object()))
    monkeypatch.setattr(image_deepfake, "model_ready", xception or (lambda: object()))


def test_status_api_reports_available_models_and_capabilities(monkeypatch, tmp_path):
    set_model_paths(monkeypatch, model_files(tmp_path))
    patch_loaders(monkeypatch)

    payload = request_status()
    assert payload["success"] is True
    assert payload["checked_at"]
    assert payload["summary"] == {
        "status": "operational",
        "available_models": 4,
        "model_count": 5,
    }
    assert payload["capabilities"] == {
        "face_detection": True,
        "face_alignment": True,
        "protection_experiment": True,
        "independent_auraface_evaluation": True,
        "independent_arcface_evaluation": True,
        "image_deepfake_detection": True,
        "identity_studio_model_file_available": False,
    }
    assert len(payload["models"]) == 5
    for model in payload["models"]:
        if model["id"] == "inswapper":
            assert model["status"] == "missing"
            assert model["loaded"] is False
            continue
        assert model["available"] is True
        assert model["ready"] is True
        assert model["loaded"] is True
        assert model["file_present"] is True
        assert model["status"] == "available"
        assert model["source"]
        assert str(tmp_path) not in model["source"]
        assert model["reason"] is None


@pytest.mark.parametrize(
    ("missing_id", "expected_capability"),
    [
        ("mediapipe_face_landmarker", "face_detection"),
        ("facenet_vggface2", "protection_experiment"),
        ("auraface", "independent_auraface_evaluation"),
        ("xception_ffpp_c23", "image_deepfake_detection"),
    ],
)
def test_missing_model_is_reported_without_claiming_capability(
    monkeypatch, tmp_path, missing_id, expected_capability
):
    files = model_files(tmp_path)
    files[missing_id].unlink()
    set_model_paths(monkeypatch, files)
    patch_loaders(monkeypatch)

    payload = request_status()
    model = next(item for item in payload["models"] if item["id"] == missing_id)

    assert model["status"] == "missing"
    assert model["available"] is False
    assert model["loaded"] is False
    assert model["file_present"] is False
    assert "missing" in model["reason"].lower()
    assert payload["capabilities"][expected_capability] is False
    if missing_id != "xception_ffpp_c23":
        assert payload["capabilities"]["protection_experiment"] is False
    else:
        assert payload["capabilities"]["protection_experiment"] is True


def test_existing_model_load_failure_is_reported_without_leaking_host_path(monkeypatch, tmp_path):
    set_model_paths(monkeypatch, model_files(tmp_path))

    def denied():
        raise PermissionError(f"cannot read {tmp_path / 'private-model-path'}")

    patch_loaders(monkeypatch, facenet=denied)
    payload = request_status()
    model = next(item for item in payload["models"] if item["id"] == "facenet_vggface2")

    assert model["file_present"] is True
    assert model["available"] is False
    assert model["loaded"] is False
    assert model["status"] == "error"
    assert "PermissionError" in model["reason"]
    assert str(tmp_path) not in model["reason"]


def test_missing_model_dependency_has_a_clear_reason(monkeypatch, tmp_path):
    set_model_paths(monkeypatch, model_files(tmp_path))

    def dependency_missing():
        raise ModuleNotFoundError("not installed", name="onnxruntime")

    patch_loaders(monkeypatch, arcface=dependency_missing)
    payload = request_status()
    model = next(item for item in payload["models"] if item["id"] == "auraface")

    assert model["status"] == "error"
    assert "onnxruntime" in model["reason"]
    assert "not installed" in model["reason"]


def test_readiness_result_is_cached_until_explicit_refresh(monkeypatch, tmp_path):
    set_model_paths(monkeypatch, model_files(tmp_path))
    calls = {"face": 0}

    def load_face():
        calls["face"] += 1
        return object()

    patch_loaders(monkeypatch, mediapipe=load_face)
    first = request_status()
    second = request_status()
    refreshed = request_status(refresh=True)

    assert calls["face"] == 2
    assert first["models"] == second["models"] == refreshed["models"]
