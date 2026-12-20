import pytest

from backend.services import face_detection, identity_protection, model_readiness, recognition_evaluation
from backend.services.face_swap import runtime
from backend.services.face_swap.runtime import FaceSwapModelError, ModelRuntimeManager


@pytest.fixture(autouse=True)
def reset_runtime_state():
    runtime.reset_runtime_manager()
    model_readiness.clear_model_status_cache()
    yield
    runtime.reset_runtime_manager()
    model_readiness.clear_model_status_cache()


def test_runtime_status_does_not_load_model(tmp_path):
    model_path = tmp_path / "inswapper.onnx"
    model_path.write_bytes(b"mock model file")
    calls = []

    def session_factory(path, *, providers):
        calls.append((path, providers))
        return object()

    manager = ModelRuntimeManager({"inswapper": model_path}, session_factory=session_factory)

    status = manager.status()["models"][0]

    assert status["status"] == "available"
    assert status["available"] is True
    assert status["loaded"] is False
    assert calls == []


def test_load_model_uses_cpu_and_caches_session(tmp_path):
    model_path = tmp_path / "inswapper.onnx"
    model_path.write_bytes(b"mock model file")
    calls = []
    session = object()

    def session_factory(path, *, providers):
        calls.append((path, providers))
        return session

    manager = ModelRuntimeManager({"inswapper": model_path}, session_factory=session_factory)

    assert manager.load_model() is session
    assert manager.load_model() is session
    assert calls == [(str(model_path), ["CPUExecutionProvider"])]
    assert manager.status()["models"][0]["loaded"] is True


def test_missing_model_is_reported_and_load_fails_clearly(tmp_path):
    manager = ModelRuntimeManager({"inswapper": tmp_path / "missing.onnx"}, session_factory=lambda *a, **k: object())

    status = manager.status()["models"][0]
    assert status["status"] == "missing"
    assert status["available"] is False
    assert status["loaded"] is False
    assert "missing" in status["reason"].lower()
    with pytest.raises(FaceSwapModelError, match="configured local model file is missing"):
        manager.load_model()


def test_initialization_error_is_cached_in_status_without_host_path(tmp_path):
    model_path = tmp_path / "inswapper.onnx"
    model_path.write_bytes(b"mock model file")

    def fail(*args, **kwargs):
        raise ValueError(f"bad model at {model_path}")

    manager = ModelRuntimeManager({"inswapper": model_path}, session_factory=fail)
    with pytest.raises(FaceSwapModelError, match=r"initialization failed \(ValueError\)"):
        manager.load_model()

    result = manager.status()["models"][0]
    assert result["status"] == "error"
    assert "ValueError" in result["reason"]
    assert str(tmp_path) not in result["reason"]


def test_readiness_api_includes_swap_model_without_loading_it(monkeypatch, tmp_path):
    model_path = tmp_path / "inswapper.onnx"
    model_path.write_bytes(b"mock model file")
    existing_paths = {
        "mediapipe": tmp_path / "face_landmarker.task",
        "facenet": tmp_path / "facenet.pt",
        "auraface": tmp_path / "auraface.onnx",
    }
    for path in existing_paths.values():
        path.write_bytes(b"mock model file")
    monkeypatch.setattr(face_detection, "MODEL_PATH", existing_paths["mediapipe"])
    monkeypatch.setattr(identity_protection, "FACENET_CHECKPOINT", existing_paths["facenet"])
    monkeypatch.setattr(recognition_evaluation, "AURAFACE_CHECKPOINT", existing_paths["auraface"])
    monkeypatch.setattr(face_detection, "load_face_detector", lambda: object())
    monkeypatch.setattr(identity_protection, "load_facenet_model", lambda: object())
    monkeypatch.setattr(recognition_evaluation, "load_arcface_session", lambda: object())
    session_calls = []
    manager = ModelRuntimeManager(
        {"inswapper": model_path},
        session_factory=lambda *a, **k: session_calls.append((a, k)) or object(),
    )
    monkeypatch.setattr(runtime, "_RUNTIME_MANAGER", manager)

    payload = model_readiness.get_model_status()
    item = next(model for model in payload["models"] if model["id"] == "inswapper")
    assert item == {
        "id": "inswapper",
        "name": "Face swap ONNX model",
        "available": True,
        "loaded": False,
        "file_present": True,
        "status": "available",
        "source": "Configured local model path",
        "execution_provider": "CPUExecutionProvider",
        "reason": None,
    }
    assert payload["capabilities"]["identity_studio_model_file_available"] is True
    assert session_calls == []

    manager.load_model()
    assert len(session_calls) == 1
    refreshed_payload = model_readiness.get_model_status()
    refreshed_item = next(model for model in refreshed_payload["models"] if model["id"] == "inswapper")
    assert refreshed_item["loaded"] is True


def test_environment_path_is_used_without_exposing_it(monkeypatch, tmp_path):
    model_path = tmp_path / "locally-configured.onnx"
    model_path.write_bytes(b"mock model file")
    monkeypatch.setenv(runtime.INSWAPPER_ENV, str(model_path))

    manager = ModelRuntimeManager()
    status = manager.status()["models"][0]

    assert status["available"] is True
    assert status["source"] == f"Environment variable {runtime.INSWAPPER_ENV}"
    assert str(tmp_path) not in str(status)
