"""Lazy, CPU-only ONNX model runtime for the FaceShield Identity Studio.

Model files must be provisioned separately. This module never downloads them
and does not import ONNX Runtime or open a model until ``load_model`` is called.
"""

from __future__ import annotations

import os
from pathlib import Path
from threading import RLock
from typing import Any, Callable

DEFAULT_INSWAPPER_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "face_swap" / "inswapper_128.onnx"
)
INSWAPPER_ENV = "FACESHIELD_INSWAPPER_MODEL_PATH"


class FaceSwapModelError(RuntimeError):
    """Raised when an explicitly requested face-swap model cannot be loaded."""


class ModelRuntimeManager:
    """Own and cache local ONNX sessions, pinned to CPUExecutionProvider."""

    def __init__(
        self,
        model_paths: dict[str, str | Path] | None = None,
        *,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        configured = (
            {"inswapper": os.environ.get(INSWAPPER_ENV, str(DEFAULT_INSWAPPER_PATH))}
            if model_paths is None
            else model_paths
        )
        self._model_paths = {name: Path(path).expanduser() for name, path in configured.items()}
        self._session_factory = session_factory
        self._sessions: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._lock = RLock()

    def _path_for(self, model_name: str) -> Path:
        try:
            return self._model_paths[model_name]
        except KeyError as exc:
            raise FaceSwapModelError(f"Unknown face transformation model '{model_name}'.") from exc

    def load_model(self, model_name: str = "inswapper") -> Any:
        """Explicitly load and cache a model session using CPUExecutionProvider."""
        with self._lock:
            if model_name in self._sessions:
                return self._sessions[model_name]

            model_path = self._path_for(model_name)
            if not model_path.is_file():
                reason = "The configured local model file is missing."
                self._errors[model_name] = reason
                raise FaceSwapModelError(f"{model_name}: {reason}")

            try:
                factory = self._session_factory or self._onnx_session_factory()
                session = factory(str(model_path), providers=["CPUExecutionProvider"])
            except FaceSwapModelError as exc:
                self._errors[model_name] = str(exc)
                raise
            except Exception as exc:
                reason = f"ONNX model initialization failed ({type(exc).__name__})."
                self._errors[model_name] = reason
                raise FaceSwapModelError(f"{model_name}: {reason}") from exc

            self._sessions[model_name] = session
            self._errors.pop(model_name, None)
            return session

    @staticmethod
    def _onnx_session_factory() -> Callable[..., Any]:
        try:
            import onnxruntime
        except ModuleNotFoundError as exc:
            raise FaceSwapModelError(
                "ONNX Runtime is unavailable; install the project's CPU runtime dependency."
            ) from exc
        return onnxruntime.InferenceSession

    def status(self) -> dict[str, Any]:
        """Inspect configured files without initializing any ONNX sessions."""
        with self._lock:
            models = []
            for name, model_path in self._model_paths.items():
                present = model_path.is_file()
                loaded = name in self._sessions
                reason = self._errors.get(name)
                if not present:
                    status = "missing"
                    reason = "The configured local model file is missing."
                elif reason:
                    status = "error"
                else:
                    status = "available"
                models.append({
                    "id": name,
                    "name": "Face swap ONNX model" if name == "inswapper" else name,
                    "available": present,
                    "loaded": loaded,
                    "file_present": present,
                    "status": status,
                    "source": (
                        f"Environment variable {INSWAPPER_ENV}"
                        if name == "inswapper" and os.environ.get(INSWAPPER_ENV)
                        else "Configured local model path"
                    ),
                    "execution_provider": "CPUExecutionProvider",
                    "reason": reason,
                })
            return {"models": models}


_RUNTIME_MANAGER: ModelRuntimeManager | None = None
_RUNTIME_MANAGER_LOCK = RLock()


def get_runtime_manager() -> ModelRuntimeManager:
    """Return the process-wide manager, creating it without loading models."""
    global _RUNTIME_MANAGER
    if _RUNTIME_MANAGER is None:
        with _RUNTIME_MANAGER_LOCK:
            if _RUNTIME_MANAGER is None:
                _RUNTIME_MANAGER = ModelRuntimeManager()
    return _RUNTIME_MANAGER


def reset_runtime_manager() -> None:
    """Reset the manager for isolated tests and explicit configuration reloads."""
    global _RUNTIME_MANAGER
    with _RUNTIME_MANAGER_LOCK:
        _RUNTIME_MANAGER = None
