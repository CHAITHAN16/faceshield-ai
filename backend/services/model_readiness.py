"""Cached model availability checks for the FaceShield research API."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import logging
from pathlib import Path
from threading import RLock

from backend.services import face_detection, identity_protection, image_deepfake, recognition_evaluation
from backend.services.face_swap.runtime import get_runtime_manager

_CACHE_LOCK = RLock()
_STATUS_CACHE: dict | None = None
logger = logging.getLogger(__name__)


def _model_definitions():
    # Paths are used only for local checks. Responses expose these stable,
    # repository-relative or cache-relative labels rather than host paths.
    return [
        {
            "id": "mediapipe_face_landmarker",
            "name": "MediaPipe Face Landmarker",
            "path": face_detection.MODEL_PATH,
            "source": "Local project model: backend/models/mediapipe/face_landmarker.task",
            "capabilities": ["Face detection and alignment"],
            "loader": face_detection.load_face_detector,
        },
        {
            "id": "facenet_vggface2",
            "name": "FaceNet InceptionResnetV1 · VGGFace2",
            "path": identity_protection.FACENET_CHECKPOINT,
            "source": "Configured local FaceNet checkpoint in the user's Torch model cache",
            "capabilities": ["Protection experiment and FaceNet surrogate evaluation"],
            "loader": identity_protection.load_facenet_model,
        },
        {
            "id": "auraface",
            "name": "AuraFace · 512-dimensional recognition model",
            "path": recognition_evaluation.AURAFACE_CHECKPOINT,
            "source": "Local project model: backend/models/recognition/auraface.onnx",
            "capabilities": ["Independent AuraFace recognition evaluation", "Protection experiment evaluation"],
            "loader": recognition_evaluation.load_arcface_session,
        },
        {
            "id": "xception_ffpp_c23",
            "name": image_deepfake.MODEL_NAME,
            "path": image_deepfake.CHECKPOINT_PATH,
            "source": "DeepfakeBench v1.0.1 Xception release checkpoint · local user cache",
            "capabilities": ["Image facial manipulation analysis"],
            "loader": image_deepfake.model_ready,
        },
    ]


def _failure_reason(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError):
        dependency = exc.name or "a required model dependency"
        return f"Required dependency '{dependency}' is not installed."
    if isinstance(exc, FileNotFoundError):
        return "The model loader could not find a required local file."
    return f"The model file exists but failed to load ({type(exc).__name__}). Check backend logs for details."


def _inspect_model(definition: dict) -> dict:
    model_path = Path(definition["path"])
    file_present = model_path.is_file()
    result = {
        "id": definition["id"],
        "name": definition["name"],
        "available": False,
        "ready": False,
        "loaded": False,
        "file_present": file_present,
        "status": "missing" if not file_present else "error",
        "source": definition["source"],
        "capabilities": definition["capabilities"],
        "reason": None,
    }
    if not file_present:
        result["reason"] = "Model file is missing from its configured local location."
        return result

    try:
        definition["loader"]()
    except Exception as exc:
        logger.warning("Model readiness check failed for %s", definition["id"], exc_info=True)
        result["reason"] = _failure_reason(exc)
        return result

    result.update(available=True, ready=True, loaded=True, status="available")
    return result


def _capabilities(models: list[dict]) -> dict:
    by_id = {model["id"]: model.get("ready", model["available"]) for model in models}
    return {
        "face_detection": by_id.get("mediapipe_face_landmarker", False),
        "face_alignment": by_id.get("mediapipe_face_landmarker", False),
        "protection_experiment": all(
            by_id.get(model_id, False)
            for model_id in ("mediapipe_face_landmarker", "facenet_vggface2", "auraface")
        ),
        "independent_auraface_evaluation": by_id.get("auraface", False),
        # Keep the legacy capability key while existing API clients migrate.
        "independent_arcface_evaluation": by_id.get("auraface", False),
        "image_deepfake_detection": by_id.get("xception_ffpp_c23", False),
        "identity_studio_model_file_available": by_id.get("inswapper", False),
    }


def get_model_status(*, refresh: bool = False) -> dict:
    """Check model files and loader readiness once, reusing cached results.

    Successful model instances are themselves process-wide singletons in their
    services. Results (including failures) are cached until an explicit refresh
    so repeated polling cannot repeatedly initialize large CPU models.
    """
    global _STATUS_CACHE
    with _CACHE_LOCK:
        if _STATUS_CACHE is not None and not refresh:
            payload = deepcopy(_STATUS_CACHE)
        else:
            models = [_inspect_model(definition) for definition in _model_definitions()]
            _STATUS_CACHE = {
                "success": True,
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "models": models,
                "capabilities": _capabilities(models),
            }
            payload = deepcopy(_STATUS_CACHE)

        # The Identity Studio runtime reports file readiness without loading
        # the swap model. It is refreshed on each request so a later explicit
        # load is visible even when the other model checks remain cached.
        payload["models"] = [
            model for model in payload["models"] if model["id"] != "inswapper"
        ] + get_runtime_manager().status()["models"]
        payload["capabilities"] = _capabilities(payload["models"])
        payload["summary"] = {
            "status": "operational" if payload["capabilities"]["face_detection"] else "degraded",
            "available_models": sum(bool(model["available"]) for model in payload["models"]),
            "model_count": len(payload["models"]),
        }
        return payload


def clear_model_status_cache() -> None:
    """Clear status results, primarily for tests and explicit rechecks."""
    global _STATUS_CACHE
    with _CACHE_LOCK:
        _STATUS_CACHE = None
