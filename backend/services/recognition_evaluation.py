"""Independent CPU face-recognition evaluation using the local AuraFace ONNX model."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

AURAFACE_CHECKPOINT = (
    Path(__file__).resolve().parents[1] / "models" / "recognition" / "auraface.onnx"
)
_SESSION = None
_SESSION_LOCK = Lock()
_EVALUATION_LOCK = Lock()


class RecognitionEvaluationError(RuntimeError):
    """Raised when the independent evaluator cannot be initialized or run."""


def load_arcface_session():
    """Load the local AuraFace ONNX graph with ONNX Runtime's CPU provider."""
    global _SESSION
    if _SESSION is None:
        with _SESSION_LOCK:
            if _SESSION is None:
                if not AURAFACE_CHECKPOINT.is_file():
                    raise RecognitionEvaluationError(
                        "AuraFace ONNX model is missing from backend/models/recognition/auraface.onnx."
                    )
                try:
                    import onnxruntime as ort

                    _SESSION = ort.InferenceSession(
                        str(AURAFACE_CHECKPOINT), providers=["CPUExecutionProvider"]
                    )
                except Exception as exc:
                    raise RecognitionEvaluationError(
                        f"Could not initialize AuraFace evaluator: {type(exc).__name__}: {exc}"
                    ) from exc
    return _SESSION


def arcface_embedding(session, image: np.ndarray, points: list[tuple[float, float, float]]) -> np.ndarray:
    """Align five MediaPipe landmarks to the 112px template and return AuraFace's 512-D embedding."""
    height, width = image.shape[:2]
    source = np.float32([[points[i][0] * width, points[i][1] * height] for i in (33, 263, 1, 61, 291)])
    target = np.float32([
        [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041],
    ])
    transform, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
    if transform is None:
        raise RecognitionEvaluationError("Could not align a face for the AuraFace evaluator")
    crop = cv2.warpAffine(image, transform, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # The request pipeline and this aligned crop are RGB.
    rgb = np.ascontiguousarray(crop.transpose(2, 0, 1)).astype(np.float32)
    tensor = ((rgb - 127.5) / 127.5)[None, ...]
    try:
        input_name = session.get_inputs()[0].name
        vector = session.run(None, {input_name: tensor})[0].reshape(-1).astype(np.float32)
    except Exception as exc:
        raise RecognitionEvaluationError(f"AuraFace inference failed: {exc}") from exc
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise RecognitionEvaluationError("AuraFace returned an invalid embedding; expected 512 finite values")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RecognitionEvaluationError("AuraFace returned a zero or non-finite embedding norm")
    normalized = (vector.astype(np.float64) / norm).astype(np.float32)
    normalized_norm = float(np.linalg.norm(normalized.astype(np.float64)))
    if (
        normalized.shape != (512,)
        or not np.isfinite(normalized).all()
        or not np.isfinite(normalized_norm)
        or not np.isclose(normalized_norm, 1.0, rtol=1e-5, atol=1e-6)
    ):
        raise RecognitionEvaluationError("AuraFace embedding could not be normalized safely")
    return normalized


def evaluate_arcface(original: np.ndarray, protected: np.ndarray, faces, *, session=None) -> dict:
    """Compare original/protected images with the independent AuraFace model."""
    if original.shape != protected.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("AuraFace evaluation expects same-size RGB images")
    session = session if session is not None else load_arcface_session()
    results = []
    with _EVALUATION_LOCK:
        for index, face in enumerate(faces):
            before = arcface_embedding(session, original, face.landmarks)
            after = arcface_embedding(session, protected, face.landmarks)
            results.append({"face_index": index, "cosine_similarity": float(np.dot(before, after))})
    return {
        "model": "AuraFace ONNX (512-dimensional), ONNX Runtime CPUExecutionProvider",
        "cosine_similarity": float(np.mean([item["cosine_similarity"] for item in results])),
        "face_metrics": results,
        "interpretation": "This evaluator is independent of the FaceNet optimization surrogate. Similarity is sample- and model-specific; it does not establish general recognition resistance.",
    }
