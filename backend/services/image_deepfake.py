"""CPU inference for the DeepfakeBench Xception facial manipulation model."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import torch

from backend.services import face_detection
from backend.services._deepfakebench_xception import DeepfakeBenchXception

logger = logging.getLogger(__name__)
MODEL_NAME = "DeepfakeBench Xception (FaceForensics++ c23)"
MODEL_VERSION = "DeepfakeBench v1.0.1"
SCORE_DEFINITION = (
    "Uncalibrated softmax output for the model's manipulated/fake class (class 1). "
    "This score is not a calibrated confidence or probability of real-world manipulation."
)
LOW_SCORE_THRESHOLD = 0.35
HIGH_SCORE_THRESHOLD = 0.65
INPUT_SIZE = 256
DEFAULT_CHECKPOINT = Path.home() / ".cache" / "faceshield-ai" / "models" / "image-deepfake" / "xception_best.pth"
CHECKPOINT_PATH = Path(os.environ.get("FACESHIELD_XCEPTION_CHECKPOINT", DEFAULT_CHECKPOINT)).expanduser()
_MODEL = None
_MODEL_LOCK = Lock()
_INFERENCE_LOCK = Lock()


class ImageDeepfakeError(RuntimeError):
    """Raised when model loading or inference fails."""


def load_model():
    """Load and cache the pinned CPU checkpoint, without fetching weights."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                if not CHECKPOINT_PATH.is_file():
                    raise ImageDeepfakeError("Image manipulation model checkpoint is missing")
                try:
                    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
                    if not isinstance(checkpoint, dict):
                        raise ValueError("checkpoint is not a state dictionary")
                    keys = tuple(checkpoint)
                    if keys and all(key.startswith("backbone.") for key in keys):
                        checkpoint = {key.removeprefix("backbone."): value for key, value in checkpoint.items()}
                    elif any(key.startswith("backbone.") for key in keys):
                        raise ValueError("checkpoint mixes wrapped and unwrapped parameter keys")
                    model = DeepfakeBenchXception()
                    model.load_state_dict(checkpoint, strict=True)
                    model.eval()
                    _MODEL = model
                except Exception as exc:
                    logger.exception("Could not load image manipulation checkpoint")
                    raise ImageDeepfakeError("Image manipulation model checkpoint could not be loaded") from exc
    return _MODEL


def _preprocess(crops: list[np.ndarray]) -> torch.Tensor:
    inputs = []
    for crop in crops:
        if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3 or crop.size == 0:
            raise ValueError("Face detector returned an invalid aligned crop")
        resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        normalized = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        inputs.append(np.transpose(normalized, (2, 0, 1)))
    return torch.from_numpy(np.ascontiguousarray(np.stack(inputs), dtype=np.float32))


def _prediction(score: float) -> str:
    if score <= LOW_SCORE_THRESHOLD:
        return "potentially_real"
    if score >= HIGH_SCORE_THRESHOLD:
        return "potentially_manipulated"
    return "uncertain"


def analyze_image(image_rgb: np.ndarray) -> dict:
    """Analyse each aligned face and return an explicitly uncalibrated score."""
    started = perf_counter()
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    try:
        faces = face_detection.detect_faces(image_rgb)
        if not faces:
            return {
                "success": True,
                "prediction": "uncertain",
                "raw_model_score": None,
                "score_interpretation": SCORE_DEFINITION,
                "score_aggregation": "No score is available because no face was detected.",
                "thresholds": {"potentially_real_max": LOW_SCORE_THRESHOLD, "potentially_manipulated_min": HIGH_SCORE_THRESHOLD},
                "face_count": 0,
                "face_scores": [],
                "model": {"name": MODEL_NAME, "version": MODEL_VERSION},
                "processing_time_seconds": round(perf_counter() - started, 4),
                "message": "No face was detected, so the facial manipulation model could not assess this image.",
            }

        model = load_model()
        tensor = _preprocess([face.aligned_crop for face in faces])
        with _INFERENCE_LOCK, torch.inference_mode():
            logits = model(tensor)
            if logits.ndim != 2 or logits.shape != (len(faces), 2):
                raise ValueError("Image model returned an invalid output shape")
            scores = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        if not all(np.isfinite(score) for score in scores):
            raise ValueError("Image model returned a non-finite score")
        face_scores = [round(float(score), 6) for score in scores]
        # Conservative aggregation: any face receiving a high fake-class score
        # raises the image-level score; per-face outputs remain visible.
        raw_score = max(face_scores)
        return {
            "success": True,
            "prediction": _prediction(raw_score),
            "raw_model_score": raw_score,
            "score_interpretation": SCORE_DEFINITION,
            "score_aggregation": "Maximum fake-class score across detected faces.",
            "thresholds": {"potentially_real_max": LOW_SCORE_THRESHOLD, "potentially_manipulated_min": HIGH_SCORE_THRESHOLD},
            "face_count": len(face_scores),
            "face_scores": face_scores,
            "model": {"name": MODEL_NAME, "version": MODEL_VERSION},
            "processing_time_seconds": round(perf_counter() - started, 4),
            "message": "This model analyses facial manipulation patterns and is not a general detector for every AI-generated image.",
        }
    except (ImageDeepfakeError, ValueError):
        raise
    except face_detection.FaceDetectionError as exc:
        raise ImageDeepfakeError("Face detection is temporarily unavailable") from exc
    except Exception as exc:
        logger.exception("Image manipulation inference failed")
        raise ImageDeepfakeError("Image manipulation analysis failed") from exc


def model_ready():
    """Readiness loader hook for the shared model status endpoint."""
    return load_model()
