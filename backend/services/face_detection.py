"""CPU face detection and aligned-crop utilities backed by MediaPipe Tasks."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mediapipe" / "face_landmarker.task"
OUTPUT_SIZE = 160
_DETECTOR = None
_DETECTOR_LOCK = Lock()
_INFERENCE_LOCK = Lock()


class FaceDetectionError(RuntimeError):
    """Raised when the configured face detector cannot be used."""


@dataclass
class FaceObservation:
    bounding_box: tuple[int, int, int, int]
    normalized_box: tuple[float, float, float, float]
    landmarks: list[tuple[float, float, float]]
    aligned_crop: np.ndarray
    alignment_transform: np.ndarray | None = None


def _make_detector(model_path: Path = MODEL_PATH):
    if not model_path.is_file():
        raise FaceDetectionError(f"MediaPipe face model is missing: {model_path}")
    try:
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        return vision.FaceLandmarker.create_from_options(options)
    except Exception as exc:
        raise FaceDetectionError(f"Could not initialize MediaPipe Face Landmarker: {exc}") from exc


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        with _DETECTOR_LOCK:
            if _DETECTOR is None:
                _DETECTOR = _make_detector()
    return _DETECTOR


def load_face_detector():
    """Return the process-wide detector, loading the local model once if needed."""
    return _get_detector()


def _aligned_crop_with_transform(image: np.ndarray, points: list[tuple[float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    # MediaPipe Face Mesh indices for outer eye corners and chin.
    source = np.float32([
        [points[33][0] * width, points[33][1] * height],
        [points[263][0] * width, points[263][1] * height],
        [points[152][0] * width, points[152][1] * height],
    ])
    target = np.float32([[48, 58], [112, 58], [80, 137]])
    transform = cv2.getAffineTransform(source, target)
    crop = cv2.warpAffine(
        image, transform, (OUTPUT_SIZE, OUTPUT_SIZE),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    if crop.shape != (OUTPUT_SIZE, OUTPUT_SIZE, 3) or crop.size == 0:
        raise FaceDetectionError("Could not create a valid aligned face crop")
    return np.ascontiguousarray(crop), transform


def _aligned_crop(image: np.ndarray, points: list[tuple[float, float, float]]) -> np.ndarray:
    """Return the aligned 160px crop, preserving the original helper contract."""
    crop, _ = _aligned_crop_with_transform(image, points)
    return crop


def detect_faces(image: np.ndarray) -> list[FaceObservation]:
    """Detect every face in an 8-bit RGB image and return coordinates and aligned crops."""
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty RGB image with 3 channels")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image")
    height, width = image.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
    try:
        with _INFERENCE_LOCK:
            result = _get_detector().detect(mp_image)
    except FaceDetectionError:
        raise
    except Exception as exc:
        raise FaceDetectionError(f"MediaPipe face detection failed: {exc}") from exc

    observations = []
    for face_landmarks in result.face_landmarks:
        points = [(float(p.x), float(p.y), float(p.z)) for p in face_landmarks]
        x0 = min(p[0] for p in points); y0 = min(p[1] for p in points)
        x1 = max(p[0] for p in points); y1 = max(p[1] for p in points)
        nx0 = float(np.clip(x0, 0, 1)); ny0 = float(np.clip(y0, 0, 1))
        nx1 = float(np.clip(x1, 0, 1)); ny1 = float(np.clip(y1, 0, 1))
        box = (int(nx0 * width), int(ny0 * height), min(width, int(np.ceil(nx1 * width))), min(height, int(np.ceil(ny1 * height))))
        crop, transform = _aligned_crop_with_transform(image, points)
        observations.append(FaceObservation(box, (nx0, ny0, nx1, ny1), points, crop, transform))
    return observations
