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
_LOW_PRESENCE_DETECTOR = None
_LOW_PRESENCE_DETECTOR_LOCK = Lock()
LANDMARK_COUNT = 478
CROP_IOU_THRESHOLD = 0.5
LOW_FACE_PRESENCE_CONFIDENCE = 0.1
CENTER_CROP_REGIONS = (
    (0.30, 0.15, 0.70, 0.75),
    (0.275, 0.15, 0.725, 0.75),
)


class FaceDetectionError(RuntimeError):
    """Raised when the configured face detector cannot be used."""


@dataclass
class FaceObservation:
    bounding_box: tuple[int, int, int, int]
    normalized_box: tuple[float, float, float, float]
    landmarks: list[tuple[float, float, float]]
    aligned_crop: np.ndarray
    alignment_transform: np.ndarray | None = None


def _make_detector(model_path: Path = MODEL_PATH, *, min_face_presence_confidence: float = 0.5):
    if not model_path.is_file():
        raise FaceDetectionError(f"MediaPipe face model is missing: {model_path}")
    try:
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            min_face_presence_confidence=min_face_presence_confidence,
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


def _get_low_presence_detector():
    global _LOW_PRESENCE_DETECTOR
    if _LOW_PRESENCE_DETECTOR is None:
        with _LOW_PRESENCE_DETECTOR_LOCK:
            if _LOW_PRESENCE_DETECTOR is None:
                _LOW_PRESENCE_DETECTOR = _make_detector(
                    min_face_presence_confidence=LOW_FACE_PRESENCE_CONFIDENCE
                )
    return _LOW_PRESENCE_DETECTOR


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


def _observations_from_result(image: np.ndarray, result) -> list[FaceObservation]:
    height, width = image.shape[:2]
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


def _run_detector(image: np.ndarray, detector) -> list[FaceObservation]:
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
    try:
        with _INFERENCE_LOCK:
            result = detector.detect(mp_image)
    except FaceDetectionError:
        raise
    except Exception as exc:
        raise FaceDetectionError(f"MediaPipe face detection failed: {exc}") from exc
    return _observations_from_result(image, result)


def _valid_fallback_observation(face: FaceObservation) -> bool:
    if len(face.landmarks) != LANDMARK_COUNT:
        return False
    points = np.asarray(face.landmarks, dtype=np.float64)
    box = np.asarray(face.normalized_box, dtype=np.float64)
    if points.shape != (LANDMARK_COUNT, 3) or not np.isfinite(points).all() or not np.isfinite(box).all():
        return False
    pixel_box = np.asarray(face.bounding_box, dtype=np.float64)
    if pixel_box.shape != (4,) or not np.isfinite(pixel_box).all():
        return False
    if pixel_box[0] < 0 or pixel_box[1] < 0 or pixel_box[2] <= pixel_box[0] or pixel_box[3] <= pixel_box[1]:
        return False
    if not isinstance(face.aligned_crop, np.ndarray):
        return False
    if face.aligned_crop.shape != (OUTPUT_SIZE, OUTPUT_SIZE, 3) or face.aligned_crop.dtype != np.uint8:
        return False
    if face.alignment_transform is None:
        return False
    transform = np.asarray(face.alignment_transform, dtype=np.float64)
    if transform.shape != (2, 3) or not np.isfinite(transform).all():
        return False
    if np.any(points[:, :2] < -0.02) or np.any(points[:, :2] > 1.02):
        return False
    x0, y0, x1, y1 = box
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return bool(x1 > x0 and y1 > y0 and 0.003 <= area <= 0.8)


def _box_iou(a: FaceObservation, b: FaceObservation) -> float:
    ax0, ay0, ax1, ay1 = a.normalized_box
    bx0, by0, bx1, by1 = b.normalized_box
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _matching_observations(
    first: list[FaceObservation], second: list[FaceObservation], *, threshold: float = CROP_IOU_THRESHOLD
) -> list[FaceObservation]:
    """Return first-view observations with complete landmarks and one-to-one IoU matches."""
    first_valid = [face for face in first if _valid_fallback_observation(face)]
    second_valid = [face for face in second if _valid_fallback_observation(face)]
    pairs = sorted(
        ((_box_iou(a, b), i, j) for i, a in enumerate(first_valid) for j, b in enumerate(second_valid)),
        reverse=True,
    )
    used_first: set[int] = set()
    used_second: set[int] = set()
    matches = []
    for overlap, i, j in pairs:
        if overlap < threshold:
            break
        if i not in used_first and j not in used_second:
            matches.append(first_valid[i])
            used_first.add(i)
            used_second.add(j)
    return matches


def _deduplicate_observations(faces: list[FaceObservation], *, threshold: float = 0.8) -> list[FaceObservation]:
    accepted: list[FaceObservation] = []
    for face in faces:
        if not _valid_fallback_observation(face):
            continue
        if any(_box_iou(face, existing) >= threshold for existing in accepted):
            continue
        accepted.append(face)
    return accepted


def _center_crop(image: np.ndarray, region: tuple[float, float, float, float]):
    height, width = image.shape[:2]
    left, top, right, bottom = region
    x0, y0 = round(width * left), round(height * top)
    x1, y1 = round(width * right), round(height * bottom)
    return np.ascontiguousarray(image[y0:y1, x0:x1]), (x0, y0, x1, y1)


def _map_crop_observation(face: FaceObservation, bounds, image_shape) -> FaceObservation:
    x0, y0, x1, y1 = bounds
    crop_width, crop_height = x1 - x0, y1 - y0
    height, width = image_shape[:2]
    points = [
        (float(np.clip(x0 + x * crop_width, 0, width) / width),
         float(np.clip(y0 + y * crop_height, 0, height) / height),
         float(z * crop_width / width))
        for x, y, z in face.landmarks
    ]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    nx0, ny0, nx1, ny1 = min(xs), min(ys), max(xs), max(ys)
    box = (
        int(np.floor(nx0 * width)), int(np.floor(ny0 * height)),
        min(width, int(np.ceil(nx1 * width))), min(height, int(np.ceil(ny1 * height))),
    )
    transform = face.alignment_transform
    if transform is not None:
        crop_to_original = np.asarray(
            [[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        transform_homogeneous = np.vstack((np.asarray(transform, dtype=np.float64), [0.0, 0.0, 1.0]))
        transform = (transform_homogeneous @ crop_to_original)[:2]
    return FaceObservation(box, (nx0, ny0, nx1, ny1), points, face.aligned_crop, transform)


def _crop_observations(image: np.ndarray, detector) -> list[list[FaceObservation]]:
    views = []
    for region in CENTER_CROP_REGIONS:
        crop, bounds = _center_crop(image, region)
        detections = _run_detector(crop, detector)
        views.append([
            _map_crop_observation(face, bounds, image.shape)
            for face in detections if _valid_fallback_observation(face)
        ])
    return views


def _enhance_contrast(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2RGB)


def detect_faces(image: np.ndarray) -> list[FaceObservation]:
    """Detect faces with conservative fallbacks; unresolved images return an empty list."""
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty RGB image with 3 channels")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image")

    detector = _get_detector()
    original = np.ascontiguousarray(image)
    standard = _run_detector(original, detector)
    if standard:
        return standard

    crop_views = _crop_observations(original, detector)
    crop_matches = _deduplicate_observations(_matching_observations(crop_views[0], crop_views[1]))
    if crop_matches:
        return crop_matches

    enhanced = _enhance_contrast(original)
    contrast_faces = _run_detector(enhanced, detector)
    valid_contrast_faces = _deduplicate_observations(contrast_faces)
    if valid_contrast_faces:
        return valid_contrast_faces

    low_detector = _get_low_presence_detector()
    low_original = _run_detector(original, low_detector)
    low_enhanced = _run_detector(enhanced, low_detector)
    return _deduplicate_observations(_matching_observations(low_original, low_enhanced))
