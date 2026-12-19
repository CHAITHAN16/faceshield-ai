"""CPU research prototype for FaceNet feature-disruption experiments.

The objective minimizes cosine similarity to the clean FaceNet embedding. This
is a model-specific evasion experiment, not evidence of general identity
protection or Fawkes-style training-time poisoning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

FACE_SIZE = 160
DEFAULT_EPSILON = 8.0  # pixel values on [0, 255], equivalent to 8/255
DEFAULT_STEPS = 8
DEFAULT_STEP_SIZE = 1.0
FACENET_CHECKPOINT = Path.home() / ".cache" / "torch" / "checkpoints" / "20180402-114759-vggface2.pt"

_MODEL_LOCK = Lock()
_INFERENCE_LOCK = Lock()
_FACENET = None


class ProtectionError(RuntimeError):
    """Raised when a protection model cannot be loaded or run."""


@dataclass
class ProtectionResult:
    image: np.ndarray
    metrics: dict
    face_count: int


def validate_parameters(epsilon: float, steps: int, step_size: float) -> None:
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float, np.number)) or not np.isfinite(epsilon) or epsilon < 1 or epsilon > 16:
        raise ValueError("epsilon must be at least 1 and no more than 16 pixel values")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 40:
        raise ValueError("steps must be an integer between 1 and 40")
    if isinstance(step_size, bool) or not isinstance(step_size, (int, float, np.number)) or not np.isfinite(step_size) or step_size <= 0 or step_size > epsilon:
        raise ValueError("step_size must be greater than 0 and no more than epsilon")


def load_facenet_model():
    """Load the fixed InceptionResnetV1 VGGFace2 model from the local cache."""
    global _FACENET
    if _FACENET is None:
        with _MODEL_LOCK:
            if _FACENET is None:
                if not FACENET_CHECKPOINT.is_file():
                    raise ProtectionError(
                        f"FaceNet VGGFace2 checkpoint is missing: {FACENET_CHECKPOINT}. "
                        "Install the approved checkpoint into the user model cache before use."
                    )
                try:
                    from facenet_pytorch import InceptionResnetV1

                    model = InceptionResnetV1(pretrained=None, classify=False)
                    import torch

                    torch.set_num_threads(min(4, torch.get_num_threads()))
                    state = torch.load(FACENET_CHECKPOINT, map_location="cpu", weights_only=True)
                    model.load_state_dict(state)
                    for parameter in model.parameters():
                        parameter.requires_grad_(False)
                    _FACENET = model.eval().cpu()
                except Exception as exc:
                    raise ProtectionError(f"Could not initialize FaceNet VGGFace2 model: {exc}") from exc
    return _FACENET


def _facenet_embedding(model, crop: np.ndarray, *, gradient: bool = False):
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float().unsqueeze(0)
    tensor = (tensor - 127.5) / 128.0
    if gradient:
        return model(tensor)[0]
    with torch.inference_mode():
        vector = model(tensor)[0]
    return vector / vector.norm(p=2).clamp_min(1e-12)


def _face_mask(points: list[tuple[float, float, float]], size: int = FACE_SIZE) -> np.ndarray:
    coords = np.float32([[x * size, y * size] for x, y, _ in points])
    hull = cv2.convexHull(np.rint(coords).astype(np.int32))
    hard = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(hard, hull, 255)
    # A softly feathered boundary avoids a sharp perturbation seam.
    soft = cv2.GaussianBlur(hard, (0, 0), sigmaX=2.0).astype(np.float32) / 255.0
    return np.clip(soft, 0.0, 1.0)[..., None]


def _optimize_crop(crop: np.ndarray, points, model, epsilon: float, steps: int, step_size: float):
    import torch

    original = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float().unsqueeze(0)
    mask = torch.from_numpy(_face_mask(points).transpose(2, 0, 1)).float().unsqueeze(0)
    clean = ((original - 127.5) / 128.0)
    with torch.no_grad():
        clean_embedding = model(clean)[0]
        clean_embedding = clean_embedding / clean_embedding.norm(p=2).clamp_min(1e-12)
    delta = torch.zeros_like(original)
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        candidate = torch.clamp(original + delta, 0.0, 255.0)
        candidate = (candidate - 127.5) / 128.0
        embedding = model(candidate)[0]
        embedding = embedding / embedding.norm(p=2).clamp_min(1e-12)
        cosine = torch.sum(clean_embedding * embedding)
        gradient = torch.autograd.grad(cosine, delta, only_inputs=True)[0]
        with torch.no_grad():
            delta = torch.clamp(delta - step_size * gradient.sign(), -epsilon, epsilon) * mask
            # Pixel range clipping can only reduce the perturbation magnitude.
            delta = torch.clamp(original + delta, 0.0, 255.0) - original
    with torch.no_grad():
        protected = torch.clamp(original + delta, 0.0, 255.0)
    return protected[0].permute(1, 2, 0).cpu().numpy(), delta[0].permute(1, 2, 0).cpu().numpy()


def _cosine(first, second) -> float:
    import torch

    with torch.inference_mode():
        a = first / first.norm(p=2).clamp_min(1e-12)
        b = second / second.norm(p=2).clamp_min(1e-12)
        return float(torch.sum(a * b).item())


def _ssim_rgb(original: np.ndarray, protected: np.ndarray) -> float:
    a = original.astype(np.float32)
    b = protected.astype(np.float32)
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    sigma_a = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a * mu_a
    sigma_b = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b * mu_b
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (sigma_a + sigma_b + c2))
    return float(np.mean(score))


def _align_with_transform(image: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(image, transform, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def evaluate_protected_image(original: np.ndarray, output: np.ndarray, faces, epsilon: float, *, facenet=None, processing_time: float = 0.0) -> dict:
    """Measure the actual RGB artifact against the source and FaceNet surrogate."""
    facenet = facenet if facenet is not None else load_facenet_model()
    with _INFERENCE_LOCK:
        face_metrics = []
        for index, face in enumerate(faces):
            clean_crop = _align_with_transform(original, face.alignment_transform)
            protected_crop = _align_with_transform(output, face.alignment_transform)
            clean_embedding = _facenet_embedding(facenet, clean_crop)
            protected_embedding = _facenet_embedding(facenet, protected_crop)
            face_metrics.append({
                "face_index": index,
                "facenet_cosine_similarity": _cosine(clean_embedding, protected_embedding),
            })
    difference = output.astype(np.int16) - original.astype(np.int16)
    absolute = np.abs(difference)
    mse = float(np.mean(np.square(difference.astype(np.float64))))
    return {
        "facenet_cosine_similarity": float(np.mean([m["facenet_cosine_similarity"] for m in face_metrics])),
        "psnr_db": 100.0 if mse == 0 else float(10.0 * np.log10((255.0**2) / mse)),
        "ssim": _ssim_rgb(original, output),
        "perturbation": {
            "epsilon_max_pixel_values": float(epsilon),
            "measured_linf_pixel_values": int(np.max(absolute)),
            "mean_absolute_pixel_values": float(np.mean(absolute)),
        },
        "processing_time_seconds": round(processing_time, 4),
        "face_metrics": face_metrics,
        "surrogate_model": "FaceNet InceptionResnetV1 VGGFace2, 512-dimensional embedding",
        "interpretation": "This is the FaceNet optimization surrogate only. Similarity changes are model- and sample-specific and do not establish general identity protection.",
    }


def protect_image(
    image: np.ndarray,
    faces,
    *,
    epsilon: float = DEFAULT_EPSILON,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
    facenet=None,
) -> ProtectionResult:
    """Reduce per-face FaceNet cosine similarity while bounding RGB delta in L-infinity."""
    validate_parameters(epsilon, steps, step_size)
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty 8-bit RGB image")
    if not faces:
        raise ValueError("No face was detected; no protection was applied")
    start = time.perf_counter()
    facenet = facenet if facenet is not None else load_facenet_model()
    original = image.copy()
    protected = image.astype(np.float32).copy()
    with _INFERENCE_LOCK:
        for face in faces:
            transform = face.alignment_transform
            if transform is None:
                raise ProtectionError("Face alignment transform is unavailable for this detection")
            clean_crop = _align_with_transform(original, transform)
            mapped = cv2.transform(
                np.float32([[[x * image.shape[1], y * image.shape[0]] for x, y, _ in face.landmarks]]),
                transform,
            )[0]
            points_crop = [(float(x / FACE_SIZE), float(y / FACE_SIZE), 0.0) for x, y in mapped]
            protected_crop, crop_delta = _optimize_crop(clean_crop, points_crop, facenet, epsilon, steps, step_size)

            # Warp the masked crop delta back into the source image coordinate system.
            inverse = cv2.invertAffineTransform(transform)
            source_delta = cv2.warpAffine(
                crop_delta.astype(np.float32), inverse, (image.shape[1], image.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
            )
            protected = protected + source_delta
            protected = np.clip(protected, original.astype(np.float32) - epsilon, original.astype(np.float32) + epsilon)
            protected = np.clip(protected, 0, 255)
    output = np.rint(protected).astype(np.uint8)
    metrics = evaluate_protected_image(original, output, faces, epsilon, facenet=facenet,
                                       processing_time=time.perf_counter() - start)
    return ProtectionResult(output, metrics, len(faces))
