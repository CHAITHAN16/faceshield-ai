"""CPU-only AuraFace evasion evaluation on explicitly consented local images.

Input layout is INPUT_DIR/<identity>/<image>. Images and derived pixels stay in
memory; only the requested JSON report is written. No models or datasets are
downloaded. AuraFace is both optimizer and evaluator, so results describe
AuraFace-specific evasion and do not establish general identity protection.

Example:
  backend/.venv/bin/python backend/tests/evaluate_consented_faces.py \
    ./consented_faces ./evaluation.json --consent-confirmed
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from backend.services.face_detection import detect_faces

MODEL_PATH = REPOSITORY_ROOT / "backend/models/recognition/auraface.onnx"
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}
ALIGNMENT_TARGET = np.float32([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])
ALIGNMENT_INDICES = (33, 263, 1, 61, 291)


def peak_rss_mib() -> float:
    # Linux ru_maxrss is KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_converted_model():
    """Convert the repository AuraFace graph once and freeze CPU weights."""
    try:
        import onnx
        import torch
        from onnx2torch import convert
    except ImportError as exc:
        raise RuntimeError(f"AuraFace conversion dependency unavailable: {exc}") from exc
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Local AuraFace model is missing: {MODEL_PATH}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    graph = onnx.load(str(MODEL_PATH), load_external_data=False)
    model = convert(graph).eval().cpu()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def align_face(image: np.ndarray, landmarks) -> tuple[np.ndarray, np.ndarray]:
    """Return the same 112px, five-landmark RGB alignment used by AuraFace eval."""
    height, width = image.shape[:2]
    source = np.float32([[landmarks[i][0] * width, landmarks[i][1] * height]
                         for i in ALIGNMENT_INDICES])
    transform, _ = cv2.estimateAffinePartial2D(source, ALIGNMENT_TARGET, method=cv2.LMEDS)
    if transform is None:
        raise RuntimeError("Could not align face using the five AuraFace landmarks")
    crop = cv2.warpAffine(image, transform, (112, 112), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(crop), transform


def _model_embedding(model, image_rgb: np.ndarray, torch):
    tensor = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1))).float().unsqueeze(0)
    tensor = (tensor - 127.5) / 127.5
    return _normalize_embedding(model(tensor), torch)


def _normalize_embedding(output, torch):
    if isinstance(output, (tuple, list)):
        output = output[0]
    output = output.reshape(output.shape[0], -1)
    return output / output.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _landmark_mask(landmarks, image_shape, transform: np.ndarray) -> np.ndarray:
    height, width = image_shape[:2]
    points = np.float32([[[x * width, y * height] for x, y, *_ in landmarks]])
    aligned_points = cv2.transform(points, transform)[0]
    hull = cv2.convexHull(np.rint(aligned_points).astype(np.int32))
    mask = np.zeros((112, 112), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.5).astype(np.float32) / 255.0
    return np.clip(mask, 0.0, 1.0)[None, None, :, :]


def optimize_aligned_crop(clean_crop: np.ndarray, model, *, epsilon: float,
                          steps: int, step_size: float, candidate_crop: np.ndarray | None = None,
                          mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Minimize clean/candidate AuraFace cosine with projected sign-gradient steps."""
    import torch

    if epsilon <= 0 or steps < 1 or step_size <= 0:
        raise ValueError("epsilon, steps and step_size must be positive")
    clean = torch.from_numpy(np.ascontiguousarray(clean_crop)).float().unsqueeze(0)
    initial = clean if candidate_crop is None else torch.from_numpy(
        np.ascontiguousarray(candidate_crop)
    ).float().unsqueeze(0)
    with torch.no_grad():
        clean_embedding = _model_embedding(model, clean_crop, torch)
    candidate = initial.detach().clone()
    if mask is not None:
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.float32))
    else:
        mask_tensor = None

    initial_delta = candidate - clean
    if float(initial_delta.abs().max().item()) > epsilon + 1e-4:
        candidate = clean + initial_delta.clamp(-epsilon, epsilon)
    candidate = candidate.clamp(0.0, 255.0)
    for _ in range(steps):
        candidate = candidate.detach().requires_grad_(True)
        candidate_tensor = (candidate.permute(0, 3, 1, 2) - 127.5) / 127.5
        embedding = _normalize_embedding(model(candidate_tensor), torch)
        similarity = torch.nn.functional.cosine_similarity(clean_embedding, embedding, dim=1).mean()
        gradient = torch.autograd.grad(similarity, candidate, only_inputs=True)[0]
        if not bool(torch.isfinite(gradient).all().item()) or not bool(torch.count_nonzero(gradient).item()):
            raise RuntimeError("AuraFace candidate-image gradient was non-finite or zero")
        with torch.no_grad():
            update = candidate - step_size * gradient.sign()
            delta = (update - clean).clamp(-epsilon, epsilon)
            if mask_tensor is not None:
                delta = delta * mask_tensor.permute(0, 2, 3, 1)
            candidate = (clean + delta).clamp(0.0, 255.0)

    result = candidate.detach()[0].cpu().numpy()
    measured = np.abs(result - clean_crop.astype(np.float32))
    if float(measured.max(initial=0.0)) > epsilon + 1e-4:
        raise RuntimeError("Aligned crop perturbation exceeded configured bound")
    return result, {
        "crop_initial_linf_pixel_values": float(initial_delta.abs().max().item()),
        "crop_final_linf_pixel_values": float(measured.max(initial=0.0)),
    }


def map_aligned_delta_to_image(crop_delta: np.ndarray, transform: np.ndarray,
                               image_shape: tuple[int, ...], epsilon: float) -> np.ndarray:
    """Warp an aligned RGB delta into source coordinates and preserve its bound."""
    inverse = cv2.invertAffineTransform(transform)
    height, width = image_shape[:2]
    mapped = cv2.warpAffine(crop_delta.astype(np.float32), inverse, (width, height),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))
    return np.clip(mapped, -epsilon, epsilon)


def optimize_image(original: np.ndarray, faces, model, *, epsilon: float,
                   steps: int, step_size: float) -> tuple[np.ndarray, list[dict]]:
    protected = original.astype(np.float32).copy()
    face_stats = []
    for index, face in enumerate(faces):
        clean_crop, transform = align_face(original, face.landmarks)
        current_crop, _ = align_face(np.rint(protected).astype(np.uint8), face.landmarks)
        mask = _landmark_mask(face.landmarks, original.shape, transform)
        optimized_crop, optimizer_stats = optimize_aligned_crop(
            clean_crop, model, epsilon=epsilon, steps=steps, step_size=step_size,
            candidate_crop=current_crop, mask=mask,
        )
        # Add only this face's adjustment to the accumulated source image;
        # overlapping face crops may already contain earlier perturbations.
        crop_delta = optimized_crop - current_crop.astype(np.float32)
        source_delta = map_aligned_delta_to_image(crop_delta, transform, original.shape, epsilon)
        protected = np.clip(protected + source_delta,
                            original.astype(np.float32) - epsilon,
                            original.astype(np.float32) + epsilon)
        protected = np.clip(protected, 0.0, 255.0)
        face_stats.append({"face_index": index, **optimizer_stats})
    return np.rint(protected).astype(np.uint8), face_stats


def compare_face_embeddings(model, original: np.ndarray, protected: np.ndarray, faces) -> list[dict]:
    import torch

    metrics = []
    for index, face in enumerate(faces):
        clean_crop, _ = align_face(original, face.landmarks)
        protected_crop, _ = align_face(protected, face.landmarks)
        with torch.no_grad():
            clean_embedding = _model_embedding(model, clean_crop, torch)
            protected_embedding = _model_embedding(model, protected_crop, torch)
            cosine = torch.nn.functional.cosine_similarity(clean_embedding, protected_embedding, dim=1).item()
        metrics.append({"face_index": index, "cosine_similarity": float(cosine)})
    return metrics


def quality_metrics(original: np.ndarray, protected: np.ndarray, epsilon: float) -> dict:
    delta = protected.astype(np.int16) - original.astype(np.int16)
    absolute = np.abs(delta)
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    a, b = original.astype(np.float32), protected.astype(np.float32)
    ma, mb = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    va = cv2.GaussianBlur(a * a, (11, 11), 1.5) - ma * ma
    vb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mb * mb
    vab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * vab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    measured_linf = int(absolute.max(initial=0))
    return {
        "psnr_db": 100.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse)),
        "ssim": float(np.mean(ssim)),
        "perturbation": {
            "configured_epsilon_pixel_values": float(epsilon),
            "measured_linf_pixel_values": measured_linf,
            "mean_absolute_pixel_values": float(absolute.mean()),
            "within_bound": bool(measured_linf <= epsilon),
        },
    }


def transform_pair(original: np.ndarray, protected: np.ndarray, transform: str) -> tuple[np.ndarray, np.ndarray]:
    if transform == "jpeg_quality_85":
        pair = []
        for image in (original, protected):
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            pair.append(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
        return pair[0], pair[1]
    if transform == "resize_75pct_roundtrip":
        height, width = original.shape[:2]
        size = (max(1, round(width * 0.75)), max(1, round(height * 0.75)))
        pair = []
        for image in (original, protected):
            reduced = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            pair.append(cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR))
        return pair[0], pair[1]
    raise ValueError(f"Unknown transform: {transform}")


def evaluate_transformed_pair(original: np.ndarray, protected: np.ndarray, model) -> dict:
    faces = detect_faces(original)
    if not faces:
        raise RuntimeError("no face detected after transformation")
    per_face = compare_face_embeddings(model, original, protected, faces)
    return {"detected_face_count": len(faces), "face_metrics": per_face,
            "mean_cosine_similarity": float(np.mean([x["cosine_similarity"] for x in per_face]))}


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def run(input_dir: Path, epsilon: float, steps: int, step_size: float) -> dict:
    started = time.perf_counter()
    files = sorted(path for path in input_dir.glob("*/*")
                   if path.is_file() and path.suffix.lower() in SUPPORTED)
    model = None
    model_load_seconds = 0.0
    model_load_error = None
    if files:
        try:
            model_start = time.perf_counter()
            model = load_converted_model()
            model_load_seconds = time.perf_counter() - model_start
        except Exception as exc:
            model_load_error = f"{type(exc).__name__}: {exc}"

    identities: dict[str, list[dict]] = defaultdict(list)
    image_results = []
    for path in files:  # Sequential processing keeps memory bounded.
        identity = path.parent.name
        image_start = time.perf_counter()
        entry: dict = {"identity_id": identity,
                       "image": path.relative_to(input_dir).as_posix(),
                       "status": "error"}
        try:
            if model is None:
                raise RuntimeError(f"AuraFace PyTorch model unavailable: {model_load_error}")
            original = load_rgb(path)
            faces = detect_faces(original)
            if not faces:
                raise RuntimeError("no face detected")
            optimization_start = time.perf_counter()
            protected, optimizer_stats = optimize_image(
                original, faces, model, epsilon=epsilon, steps=steps, step_size=step_size
            )
            optimization_seconds = time.perf_counter() - optimization_start
            face_metrics = compare_face_embeddings(model, original, protected, faces)
            similarity = float(np.mean([x["cosine_similarity"] for x in face_metrics]))
            quality = quality_metrics(original, protected, epsilon)
            robustness = {}
            for transform in ("jpeg_quality_85", "resize_75pct_roundtrip"):
                transform_start = time.perf_counter()
                try:
                    transformed_original, transformed_protected = transform_pair(original, protected, transform)
                    robustness[transform] = evaluate_transformed_pair(
                        transformed_original, transformed_protected, model
                    )
                    robustness[transform].update({
                        "status": "success",
                        "processing_seconds": time.perf_counter() - transform_start,
                    })
                except Exception as exc:
                    robustness[transform] = {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "processing_seconds": time.perf_counter() - transform_start,
                    }
            entry.update({
                "status": "success",
                "dimensions": {"width": int(original.shape[1]), "height": int(original.shape[0])},
                "face_count": len(faces),
                "processing_seconds": {
                    "optimization": optimization_seconds,
                    "total_image": time.perf_counter() - image_start,
                },
                "auraface_specific_evasion": {
                    "model": "AuraFace ONNX converted to PyTorch; CPU",
                    "original_protected_mean_cosine_similarity": similarity,
                    "face_metrics": face_metrics,
                    "optimization": optimizer_stats,
                    "interpretation": "AuraFace-specific evasion only; not evidence of general identity protection.",
                },
                "quality": quality,
                "robustness": robustness,
            })
            if not quality["perturbation"]["within_bound"]:
                entry["status"] = "error"
                entry["error"] = "final full-resolution image exceeded configured perturbation bound"
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["processing_seconds"] = {"total_image": time.perf_counter() - image_start}
        image_results.append(entry)
        identities[identity].append(entry)

    successful = [item for item in image_results if item["status"] == "success"]
    identity_results = []
    for identity, entries in sorted(identities.items()):
        valid = [item for item in entries if item["status"] == "success"]
        identity_results.append({
            "identity_id": identity,
            "images_seen": len(entries),
            "images_successful": len(valid),
            "mean_auraface_original_protected_cosine": mean_or_none([
                item["auraface_specific_evasion"]["original_protected_mean_cosine_similarity"]
                for item in valid
            ]),
        })
    return {
        "schema_version": 1,
        "evaluation": {
            "status": "completed" if successful else "no_successful_images",
            "input_images": len(files),
            "successful_images": len(successful),
            "failed_images": len(image_results) - len(successful),
            "identity_count": len(identities),
            "cpu_only": True,
            "models_downloaded": False,
            "consent": "Operator confirmed that all supplied images are appropriately consented for this evaluation.",
            "settings": {"epsilon_pixel_values": epsilon, "steps": steps, "step_size": step_size,
                         "robustness_transforms": ["jpeg_quality_85", "resize_75pct_roundtrip"]},
            "model_loading": {"load_seconds": model_load_seconds, "error": model_load_error,
                              "converted_once_for_run": model is not None},
            "processing_seconds_total": time.perf_counter() - started,
            "peak_process_rss_mib": peak_rss_mib(),
            "independent_model_validation": {
                "available": False,
                "reason": "AuraFace is both optimizer and evaluator; no second local recognition model is configured. No model was downloaded.",
                "conclusion": "Results show AuraFace-specific evasion only and do not demonstrate general identity protection.",
            },
        },
        "identities": identity_results,
        "images": image_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Local directory with <identity>/<image> files")
    parser.add_argument("report_path", type=Path, help="Destination for structured JSON report")
    parser.add_argument("--consent-confirmed", action="store_true",
                        help="Confirm supplied images have appropriate consent")
    parser.add_argument("--epsilon", type=float, default=4.0,
                        help="Maximum RGB perturbation in pixel values, 1..16")
    parser.add_argument("--steps", type=int, default=2, help="Optimization iterations, 1..40")
    parser.add_argument("--step-size", type=float, default=1.0,
                        help="Gradient step size in pixel values")
    args = parser.parse_args()
    if not args.consent_confirmed:
        parser.error("--consent-confirmed is required; use only appropriately consented local images")
    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    if not 1 <= args.epsilon <= 16 or not 1 <= args.steps <= 40 or not 0 < args.step_size <= args.epsilon:
        parser.error("epsilon must be 1..16, steps 1..40, and step-size greater than 0 and no more than epsilon")
    report = run(args.input_dir, args.epsilon, args.steps, args.step_size)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report_path), "status": report["evaluation"]["status"],
                      "images": report["evaluation"]["input_images"],
                      "successful": report["evaluation"]["successful_images"],
                      "failed": report["evaluation"]["failed_images"]}))
    return 0 if report["evaluation"]["status"] == "completed" else 1


# These tests are intentionally colocated so the requested single-file scope
# includes regression checks for projection and inverse alignment mapping.
def test_optimizer_respects_pixel_linf_bound():
    import torch

    class TinyEmbedding(torch.nn.Module):
        def forward(self, tensor):
            pooled = tensor.mean(dim=(2, 3))
            weights = tensor.new_tensor([[1.0, 0.2, -0.1], [-0.3, 0.8, 0.2], [0.1, -0.2, 0.9]])
            return pooled @ weights

    clean = np.full((112, 112, 3), 128, dtype=np.uint8)
    clean[25:80, 35:75] = (150, 100, 130)
    result, _ = optimize_aligned_crop(clean, TinyEmbedding(), epsilon=3.0, steps=2,
                                      step_size=1.0)
    assert float(np.max(np.abs(result - clean.astype(np.float32)))) <= 3.0001


def test_alignment_delta_maps_back_to_source_coordinates_with_bound():
    transform = np.float32([[1, 0, 5], [0, 1, 3]])
    crop_delta = np.zeros((112, 112, 3), dtype=np.float32)
    crop_delta[20:30, 15:25] = 2.0
    mapped = map_aligned_delta_to_image(crop_delta, transform, (112, 112, 3), epsilon=2.0)
    assert mapped.shape == crop_delta.shape
    assert np.allclose(mapped[17:27, 10:20], 2.0)
    assert float(np.max(np.abs(mapped))) <= 2.0


def test_quality_metrics_report_psnr_ssim_and_actual_bound():
    original = np.full((24, 24, 3), 100, dtype=np.uint8)
    protected = original.copy()
    protected[8:12, 8:12] += 2
    metrics = quality_metrics(original, protected, epsilon=2.0)
    assert metrics["psnr_db"] > 0
    assert 0 <= metrics["ssim"] <= 1
    assert metrics["perturbation"]["measured_linf_pixel_values"] == 2
    assert metrics["perturbation"]["within_bound"] is True


def test_jpeg_and_resize_transforms_preserve_pair_dimensions():
    original = np.full((32, 40, 3), 120, dtype=np.uint8)
    protected = original.copy()
    protected[10:20, 10:20] = 124
    for transform in ("jpeg_quality_85", "resize_75pct_roundtrip"):
        transformed_original, transformed_protected = transform_pair(original, protected, transform)
        assert transformed_original.shape == original.shape
        assert transformed_protected.shape == original.shape


if __name__ == "__main__":
    raise SystemExit(main())
