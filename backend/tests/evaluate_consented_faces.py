"""Offline, CPU-only evaluation on explicitly supplied consented images.

Input layout: INPUT_DIR/<identity>/<image files>. Images and derived pixels are
kept in memory; only the requested JSON report is written. No model or dataset
is downloaded. The local FaceNet checkpoint required by protect_image and the
repository AuraFace and MediaPipe files must already be present.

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

# Direct execution sets sys.path to backend/tests; add the repository root so
# the evaluator can reuse existing services without installation changes.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from backend.services.face_detection import detect_faces
from backend.services.identity_protection import protect_image
from backend.services.recognition_evaluation import evaluate_arcface

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}


def peak_rss_mib() -> float:
    # Linux ru_maxrss is KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def quality_metrics(original: np.ndarray, protected: np.ndarray, epsilon: float) -> dict:
    delta = protected.astype(np.int16) - original.astype(np.int16)
    abs_delta = np.abs(delta)
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    # SSIM definition matching the production evaluator, kept local to this POC.
    a, b = original.astype(np.float32), protected.astype(np.float32)
    ma, mb = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    va = cv2.GaussianBlur(a * a, (11, 11), 1.5) - ma * ma
    vb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mb * mb
    vab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * vab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return {
        "psnr_db": 100.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse)),
        "ssim": float(np.mean(ssim)),
        "perturbation": {
            "configured_epsilon_pixel_values": float(epsilon),
            "measured_linf_pixel_values": int(abs_delta.max(initial=0)),
            "mean_absolute_pixel_values": float(abs_delta.mean()),
            "within_bound": bool(abs_delta.max(initial=0) <= epsilon),
        },
    }


def transform_pair(original: np.ndarray, protected: np.ndarray, transform: str) -> tuple[np.ndarray, np.ndarray]:
    if transform == "jpeg_quality_85":
        result = []
        for image in (original, protected):
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            result.append(cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        return result[0], result[1]
    if transform == "resize_75pct_roundtrip":
        height, width = original.shape[:2]
        small = (max(1, round(width * 0.75)), max(1, round(height * 0.75)))
        pair = []
        for image in (original, protected):
            reduced = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
            pair.append(cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR))
        return pair[0], pair[1]
    raise ValueError(f"Unknown transform: {transform}")


def evaluate_pair(original: np.ndarray, protected: np.ndarray) -> dict:
    # Re-detect the source of each transformed pair and compare both artifacts
    # at exactly those source landmarks. Detection and alignment failures are
    # recorded at the transform boundary by the caller.
    faces = detect_faces(original)
    if not faces:
        raise RuntimeError("no face detected after transformation")
    result = evaluate_arcface(original, protected, faces)
    result["detected_face_count"] = len(faces)
    return result


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def run(input_dir: Path, epsilon: float, steps: int, step_size: float) -> dict:
    started = time.perf_counter()
    files = sorted(p for p in input_dir.glob("*/*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    identities: dict[str, list[dict]] = defaultdict(list)
    image_results = []
    for path in files:
        identity = path.parent.name
        image_start = time.perf_counter()
        entry: dict = {"identity_id": identity, "image": path.relative_to(input_dir).as_posix()}
        try:
            original = load_rgb(path)
            faces = detect_faces(original)
            if not faces:
                raise RuntimeError("no face detected")
            protected_result = protect_image(original, faces, epsilon=epsilon, steps=steps, step_size=step_size)
            protected = protected_result.image
            aura = evaluate_arcface(original, protected, faces)
            entry.update({
                "status": "success",
                "dimensions": {"width": int(original.shape[1]), "height": int(original.shape[0])},
                "face_count": len(faces),
                "protection_processing_seconds": float(protected_result.metrics["processing_time_seconds"]),
                "total_image_processing_seconds": time.perf_counter() - image_start,
                "protection_surrogate": {
                    "model": protected_result.metrics["surrogate_model"],
                    "original_protected_cosine_similarity": float(protected_result.metrics["facenet_cosine_similarity"]),
                    "interpretation": "optimization surrogate result; not independent evidence",
                },
                "auraface": {
                    "model": aura["model"],
                    "original_protected_cosine_similarity": float(aura["cosine_similarity"]),
                    "face_metrics": aura["face_metrics"],
                    "interpretation": "AuraFace-specific similarity change; not proof of general identity protection",
                },
                "quality": quality_metrics(original, protected, epsilon),
            })
            robust = {}
            for transform in ("jpeg_quality_85", "resize_75pct_roundtrip"):
                try:
                    transformed_original, transformed_protected = transform_pair(original, protected, transform)
                    robust[transform] = evaluate_pair(transformed_original, transformed_protected)
                    robust[transform]["status"] = "success"
                except Exception as exc:
                    robust[transform] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            entry["robustness"] = robust
        except Exception as exc:
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}",
                          "total_image_processing_seconds": time.perf_counter() - image_start})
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
                i["auraface"]["original_protected_cosine_similarity"] for i in valid
            ]),
            "mean_surrogate_original_protected_cosine": mean_or_none([
                i["protection_surrogate"]["original_protected_cosine_similarity"] for i in valid
            ]),
        })
    return {
        "schema_version": 1,
        "evaluation": {
            "status": "completed" if successful else "no_successful_images",
            "input_images": len(files),
            "successful_images": len(successful),
            "identity_count": len(identities),
            "cpu_only": True,
            "models_downloaded": False,
            "consent": "Operator confirmed that all supplied images are appropriately consented for this evaluation.",
            "protection_interpretation": "A reduced AuraFace similarity is model-specific evasion. Cross-system protection is not demonstrated unless independent recognition systems are evaluated and show consistent results.",
            "settings": {"epsilon_pixel_values": epsilon, "steps": steps, "step_size": step_size,
                         "robustness_transforms": ["jpeg_quality_85", "resize_75pct_roundtrip"]},
            "processing_seconds_total": time.perf_counter() - started,
            "peak_process_rss_mib": peak_rss_mib(),
            "independent_recognition": {
                "evaluated_model": "AuraFace ONNX",
                "independent_of_protection_optimizer": True,
                "additional_independent_model": "not configured; no local second recognition checkpoint was found or downloaded",
                "interpretation": "AuraFace is independent of the FaceNet protection surrogate, but evidence remains limited to this one recognition system.",
            },
        },
        "identities": identity_results,
        "images": image_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Local directory with <identity>/<image> files")
    parser.add_argument("report_path", type=Path, help="Destination for structured JSON report")
    parser.add_argument("--consent-confirmed", action="store_true", help="Confirm supplied images have appropriate consent")
    parser.add_argument("--epsilon", type=float, default=4.0, help="Maximum RGB perturbation in pixel values, 1..16")
    parser.add_argument("--steps", type=int, default=2, help="Protection iterations, 1..40")
    parser.add_argument("--step-size", type=float, default=1.0, help="Gradient step size in pixel values")
    args = parser.parse_args()
    if not args.consent_confirmed:
        parser.error("--consent-confirmed is required; use only appropriately consented local images")
    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    report = run(args.input_dir, args.epsilon, args.steps, args.step_size)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report_path), "status": report["evaluation"]["status"],
                      "images": report["evaluation"]["input_images"], "successful": report["evaluation"]["successful_images"]}))
    return 0 if report["evaluation"]["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
