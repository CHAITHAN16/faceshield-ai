"""Load local public-figure smoke-test images and exercise face detection only."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from backend.services.face_detection import detect_faces

IDENTITIES = ("will_smith", "donald_trump", "kim_kardashian")
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}
INPUT_DIR = REPOSITORY_ROOT / "test_data" / "public_figure_smoke_test"
REPORT_PATH = INPUT_DIR / "smoke_test_report.json"


def inspect_image(path: Path, input_dir: Path) -> dict:
    started = time.perf_counter()
    result = {
        "identity_id": path.parent.name,
        "image": path.relative_to(input_dir).as_posix(),
        "image_load_success": False,
        "dimensions": None,
        "face_count": None,
        "landmarks_available": None,
        "face_landmark_counts": [],
        "processing_seconds": None,
        "status": "error",
    }
    try:
        with Image.open(path) as source:
            source.load()
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
        result["image_load_success"] = True
        result["dimensions"] = {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])}
    except Exception as exc:
        result["error"] = f"image_load_error: {type(exc).__name__}: {exc}"
        result["processing_seconds"] = time.perf_counter() - started
        return result

    try:
        faces = detect_faces(rgb)
        landmark_counts = [len(face.landmarks) for face in faces]
        result.update({
            "face_count": len(faces),
            "landmarks_available": bool(faces) and all(count > 0 for count in landmark_counts),
            "face_landmark_counts": landmark_counts,
            "status": "success",
        })
    except Exception as exc:
        result["error"] = f"face_detection_error: {type(exc).__name__}: {exc}"
    result["processing_seconds"] = time.perf_counter() - started
    return result


def run(input_dir: Path = INPUT_DIR, report_path: Path = REPORT_PATH) -> dict:
    images = []
    for identity in IDENTITIES:
        identity_dir = input_dir / identity
        if not identity_dir.is_dir():
            images.append({
                "identity_id": identity,
                "image": None,
                "image_load_success": False,
                "dimensions": None,
                "face_count": None,
                "landmarks_available": None,
                "face_landmark_counts": [],
                "processing_seconds": 0.0,
                "status": "error",
                "error": "identity_directory_missing",
            })
            continue
        paths = sorted(path for path in identity_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in SUPPORTED)
        images.extend(inspect_image(path, input_dir) for path in paths)

    successful = [image for image in images if image["status"] == "success"]
    report = {
        "schema_version": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(input_dir),
        "device": "CPU",
        "operation": "image_load_and_face_detection_only",
        "identity_ids": list(IDENTITIES),
        "summary": {
            "images_inspected": len(images),
            "images_loaded": sum(image["image_load_success"] for image in images),
            "images_detection_successful": len(successful),
            "images_failed": len(images) - len(successful),
        },
        "images": images,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    print(json.dumps({"report": str(REPORT_PATH), **report["summary"]}))
    return 0 if report["summary"]["images_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
