"""Opt-in smoke test of the actual local FaceNet and buffalo_l checkpoints.

Run with FACESHIELD_REAL_MODEL_TESTS=1 and FACESHIELD_SMOKE_IMAGE=/path/to/face.jpg.
This test is intentionally separate from mocked unit tests.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.services.face_detection import detect_faces
from backend.services.identity_protection import (
    _facenet_embedding,
    load_facenet_model,
    protect_image,
)
from backend.services.recognition_evaluation import arcface_embedding, evaluate_arcface, load_arcface_session


@pytest.mark.skipif(os.environ.get("FACESHIELD_REAL_MODEL_TESTS") != "1", reason="explicit real-weight smoke test")
def test_real_facenet_and_buffalo_l_smoke():
    image_path = Path(os.environ.get("FACESHIELD_SMOKE_IMAGE", ""))
    assert image_path.is_file(), "Set FACESHIELD_SMOKE_IMAGE to a real face photograph"
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.uint8)
    faces = detect_faces(image)
    assert faces, "Smoke-test photograph must contain a detectable face"
    facenet = load_facenet_model()
    arcface = load_arcface_session()
    assert next(facenet.parameters()).device.type == "cpu"
    assert arcface.get_providers() == ["CPUExecutionProvider"]
    assert _facenet_embedding(facenet, faces[0].aligned_crop).shape == (512,)
    assert arcface_embedding(arcface, image, faces[0].landmarks).shape == (512,)
    protected = protect_image(image, faces, epsilon=4.0, steps=2, step_size=1.0)
    recognition = evaluate_arcface(image, protected.image, faces)
    print("real FaceNet surrogate metrics:", protected.metrics)
    print("real independent buffalo_l metrics:", recognition)
    assert protected.image.shape == image.shape
    assert np.max(np.abs(protected.image.astype(np.int16) - image.astype(np.int16))) <= 4
    assert len(protected.metrics["face_metrics"]) == len(faces)
    assert np.isfinite(protected.metrics["facenet_cosine_similarity"])
    assert protected.metrics["facenet_cosine_similarity"] < 1.0
    assert np.isfinite(recognition["cosine_similarity"])
    assert np.isfinite(protected.metrics["psnr_db"])
    assert np.isfinite(protected.metrics["ssim"])
    assert protected.metrics["perturbation"]["measured_linf_pixel_values"] > 0
