"""Manual AuraFace ONNX -> PyTorch conversion proof of concept.

Run from the repository root with the backend environment after installing
onnx and onnx2torch:
    backend/.venv/bin/python backend/tests/poc_auraface_onnx2torch.py

This is intentionally not a pytest test: it loads the 249 MB checkpoint and
reports resource measurements only when explicitly invoked.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "recognition" / "auraface.onnx"
# Values are normalized to the model's [-1, 1] input range. Override these
# constants locally to explore another small L-infinity budget or step count.
MAX_PERTURBATION = 0.03
OPTIMIZATION_STEP_SIZE = 0.005
OPTIMIZATION_STEPS = 8


def peak_rss_mib() -> float:
    # Linux reports ru_maxrss in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def embedding(model, image, torch):
    value = model(image)
    if isinstance(value, (tuple, list)):
        value = value[0]
    return value.reshape(value.shape[0], -1)


def cosine_similarity(clean_embedding, candidate_embedding, torch):
    return torch.nn.functional.cosine_similarity(
        clean_embedding, candidate_embedding, dim=1, eps=1e-8
    ).mean()


def main() -> int:
    try:
        import onnx
        import onnxruntime as ort
        import torch
        from onnx2torch import convert
    except ImportError as exc:
        print(f"Cannot run conversion POC: missing dependency: {exc}", file=sys.stderr)
        return 2

    model = onnx.load(str(MODEL), load_external_data=False)
    onnx.checker.check_model(model)
    operators: dict[str, int] = {}
    for node in model.graph.node:
        operators[node.op_type] = operators.get(node.op_type, 0) + 1
    print("ONNX operators:", json.dumps(dict(sorted(operators.items())), sort_keys=True))

    torch.set_num_threads(min(4, torch.get_num_threads()))
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    shape = input_meta.shape
    if len(shape) != 4 or shape[1:] != [3, 112, 112]:
        raise RuntimeError(f"Expected NCHW [N,3,112,112] graph input; got {shape}")
    rng = np.random.default_rng(2026)
    # Same normalized RGB tensor is supplied to both runtimes.
    rgb = rng.uniform(-1.0, 1.0, (1, 3, 112, 112)).astype(np.float32)
    ort_start = time.perf_counter()
    ort_output = session.run(None, {input_meta.name: rgb})[0]
    ort_seconds = time.perf_counter() - ort_start

    convert_start = time.perf_counter()
    converted = convert(model).eval().cpu()
    convert_seconds = time.perf_counter() - convert_start
    torch_input = torch.from_numpy(rgb).requires_grad_(True)
    with torch.no_grad():
        torch_output = converted(torch_input)
    if isinstance(torch_output, (tuple, list)):
        torch_output = torch_output[0]
    torch_array = torch_output.detach().cpu().numpy()
    if torch_array.shape != ort_output.shape:
        raise RuntimeError(f"Output shape mismatch: ORT {ort_output.shape}, PyTorch {torch_array.shape}")

    a = torch.from_numpy(np.asarray(ort_output, dtype=np.float32).reshape(1, -1))
    b = torch.from_numpy(np.asarray(torch_array, dtype=np.float32).reshape(1, -1))
    cosine = torch.nn.functional.cosine_similarity(a, b).item()
    max_abs = float(np.max(np.abs(ort_output - torch_array)))

    # Keep the clean image fixed and use a distinct candidate leaf tensor.
    # The deterministic input is a reproducible model probe, not a real face.
    clean = torch.from_numpy(rgb.copy()).detach()
    candidate = clean.clone().detach().requires_grad_(True)
    with torch.no_grad():
        clean_embedding = embedding(converted, clean, torch)
    candidate_embedding = embedding(converted, candidate, torch)
    initial_similarity = cosine_similarity(clean_embedding, candidate_embedding, torch)
    initial_similarity.backward()
    grad = candidate.grad
    if grad is None:
        raise RuntimeError("Cosine objective did not produce a candidate-image gradient")
    grad_finite = bool(torch.isfinite(grad).all().item())
    grad_max = float(grad.abs().max().item())
    grad_mean = float(grad.abs().mean().item())
    grad_nonzero = bool(torch.count_nonzero(grad).item())

    # Projected sign-gradient descent on cosine(clean, candidate), with an
    # L-infinity perturbation budget and the model's [-1, 1] input bounds.
    candidate_value = clean.clone()
    optimization_start = time.perf_counter()
    for _ in range(OPTIMIZATION_STEPS):
        candidate_value = candidate_value.detach().requires_grad_(True)
        candidate_embedding = embedding(converted, candidate_value, torch)
        objective = cosine_similarity(clean_embedding, candidate_embedding, torch)
        gradient = torch.autograd.grad(objective, candidate_value)[0]
        with torch.no_grad():
            candidate_value = candidate_value - OPTIMIZATION_STEP_SIZE * gradient.sign()
            candidate_value = torch.maximum(
                torch.minimum(candidate_value, clean + MAX_PERTURBATION),
                clean - MAX_PERTURBATION,
            ).clamp(-1.0, 1.0)
    optimization_seconds = time.perf_counter() - optimization_start
    with torch.no_grad():
        final_embedding = embedding(converted, candidate_value, torch)
        final_similarity = cosine_similarity(clean_embedding, final_embedding, torch)
        perturbation = candidate_value - clean
        perturbation_max_abs = float(perturbation.abs().max().item())
        perturbation_min = float(perturbation.min().item())
        perturbation_max = float(perturbation.max().item())
    within_bound = perturbation_max_abs <= MAX_PERTURBATION + 1e-7
    similarity_reduced = bool(final_similarity.item() < initial_similarity.item())

    print(json.dumps({
        "input": {"name": input_meta.name, "shape": list(rgb.shape), "format": "RGB NCHW float32 [-1,1]"},
        "output_shape": list(ort_output.shape),
        "cosine_similarity_ort_vs_torch": cosine,
        "max_absolute_error": max_abs,
        "gradient_finite": grad_finite,
        "gradient_nonzero": grad_nonzero,
        "gradient_mean_abs": grad_mean,
        "gradient_max_abs": grad_max,
        "optimization": {
            "objective": "minimize cosine similarity(clean embedding, candidate embedding)",
            "steps": OPTIMIZATION_STEPS,
            "step_size": OPTIMIZATION_STEP_SIZE,
            "max_perturbation_linf": MAX_PERTURBATION,
            "initial_cosine_similarity": float(initial_similarity.item()),
            "final_cosine_similarity": float(final_similarity.item()),
            "similarity_reduced": similarity_reduced,
            "perturbation_max_abs": perturbation_max_abs,
            "perturbation_min": perturbation_min,
            "perturbation_max": perturbation_max,
            "within_configured_bound": within_bound,
            "optimization_seconds": optimization_seconds,
            "peak_process_rss_mib": peak_rss_mib(),
            "identity_protection_effectiveness": "not established; this is a deterministic synthetic probe, not a face-recognition evaluation",
        },
        "ort_cpu_seconds": ort_seconds,
        "conversion_seconds": convert_seconds,
        "process_peak_rss_mib": peak_rss_mib(),
    }, indent=2))
    if cosine < 0.999 or not grad_finite or not grad_nonzero or not within_bound or not similarity_reduced:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
