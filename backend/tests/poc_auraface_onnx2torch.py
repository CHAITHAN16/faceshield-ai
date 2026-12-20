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


def peak_rss_mib() -> float:
    # Linux reports ru_maxrss in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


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

    converted.zero_grad(set_to_none=True)
    differentiable_input = torch.from_numpy(rgb.copy()).requires_grad_(True)
    output = converted(differentiable_input)
    if isinstance(output, (tuple, list)):
        output = output[0]
    output.square().mean().backward()
    grad = differentiable_input.grad
    if grad is None:
        raise RuntimeError("Autograd did not produce an input gradient")
    grad_finite = bool(torch.isfinite(grad).all().item())
    grad_max = float(grad.abs().max().item())
    grad_nonzero = bool(torch.count_nonzero(grad).item())

    print(json.dumps({
        "input": {"name": input_meta.name, "shape": list(rgb.shape), "format": "RGB NCHW float32 [-1,1]"},
        "output_shape": list(ort_output.shape),
        "cosine_similarity_ort_vs_torch": cosine,
        "max_absolute_error": max_abs,
        "gradient_finite": grad_finite,
        "gradient_nonzero": grad_nonzero,
        "gradient_max_abs": grad_max,
        "ort_cpu_seconds": ort_seconds,
        "conversion_seconds": convert_seconds,
        "process_peak_rss_mib": peak_rss_mib(),
    }, indent=2))
    if cosine < 0.999 or not grad_finite or not grad_nonzero:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
