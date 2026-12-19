# FaceShield AI

FaceShield AI is an experimental image-protection research project. The backend provides image inspection, MediaPipe face detection and alignment, and an opt-in, model-specific perturbation experiment. No general identity-protection guarantee is made.

## Experimental facial feature-disruption pipeline

`POST /api/face/protect` accepts JPG, PNG, or WebP uploads up to 10 MB. It detects faces with the existing MediaPipe Face Landmarker, aligns each face, runs iterative gradient descent on a FaceNet InceptionResnetV1 embedding cosine objective, and maps the bounded crop perturbation back into the original RGB image. The default maximum is 8/255 pixel levels (`epsilon=8`); the API allows 1–16/255. Dimensions and RGB channels are preserved. The source encoding is preserved where it remains within the requested decoded-pixel budget; if lossy JPEG encoding would exceed the budget, the API returns a lossless PNG instead. It returns a downloadable protected image plus PSNR, SSIM, mean/max perturbation, processing time, FaceNet cosine, and an independent ArcFace cosine.

The FaceNet VGGFace2 checkpoint is the 512-dimensional optimization surrogate. The separate evaluator is the ResNet50@WebFace600K recognition network `w600k_r50.onnx` from InsightFace `buffalo_l`, run directly through ONNX Runtime CPU. Similarity values are per-image observations; the protection objective and these evaluators do not demonstrate robust or general identity protection. This implementation is Fawkes-inspired only in using image perturbations to alter face-model features. It optimizes same-model embedding similarity and does not implement or validate the full training-time poisoning/threat protocol from Fawkes.

### Model files and license scope

Model weights are deliberately not downloaded by the application or stored in this repository. The FaceNet-PyTorch implementation is MIT-licensed; the VGGFace2 checkpoint and its training-data provenance have separate terms and should be used only for the research evaluation approved for this project. InsightFace states that its public pretrained model packs, including `buffalo_l`, are for non-commercial research use. Commercial deployment or redistribution requires separate rights. Check the current upstream terms before use:

- [facenet-pytorch project and VGGFace2 checkpoint](https://github.com/timesler/facenet-pytorch)
- [Exact FaceNet VGGFace2 checkpoint, 107 MB](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt)
- [InsightFace model zoo and pretrained-model terms](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)
- [InsightFace buffalo_l release archive (275 MB)](https://github.com/deepinsight/insightface/releases/tag/model-zoo)

Install CPU wheels in the backend virtual environment (the PyTorch CPU index avoids CUDA packages):

```bash
backend/.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r backend/requirements.txt
```

This pinned research stack uses Python 3.12-compatible PyTorch 2.3.0 / torchvision 0.18.0, facenet-pytorch 2.6.0, and ONNX Runtime 1.23.2. FaceNet's VGGFace2 checkpoint is about 107 MB and is expected at `~/.cache/torch/checkpoints/20180402-114759-vggface2.pt`. `buffalo_l.zip` is about 275 MB compressed (326 MB unpacked); only `w600k_r50.onnx` (about 174 MB) is needed by this evaluator, at `~/.insightface/models/buffalo_l/w600k_r50.onnx`. Extract it into that path yourself. The application fails with a clear 503 when either file is absent and never fetches weights at request time. The combined model files plus CPU libraries fit the available 7.6 GB disk headroom; allow roughly 1–2 GB additional installed/cache space and about 1 GB or more runtime RAM for CPU model loading and inference. CPU latency scales with face count and iteration count; lower `steps` for a quicker local experiment.

### API and reproducible checks

The frontend keeps the uploaded original preview, offers separate face detection and protection actions, and displays/downloads the output with surrogate and independent evaluator results. Unit tests use small differentiable stand-ins only for algorithm plumbing; they do not count as model evidence. A separate real-weight smoke test is opt-in:

```bash
FACESHIELD_REAL_MODEL_TESTS=1 FACESHIELD_SMOKE_IMAGE=/path/to/face.jpg backend/.venv/bin/python -m pytest backend/tests/test_protection_real_model.py -v
```

The smoke test requires the two local weights above and a photograph containing a detectable face. Keep such photographs and all model weights out of Git.

## Automatic Git monitor (PowerShell 7)

On Ubuntu/Linux, start from the repository root with:

```bash
pwsh -NoProfile -File ./scripts/auto-git.ps1
```

On Windows PowerShell 7:

```powershell
.\scripts\auto-git.ps1
```

The monitor loads `scripts/auto-git-config.json`. This repository's configuration runs backend pytest, frontend lint, and the frontend production build for matching changes. It targets branch `main` and remote `origin`. The monitor watches for a configurable quiet period (20 seconds by default) and acts only after a task is marked complete. After a development task is finished and its checks have passed, Codex creates `.auto-git/TASK-COMPLETE` with contents such as `TASK-COMPLETE task-20261216-abc12345` as its final task action. The monitor validates the marker, scans and validates the eligible changes, then commits and pushes only if all checks and remote-history protections pass. Failed checks, detected secrets, staged-index conflicts, or an advanced/diverged remote block the push. The marker is consumed after processing, including when a batch is rejected. Read `.auto-git/auto-git.log` for the outcome.

Codex triggers the workflow by writing `.auto-git/TASK-PATHS` with the repository relative paths for that task (one path per line), then writing the valid `.auto-git/TASK-COMPLETE` marker only after completing the task and passing its relevant checks. The monitor stages only those listed paths, validates that each is currently eligible, and leaves other working-tree changes untouched. Both files are consumed after processing. Do not include unrelated paths in the manifest.

For a dry run, use `.\scripts\auto-git.ps1 -DryRun`. This detects completed batches and runs checks, but does not stage, commit, or push. Stop the monitor at any time by creating `.auto-git/STOP`; it exits without processing further batches. Remove that marker to start it again.

Use `-QuietSeconds 45` to change the quiet period and `-PollSeconds 3` to change polling. Successful processing requires branch `main`, remote `origin`, passing backend/frontend checks where applicable, safe staged content, and a remote branch that can be fast-forwarded. Failed checks or an unsafe/diverged remote leave changes and any created local commit in place and do not force push.
Automatic Git publishing workflow verification.
