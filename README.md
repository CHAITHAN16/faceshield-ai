# FaceShield AI

FaceShield AI is an experimental image-protection research project. The backend provides image inspection, MediaPipe face detection and alignment, and an opt-in, model-specific perturbation experiment. No general identity-protection guarantee is made.

## Experimental facial feature-disruption pipeline

`POST /api/face/protect` accepts JPG, PNG, or WebP uploads up to 10 MB. It detects faces with the existing MediaPipe Face Landmarker, aligns each face, runs iterative gradient descent on a FaceNet InceptionResnetV1 embedding cosine objective, and maps the bounded crop perturbation back into the original RGB image. The default maximum is 8/255 pixel levels (`epsilon=8`); the API allows 1–16/255. Dimensions and RGB channels are preserved. The source encoding is preserved where it remains within the requested decoded-pixel budget; if lossy JPEG encoding would exceed the budget, the API returns a lossless PNG instead. It returns a downloadable protected image plus PSNR, SSIM, mean/max perturbation, processing time, FaceNet cosine, and an independent ArcFace cosine.

The FaceNet VGGFace2 checkpoint is the 512-dimensional optimization surrogate. The separate evaluator is the ResNet50@WebFace600K recognition network `w600k_r50.onnx` from InsightFace `buffalo_l`, run directly through ONNX Runtime CPU. Similarity values are per-image observations; the protection objective and these evaluators do not demonstrate robust or general identity protection. This implementation is Fawkes-inspired only in using image perturbations to alter face-model features. It optimizes same-model embedding similarity and does not implement or validate the full training-time poisoning/threat protocol from Fawkes.

## Image facial manipulation analysis

`POST /api/image/analyze` uses the released DeepfakeBench v1.0.1 Xception checkpoint trained with FaceForensics++ c23 data. It reuses the shared upload validator, detects and aligns faces with the existing MediaPipe service, resizes each aligned face crop to 256×256, and runs the model on CPU. The image-level raw score is the maximum fake-class score across detected faces; each individual face score and the aggregation rule are also returned. Scores at or below 0.35 are labelled “potentially real”, scores at or above 0.65 “potentially manipulated”, and the interval between them “uncertain”. These are fixed presentation bands, not validated calibration thresholds. The raw score is the model's uncalibrated softmax output for class 1 and must not be read as confidence.

This detector is scoped to facial manipulation patterns represented by its training and evaluation data. It does not establish whether a face-free image is authentic, and it cannot reliably detect every AI-generated image or unseen manipulation method. It remains separate from the identity-protection experiment: neither result is evidence for the other.

The checkpoint is hosted by the [official DeepfakeBench v1.0.1 release](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1). The release is 87,763,531 bytes (about 83.7 MiB); the matching upstream Xception architecture and detector use a two-class 256×256 RGB input with per-channel mean/std 0.5. The project already includes CPU PyTorch, so this release can run without adding a dependency or downloading a dataset. Python 3.12 CPU inference is supported by the existing Torch environment. The repository's license is [CC BY-NC 4.0](https://github.com/SCLBD/DeepfakeBench/blob/main/LICENSE); retain attribution and observe its noncommercial condition. FaceForensics++ itself has separate access and use terms; no dataset is needed at inference time.

The application never downloads weights. Keep the release checkpoint outside Git at `~/.cache/faceshield-ai/models/image-deepfake/xception_best.pth`, or configure `FACESHIELD_XCEPTION_CHECKPOINT` to another local path. To provision it manually from the official release:

```bash
mkdir -p ~/.cache/faceshield-ai/models/image-deepfake
curl -fL https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth \
  -o ~/.cache/faceshield-ai/models/image-deepfake/xception_best.pth
cd ~/.cache/faceshield-ai/models/image-deepfake
printf 'dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47  xception_best.pth\n' | sha256sum -c -
```

The API reports the image-analysis capability unavailable until the checkpoint loads. The backend uses strict state-dictionary loading and CPU inference; a missing or incompatible checkpoint returns a generic 503 while detailed diagnostics remain in backend logs.

Model sources: [DeepfakeBench release](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1), [Xception configuration](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/xception.yaml), and [Xception detector score implementation](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/detectors/xception_detector.py).

## Video frame analysis

`POST /api/video/analyze` accepts MP4, MOV and WebM containers when the installed OpenCV video decoder can open and decode their video stream. The current OpenCV 4.10.0 build includes FFmpeg support; an external `ffmpeg` executable is not required. Uploads are limited to 100 MiB, 120 seconds, and 7680×4320 source dimensions. Frames are resized, preserving aspect ratio, to no more than 1280×720 before face detection and Xception inference. The service validates stream metadata and confirms an initial frame decodes; unsupported codecs or corrupt/missing video streams return a client error.

Sampling uses the midpoint of temporal bins about two seconds apart for videos up to 60 seconds, stretching to at most four seconds apart at the 120-second limit to keep no more than 30 frame attempts. It does not decode every frame. Each decoded frame is passed to the existing image-analysis service. The report includes per-frame timestamp, fake-class score, face count/status, skipped decode frames, failed inference frames, codec and source/processing resolutions. No-face frames have no score and do not enter aggregation. The overall fake-class score is the median of scored frames; a directional assessment requires at least two scored frames, and a manipulated assessment additionally requires at least two frames in the high-score band. This prevents one high frame alone from marking the whole video manipulated. The same provisional 0.35/0.65 presentation bands are used; scores remain uncalibrated outputs, not confidence. If no sampled frame has a detected face, the overall result is uncertain with no score.

Operators can lower, but not raise, the safety ceilings with `FACESHIELD_MAX_VIDEO_BYTES`, `FACESHIELD_MAX_VIDEO_DURATION_SECONDS`, `FACESHIELD_MAX_VIDEO_SAMPLED_FRAMES`, `FACESHIELD_MAX_VIDEO_PROCESSING_WIDTH`, and `FACESHIELD_MAX_VIDEO_PROCESSING_HEIGHT`.

The frontend previews the selected video, shows the overall result and sampled frame timeline, and downloads the complete response as a JSON report. Video analysis reuses the installed Xception checkpoint; it downloads no additional weights or datasets. It can miss manipulations between samples, non-facial edits, and methods unlike FaceForensics++ c23 training data. It is not a general AI-generated video detector.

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

This pinned research stack uses Python 3.12-compatible CPU PyTorch 2.2.2 / torchvision 0.17.2, facenet-pytorch 2.6.0, and ONNX Runtime 1.23.2. FaceNet's VGGFace2 checkpoint is about 107 MB and is expected at `~/.cache/torch/checkpoints/20180402-114759-vggface2.pt`. `buffalo_l.zip` is about 275 MB compressed (326 MB unpacked); only `w600k_r50.onnx` (about 174 MB) is needed by this evaluator, at `~/.insightface/models/buffalo_l/w600k_r50.onnx`. Extract it into that path yourself. The application fails with a clear 503 when either file is absent and never fetches weights at request time. The combined model files plus CPU libraries fit the available 7.6 GB disk headroom; allow roughly 1–2 GB additional installed/cache space and about 1 GB or more runtime RAM for CPU model loading and inference. CPU latency scales with face count and iteration count; lower `steps` for a quicker local experiment.

### API and reproducible checks

The frontend keeps the uploaded original preview, offers separate face detection and protection actions, and displays/downloads the output with surrogate and independent evaluator results. Unit tests use small differentiable stand-ins only for algorithm plumbing; they do not count as model evidence. A separate real-weight smoke test is opt-in:

Image inspection, face detection, and protection share the backend image upload validator. It accepts JPEG, PNG, and WebP, limits encoded uploads to 10 MiB and decoded images to 25 million pixels, verifies the image before decoding, and returns consistent 400/413/415 client errors. Unexpected server failures are logged by the backend and return a generic response without exception text or local paths. Model readiness keeps the existing capability fields and adds a summary plus an explicit `ready` flag; `available` remains supported for existing clients.

The frontend uses a shared typed API client in `frontend/app/lib/api.ts`; requests remain same-origin `/api/...` calls and pass through the existing Next.js rewrite. Set `FACESHIELD_API_URL` in the frontend server environment when the backend is not at `http://localhost:8000`.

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

The monitor loads `scripts/auto-git-config.json`. It runs backend pytest, frontend lint, and frontend production build only when the task-scoped changes touch those areas. It targets `main` on `origin`. The monitor watches for a configurable quiet period (20 seconds by default), but quiet time alone never authorizes publishing.

### Enable automatic Codex task handoffs

Install the Codex Stop hook once, then review and trust it in Codex with `/hooks`:

```bash
pwsh -NoProfile -File scripts/install-auto-git-hook.ps1
```

The installer merges the hook into the user's `$CODEX_HOME/hooks.json` (or `~/.codex/hooks.json`) and makes a timestamped backup if a file already exists. It leaves existing hooks intact and is safe to run more than once. Project hooks are not installed inside `.codex/` because that directory is protected in this checkout.

The hooks mark sessions active on `SessionStart` and `UserPromptSubmit`; an incomplete `Stop` does not clear that guard. On `SessionEnd`, the hook releases it. A `Stop` event denotes a turn stopping, not a guaranteed completed task, so it queues nothing by itself. For a completed task only, Codex includes this structured handoff in its final response with the exact intended repository-relative changed paths:

```text
AUTOGIT-COMMIT: BEGIN
README.md
backend/services/example.py
AUTOGIT-COMMIT: END
```

The hook validates that each listed path is an eligible working-tree change, refuses an existing staged index or pending handoff, and atomically writes the ignored `.auto-git/TASK-PATHS` and `.auto-git/TASK-COMPLETE` files. No user-created completion marker is needed. If any Codex session is active, the monitor waits. If the task is incomplete, validation failed, or Codex omits the block, the monitor does not publish. The monitor reruns checks, scans blobs for secrets, validates the exact staged path set, checks the branch and remote history, then commits and pushes only those paths. Unlisted user changes remain untouched. If Codex terminates unexpectedly without a `SessionEnd` event, the active guard is intentionally fail-closed and may need manual cleanup after confirming no Codex task is still running.

Start continuous monitoring from the repository root:

```bash
pwsh -NoProfile -File ./scripts/auto-git.ps1
```

For a dry run, add `-DryRun`. To stop the monitor, create `.auto-git/STOP`; remove it before restarting. A pending handoff remains available for the next monitor start. Failed validation, secrets, staged-index conflicts, remote divergence, or exhausted bounded network retries block publishing. If a local commit was created before a transient push failure, it is retained and only a bounded retry is attempted; the monitor never force pushes. Read `.auto-git/auto-git.log` for detected changes, validation results, commit and push outcomes.

Set `quietSeconds` and `pollSeconds` in the JSON configuration (or override them with `-QuietSeconds 45 -PollSeconds 3`). Push retry count and delay are bounded by `pushRetries` and `retryDelaySeconds`.

### Continuous development checkpoints

For manual or automated edits that do not have a Codex task handoff, run the monitor in checkpoint mode:

```bash
pwsh -NoProfile -File ./scripts/auto-git.ps1 -ContinuousCheckpoints
```

Checkpoint mode uses `checkpointQuietSeconds` (150 seconds by default). It records which eligible paths are already dirty when the monitor starts and will not checkpoint those pre-existing paths. A path must be clean at startup, then change and remain unchanged through the quiet period. Repeated saves restart the timer; a stable group of changed paths is validated and committed together with a message describing the file actions. Checkpoints wait while Codex sessions are active or a task handoff is pending. Changes observed during an active Codex session are deferred, not permanently excluded; if the session ends without a handoff, eligible changes begin a fresh quiet period and may be checkpointed afterward. A queued explicit handoff takes priority, and its unlisted paths remain excluded from checkpoint fallback during that monitor run.

The monitor's single-instance lock is shared by both modes. Stop the existing monitor with `.auto-git/STOP`, wait for it to exit, remove the stop file, then start checkpoint mode. Checkpoint mode never includes startup-dirty paths or existing staged changes. If the index is occupied, a path is secret/private/binary, checks fail, files change during validation, or remote history diverges, publishing is blocked. Push retries remain bounded; a local commit is retained after exhausted push retries and will not be duplicated as another checkpoint.

The startup baseline is intentionally conservative: a file already modified or untracked when monitoring begins is ignored until it returns clean. Start checkpoint mode before beginning new work if those changes should be eligible later. The mode does not make a commit for an unchanged save or for a quiet period with no new eligible changes.
Automatic Git publishing workflow verification.
