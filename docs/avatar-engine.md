# FaceShield Avatar Studio

Avatar Studio is a FaceShield feature. It runs tracking in the FaceShield
backend, renders a locally selected VRM in the browser, and can stream the
rendered canvas to a Linux V4L2 loopback device. It has no runtime dependency
on the Mimic checkout.

## Components

| Area | FaceShield implementation |
| --- | --- |
| Capture | `backend/avatar_engine/capture.py` owns camera settings and OpenCV/GStreamer capture. |
| Tracking | `backend/avatar_engine/tracking.py` uses the project's MediaPipe Face Landmarker model and emits landmarks, blendshapes, facial transform, timestamps, and inference time. |
| Gaze and expressions | `gaze.py` and `expressions.py` derive per-eye gaze, separate blink scores, six heuristic expression labels, and webcam mouth/viseme weights. |
| Runtime and animation | `runtime.py` owns capture/tracker lifecycle, retries, and current state. `animation.py` provides smoothing and rolling metrics. |
| Browser renderer | `frontend/app/avatar/` uses Three.js and three-vrm; the VRM file stays in the browser. Head pose, gaze, blinks, expressions, and mouth weights are mapped to the available avatar rig. |
| Virtual camera | `virtual_camera.py` accepts bounded JPEG frames and feeds a latest-frame queue to GStreamer/V4L2. The browser sends the rendered avatar with an `AI AVATAR` label. |
| API | `api.py` exposes camera lifecycle/state and virtual-camera lifecycle/frame routes under `/api/avatar`. |

The application reuses FaceShield's existing Python environment, OpenCV,
MediaPipe, and `backend/models/mediapipe/face_landmarker.task`. Three.js and
three-vrm are frontend dependencies. This adds no OpenCV package to the main
Python environment beyond the dependency FaceShield already uses.

## Local setup

1. Install the project dependencies using the normal FaceShield setup.
2. Confirm the MediaPipe model is present at
   `backend/models/mediapipe/face_landmarker.task`.
3. On Linux, install GStreamer with `gst-launch-1.0`, its raw video parsing,
   conversion, and V4L2 sink elements, and configure a writable V4L2 loopback
   output such as `/dev/video10`.
4. Start the FaceShield backend and frontend using the project's normal
   development commands, then open `/avatar`.
5. Start tracking, select a local `.vrm` file, and use **Start virtual camera**
   to write the rendered avatar to the configured loopback device.

No system packages, kernel modules, or camera devices are installed or
configured by the application. Camera access and `/dev/video10` permissions
must be provided by the host. The API defaults to `/dev/video0` for capture and
`/dev/video10` for output.

## Checks

Run frontend checks from `frontend/`:

```sh
npm run test:ui
npm run lint
npx tsc --noEmit
npm run build
```

Run avatar backend tests from the repository root:

```sh
PYTHONPATH=. backend/.venv/bin/pytest -q backend/avatar_engine/tests
```

These automated checks exercise signal mapping, lifecycle/recovery behavior,
frame validation, and API request handling. They do not test a physical webcam,
live facial tracking, VRM compatibility for a particular asset, or a real
consumer reading `/dev/video10`.

## Limitations and validation status

- Emotion names are blendshape heuristics; they are not validated emotion
  recognition.
- Gaze, position, and mouth motion are estimates from webcam blendshapes.
  Mouth animation is not audio or phoneme-based lip sync.
- Avatar expression coverage depends on the selected VRM's rig and expression
  set. Head movement requires a usable normalized head bone.
- Tracking and virtual-camera queues prefer recent frames and may drop frames
  under load. A `connected` writer state confirms recent writes to the GStreamer
  pipe, not that OBS or another application consumed them.
- This environment has no `/dev/video*` devices, so webcam tracking, actual
  `/dev/video10` output, external-consumer compatibility, live restart behavior,
  and hardware latency/FPS have not been validated. The displayed metrics must
  be recorded during a live run before reporting actual performance.
- Until live behavior and model compatibility have been verified against the
  reference feature set, the Mimic project is not ready for retirement.

The reference functionality inventory and its measured-performance evidence
gap are documented in [avatar-engine-audit.md](avatar-engine-audit.md).
