# FaceShield Mimic browser avatar prototype

This independent prototype is based on `podlomar/mimic`, pinned at commit `faa91ea949da333d566efe26169aa3722b6f1b14`. It keeps Mimic's webcam capture and MediaPipe Face Landmarker engine and adds a local Three.js/VRM browser preview plus an optional Linux V4L2 loopback output. It performs stylized avatar puppeteering; it is not photorealistic face replacement.

## Architecture

```text
Laptop webcam → OpenCV V4L2 capture → MediaPipe Face Landmarker (CPU)
                         │ bounded latest-frame queue
                         ▼
                 bounded latest tracking state
                         │ localhost HTTP polling
                         ▼
                 Three.js + three-vrm canvas
                         │ final 1280×720 canvas, JPEG, one request in flight
                         ▼
             localhost frame endpoint → bounded latest-frame queue
                         ▼
               GStreamer → /dev/video10 (V4L2 loopback)
```

Physical webcam frames remain in the Python process. The browser receives tracking state, renders the avatar, and sends only its final rendered canvas (including the **AI AVATAR** disclosure) to the local virtual-camera endpoint. The loopback device never receives the raw webcam image.

## Implemented and experimental

- Implemented: configurable OpenCV V4L2 webcam capture, local MediaPipe Face Landmarker CPU inference, bounded queues, neutral reset on tracking loss, Three.js rendering, local VRM file selection, head pose, blink, expression and webcam-based mouth mapping, and rolling performance metrics.
- Experimental and avatar-dependent: eye gaze, emotion heuristics, custom VRM expression aliases, and V4L2 loopback delivery. Available bones and expressions are inspected when a VRM loads. No single avatar exposes every expression.
- Not implemented: audio-driven or phoneme-level lip sync. Mouth movement is inferred from webcam facial blendshapes (`jawOpen`, mouth shape and smile signals).
- Not verified for every VRM asset or in OBS, Zoom, Google Meet, or other conferencing software. Select a VRM you own or have permission to use; models are not downloaded by this application.

The browser supports the VRM formats accepted by the pinned `@pixiv/three-vrm` loader (VRM 0.x and VRM 1.0). The file picker reads the local file in the browser; it is not sent to Python or stored in this repository. A usable humanoid head bone is needed for head rotation. Expression and gaze animation depend on the avatar's rig and expressions.

## Requirements and setup

- Linux with a V4L2 webcam and Python 3.11 or newer.
- A local `models/face_landmarker.task` file (ignored by Git), or another file selected with `--model`. The application does not fetch model files.
- Node/npm to install the pinned browser packages.
- `gst-launch-1.0` and GStreamer elements `rawvideoparse`, `videoconvert`, and `v4l2sink` for virtual-camera output. Python GStreamer bindings are not needed by the default OpenCV capture backend.
- An installed and loaded `v4l2loopback` module, a `/dev/video10` device, and permission for the current user to write to it.

From this project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
npm --prefix web install
python -m mimic.main \
  --backend opencv \
  --device /dev/video0 \
  --width 640 --height 480 --fps 30 \
  --model models/face_landmarker.task \
  --virtual-device /dev/video10 \
  --web-port 8765
```

The Python environment and npm packages belong to this prototype. The backend serves the frontend itself at `http://127.0.0.1:8765/`; there is no separate frontend server to start. You can use `--device /dev/video2`, `--width`, `--height`, `--fps`, `--backend gstreamer`, `--model`, and `--web-port` to select other settings. OpenCV V4L2 is the default. The optional GStreamer capture backend needs the system's Python GStreamer bindings.

If the MediaPipe model is missing, the backend reports its configured path and exits the inference worker. Put the already-approved model at the path passed to `--model`; no download occurs automatically. VRM selection is done with **Import licensed VRM** in the browser.

## Virtual camera setup and use

The app uses the existing `/dev/video10` loopback device. It does not load kernel modules, install packages, or run privileged commands. If the device is absent, an administrator must install/configure `v4l2loopback` separately. A common module setup is:

```bash
sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="FaceShield Virtual Camera" exclusive_caps=1
```

This is documentation only; Mimic never runs it. Check the node and access before starting: `ls -l /dev/video10` and `v4l2-ctl --device=/dev/video10 --list-formats-ext` (if `v4l2-ctl` is installed). The output pipeline requests 1280×720 YUYV at 30 FPS. The panel reports browser canvas capture/upload rates, stage timing percentiles, output FPS, queue depth, restarts, dropped frames, and writer errors. Connected means the GStreamer writer is alive and a complete recent frame was consumed from its input pipe; it does not prove that OBS or a conferencing application has opened and read the loopback device. Verify that separately with a V4L2 preview or target application.

After selecting an avatar, click **Start Virtual Camera**. In OBS, try a **Video Capture Device (V4L2)** source and select `FaceShield Virtual Camera` or `/dev/video10`. In Zoom/Meet, choose that same camera in the application's camera selector if it is listed. Compatibility with those conferencing applications has not been verified here.

Stop the output with **Stop Virtual Camera** or close/reload the browser tab; page cleanup requests a backend stop. Stop tracking with the page's **Stop** button or Ctrl+C in the terminal. The backend also stops the GStreamer writer and releases worker resources on shutdown.

## Metrics and limitations

The tracking panel reports browser rendering FPS, camera capture FPS, MediaPipe inference duration, render-call duration, tracking-state age, capture-to-render age, and dropped states. The virtual-camera panel reports capture/encoding/upload/decode/write stages and output rate. Percentiles are rolling samples, and render-call time measures JavaScript submission time rather than GPU completion. No throughput is guaranteed: camera mode, CPU load, browser/driver behavior, avatar complexity, and V4L2 consumers affect results.

Face Landmarker does not expose a confidence score in the result used here; the debug panel says so rather than fabricating one. Eye gaze is based on MediaPipe eye blendshapes, not dedicated eye hardware. Facial expressions are thresholded heuristics. Mouth movement is webcam-based and is not speech or phoneme recognition.

## Troubleshooting

- **Camera open/mode error:** check the selected `/dev/videoN`, user permissions, and the webcam's supported resolution/FPS. Use a stable `/dev/v4l/by-id/...` path when device numbering changes.
- **No face / neutral avatar:** check lighting and camera selection; after tracking data becomes stale or the face disappears, the avatar returns to neutral. Capture retries after temporary camera errors.
- **WebGL error:** use a desktop browser with WebGL enabled and check its GPU/driver diagnostics. The page displays renderer initialization and context-loss errors.
- **Virtual camera disconnected:** verify `/dev/video10`, write access, `gst-launch-1.0`, and GStreamer V4L2 elements. The status API shows startup errors, and goes disconnected when recent writes stop.
- **No avatar expressions:** inspect the loaded model's expression list. A model without a compatible expression cannot show that mapped action.

## Tests

```bash
source .venv/bin/activate
python -m unittest discover -v
npm --prefix web test
```

Automated tests cover queue bounds, tracking serialization/loss/reacquisition, camera configuration/cleanup/retry, blendshape transport, API validation and lifecycle, virtual-camera status/stop/restart, expression/gaze/blink/head mapping, WebGL errors/context restoration, and rolling metrics. Hardware tests and browser-to-real-avatar output require the local webcam, a loaded local VRM, and `/dev/video10`; passing unit tests alone does not verify those.

## Attribution and dependency licensing

This prototype retains attribution to `podlomar/mimic` and the pinned commit above. The pinned Mimic README describes the project as MIT, but the pinned tree contains no separate `LICENSE` file; verify the upstream license before redistribution. Browser package metadata identifies Three.js and `@pixiv/three-vrm` as MIT. Python dependencies have their own licenses (MediaPipe/OpenCV package metadata reports Apache 2.0; NumPy is BSD); review the exact installed distribution notices before packaging. The local MediaPipe model under `models/` is ignored by Git and is not redistributed. No project-wide redistribution license is asserted here.
