"""Small, dependency-free helpers for Mimic's live pipeline."""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CameraConfig:
    device: str = "/dev/video0"
    width: int = 640
    height: int = 480
    fps: int = 30
    backend: str = "opencv"


@dataclass(frozen=True)
class TrackingMessage:
    protocol_version: int
    sequence: int
    capture_timestamp_ms: int
    capture_unix_ms: float
    generated_unix_ms: float
    face_detected: bool
    confidence: float | None
    blendshapes: dict[str, float]
    head_transform: list[float] | None
    face_position: dict[str, float]
    inference_ms: float
    capture_fps: float


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def camera_device(value: str) -> str:
    value = value.strip()
    if not value or any(ord(ch) < 32 for ch in value) or any(ch in value for ch in '!"'):
        raise argparse.ArgumentTypeError("must be a non-empty V4L2 device path, such as /dev/video0")
    if not (re.fullmatch(r"/dev/video\d+", value) or value.startswith("/dev/v4l/by-id/")):
        raise argparse.ArgumentTypeError("must be /dev/videoN or a /dev/v4l/by-id/... path")
    return value


def build_camera_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Mimic's CPU webcam avatar overlay")
    parser.add_argument("--device", type=camera_device, default="/dev/video0", help="V4L2 camera path (default: /dev/video0)")
    parser.add_argument("--width", type=positive_int, default=640, help="requested capture width (default: 640)")
    parser.add_argument("--height", type=positive_int, default=480, help="requested capture height (default: 480)")
    parser.add_argument("--fps", type=positive_int, default=30, help="requested capture frame rate (default: 30)")
    parser.add_argument("--backend", choices=("opencv", "gstreamer"), default="opencv", help="camera capture backend (default: opencv)")
    return parser


def camera_config_from_args(argv: list[str] | None = None) -> CameraConfig:
    args = build_camera_parser().parse_args(argv)
    return CameraConfig(args.device, args.width, args.height, args.fps, args.backend)


def make_pipeline_description(config: CameraConfig) -> str:
    # decodebin supports both raw V4L2 formats and compressed formats such as MJPEG.
    # The capsfilter lets GStreamer fail clearly if the requested mode cannot be negotiated.
    device = config.device.replace("\\", "\\\\").replace('"', '\\"')
    return (
        f'v4l2src device="{device}" do-timestamp=true ! decodebin ! videoconvert ! '
        f"video/x-raw,format=BGR,width={config.width},height={config.height},framerate={config.fps}/1 ! "
        "appsink name=sink sync=false max-buffers=1 drop=true"
    )


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def build_tracking_message(frame: Any, face: Any | None, inference_ms: float, sequence: int) -> TrackingMessage:
    if face is None:
        detected = False
        expressions: dict[str, float] = {}
        transform = None
        position = {"x": 0.5, "y": 0.5}
    else:
        detected = True
        # Keep the complete MediaPipe blendshape set. Filtering here previously
        # removed signals used by the browser for brows, cheeks, surprise and anger.
        expressions = {
            name: _finite_float(value)
            for name, value in face.blendshapes.items()
            if isinstance(name, str) and name and len(name) <= 64
        }
        raw_transform = getattr(face, "head_transform", None)
        transform = None
        if raw_transform is not None:
            values = [_finite_float(value, float("nan")) for value in raw_transform]
            if len(values) == 16 and all(math.isfinite(value) for value in values):
                transform = values
        position = {
            "x": _finite_float(face.nose_x / max(1, frame.width), 0.5),
            "y": _finite_float(face.nose_y / max(1, frame.height), 0.5),
        }
    return TrackingMessage(
        protocol_version=1,
        sequence=sequence,
        capture_timestamp_ms=int(frame.captured_stamp),
        capture_unix_ms=_finite_float(getattr(frame, "captured_unix_ms", 0.0)),
        generated_unix_ms=time.time_ns() / 1_000_000,
        face_detected=detected,
        confidence=None,
        blendshapes=expressions,
        head_transform=transform,
        face_position=position,
        inference_ms=max(0.0, _finite_float(inference_ms)),
        capture_fps=max(0.0, _finite_float(frame.fps)),
    )


def serialize_tracking_message(message: TrackingMessage | dict[str, Any]) -> str:
    payload = asdict(message) if isinstance(message, TrackingMessage) else message
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def record_drop(counter: Any | None) -> None:
    if counter is None:
        return
    lock = getattr(counter, "get_lock", lambda: None)()
    if lock is None:
        counter.value += 1
    else:
        with lock:
            counter.value += 1


def put_latest(
    target: Any,
    item: Any,
    stop_event: Any | None = None,
    dropped_counter: Any | None = None,
) -> bool:
    """Insert without waiting on capacity, evicting stale queued items as needed."""
    while stop_event is None or not stop_event.is_set():
        try:
            target.put_nowait(item)
            return True
        except queue.Full:
            try:
                target.get_nowait()
            except queue.Empty:
                # multiprocessing.Queue's feeder thread can briefly make a full queue
                # appear empty to get_nowait; retry promptly and observe stop_event.
                time.sleep(0.001)
                continue
            except (BrokenPipeError, EOFError, OSError, ValueError):
                return False
            record_drop(dropped_counter)
        except (BrokenPipeError, EOFError, OSError, ValueError):
            return False
    return False


@dataclass
class FaceTrackingState:
    face_detected: bool = False
    eye_blink_left: float = 0.0
    eye_blink_right: float = 0.0
    tilt: float = 0.0
    scale: float = 1.0
    cx: int = 320
    cy: int = 240

    def update(self, face: Any | None, width: int = 640, height: int = 480) -> None:
        if face is None:
            self.face_detected = False
            self.eye_blink_left = 0.0
            self.eye_blink_right = 0.0
            self.tilt = 0.0
            self.scale = 1.0
            self.cx = width // 2
            self.cy = height // 2
            return
        self.face_detected = True
        self.eye_blink_left = face.blendshapes.get("eyeBlinkLeft", 0.0)
        self.eye_blink_right = face.blendshapes.get("eyeBlinkRight", 0.0)
        self.tilt = face.tilt
        self.scale = face.scale
        self.cx = face.nose_x
        self.cy = face.nose_y


def percentile(values: list[float] | tuple[float, ...], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def capture_to_display_ms(captured_stamp_ms: int, displayed_stamp_ms: int) -> float:
    return max(0.0, float(displayed_stamp_ms - captured_stamp_ms))


class PerformanceMetrics:
    """Rolling display/inference/render statistics and run latency samples."""

    def __init__(self, window_size: int = 300):
        self.latencies: deque[float] = deque(maxlen=window_size)
        self.inference: deque[float] = deque(maxlen=window_size)
        self.render: deque[float] = deque(maxlen=window_size)
        self._last_display_s: float | None = None
        self._display_intervals: deque[float] = deque(maxlen=window_size)
        self._latency_histogram = [0] * 5002
        self._displayed_frames = 0
        self._total_dropped = 0
        self._lock = threading.Lock()

    def add_display(self, captured_ms: int, displayed_ms: int, inference_ms: float, render_ms: float, dropped: int = 0) -> None:
        latency = capture_to_display_ms(captured_ms, displayed_ms)
        now = time.monotonic()
        with self._lock:
            self.latencies.append(latency)
            bucket = min(5000, int(latency))
            self._latency_histogram[bucket] += 1
            self._displayed_frames += 1
            self.inference.append(max(0.0, inference_ms))
            self.render.append(max(0.0, render_ms))
            if self._last_display_s is not None and now > self._last_display_s:
                self._display_intervals.append(now - self._last_display_s)
            self._last_display_s = now
            self._total_dropped = max(self._total_dropped, dropped)

    def rolling(self) -> dict[str, float | int]:
        with self._lock:
            fps = 1.0 / (sum(self._display_intervals) / len(self._display_intervals)) if self._display_intervals else 0.0
            return {
                "fps": fps,
                "inference_ms": sum(self.inference) / len(self.inference) if self.inference else 0.0,
                "render_ms": sum(self.render) / len(self.render) if self.render else 0.0,
                "latency_ms": sum(self.latencies) / len(self.latencies) if self.latencies else 0.0,
                "dropped_frames": self._total_dropped,
            }

    def summary(self) -> dict[str, float | int]:
        with self._lock:
            def histogram_percentile(pct: float) -> float:
                if not self._displayed_frames:
                    return 0.0
                target = max(1, math.ceil(self._displayed_frames * pct / 100.0))
                seen = 0
                for bucket, count in enumerate(self._latency_histogram):
                    seen += count
                    if seen >= target:
                        return float(bucket)
                return 5001.0

            return {
                "displayed_frames": self._displayed_frames,
                "dropped_frames": self._total_dropped,
                "latency_p50_ms": histogram_percentile(50),
                "latency_p95_ms": histogram_percentile(95),
            }


def parse_camera_settings(device: str, width: int, height: int, fps: int, backend: str = "opencv") -> CameraConfig:
    # Direct constructor validation is useful to callers that do not use argparse.
    device = camera_device(device)
    for name, value in (("width", width), ("height", height), ("fps", fps)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if backend not in ("opencv", "gstreamer"):
        raise ValueError("backend must be 'opencv' or 'gstreamer'")
    return CameraConfig(device, width, height, fps, backend)
