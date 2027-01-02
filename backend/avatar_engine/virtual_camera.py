"""FaceShield-owned GStreamer writer for a configured V4L2 loopback device."""

from __future__ import annotations

import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from backend.avatar_engine.rendering import decode_rendered_jpeg


class VirtualCameraError(RuntimeError):
    """Raised when the local V4L2 output cannot be started or written."""


class VirtualCameraOutput:
    def __init__(self, device: str = "/dev/video10", width: int = 1280, height: int = 720, fps: int = 30):
        if not re.fullmatch(r"/dev/video\d+", device):
            raise ValueError("Virtual camera device must be /dev/videoN.")
        if width <= 0 or height <= 0 or fps <= 0 or fps > 60:
            raise ValueError("Virtual-camera dimensions and FPS are invalid.")
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._queue: queue.Queue[tuple[object, float]] = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen | None = None
        self._active = False
        self._error: str | None = None
        self._started = 0
        self._restarts = 0
        self._uploads = 0
        self._writes = 0
        self._dropped = 0
        self._last_write: float | None = None
        self._last_latency_ms: float | None = None
        self._upload_times: deque[float] = deque(maxlen=120)
        self._write_times: deque[float] = deque(maxlen=120)
        self._decode_ms: deque[float] = deque(maxlen=120)
        self._write_ms: deque[float] = deque(maxlen=120)
        self._canvas_capture_ms: deque[float] = deque(maxlen=120)
        self._jpeg_encode_ms: deque[float] = deque(maxlen=120)
        self._previous_upload_rtt_ms: deque[float] = deque(maxlen=120)
        self._canvas_capture_fps = 0.0

    def pipeline(self) -> list[str]:
        return [
            "gst-launch-1.0", "-q", "fdsrc", "fd=0", "do-timestamp=true", "!", "rawvideoparse",
            "format=rgb", f"width={self.width}", f"height={self.height}", f"framerate={self.fps}/1", "!",
            "videoconvert", "!", "queue", "max-size-buffers=1", "max-size-bytes=0", "max-size-time=0",
            "leaky=downstream", "!", f"video/x-raw,format=YUY2,width={self.width},height={self.height},framerate={self.fps}/1", "!",
            "v4l2sink", f"device={self.device}", "sync=false",
        ]

    @staticmethod
    def _rate(samples: deque[float], now: float) -> float:
        recent = [stamp for stamp in samples if now - stamp <= 2.0]
        if len(recent) < 2 or recent[-1] <= recent[0]:
            return 0.0
        return (len(recent) - 1) / (recent[-1] - recent[0])

    @staticmethod
    def _percentiles(samples: deque[float]) -> dict:
        if not samples:
            return {"p50": 0.0, "p95": 0.0}
        ordered = sorted(samples)
        return {"p50": ordered[round((len(ordered) - 1) * .50)], "p95": ordered[round((len(ordered) - 1) * .95)]}

    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            alive = self._process is not None and self._process.poll() is None
            write_age = (now - self._last_write) * 1000 if self._last_write is not None else None
            if not self._active:
                state = "stopped"
            elif not alive:
                state = "error" if self._error else "starting"
            elif write_age is None:
                state = "starting"
            elif write_age > 1500:
                state = "disconnected"
            else:
                state = "connected"
            return {
                "state": state,
                "active": self._active,
                "device": self.device,
                "width": self.width,
                "height": self.height,
                "fps": self._rate(self._write_times, now) if state == "connected" else 0.0,
                "upload_fps": self._rate(self._upload_times, now),
                "decode_ms": self._percentiles(self._decode_ms),
                "write_ms": self._percentiles(self._write_ms),
                "canvas_capture_ms": self._percentiles(self._canvas_capture_ms),
                "jpeg_encode_ms": self._percentiles(self._jpeg_encode_ms),
                "upload_rtt_ms": self._percentiles(self._previous_upload_rtt_ms),
                "canvas_capture_fps": self._canvas_capture_fps,
                "queue_depth": self._queue.qsize(),
                "pipeline_restarts": self._restarts,
                "upload_count": self._uploads,
                "written_count": self._writes,
                "dropped_frames": self._dropped,
                "last_write_age_ms": write_age,
                "last_latency_ms": self._last_latency_ms,
                "pipeline_running": alive,
                "error": self._error,
            }

    def start(self) -> dict:
        with self._lock:
            if self._active:
                return self.status()
            if not Path(self.device).exists():
                raise VirtualCameraError(f"Virtual camera device {self.device} is missing. Configure v4l2loopback first.")
            if not os.access(self.device, os.W_OK):
                raise VirtualCameraError(f"No write permission for {self.device}.")
            if shutil.which("gst-launch-1.0") is None:
                raise VirtualCameraError("gst-launch-1.0 is required for virtual-camera output.")
            self._active = True
            self._error = None
            self._last_write = None
            self._stop.clear()
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, name="faceshield-avatar-camera", daemon=True)
            self._thread.start()
        if not self._ready.wait(2.0):
            self.stop()
            raise VirtualCameraError("Timed out while starting the GStreamer virtual-camera writer.")
        status = self.status()
        if status["state"] == "error":
            message = status["error"] or "GStreamer could not start the virtual camera."
            self.stop()
            raise VirtualCameraError(message)
        return status

    def stop(self) -> dict:
        with self._lock:
            self._active = False
            self._stop.set()
            thread = self._thread
            process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            if thread is None or not thread.is_alive():
                self._thread = None
                self._process = None
        return self.status()

    def submit_jpeg(
        self,
        payload: bytes,
        timestamp_unix_ms: float,
        upstream_drops: int = 0,
        *,
        canvas_capture_ms: float = 0.0,
        jpeg_encode_ms: float = 0.0,
        previous_upload_rtt_ms: float = 0.0,
        canvas_capture_fps: float = 0.0,
    ) -> dict:
        if not math.isfinite(float(timestamp_unix_ms)) or timestamp_unix_ms <= 0:
            raise ValueError("Frame timestamp must be a positive Unix timestamp in milliseconds.")
        if upstream_drops < 0 or upstream_drops > 1_000_000:
            raise ValueError("Dropped-frame count is outside the accepted range.")
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in (
            canvas_capture_ms, jpeg_encode_ms, previous_upload_rtt_ms, canvas_capture_fps,
        )):
            raise ValueError("Browser frame metrics must be finite, non-negative values.")
        if not self.status()["active"]:
            raise VirtualCameraError("Virtual camera is stopped.")
        started = time.perf_counter_ns()
        frame = decode_rendered_jpeg(payload, self.width, self.height).bgr
        decode_ms = (time.perf_counter_ns() - started) / 1_000_000
        try:
            self._queue.put_nowait((frame, timestamp_unix_ms))
        except queue.Full:
            try:
                self._queue.get_nowait()
                with self._lock:
                    self._dropped += 1
            except queue.Empty:
                pass
            self._queue.put_nowait((frame, timestamp_unix_ms))
        now = time.monotonic()
        with self._lock:
            self._uploads += 1
            self._upload_times.append(now)
            self._decode_ms.append(decode_ms)
            self._canvas_capture_ms.append(float(canvas_capture_ms))
            self._jpeg_encode_ms.append(float(jpeg_encode_ms))
            self._previous_upload_rtt_ms.append(float(previous_upload_rtt_ms))
            self._canvas_capture_fps = float(canvas_capture_fps)
            self._dropped += upstream_drops
        return {"accepted": True, "queue_depth": self._queue.qsize(), "decode_ms": decode_ms}

    def _run(self) -> None:
        first_start = True
        while not self._stop.is_set():
            process = None
            try:
                process = subprocess.Popen(self.pipeline(), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)
                with self._lock:
                    self._process = process
                    self._started += 1
                    self._restarts = max(0, self._started - 1)
                    self._last_write = None
                time.sleep(0.15)
                if process.poll() is not None:
                    detail = process.stderr.read().decode("utf-8", errors="replace").strip() if process.stderr else ""
                    raise VirtualCameraError(detail or f"GStreamer exited with status {process.returncode}.")
                self._ready.set()
                while not self._stop.is_set():
                    try:
                        frame, timestamp = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        if process.poll() is not None:
                            raise VirtualCameraError(f"GStreamer exited with status {process.returncode}.")
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if process.stdin is None:
                        raise VirtualCameraError("GStreamer input pipe closed.")
                    write_started = time.perf_counter_ns()
                    payload = memoryview(rgb).cast("B")
                    offset = 0
                    while offset < len(payload):
                        written = process.stdin.write(payload[offset:])
                        if not written:
                            raise BrokenPipeError("GStreamer stopped accepting avatar frames.")
                        offset += written
                    write_ms = (time.perf_counter_ns() - write_started) / 1_000_000
                    now = time.monotonic()
                    with self._lock:
                        self._writes += 1
                        self._write_times.append(now)
                        self._write_ms.append(write_ms)
                        self._last_write = now
                        self._last_latency_ms = max(0.0, time.time() * 1000 - timestamp)
                        self._error = None
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
                if first_start:
                    self._ready.set()
                    first_start = False
                if not self._stop.is_set():
                    self._stop.wait(1.0)
            finally:
                if process is not None:
                    if process.stdin:
                        try:
                            process.stdin.close()
                        except OSError:
                            pass
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            process.kill()
                with self._lock:
                    if self._process is process:
                        self._process = None
        with self._lock:
            self._active = False
            self._thread = None
