"""Bounded browser-frame bridge to a Linux V4L2 loopback output."""

from __future__ import annotations

import json
import math
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from mimic.runtime import put_latest


class VirtualCameraOutput:
    """Accept JPEGs from the browser and write only those frames to V4L2."""

    def __init__(self, device: str = "/dev/video10", width: int = 1280, height: int = 720, fps: int = 30):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._frames: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=1)
        self._queue_drops = SimpleNamespace(value=0)
        self._stop = threading.Event()
        self._startup_ready = threading.Event()
        self._startup_error: str | None = None
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen | None = None
        self._status = "Disconnected"
        self._error = ""
        self._active = False
        self._dropped = 0
        self._output_times: deque[float] = deque(maxlen=120)
        self._upload_times: deque[float] = deque(maxlen=240)
        self._canvas_capture_ms: deque[float] = deque(maxlen=120)
        self._jpeg_encode_ms: deque[float] = deque(maxlen=120)
        self._jpeg_sizes: deque[float] = deque(maxlen=120)
        self._upload_rtt_ms: deque[float] = deque(maxlen=120)
        self._canvas_capture_fps: deque[float] = deque(maxlen=120)
        self._decode_ms: deque[float] = deque(maxlen=120)
        self._enqueue_ms: deque[float] = deque(maxlen=120)
        self._write_ms: deque[float] = deque(maxlen=120)
        self._pipeline_restarts = 0
        self._pipeline_starts = 0
        self._upload_count = 0
        self._write_count = 0
        self._rejected_count = 0
        self._last_upload_time: float | None = None
        self._last_write_time: float | None = None
        self._started_time: float | None = None
        self._last_frame_timestamp_ms: float | None = None
        self._last_latency_ms: float | None = None

    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            def rate(times: deque[float]) -> float:
                recent = [stamp for stamp in times if now - stamp <= 2.0]
                if len(recent) < 2:
                    return 0.0
                span = recent[-1] - recent[0]
                return (len(recent) - 1) / span if span > 0 else 0.0

            def summary(values: deque[float]) -> dict[str, float]:
                if not values:
                    return {"p50": 0.0, "p95": 0.0}
                ordered = sorted(values)
                return {
                    "p50": ordered[round((len(ordered) - 1) * 0.50)],
                    "p95": ordered[round((len(ordered) - 1) * 0.95)],
                }

            process_alive = self._process is not None and self._process.poll() is None
            write_age_ms = (now - self._last_write_time) * 1000 if self._last_write_time is not None else None
            if not self._active:
                state = "Disconnected"
                error = self._error
            elif self._process is None and self._thread is not None and self._thread.is_alive():
                state = "Disconnected" if self._error else "Starting"
                error = self._error or "Starting the GStreamer writer."
            elif not process_alive:
                state = "Disconnected"
                error = self._error or "GStreamer writer is not running."
            elif write_age_ms is None:
                state = "Starting"
                error = self._error or "Waiting for the first frame to be written."
            elif write_age_ms > 1500:
                state = "Disconnected"
                error = f"No completed GStreamer frame write for {write_age_ms:.0f} ms."
            else:
                state = "Connected"
                error = ""
            output_fps = rate(self._output_times) if state == "Connected" else 0.0
            return {
                "state": state,
                "error": error,
                "active": self._active,
                "device": self.device,
                "width": self.width,
                "height": self.height,
                "fps": output_fps,
                "browser_upload_fps": rate(self._upload_times),
                "browser_canvas_capture_fps": self._canvas_capture_fps[-1] if self._canvas_capture_fps else 0.0,
                "browser_capture_ms": summary(self._canvas_capture_ms),
                "jpeg_encode_ms": summary(self._jpeg_encode_ms),
                "jpeg_bytes": summary(self._jpeg_sizes),
                "upload_rtt_ms": summary(self._upload_rtt_ms),
                "decode_ms": summary(self._decode_ms),
                "enqueue_ms": summary(self._enqueue_ms),
                "gstreamer_write_ms": summary(self._write_ms),
                "pipeline_running": process_alive,
                "pipeline_restarts": self._pipeline_restarts,
                "upload_count": self._upload_count,
                "written_count": self._write_count,
                "rejected_count": self._rejected_count,
                "queue_depth": self._frames.qsize(),
                "last_upload_age_ms": (now - self._last_upload_time) * 1000 if self._last_upload_time is not None else None,
                "last_write_age_ms": write_age_ms,
                "dropped_frames": self._dropped + self._queue_drops.value,
                "last_frame_timestamp_ms": self._last_frame_timestamp_ms,
                "last_latency_ms": self._last_latency_ms,
            }

    def start(self) -> dict:
        with self._lock:
            if self._active:
                return self.status()
            if not Path(self.device).exists():
                message = f"Virtual camera device {self.device} is missing. Load the installed v4l2loopback module first."
                self._status, self._error = "Disconnected", message
                raise RuntimeError(message)
            if not os.access(self.device, os.W_OK):
                message = f"No write permission for {self.device}; check its owner and video-group permissions."
                self._status, self._error = "Disconnected", message
                raise RuntimeError(message)
            if not shutil.which("gst-launch-1.0"):
                message = "gst-launch-1.0 is required to send rendered frames to the V4L2 loopback device."
                self._status, self._error = "Disconnected", message
                raise RuntimeError(message)
            self._active = True
            self._status = "Starting"
            self._error = ""
            self._started_time = time.monotonic()
            # A restart must not inherit the previous run's last successful write
            # or FPS window; remain Starting until this pipeline writes again.
            self._output_times.clear()
            self._upload_times.clear()
            self._canvas_capture_ms.clear()
            self._jpeg_encode_ms.clear()
            self._jpeg_sizes.clear()
            self._upload_rtt_ms.clear()
            self._canvas_capture_fps.clear()
            self._decode_ms.clear()
            self._enqueue_ms.clear()
            self._write_ms.clear()
            self._last_upload_time = None
            self._last_write_time = None
            self._last_frame_timestamp_ms = None
            self._last_latency_ms = None
            self._startup_error = None
            self._startup_ready.clear()
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="mimic-virtual-camera", daemon=True)
            self._thread.start()
        if not self._startup_ready.wait(timeout=2.0):
            self.stop()
            raise RuntimeError("Timed out waiting for the GStreamer virtual-camera writer to start.")
        with self._lock:
            startup_error = self._startup_error
        if startup_error:
            self.stop()
            raise RuntimeError(startup_error)
        return self.status()

    def stop(self) -> dict:
        with self._lock:
            self._active = False
            self._stop.set()
            thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=0.5)
            if thread.is_alive():
                with self._lock:
                    process = self._process
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                thread.join(timeout=1.0)
        with self._lock:
            if thread is None or not thread.is_alive():
                self._status = "Disconnected"
                self._thread = None
        return self.status()

    def submit_jpeg(
        self,
        payload: bytes,
        timestamp_ms: float,
        upstream_drops: int = 0,
        *,
        canvas_capture_ms: float = 0.0,
        jpeg_encode_ms: float = 0.0,
        upload_rtt_ms: float = 0.0,
        canvas_capture_fps: float = 0.0,
    ) -> None:
        if not self._active:
            raise RuntimeError("Virtual camera is stopped.")
        if len(payload) > 8 * 1024 * 1024:
            raise ValueError("Rendered frame exceeds the 8 MB limit.")
        if not math.isfinite(float(timestamp_ms)) or float(timestamp_ms) <= 0:
            raise ValueError("Rendered frame timestamp must be a finite positive millisecond value.")
        if int(upstream_drops) < 0 or int(upstream_drops) > 1_000_000:
            raise ValueError("Dropped-frame count is outside the accepted range.")
        metrics = (canvas_capture_ms, jpeg_encode_ms, upload_rtt_ms, canvas_capture_fps)
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in metrics):
            raise ValueError("Rendered frame timing metrics must be finite, non-negative values.")
        source_width, source_height = self._jpeg_dimensions(payload)
        if source_width * source_height > max(self.width * self.height * 4, 1_048_576):
            raise ValueError("Rendered JPEG dimensions exceed the safe decode limit.")
        received = time.monotonic()
        decode_started = time.perf_counter_ns()
        encoded = np.frombuffer(payload, dtype=np.uint8)
        try:
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise ValueError("Rendered frame is not a valid JPEG image.") from exc
        if frame is None:
            with self._lock:
                self._rejected_count += 1
            raise ValueError("Rendered frame is not a valid JPEG image.")
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        decode_ms = (time.perf_counter_ns() - decode_started) / 1_000_000
        enqueue_started = time.perf_counter_ns()
        with self._lock:
            self._upload_count += 1
            self._upload_times.append(received)
            self._last_upload_time = received
            self._canvas_capture_ms.append(max(0.0, float(canvas_capture_ms)))
            self._jpeg_encode_ms.append(max(0.0, float(jpeg_encode_ms)))
            self._jpeg_sizes.append(float(len(payload)))
            self._upload_rtt_ms.append(max(0.0, float(upload_rtt_ms)))
            self._canvas_capture_fps.append(max(0.0, float(canvas_capture_fps)))
            self._decode_ms.append(decode_ms)
            self._dropped += max(0, int(upstream_drops))
        if not put_latest(self._frames, (frame, float(timestamp_ms)), self._stop, self._queue_drops):
            raise RuntimeError("Virtual camera output stopped while accepting a frame.")
        with self._lock:
            self._enqueue_ms.append((time.perf_counter_ns() - enqueue_started) / 1_000_000)

    @staticmethod
    def _jpeg_dimensions(payload: bytes) -> tuple[int, int]:
        if len(payload) < 4 or payload[:2] != b"\xff\xd8":
            raise ValueError("Rendered frame is not a valid JPEG image.")
        sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        offset = 2
        while offset < len(payload):
            if payload[offset] != 0xFF:
                raise ValueError("Rendered JPEG has an invalid marker sequence.")
            while offset < len(payload) and payload[offset] == 0xFF:
                offset += 1
            if offset >= len(payload):
                break
            marker = payload[offset]
            offset += 1
            if marker in {0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)}:
                if marker == 0xD9:
                    break
                continue
            if offset + 2 > len(payload):
                break
            segment_length = int.from_bytes(payload[offset : offset + 2], "big")
            if segment_length < 2 or offset + segment_length > len(payload):
                raise ValueError("Rendered JPEG contains a truncated segment.")
            if marker in sof_markers:
                if segment_length < 7:
                    raise ValueError("Rendered JPEG has an invalid frame header.")
                height = int.from_bytes(payload[offset + 3 : offset + 5], "big")
                width = int.from_bytes(payload[offset + 5 : offset + 7], "big")
                if width <= 0 or height <= 0:
                    raise ValueError("Rendered JPEG has invalid dimensions.")
                return width, height
            if marker == 0xDA:
                break
            offset += segment_length
        raise ValueError("Rendered frame is not a complete JPEG image.")

    def _pipeline(self) -> list[str]:
        return [
            "gst-launch-1.0", "-q", "fdsrc", "fd=0", "do-timestamp=true", "!", "rawvideoparse",
            "format=rgb", f"width={self.width}", f"height={self.height}", f"framerate={self.fps}/1", "!",
            "videoconvert", "!", "queue", "max-size-buffers=1", "max-size-bytes=0", "max-size-time=0",
            "leaky=downstream", "!", f"video/x-raw,format=YUY2,width={self.width},height={self.height},framerate={self.fps}/1", "!",
            "v4l2sink", f"device={self.device}", "sync=false",
        ]

    @staticmethod
    def _write_all(stream, payload: memoryview) -> None:
        offset = 0
        while offset < len(payload):
            written = stream.write(payload[offset:])
            if not written:
                raise BrokenPipeError("GStreamer stopped consuming frame bytes.")
            offset += written

    def _set_state(self, state: str, error: str = "") -> None:
        with self._lock:
            self._status = state
            self._error = error

    def _pipeline_started(self, process: subprocess.Popen) -> None:
        with self._lock:
            self._process = process
            self._pipeline_starts += 1
            self._pipeline_restarts = max(0, self._pipeline_starts - 1)
            # Never carry a prior process's successful write into a new writer.
            self._last_write_time = None
            self._last_frame_timestamp_ms = None
            self._last_latency_ms = None
            self._output_times.clear()
            self._status = "Starting"
            self._error = ""

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                process = subprocess.Popen(
                    self._pipeline(), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    bufsize=0,
                )
                self._pipeline_started(process)
                time.sleep(0.2)
                if process.poll() is not None:
                    detail = process.stderr.read().decode("utf-8", errors="replace").strip() if process.stderr else ""
                    suffix = f": {detail}" if detail else f" (exit {process.returncode})"
                    raise RuntimeError(f"GStreamer could not open {self.device} for video output{suffix}.")
                self._startup_ready.set()
                self._set_state("Starting")
                while not self._stop.is_set():
                    try:
                        frame, timestamp_ms = self._frames.get(timeout=0.1)
                    except queue.Empty:
                        if process.poll() is not None:
                            raise RuntimeError(f"Virtual camera writer exited (status {process.returncode}).")
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if process.stdin is None:
                        raise RuntimeError("GStreamer video input pipe closed.")
                    write_started = time.perf_counter_ns()
                    self._write_all(process.stdin, memoryview(rgb).cast("B"))
                    write_ms = (time.perf_counter_ns() - write_started) / 1_000_000
                    now = time.monotonic()
                    with self._lock:
                        self._output_times.append(now)
                        self._write_ms.append(write_ms)
                        self._write_count += 1
                        self._last_write_time = now
                        self._last_frame_timestamp_ms = timestamp_ms
                        self._last_latency_ms = max(0.0, time.time() * 1000 - timestamp_ms)
                        self._status = "Connected"
                        self._error = ""
            except (OSError, RuntimeError, BrokenPipeError) as exc:
                if not self._stop.is_set():
                    message = str(exc)
                    failed_process = self._process
                    if failed_process is not None and failed_process.poll() is not None and failed_process.stderr:
                        detail = failed_process.stderr.read().decode("utf-8", errors="replace").strip()
                        if detail:
                            message = f"{message}: {detail}"
                    with self._lock:
                        if not self._startup_ready.is_set():
                            self._startup_error = message
                            self._startup_ready.set()
                    self._set_state("Disconnected", message)
                    self._stop.wait(1.0)
            finally:
                process = self._process
                with self._lock:
                    self._process = None
                if process is not None:
                    try:
                        if process.stdin:
                            process.stdin.close()
                        if process.poll() is None:
                            process.terminate()
                            process.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        process.kill()
                with self._frames.mutex:
                    self._frames.queue.clear()
        self._set_state("Disconnected")


def test_pattern_frames(width: int, height: int, frame_index: int) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, : width // 3] = (0, 0, 255)
    frame[:, width // 3 : 2 * width // 3] = (0, 255, 0)
    frame[:, 2 * width // 3 :] = (255, 0, 0)
    cv2.putText(frame, f"FaceShield Virtual Camera test {frame_index}", (40, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Send a color-bar test pattern to a V4L2 loopback device.")
    parser.add_argument("--device", default="/dev/video10")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    output = VirtualCameraOutput(args.device, args.width, args.height, args.fps)
    try:
        output.start()
        end = time.monotonic() + args.seconds
        index = 0
        period = 1 / args.fps
        while time.monotonic() < end:
            frame = test_pattern_frames(args.width, args.height, index)
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise RuntimeError("Could not encode the virtual-camera test pattern.")
            output.submit_jpeg(encoded.tobytes(), time.time() * 1000)
            index += 1
            time.sleep(period)
        print(json.dumps(output.status(), indent=2))
        return 0 if output.status()["state"] == "Connected" else 1
    except (RuntimeError, ValueError) as exc:
        print(str(exc))
        return 1
    finally:
        output.stop()


if __name__ == "__main__":
    raise SystemExit(main())
