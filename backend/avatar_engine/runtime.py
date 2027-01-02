"""Threaded camera and tracking lifecycle used by the FaceShield API."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from backend.avatar_engine.capture import CameraCapture, CameraSettings
from backend.avatar_engine.tracking import FaceLandmarkTracker


class AvatarRuntime:
    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        capture_factory: Callable = CameraCapture,
        tracker_factory: Callable = FaceLandmarkTracker,
    ):
        self.model_path = Path(model_path) if model_path is not None else None
        self._capture_factory = capture_factory
        self._tracker_factory = tracker_factory
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._settings = CameraSettings()
        self._state = self._neutral_state("stopped")
        self._error: str | None = None
        self._capture_fps = 0.0
        self._capture_samples: list[float] = []
        self._sequence = 0
        self._reconnects = 0

    @staticmethod
    def _neutral_state(state: str) -> dict:
        return {
            "protocol_version": 1,
            "sequence": 0,
            "capture_timestamp_ms": 0.0,
            "capture_unix_ms": 0.0,
            "generated_unix_ms": time.time_ns() / 1_000_000,
            "face_detected": False,
            "confidence": None,
            "blendshapes": {},
            "head_transform": None,
            "face_position": {"x": 0.5, "y": 0.5},
            "gaze": {"horizontal": 0.0, "vertical": 0.0, "left": {"horizontal": 0.0, "vertical": 0.0}, "right": {"horizontal": 0.0, "vertical": 0.0}},
            "facial": {"expression": "neutral", "expression_weight": 1.0, "scores": {}, "mouth": {"jaw_open": 0.0, "mouth_open": 0.0, "movement": 0.0, "visemes": {}}, "lip_sync_status": "Mouth closed · webcam"},
            "inference_ms": 0.0,
            "capture_fps": 0.0,
            "frame_width": 0,
            "frame_height": 0,
            "runtime_state": state,
        }

    def start(self, settings: CameraSettings | None = None) -> dict:
        requested = (settings or self._settings).validate()
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                if requested != self._settings:
                    raise RuntimeError("Tracking is already running with different camera settings. Stop it first.")
                return self.status()
            self._settings = requested
            self._stop.clear()
            self._ready.clear()
            self._error = None
            self._capture_fps = 0.0
            self._capture_samples = []
            self._state = self._neutral_state("starting")
            self._thread = threading.Thread(target=self._run, name="faceshield-avatar-tracking", daemon=True)
            self._thread.start()
        self._ready.wait(timeout=5.0)
        return self.status()

    def stop(self, timeout: float = 3.0) -> dict:
        with self._lock:
            thread = self._thread
            if thread is None:
                self._state = self._neutral_state("stopped")
                self._error = None
                return self.status()
            self._stop.set()
        thread.join(timeout=max(0.0, timeout))
        with self._lock:
            if not thread.is_alive():
                self._thread = None
                self._state = self._neutral_state("stopped")
                self._error = None
                self._capture_fps = 0.0
            else:
                self._state = {**self._state, "runtime_state": "stopping"}
        return self.status()

    def snapshot(self) -> dict:
        with self._lock:
            state = dict(self._state)
            state["blendshapes"] = dict(self._state.get("blendshapes", {}))
            state["face_position"] = dict(self._state.get("face_position", {}))
            state["gaze"] = dict(self._state.get("gaze", {}))
            state["facial"] = dict(self._state.get("facial", {}))
            return state

    def status(self) -> dict:
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            state = self._state.get("runtime_state", "stopped")
            return {
                "state": state,
                "active": alive and not self._stop.is_set(),
                "device": self._settings.device,
                "width": self._settings.width,
                "height": self._settings.height,
                "requested_fps": self._settings.fps,
                "capture_fps": self._capture_fps,
                "sequence": self._sequence,
                "reconnects": self._reconnects,
                "error": self._error,
            }

    def _run(self) -> None:
        tracker = None
        try:
            tracker = self._tracker_factory() if self.model_path is None else self._tracker_factory(self.model_path)
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._state = self._neutral_state("error")
            self._ready.set()
            return

        retry_delay = 0.25
        try:
            while not self._stop.is_set():
                capture = self._capture_factory(self._settings)
                try:
                    capture.open()
                    with self._lock:
                        self._error = None
                        self._state = {**self._neutral_state("running"), "sequence": self._sequence}
                        self._reconnects += 1 if self._sequence else 0
                    self._ready.set()
                    retry_delay = 0.25
                    previous_capture = None
                    while not self._stop.is_set():
                        frame = capture.read()
                        stamp = time.monotonic() * 1000.0
                        captured_unix_ms = time.time_ns() / 1_000_000
                        if previous_capture is not None and stamp > previous_capture:
                            fps = 1000.0 / (stamp - previous_capture)
                            with self._lock:
                                self._capture_samples.append(fps)
                                self._capture_samples = self._capture_samples[-60:]
                                self._capture_fps = sum(self._capture_samples) / len(self._capture_samples)
                        previous_capture = stamp
                        with self._lock:
                            self._sequence += 1
                            sequence = self._sequence
                        observation = tracker.process(frame, sequence, stamp, captured_unix_ms)
                        with self._lock:
                            self._state = {**observation.as_dict(), "capture_fps": self._capture_fps, "runtime_state": "running"}
                except Exception as exc:
                    if self._stop.is_set():
                        break
                    with self._lock:
                        self._error = str(exc)
                        self._state = {**self._neutral_state("reconnecting"), "sequence": self._sequence}
                    self._ready.set()
                    self._stop.wait(retry_delay)
                    retry_delay = min(2.0, retry_delay * 2)
                finally:
                    capture.close()
        finally:
            if tracker is not None:
                tracker.close()
            self._ready.set()
            with self._lock:
                if self._thread is threading.current_thread():
                    self._thread = None
                if self._stop.is_set():
                    self._state = self._neutral_state("stopped")
                    self._error = None

