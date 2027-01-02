"""V4L2 webcam capture configuration and lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


class CameraError(RuntimeError):
    """Raised when a local camera cannot be opened or read."""


@dataclass(frozen=True)
class CameraSettings:
    device: str = "/dev/video0"
    width: int = 640
    height: int = 480
    fps: int = 30

    def validate(self) -> "CameraSettings":
        device_name = Path(self.device).name
        if not (device_name.startswith("video") and device_name[5:].isdigit()) and not self.device.startswith("/dev/v4l/by-id/"):
            raise ValueError("Camera device must be /dev/videoN or a /dev/v4l/by-id/... path.")
        if any(value <= 0 or value > 4096 for value in (self.width, self.height)):
            raise ValueError("Camera width and height must be between 1 and 4096 pixels.")
        if self.fps <= 0 or self.fps > 120:
            raise ValueError("Camera FPS must be between 1 and 120.")
        return self


def camera_source(device: str) -> int | str:
    name = Path(device).name
    return int(name[5:]) if name.startswith("video") and name[5:].isdigit() else device


class CameraCapture:
    def __init__(self, settings: CameraSettings, capture_factory=None):
        self.settings = settings.validate()
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._capture = None

    def open(self) -> "CameraCapture":
        try:
            capture = self._capture_factory(camera_source(self.settings.device), cv2.CAP_V4L2)
        except Exception as exc:
            raise CameraError(f"Could not open camera {self.settings.device}: {exc}") from exc
        self._capture = capture
        if not capture.isOpened():
            self.close()
            raise CameraError(f"Could not open camera {self.settings.device}; check that it exists and is accessible.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        capture.set(cv2.CAP_PROP_FPS, self.settings.fps)
        return self

    def read(self):
        if self._capture is None:
            raise CameraError("Camera is not open.")
        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraError(f"Camera {self.settings.device} stopped returning frames.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise CameraError("Camera returned a frame with an unsupported pixel format.")
        return frame

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()

    def __enter__(self) -> "CameraCapture":
        return self.open()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
