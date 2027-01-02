import threading
import time

import cv2
import numpy as np
import pytest

from backend.avatar_engine.capture import CameraSettings
from backend.avatar_engine.rendering import decode_rendered_jpeg
from backend.avatar_engine.runtime import AvatarRuntime
from backend.avatar_engine.tracking import TrackingObservation


def jpeg_bytes(width=64, height=48):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, data = cv2.imencode(".jpg", image)
    assert ok
    return data.tobytes()


class LoopCapture:
    def __init__(self, settings, stop):
        self.stop = stop

    def open(self):
        return self

    def read(self):
        self.stop.wait(0.003)
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def close(self):
        pass


class LoopTracker:
    def process(self, frame, sequence, stamp, captured_unix_ms=None):
        return TrackingObservation(
            sequence=sequence,
            captured_monotonic_ms=stamp,
            captured_unix_ms=captured_unix_ms or time.time_ns() / 1_000_000,
            generated_unix_ms=time.time_ns() / 1_000_000,
            face_detected=True,
            blendshapes={"jawOpen": 0.2},
            head_transform=None,
            face_position={"x": 0.5, "y": 0.5},
            gaze={"horizontal": 0, "vertical": 0, "left": {}, "right": {}},
            facial={"expression": "neutral", "mouth": {}, "scores": {}},
            inference_ms=1.0,
            frame_width=64,
            frame_height=48,
        )

    def close(self):
        pass


def test_rendered_jpeg_is_validated_and_resized():
    decoded = decode_rendered_jpeg(jpeg_bytes(), 128, 72)
    assert decoded.bgr.shape == (72, 128, 3)
    assert (decoded.source_width, decoded.source_height) == (64, 48)
    with pytest.raises(ValueError, match="JPEG"):
        decode_rendered_jpeg(b"not an image")
    with pytest.raises(ValueError, match="8 MiB"):
        decode_rendered_jpeg(b"x" * (8 * 1024 * 1024 + 1))


def test_runtime_starts_publishes_state_and_stops_cleanly():
    stop = threading.Event()
    runtime = AvatarRuntime(
        capture_factory=lambda settings: LoopCapture(settings, stop),
        tracker_factory=LoopTracker,
    )
    assert runtime.start(CameraSettings())["state"] in {"starting", "running"}
    deadline = time.monotonic() + 1
    while runtime.snapshot()["sequence"] == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    state = runtime.snapshot()
    assert state["face_detected"]
    assert state["blendshapes"] == {"jawOpen": 0.2}
    assert runtime.stop()["state"] == "stopped"


def test_runtime_rejects_changed_camera_settings_while_running():
    stop = threading.Event()
    runtime = AvatarRuntime(
        capture_factory=lambda settings: LoopCapture(settings, stop),
        tracker_factory=LoopTracker,
    )
    runtime.start(CameraSettings())
    with pytest.raises(RuntimeError, match="different camera settings"):
        runtime.start(CameraSettings("/dev/video2"))
    runtime.stop()
