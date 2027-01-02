from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backend.avatar_engine.capture import CameraCapture, CameraError, CameraSettings, camera_source
from backend.avatar_engine.tracking import FaceLandmarkTracker, TrackerError


class FakeCapture:
    def __init__(self, opened=True, frame=None):
        self.opened = opened
        self.frame = frame if frame is not None else np.zeros((48, 64, 3), dtype=np.uint8)
        self.set_calls = []
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return True

    def read(self):
        return (True, self.frame) if self.opened else (False, None)

    def release(self):
        self.released = True


def test_camera_settings_validate_device_and_ranges():
    assert CameraSettings("/dev/video3", 800, 600, 25).validate().fps == 25
    assert camera_source("/dev/video3") == 3
    assert camera_source("/dev/v4l/by-id/camera") == "/dev/v4l/by-id/camera"
    with pytest.raises(ValueError):
        CameraSettings("../video3").validate()
    with pytest.raises(ValueError):
        CameraSettings("/dev/video0", 9000, 480, 30).validate()


def test_camera_capture_sets_mode_reads_and_releases():
    device = FakeCapture()
    capture = CameraCapture(CameraSettings("/dev/video0", 640, 480, 30), lambda *_: device).open()
    assert capture.read().shape == (48, 64, 3)
    assert len(device.set_calls) == 3
    capture.close()
    assert device.released


def test_camera_capture_reports_open_and_read_errors():
    with pytest.raises(CameraError, match="Could not open camera"):
        CameraCapture(CameraSettings(), lambda *_: FakeCapture(opened=False)).open()
    no_frame = FakeCapture()
    no_frame.read = Mock(return_value=(False, None))
    capture = CameraCapture(CameraSettings(), lambda *_: no_frame).open()
    with pytest.raises(CameraError, match="stopped returning frames"):
        capture.read()
    capture.close()


def test_face_tracker_requires_local_model(tmp_path):
    with pytest.raises(TrackerError, match="model is missing"):
        FaceLandmarkTracker(tmp_path / "missing.task")


def test_face_tracker_returns_pose_blendshapes_gaze_and_expression(monkeypatch, tmp_path):
    model = tmp_path / "model.task"
    model.write_bytes(b"model")
    categories = [SimpleNamespace(category_name="eyeLookOutLeft", score=0.7), SimpleNamespace(category_name="mouthSmileLeft", score=0.9)]
    points = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    points[168] = SimpleNamespace(x=0.42, y=0.63, z=0.0)
    detector = Mock()
    detector.detect_for_video.return_value = SimpleNamespace(
        face_landmarks=[points], face_blendshapes=[categories], facial_transformation_matrixes=[np.eye(4)]
    )
    monkeypatch.setattr("backend.avatar_engine.tracking.vision.FaceLandmarker.create_from_options", lambda _options: detector)
    tracker = FaceLandmarkTracker(model)
    result = tracker.process(np.zeros((48, 64, 3), dtype=np.uint8), 3, 1234.0, 9999.0)
    assert result.face_detected
    assert result.face_position == {"x": 0.42, "y": 0.63}
    assert len(result.head_transform) == 16
    assert result.gaze["left"]["horizontal"] == 0.7
    assert result.facial["expression"] == "happy"
    assert result.frame_width == 64 and result.frame_height == 48
    tracker.close()
    detector.close.assert_called_once()


def test_face_tracker_returns_neutral_observation_without_face(monkeypatch, tmp_path):
    model = tmp_path / "model.task"
    model.write_bytes(b"model")
    detector = Mock()
    detector.detect_for_video.return_value = SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    monkeypatch.setattr("backend.avatar_engine.tracking.vision.FaceLandmarker.create_from_options", lambda _options: detector)
    result = FaceLandmarkTracker(model).process(np.zeros((48, 64, 3), dtype=np.uint8), 4, 1235.0, 10000.0)
    assert result.face_detected is False
    assert result.blendshapes == {}
    assert result.head_transform is None
    assert result.facial["expression"] == "neutral"
