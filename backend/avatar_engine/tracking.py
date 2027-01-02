"""FaceShield's streaming MediaPipe Face Landmarker adapter."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.services.face_detection import MODEL_PATH as DEFAULT_MODEL_PATH
from backend.avatar_engine.expressions import analyze_expressions
from backend.avatar_engine.gaze import gaze_from_blendshapes


class TrackerError(RuntimeError):
    """Raised when the local Face Landmarker cannot start or process a frame."""


@dataclass(frozen=True)
class TrackingObservation:
    sequence: int
    captured_monotonic_ms: float
    captured_unix_ms: float
    generated_unix_ms: float
    face_detected: bool
    blendshapes: dict[str, float]
    head_transform: list[float] | None
    face_position: dict[str, float]
    gaze: dict
    facial: dict
    inference_ms: float
    frame_width: int
    frame_height: int

    def as_dict(self) -> dict:
        return {
            "protocol_version": 1,
            "sequence": self.sequence,
            "capture_timestamp_ms": self.captured_monotonic_ms,
            "capture_unix_ms": self.captured_unix_ms,
            "generated_unix_ms": self.generated_unix_ms,
            "face_detected": self.face_detected,
            "confidence": None,
            "blendshapes": self.blendshapes,
            "head_transform": self.head_transform,
            "face_position": self.face_position,
            "gaze": self.gaze,
            "facial": self.facial,
            "inference_ms": self.inference_ms,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
        }


class FaceLandmarkTracker:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise TrackerError(f"MediaPipe Face Landmarker model is missing: {self.model_path}")
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=python.BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._detector = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise TrackerError(f"Could not initialize MediaPipe Face Landmarker: {exc}") from exc

    def process(
        self, frame: np.ndarray, sequence: int, captured_monotonic_ms: float, captured_unix_ms: float | None = None
    ) -> TrackingObservation:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a BGR webcam frame with three channels.")
        height, width = frame.shape[:2]
        started = time.perf_counter_ns()
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = self._detector.detect_for_video(image, max(1, round(captured_monotonic_ms)))
        except Exception as exc:
            raise TrackerError(f"MediaPipe frame inference failed: {exc}") from exc
        inference_ms = (time.perf_counter_ns() - started) / 1_000_000
        now_ms = time.time_ns() / 1_000_000
        capture_wall_ms = captured_unix_ms if captured_unix_ms is not None else now_ms
        if not result.face_landmarks:
            return TrackingObservation(
                sequence, captured_monotonic_ms, capture_wall_ms, now_ms, False, {}, None,
                {"x": 0.5, "y": 0.5}, gaze_from_blendshapes({}),
                analyze_expressions({}), inference_ms, width, height,
            )

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            blendshapes = {
                item.category_name: float(item.score)
                for item in result.face_blendshapes[0]
                if item.category_name and math.isfinite(float(item.score))
            }
        landmarks = result.face_landmarks[0]
        nose = landmarks[168]
        head_transform = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            if matrix.shape == (4, 4) and np.isfinite(matrix).all():
                head_transform = matrix.reshape(-1).tolist()
        return TrackingObservation(
            sequence=sequence,
            captured_monotonic_ms=captured_monotonic_ms,
            captured_unix_ms=capture_wall_ms,
            generated_unix_ms=now_ms,
            face_detected=True,
            blendshapes=blendshapes,
            head_transform=head_transform,
            face_position={"x": float(np.clip(nose.x, 0.0, 1.0)), "y": float(np.clip(nose.y, 0.0, 1.0))},
            gaze=gaze_from_blendshapes(blendshapes),
            facial=analyze_expressions(blendshapes),
            inference_ms=inference_ms,
            frame_width=width,
            frame_height=height,
        )

    def close(self) -> None:
        detector, self._detector = self._detector, None
        if detector is not None:
            detector.close()
