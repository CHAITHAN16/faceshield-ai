import math
import queue
import time
from pathlib import Path
from multiprocessing.queues import Queue
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from mimic.capture import FaceResult, SceneFrame, get_timestamp
from mimic.runtime import build_tracking_message, put_latest

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"


def head_tilt(landmarks) -> float:
    """Returns head roll in degrees. Positive = tilted right."""
    left = landmarks[33]
    right = landmarks[263]
    return math.degrees(math.atan2(right.y - left.y, right.x - left.x))


def face_scale(landmarks, width: int, height: int) -> float:
    top = landmarks[10]
    bottom = landmarks[152]
    dx = (bottom.x - top.x) * width
    dy = (bottom.y - top.y) * height
    return math.hypot(dx, dy) / 120


class FaceLandmarker:
    def __init__(self, model_path: str | Path = MODEL_PATH):
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe model not found at {str(model_path)!r}. Obtain the approved face_landmarker.task "
                "separately; this program does not download model files."
            )
        base_options = python.BaseOptions(
            model_asset_path=model_path,
            delegate=python.BaseOptions.Delegate.CPU,
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)

    def process(self, frame, timestamp: int) -> FaceResult | None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(mp_image, timestamp)
        if not result.face_landmarks:
            return None

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            blendshapes = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
        height, width = frame.shape[:2]
        landmarks = result.face_landmarks[0]
        transform = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            if matrix.shape == (4, 4) and np.isfinite(matrix).all():
                transform = matrix.reshape(-1).tolist()
        return FaceResult(
            landmarks=landmarks,
            blendshapes=blendshapes,
            tilt=head_tilt(landmarks),
            scale=face_scale(landmarks, width, height),
            nose_x=int(landmarks[168].x * width),
            nose_y=int(landmarks[168].y * height),
            head_transform=transform,
        )

    def close(self) -> None:
        self._detector.close()


def inference_worker(
    frames_in: Queue,
    qout: Queue,
    stop_event: Any,
    dropped_counter: Any,
    error_queue: Any,
    model_path: str | Path = MODEL_PATH,
) -> None:
    landmarker = None
    sequence = 0
    try:
        landmarker = FaceLandmarker(model_path)
        print("Inference worker started.", flush=True)
        while not stop_event.is_set():
            try:
                video_frame: SceneFrame = frames_in.get(timeout=0.1)
            except queue.Empty:
                continue
            started = time.monotonic_ns()
            result = landmarker.process(video_frame.data, video_frame.captured_stamp)
            inference_ms = (time.monotonic_ns() - started) / 1_000_000
            sequence += 1
            message = build_tracking_message(video_frame, result, inference_ms, sequence)
            if not put_latest(qout, message, stop_event, dropped_counter):
                break
    except Exception as exc:
        put_latest(error_queue, {"worker": "inference", "error": str(exc)}, None)
        stop_event.set()
    finally:
        if landmarker is not None:
            landmarker.close()
        qout.cancel_join_thread()
