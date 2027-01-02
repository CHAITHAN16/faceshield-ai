from dataclasses import dataclass
import time
from collections.abc import Generator
from multiprocessing.queues import Queue
from typing import Any

import numpy as np

from mimic.runtime import CameraConfig, make_pipeline_description, put_latest


def get_timestamp() -> int:
    return int(round(time.monotonic() * 1000))


@dataclass
class FaceResult:
    landmarks: list
    blendshapes: dict[str, float]
    tilt: float
    scale: float
    nose_x: int
    nose_y: int
    head_transform: list[float] | None = None


@dataclass
class SceneFrame:
    captured_stamp: int
    captured_unix_ms: float = 0.0
    inference_ms: float = 0.0
    render_ms: float = 0.0
    data: np.ndarray | None = None
    width: int = 0
    height: int = 0
    fps: float = 0.0
    face: FaceResult | None = None
    face_detected: bool = False


def _raise_gstreamer_error(bus: Any, Gst: Any, config: CameraConfig) -> None:
    message = bus.pop_filtered(Gst.MessageType.ERROR)
    if message is None:
        return
    error, debug = message.parse_error()
    details = f" ({debug})" if debug else ""
    raise RuntimeError(
        f"Could not open camera {config.device} at {config.width}x{config.height}@{config.fps} FPS: "
        f"{error.message}{details}. Check the device path and supported camera modes."
    )


def _capture_gstreamer_frames(config: CameraConfig, stop_event: Any) -> Generator[SceneFrame, None, None]:
    # Keep GStreamer imports local: MediaPipe and GLib have conflicting initialization paths.
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    try:
        pipeline = Gst.parse_launch(make_pipeline_description(config))
    except Exception as exc:
        raise RuntimeError(f"Could not create the GStreamer camera pipeline: {exc}") from exc
    sink = pipeline.get_by_name("sink")
    bus = pipeline.get_bus()
    state_result = pipeline.set_state(Gst.State.PLAYING)
    if state_result == Gst.StateChangeReturn.FAILURE:
        pipeline.set_state(Gst.State.NULL)
        _raise_gstreamer_error(bus, Gst, config)
        raise RuntimeError(f"Could not start camera {config.device}; check camera permissions and supported format")

    last_timestamp = 0
    first_frame_deadline = time.monotonic() + 5.0
    received_first_frame = False
    try:
        while not stop_event.is_set():
            sample = sink.emit("try-pull-sample", 100 * Gst.MSECOND)
            if sample is None:
                _raise_gstreamer_error(bus, Gst, config)
                if not received_first_frame and time.monotonic() >= first_frame_deadline:
                    raise RuntimeError(
                        f"No frames received from camera {config.device} for the requested "
                        f"{config.width}x{config.height}@{config.fps} FPS mode. "
                        "Check camera permissions and supported formats."
                    )
                continue

            caps = sample.get_caps()
            structure = caps.get_structure(0)
            width = structure.get_int("width").value
            height = structure.get_int("height").value
            if width != config.width or height != config.height:
                raise RuntimeError(
                    f"Camera negotiated {width}x{height}; requested {config.width}x{config.height}. "
                    "Choose a supported camera mode."
                )
            buf = sample.get_buffer()
            success, map_info = buf.map(Gst.MapFlags.READ)
            if not success:
                continue
            try:
                frame = np.frombuffer(map_info.data, dtype=np.uint8).reshape((height, width, 3)).copy()
            finally:
                buf.unmap(map_info)

            timestamp = get_timestamp()
            captured_unix_ms = time.time_ns() / 1_000_000
            received_first_frame = True
            frame_fps = 1000.0 / (timestamp - last_timestamp) if last_timestamp and timestamp > last_timestamp else 0.0
            last_timestamp = timestamp
            yield SceneFrame(
                captured_stamp=timestamp,
                captured_unix_ms=captured_unix_ms,
                data=frame,
                width=width,
                height=height,
                fps=frame_fps,
            )
    finally:
        pipeline.set_state(Gst.State.NULL)


def _opencv_device(device: str) -> int | str:
    name = device.rsplit("/", 1)[-1]
    return int(name[5:]) if name.startswith("video") and name[5:].isdigit() else device


def _capture_opencv_frames(config: CameraConfig, stop_event: Any) -> Generator[SceneFrame, None, None]:
    import cv2

    capture = cv2.VideoCapture(_opencv_device(config.device), cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open camera {config.device} with OpenCV V4L2 at "
                f"{config.width}x{config.height}@{config.fps} FPS. Check that the device exists, "
                "is not busy, and is accessible to this user."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        capture.set(cv2.CAP_PROP_FPS, config.fps)
        last_timestamp = 0
        while not stop_event.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Camera {config.device} opened but returned no frames for the requested "
                    f"{config.width}x{config.height}@{config.fps} FPS mode. Check camera permissions "
                    "and supported formats."
                )
            height, width = frame.shape[:2]
            if width != config.width or height != config.height:
                raise RuntimeError(
                    f"Camera {config.device} negotiated {width}x{height}; requested "
                    f"{config.width}x{config.height}. Choose a supported camera mode."
                )
            timestamp = get_timestamp()
            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1
            frame_fps = 1000.0 / (timestamp - last_timestamp) if last_timestamp and timestamp > last_timestamp else 0.0
            last_timestamp = timestamp
            yield SceneFrame(
                captured_stamp=timestamp,
                captured_unix_ms=time.time_ns() / 1_000_000,
                data=frame,
                width=width,
                height=height,
                fps=frame_fps,
            )
    finally:
        capture.release()


def capture_frames(config: CameraConfig, stop_event: Any) -> Generator[SceneFrame, None, None]:
    if config.backend == "opencv":
        yield from _capture_opencv_frames(config, stop_event)
    elif config.backend == "gstreamer":
        yield from _capture_gstreamer_frames(config, stop_event)
    else:
        raise ValueError(f"Unsupported camera backend: {config.backend}")


def capture_worker(
    q: Queue,
    config: CameraConfig,
    stop_event: Any,
    dropped_counter: Any,
    error_queue: Any,
) -> None:
    retry_delay = 0.25
    previous_error = None
    try:
        while not stop_event.is_set():
            try:
                received_frame = False
                for frame in capture_frames(config, stop_event):
                    if not received_frame:
                        if previous_error is not None:
                            put_latest(error_queue, {"worker": "capture", "error": None}, None)
                            previous_error = None
                        received_frame = True
                        retry_delay = 0.25
                    if not put_latest(q, frame, stop_event, dropped_counter):
                        break
                if stop_event.is_set():
                    break
                raise RuntimeError(f"Camera capture ended unexpectedly for {config.device}.")
            except Exception as exc:
                message = str(exc)
                if message != previous_error:
                    put_latest(error_queue, {"worker": "capture", "error": message}, None)
                    print(f"Capture worker: {message}", flush=True)
                    previous_error = message
                if stop_event.wait(retry_delay):
                    break
                retry_delay = min(2.0, retry_delay * 2)
    finally:
        q.cancel_join_thread()
