"""Bounded CPU video analysis using the existing image Xception detector."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import numpy as np

from backend.services import image_deepfake
from backend.services.image_deepfake import ImageDeepfakeError

logger = logging.getLogger(__name__)

def _bounded_int_setting(name: str, default: int, ceiling: int) -> int:
    try:
        configured = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        configured = default
    return min(ceiling, max(1, configured))


def _bounded_float_setting(name: str, default: float, ceiling: float) -> float:
    try:
        configured = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        configured = default
    if not math.isfinite(configured) or configured <= 0:
        configured = default
    return min(ceiling, configured)


MAX_VIDEO_UPLOAD_BYTES = _bounded_int_setting("FACESHIELD_MAX_VIDEO_BYTES", 100 * 1024 * 1024, 100 * 1024 * 1024)
MAX_VIDEO_DURATION_SECONDS = _bounded_float_setting("FACESHIELD_MAX_VIDEO_DURATION_SECONDS", 120.0, 120.0)
MAX_SAMPLED_FRAMES = _bounded_int_setting("FACESHIELD_MAX_VIDEO_SAMPLED_FRAMES", 30, 30)
MAX_PROCESSING_WIDTH = _bounded_int_setting("FACESHIELD_MAX_VIDEO_PROCESSING_WIDTH", 1280, 1280)
MAX_PROCESSING_HEIGHT = _bounded_int_setting("FACESHIELD_MAX_VIDEO_PROCESSING_HEIGHT", 720, 720)
MAX_SOURCE_WIDTH = 7680
MAX_SOURCE_HEIGHT = 4320
MAX_SOURCE_PIXELS = MAX_SOURCE_WIDTH * MAX_SOURCE_HEIGHT
SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".webm"}
AGGREGATION_METHOD = (
    "Median of non-null fake-class frame scores; at least two scored frames are required, "
    "and at least two high-scoring frames are required for a manipulated assessment"
)
SCORE_INTERPRETATION = (
    "Uncalibrated Xception softmax output for manipulated/fake class 1. "
    "The video score is the median of scored sampled frames, not calibrated confidence. "
    "A directional video assessment requires at least two scored frames."
)


class VideoValidationError(ValueError):
    """Raised when uploaded bytes or video metadata are invalid or over limits."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class VideoAnalysisError(RuntimeError):
    """Raised when the video decoder or required inference model is unavailable."""


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str | None


def validate_video_bytes(contents: bytes, filename: str) -> str:
    """Validate upload size and declared container extension; return its suffix."""
    if not contents:
        raise VideoValidationError(400, "No video was uploaded")
    if len(contents) > MAX_VIDEO_UPLOAD_BYTES:
        raise VideoValidationError(413, "Video exceeds the 100 MB limit")
    suffix = Path((filename or "").replace("\\", "/")).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise VideoValidationError(415, "Only MP4, MOV and WebM video uploads are supported")
    return suffix


def _codec_name(fourcc_value: float) -> str | None:
    try:
        value = int(fourcc_value)
        if value <= 0:
            return None
        decoded = "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4)).strip("\x00 ")
        return decoded.lower() or None
    except (TypeError, ValueError, OverflowError):
        return None


def _metadata(capture) -> VideoMetadata:
    if not capture.isOpened():
        raise VideoValidationError(422, "Video container could not be opened by the installed decoder")

    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if width <= 0 or height <= 0 or frame_count <= 0 or not math.isfinite(fps) or fps <= 0:
        raise VideoValidationError(422, "Video stream metadata is missing or invalid")
    if width > MAX_SOURCE_WIDTH or height > MAX_SOURCE_HEIGHT or width * height > MAX_SOURCE_PIXELS:
        raise VideoValidationError(422, "Video source resolution exceeds the supported 8K decode limit")

    duration = frame_count / fps
    if not math.isfinite(duration) or duration <= 0:
        raise VideoValidationError(422, "Video duration could not be determined")
    if duration > MAX_VIDEO_DURATION_SECONDS:
        raise VideoValidationError(422, "Video duration exceeds the 120 second limit")
    return VideoMetadata(width, height, fps, frame_count, duration, _codec_name(capture.get(cv2.CAP_PROP_FOURCC)))


def _processing_dimensions(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, MAX_PROCESSING_WIDTH / width, MAX_PROCESSING_HEIGHT / height)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _sample_timestamps(duration_seconds: float) -> list[float]:
    count = min(MAX_SAMPLED_FRAMES, max(1, int(math.ceil(duration_seconds / 2.0))))
    interval = duration_seconds / count
    # The midpoint of each temporal bin avoids overweighting the first and last frame.
    return [(index + 0.5) * interval for index in range(count)]


def _prediction(score: float | None) -> str:
    if score is None:
        return "uncertain"
    if score <= image_deepfake.LOW_SCORE_THRESHOLD:
        return "potentially_real"
    if score >= image_deepfake.HIGH_SCORE_THRESHOLD:
        return "potentially_manipulated"
    return "uncertain"


def _overall_prediction(scores: list[float], median_score: float | None) -> str:
    if median_score is None or len(scores) < 2:
        return "uncertain"
    if median_score >= image_deepfake.HIGH_SCORE_THRESHOLD:
        high_scoring_frames = sum(score >= image_deepfake.HIGH_SCORE_THRESHOLD for score in scores)
        return "potentially_manipulated" if high_scoring_frames >= 2 else "uncertain"
    if median_score <= image_deepfake.LOW_SCORE_THRESHOLD:
        return "potentially_real"
    return "uncertain"


def analyze_video(contents: bytes, filename: str) -> dict:
    """Sample at most 30 frames, run the existing face/Xception service, and report."""
    started = perf_counter()
    suffix = validate_video_bytes(contents, filename)
    frame_results: list[dict] = []
    skipped_frames: list[dict] = []
    failed_frames: list[dict] = []

    try:
        with tempfile.TemporaryDirectory(prefix="faceshield-video-") as temp_dir:
            video_path = Path(temp_dir) / f"input{suffix}"
            video_path.write_bytes(contents)
            capture = cv2.VideoCapture(str(video_path))
            try:
                metadata = _metadata(capture)
                # An initial decode confirms that a video stream and supported codec
                # are present before any inference work begins.
                probe_ok, probe_frame = capture.read()
                if not probe_ok or not isinstance(probe_frame, np.ndarray) or probe_frame.ndim != 3:
                    raise VideoValidationError(422, "No decodable video stream was found")

                processing_width, processing_height = _processing_dimensions(metadata.width, metadata.height)
                for timestamp in _sample_timestamps(metadata.duration_seconds):
                    frame_index = min(metadata.frame_count - 1, int(timestamp * metadata.fps))
                    actual_timestamp = frame_index / metadata.fps
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                        skipped = {"timestamp_seconds": round(actual_timestamp, 3), "reason": "Decoder could not seek to the sample frame."}
                        skipped_frames.append(skipped)
                        frame_results.append({**skipped, "status": "skipped", "fake_class_score": None})
                        continue

                    ok, frame_bgr = capture.read()
                    if not ok or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
                        skipped = {"timestamp_seconds": round(actual_timestamp, 3), "reason": "Decoder could not read the sample frame."}
                        skipped_frames.append(skipped)
                        frame_results.append({**skipped, "status": "skipped", "fake_class_score": None})
                        continue

                    if frame_bgr.shape[1] != processing_width or frame_bgr.shape[0] != processing_height:
                        frame_bgr = cv2.resize(
                            frame_bgr,
                            (processing_width, processing_height),
                            interpolation=cv2.INTER_AREA,
                        )
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    try:
                        result = image_deepfake.analyze_image(frame_rgb)
                        score = result.get("raw_model_score")
                        if score is None:
                            frame_results.append({
                                "timestamp_seconds": round(actual_timestamp, 3),
                                "status": "no_face",
                                "fake_class_score": None,
                                "face_count": 0,
                                "prediction": "uncertain",
                            })
                        elif not isinstance(score, (float, int)) or not math.isfinite(float(score)) or not 0 <= score <= 1:
                            raise ValueError("Image model returned an invalid score")
                        else:
                            frame_results.append({
                                "timestamp_seconds": round(actual_timestamp, 3),
                                "status": "analysed",
                                "fake_class_score": round(float(score), 6),
                                "face_count": int(result.get("face_count", 0)),
                                "prediction": result.get("prediction", _prediction(float(score))),
                            })
                    except ImageDeepfakeError:
                        raise
                    except Exception as exc:
                        logger.warning("Video frame analysis failed at %.3f seconds", actual_timestamp, exc_info=True)
                        failed = {"timestamp_seconds": round(actual_timestamp, 3), "reason": "Image analysis failed for this sampled frame."}
                        failed_frames.append(failed)
                        frame_results.append({**failed, "status": "failed", "fake_class_score": None})
            finally:
                capture.release()
    except VideoValidationError:
        raise
    except ImageDeepfakeError as exc:
        raise VideoAnalysisError("Image manipulation model is temporarily unavailable") from exc
    except Exception as exc:
        logger.exception("Video decoding or analysis failed")
        raise VideoAnalysisError("Video could not be processed by the installed decoder") from exc

    scores = [frame["fake_class_score"] for frame in frame_results if frame["status"] == "analysed"]
    if scores:
        overall_score = float(np.median(np.asarray(scores, dtype=np.float64)))
        overall_score = round(overall_score, 6)
    else:
        overall_score = None

    return {
        "success": True,
        "filename": Path((filename or "video").replace("\\", "/")).name,
        "duration_seconds": round(metadata.duration_seconds, 3),
        "source_resolution": {"width": metadata.width, "height": metadata.height},
        "processing_resolution": {"width": processing_width, "height": processing_height},
        "codec": metadata.codec,
        "total_frames_in_video": metadata.frame_count,
        "frames_sampled": len(frame_results),
        "frames_successfully_analysed": sum(frame["status"] == "analysed" for frame in frame_results),
        "frames_without_faces": sum(frame["status"] == "no_face" for frame in frame_results),
        "frames_failed": len(failed_frames),
        "frames_skipped": len(skipped_frames),
        "frames": frame_results,
        "skipped_frames": skipped_frames,
        "failed_frames": failed_frames,
        "overall_assessment": {
            "prediction": _overall_prediction(scores, overall_score),
            "raw_model_score": overall_score,
            "score_interpretation": SCORE_INTERPRETATION,
        },
        "score_thresholds": {
            "potentially_real_max": image_deepfake.LOW_SCORE_THRESHOLD,
            "potentially_manipulated_min": image_deepfake.HIGH_SCORE_THRESHOLD,
        },
        "aggregation_method": AGGREGATION_METHOD,
        "model": {"name": image_deepfake.MODEL_NAME, "version": image_deepfake.MODEL_VERSION},
        "processing_time_seconds": round(perf_counter() - started, 4),
    }
