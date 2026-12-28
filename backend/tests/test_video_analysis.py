import numpy as np
import pytest

from backend.services import image_deepfake, video_analysis


class FakeCapture:
    def __init__(self, *, width=1440, height=800, fps=10, frame_count=80, opened=True, fail_indices=()):
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_count = frame_count
        self.opened = opened
        self.fail_indices = set(fail_indices)
        self.position = 0
        self.probe_pending = True
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        values = {
            video_analysis.cv2.CAP_PROP_FRAME_WIDTH: self.width,
            video_analysis.cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            video_analysis.cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
            video_analysis.cv2.CAP_PROP_FPS: self.fps,
            video_analysis.cv2.CAP_PROP_FOURCC: int.from_bytes(b"avc1", "little"),
        }
        return values.get(prop, 0)

    def set(self, prop, value):
        if prop != video_analysis.cv2.CAP_PROP_POS_FRAMES:
            return False
        self.position = int(value)
        self.probe_pending = False
        return True

    def read(self):
        if self.probe_pending:
            self.probe_pending = False
            return True, np.full((self.height, self.width, 3), 1, dtype=np.uint8)
        if self.position in self.fail_indices:
            return False, None
        return True, np.full((self.height, self.width, 3), self.position % 200, dtype=np.uint8)

    def release(self):
        self.released = True


def install_capture(monkeypatch, capture):
    monkeypatch.setattr(video_analysis.cv2, "VideoCapture", lambda _path: capture)


def test_video_upload_validation_accepts_supported_extensions_case_insensitively():
    assert video_analysis.validate_video_bytes(b"video", "clip.MP4") == ".mp4"
    assert video_analysis.validate_video_bytes(b"video", "clip.mov") == ".mov"
    assert video_analysis.validate_video_bytes(b"video", "clip.webm") == ".webm"


def test_video_upload_rejects_invalid_formats_and_oversized_files(monkeypatch):
    with pytest.raises(video_analysis.VideoValidationError) as invalid:
        video_analysis.validate_video_bytes(b"video", "clip.avi")
    assert invalid.value.status_code == 415

    monkeypatch.setattr(video_analysis, "MAX_VIDEO_UPLOAD_BYTES", 4)
    with pytest.raises(video_analysis.VideoValidationError) as oversized:
        video_analysis.validate_video_bytes(b"12345", "clip.mp4")
    assert oversized.value.status_code == 413


def test_video_duration_and_source_resolution_limits_are_validated():
    capture = FakeCapture(frame_count=1210, fps=10)
    with pytest.raises(video_analysis.VideoValidationError, match="120 second"):
        video_analysis._metadata(capture)

    with pytest.raises(video_analysis.VideoValidationError, match="8K decode limit"):
        video_analysis._metadata(FakeCapture(width=8000, height=1000))


def test_missing_and_corrupt_video_streams_are_rejected():
    with pytest.raises(video_analysis.VideoValidationError, match="could not be opened"):
        video_analysis._metadata(FakeCapture(opened=False))
    with pytest.raises(video_analysis.VideoValidationError, match="metadata is missing"):
        video_analysis._metadata(FakeCapture(width=0, height=0, fps=0, frame_count=0))


def test_sampling_is_representative_and_never_exceeds_configured_frame_limit():
    timestamps = video_analysis._sample_timestamps(120)
    assert len(timestamps) == video_analysis.MAX_SAMPLED_FRAMES == 30
    assert timestamps[0] == pytest.approx(2)
    assert timestamps[-1] == pytest.approx(118)
    assert video_analysis._sample_timestamps(1.1) == pytest.approx([0.55])


def test_video_assessment_requires_multiple_scored_frames_and_multiple_high_frames():
    assert video_analysis._overall_prediction([0.99], 0.99) == "uncertain"
    assert video_analysis._overall_prediction([0.99, 0.40], 0.695) == "uncertain"
    assert video_analysis._overall_prediction([0.99, 0.85], 0.92) == "potentially_manipulated"
    assert video_analysis._overall_prediction([0.15, 0.25], 0.20) == "potentially_real"


def test_video_analysis_resizes_frames_and_uses_median_not_single_peak(monkeypatch):
    capture = FakeCapture()
    install_capture(monkeypatch, capture)
    scores = {10: 0.99, 30: 0.10, 50: 0.20, 70: 0.15}

    def analyze_frame(image):
        pixel = int(image[0, 0, 0])
        frame_index = min(scores, key=lambda index: abs(index % 200 - pixel))
        assert image.shape[1] <= video_analysis.MAX_PROCESSING_WIDTH
        assert image.shape[0] <= video_analysis.MAX_PROCESSING_HEIGHT
        return {"raw_model_score": scores[frame_index], "face_count": 1, "prediction": "uncertain"}

    monkeypatch.setattr(image_deepfake, "analyze_image", analyze_frame)
    result = video_analysis.analyze_video(b"fake video contents", "sample.mp4")

    assert result["duration_seconds"] == 8
    assert result["frames_sampled"] == 4
    assert result["frames_successfully_analysed"] == 4
    assert result["source_resolution"] == {"width": 1440, "height": 800}
    assert result["processing_resolution"] == {"width": 1280, "height": 711}
    assert result["codec"] == "avc1"
    assert result["overall_assessment"]["raw_model_score"] == pytest.approx(0.175)
    assert result["overall_assessment"]["prediction"] == "potentially_real"
    assert "Median" in result["aggregation_method"]
    assert capture.released is True


def test_no_face_and_decode_skips_are_reported_without_false_manipulated_assessment(monkeypatch):
    capture = FakeCapture(fail_indices={30})
    install_capture(monkeypatch, capture)

    def no_face(_image):
        return {"raw_model_score": None, "face_count": 0, "prediction": "uncertain"}

    monkeypatch.setattr(image_deepfake, "analyze_image", no_face)
    result = video_analysis.analyze_video(b"fake video contents", "sample.webm")

    assert result["frames_sampled"] == 4
    assert result["frames_successfully_analysed"] == 0
    assert result["frames_without_faces"] == 3
    assert result["frames_skipped"] == 1
    assert result["skipped_frames"][0]["timestamp_seconds"] == pytest.approx(3)
    assert result["overall_assessment"] == {
        "prediction": "uncertain",
        "raw_model_score": None,
        "score_interpretation": video_analysis.SCORE_INTERPRETATION,
    }


def test_frame_inference_failures_are_reported_separately(monkeypatch):
    capture = FakeCapture()
    install_capture(monkeypatch, capture)
    calls = {"count": 0}

    def fail_one(_image):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("private inference details")
        return {"raw_model_score": 0.1, "face_count": 1, "prediction": "potentially_real"}

    monkeypatch.setattr(image_deepfake, "analyze_image", fail_one)
    result = video_analysis.analyze_video(b"fake video contents", "sample.mov")

    assert result["frames_failed"] == 1
    assert result["failed_frames"][0]["reason"] == "Image analysis failed for this sampled frame."
    assert "private inference details" not in str(result)
    assert result["overall_assessment"]["prediction"] == "potentially_real"


def test_image_model_unavailability_is_a_video_service_error(monkeypatch):
    capture = FakeCapture()
    install_capture(monkeypatch, capture)

    def unavailable(_image):
        raise image_deepfake.ImageDeepfakeError("private checkpoint path")

    monkeypatch.setattr(image_deepfake, "analyze_image", unavailable)
    with pytest.raises(video_analysis.VideoAnalysisError, match="temporarily unavailable"):
        video_analysis.analyze_video(b"fake video contents", "sample.mp4")
