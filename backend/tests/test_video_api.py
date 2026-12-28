import asyncio

from httpx2 import ASGITransport, AsyncClient
import pytest

from backend import main
from backend.services import video_analysis


async def post_video(contents=b"test video", filename="sample.mp4"):
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        return await client.post(
            "/api/video/analyze",
            files={"file": (filename, contents, "application/octet-stream")},
        )


async def run_inline(function, *args, **kwargs):
    return function(*args, **kwargs)


@pytest.fixture(autouse=True)
def use_inline_threadpool(monkeypatch):
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)


def test_video_api_returns_full_analysis_report(monkeypatch):
    report = {
        "success": True,
        "filename": "sample.mp4",
        "duration_seconds": 5.0,
        "frames_sampled": 3,
        "frames_successfully_analysed": 2,
        "frames_without_faces": 1,
        "frames_failed": 0,
        "frames_skipped": 0,
        "frames": [],
        "skipped_frames": [],
        "failed_frames": [],
        "overall_assessment": {"prediction": "uncertain", "raw_model_score": 0.5},
        "aggregation_method": "Median of non-null fake-class frame scores",
        "model": {"name": "Xception", "version": "test"},
        "processing_time_seconds": 1.25,
    }
    seen = {}

    def fake_analyze(contents, filename):
        seen["contents"] = contents
        seen["filename"] = filename
        return report

    monkeypatch.setattr(main, "analyze_video", fake_analyze)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post_video())

    assert response.status_code == 200
    assert response.json() == report
    assert seen == {"contents": b"test video", "filename": "sample.mp4"}


def test_video_api_rejects_unsupported_format():
    response = asyncio.run(post_video(filename="sample.avi"))
    assert response.status_code == 415
    assert "MP4, MOV and WebM" in response.json()["detail"]


def test_video_api_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(main, "MAX_VIDEO_UPLOAD_BYTES", 8)
    monkeypatch.setattr(video_analysis, "MAX_VIDEO_UPLOAD_BYTES", 8)
    response = asyncio.run(post_video(contents=b"123456789"))
    assert response.status_code == 413
    assert "100 MB" in response.json()["detail"]


def test_video_api_maps_duration_and_corrupt_media_errors(monkeypatch):
    def invalid_video(_contents, _filename):
        raise video_analysis.VideoValidationError(422, "Video duration exceeds the 120 second limit")

    monkeypatch.setattr(main, "analyze_video", invalid_video)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post_video())
    assert response.status_code == 422
    assert response.json()["detail"] == "Video duration exceeds the 120 second limit"


def test_video_api_hides_internal_model_and_decoder_errors(monkeypatch):
    def fail(_contents, _filename):
        raise video_analysis.VideoAnalysisError("private decoder path and trace")

    monkeypatch.setattr(main, "analyze_video", fail)
    monkeypatch.setattr(main, "run_in_threadpool", run_inline)
    response = asyncio.run(post_video())
    assert response.status_code == 503
    assert response.json()["detail"] == "Video analysis is temporarily unavailable. Check model readiness and decoder support."
    assert "private decoder" not in response.text


def test_video_api_sanitizes_unexpected_errors(monkeypatch):
    def fail(_contents, _filename):
        raise RuntimeError("private traceback and filesystem path")

    monkeypatch.setattr(main, "analyze_video", fail)
    response = asyncio.run(post_video())
    assert response.status_code == 500
    assert response.json()["detail"] == "Video analysis failed. Please try again."
    assert "private traceback" not in response.text
