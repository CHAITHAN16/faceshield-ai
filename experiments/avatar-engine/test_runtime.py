import contextlib
import http.client
import io
import json
import queue
import threading
import time
import unittest
import multiprocessing as mp
import sys
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from mimic.runtime import (
    CameraConfig,
    FaceTrackingState,
    PerformanceMetrics,
    build_tracking_message,
    camera_config_from_args,
    capture_to_display_ms,
    make_pipeline_description,
    parse_camera_settings,
    put_latest,
    serialize_tracking_message,
)
from mimic.virtual_camera import VirtualCameraOutput, test_pattern_frames


class RuntimeTests(unittest.TestCase):
    def test_latest_queue_overflow_discards_oldest_and_counts_drop(self):
        target = queue.Queue(maxsize=2)
        drops = SimpleNamespace(value=0)
        target.put_nowait("old")
        target.put_nowait("middle")

        inserted = put_latest(target, "new", threading.Event(), drops)

        self.assertTrue(inserted)
        self.assertEqual([target.get_nowait(), target.get_nowait()], ["middle", "new"])
        self.assertEqual(drops.value, 1)

    def test_latest_queue_stops_without_blocking_when_worker_is_stopping(self):
        target = queue.Queue(maxsize=1)
        target.put_nowait("already queued")
        stop_event = threading.Event()
        stop_event.set()
        drops = SimpleNamespace(value=0)

        self.assertFalse(put_latest(target, "new", stop_event, drops))
        self.assertEqual(target.get_nowait(), "already queued")
        self.assertEqual(drops.value, 0)

    def test_tracking_loss_resets_overlay_and_reacquisition_restores_it(self):
        state = FaceTrackingState()
        face = SimpleNamespace(
            blendshapes={"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.2},
            tilt=12.0,
            scale=1.4,
            nose_x=123,
            nose_y=234,
        )

        state.update(face)
        self.assertTrue(state.face_detected)
        self.assertEqual((state.eye_blink_left, state.eye_blink_right), (0.8, 0.2))
        self.assertEqual((state.tilt, state.scale, state.cx, state.cy), (12.0, 1.4, 123, 234))

        state.update(None)
        self.assertFalse(state.face_detected)
        self.assertEqual((state.eye_blink_left, state.eye_blink_right), (0.0, 0.0))
        self.assertEqual((state.tilt, state.scale, state.cx, state.cy), (0.0, 1.0, 320, 240))

        state.update(face)
        self.assertTrue(state.face_detected)
        self.assertEqual((state.cx, state.cy), (123, 234))

    def test_camera_defaults_and_cli_overrides(self):
        self.assertEqual(camera_config_from_args([]), CameraConfig())
        self.assertEqual(
            camera_config_from_args(["--device", "/dev/video4", "--width", "800", "--height", "600", "--fps", "25"]),
            CameraConfig("/dev/video4", 800, 600, 25),
        )

    def test_opencv_backend_configuration_is_default_and_selectable(self):
        self.assertEqual(camera_config_from_args([]).backend, "opencv")
        self.assertEqual(camera_config_from_args(["--backend", "gstreamer"]).backend, "gstreamer")
        self.assertEqual(camera_config_from_args(["--backend", "opencv"]).backend, "opencv")

    def test_opencv_camera_unavailable_has_actionable_error(self):
        from mimic.capture import capture_frames

        fake_cv2 = SimpleNamespace(CAP_V4L2=200, VideoCapture=mock.Mock(return_value=SimpleNamespace(
            isOpened=lambda: False, release=mock.Mock()
        )))
        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
            with self.assertRaisesRegex(RuntimeError, r"Could not open camera /dev/video9.*accessible"):
                next(capture_frames(CameraConfig("/dev/video9", 800, 600, 25), threading.Event()))
        fake_cv2.VideoCapture.return_value.release.assert_called_once()

    def test_opencv_camera_settings_and_cleanup(self):
        from mimic.capture import capture_frames

        frame = __import__("numpy").zeros((480, 640, 3), dtype="uint8")
        device = SimpleNamespace(
            isOpened=lambda: True,
            set=mock.Mock(return_value=True),
            read=mock.Mock(side_effect=[(True, frame), (True, frame), (False, None)]),
            release=mock.Mock(),
        )
        fake_cv2 = SimpleNamespace(
            CAP_V4L2=200, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_FPS=5,
            VideoCapture=mock.Mock(return_value=device),
        )
        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
            with mock.patch("mimic.capture.get_timestamp", side_effect=[100, 100]):
                frames = capture_frames(CameraConfig("/dev/video0", 640, 480, 30), threading.Event())
                first, second = next(frames), next(frames)
                self.assertEqual(first.data.shape, (480, 640, 3))
                self.assertEqual((first.captured_stamp, second.captured_stamp), (100, 101))
                with self.assertRaisesRegex(RuntimeError, "returned no frames"):
                    next(frames)
        fake_cv2.VideoCapture.assert_called_once_with(0, 200)
        self.assertEqual(device.set.call_args_list, [mock.call(3, 640), mock.call(4, 480), mock.call(5, 30)])
        device.release.assert_called_once()

    def test_camera_cli_rejects_invalid_values_without_hardware(self):
        for argv in (("--device", "camera0"), ("--width", "0"), ("--height", "-1"), ("--fps", "abc")):
            with self.subTest(argv=argv), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                camera_config_from_args(list(argv))
        with self.assertRaises(ValueError):
            parse_camera_settings("/dev/video0", 640, 0, 30)

    def test_pipeline_uses_selected_device_and_does_not_force_mjpeg(self):
        pipeline = make_pipeline_description(CameraConfig("/dev/video7", 800, 600, 25))
        self.assertIn('device="/dev/video7"', pipeline)
        self.assertIn("width=800,height=600,framerate=25/1", pipeline)
        self.assertIn("decodebin", pipeline)
        self.assertNotIn("image/jpeg", pipeline)

    def test_latency_calculation_and_run_percentiles(self):
        self.assertEqual(capture_to_display_ms(1000, 1064), 64.0)
        self.assertEqual(capture_to_display_ms(1064, 1000), 0.0)
        metrics = PerformanceMetrics(window_size=2)
        metrics.add_display(1000, 1010, 5, 2, dropped=1)
        metrics.add_display(1000, 1050, 7, 3, dropped=4)
        metrics.add_display(1000, 1100, 9, 4, dropped=4)

        self.assertEqual(metrics.rolling()["latency_ms"], 75.0)
        self.assertEqual(metrics.rolling()["dropped_frames"], 4)
        summary = metrics.summary()
        self.assertEqual(summary["displayed_frames"], 3)
        self.assertEqual(summary["dropped_frames"], 4)
        self.assertEqual(summary["latency_p50_ms"], 50.0)
        self.assertEqual(summary["latency_p95_ms"], 100.0)

    def test_tracking_message_serialization_and_missing_face_data(self):
        frame = SimpleNamespace(captured_stamp=123, captured_unix_ms=456.0, width=640, height=480, fps=29.5)
        missing = build_tracking_message(frame, None, 3.25, 7)
        payload = json.loads(serialize_tracking_message(missing))
        self.assertFalse(payload["face_detected"])
        self.assertIsNone(payload["confidence"])
        self.assertIsNone(payload["head_transform"])
        self.assertEqual(payload["blendshapes"], {})
        self.assertEqual(payload["face_position"], {"x": 0.5, "y": 0.5})
        self.assertEqual((payload["sequence"], payload["capture_fps"]), (7, 29.5))

        face = SimpleNamespace(
            blendshapes={
                "jawOpen": 0.45,
                "eyeBlinkLeft": 0.73,
                "eyeLookUpRight": 0.52,
                "browDownLeft": 0.61,
                "browOuterUpRight": 0.42,
                "cheekSquintLeft": 0.53,
                "eyeWideRight": 0.8,
                "noseSneerLeft": 0.31,
                "unknown": 0.9,
            },
            head_transform=[1.0 if index % 5 == 0 else 0.0 for index in range(16)],
            nose_x=320,
            nose_y=120,
        )
        live = json.loads(serialize_tracking_message(build_tracking_message(frame, face, 5.5, 8)))
        self.assertTrue(live["face_detected"])
        self.assertEqual(live["blendshapes"], face.blendshapes)
        self.assertEqual(live["face_position"], {"x": 0.5, "y": 0.25})
        self.assertEqual(len(live["head_transform"]), 16)

    def test_virtual_camera_configuration_and_yuy2_pipeline(self):
        output = VirtualCameraOutput("/dev/video10")
        self.assertEqual((output.width, output.height, output.fps), (1280, 720, 30))
        pipeline = output._pipeline()
        self.assertIn("format=rgb", pipeline)
        self.assertIn("video/x-raw,format=YUY2,width=1280,height=720,framerate=30/1", pipeline)
        self.assertIn("device=/dev/video10", pipeline)
        self.assertIn("max-size-buffers=1", pipeline)
        self.assertIn("leaky=downstream", pipeline)

    def test_virtual_camera_status_requires_recent_completed_writes(self):
        import time

        output = VirtualCameraOutput()
        output._active = True
        output._process = SimpleNamespace(poll=lambda: None)
        self.assertEqual(output.status()["state"], "Starting")
        output._output_times.extend((time.monotonic() - 0.1, time.monotonic()))
        output._last_write_time = time.monotonic()
        self.assertEqual(output.status()["state"], "Connected")
        output._last_write_time -= 2.0
        status = output.status()
        self.assertEqual(status["state"], "Disconnected")
        self.assertEqual(status["fps"], 0.0)

    def test_virtual_camera_restart_clears_previous_write_state(self):
        import time
        from unittest.mock import patch

        output = VirtualCameraOutput()
        output._active = False
        output._last_write_time = time.monotonic()
        output._output_times.extend((time.monotonic() - 0.1, time.monotonic()))
        with (
            patch("mimic.virtual_camera.Path.exists", return_value=True),
            patch("mimic.virtual_camera.os.access", return_value=True),
            patch("mimic.virtual_camera.shutil.which", return_value="/usr/bin/gst-launch-1.0"),
            patch("mimic.virtual_camera.threading.Thread") as thread_type,
        ):
            thread_type.return_value.is_alive.return_value = True
            thread_type.return_value.start.side_effect = lambda: (
                setattr(output, "_process", SimpleNamespace(poll=lambda: None)),
                output._startup_ready.set(),
            )
            status = output.start()
            self.assertEqual(status["state"], "Starting")
            self.assertIsNone(output._last_write_time)
            self.assertEqual(status["fps"], 0.0)
        output._active = False
        output._stop.set()

    def test_virtual_camera_pipeline_restart_waits_for_a_new_write(self):
        import time

        output = VirtualCameraOutput()
        output._active = True
        output._thread = SimpleNamespace(is_alive=lambda: True)
        fake_process = SimpleNamespace(poll=lambda: None)
        output._output_times.extend((time.monotonic() - 0.1, time.monotonic()))
        output._last_write_time = time.monotonic()
        output._pipeline_started(fake_process)
        output._last_write_time = time.monotonic()
        output._output_times.extend((time.monotonic() - 0.1, time.monotonic()))
        output._pipeline_started(fake_process)
        status = output.status()
        self.assertEqual(status["pipeline_restarts"], 1)
        self.assertEqual(status["state"], "Starting")
        self.assertEqual(status["fps"], 0.0)

    def test_virtual_camera_submission_records_stage_metrics(self):
        import cv2
        import numpy as np

        output = VirtualCameraOutput(width=32, height=24)
        output._active = True
        ok, encoded = cv2.imencode(".jpg", np.full((24, 32, 3), 80, dtype=np.uint8))
        self.assertTrue(ok)
        output.submit_jpeg(
            encoded.tobytes(), 1000.0,
            canvas_capture_ms=1.25,
            jpeg_encode_ms=4.5,
            upload_rtt_ms=8.75,
            canvas_capture_fps=29.5,
        )
        status = output.status()
        self.assertEqual(status["upload_count"], 1)
        self.assertEqual(status["browser_canvas_capture_fps"], 29.5)
        self.assertEqual(status["browser_capture_ms"]["p50"], 1.25)
        self.assertEqual(status["jpeg_encode_ms"]["p50"], 4.5)
        self.assertEqual(status["upload_rtt_ms"]["p50"], 8.75)
        self.assertGreater(status["decode_ms"]["p50"], 0)

    def test_virtual_camera_rejects_invalid_timestamp_and_malformed_jpeg(self):
        import cv2
        import numpy as np

        output = VirtualCameraOutput(width=32, height=24)
        output._active = True
        ok, encoded = cv2.imencode(".jpg", np.zeros((24, 32, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            output.submit_jpeg(encoded.tobytes(), float("nan"))
        with self.assertRaisesRegex(ValueError, "valid JPEG"):
            output.submit_jpeg(b"not-a-jpeg", 1000.0)

    def test_camera_worker_retries_capture_after_a_temporary_failure(self):
        from mimic.capture import SceneFrame, capture_worker

        class StopAfterRecovery:
            stopped = False
            waits = 0

            def is_set(self):
                return self.stopped

            def wait(self, _delay):
                self.waits += 1
                return False

            def set(self):
                self.stopped = True

        class ClosableQueue(queue.Queue):
            def cancel_join_thread(self):
                return None

        stop = StopAfterRecovery()
        frames = ClosableQueue(maxsize=1)
        errors = queue.Queue(maxsize=4)
        call_count = 0
        frame = SceneFrame(1000, data=__import__("numpy").zeros((24, 32, 3), dtype="uint8"), width=32, height=24)

        def fake_capture(_config, stop_event):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("temporary camera disconnect")
            yield frame
            stop_event.set()

        with mock.patch("mimic.capture.capture_frames", side_effect=fake_capture):
            capture_worker(frames, CameraConfig(), stop, SimpleNamespace(value=0), errors)

        self.assertEqual(call_count, 2)
        self.assertIs(frames.get_nowait(), frame)
        self.assertEqual(errors.get_nowait(), {"worker": "capture", "error": "temporary camera disconnect"})
        self.assertEqual(errors.get_nowait(), {"worker": "capture", "error": None})

    def test_model_default_is_checkout_relative_and_cli_override_is_supported(self):
        from mimic.main import _parse_args

        args = _parse_args([])
        self.assertEqual(args.model, Path(__file__).resolve().parent / "models" / "face_landmarker.task")
        self.assertTrue(args.model.is_absolute())
        override = _parse_args(["--model", "custom.task"])
        self.assertEqual(override.model, Path("custom.task"))

    def test_virtual_camera_http_routes_report_lifecycle_and_validate_requests(self):
        from mimic.main import PreviewHTTPServer

        class FakeOutput:
            def __init__(self):
                self.active = False
                self.frames = []

            def start(self):
                self.active = True
                return {"state": "Starting", "active": True, "width": 1280, "height": 720, "fps": 0}

            def stop(self):
                self.active = False
                return {"state": "Disconnected", "active": False, "width": 1280, "height": 720, "fps": 0}

            def status(self):
                return {"state": "Starting" if self.active else "Disconnected", "active": self.active}

            def submit_jpeg(self, payload, timestamp, drops, **metrics):
                if not self.active:
                    raise RuntimeError("Virtual camera is stopped.")
                self.frames.append((payload, timestamp, drops, metrics))

        output = FakeOutput()
        server = PreviewHTTPServer(("127.0.0.1", 0), queue.Queue(maxsize=1), [], Path("web").resolve(), output)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        try:
            client.request("POST", "/api/virtual-camera/start")
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["state"], "Starting")

            client.request(
                "POST", "/api/virtual-camera/frame", b"jpeg-bytes",
                {"Content-Type": "image/jpeg", "X-Frame-Timestamp-Ms": "1234", "X-Dropped-Frames": "2",
                 "X-Canvas-Capture-Ms": "1.5", "X-JPEG-Encode-Ms": "4", "X-Previous-Upload-Rtt-Ms": "7",
                 "X-Canvas-Capture-Fps": "30"},
            )
            response = client.getresponse()
            self.assertEqual(response.status, 204)
            response.read()
            self.assertEqual(output.frames[0][1:], (1234.0, 2, {
                "canvas_capture_ms": 1.5, "jpeg_encode_ms": 4.0, "upload_rtt_ms": 7.0, "canvas_capture_fps": 30.0,
            }))

            client.request("POST", "/api/virtual-camera/frame", b"x", {"Content-Type": "image/png"})
            response = client.getresponse()
            self.assertEqual(response.status, 409)
            self.assertIn("image/jpeg", json.loads(response.read())["error"])

            client.request("GET", "/api/virtual-camera/status")
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertTrue(json.loads(response.read())["active"])

            client.request("POST", "/api/virtual-camera/stop")
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertFalse(json.loads(response.read())["active"])
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)

    def test_virtual_camera_rejects_missing_device_without_starting_workers(self):
        output = VirtualCameraOutput("/dev/does-not-exist-faceshield")
        with self.assertRaisesRegex(RuntimeError, "is missing"):
            output.start()
        self.assertFalse(output.status()["active"])
        self.assertIn("is missing", output.status()["error"])

    def test_virtual_camera_frame_queue_is_bounded_and_drops_old_frames(self):
        import cv2
        import numpy as np

        output = VirtualCameraOutput(width=32, height=24)
        output._active = True
        ok, encoded = cv2.imencode(".jpg", np.full((24, 32, 3), 80, dtype=np.uint8))
        self.assertTrue(ok)
        for timestamp in (1000.0, 1033.0):
            output.submit_jpeg(encoded.tobytes(), timestamp)
        self.assertEqual(output.status()["dropped_frames"], 1)
        frame, timestamp = output._frames.get_nowait()
        self.assertEqual(timestamp, 1033.0)
        self.assertEqual(frame.shape, (24, 32, 3))

    def test_virtual_camera_test_pattern_has_three_color_bars(self):
        pattern = test_pattern_frames(60, 30, 7)
        self.assertEqual(pattern.shape, (30, 60, 3))
        self.assertTupleEqual(tuple(pattern[0, 0]), (0, 0, 255))
        self.assertTupleEqual(tuple(pattern[0, 25]), (0, 255, 0))
        self.assertTupleEqual(tuple(pattern[0, 50]), (255, 0, 0))

    def test_multiprocessing_queue_overflow_keeps_latest_frames(self):
        context = mp.get_context("spawn")
        target = context.Queue(maxsize=2)
        drops = context.Value("Q", 0, lock=True)
        try:
            target.put_nowait("old")
            target.put_nowait("middle")
            self.assertTrue(put_latest(target, "new", context.Event(), drops))
            self.assertEqual(target.get(timeout=1), "middle")
            self.assertEqual(target.get(timeout=1), "new")
            self.assertEqual(drops.value, 1)
        finally:
            target.close()
            target.join_thread()


if __name__ == "__main__":
    unittest.main()
