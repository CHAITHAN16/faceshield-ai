"""Local tracking service and static browser preview for Mimic."""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
import sys
import webbrowser
from dataclasses import asdict
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

from mimic.runtime import TrackingMessage, build_camera_parser, positive_int, serialize_tracking_message
from mimic.virtual_camera import VirtualCameraOutput


def _counter_total(counters) -> int:
    total = 0
    for counter in counters:
        with counter.get_lock():
            total += counter.value
    return total


def _shutdown_processes(processes, stop_event, timeout: float = 2.0) -> None:
    stop_event.set()
    for process in processes:
        if process.pid is not None:
            process.join(timeout=timeout)
    for process in processes:
        if process.pid is None:
            continue
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(timeout=1.0)


class PreviewHTTPServer(HTTPServer):
    request_queue_size = 4

    def __init__(self, address, state_queue, drop_counters, directory: Path, virtual_camera: VirtualCameraOutput):
        self.state_queue = state_queue
        self.drop_counters = drop_counters
        self.current_state = asdict(
            TrackingMessage(1, 0, 0, 0.0, 0.0, False, None, {}, None, {"x": 0.5, "y": 0.5}, 0.0, 0.0)
        )
        self.preview_error: str | None = None
        self.worker_errors: dict[str, str] = {}
        self.shutdown_requested = False
        self.static_directory = str(directory)
        self.virtual_camera = virtual_camera
        super().__init__(address, PreviewRequestHandler)
        self.timeout = 0.1

    def latest_payload(self) -> dict:
        while True:
            try:
                message = self.state_queue.get_nowait()
            except queue.Empty:
                break
            except (OSError, EOFError, ValueError):
                break
            self.current_state = asdict(message)
        return {
            "tracking": self.current_state,
            "dropped_frames": _counter_total(self.drop_counters),
            "server_error": "; ".join(self.worker_errors.values()) or self.preview_error,
        }


class PreviewRequestHandler(SimpleHTTPRequestHandler):
    server: PreviewHTTPServer

    def __init__(self, request, client_address, server):
        super().__init__(request, client_address, server, directory=server.static_directory)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/virtual-camera/status":
            self._json_response(200, self.server.virtual_camera.status())
            return
        if path != "/api/state":
            return super().do_GET()
        body = json.dumps(self.server.latest_payload(), separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/virtual-camera/start":
            try:
                self._json_response(200, self.server.virtual_camera.start())
            except (RuntimeError, ValueError) as exc:
                self._json_response(409, {"state": "Disconnected", "error": str(exc)})
            return
        if self.path == "/api/virtual-camera/stop":
            self._json_response(200, self.server.virtual_camera.stop())
            return
        if self.path == "/api/virtual-camera/frame":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 8 * 1024 * 1024:
                    raise ValueError("Rendered frame must be between 1 byte and 8 MB.")
                if self.headers.get_content_type() != "image/jpeg":
                    raise ValueError("Expected a rendered image/jpeg frame.")
                timestamp = float(self.headers.get("X-Frame-Timestamp-Ms", "nan"))
                drops = int(self.headers.get("X-Dropped-Frames", "0"))
                capture_ms = float(self.headers.get("X-Canvas-Capture-Ms", "0"))
                encode_ms = float(self.headers.get("X-JPEG-Encode-Ms", "0"))
                upload_rtt_ms = float(self.headers.get("X-Previous-Upload-Rtt-Ms", "0"))
                canvas_capture_fps = float(self.headers.get("X-Canvas-Capture-Fps", "0"))
                self.server.virtual_camera.submit_jpeg(
                    self.rfile.read(size), timestamp, drops,
                    canvas_capture_ms=capture_ms,
                    jpeg_encode_ms=encode_ms,
                    upload_rtt_ms=upload_rtt_ms,
                    canvas_capture_fps=canvas_capture_fps,
                )
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            except (ValueError, RuntimeError) as exc:
                self._json_response(409, {"error": str(exc)})
            return
        if self.path != "/api/shutdown":
            self.send_error(404)
            return
        self.server.shutdown_requested = True
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _json_response(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _parse_args(argv: list[str] | None = None):
    parser = build_camera_parser()
    parser.add_argument("--web-port", type=positive_int, default=8765, help="local preview port (default: 8765)")
    parser.add_argument("--virtual-device", default="/dev/video10", help="V4L2 loopback output device (default: /dev/video10)")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task",
        help="local MediaPipe task model; never downloaded automatically",
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        from mimic.capture import CameraConfig, capture_worker
        from mimic.inference import inference_worker
    except ImportError as exc:
        print(f"Mimic runtime dependency is missing: {exc}. Install it in this prototype only.", file=sys.stderr)
        return 2

    config = CameraConfig(args.device, args.width, args.height, args.fps, args.backend)
    context = mp.get_context("spawn")
    frames_queue = context.Queue(maxsize=1)
    tracking_queue = context.Queue(maxsize=1)
    error_queue = context.Queue(maxsize=1)
    stop_event = context.Event()
    drop_counters = [context.Value("Q", 0, lock=True) for _ in range(2)]
    processes = [
        context.Process(
            target=capture_worker,
            args=(frames_queue, config, stop_event, drop_counters[0], error_queue),
            name="mimic-capture",
        ),
        context.Process(
            target=inference_worker,
            args=(frames_queue, tracking_queue, stop_event, drop_counters[1], error_queue, args.model),
            name="mimic-inference",
        ),
    ]
    server = None
    virtual_camera = VirtualCameraOutput(args.virtual_device)
    error: str | None = None
    try:
        for process in processes:
            process.start()
        web_root = Path(__file__).resolve().parents[1] / "web"
        if not (web_root / "index.html").is_file():
            raise FileNotFoundError(f"Browser preview files are missing from {web_root}")
        server = PreviewHTTPServer(("127.0.0.1", args.web_port), tracking_queue, drop_counters, web_root, virtual_camera)
        url = f"http://127.0.0.1:{args.web_port}/"
        print(f"Mimic browser preview: {url}", flush=True)
        print("Tracking data stays local; press Ctrl+C or use Stop in the preview to exit.", flush=True)
        webbrowser.open(url)
        while not server.shutdown_requested:
            try:
                worker_error = error_queue.get_nowait()
            except queue.Empty:
                worker_error = None
            if worker_error is not None:
                if isinstance(worker_error, dict) and "worker" in worker_error:
                    worker_name = str(worker_error["worker"])
                    message = worker_error.get("error")
                    if message:
                        server.worker_errors[worker_name] = str(message)
                        print(f"{worker_name} worker: {message}", file=sys.stderr, flush=True)
                    else:
                        server.worker_errors.pop(worker_name, None)
                else:
                    server.preview_error = str(worker_error)
                    print(server.preview_error, file=sys.stderr, flush=True)
            for process in processes:
                if process.exitcode not in (None, 0) and server.preview_error is None:
                    server.preview_error = f"{process.name} stopped unexpectedly (exit {process.exitcode})"
            server.handle_request()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        error = str(exc)
    finally:
        if server is not None:
            server.server_close()
        virtual_camera.stop()
        _shutdown_processes(processes, stop_event)
        for runtime_queue in (frames_queue, tracking_queue, error_queue):
            runtime_queue.close()
            runtime_queue.cancel_join_thread()
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
