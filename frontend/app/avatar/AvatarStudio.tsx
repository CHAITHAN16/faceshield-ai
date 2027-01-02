"use client";

import { ChangeEvent, useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import styles from "./avatar.module.css";
import { AvatarModelInfo, AvatarSceneRenderer, RenderMetrics } from "./rendering";
import type { AvatarTracking } from "./rendering";
import { faceDetectionState } from "./signals.mjs";

type RuntimeStatus = {
  state: string;
  active: boolean;
  device: string;
  capture_fps: number;
  sequence: number;
  reconnects: number;
  error: string | null;
};

type VirtualStatus = {
  state: string;
  active: boolean;
  device: string;
  width: number;
  height: number;
  fps: number;
  upload_fps: number;
  canvas_capture_fps: number;
  canvas_capture_ms: { p50: number; p95: number };
  jpeg_encode_ms: { p50: number; p95: number };
  upload_rtt_ms: { p50: number; p95: number };
  decode_ms: { p50: number; p95: number };
  write_ms: { p50: number; p95: number };
  queue_depth: number;
  pipeline_restarts: number;
  dropped_frames: number;
  last_latency_ms: number | null;
  error: string | null;
};

const EMPTY_RUNTIME: RuntimeStatus = {
  state: "stopped", active: false, device: "/dev/video0", capture_fps: 0, sequence: 0, reconnects: 0, error: null,
};
const EMPTY_VIRTUAL: VirtualStatus = {
  state: "stopped", active: false, device: "/dev/video10", width: 1280, height: 720, fps: 0, upload_fps: 0,
  canvas_capture_fps: 0, canvas_capture_ms: { p50: 0, p95: 0 }, jpeg_encode_ms: { p50: 0, p95: 0 }, upload_rtt_ms: { p50: 0, p95: 0 },
  decode_ms: { p50: 0, p95: 0 }, write_ms: { p50: 0, p95: 0 }, queue_depth: 0, pipeline_restarts: 0,
  dropped_frames: 0, last_latency_ms: null, error: null,
};

async function jsonRequest(path: string, init?: RequestInit) {
  const response = await fetch(path, init);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `FaceShield API request failed (${response.status}).`);
  return body;
}

export default function AvatarStudio() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<AvatarSceneRenderer | null>(null);
  const trackingRef = useRef<AvatarTracking | null>(null);
  const sendOutputRef = useRef(false);
  const outputPendingRef = useRef(false);
  const pendingDropsRef = useRef(0);
  const latestUploadRttRef = useRef(0);
  const [cameraDevice, setCameraDevice] = useState("/dev/video0");
  const [runtime, setRuntime] = useState(EMPTY_RUNTIME);
  const [virtual, setVirtual] = useState(EMPTY_VIRTUAL);
  const [trackingView, setTrackingView] = useState<AvatarTracking | null>(null);
  const [pendingDrops, setPendingDrops] = useState(0);
  const [model, setModel] = useState<AvatarModelInfo | null>(null);
  const [metrics, setMetrics] = useState<RenderMetrics>({
    fps: 0, render_ms: 0, inference_ms: 0, capture_fps: 0, state_age_ms: null, capture_to_render_ms: null,
  });
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [trackerConnected, setTrackerConnected] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let mounted = true;
    try {
      const renderer = new AvatarSceneRenderer(
        canvas,
        (value) => { if (mounted) setMetrics(value); },
        (value) => { if (mounted) setModel(value); },
        (value) => { if (mounted) setError(value); },
      );
      rendererRef.current = renderer;
      const resize = new ResizeObserver(() => renderer.resize());
      if (canvas.parentElement) resize.observe(canvas.parentElement);
      return () => {
        mounted = false;
        resize.disconnect();
        renderer.dispose();
        rendererRef.current = null;
      };
    } catch (cause) {
      const detail = cause instanceof Error ? `WebGL preview unavailable: ${cause.message}` : "WebGL preview unavailable.";
      window.setTimeout(() => { if (mounted) setError(detail); }, 0);
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    let timer = 0;
    let controller: AbortController | null = null;
    const poll = async () => {
      controller = new AbortController();
      try {
        const response = await fetch("/api/avatar/state", { cache: "no-store", signal: controller.signal });
        if (!response.ok) throw new Error(`Avatar API HTTP ${response.status}`);
        const result = await response.json();
        if (!mounted) return;
        const tracking = result.tracking as AvatarTracking;
        trackingRef.current = tracking;
        setTrackingView(tracking);
        rendererRef.current?.setTracking(tracking);
        setRuntime(result.runtime as RuntimeStatus);
        setTrackerConnected(true);
        if (result.runtime?.error) setMessage(result.runtime.error);
        else if (result.runtime?.active) setMessage("");
      } catch (cause) {
        if (!mounted || (cause instanceof DOMException && cause.name === "AbortError")) return;
        trackingRef.current = null;
        setTrackingView(null);
        rendererRef.current?.setTracking(null);
        setTrackerConnected(false);
        setRuntime({ ...EMPTY_RUNTIME, state: "unavailable" });
        setMessage(cause instanceof Error ? cause.message : "Avatar API is unavailable. Start the FaceShield backend.");
      } finally {
        if (mounted) timer = window.setTimeout(poll, runtime.active ? 80 : 500);
      }
    };
    void poll();
    return () => {
      mounted = false;
      window.clearTimeout(timer);
      controller?.abort();
    };
  }, [runtime.active]);

  useEffect(() => {
    let mounted = true;
    let timer = 0;
    let controller: AbortController | null = null;
    const poll = async () => {
      controller = new AbortController();
      try {
        const response = await fetch("/api/avatar/virtual-camera/status", { cache: "no-store", signal: controller.signal });
        if (response.ok && mounted) setVirtual(await response.json());
      } catch {
        if (mounted) setVirtual({ ...EMPTY_VIRTUAL, state: "unavailable" });
      } finally {
        if (mounted) timer = window.setTimeout(poll, 500);
      }
    };
    void poll();
    return () => {
      mounted = false;
      window.clearTimeout(timer);
      controller?.abort();
    };
  }, []);

  useEffect(() => {
    let raf = 0;
    let lastCapture = -Infinity;
    let captureSamples: number[] = [];
    const output = document.createElement("canvas");
    output.width = 1280;
    output.height = 720;
    const context = output.getContext("2d", { alpha: false });
    const tick = (now: number) => {
      if (sendOutputRef.current && context && canvasRef.current && now - lastCapture >= 1000 / 30) {
        lastCapture = now;
        captureSamples.push(now);
        captureSamples = captureSamples.filter((stamp) => now - stamp < 2000);
        if (outputPendingRef.current) {
          pendingDropsRef.current += 1;
          setPendingDrops(pendingDropsRef.current);
        } else {
          outputPendingRef.current = true;
          const captureStarted = performance.now();
          context.fillStyle = "#10151f";
          context.fillRect(0, 0, output.width, output.height);
          const scale = Math.min(output.width / canvasRef.current.width, output.height / canvasRef.current.height);
          const drawWidth = canvasRef.current.width * scale;
          const drawHeight = canvasRef.current.height * scale;
          context.drawImage(canvasRef.current, (output.width - drawWidth) / 2, (output.height - drawHeight) / 2, drawWidth, drawHeight);
          context.fillStyle = "rgba(9, 15, 23, 0.92)";
          context.fillRect(20, 20, 170, 44);
          context.strokeStyle = "rgba(173, 202, 241, 0.9)";
          context.strokeRect(20, 20, 170, 44);
          context.fillStyle = "#fff";
          context.font = "700 22px system-ui, sans-serif";
          context.textBaseline = "middle";
          context.fillText("AI AVATAR", 34, 42);
          const captureMs = performance.now() - captureStarted;
          const encodeStarted = performance.now();
          const captureFps = captureSamples.length > 1 ? (captureSamples.length - 1) * 1000 / (now - captureSamples[0]) : 0;
          output.toBlob(async (blob) => {
            if (!sendOutputRef.current) {
              outputPendingRef.current = false;
              return;
            }
            if (!blob) {
              pendingDropsRef.current += 1;
              setPendingDrops(pendingDropsRef.current);
              outputPendingRef.current = false;
              return;
            }
            const encodeMs = performance.now() - encodeStarted;
            const drops = pendingDropsRef.current;
            pendingDropsRef.current = 0;
            setPendingDrops(0);
            const uploadStarted = performance.now();
            try {
              const response = await fetch("/api/avatar/virtual-camera/frame", {
                method: "POST",
                headers: {
                  "Content-Type": "image/jpeg",
                  "X-Frame-Timestamp-Ms": String(Math.round(performance.timeOrigin + now)),
                  "X-Dropped-Frames": String(drops),
                  "X-Canvas-Capture-Ms": captureMs.toFixed(3),
                  "X-Jpeg-Encode-Ms": encodeMs.toFixed(3),
                  "X-Previous-Upload-Rtt-Ms": latestUploadRttRef.current.toFixed(3),
                  "X-Canvas-Capture-Fps": captureFps.toFixed(3),
                },
                body: blob,
              });
              if (!response.ok) {
                const payload = await response.json().catch(() => ({}));
                throw new Error(payload.detail || `Virtual-camera frame HTTP ${response.status}`);
              }
              latestUploadRttRef.current = performance.now() - uploadStarted;
            } catch (cause) {
              pendingDropsRef.current += 1;
              setPendingDrops(pendingDropsRef.current);
              if (cause instanceof Error) setMessage(cause.message);
            } finally {
              outputPendingRef.current = false;
            }
          }, "image/jpeg", 0.78);
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    const stopOutput = () => {
      sendOutputRef.current = false;
      void fetch("/api/avatar/virtual-camera/stop", { method: "POST", keepalive: true }).catch(() => undefined);
    };
    window.addEventListener("pagehide", stopOutput);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pagehide", stopOutput);
      stopOutput();
    };
  }, []);

  const startTracking = useCallback(async () => {
    setMessage("Starting camera and face tracking…");
    try {
      await jsonRequest("/api/avatar/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device: cameraDevice, width: 640, height: 480, fps: 30 }),
      });
    } catch (cause) {
      setMessage(cause instanceof Error ? cause.message : "Could not start tracking.");
    }
  }, [cameraDevice]);

  const stopTracking = useCallback(async () => {
    sendOutputRef.current = false;
    try {
      await jsonRequest("/api/avatar/stop", { method: "POST" });
      setMessage("Tracking stopped.");
    } catch (cause) {
      setMessage(cause instanceof Error ? cause.message : "Could not stop tracking.");
    }
  }, []);

  const loadAvatar = useCallback(async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0];
    if (!file) return;
    setMessage("Loading the local VRM file in this browser…");
    try {
      const info = await rendererRef.current?.loadAvatar(file);
      if (info) setMessage(`Loaded ${info.name}. The VRM file stays in this browser.`);
    } catch (cause) {
      setMessage(cause instanceof Error ? cause.message : "Could not load this VRM file.");
    } finally {
      event.currentTarget.value = "";
    }
  }, []);

  const startVirtualCamera = useCallback(async () => {
    setMessage("Starting the local V4L2 output…");
    try {
      const status = await jsonRequest("/api/avatar/virtual-camera/start", { method: "POST" });
      setVirtual(status);
      sendOutputRef.current = true;
      pendingDropsRef.current = 0;
      setPendingDrops(0);
      setMessage("Virtual-camera writer started; waiting for the first rendered frame.");
    } catch (cause) {
      sendOutputRef.current = false;
      setMessage(cause instanceof Error ? cause.message : "Could not start virtual camera.");
    }
  }, []);

  const stopVirtualCamera = useCallback(async () => {
    sendOutputRef.current = false;
    try {
      setVirtual(await jsonRequest("/api/avatar/virtual-camera/stop", { method: "POST" }));
      setMessage("Virtual-camera output stopped.");
    } catch (cause) {
      setMessage(cause instanceof Error ? cause.message : "Could not stop virtual camera.");
    }
  }, []);

  const metric = (value: number | null, digits = 1) => value == null ? "—" : value.toFixed(digits);
  const detectionState = faceDetectionState(trackingView, runtime);
  const detectionLabel = {
    detected: "Face detected",
    "no-face": "No face detected",
    waiting: "Waiting for tracking",
    stale: "Tracking data stale",
    stopped: "Tracking stopped",
    reconnecting: "Camera reconnecting",
    unavailable: "Tracking unavailable",
  }[detectionState];
  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <Link href="/" className={styles.brand}>FaceShield <span>AI</span></Link>
        <Link href="/" className={styles.back}>Back to FaceShield</Link>
      </header>
      <section className={styles.intro}>
        <p className={styles.eyebrow}>LOCAL AVATAR STUDIO</p>
        <h1>Drive a VRM avatar with your face.</h1>
        <p>Camera tracking, avatar rendering, and optional virtual-camera output run on this machine.</p>
      </section>
      <section className={styles.workspace} aria-label="Avatar controls and preview">
        <div className={styles.preview}>
          <canvas ref={canvasRef} aria-label="Three dimensional VRM avatar preview" />
          {!model && <div className={styles.empty}>Load a licensed VRM file to begin.</div>}
          {model && <div className={styles.disclosure}>AI AVATAR</div>}
        </div>
        <aside className={styles.controls}>
          <div className={styles.card}>
            <h2>Avatar</h2>
            <label className={styles.fileButton}>
              Choose local VRM
              <input type="file" accept=".vrm,model/gltf-binary" onChange={loadAvatar} />
            </label>
            <p className={styles.note}>Files are opened in the browser and are not sent to the API.</p>
            <div className={styles.modelInfo}>
              <strong>{model?.name ?? "No avatar loaded"}</strong>
              <span>{model ? `${model.bones.length} humanoid bones · ${model.expressions.length} expressions · gaze: ${model.gaze_method}` : "VRM 0.x and 1.0 supported"}</span>
            </div>
          </div>
          <div className={styles.card}>
            <h2>Tracking</h2>
            <label className={styles.field}>Camera device<input value={cameraDevice} onChange={(event) => setCameraDevice(event.target.value)} /></label>
            <div className={styles.statusRow}><span className={trackerConnected ? styles.dotOn : styles.dotOff} />API {trackerConnected ? "connected" : "disconnected"}<span className={styles.pill}>{runtime.state}</span></div>
            <div className={styles.statusRow} aria-live="polite"><span className={detectionState === "detected" ? styles.dotOn : styles.dotOff} />{detectionLabel}<span className={styles.pill}>{runtime.device}</span></div>
            <div className={styles.actions}>
              <button type="button" onClick={startTracking} disabled={runtime.active}>Start tracking</button>
              <button type="button" className={styles.secondary} onClick={stopTracking} disabled={!runtime.active}>Stop tracking</button>
            </div>
            <p className={styles.note}>Tracking uses FaceShield’s local MediaPipe model and does not upload webcam frames.</p>
          </div>
          <div className={styles.card}>
            <h2>Virtual camera</h2>
            <div className={styles.statusRow}><span className={virtual.state === "connected" ? styles.dotOn : styles.dotOff} />{virtual.state}<span className={styles.pill}>{virtual.device}</span></div>
            <div className={styles.actions}>
              <button type="button" onClick={startVirtualCamera} disabled={!model || virtual.active}>Start output</button>
              <button type="button" className={styles.secondary} onClick={stopVirtualCamera} disabled={!virtual.active}>Stop output</button>
            </div>
            <p className={styles.note}>GStreamer writes the rendered avatar to the configured V4L2 loopback device.</p>
          </div>
          <div className={styles.card}>
            <h2>Live diagnostics</h2>
            <dl className={styles.metrics}>
              <div><dt>Render FPS</dt><dd>{metric(metrics.fps)}</dd></div>
              <div><dt>Render call</dt><dd>{metric(metrics.render_ms)} ms</dd></div>
              <div><dt>MediaPipe</dt><dd>{metric(metrics.inference_ms)} ms</dd></div>
              <div><dt>Capture</dt><dd>{metric(metrics.capture_fps)} FPS</dd></div>
              <div><dt>State age</dt><dd>{metric(metrics.state_age_ms, 0)} ms</dd></div>
              <div><dt>Capture → render</dt><dd>{metric(metrics.capture_to_render_ms, 0)} ms</dd></div>
              <div><dt>Virtual output</dt><dd>{metric(virtual.fps)} FPS</dd></div>
              <div><dt>Canvas / upload</dt><dd>{metric(virtual.canvas_capture_fps)} / {metric(virtual.upload_fps)} FPS</dd></div>
              <div><dt>Output dropped</dt><dd>{virtual.dropped_frames + pendingDrops}</dd></div>
              <div><dt>Canvas capture p50/p95</dt><dd>{metric(virtual.canvas_capture_ms?.p50)}/{metric(virtual.canvas_capture_ms?.p95)} ms</dd></div>
              <div><dt>JPEG encode p50/p95</dt><dd>{metric(virtual.jpeg_encode_ms?.p50)}/{metric(virtual.jpeg_encode_ms?.p95)} ms</dd></div>
              <div><dt>Upload RTT p50/p95</dt><dd>{metric(virtual.upload_rtt_ms?.p50)}/{metric(virtual.upload_rtt_ms?.p95)} ms</dd></div>
              <div><dt>Decode p50/p95</dt><dd>{metric(virtual.decode_ms?.p50)}/{metric(virtual.decode_ms?.p95)} ms</dd></div>
              <div><dt>Write p50/p95</dt><dd>{metric(virtual.write_ms?.p50)}/{metric(virtual.write_ms?.p95)} ms</dd></div>
              <div><dt>Queue / restarts</dt><dd>{virtual.queue_depth}/1 · {virtual.pipeline_restarts}</dd></div>
              <div><dt>Last output latency</dt><dd>{metric(virtual.last_latency_ms)} ms</dd></div>
            </dl>
          </div>
          <div className={styles.card}>
            <h2>Tracking signals</h2>
            <dl className={styles.metrics}>
              <div><dt>Expression</dt><dd>{trackingView?.facial.expression ?? "neutral"}</dd></div>
              <div><dt>Left / right blink</dt><dd>{(trackingView?.blendshapes.eyeBlinkLeft ?? 0).toFixed(2)} / {(trackingView?.blendshapes.eyeBlinkRight ?? 0).toFixed(2)}</dd></div>
              <div><dt>Gaze H / V</dt><dd>{(trackingView?.gaze.horizontal ?? 0).toFixed(2)} / {(trackingView?.gaze.vertical ?? 0).toFixed(2)}</dd></div>
              <div><dt>Mouth</dt><dd>{trackingView?.facial.lip_sync_status ?? "Waiting"}</dd></div>
              <div><dt>Camera reconnects</dt><dd>{runtime.reconnects}</dd></div>
            </dl>
          </div>
          {(message || error || virtual.error || runtime.error) && <p className={styles.message} role="status">{error || virtual.error || runtime.error || message}</p>}
        </aside>
      </section>
      <p className={styles.limit}>Expressions and eye gaze are approximate MediaPipe blendshape mappings. Mouth movement is webcam-based and is not audio lip sync. A connected writer does not confirm that another app is consuming the camera.</p>
    </main>
  );
}
