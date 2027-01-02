import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { createRenderer, updatePreviewErrors, watchContext } from "./webgl.js";
import { formatPerformance, RollingPerformance } from "./performance.js";
import { headPoseAngles, mapHeadRotation } from "./head-rotation.js";

import {
  mapExpressions,
  analyzeFacialSignals,
  mapEyeGaze,
  eyeGazeExpressions,
  gazeControlMethod,
  neutralTrackingState,
  normalizeTrackingEnvelope,
  smoothEyeGaze,
  smoothToward,
  stateAfterConnectionLoss,
  updateBlinkState,
  validateVrmFileHeader,
  vrmLookAtAngles,
} from "./tracking-state.js";

const canvas = document.querySelector("#avatar-canvas");
const stage = document.querySelector("#stage");
const scene = new THREE.Scene();
scene.background = new THREE.Color("#10151f");
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 40);
camera.position.set(0, 1.15, 3.8);
camera.lookAt(0, 1.0, 0);
const activeErrors = { render: "", tracker: "", avatar: "" };

let renderer = null;
let renderingAvailable = false;
try {
  renderer = createRenderer(THREE, canvas);
  renderer.setClearColor("#10151f", 1);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  const gl = renderer.getContext();
  console.info("Mimic WebGL initialized", {
    version: gl.getParameter(gl.VERSION),
    renderer: gl.getParameter(gl.RENDERER),
    contextAttributes: gl.getContextAttributes(),
  });
  renderingAvailable = true;
} catch (error) {
  const banner = document.querySelector("#preview-error");
  activeErrors.render = error instanceof Error ? error.message : String(error);
  banner.textContent = activeErrors.render;
  banner.hidden = false;
  canvas.setAttribute("aria-label", "WebGL preview unavailable");
}

scene.add(new THREE.HemisphereLight(0xdceaff, 0x293247, 2.0));
const keyLight = new THREE.DirectionalLight(0xffe5c5, 2.2);
keyLight.position.set(-2.5, 4, 3);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x85aaff, 0.8);
fillLight.position.set(2, 2, -2);
scene.add(fillLight);

const avatarRoot = new THREE.Group();
scene.add(avatarRoot);
const diagnosticCube = new THREE.Mesh(
  new THREE.BoxGeometry(0.8, 0.8, 0.8),
  new THREE.MeshStandardMaterial({ color: 0x75b9ff, metalness: 0.15, roughness: 0.28 }),
);
diagnosticCube.position.y = 1;
scene.add(diagnosticCube);
const initialState = neutralTrackingState(false);
let currentState = initialState;
let avatar = null;
let vrmUtils = null;
let headBone = null;
let headBaseQuaternion = new THREE.Quaternion();
let neutralFaceQuaternion = null;
let availableExpressions = [];
let expressionWeights = new Map();
let blinkClosed = { left: false, right: false };
let appliedBlink = { left: 0, right: 0 };
let appliedHeadAngles = { pitch: 0, yaw: 0, roll: 0 };
let rawEyeGaze = mapEyeGaze();
let appliedEyeGaze = smoothEyeGaze();
let activeGazeMethod = "Unavailable";
let lastRenderTime = performance.now();
let lastMetricsUpdate = lastRenderTime;
let renderedFrames = 0;
const performanceSamples = new RollingPerformance(300);
let lastReceivedSequence = -1;
let lastRenderedSequence = -1;
let resolutionScale = 1;
let resolutionChangeTime = lastRenderTime;
let pollDelay = 30;
let stopPolling = false;
let virtualCameraActive = false;
let virtualCameraFramePending = false;
let virtualCameraFrameAbortController = null;
let virtualCameraSession = 0;
let lastVirtualCameraCapture = -Infinity;
let virtualCameraPendingDrops = 0;
let virtualCameraStatusPending = false;
let previousVirtualCameraUploadRttMs = 0;
const virtualCameraCaptureTimes = [];
const virtualCameraWidth = 1280;
const virtualCameraHeight = 720;
const virtualCameraFps = 30;
const outputCanvas = document.createElement("canvas");
outputCanvas.width = virtualCameraWidth;
outputCanvas.height = virtualCameraHeight;
const outputContext = outputCanvas.getContext("2d", { alpha: false });

const ui = {
  connection: document.querySelector("#connection-status"),
  tracking: document.querySelector("#tracking-status"),
  face: document.querySelector("#face-status"),
  avatarStatus: document.querySelector("#avatar-status"),
  avatarName: document.querySelector("#avatar-name"),
  expressionList: document.querySelector("#expression-list"),
  debugRawBlinkLeft: document.querySelector("#debug-raw-blink-left"),
  debugRawBlinkRight: document.querySelector("#debug-raw-blink-right"),
  debugAppliedBlinkLeft: document.querySelector("#debug-applied-blink-left"),
  debugAppliedBlinkRight: document.querySelector("#debug-applied-blink-right"),
  debugHead: document.querySelector("#debug-head-angles"),
  debugAppliedHead: document.querySelector("#debug-applied-head"),
  debugRawGaze: document.querySelector("#debug-raw-eye-gaze"),
  debugAppliedGaze: document.querySelector("#debug-applied-eye-gaze"),
  debugLeftGaze: document.querySelector("#debug-left-eye-gaze"),
  debugRightGaze: document.querySelector("#debug-right-eye-gaze"),
  debugGazeMethod: document.querySelector("#debug-gaze-method"),
  debugExpression: document.querySelector("#debug-expression"),
  debugSmile: document.querySelector("#debug-smile-score"),
  debugJawOpen: document.querySelector("#debug-jaw-open-score"),
  debugMouthOpen: document.querySelector("#debug-mouth-open-score"),
  debugAppliedExpressions: document.querySelector("#debug-applied-expressions"),
  debugLipSync: document.querySelector("#debug-lipsync-status"),
  debugConfidence: document.querySelector("#debug-tracking-confidence"),
  emptyAvatar: document.querySelector("#empty-avatar"),
  error: document.querySelector("#preview-error"),
  fps: document.querySelector("#metric-fps"),
  inference: document.querySelector("#metric-inference"),
  render: document.querySelector("#metric-render"),
  latency: document.querySelector("#metric-latency"),
  age: document.querySelector("#metric-age"),
  capture: document.querySelector("#metric-capture"),
  dropped: document.querySelector("#metric-dropped"),
  virtualStatus: document.querySelector("#virtual-camera-status"),
  virtualFps: document.querySelector("#virtual-camera-fps"),
  virtualResolution: document.querySelector("#virtual-camera-resolution"),
  virtualDropped: document.querySelector("#virtual-camera-dropped"),
  virtualDiagnostics: document.querySelector("#virtual-camera-diagnostics"),
  virtualError: document.querySelector("#virtual-camera-error"),
  virtualStart: document.querySelector("#virtual-camera-start"),
  virtualStop: document.querySelector("#virtual-camera-stop"),
};

function setVirtualCameraStatus(status) {
  if (status.active === false && virtualCameraActive) stopVirtualCameraCapture();
  const connected = status.state === "Connected";
  ui.virtualStatus.textContent = status.state || "Disconnected";
  ui.virtualStatus.classList.toggle("connected", connected);
  ui.virtualStatus.classList.toggle("error", Boolean(status.error));
  ui.virtualFps.textContent = `${Number(status.fps || 0).toFixed(1)} FPS`;
  ui.virtualResolution.textContent = `${status.width || virtualCameraWidth} × ${status.height || virtualCameraHeight}`;
  ui.virtualDropped.textContent = String(Number(status.dropped_frames || 0) + virtualCameraPendingDrops);
  const metric = (value) => `${Number(value?.p50 || 0).toFixed(1)}/${Number(value?.p95 || 0).toFixed(1)}`;
  ui.virtualDiagnostics.textContent = `Canvas capture ${Number(status.browser_canvas_capture_fps || 0).toFixed(1)} FPS · upload ${Number(status.browser_upload_fps || 0).toFixed(1)} FPS · capture ms p50/p95 ${metric(status.browser_capture_ms)} · JPEG encode ms ${metric(status.jpeg_encode_ms)} · JPEG bytes ${metric(status.jpeg_bytes)} · HTTP RTT ms ${metric(status.upload_rtt_ms)} · decode ms ${metric(status.decode_ms)} · GStreamer write ms ${metric(status.gstreamer_write_ms)} · queue ${status.queue_depth ?? 0}/1 · restarts ${status.pipeline_restarts ?? 0}`;
  ui.virtualError.textContent = status.error || "";
  ui.virtualError.hidden = !status.error;
  ui.virtualStart.disabled = Boolean(status.active);
  ui.virtualStop.disabled = !status.active;
}

function stopVirtualCameraCapture() {
  virtualCameraSession += 1;
  virtualCameraActive = false;
  virtualCameraFramePending = false;
  virtualCameraFrameAbortController?.abort();
  virtualCameraFrameAbortController = null;
}

async function pollVirtualCameraStatus() {
  if (virtualCameraStatusPending) return;
  virtualCameraStatusPending = true;
  try {
    const response = await fetch("/api/virtual-camera/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`Virtual camera HTTP ${response.status}`);
    setVirtualCameraStatus(await response.json());
  } catch (error) {
    setVirtualCameraStatus({ state: "Disconnected", error: error instanceof Error ? error.message : String(error) });
  } finally {
    virtualCameraStatusPending = false;
    setTimeout(pollVirtualCameraStatus, 500);
  }
}

function captureVirtualCameraFrame(now) {
  if (!virtualCameraActive || !outputContext) return;
  const period = 1000 / virtualCameraFps;
  if (now - lastVirtualCameraCapture < period) return;
  lastVirtualCameraCapture = now;
  virtualCameraCaptureTimes.push(now);
  while (virtualCameraCaptureTimes.length && now - virtualCameraCaptureTimes[0] > 2000) virtualCameraCaptureTimes.shift();
  const canvasCaptureFps = virtualCameraCaptureTimes.length > 1
    ? (virtualCameraCaptureTimes.length - 1) * 1000 / (now - virtualCameraCaptureTimes[0])
    : 0;
  if (virtualCameraFramePending) {
    virtualCameraPendingDrops += 1;
    return;
  }
  virtualCameraFramePending = true;
  const session = virtualCameraSession;
  const captureStarted = performance.now();
  outputContext.fillStyle = "#10151f";
  outputContext.fillRect(0, 0, virtualCameraWidth, virtualCameraHeight);
  const scale = Math.min(virtualCameraWidth / canvas.width, virtualCameraHeight / canvas.height);
  const drawWidth = canvas.width * scale;
  const drawHeight = canvas.height * scale;
  outputContext.drawImage(canvas, (virtualCameraWidth - drawWidth) / 2, (virtualCameraHeight - drawHeight) / 2, drawWidth, drawHeight);
  outputContext.fillStyle = "rgba(9, 15, 23, 0.92)";
  outputContext.fillRect(22, 22, 174, 46);
  outputContext.strokeStyle = "rgba(173, 202, 241, 0.9)";
  outputContext.lineWidth = 2;
  outputContext.strokeRect(22, 22, 174, 46);
  outputContext.fillStyle = "#ffffff";
  outputContext.font = "750 22px system-ui, sans-serif";
  outputContext.textBaseline = "middle";
  outputContext.fillText("AI AVATAR", 38, 45);

  const captureMs = performance.now() - captureStarted;
  const encodeStarted = performance.now();
  outputCanvas.toBlob(async (blob) => {
    if (session !== virtualCameraSession || !virtualCameraActive) return;
    if (!blob) {
      virtualCameraPendingDrops += 1;
      virtualCameraFramePending = false;
      return;
    }
    const dropped = virtualCameraPendingDrops;
    virtualCameraPendingDrops = 0;
    const encodeMs = performance.now() - encodeStarted;
    try {
      const requestStarted = performance.now();
      const controller = new AbortController();
      virtualCameraFrameAbortController = controller;
      const response = await fetch("/api/virtual-camera/frame", {
        method: "POST",
        signal: controller.signal,
        headers: {
          "Content-Type": "image/jpeg",
          "X-Frame-Timestamp-Ms": String(Math.round(performance.timeOrigin + now)),
          "X-Dropped-Frames": String(dropped),
          "X-Canvas-Capture-Ms": captureMs.toFixed(3),
          "X-JPEG-Encode-Ms": encodeMs.toFixed(3),
          "X-Previous-Upload-Rtt-Ms": previousVirtualCameraUploadRttMs.toFixed(3),
          "X-Canvas-Capture-Fps": canvasCaptureFps.toFixed(3),
        },
        body: blob,
      });
      if (!response.ok) {
        const message = await response.json().catch(() => ({}));
        throw new Error(message.error || `Virtual camera frame HTTP ${response.status}`);
      }
      previousVirtualCameraUploadRttMs = performance.now() - requestStarted;
      ui.virtualError.textContent = "";
      ui.virtualError.hidden = true;
    } catch (error) {
      if (session === virtualCameraSession) {
        virtualCameraPendingDrops += 1;
        ui.virtualError.textContent = error instanceof Error ? error.message : String(error);
        ui.virtualError.hidden = false;
      }
    } finally {
      if (session === virtualCameraSession) {
        virtualCameraFramePending = false;
        virtualCameraFrameAbortController = null;
      }
    }
  }, "image/jpeg", 0.76);
}

function setError(message, source = "render") {
  const state = updatePreviewErrors(activeErrors, source, message);
  Object.assign(activeErrors, state.errors);
  ui.error.textContent = state.message;
  ui.error.hidden = !state.message;
}

function setConnection(connected, message = "") {
  ui.connection.textContent = message || (connected ? "Local tracker connected" : "Tracker disconnected · reconnecting");
  ui.connection.classList.toggle("connected", connected);
  ui.connection.classList.toggle("disconnected", !connected);
  ui.connection.classList.toggle("error", Boolean(message));
}

function resizeRenderer() {
  if (!renderer || !renderingAvailable) return;
  const width = Math.max(1, stage.clientWidth);
  const height = Math.max(1, stage.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25) * resolutionScale);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

const resizeObserver = new ResizeObserver(resizeRenderer);
resizeObserver.observe(stage);
resizeRenderer();

function disposeAvatar(model) {
  if (!model) return;
  avatarRoot.remove(model.scene);
  vrmUtils?.deepDispose(model.scene);
}

async function loadAvatar(file) {
  setError("", "avatar");
  ui.avatarStatus.textContent = "Validating file…";
  const bytes = await file.arrayBuffer();
  validateVrmFileHeader(file.name, bytes);
  ui.avatarStatus.textContent = "Loading VRM plugin…";
  const { VRMLoaderPlugin, VRMUtils } = await import("@pixiv/three-vrm");
  vrmUtils = VRMUtils;
  ui.avatarStatus.textContent = "Loading VRM…";
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  const gltf = await new Promise((resolve, reject) => loader.parse(bytes, "", resolve, reject));
  const loadedAvatar = gltf.userData.vrm;
  if (!loadedAvatar?.scene || !loadedAvatar.expressionManager) {
    if (loadedAvatar?.scene) VRMUtils.deepDispose(loadedAvatar.scene);
    throw new Error("This file did not contain a usable VRM avatar.");
  }

  disposeAvatar(avatar);
  scene.remove(diagnosticCube);
  diagnosticCube.geometry.dispose();
  diagnosticCube.material.dispose();
  avatar = loadedAvatar;
  VRMUtils.rotateVRM0(avatar);
  const bounds = new THREE.Box3().setFromObject(avatar.scene);
  const size = bounds.getSize(new THREE.Vector3());
  const center = bounds.getCenter(new THREE.Vector3());
  const modelScale = size.y > 0 ? Math.min(2.2 / size.y, 4) : 1;
  avatar.scene.scale.setScalar(modelScale);
  avatar.scene.position.set(-center.x * modelScale, -bounds.min.y * modelScale, -center.z * modelScale);
  avatarRoot.add(avatar.scene);
  const humanoidBones = Object.keys(avatar.humanoid?.normalizedHumanBones ?? {});
  headBone = avatar.humanoid?.getNormalizedBoneNode("head") ?? null;
  headBaseQuaternion = headBone?.quaternion.clone() ?? new THREE.Quaternion();
  neutralFaceQuaternion = null;
  blinkClosed = { left: false, right: false };
  appliedBlink = { left: 0, right: 0 };
  appliedHeadAngles = { pitch: 0, yaw: 0, roll: 0 };
  appliedEyeGaze = smoothEyeGaze();
  availableExpressions = avatar.expressionManager.expressions.map((expression) => expression.expressionName);
  expressionWeights = new Map(availableExpressions.map((name) => [name, 0]));
  activeGazeMethod = gazeControlMethod(Boolean(avatar.lookAt), Boolean(headBone), availableExpressions);
  ui.emptyAvatar.hidden = true;
  ui.avatarStatus.textContent = "Ready";
  ui.avatarName.textContent = file.name;
  const bonesLabel = humanoidBones.length ? humanoidBones.join(" · ") : "No normalized humanoid bones";
  const expressionsLabel = availableExpressions.length ? availableExpressions.join(" · ") : "No facial expressions";
  ui.expressionList.textContent = `Bones: ${bonesLabel}\nExpressions: ${expressionsLabel}`;
  if (!headBone) setError("Avatar loaded, but its humanoid rig has no normalized head bone. Expressions can still animate if present.", "avatar");
}

document.querySelector("#avatar-file").addEventListener("change", async (event) => {
  const file = event.currentTarget.files?.[0];
  if (!file) return;
  try {
    await loadAvatar(file);
  } catch (error) {
    ui.avatarStatus.textContent = "Load failed";
    setError(`Avatar load failed: ${error instanceof Error ? error.message : String(error)}`, "avatar");
  } finally {
    event.currentTarget.value = "";
  }
});

function updateAvatar(deltaSeconds) {
  const face = currentState.faceDetected ? currentState : neutralTrackingState(currentState.connected);
  const facial = analyzeFacialSignals(face.blendshapes);
  const blink = updateBlinkState(face.blendshapes, blinkClosed);
  blinkClosed = blink.closed;
  appliedBlink = { left: 0, right: 0 };
  rawEyeGaze = mapEyeGaze(face.blendshapes);
  appliedEyeGaze = smoothEyeGaze(appliedEyeGaze, rawEyeGaze, deltaSeconds);
  ui.debugExpression.textContent = face.faceDetected ? facial.expression : "neutral (tracking lost)";
  ui.debugSmile.textContent = facial.mouth.smile.toFixed(3);
  ui.debugJawOpen.textContent = facial.mouth.jawOpen.toFixed(3);
  ui.debugMouthOpen.textContent = facial.mouth.mouthOpen.toFixed(3);
  ui.debugLipSync.textContent = face.faceDetected ? facial.lipSyncStatus : "Neutral reset · tracking lost";
  ui.debugConfidence.textContent = face.confidence == null ? "Unavailable from MediaPipe Tasks" : Number(face.confidence).toFixed(3);
  if (!avatar) {
    ui.debugRawBlinkLeft.textContent = Number(blink.raw.left).toFixed(3);
    ui.debugRawBlinkRight.textContent = Number(blink.raw.right).toFixed(3);
    ui.debugAppliedBlinkLeft.textContent = "0.000";
    ui.debugAppliedBlinkRight.textContent = "0.000";
    ui.debugAppliedExpressions.textContent = "No VRM loaded";
    updateGazeDebug();
    return;
  }
  const targetPosition = new THREE.Vector3((face.facePosition.x - 0.5) * 0.72, (0.5 - face.facePosition.y) * 0.48, 0);
  avatarRoot.position.x = smoothToward(avatarRoot.position.x, targetPosition.x, deltaSeconds);
  avatarRoot.position.y = smoothToward(avatarRoot.position.y, targetPosition.y, deltaSeconds);

  if (headBone) {
    let targetQuaternion = headBaseQuaternion.clone();
    if (face.faceDetected && face.headTransform) {
      const matrix = new THREE.Matrix4().set(...face.headTransform);
      const position = new THREE.Vector3();
      const rotation = new THREE.Quaternion();
      const scale = new THREE.Vector3();
      matrix.decompose(position, rotation, scale);
      if (!neutralFaceQuaternion) neutralFaceQuaternion = rotation.clone();
      const angles = headPoseAngles(rotation, neutralFaceQuaternion);
      appliedHeadAngles = angles;
      targetQuaternion = mapHeadRotation(rotation, neutralFaceQuaternion, headBaseQuaternion);
    } else {
      appliedHeadAngles = { pitch: 0, yaw: 0, roll: 0 };
      neutralFaceQuaternion = null;
    }
    headBone.quaternion.slerp(targetQuaternion, 1 - Math.exp(-12 * deltaSeconds));
  }

  activeGazeMethod = gazeControlMethod(Boolean(avatar.lookAt), Boolean(headBone), availableExpressions);
  if (activeGazeMethod === "VRM LookAt") {
    const angles = vrmLookAtAngles(appliedEyeGaze, avatar.lookAt.applier);
    avatar.lookAt.autoUpdate = false;
    avatar.lookAt.yaw = angles.yaw;
    avatar.lookAt.pitch = angles.pitch;
  }

  const targets = mapExpressions(face.blendshapes, availableExpressions, blink.applied, {
    includeEyeGaze: activeGazeMethod !== "VRM LookAt",
    gaze: { ...appliedEyeGaze, expressions: eyeGazeExpressions(appliedEyeGaze) },
    facial,
  });
  for (const name of availableExpressions) {
    const current = expressionWeights.get(name) ?? 0;
    const target = targets[name] ?? 0;
    const isBlink = /^(blink|blinkleft|blinkright|blink_left|blink_right|blink_l|blink_r|blinkl|blinkr|eyeBlinkLeft|eyeBlinkRight|Blink_L|Blink_R)$/i.test(name);
    const next = smoothToward(current, target, deltaSeconds, isBlink ? 30 : 16);
    expressionWeights.set(name, next);
    avatar.expressionManager.setValue(name, next);
  }
  const leftBlinkName = availableExpressions.find((name) => ["blinkLeft", "blink_left", "blinkL", "blink_l", "Blink_L", "eyeBlinkLeft"].includes(name));
  const rightBlinkName = availableExpressions.find((name) => ["blinkRight", "blink_right", "blinkR", "blink_r", "Blink_R", "eyeBlinkRight"].includes(name));
  const genericBlinkName = availableExpressions.find((name) => ["blink", "Blink", "eyeBlink"].includes(name));
  const genericBlinkValue = genericBlinkName ? expressionWeights.get(genericBlinkName) ?? 0 : 0;
  appliedBlink = {
    left: leftBlinkName ? expressionWeights.get(leftBlinkName) ?? 0 : genericBlinkValue,
    right: rightBlinkName ? expressionWeights.get(rightBlinkName) ?? 0 : genericBlinkValue,
  };
  const appliedFacialValues = [...expressionWeights.entries()]
    .filter(([name, value]) => value >= 0.025 && !/blink|eyeLook|lookLeft|lookRight|lookUp|lookDown/i.test(name))
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([name, value]) => `${name} ${value.toFixed(2)}`);
  ui.debugAppliedExpressions.textContent = appliedFacialValues.length ? appliedFacialValues.join(" · ") : "neutral";
  avatar.update(deltaSeconds);
  const applied = headBone ? new THREE.Euler().setFromQuaternion(headBone.quaternion.clone().multiply(headBaseQuaternion.clone().invert()), "YXZ") : new THREE.Euler();
  ui.debugRawBlinkLeft.textContent = Number(blink.raw.left).toFixed(3);
  ui.debugRawBlinkRight.textContent = Number(blink.raw.right).toFixed(3);
  ui.debugAppliedBlinkLeft.textContent = Number(appliedBlink.left).toFixed(3);
  ui.debugAppliedBlinkRight.textContent = Number(appliedBlink.right).toFixed(3);
  ui.debugHead.textContent = `P ${THREE.MathUtils.radToDeg(appliedHeadAngles.pitch).toFixed(1)}° · Y ${THREE.MathUtils.radToDeg(appliedHeadAngles.yaw).toFixed(1)}° · R ${THREE.MathUtils.radToDeg(appliedHeadAngles.roll).toFixed(1)}°`;
  ui.debugAppliedHead.textContent = `P ${THREE.MathUtils.radToDeg(applied.x).toFixed(1)}° · Y ${THREE.MathUtils.radToDeg(applied.y).toFixed(1)}° · R ${THREE.MathUtils.radToDeg(applied.z).toFixed(1)}°`;
  updateGazeDebug();
}

function updateGazeDebug() {
  const formatAxes = (gaze) => `H ${gaze.horizontal.toFixed(3)} · V ${gaze.vertical.toFixed(3)}`;
  const formatEye = (raw, applied) => (
    `H ${raw.horizontal.toFixed(3)} → ${applied.horizontal.toFixed(3)} · `
    + `V ${raw.vertical.toFixed(3)} → ${applied.vertical.toFixed(3)}`
  );
  ui.debugRawGaze.textContent = formatAxes(rawEyeGaze);
  ui.debugAppliedGaze.textContent = formatAxes(appliedEyeGaze);
  ui.debugLeftGaze.textContent = formatEye(rawEyeGaze.left, appliedEyeGaze.left);
  ui.debugRightGaze.textContent = formatEye(rawEyeGaze.right, appliedEyeGaze.right);
  ui.debugGazeMethod.textContent = activeGazeMethod;
}

function updateMetrics(now, renderMs) {
  renderedFrames += 1;
  performanceSamples.add("render-ms", renderMs);
  if (now - lastMetricsUpdate < 250) return;
  const elapsed = Math.max(0.001, (now - lastMetricsUpdate) / 1000);
  performanceSamples.add("render-fps", renderedFrames / elapsed);
  ui.fps.textContent = formatPerformance(performanceSamples.summary("render-fps"));
  ui.render.textContent = formatPerformance(performanceSamples.summary("render-ms"));
  ui.inference.textContent = formatPerformance(performanceSamples.summary("inference-ms"));
  ui.capture.textContent = formatPerformance(performanceSamples.summary("camera-fps"));
  ui.age.textContent = formatPerformance(performanceSamples.summary("state-age-ms"), 0);
  ui.latency.textContent = formatPerformance(performanceSamples.summary("capture-render-ms"), 0);
  ui.dropped.textContent = String(window.latestDroppedFrames ?? 0);

  const averageRender = performanceSamples.summary("render-ms")?.mean ?? 0;
  if (now - resolutionChangeTime > 1800) {
    let nextScale = resolutionScale;
    if (averageRender > 24 && resolutionScale > 0.55) nextScale = Math.max(0.55, resolutionScale - 0.15);
    else if (averageRender < 13 && resolutionScale < 1 && now - resolutionChangeTime > 5000) nextScale = Math.min(1, resolutionScale + 0.15);
    if (nextScale !== resolutionScale) {
      resolutionScale = nextScale;
      resolutionChangeTime = now;
      resizeRenderer();
    }
  }
  renderedFrames = 0;
  lastMetricsUpdate = now;
}

function animate(now) {
  requestAnimationFrame(animate);
  if (!renderer || !renderingAvailable) return;
  const deltaSeconds = Math.min(0.1, Math.max(0, (now - lastRenderTime) / 1000));
  lastRenderTime = now;
  const renderStarted = performance.now();
  try {
    updateAvatar(deltaSeconds);
    if (!avatar) {
      diagnosticCube.rotation.x += deltaSeconds * 0.55;
      diagnosticCube.rotation.y += deltaSeconds * 0.8;
    }
    renderer.clear();
    renderer.render(scene, camera);
    captureVirtualCameraFrame(now);
    if (currentState.connected && currentState.sequence > lastRenderedSequence && currentState.captureUnixMs != null) {
      performanceSamples.add("capture-render-ms", Math.max(0, Date.now() - currentState.captureUnixMs));
      lastRenderedSequence = currentState.sequence;
    }
    ui.emptyAvatar.hidden = Boolean(avatar);
    updateMetrics(now, performance.now() - renderStarted);
  } catch (error) {
    renderingAvailable = false;
    setError(`WebGL rendering failed: ${error instanceof Error ? error.message : String(error)}`, "render");
  }
}

if (renderer) {
  watchContext(canvas, () => {
    renderingAvailable = false;
    setError("WebGL context lost. Waiting for the browser or GPU driver to restore it.", "render");
  }, () => {
    renderingAvailable = true;
    lastRenderTime = performance.now();
    setError("", "render");
  });
}
requestAnimationFrame(animate);

async function pollTracking() {
  if (stopPolling) return;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1200);
  try {
    const response = await fetch("/api/state", { cache: "no-store", signal: controller.signal });
    if (!response.ok) throw new Error(`Tracker HTTP ${response.status}`);
    const envelope = await response.json();
    currentState = normalizeTrackingEnvelope(envelope);
    const generatedUnixMs = Number(envelope.tracking?.generated_unix_ms);
    if (Number.isFinite(generatedUnixMs)) currentState.generatedUnixMs = generatedUnixMs;
    if (currentState.sequence !== lastReceivedSequence) {
      if (currentState.captureFps > 0) performanceSamples.add("camera-fps", currentState.captureFps);
      if (currentState.inferenceMs >= 0) performanceSamples.add("inference-ms", currentState.inferenceMs);
      if (Number.isFinite(generatedUnixMs)) performanceSamples.add("state-age-ms", Math.max(0, Date.now() - generatedUnixMs));
      lastReceivedSequence = currentState.sequence;
    }
    window.latestDroppedFrames = Number(envelope.dropped_frames) || 0;
    setConnection(true, envelope.server_error || "");
    ui.face.classList.toggle("detected", currentState.faceDetected);
    ui.face.setAttribute("aria-label", currentState.faceDetected ? "Face detected" : "Face not detected");
    ui.tracking.textContent = envelope.server_error
      ? "Tracker error"
      : (currentState.faceDetected ? "Face detected" : "Waiting for face");
    setError(envelope.server_error || "", "tracker");
    pollDelay = 30;
  } catch (error) {
    currentState = stateAfterConnectionLoss();
    ui.face.classList.remove("detected");
    ui.tracking.textContent = "Tracker disconnected";
    setConnection(false);
    setError(`Tracker connection lost: ${error instanceof Error ? error.message : String(error)}. Reconnecting…`, "tracker");
    pollDelay = Math.min(1500, Math.max(250, pollDelay * 1.5));
  } finally {
    clearTimeout(timeout);
    if (!stopPolling) setTimeout(pollTracking, pollDelay);
  }
}
pollTracking();

pollVirtualCameraStatus();

ui.virtualStart.addEventListener("click", async () => {
  if (!avatar) {
    setVirtualCameraStatus({ state: "Disconnected", error: "Load a local VRM avatar before starting virtual camera output." });
    return;
  }
  ui.virtualStart.disabled = true;
  ui.virtualError.textContent = "Starting virtual camera…";
  ui.virtualError.hidden = false;
  try {
    const response = await fetch("/api/virtual-camera/start", { method: "POST" });
    const status = await response.json();
    if (!response.ok) throw new Error(status.error || `Virtual camera HTTP ${response.status}`);
    if (!status.active || status.state === "Disconnected") {
      throw new Error(status.error || "The virtual-camera writer did not start.");
    }
    virtualCameraSession += 1;
    virtualCameraActive = true;
    virtualCameraPendingDrops = 0;
    lastVirtualCameraCapture = -Infinity;
    virtualCameraCaptureTimes.length = 0;
    setVirtualCameraStatus(status);
  } catch (error) {
    stopVirtualCameraCapture();
    setVirtualCameraStatus({ state: "Disconnected", error: error instanceof Error ? error.message : String(error) });
  }
});

ui.virtualStop.addEventListener("click", async () => {
  stopVirtualCameraCapture();
  ui.virtualStop.disabled = true;
  try {
    const response = await fetch("/api/virtual-camera/stop", { method: "POST" });
    setVirtualCameraStatus(await response.json());
  } catch (error) {
    setVirtualCameraStatus({ state: "Disconnected", error: error instanceof Error ? error.message : String(error) });
  }
});

window.addEventListener("pagehide", () => {
  stopVirtualCameraCapture();
  if (navigator.sendBeacon) {
    navigator.sendBeacon("/api/virtual-camera/stop", new Blob([], { type: "text/plain" }));
  }
}, { once: true });

document.querySelector("#stop-button").addEventListener("click", async () => {
  stopPolling = true;
  stopVirtualCameraCapture();
  try { await fetch("/api/shutdown", { method: "POST" }); } catch { /* The local server may already be exiting. */ }
  currentState = stateAfterConnectionLoss();
  setConnection(false, "Tracker stopped");
  ui.tracking.textContent = "Stopped";
});
