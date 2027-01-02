export function neutralTrackingState(connected = true) {
  return {
    connected,
    faceDetected: false,
    confidence: null,
    blendshapes: {},
    headTransform: null,
    facePosition: { x: 0.5, y: 0.5 },
    captureUnixMs: null,
    inferenceMs: 0,
    captureFps: 0,
    sequence: 0,
  };
}

const finite = (value, fallback = 0) => Number.isFinite(Number(value)) ? Number(value) : fallback;
const clamp01 = (value) => Math.min(1, Math.max(0, finite(value)));

export const BLINK_THRESHOLDS = Object.freeze({ close: 0.48, open: 0.28 });

export const EXPRESSION_THRESHOLDS = Object.freeze({
  happy: 0.38,
  sad: 0.34,
  angry: 0.42,
  surprised: 0.4,
  confused: 0.42,
  mouthOpen: 0.1,
  neutral: 0.38,
});

/** Apply per-eye hysteresis so noisy scores around the close threshold do not flicker. */
export function updateBlinkState(blendshapes = {}, previous = { left: false, right: false }, thresholds = BLINK_THRESHOLDS) {
  const leftScore = clamp01(blendshapes.eyeBlinkLeft);
  const rightScore = clamp01(blendshapes.eyeBlinkRight);
  const close = clamp01(thresholds.close);
  const open = Math.min(close, clamp01(thresholds.open));
  const leftClosed = previous.left ? leftScore > open : leftScore >= close;
  const rightClosed = previous.right ? rightScore > open : rightScore >= close;
  return {
    raw: { left: leftScore, right: rightScore },
    closed: { left: leftClosed, right: rightClosed },
    applied: { left: leftClosed ? leftScore : 0, right: rightClosed ? rightScore : 0 },
  };
}

export function normalizeTrackingEnvelope(envelope, nowMs = Date.now(), maxAgeMs = 750) {
  const raw = envelope?.tracking;
  if (!raw || raw.protocol_version !== 1) return neutralTrackingState(true);
  const generated = finite(raw.generated_unix_ms, NaN);
  const timestampFresh = Number.isFinite(generated) && nowMs - generated <= maxAgeMs && generated - nowMs <= 5000;
  if (!raw.face_detected || !timestampFresh) {
    return {
      ...neutralTrackingState(true),
      sequence: finite(raw.sequence),
      confidence: raw.confidence == null ? null : clamp01(raw.confidence),
      captureUnixMs: Number.isFinite(Number(raw.capture_unix_ms)) ? Number(raw.capture_unix_ms) : null,
      inferenceMs: Math.max(0, finite(raw.inference_ms)),
      captureFps: Math.max(0, finite(raw.capture_fps)),
    };
  }
  const blendshapes = {};
  if (raw.blendshapes && typeof raw.blendshapes === "object") {
    for (const [name, value] of Object.entries(raw.blendshapes)) blendshapes[name] = clamp01(value);
  }
  const transform = Array.isArray(raw.head_transform) && raw.head_transform.length === 16
    && raw.head_transform.every((value) => Number.isFinite(Number(value)))
    ? raw.head_transform.map(Number)
    : null;
  return {
    connected: true,
    faceDetected: true,
    confidence: raw.confidence == null ? null : clamp01(raw.confidence),
    blendshapes,
    headTransform: transform,
    facePosition: {
      x: Math.min(1, Math.max(0, finite(raw.face_position?.x, 0.5))),
      y: Math.min(1, Math.max(0, finite(raw.face_position?.y, 0.5))),
    },
    captureUnixMs: Number.isFinite(Number(raw.capture_unix_ms)) ? Number(raw.capture_unix_ms) : null,
    inferenceMs: Math.max(0, finite(raw.inference_ms)),
    captureFps: Math.max(0, finite(raw.capture_fps)),
    sequence: finite(raw.sequence),
  };
}

export function stateAfterConnectionLoss() {
  return neutralTrackingState(false);
}

function firstAvailable(available, candidates) {
  return candidates.find((name) => available.has(name)) ?? null;
}

function average(blendshapes, ...names) {
  return names.reduce((sum, name) => sum + clamp01(blendshapes[name]), 0) / names.length;
}

function resolveExpression(available, candidates) {
  for (const candidate of candidates) {
    const direct = firstAvailable(available, [candidate]);
    if (direct) return direct;
  }
  const aliases = new Map([
    ["happy", ["happy", "smile", "joy", "fclalljoy", "fclfacialjoy"]],
    ["sad", ["sad", "sorrow", "frown", "fclallsorrow", "fclfacialsorrow"]],
    ["angry", ["angry", "anger", "fclallanger", "fclfacialanger"]],
    ["surprised", ["surprised", "surprise", "fclallsurprised", "fclfacialsurprised"]],
    ["confused", ["confused", "confusion", "question", "fclallconfusion"]],
    ["neutral", ["neutral", "fclallneutral"]],
  ]);
  const normalizedCandidates = new Set(candidates.map((name) => name.toLowerCase().replace(/[^a-z0-9]/g, "")));
  for (const [name, aliasesForName] of aliases) {
    if (!aliasesForName.some((alias) => normalizedCandidates.has(alias))) continue;
    for (const availableName of available) {
      const normalized = availableName.toLowerCase().replace(/[^a-z0-9]/g, "");
      if (aliasesForName.includes(normalized)) return availableName;
    }
  }
  for (const availableName of available) {
    if (normalizedCandidates.has(availableName.toLowerCase().replace(/[^a-z0-9]/g, ""))) return availableName;
  }
  return null;
}

/** Derive webcam expression and mouth signals with a single dominant emotion. */
export function analyzeFacialSignals(blendshapes = {}, thresholds = EXPRESSION_THRESHOLDS) {
  const smile = average(blendshapes, "mouthSmileLeft", "mouthSmileRight");
  const frown = average(blendshapes, "mouthFrownLeft", "mouthFrownRight");
  const browDownLeft = clamp01(blendshapes.browDownLeft);
  const browDownRight = clamp01(blendshapes.browDownRight);
  const browInnerUp = clamp01(blendshapes.browInnerUp);
  const browOuterUp = average(blendshapes, "browOuterUpLeft", "browOuterUpRight");
  const eyeWide = average(blendshapes, "eyeWideLeft", "eyeWideRight");
  const eyeSquint = average(blendshapes, "eyeSquintLeft", "eyeSquintRight");
  const noseSneer = average(blendshapes, "noseSneerLeft", "noseSneerRight");
  const jawOpen = clamp01(blendshapes.jawOpen);
  const mouthClose = clamp01(blendshapes.mouthClose);
  const mouthOpen = clamp01(jawOpen * (1 - mouthClose * 0.35));
  const browAsymmetry = Math.abs(browDownLeft - browDownRight);
  const scores = {
    happy: Math.max(smile, average(blendshapes, "cheekSquintLeft", "cheekSquintRight") * 0.55),
    sad: Math.max(frown, browInnerUp * 0.55),
    angry: clamp01(browDownLeft * 0.34 + browDownRight * 0.34 + eyeSquint * 0.2 + noseSneer * 0.12),
    surprised: clamp01(Math.max(browInnerUp * 0.78, eyeWide * 0.7, mouthOpen * 0.72)),
    confused: clamp01(Math.max(browAsymmetry * 0.82, browOuterUp * 0.55 + eyeSquint * 0.35)),
  };
  const minScores = { ...EXPRESSION_THRESHOLDS, ...thresholds };
  const ranked = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const [topName, topScore] = ranked[0];
  const active = topScore >= clamp01(minScores[topName]);
  const expression = active ? topName : "neutral";
  const expressionWeight = active
    ? clamp01((topScore - minScores[topName]) / Math.max(0.01, 1 - minScores[topName]))
    : 1;
  const funnel = clamp01(blendshapes.mouthFunnel);
  const pucker = clamp01(blendshapes.mouthPucker);
  const stretch = average(blendshapes, "mouthStretchLeft", "mouthStretchRight");
  const mouth = {
    jawOpen,
    mouthOpen,
    mouthClose,
    smile,
    movement: Math.max(mouthOpen, funnel, pucker, stretch, smile),
    visemes: {
      aa: mouthOpen * (1 - Math.max(funnel, pucker) * 0.45),
      oh: Math.max(funnel, mouthOpen * 0.55),
      ou: Math.max(pucker, funnel * 0.6),
      ee: Math.max(stretch, smile * (1 - mouthOpen * 0.75)),
      ih: mouthOpen * 0.35 * (1 - pucker),
    },
  };
  const lipSyncStatus = mouthOpen >= minScores.mouthOpen
    ? "Mouth moving · webcam"
    : mouth.movement > 0.2 ? "Expression movement · webcam" : "Mouth closed · webcam";
  return { expression, expressionWeight, scores, mouth, lipSyncStatus };
}

export function mapExpressions(
  blendshapes = {},
  availableExpressionNames = [],
  blinkValues = null,
  {
    includeEyeGaze = true,
    gaze = mapEyeGaze(blendshapes),
    thresholds = EXPRESSION_THRESHOLDS,
    facial = analyzeFacialSignals(blendshapes, thresholds),
  } = {},
) {
  const available = availableExpressionNames instanceof Set
    ? availableExpressionNames
    : new Set(Array.isArray(availableExpressionNames) ? availableExpressionNames : Object.keys(availableExpressionNames ?? {}));
  const targets = {};
  const left = clamp01(blinkValues?.left ?? blendshapes.eyeBlinkLeft);
  const right = clamp01(blinkValues?.right ?? blendshapes.eyeBlinkRight);
  const leftName = firstAvailable(available, ["blinkLeft", "blink_left", "blinkL", "blink_l", "Blink_L", "eyeBlinkLeft"]);
  const rightName = firstAvailable(available, ["blinkRight", "blink_right", "blinkR", "blink_r", "Blink_R", "eyeBlinkRight"]);
  if (leftName) targets[leftName] = left;
  if (rightName) targets[rightName] = right;
  const genericBlink = firstAvailable(available, ["blink", "Blink", "eyeBlink"]);
  if (genericBlink && (!leftName || !rightName)) targets[genericBlink] = Math.max(left, right);

  const jawOpen = facial.mouth.mouthOpen;
  const funnel = clamp01(blendshapes.mouthFunnel);
  const pucker = clamp01(blendshapes.mouthPucker);
  const visemeCandidates = [
    ["aa", ["aa", "mouthOpen", "jawOpen", "Fcl_MTH_A", "viseme_aa", "vrc.v_aa"]],
    ["oh", ["oh", "Fcl_MTH_O", "viseme_oh", "vrc.v_oh"]],
    ["ou", ["ou", "pucker", "Fcl_MTH_U", "viseme_ou", "vrc.v_ou"]],
    ["ee", ["ee", "Fcl_MTH_E", "viseme_ee", "vrc.v_ee"]],
    ["ih", ["ih", "Fcl_MTH_I", "viseme_ih", "vrc.v_ih"]],
  ];
  const availableVisemes = visemeCandidates.flatMap(([viseme, aliases]) => {
    const name = resolveExpression(available, aliases);
    return name ? [{ viseme, name, value: facial.mouth.visemes[viseme] }] : [];
  });
  const dominantViseme = availableVisemes.sort((a, b) => b.value - a.value)[0];
  if (dominantViseme && dominantViseme.value >= 0.08) {
    targets[dominantViseme.name] = Math.min(0.82, dominantViseme.value);
  }
  const strongestMouthFormName = funnel >= pucker
    ? firstAvailable(available, ["mouthFunnel"])
    : firstAvailable(available, ["mouthPucker"]);
  if (strongestMouthFormName) targets[strongestMouthFormName] = Math.max(funnel, pucker);
  // Blendshape-driven cheek and brow movements are independent secondary cues.
  const cheekPuff = average(blendshapes, "cheekPuffLeft", "cheekPuffRight");
  for (const [name, value] of [
    [firstAvailable(available, ["cheekSquintLeft", "cheek_squint_left"]), clamp01(blendshapes.cheekSquintLeft)],
    [firstAvailable(available, ["cheekSquintRight", "cheek_squint_right"]), clamp01(blendshapes.cheekSquintRight)],
    [firstAvailable(available, ["cheekPuff", "cheek_puff"]), cheekPuff],
    [firstAvailable(available, ["browInnerUp", "brow_inner_up"]), clamp01(blendshapes.browInnerUp)],
    [firstAvailable(available, ["browOuterUpLeft", "brow_outer_up_left"]), clamp01(blendshapes.browOuterUpLeft)],
    [firstAvailable(available, ["browOuterUpRight", "brow_outer_up_right"]), clamp01(blendshapes.browOuterUpRight)],
    [firstAvailable(available, ["browDownLeft", "brow_down_left"]), clamp01(blendshapes.browDownLeft)],
    [firstAvailable(available, ["browDownRight", "brow_down_right"]), clamp01(blendshapes.browDownRight)],
  ]) if (name) targets[name] = value;

  const emotions = [
    ["happy", ["happy", "smile", "joy", "Fcl_ALL_Joy"]],
    ["sad", ["sad", "sorrow", "frown", "Fcl_ALL_Sorrow"]],
    ["angry", ["angry", "anger", "Fcl_ALL_Anger"]],
    ["surprised", ["surprised", "surprise", "Fcl_ALL_Surprised"]],
    ["confused", ["confused", "confusion", "question", "Fcl_ALL_Confusion"]],
  ];
  const emotionAliasForName = new Map(emotions.map(([key, aliases]) => [resolveExpression(available, aliases), key]));
  const selectedEmotionName = resolveExpression(available, [facial.expression, ...(emotions.find(([key]) => key === facial.expression)?.[1] ?? [])]);
  const selectedEmotion = emotions.find(([key]) => key === facial.expression);
  if (selectedEmotionName && selectedEmotion) {
    const emotionScale = facial.expression === "happy"
      ? facial.expressionWeight * (1 - facial.mouth.mouthOpen * 0.55)
      : facial.expressionWeight;
    targets[selectedEmotionName] = emotionScale;
  }
  for (const name of available) {
    const emotion = emotionAliasForName.get(name);
    if (emotion && emotion !== facial.expression) targets[name] = 0;
  }
  if (facial.expression === "neutral") {
    const neutralName = resolveExpression(available, ["neutral"]);
    if (neutralName) targets[neutralName] = 1;
  }
  // VRM look expressions are independent of head rotation and are useful for
  // avatars that expose expression-based gaze rather than a VRM look-at rig.
  if (includeEyeGaze) {
    for (const [name, value] of Object.entries(gaze.expressions)) {
      if (available.has(name)) targets[name] = value;
    }
  }
  return targets;
}

export function mapEyeGaze(blendshapes = {}) {
  const left = {
    horizontal: clamp01(blendshapes.eyeLookOutLeft) - clamp01(blendshapes.eyeLookInLeft),
    vertical: clamp01(blendshapes.eyeLookUpLeft) - clamp01(blendshapes.eyeLookDownLeft),
  };
  const right = {
    horizontal: clamp01(blendshapes.eyeLookInRight) - clamp01(blendshapes.eyeLookOutRight),
    vertical: clamp01(blendshapes.eyeLookUpRight) - clamp01(blendshapes.eyeLookDownRight),
  };
  const horizontal = (left.horizontal + right.horizontal) / 2;
  const vertical = (left.vertical + right.vertical) / 2;
  return {
    horizontal,
    vertical,
    yaw: horizontal,
    pitch: vertical,
    left,
    right,
    expressions: eyeGazeExpressions({ horizontal, vertical, left, right }),
  };
}

export function eyeGazeExpressions(gaze) {
  return {
    lookLeft: Math.max(0, gaze.horizontal),
    lookRight: Math.max(0, -gaze.horizontal),
    lookUp: Math.max(0, gaze.vertical),
    lookDown: Math.max(0, -gaze.vertical),
    eyeLookOutLeft: Math.max(0, gaze.left.horizontal),
    eyeLookInLeft: Math.max(0, -gaze.left.horizontal),
    eyeLookUpLeft: Math.max(0, gaze.left.vertical),
    eyeLookDownLeft: Math.max(0, -gaze.left.vertical),
    eyeLookInRight: Math.max(0, gaze.right.horizontal),
    eyeLookOutRight: Math.max(0, -gaze.right.horizontal),
    eyeLookUpRight: Math.max(0, gaze.right.vertical),
    eyeLookDownRight: Math.max(0, -gaze.right.vertical),
  };
}

function applyDeadZone(value, threshold) {
  const magnitude = Math.abs(value);
  if (magnitude <= threshold) return 0;
  return Math.sign(value) * (magnitude - threshold) / (1 - threshold);
}

export function smoothEyeGaze(current = {}, target = mapEyeGaze(), deltaSeconds = 0, sharpness = 18, deadZone = 0.06) {
  const left = {
    horizontal: smoothToward(
      finite(current.left?.horizontal),
      applyDeadZone(target.left.horizontal, deadZone),
      deltaSeconds,
      sharpness,
    ),
    vertical: smoothToward(
      finite(current.left?.vertical),
      applyDeadZone(target.left.vertical, deadZone),
      deltaSeconds,
      sharpness,
    ),
  };
  const right = {
    horizontal: smoothToward(
      finite(current.right?.horizontal),
      applyDeadZone(target.right.horizontal, deadZone),
      deltaSeconds,
      sharpness,
    ),
    vertical: smoothToward(
      finite(current.right?.vertical),
      applyDeadZone(target.right.vertical, deadZone),
      deltaSeconds,
      sharpness,
    ),
  };
  const horizontal = (left.horizontal + right.horizontal) / 2;
  const vertical = (left.vertical + right.vertical) / 2;
  return { horizontal, vertical, yaw: horizontal, pitch: vertical, left, right };
}

function rangeMapLimit(rangeMap, fallback) {
  return Number.isFinite(rangeMap?.inputMaxValue) && rangeMap.inputMaxValue > 0
    ? rangeMap.inputMaxValue
    : fallback;
}

export function vrmLookAtAngles(gaze, applier) {
  const yawRange = gaze.horizontal < 0
    ? applier?.rangeMapHorizontalInner
    : applier?.rangeMapHorizontalOuter;
  const pitchRange = gaze.vertical < 0
    ? applier?.rangeMapVerticalDown
    : applier?.rangeMapVerticalUp;
  return {
    yaw: gaze.horizontal * rangeMapLimit(yawRange, 30),
    pitch: -gaze.vertical * rangeMapLimit(pitchRange, 30),
  };
}

export function gazeControlMethod(hasLookAt, hasHeadBone, availableExpressionNames = []) {
  // A VRM LookAt component owns its eye/head target and applier. Its presence
  // is the capability check; requiring a separately resolved normalized head
  // node can incorrectly force an expression fallback for valid VRM rigs.
  if (hasLookAt) return "VRM LookAt";
  const supported = new Set(availableExpressionNames);
  const gazeExpressions = [
    "lookLeft", "lookRight", "lookUp", "lookDown",
    "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft",
    "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight",
  ];
  return gazeExpressions.some((name) => supported.has(name)) ? "Expressions" : "Unavailable";
}

export function smoothToward(current, target, deltaSeconds, sharpness = 12) {
  const alpha = 1 - Math.exp(-Math.max(0, deltaSeconds) * Math.max(0, sharpness));
  return current + (target - current) * alpha;
}

export function validateVrmFileHeader(filename, bytes, maxBytes = 150 * 1024 * 1024) {
  if (typeof filename !== "string" || !filename.toLowerCase().endsWith(".vrm")) {
    throw new Error("Choose a local .vrm avatar file.");
  }
  const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (data.byteLength < 12) throw new Error("Avatar file is empty or too small to be a VRM.");
  if (data.byteLength > maxBytes) throw new Error("Avatar file is larger than the 150 MB local preview limit.");
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const magic = String.fromCharCode(data[0], data[1], data[2], data[3]);
  if (magic !== "glTF" || view.getUint32(4, true) !== 2 || view.getUint32(8, true) !== data.byteLength) {
    throw new Error("Invalid VRM container. Expected a valid binary glTF 2.0 (.vrm) file.");
  }
  const jsonLength = view.getUint32(12, true);
  if (view.getUint32(16, true) !== 0x4e4f534a || jsonLength < 2 || 20 + jsonLength > data.byteLength) {
    throw new Error("Invalid VRM container. Its glTF JSON chunk is missing or truncated.");
  }
  let gltf;
  try {
    gltf = JSON.parse(new TextDecoder().decode(data.subarray(20, 20 + jsonLength)).trim());
  } catch {
    throw new Error("Invalid VRM container. Its glTF JSON chunk is malformed.");
  }
  for (const resource of [...(gltf.buffers ?? []), ...(gltf.images ?? [])]) {
    if (typeof resource.uri === "string" && !resource.uri.startsWith("data:")) {
      throw new Error("VRM files with external resource URLs are not loaded. Embed all resources in the local VRM file.");
    }
  }
  return true;
}
