const clamp01 = (value) => Math.min(1, Math.max(0, Number.isFinite(Number(value)) ? Number(value) : 0));
const normalizeName = (value) => value.toLowerCase().replace(/[^a-z0-9]/g, "");

export function smoothToward(current, target, deltaSeconds, sharpness = 12) {
  const alpha = 1 - Math.exp(-Math.max(0, deltaSeconds) * Math.max(0, sharpness));
  return current + (target - current) * alpha;
}

export function updateBlinkState(blendshapes = {}, previous = { left: false, right: false }) {
  const closeThreshold = 0.48;
  const openThreshold = 0.28;
  const left = clamp01(blendshapes.eyeBlinkLeft);
  const right = clamp01(blendshapes.eyeBlinkRight);
  const leftClosed = previous.left ? left > openThreshold : left >= closeThreshold;
  const rightClosed = previous.right ? right > openThreshold : right >= closeThreshold;
  return {
    closed: { left: leftClosed, right: rightClosed },
    applied: { left: leftClosed ? left : 0, right: rightClosed ? right : 0 },
    raw: { left, right },
  };
}

export function gazeLookAtAngles(gaze, applier) {
  const horizontal = Number(gaze?.horizontal) || 0;
  const vertical = Number(gaze?.vertical) || 0;
  const horizontalRange = horizontal < 0 ? applier?.rangeMapHorizontalInner : applier?.rangeMapHorizontalOuter;
  const verticalRange = vertical < 0 ? applier?.rangeMapVerticalDown : applier?.rangeMapVerticalUp;
  const yawRange = Number(horizontalRange?.inputMaxValue) || 30;
  const pitchRange = Number(verticalRange?.inputMaxValue) || 30;
  return { yaw: horizontal * yawRange, pitch: -vertical * pitchRange };
}

function findExpression(available, aliases) {
  const normalized = new Set(aliases.map(normalizeName));
  return available.find((name) => normalized.has(normalizeName(name))) ?? null;
}

export function mapAvatarExpressions(tracking, availableNames, blinkValues, gaze) {
  const available = Array.isArray(availableNames) ? availableNames : [];
  const targets = Object.fromEntries(available.map((name) => [name, 0]));
  const set = (aliases, value) => {
    const name = findExpression(available, aliases);
    if (name) targets[name] = clamp01(value);
  };
  const shapes = tracking?.blendshapes ?? {};
  const facial = tracking?.facial ?? {};
  set(["blinkLeft", "blink_left", "blinkL", "blink_l", "eyeBlinkLeft", "EyeBlink_L", "Blink_L"], blinkValues?.left ?? shapes.eyeBlinkLeft);
  set(["blinkRight", "blink_right", "blinkR", "blink_r", "eyeBlinkRight", "EyeBlink_R", "Blink_R"], blinkValues?.right ?? shapes.eyeBlinkRight);
  const hasLeft = findExpression(available, ["blinkLeft", "blink_left", "blinkL", "blink_l", "eyeBlinkLeft", "EyeBlink_L", "Blink_L"]);
  const hasRight = findExpression(available, ["blinkRight", "blink_right", "blinkR", "blink_r", "eyeBlinkRight", "EyeBlink_R", "Blink_R"]);
  if (!hasLeft || !hasRight) set(["blink", "eyeBlink"], Math.max(blinkValues?.left ?? 0, blinkValues?.right ?? 0));

  const visemes = facial.mouth?.visemes ?? {};
  const mouthAliases = {
    aa: ["aa", "mouthOpen", "jawOpen", "Fcl_MTH_A", "viseme_aa", "vrc.v_aa"],
    oh: ["oh", "Fcl_MTH_O", "viseme_oh", "vrc.v_oh"],
    ou: ["ou", "pucker", "Fcl_MTH_U", "viseme_ou", "vrc.v_ou"],
    ee: ["ee", "Fcl_MTH_E", "viseme_ee", "vrc.v_ee"],
    ih: ["ih", "Fcl_MTH_I", "viseme_ih", "vrc.v_ih"],
  };
  const candidate = Object.entries(mouthAliases)
    .map(([key, aliases]) => ({ name: findExpression(available, aliases), value: clamp01(visemes[key]) }))
    .filter((item) => item.name)
    .sort((a, b) => b.value - a.value)[0];
  if (candidate && candidate.value >= 0.08) targets[candidate.name] = Math.min(0.82, candidate.value);

  for (const [shape, aliases] of [
    ["browInnerUp", ["browInnerUp", "brow_inner_up"]],
    ["browOuterUpLeft", ["browOuterUpLeft", "brow_outer_up_left"]],
    ["browOuterUpRight", ["browOuterUpRight", "brow_outer_up_right"]],
    ["browDownLeft", ["browDownLeft", "brow_down_left"]],
    ["browDownRight", ["browDownRight", "brow_down_right"]],
    ["cheekSquintLeft", ["cheekSquintLeft", "cheek_squint_left"]],
    ["cheekSquintRight", ["cheekSquintRight", "cheek_squint_right"]],
  ]) set(aliases, shapes[shape]);

  const emotions = {
    happy: ["happy", "smile", "joy", "Fcl_ALL_Joy"],
    sad: ["sad", "sorrow", "frown", "Fcl_ALL_Sorrow"],
    angry: ["angry", "anger", "Fcl_ALL_Anger"],
    surprised: ["surprised", "surprise", "Fcl_ALL_Surprised"],
    confused: ["confused", "confusion", "question", "Fcl_ALL_Confusion"],
    neutral: ["neutral", "Fcl_ALL_Neutral"],
  };
  const selected = facial.expression ?? "neutral";
  for (const [expression, aliases] of Object.entries(emotions)) {
    set(aliases, expression === selected ? facial.expression_weight ?? 1 : expression === "neutral" && selected === "neutral" ? 1 : 0);
  }

  if (gaze) {
    const horizontal = Number(gaze.horizontal) || 0;
    const vertical = Number(gaze.vertical) || 0;
    set(["lookLeft"], Math.max(0, horizontal));
    set(["lookRight"], Math.max(0, -horizontal));
    set(["lookUp"], Math.max(0, vertical));
    set(["lookDown"], Math.max(0, -vertical));
    for (const [shape, value] of Object.entries({
      eyeLookOutLeft: gaze.left?.horizontal,
      eyeLookInLeft: -(gaze.left?.horizontal ?? 0),
      eyeLookUpLeft: gaze.left?.vertical,
      eyeLookDownLeft: -(gaze.left?.vertical ?? 0),
      eyeLookInRight: gaze.right?.horizontal,
      eyeLookOutRight: -(gaze.right?.horizontal ?? 0),
      eyeLookUpRight: gaze.right?.vertical,
      eyeLookDownRight: -(gaze.right?.vertical ?? 0),
    })) set([shape], Math.max(0, Number(value) || 0));
  }
  return targets;
}

export function isObservationFresh(tracking, nowMs = Date.now(), maxAgeMs = 750) {
  const generated = Number(tracking?.generated_unix_ms);
  return Number.isFinite(generated) && nowMs - generated <= maxAgeMs && generated - nowMs <= 5000;
}

export function isTrackingFresh(tracking, nowMs = Date.now(), maxAgeMs = 750) {
  return Boolean(tracking?.face_detected && isObservationFresh(tracking, nowMs, maxAgeMs));
}

export function faceDetectionState(tracking, runtime, nowMs = Date.now(), maxAgeMs = 750) {
  if (runtime?.state === "error" || runtime?.state === "unavailable") return "unavailable";
  if (runtime?.state === "reconnecting") return "reconnecting";
  if (runtime?.state === "stopped" || runtime?.state === "stopping" || !runtime?.active) return "stopped";
  if (runtime?.state === "starting") return "waiting";
  if (!tracking || !Number.isFinite(Number(tracking.capture_unix_ms)) || Number(tracking.capture_unix_ms) <= 0) return "waiting";
  if (!isObservationFresh(tracking, nowMs, maxAgeMs)) return "stale";
  return tracking.face_detected ? "detected" : "no-face";
}
