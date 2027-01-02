import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";

import {
  analyzeFacialSignals,
  EXPRESSION_THRESHOLDS,
  mapExpressions,
  mapEyeGaze,
  smoothEyeGaze,
  gazeControlMethod,
  vrmLookAtAngles,
  normalizeTrackingEnvelope,
  smoothToward,
  stateAfterConnectionLoss,
  updateBlinkState,
  validateVrmFileHeader,
} from "../src/tracking-state.js";
import { headPoseAngles, mapHeadRotation } from "../src/head-rotation.js";

const validMessage = (overrides = {}) => ({
  protocol_version: 1,
  sequence: 8,
  capture_timestamp_ms: 1000,
  capture_unix_ms: 9000,
  generated_unix_ms: 9050,
  face_detected: true,
  confidence: null,
  blendshapes: { eyeBlinkLeft: 0.8, jawOpen: 0.4 },
  head_transform: Array(16).fill(0).map((_, index) => index % 5 === 0 ? 1 : 0),
  face_position: { x: 0.6, y: 0.4 },
  inference_ms: 12.5,
  capture_fps: 27,
  ...overrides,
});

test("missing or malformed tracking data becomes neutral", () => {
  assert.equal(normalizeTrackingEnvelope(null, 9100).faceDetected, false);
  assert.equal(normalizeTrackingEnvelope({}, 9100).facePosition.x, 0.5);
  assert.equal(normalizeTrackingEnvelope({ tracking: validMessage({ protocol_version: 2 }) }, 9100).faceDetected, false);
});

test("tracking data becomes neutral when lost or stale and reacquires cleanly", () => {
  const live = normalizeTrackingEnvelope({ tracking: validMessage() }, 9100);
  assert.equal(live.faceDetected, true);
  assert.equal(live.blendshapes.eyeBlinkLeft, 0.8);

  const lost = normalizeTrackingEnvelope({ tracking: validMessage({ face_detected: false }) }, 9100);
  assert.equal(lost.faceDetected, false);
  assert.deepEqual(lost.blendshapes, {});
  assert.equal(lost.facePosition.x, 0.5);

  const stale = normalizeTrackingEnvelope({ tracking: validMessage({ generated_unix_ms: 8000 }) }, 9100);
  assert.equal(stale.faceDetected, false);
  assert.equal(normalizeTrackingEnvelope({ tracking: validMessage({ sequence: 9 }) }, 9100).faceDetected, true);
});

test("connection loss clears tracking state and exposes disconnected status", () => {
  const state = stateAfterConnectionLoss();
  assert.equal(state.connected, false);
  assert.equal(state.faceDetected, false);
  assert.deepEqual(state.blendshapes, {});
});

test("expression mapping uses only expressions present in this avatar", () => {
  const scores = { eyeBlinkLeft: 0.8, eyeBlinkRight: 0.2, jawOpen: 0.6, mouthSmileLeft: 0.7, mouthSmileRight: 0.9, browInnerUp: 0.4 };
  const mapped = mapExpressions(scores, ["blink", "aa", "happy", "surprised"]);
  assert.deepEqual(mapped, {
    blink: 0.8,
    aa: 0.6,
    happy: analyzeFacialSignals(scores).expressionWeight * (1 - 0.6 * 0.55),
    surprised: 0,
  });
  assert.deepEqual(mapExpressions(scores, ["blinkLeft", "blinkRight", "customSmile"]), {
    blinkLeft: 0.8,
    blinkRight: 0.2,
  });
});

test("blink values map independently to left and right VRM expression aliases", () => {
  const blink = updateBlinkState({ eyeBlinkLeft: 0.82, eyeBlinkRight: 0.05 });
  assert.deepEqual(blink.applied, { left: 0.82, right: 0 });
  assert.deepEqual(mapExpressions({}, ["Blink_L", "Blink_R"], blink.applied), { Blink_L: 0.82, Blink_R: 0 });
  const right = updateBlinkState({ eyeBlinkLeft: 0.04, eyeBlinkRight: 0.73 });
  assert.deepEqual(right.applied, { left: 0, right: 0.73 });
  assert.deepEqual(mapExpressions({}, ["blink_l", "blink_r"], right.applied), { blink_l: 0, blink_r: 0.73 });
});

test("simultaneous blink closes both eyes and neutral input opens both", () => {
  const closed = updateBlinkState({ eyeBlinkLeft: 0.9, eyeBlinkRight: 0.86 });
  assert.deepEqual(closed.applied, { left: 0.9, right: 0.86 });
  assert.deepEqual(mapExpressions({}, ["blinkLeft", "blinkRight"], closed.applied), { blinkLeft: 0.9, blinkRight: 0.86 });
  assert.deepEqual(updateBlinkState({ eyeBlinkLeft: 0.02, eyeBlinkRight: 0.03 }, closed.closed).applied, { left: 0, right: 0 });
});

test("blink hysteresis holds closure through threshold noise and releases below open threshold", () => {
  const closed = updateBlinkState({ eyeBlinkLeft: 0.55, eyeBlinkRight: 0.1 });
  assert.equal(updateBlinkState({ eyeBlinkLeft: 0.37, eyeBlinkRight: 0.1 }, closed.closed).closed.left, true);
  assert.equal(updateBlinkState({ eyeBlinkLeft: 0.2, eyeBlinkRight: 0.1 }, closed.closed).closed.left, false);
  assert.deepEqual(updateBlinkState({ eyeBlinkLeft: 0.27, eyeBlinkRight: 0.27 }).applied, { left: 0, right: 0 });
});

test("eye gaze maps independently to supported VRM look expressions", () => {
  const gaze = mapEyeGaze({ eyeLookOutLeft: 0.8, eyeLookInRight: 0.8, eyeLookUpLeft: 0.6, eyeLookUpRight: 0.6 });
  assert.equal(gaze.yaw, 0.8);
  assert.equal(gaze.pitch, 0.6);
  assert.deepEqual(mapExpressions({ eyeLookOutLeft: 0.8, eyeLookInRight: 0.8 }, ["lookLeft", "lookRight"]), { lookLeft: 0.8, lookRight: 0 });
});

test("eye gaze maps centre and four cardinal directions", () => {
  const cases = [
    ["centre", {}, 0, 0],
    ["left", { eyeLookOutLeft: 1, eyeLookInRight: 1 }, 1, 0],
    ["right", { eyeLookInLeft: 1, eyeLookOutRight: 1 }, -1, 0],
    ["up", { eyeLookUpLeft: 1, eyeLookUpRight: 1 }, 0, 1],
    ["down", { eyeLookDownLeft: 1, eyeLookDownRight: 1 }, 0, -1],
  ];
  for (const [label, blendshapes, horizontal, vertical] of cases) {
    const gaze = mapEyeGaze(blendshapes);
    assert.equal(gaze.horizontal, horizontal, label);
    assert.equal(gaze.vertical, vertical, label);
  }
});

test("diagonal gaze retains independent horizontal and vertical eye signals", () => {
  const directions = [
    ["up-left", { eyeLookOutLeft: 1, eyeLookInRight: 1, eyeLookUpLeft: 1, eyeLookUpRight: 1 }, 1, 1],
    ["up-right", { eyeLookInLeft: 1, eyeLookOutRight: 1, eyeLookUpLeft: 1, eyeLookUpRight: 1 }, -1, 1],
    ["down-left", { eyeLookOutLeft: 1, eyeLookInRight: 1, eyeLookDownLeft: 1, eyeLookDownRight: 1 }, 1, -1],
    ["down-right", { eyeLookInLeft: 1, eyeLookOutRight: 1, eyeLookDownLeft: 1, eyeLookDownRight: 1 }, -1, -1],
  ];
  for (const [label, blendshapes, horizontal, vertical] of directions) {
    const gaze = mapEyeGaze(blendshapes);
    assert.deepEqual([gaze.horizontal, gaze.vertical], [horizontal, vertical], label);
  }

  const asymmetric = mapEyeGaze({ eyeLookOutLeft: 0.9, eyeLookUpRight: 0.7 });
  assert.deepEqual(asymmetric.left, { horizontal: 0.9, vertical: 0 });
  assert.deepEqual(asymmetric.right, { horizontal: 0, vertical: 0.7 });
});

test("VRM LookAt angles use rig range maps and the correct gaze signs", () => {
  const applier = {
    rangeMapHorizontalInner: { inputMaxValue: 25 },
    rangeMapHorizontalOuter: { inputMaxValue: 35 },
    rangeMapVerticalDown: { inputMaxValue: 20 },
    rangeMapVerticalUp: { inputMaxValue: 30 },
  };
  assert.deepEqual(vrmLookAtAngles({ horizontal: 0.5, vertical: 0.5 }, applier), { yaw: 17.5, pitch: -15 });
  assert.deepEqual(vrmLookAtAngles({ horizontal: -1, vertical: -1 }, applier), { yaw: -25, pitch: 20 });
  assert.equal(gazeControlMethod(true, true, ["lookLeft"]), "VRM LookAt");
  assert.equal(gazeControlMethod(true, false, ["lookLeft"]), "VRM LookAt");
  assert.equal(gazeControlMethod(false, true, ["eyeLookUpRight"]), "Expressions");
  assert.equal(gazeControlMethod(false, false, []), "Unavailable");
});

test("expression fallback supports independent eye expressions and can be disabled for native LookAt", () => {
  const blendshapes = { eyeLookOutLeft: 0.8, eyeLookUpRight: 0.6 };
  assert.deepEqual(
    mapExpressions(blendshapes, ["eyeLookOutLeft", "eyeLookUpRight"]),
    { eyeLookOutLeft: 0.8, eyeLookUpRight: 0.6 },
  );
  assert.deepEqual(
    mapExpressions(blendshapes, ["lookLeft", "eyeLookOutLeft"], null, { includeEyeGaze: false }),
    {},
  );
});

test("eye gaze dead zone, tracking loss, and reacquisition smooth back through centre", () => {
  const target = mapEyeGaze({ eyeLookOutLeft: 1, eyeLookInRight: 1, eyeLookUpLeft: 1, eyeLookUpRight: 1 });
  const acquired = smoothEyeGaze(smoothEyeGaze(), target, 0.1);
  assert.ok(acquired.horizontal > 0 && acquired.vertical > 0);
  assert.ok(acquired.horizontal < 1 && acquired.vertical < 1);
  const centred = smoothEyeGaze(acquired, mapEyeGaze(), 0.1);
  for (const axis of ["horizontal", "vertical", "yaw", "pitch"]) {
    assert.ok(Math.abs(centred[axis] - acquired[axis === "yaw" ? "horizontal" : axis === "pitch" ? "vertical" : axis] * Math.exp(-1.8)) < 1e-12);
  }
  for (const eye of ["left", "right"]) {
    for (const axis of ["horizontal", "vertical"]) {
      assert.ok(Math.abs(centred[eye][axis] - acquired[eye][axis] * Math.exp(-1.8)) < 1e-12);
    }
  }
  const lost = smoothEyeGaze(acquired, mapEyeGaze(), 1);
  assert.ok(Math.abs(lost.horizontal) < 1e-7);
  const reacquired = smoothEyeGaze(lost, target, 0.01);
  assert.ok(reacquired.horizontal > 0 && reacquired.horizontal < 0.3);
  const withinDeadZone = smoothEyeGaze(smoothEyeGaze(), mapEyeGaze({ eyeLookOutLeft: 0.03 }), 0.1);
  assert.equal(withinDeadZone.horizontal, 0);
});

test("mouth movement uses available VRM presets and custom expression names", () => {
  const blendshapes = {
    jawOpen: 0.6,
    mouthFunnel: 0.4,
    mouthPucker: 0.2,
    mouthStretchLeft: 0.3,
    mouthStretchRight: 0.5,
    mouthSmileLeft: 0.8,
    mouthSmileRight: 0.6,
  };
  const preset = mapExpressions(blendshapes, ["aa", "oh", "ou", "ee", "Fcl_ALL_Joy"]);
  assert.ok(Math.abs(preset.aa - 0.492) < 1e-12);
  assert.equal(preset.oh, undefined);
  assert.equal(preset.ou, undefined);
  assert.equal(preset.ee, undefined);
  assert.ok(preset.Fcl_ALL_Joy > 0);
  const custom = mapExpressions(blendshapes, ["mouthOpen", "mouthFunnel", "mouthPucker", "smile"]);
  assert.ok(Math.abs(custom.mouthOpen - 0.492) < 1e-12);
  assert.deepEqual({ funnel: custom.mouthFunnel, pucker: custom.mouthPucker }, { funnel: 0.4, pucker: undefined });
  assert.ok(custom.smile > 0 && custom.smile < 0.7);
});

test("facial expression thresholds identify neutral, happy, sad, angry, and surprised", () => {
  assert.deepEqual(analyzeFacialSignals({}).expression, "neutral");
  assert.equal(analyzeFacialSignals({ mouthSmileLeft: 0.82, mouthSmileRight: 0.78 }).expression, "happy");
  assert.equal(analyzeFacialSignals({ mouthFrownLeft: 0.78, mouthFrownRight: 0.72 }).expression, "sad");
  assert.equal(analyzeFacialSignals({ browDownLeft: 0.9, browDownRight: 0.88, eyeSquintLeft: 0.7 }).expression, "angry");
  assert.equal(analyzeFacialSignals({ eyeWideLeft: 0.9, eyeWideRight: 0.88, browInnerUp: 0.82 }).expression, "surprised");
  assert.equal(analyzeFacialSignals({ mouthSmileLeft: 0.5, mouthSmileRight: 0.5 }, { ...EXPRESSION_THRESHOLDS, happy: 0.7 }).expression, "neutral");
});

test("confusion, brows, and cheek movement map when the VRM exposes matching expressions", () => {
  const confusion = analyzeFacialSignals({ browDownLeft: 0.9, browDownRight: 0.05, eyeSquintLeft: 0.8 });
  assert.equal(confusion.expression, "confused");
  const mapped = mapExpressions({
    browInnerUp: 0.7,
    browOuterUpLeft: 0.5,
    browDownRight: 0.4,
    cheekSquintLeft: 0.6,
    cheekSquintRight: 0.3,
    cheekPuffLeft: 0.8,
  }, ["browInnerUp", "browOuterUpLeft", "browDownRight", "cheekSquintLeft", "cheekSquintRight", "cheekPuff"]);
  assert.deepEqual(mapped, {
    cheekSquintLeft: 0.6,
    cheekSquintRight: 0.3,
    cheekPuff: 0.4,
    browInnerUp: 0.7,
    browOuterUpLeft: 0.5,
    browDownRight: 0.4,
  });
});

test("emotion and viseme transitions remain exclusive and support VRM aliases", () => {
  const emotion = mapExpressions({ mouthFrownLeft: 0.9, mouthFrownRight: 0.85 }, ["Fcl_ALL_Sorrow", "Fcl_ALL_Joy", "Fcl_ALL_Anger"]);
  assert.ok(emotion.Fcl_ALL_Sorrow > 0);
  assert.equal(emotion.Fcl_ALL_Joy, 0);
  assert.equal(emotion.Fcl_ALL_Anger, 0);
  const speech = mapExpressions({ jawOpen: 0.82, mouthFunnel: 0.05, mouthPucker: 0.03 }, ["viseme_aa", "viseme_oh", "viseme_ou"]);
  assert.ok(speech.viseme_aa > 0);
  assert.equal(speech.viseme_oh, undefined);
  assert.equal(speech.viseme_ou, undefined);
  const closed = mapExpressions({ jawOpen: 0.01 }, ["viseme_aa", "viseme_oh"]);
  assert.deepEqual(closed, {});
});

test("mouth opening and closing signal webcam movement without claiming phoneme sync", () => {
  const open = analyzeFacialSignals({ jawOpen: 0.75, mouthClose: 0.1 });
  const closed = analyzeFacialSignals({ jawOpen: 0.02, mouthClose: 0.95 });
  assert.ok(open.mouth.mouthOpen > 0.7);
  assert.equal(open.lipSyncStatus, "Mouth moving · webcam");
  assert.ok(closed.mouth.mouthOpen < 0.02);
  assert.equal(closed.lipSyncStatus, "Mouth closed · webcam");
  assert.equal(open.mouth.movement, open.mouth.mouthOpen);
});

test("loss returns facial outputs to neutral and reacquisition rebuilds them", () => {
  const live = normalizeTrackingEnvelope({ tracking: validMessage({ blendshapes: { mouthSmileLeft: 0.8, mouthSmileRight: 0.8 } }) }, 9100);
  assert.equal(analyzeFacialSignals(live.blendshapes).expression, "happy");
  const lost = normalizeTrackingEnvelope({ tracking: validMessage({ face_detected: false }) }, 9100);
  assert.equal(analyzeFacialSignals(lost.blendshapes).expression, "neutral");
  assert.deepEqual(mapExpressions(lost.blendshapes, ["happy", "aa", "blinkLeft"]), { blinkLeft: 0, happy: 0 });
  const reacquired = normalizeTrackingEnvelope({ tracking: validMessage({ sequence: 9, blendshapes: { mouthSmileLeft: 0.75, mouthSmileRight: 0.8 } }) }, 9100);
  assert.equal(analyzeFacialSignals(reacquired.blendshapes).expression, "happy");
});

test("invalid VRM filename and invalid GLB headers are rejected", () => {
  const makeGlb = (document) => {
    const json = new TextEncoder().encode(JSON.stringify(document));
    const paddedLength = Math.ceil(json.length / 4) * 4;
    const glb = new ArrayBuffer(20 + paddedLength);
    const bytes = new Uint8Array(glb);
    const view = new DataView(glb);
    bytes.set([0x67, 0x6c, 0x54, 0x46]);
    view.setUint32(4, 2, true);
    view.setUint32(8, glb.byteLength, true);
    view.setUint32(12, paddedLength, true);
    view.setUint32(16, 0x4e4f534a, true);
    bytes.fill(0x20, 20, 20 + paddedLength);
    bytes.set(json, 20);
    return glb;
  };
  const valid = makeGlb({ asset: { version: "2.0" }, buffers: [{ byteLength: 0 }] });
  assert.equal(validateVrmFileHeader("local.vrm", valid), true);
  assert.throws(() => validateVrmFileHeader("avatar.glb", valid), /\.vrm/);
  assert.throws(() => validateVrmFileHeader("broken.vrm", new Uint8Array([1, 2, 3])), /too small/);
  assert.throws(() => validateVrmFileHeader("broken.vrm", new ArrayBuffer(20)), /Invalid VRM container/);
  assert.throws(() => validateVrmFileHeader("remote.vrm", makeGlb({ asset: { version: "2.0" }, images: [{ uri: "https://example.invalid/avatar.png" }] })), /external resource URLs/);
});

test("animation smoothing moves toward target without overshoot", () => {
  const next = smoothToward(0, 1, 1 / 60, 12);
  assert.ok(next > 0 && next < 1);
});

test("head pose reports and maps pitch, yaw, and roll on their semantic axes", () => {
  const neutral = new THREE.Quaternion();
  const base = new THREE.Quaternion();
  const cases = [
    ["look up/down pitch", "pitch", "x"],
    ["look left/right yaw", "yaw", "y"],
    ["head tilt roll", "roll", "z"],
  ];

  for (const [label, component, axis] of cases) {
    for (const angle of [-0.42, 0.42]) {
      const values = { x: 0, y: 0, z: 0 };
      values[axis] = angle;
      const euler = new THREE.Euler(values.x, values.y, values.z, "YXZ");
      const observed = new THREE.Quaternion().setFromEuler(euler);
      const mapped = mapHeadRotation(observed, neutral, base);
      const angles = headPoseAngles(observed, neutral);
      assert.ok(Math.abs(angles[component] - angle) < 1e-8, label);
      const mappedEuler = new THREE.Euler().setFromQuaternion(mapped, "YXZ");
      assert.ok(Math.abs(mappedEuler[axis] + euler[axis]) < 1e-8, `${label} maps with avatar correction`);
    }
  }
});

test("head pose mapping preserves neutral position and diagonal rotation proportions", () => {
  const neutral = new THREE.Quaternion();
  const base = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.12, -0.08, 0.04));
  assert.ok(mapHeadRotation(neutral, neutral, base).angleTo(base) < 1e-7);

  const observed = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.31, -0.24, 0.17, "YXZ"));
  const mapped = mapHeadRotation(observed, neutral, base);
  const expected = base.clone().multiply(observed.clone().invert());
  assert.ok(mapped.angleTo(expected) < 1e-7);
  assert.ok(Math.abs(mapped.angleTo(base) - observed.angleTo(neutral)) < 1e-10);
});

test("head neutral, diagonal pose, tracking loss, and reacquisition are stable", () => {
  const base = new THREE.Quaternion();
  const neutral = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.15, -0.08, 0.04, "YXZ"));
  assert.ok(mapHeadRotation(neutral, neutral, base).angleTo(base) < 1e-8);
  const relative = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.2, -0.25, 0.12, "YXZ"));
  const diagonal = relative.clone().multiply(neutral);
  const angles = headPoseAngles(diagonal, neutral);
  assert.ok(Math.abs(angles.pitch) > 0.05 && Math.abs(angles.yaw) > 0.05 && Math.abs(angles.roll) > 0.02);
  const lost = normalizeTrackingEnvelope({ tracking: validMessage({ face_detected: false }) }, 9100);
  assert.equal(lost.faceDetected, false);
  const lostBlink = updateBlinkState(lost.blendshapes, { left: true, right: true });
  assert.deepEqual(lostBlink.closed, { left: false, right: false });
  const reacquired = normalizeTrackingEnvelope({ tracking: validMessage({ sequence: 10 }) }, 9100);
  assert.equal(reacquired.faceDetected, true);
  const reacquiredNeutral = new THREE.Quaternion();
  assert.ok(mapHeadRotation(reacquiredNeutral, reacquiredNeutral, base).angleTo(base) < 1e-8);
});
