import assert from "node:assert/strict";
import test from "node:test";
import { faceDetectionState, gazeLookAtAngles, isTrackingFresh, mapAvatarExpressions, smoothToward, updateBlinkState } from "../app/avatar/signals.mjs";

test("left and right blink signals keep their own hysteresis", () => {
  const first = updateBlinkState({ eyeBlinkLeft: 0.8, eyeBlinkRight: 0.2 });
  assert.deepEqual(first.closed, { left: true, right: false });
  const held = updateBlinkState({ eyeBlinkLeft: 0.4, eyeBlinkRight: 0.5 }, first.closed);
  assert.deepEqual(held.closed, { left: true, right: true });
  const opened = updateBlinkState({ eyeBlinkLeft: 0.2, eyeBlinkRight: 0.2 }, held.closed);
  assert.deepEqual(opened.closed, { left: false, right: false });
});

test("avatar expression mapping supports custom VRM aliases and mouth channels", () => {
  const tracking = {
    blendshapes: { eyeBlinkLeft: 0.9, eyeBlinkRight: 0.1, browInnerUp: 0.3 },
    facial: { expression: "happy", expression_weight: 0.7, mouth: { visemes: { aa: 0.5, oh: 0.3 } } },
  };
  const result = mapAvatarExpressions(tracking, ["EyeBlink_L", "EyeBlink_R", "Fcl_ALL_Joy", "Fcl_MTH_A", "brow_inner_up"]);
  assert.equal(result.EyeBlink_L, 0.9);
  assert.equal(result.EyeBlink_R, 0.1);
  assert.equal(result.Fcl_ALL_Joy, 0.7);
  assert.equal(result.Fcl_MTH_A, 0.5);
  assert.equal(result.brow_inner_up, 0.3);
});

test("generic blink expression uses the stronger eye signal when per-eye controls are absent", () => {
  const result = mapAvatarExpressions({ facial: { expression: "neutral" } }, ["blink", "neutral"], { left: 0.7, right: 0.2 });
  assert.equal(result.blink, 0.7);
  assert.equal(result.neutral, 1);
});

test("gaze maps through VRM look-at range maps and falls back to standard ranges", () => {
  assert.deepEqual(gazeLookAtAngles({ horizontal: 0.5, vertical: -0.25 }, {
    rangeMapHorizontalOuter: { inputMaxValue: 20 },
    rangeMapVerticalDown: { inputMaxValue: 10 },
  }), { yaw: 10, pitch: 2.5 });
  assert.deepEqual(gazeLookAtAngles({ horizontal: -1, vertical: 1 }), { yaw: -30, pitch: -30 });
  assert.deepEqual(gazeLookAtAngles({ horizontal: 1, vertical: 1 }), { yaw: 30, pitch: -30 });
  assert.deepEqual(gazeLookAtAngles({ horizontal: 0, vertical: 0 }), { yaw: 0, pitch: -0 });
});

test("VRM expression gaze fallback keeps subject left/right and up/down signs", () => {
  const result = mapAvatarExpressions(
    { facial: { expression: "neutral" } },
    ["lookLeft", "lookRight", "lookUp", "lookDown", "eyeLookOutLeft", "eyeLookInRight", "eyeLookUpLeft", "eyeLookDownRight"],
    { left: 0, right: 0 },
    { horizontal: 0.8, vertical: -0.6, left: { horizontal: 0.9, vertical: 0.7 }, right: { horizontal: 0.7, vertical: -0.5 } },
  );
  assert.equal(result.lookLeft, 0.8);
  assert.equal(result.lookRight, 0);
  assert.equal(result.lookUp, 0);
  assert.equal(result.lookDown, 0.6);
  assert.equal(result.eyeLookOutLeft, 0.9);
  assert.equal(result.eyeLookInRight, 0.7);
  assert.equal(result.eyeLookUpLeft, 0.7);
  assert.equal(result.eyeLookDownRight, 0.5);
});

test("tracking freshness rejects loss and stale observations", () => {
  assert.equal(isTrackingFresh({ face_detected: true, generated_unix_ms: 900 }, 1000), true);
  assert.equal(isTrackingFresh({ face_detected: true, generated_unix_ms: 1 }, 1000), false);
  assert.equal(isTrackingFresh({ face_detected: false, generated_unix_ms: 1000 }, 1000), false);
  assert.equal(smoothToward(0, 1, 0.1) > 0, true);
});

test("face indicator follows fresh detected and no-face observations", () => {
  const runtime = { active: true, state: "running" };
  assert.equal(faceDetectionState({ face_detected: true, generated_unix_ms: 990, capture_unix_ms: 980 }, runtime, 1000), "detected");
  assert.equal(faceDetectionState({ face_detected: false, generated_unix_ms: 990, capture_unix_ms: 980 }, runtime, 1000), "no-face");
});

test("face indicator handles stopped, restarted, waiting, and stale states", () => {
  const previousFace = { face_detected: true, generated_unix_ms: 990, capture_unix_ms: 980 };
  assert.equal(faceDetectionState(previousFace, { active: false, state: "stopped" }, 1000), "stopped");
  assert.equal(faceDetectionState(previousFace, { active: true, state: "starting" }, 1000), "waiting");
  assert.equal(faceDetectionState({ face_detected: false, generated_unix_ms: 1000, capture_unix_ms: 0 }, { active: true, state: "running" }, 1000), "waiting");
  assert.equal(faceDetectionState({ face_detected: true, generated_unix_ms: 100, capture_unix_ms: 90 }, { active: true, state: "running" }, 1000), "stale");
  assert.equal(faceDetectionState(previousFace, { active: true, state: "reconnecting" }, 1000), "reconnecting");
  assert.equal(faceDetectionState(null, { active: false, state: "error" }, 1000), "unavailable");
});
