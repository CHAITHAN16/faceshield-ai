import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { HeadPoseCalibration, mapHeadRotation, matrixFromRowMajor } from "../app/avatar/head-pose.ts";

function assertSameRotation(actual, expected, tolerance = 1e-7) {
  assert.ok(1 - Math.abs(actual.dot(expected)) <= tolerance, `expected ${expected.toArray()}, got ${actual.toArray()}`);
}

test("row-major MediaPipe matrix becomes the expected Three.js rotation", () => {
  const expected = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.35);
  const matrix = new THREE.Matrix4().makeRotationFromQuaternion(expected);
  const e = matrix.elements;
  const rowMajor = [e[0], e[4], e[8], e[12], e[1], e[5], e[9], e[13], e[2], e[6], e[10], e[14], e[3], e[7], e[11], e[15]];
  const decoded = matrixFromRowMajor(rowMajor);
  assert.ok(decoded);
  const rotation = new THREE.Quaternion();
  decoded.decompose(new THREE.Vector3(), rotation, new THREE.Vector3());
  assertSameRotation(rotation, expected);
});

test("head yaw, pitch, and roll preserve the calibrated positive directions", () => {
  const neutral = new THREE.Quaternion();
  const base = new THREE.Quaternion();
  const axes = [
    [new THREE.Vector3(0, 1, 0), "yaw"],
    [new THREE.Vector3(1, 0, 0), "pitch"],
    [new THREE.Vector3(0, 0, 1), "roll"],
  ];
  for (const [axis] of axes) {
    const observed = new THREE.Quaternion().setFromAxisAngle(axis, 0.3);
    const result = mapHeadRotation(observed, neutral, base);
    assertSameRotation(result, observed);
  }
});

test("head delta is neutral-local and applied after the VRM rest rotation", () => {
  const neutral = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.18, 0.27, 0.08, "YXZ"));
  const delta = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.12, -0.22, 0.16, "YXZ"));
  const base = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.05, Math.PI, 0, "YXZ"));
  const observed = neutral.clone().multiply(delta);
  assertSameRotation(mapHeadRotation(observed, neutral, base), base.clone().multiply(delta));
});

test("head rotation clamps each axis to the configured limit", () => {
  const observed = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), 1.1);
  const result = mapHeadRotation(observed, new THREE.Quaternion(), new THREE.Quaternion());
  const angle = new THREE.Euler().setFromQuaternion(result, "YXZ").y;
  assert.ok(Math.abs(angle - 0.62) < 1e-7);
});

test("neutral calibration averages samples, resets incomplete calibration on loss, and survives reacquisition", () => {
  const calibration = new HeadPoseCalibration(4);
  const neutral = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.08, -0.2, 0.03, "YXZ"));
  assert.equal(calibration.observe(neutral), null);
  assert.equal(calibration.observe(neutral), null);
  assert.equal(calibration.observe(null), null);
  assert.equal(calibration.observe(neutral), null);
  assert.equal(calibration.observe(neutral), null);
  assert.equal(calibration.observe(neutral), null);
  const calibrated = calibration.observe(neutral);
  assert.ok(calibrated);
  assertSameRotation(calibrated, neutral);

  assertSameRotation(calibration.observe(null), neutral);
  const reacquiredDelta = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.12, 0.25, 0.09, "YXZ"));
  const reacquired = neutral.clone().multiply(reacquiredDelta);
  assertSameRotation(mapHeadRotation(reacquired, calibration.observe(reacquired), new THREE.Quaternion()), reacquiredDelta);
});
