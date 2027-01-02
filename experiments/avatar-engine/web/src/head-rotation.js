import * as THREE from "three";

const MAX_HEAD_ANGLE = 0.62;
const clampAngle = (angle) => Math.max(-MAX_HEAD_ANGLE, Math.min(MAX_HEAD_ANGLE, angle));

/**
 * MediaPipe supplies a canonical-to-observed pose. Compute its world-space
 * delta as observed * inverse(neutral), undo that delta for the avatar, then
 * read pitch/yaw/roll in a fixed YXZ order. Rebuilding from the three semantic
 * axes prevents camera-space quaternion cross terms from driving the wrong
 * VRM axis during diagonal movement.
 */
export function mapHeadRotation(observedRotation, neutralRotation, baseRotation) {
  const relativePose = observedRotation.clone().multiply(neutralRotation.clone().invert());
  const correction = relativePose.invert();
  const angles = new THREE.Euler().setFromQuaternion(correction, "YXZ");
  const mapped = new THREE.Quaternion().setFromEuler(new THREE.Euler(
    clampAngle(angles.x),
    clampAngle(angles.y),
    clampAngle(angles.z),
    "YXZ",
  ));
  return baseRotation.clone().multiply(mapped);
}

/** Relative camera pose in semantic axes, for diagnostics and tests. */
export function headPoseAngles(observedRotation, neutralRotation) {
  const relativePose = observedRotation.clone().multiply(neutralRotation.clone().invert());
  const euler = new THREE.Euler().setFromQuaternion(relativePose, "YXZ");
  return { pitch: euler.x, yaw: euler.y, roll: euler.z };
}
