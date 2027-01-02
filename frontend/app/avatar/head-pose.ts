import * as THREE from "three";

const MAX_HEAD_ANGLE = 0.62;
const clampAngle = (angle: number) => Math.max(-MAX_HEAD_ANGLE, Math.min(MAX_HEAD_ANGLE, angle));

export function matrixFromRowMajor(values: number[]): THREE.Matrix4 | null {
  if (values.length !== 16 || values.some((value) => !Number.isFinite(value))) return null;
  return new THREE.Matrix4().set(
    values[0], values[1], values[2], values[3],
    values[4], values[5], values[6], values[7],
    values[8], values[9], values[10], values[11],
    values[12], values[13], values[14], values[15],
  );
}

export function mapHeadRotation(
  observed: THREE.Quaternion,
  neutral: THREE.Quaternion,
  base: THREE.Quaternion,
): THREE.Quaternion {
  const relative = observed.clone().multiply(neutral.clone().invert());
  const correction = relative.invert();
  const angles = new THREE.Euler().setFromQuaternion(correction, "YXZ");
  const mapped = new THREE.Quaternion().setFromEuler(new THREE.Euler(
    clampAngle(angles.x), clampAngle(angles.y), clampAngle(angles.z), "YXZ",
  ));
  return base.clone().multiply(mapped);
}
