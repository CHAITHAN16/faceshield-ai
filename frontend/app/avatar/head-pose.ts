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
  // MediaPipe supplies canonical-face → observed-face rotations. Express the
  // change in the calibrated face's local frame before applying it to the VRM
  // bone's rest orientation. Inverting this delta reverses all head directions.
  const relative = neutral.clone().invert().multiply(observed).normalize();
  const angles = new THREE.Euler().setFromQuaternion(relative, "YXZ");
  const mapped = new THREE.Quaternion().setFromEuler(new THREE.Euler(
    clampAngle(angles.x), clampAngle(angles.y), clampAngle(angles.z), "YXZ",
  ));
  return base.clone().multiply(mapped).normalize();
}

/** Average a short neutral-pose sample and retain it across tracking gaps. */
export class HeadPoseCalibration {
  private samples: THREE.Quaternion[] = [];
  private neutral: THREE.Quaternion | null = null;

  constructor(private readonly sampleCount = 8) {
    if (!Number.isInteger(sampleCount) || sampleCount < 1) {
      throw new RangeError("Head-pose calibration sample count must be a positive integer.");
    }
  }

  observe(rotation: THREE.Quaternion | null): THREE.Quaternion | null {
    if (this.neutral) return this.neutral.clone();
    if (!rotation) {
      this.samples = [];
      return null;
    }

    const sample = rotation.clone().normalize();
    const reference = this.samples[0];
    if (reference && reference.dot(sample) < 0) {
      sample.set(-sample.x, -sample.y, -sample.z, -sample.w);
    }
    this.samples.push(sample);
    if (this.samples.length < this.sampleCount) return null;

    const sum = new THREE.Quaternion(0, 0, 0, 0);
    for (const value of this.samples) {
      sum.x += value.x;
      sum.y += value.y;
      sum.z += value.z;
      sum.w += value.w;
    }
    this.neutral = sum.normalize();
    this.samples = [];
    return this.neutral.clone();
  }
}
