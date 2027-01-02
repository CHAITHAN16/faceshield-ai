export type AvatarGaze = {
  horizontal: number;
  vertical: number;
  left?: { horizontal: number; vertical: number };
  right?: { horizontal: number; vertical: number };
};

export function smoothToward(current: number, target: number, deltaSeconds: number, sharpness?: number): number;
export function updateBlinkState(blendshapes?: Record<string, number>, previous?: { left: boolean; right: boolean }): {
  closed: { left: boolean; right: boolean };
  applied: { left: number; right: number };
  raw: { left: number; right: number };
};
export function gazeLookAtAngles(gaze: AvatarGaze, applier?: unknown): { yaw: number; pitch: number };
export function mapAvatarExpressions(
  tracking: Record<string, any>,
  availableNames: string[],
  blinkValues?: { left: number; right: number },
  gaze?: AvatarGaze,
): Record<string, number>;
export function isTrackingFresh(tracking: Record<string, any>, nowMs?: number, maxAgeMs?: number): boolean;
