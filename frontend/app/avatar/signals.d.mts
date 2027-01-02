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
  tracking: {
    blendshapes?: Record<string, number>;
    facial?: { expression?: string; expression_weight?: number; mouth?: { visemes?: Record<string, number> } };
  },
  availableNames: string[],
  blinkValues?: { left: number; right: number },
  gaze?: AvatarGaze,
): Record<string, number>;
export function isTrackingFresh(tracking: { face_detected?: boolean; generated_unix_ms?: number }, nowMs?: number, maxAgeMs?: number): boolean;
export function faceDetectionState(
  tracking: { face_detected?: boolean; generated_unix_ms?: number; capture_unix_ms?: number } | null,
  runtime: { active?: boolean; state?: string },
  nowMs?: number,
  maxAgeMs?: number,
): "detected" | "no-face" | "waiting" | "stale" | "stopped" | "reconnecting" | "unavailable";
