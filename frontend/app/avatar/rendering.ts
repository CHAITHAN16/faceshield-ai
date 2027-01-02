import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRM, VRMUtils } from "@pixiv/three-vrm";
import { gazeLookAtAngles, isTrackingFresh, mapAvatarExpressions, smoothToward, updateBlinkState } from "./signals.mjs";
import type { AvatarGaze } from "./signals.mjs";
import { HeadPoseCalibration, mapHeadRotation, matrixFromRowMajor } from "./head-pose";
import { readLocalVrm } from "./vrm-file";

export type AvatarTracking = {
  generated_unix_ms: number;
  capture_unix_ms: number;
  face_detected: boolean;
  blendshapes: Record<string, number>;
  head_transform: number[] | null;
  face_position: { x: number; y: number };
  gaze: AvatarGaze;
  facial: { expression?: string; expression_weight?: number; lip_sync_status?: string; mouth?: { mouth_open?: number; visemes?: Record<string, number> } };
  inference_ms: number;
  capture_fps: number;
};

export type RenderMetrics = {
  fps: number;
  render_ms: number;
  inference_ms: number;
  capture_fps: number;
  state_age_ms: number | null;
  capture_to_render_ms: number | null;
};

export type AvatarModelInfo = {
  name: string;
  bones: string[];
  expressions: string[];
  gaze_method: string;
};

type Loaded = {
  avatar: VRM;
  expressions: NonNullable<VRM["expressionManager"]>;
  head: THREE.Object3D | null;
  base: THREE.Quaternion;
  calibration: HeadPoseCalibration;
};

export class AvatarSceneRenderer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.05, 40);
  private root = new THREE.Group();
  private diagnostic: THREE.Mesh;
  private loaded: Loaded | null = null;
  private tracking: AvatarTracking | null = null;
  private blink = { left: false, right: false };
  private expressionWeights = new Map<string, number>();
  private gaze = { horizontal: 0, vertical: 0, left: { horizontal: 0, vertical: 0 }, right: { horizontal: 0, vertical: 0 } };
  private raf = 0;
  private previousFrame = 0;
  private metricStarted = 0;
  private metricFrames = 0;
  private lastMetrics: RenderMetrics = { fps: 0, render_ms: 0, inference_ms: 0, capture_fps: 0, state_age_ms: null, capture_to_render_ms: null };
  private onMetrics: (value: RenderMetrics) => void;
  private onModel: (value: AvatarModelInfo | null) => void;
  private onError: (value: string) => void;

  constructor(
    canvas: HTMLCanvasElement,
    onMetrics: (value: RenderMetrics) => void,
    onModel: (value: AvatarModelInfo | null) => void,
    onError: (value: string) => void,
  ) {
    this.onMetrics = onMetrics;
    this.onModel = onModel;
    this.onError = onError;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.scene.background = new THREE.Color("#10151f");
    this.camera.position.set(0, 1.15, 3.8);
    this.camera.lookAt(0, 1, 0);
    this.scene.add(new THREE.HemisphereLight(0xdceaff, 0x293247, 2));
    const key = new THREE.DirectionalLight(0xffe5c5, 2.2);
    key.position.set(-2.5, 4, 3);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x85aaff, 0.8);
    fill.position.set(2, 2, -2);
    this.scene.add(fill);
    this.scene.add(this.root);
    this.diagnostic = new THREE.Mesh(
      new THREE.BoxGeometry(0.8, 0.8, 0.8),
      new THREE.MeshStandardMaterial({ color: 0x75b9ff, metalness: 0.15, roughness: 0.28 }),
    );
    this.diagnostic.position.y = 1;
    this.scene.add(this.diagnostic);
    this.resize();
    this.raf = requestAnimationFrame(this.animate);
  }

  setTracking(value: AvatarTracking | null) {
    this.tracking = value;
  }

  resize() {
    const canvas = this.renderer.domElement;
    const parent = canvas.parentElement;
    if (!parent) return;
    const width = Math.max(1, parent.clientWidth);
    const height = Math.max(1, parent.clientHeight);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  async loadAvatar(file: File): Promise<AvatarModelInfo> {
    this.onError("");
    const bytes = await readLocalVrm(file);
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await new Promise<{ userData: { vrm?: VRM } }>((resolve, reject) => loader.parse(bytes, "", resolve, reject));
    const avatar = gltf.userData.vrm;
    if (!avatar?.scene || !avatar.expressionManager) throw new Error("This file does not contain a usable VRM avatar.");
    VRMUtils.rotateVRM0(avatar);
    const bounds = new THREE.Box3().setFromObject(avatar.scene);
    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());
    const scale = size.y > 0 ? Math.min(2.2 / size.y, 4) : 1;
    avatar.scene.scale.setScalar(scale);
    avatar.scene.position.set(-center.x * scale, -bounds.min.y * scale, -center.z * scale);
    if (this.loaded) {
      this.root.remove(this.loaded.avatar.scene);
      VRMUtils.deepDispose(this.loaded.avatar.scene);
    }
    this.scene.remove(this.diagnostic);
    this.diagnostic.geometry.dispose();
    (this.diagnostic.material as THREE.Material).dispose();
    this.root.add(avatar.scene);
    const head = avatar.humanoid?.getNormalizedBoneNode("head") ?? null;
    this.loaded = {
      avatar,
      expressions: avatar.expressionManager,
      head,
      base: head?.quaternion.clone() ?? new THREE.Quaternion(),
      calibration: new HeadPoseCalibration(),
    };
    this.expressionWeights = new Map(avatar.expressionManager.expressions.map((item) => [item.expressionName, 0]));
    this.blink = { left: false, right: false };
    this.gaze = { horizontal: 0, vertical: 0, left: { horizontal: 0, vertical: 0 }, right: { horizontal: 0, vertical: 0 } };
    const bones = Object.keys(avatar.humanoid?.normalizedHumanBones ?? {});
    const expressions = avatar.expressionManager.expressions.map((item) => item.expressionName);
    const gazeMethod = avatar.lookAt ? "VRM LookAt" : expressions.some((name) => /look(left|right|up|down)|eyeLook/i.test(name)) ? "VRM expressions" : "Unavailable";
    const info = { name: file.name, bones, expressions, gaze_method: gazeMethod };
    this.onModel(info);
    if (!head) this.onError("Avatar loaded without a normalized head bone. Facial expressions can still animate.");
    return info;
  }

  getMetrics() {
    return this.lastMetrics;
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    if (this.loaded) {
      this.root.remove(this.loaded.avatar.scene);
      VRMUtils.deepDispose(this.loaded.avatar.scene);
      this.loaded = null;
    }
    this.diagnostic.geometry.dispose();
    (this.diagnostic.material as THREE.Material).dispose();
    this.renderer.dispose();
  }

  private animate = (now: number) => {
    this.raf = requestAnimationFrame(this.animate);
    const delta = this.previousFrame ? Math.min(0.1, (now - this.previousFrame) / 1000) : 0;
    this.previousFrame = now;
    const started = performance.now();
    this.updateAvatar(delta);
    this.renderer.render(this.scene, this.camera);
    this.metricFrames += 1;
    if (!this.metricStarted) this.metricStarted = now;
    if (now - this.metricStarted >= 500) {
      const tracking = this.tracking;
      const fresh = tracking && isTrackingFresh(tracking);
      this.lastMetrics = {
        fps: this.metricFrames * 1000 / (now - this.metricStarted),
        render_ms: performance.now() - started,
        inference_ms: fresh ? tracking.inference_ms : 0,
        capture_fps: fresh ? tracking.capture_fps : 0,
        state_age_ms: tracking ? Math.max(0, Date.now() - tracking.generated_unix_ms) : null,
        capture_to_render_ms: fresh ? Math.max(0, Date.now() - tracking.capture_unix_ms) : null,
      };
      this.onMetrics(this.lastMetrics);
      this.metricStarted = now;
      this.metricFrames = 0;
    }
  };

  private updateAvatar(delta: number) {
    const loaded = this.loaded;
    if (!loaded) return;
    const tracking = this.tracking;
    const face = tracking && isTrackingFresh(tracking) ? tracking : null;
    const positionX = face ? (face.face_position.x - 0.5) * 0.72 : 0;
    const positionY = face ? (0.5 - face.face_position.y) * 0.48 : 0;
    this.root.position.x = smoothToward(this.root.position.x, positionX, delta);
    this.root.position.y = smoothToward(this.root.position.y, positionY, delta);
    if (loaded.head) {
      let target = loaded.base;
      const matrix = face?.head_transform ? matrixFromRowMajor(face.head_transform) : null;
      let rotation: THREE.Quaternion | null = null;
      if (matrix) {
        const position = new THREE.Vector3();
        rotation = new THREE.Quaternion();
        const scale = new THREE.Vector3();
        matrix.decompose(position, rotation, scale);
      }
      const neutral = loaded.calibration.observe(rotation);
      if (rotation && neutral) target = mapHeadRotation(rotation, neutral, loaded.base);
      loaded.head.quaternion.slerp(target, 1 - Math.exp(-12 * delta));
    }
    const rawGaze = face?.gaze ?? { horizontal: 0, vertical: 0, left: { horizontal: 0, vertical: 0 }, right: { horizontal: 0, vertical: 0 } };
    const deadZone = (value: number) => Math.abs(value) <= 0.06 ? 0 : Math.sign(value) * (Math.abs(value) - 0.06) / 0.94;
    this.gaze = {
      horizontal: smoothToward(this.gaze.horizontal, deadZone(rawGaze.horizontal), delta, 18),
      vertical: smoothToward(this.gaze.vertical, deadZone(rawGaze.vertical), delta, 18),
      left: {
        horizontal: smoothToward(this.gaze.left.horizontal, deadZone(rawGaze.left?.horizontal ?? 0), delta, 18),
        vertical: smoothToward(this.gaze.left.vertical, deadZone(rawGaze.left?.vertical ?? 0), delta, 18),
      },
      right: {
        horizontal: smoothToward(this.gaze.right.horizontal, deadZone(rawGaze.right?.horizontal ?? 0), delta, 18),
        vertical: smoothToward(this.gaze.right.vertical, deadZone(rawGaze.right?.vertical ?? 0), delta, 18),
      },
    };
    const hasGazeExpressions = loaded.expressions.expressions.some((item) => /look(left|right|up|down)|eyeLook/i.test(item.expressionName));
    const useLookAt = Boolean(loaded.avatar.lookAt);
    if (loaded.avatar.lookAt && useLookAt) {
      const angles = gazeLookAtAngles(this.gaze, loaded.avatar.lookAt.applier);
      loaded.avatar.lookAt.autoUpdate = false;
      loaded.avatar.lookAt.yaw = angles.yaw;
      loaded.avatar.lookAt.pitch = angles.pitch;
    }
    const blink = updateBlinkState(face?.blendshapes ?? {}, this.blink);
    this.blink = blink.closed;
    const targets = mapAvatarExpressions(face ?? { blendshapes: {}, facial: { expression: "neutral" } },
      [...this.expressionWeights.keys()], blink.applied, useLookAt || !hasGazeExpressions ? undefined : this.gaze);
    for (const name of this.expressionWeights.keys()) {
      const current = this.expressionWeights.get(name) ?? 0;
      const target = targets[name] ?? 0;
      const sharpness = /blink/i.test(name) ? 30 : 16;
      const next = smoothToward(current, target, delta, sharpness);
      this.expressionWeights.set(name, next);
      loaded.expressions.setValue(name, next);
    }
    loaded.avatar.update(delta);
  }
}
