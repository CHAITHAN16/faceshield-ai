import type { ReactNode } from "react";

export type ModelAvailability = "available" | "missing" | "loading" | "error";

export type ModelStatus = {
  id: string;
  name: string;
  available: boolean;
  ready?: boolean;
  loaded: boolean;
  file_present: boolean;
  status: Exclude<ModelAvailability, "loading">;
  source: string;
  capabilities: string[];
  reason: string | null;
};

export type ModelReadinessResponse = {
  success: boolean;
  checked_at: string;
  models: ModelStatus[];
  capabilities: {
    face_detection: boolean;
    face_alignment: boolean;
    protection_experiment: boolean;
    independent_auraface_evaluation?: boolean;
    independent_arcface_evaluation: boolean;
    image_deepfake_detection?: boolean;
  };
  summary?: {
    status: "operational" | "degraded";
    available_models: number;
    model_count: number;
  };
};

const MODEL_NAMES = [
  "MediaPipe Face Landmarker",
  "FaceNet InceptionResnetV1 · VGGFace2",
  "AuraFace · 512-dimensional recognition model",
  "DeepfakeBench Xception (FaceForensics++ c23)",
];

export function canRunProtectionExperiment(
  status: ModelReadinessResponse | null,
  loading: boolean,
  error: string,
) {
  return !loading && !error && status?.capabilities.protection_experiment === true;
}

function StatusIndicator({ status }: { status: ModelAvailability }) {
  const labels: Record<ModelAvailability, string> = {
    available: "Available",
    missing: "Missing",
    loading: "Loading",
    error: "Error",
  };
  return <span className={`model-status model-status-${status}`}><i aria-hidden="true" />{labels[status]}</span>;
}

function ModelCard({ children }: { children: ReactNode }) {
  return <li className="model-readiness-item">{children}</li>;
}

export function ModelReadiness({
  status,
  loading,
  error,
  onRefresh,
}: {
  status: ModelReadinessResponse | null;
  loading: boolean;
  error: string;
  onRefresh: () => void;
}) {
  const modelsById = new Map((status?.models ?? []).map((model) => [model.id, model]));
  const fallbackIds = ["mediapipe_face_landmarker", "facenet_vggface2", "auraface", "xception_ffpp_c23"];
  const fallbackSources = [
    "Local project model",
    "Configured local user cache",
    "Configured local Torch model cache",
    "Local project model",
  ];
  const fallbackCapabilities = [
    "Face detection and alignment",
    "Protection experiment and FaceNet surrogate evaluation",
    "Independent AuraFace recognition evaluation and protection evaluation",
    "Image facial manipulation analysis",
  ];

  return <section className="model-readiness" aria-labelledby="model-readiness-title" aria-live="polite">
    <div className="model-readiness-heading">
      <div>
        <span className="eyebrow">LOCAL MODEL CHECK</span>
        <h3 id="model-readiness-title">Model readiness</h3>
        <p>Each capability is available when its required local models are ready.</p>
        {status?.summary && <small className="model-readiness-summary">
          Backend {status.summary.status} · {status.summary.available_models}/{status.summary.model_count} model files available
        </small>}
      </div>
      <button className="model-refresh" type="button" onClick={onRefresh} disabled={loading}>
        {loading ? "Checking…" : "Refresh status"}
      </button>
    </div>

    <ul className="model-readiness-list">
      {MODEL_NAMES.map((name, index) => {
        const model = modelsById.get(fallbackIds[index]);
        const modelStatus: ModelAvailability = loading ? "loading" : error ? "error" : model?.status ?? "error";
        const reason = loading
          ? "Checking the configured local model and runtime."
          : error
            ? error
            : model?.reason ?? "No readiness result was returned for this model.";
        return <ModelCard key={fallbackIds[index]}>
          <div className="model-readiness-name"><strong>{model?.name ?? name}</strong><StatusIndicator status={modelStatus} /></div>
          <small>{model?.source ?? fallbackSources[index]}</small>
          <p>{modelStatus === "available"
            ? `${model?.loaded ? "Loaded and ready" : "Model file available"} · ${model?.capabilities.join(" · ")}`
            : `${reason} ${fallbackCapabilities[index]} ${modelStatus === "missing" ? "is unavailable." : ""}`}</p>
        </ModelCard>;
      })}
    </ul>
    {!loading && status && !status.capabilities.protection_experiment && !error &&
      <p className="model-readiness-warning" role="status">The protection experiment is unavailable until MediaPipe, FaceNet, and ArcFace all load successfully.</p>}
    {!loading && status && !status.capabilities.image_deepfake_detection && !error &&
      <p className="model-readiness-warning" role="status">Image manipulation analysis is unavailable until the Xception checkpoint loads successfully.</p>}
    {error && <p className="model-readiness-warning" role="alert">Could not check model readiness: {error}</p>}
  </section>;
}
