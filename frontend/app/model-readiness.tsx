import type { ReactNode } from "react";

export type ModelAvailability = "available" | "missing" | "loading" | "error";

export type ModelStatus = {
  id: string;
  name: string;
  available: boolean;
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
    independent_arcface_evaluation: boolean;
  };
};

const MODEL_NAMES = [
  "MediaPipe Face Landmarker",
  "FaceNet InceptionResnetV1 · VGGFace2",
  "InsightFace buffalo_l · ArcFace ResNet50",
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
  const fallbackIds = ["mediapipe_face_landmarker", "facenet_vggface2", "arcface_buffalo_l"];
  const fallbackSources = [
    "Local project model",
    "Configured local Torch model cache",
    "Configured local InsightFace model cache",
  ];
  const fallbackCapabilities = [
    "Face detection and alignment",
    "Protection experiment and FaceNet surrogate evaluation",
    "Independent ArcFace and protection evaluation",
  ];

  return <section className="model-readiness" aria-labelledby="model-readiness-title" aria-live="polite">
    <div className="model-readiness-heading">
      <div>
        <span className="eyebrow">LOCAL MODEL CHECK</span>
        <h3 id="model-readiness-title">Model readiness</h3>
        <p>Protection runs only when its required models are available.</p>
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
            ? `Loaded and ready · ${model?.capabilities.join(" · ")}`
            : `${reason} ${fallbackCapabilities[index]} ${modelStatus === "missing" ? "is unavailable." : ""}`}</p>
        </ModelCard>;
      })}
    </ul>
    {!loading && status && !status.capabilities.protection_experiment && !error &&
      <p className="model-readiness-warning" role="status">The protection experiment is unavailable until MediaPipe, FaceNet, and ArcFace all load successfully.</p>}
    {error && <p className="model-readiness-warning" role="alert">Could not check model readiness: {error}</p>}
  </section>;
}
