"use client";

import { useState } from "react";
import { api, userFacingApiError } from "../lib/api";

type ImageAnalysisResponse = {
  success: boolean;
  prediction: "potentially_real" | "potentially_manipulated" | "uncertain";
  raw_model_score: number | null;
  score_interpretation: string;
  score_aggregation: string;
  thresholds: { potentially_real_max: number; potentially_manipulated_min: number };
  face_count: number;
  face_scores: number[];
  model: { name: string; version: string };
  processing_time_seconds: number;
  message: string;
};

const LABELS: Record<ImageAnalysisResponse["prediction"], string> = {
  potentially_real: "Potentially real",
  potentially_manipulated: "Potentially manipulated",
  uncertain: "Uncertain",
};

export function ImageAnalysis({ file }: { file: File | null }) {
  const [result, setResult] = useState<ImageAnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function analyze() {
    if (!file || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await api.upload<ImageAnalysisResponse>("/api/image/analyze", file));
    } catch (cause) {
      setError(userFacingApiError(cause, "Image analysis failed. Please try again."));
    } finally {
      setLoading(false);
    }
  }

  return <section className="image-analysis" aria-labelledby="image-analysis-title">
    <div className="image-analysis-heading">
      <div><span className="eyebrow">IMAGE MANIPULATION CHECK</span><h3 id="image-analysis-title">Analyse for facial manipulation</h3><p>This model evaluates detected face crops. It does not detect every AI-generated image.</p></div>
      <button className="model-refresh" type="button" onClick={() => void analyze()} disabled={!file || loading}>
        {loading ? "Analysing on CPU…" : result ? "Analyse again" : "Analyse image"}
      </button>
    </div>
    {error && <p className="model-readiness-warning" role="alert">{error}</p>}
    {result && <div className="image-analysis-result" role="status">
      <div className="image-analysis-summary"><span>Assessment</span><strong>{LABELS[result.prediction]}</strong><span>Raw model score</span><strong>{result.raw_model_score === null ? "Not available" : result.raw_model_score.toFixed(4)}</strong><span>Faces analysed</span><strong>{result.face_count}</strong><span>CPU processing time</span><strong>{result.processing_time_seconds.toFixed(2)} s</strong></div>
      <p>{result.message}</p>
      <small>{result.score_interpretation} Decision bands: potentially real ≤ {result.thresholds.potentially_real_max.toFixed(2)}; potentially manipulated ≥ {result.thresholds.potentially_manipulated_min.toFixed(2)}; between them is uncertain.</small>
      <small>Image score: {result.score_aggregation}</small>
      {result.face_scores.length > 1 && <small>Per-face fake-class scores: {result.face_scores.map((score, index) => `Face ${index + 1}: ${score.toFixed(4)}`).join(" · ")}</small>}
      <small>Model: {result.model.name} · {result.model.version}</small>
    </div>}
  </section>;
}
