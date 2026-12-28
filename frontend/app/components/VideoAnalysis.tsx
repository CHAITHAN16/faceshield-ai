"use client";

import { ChangeEvent, useEffect, useMemo, useState } from "react";
import { api, userFacingApiError } from "../lib/api";

const MAX_VIDEO_BYTES = 100 * 1024 * 1024;
const VIDEO_TYPES = ["video/mp4", "video/quicktime", "video/webm"];

type VideoFrame = {
  timestamp_seconds: number;
  status: "analysed" | "no_face" | "skipped" | "failed";
  fake_class_score: number | null;
  face_count?: number;
  prediction?: "potentially_real" | "potentially_manipulated" | "uncertain";
  reason?: string;
};

type VideoAnalysisReport = {
  success: boolean;
  filename: string;
  duration_seconds: number;
  source_resolution: { width: number; height: number };
  processing_resolution: { width: number; height: number };
  codec: string | null;
  total_frames_in_video: number;
  frames_sampled: number;
  frames_successfully_analysed: number;
  frames_without_faces: number;
  frames_failed: number;
  frames_skipped: number;
  frames: VideoFrame[];
  skipped_frames: Array<{ timestamp_seconds: number; reason: string }>;
  failed_frames: Array<{ timestamp_seconds: number; reason: string }>;
  overall_assessment: {
    prediction: "potentially_real" | "potentially_manipulated" | "uncertain";
    raw_model_score: number | null;
    score_interpretation: string;
  };
  score_thresholds: { potentially_real_max: number; potentially_manipulated_min: number };
  aggregation_method: string;
  model: { name: string; version: string };
  processing_time_seconds: number;
};

const ASSESSMENTS: Record<VideoAnalysisReport["overall_assessment"]["prediction"], string> = {
  potentially_real: "Potentially real",
  potentially_manipulated: "Potentially manipulated",
  uncertain: "Uncertain",
};

function formatTimestamp(seconds: number) {
  const wholeSeconds = Math.floor(seconds);
  return `${Math.floor(wholeSeconds / 60)}:${String(wholeSeconds % 60).padStart(2, "0")}`;
}

export function VideoAnalysis() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<VideoAnalysisReport | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const preview = useMemo(() => file ? URL.createObjectURL(file) : "", [file]);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  function acceptFile(candidate?: File) {
    setResult(null);
    setError("");
    if (!candidate) return;
    const extension = candidate.name.split(".").pop()?.toLowerCase();
    const accepted = VIDEO_TYPES.includes(candidate.type) || ["mp4", "mov", "webm"].includes(extension ?? "");
    if (!accepted) {
      setFile(null);
      setError("Choose an MP4, MOV or WebM video. Decoder support is checked by the backend.");
      return;
    }
    if (candidate.size > MAX_VIDEO_BYTES) {
      setFile(null);
      setError("This video is larger than 100 MB. Choose a smaller file to continue.");
      return;
    }
    setFile(candidate);
  }

  function onChange(event: ChangeEvent<HTMLInputElement>) {
    acceptFile(event.target.files?.[0]);
    event.target.value = "";
  }

  async function analyze() {
    if (!file || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await api.upload<VideoAnalysisReport>("/api/video/analyze", file));
    } catch (cause) {
      setError(userFacingApiError(cause, "Video analysis failed. Please try again."));
    } finally {
      setLoading(false);
    }
  }

  function downloadReport() {
    if (!result) return;
    const blobUrl = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    const stem = result.filename.replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]+/g, "-") || "video";
    link.href = blobUrl;
    link.download = `${stem}-analysis-report.json`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(blobUrl), 0);
  }

  return <section className="video-analysis-card" aria-labelledby="video-analysis-title">
    <div className="video-analysis-heading">
      <div>
        <span className="eyebrow">VIDEO FRAME ANALYSIS</span>
        <h2 id="video-analysis-title">Check a video for facial manipulation</h2>
        <p>Up to 100 MB and 120 seconds. The backend samples at most 30 frames and resizes them to 720p before analysis.</p>
      </div>
      <span className="video-limit-badge">CPU · MAX 30 FRAMES</span>
    </div>

    <label className="video-file-picker">
      <span>{file ? "Choose another video" : "Choose a video"}</span>
      <input type="file" accept=".mp4,.mov,.webm,video/mp4,video/quicktime,video/webm" onChange={onChange} />
      <small>MP4, MOV or WebM · decoder support varies by installed codec</small>
    </label>

    {file && preview && <div className="video-preview-wrap">
      <video className="video-preview" src={preview} controls preload="metadata" aria-label={`Preview of ${file.name}`} />
      <div className="video-file-meta"><strong>{file.name}</strong><span>{(file.size / (1024 * 1024)).toFixed(1)} MB</span></div>
    </div>}

    {error && <p className="model-readiness-warning" role="alert">{error}</p>}
    <button className="video-analyze-button" type="button" onClick={() => void analyze()} disabled={!file || loading}>
      {loading ? "Sampling and analysing frames…" : result ? "Analyse video again" : "Analyse video"}
    </button>
    {loading && <div className="video-progress" role="status" aria-live="polite"><progress aria-label="Video analysis in progress" /><span>CPU inference can take a little while. The report will include any frames the decoder or face detector could not analyse.</span></div>}

    {result && <div className="video-analysis-results" role="status">
      <div className="video-result-heading">
        <div><span className="eyebrow">OVERALL ASSESSMENT</span><h3>{ASSESSMENTS[result.overall_assessment.prediction]}</h3></div>
        <button type="button" className="model-refresh" onClick={downloadReport}>Download JSON report</button>
      </div>
      <div className="video-metric-grid">
        <div><small>Uncalibrated median score</small><strong>{result.overall_assessment.raw_model_score === null ? "Not available" : result.overall_assessment.raw_model_score.toFixed(4)}</strong></div>
        <div><small>Duration · codec</small><strong>{result.duration_seconds.toFixed(2)} s · {result.codec ?? "unknown"}</strong></div>
        <div><small>Frames scored · sampled</small><strong>{result.frames_successfully_analysed} · {result.frames_sampled}</strong></div>
        <div><small>No face · skipped · failed</small><strong>{result.frames_without_faces} · {result.frames_skipped} · {result.frames_failed}</strong></div>
        <div><small>Processing resolution</small><strong>{result.processing_resolution.width} × {result.processing_resolution.height}</strong></div>
        <div><small>Processing time</small><strong>{result.processing_time_seconds.toFixed(2)} s</strong></div>
      </div>
      <p className="video-aggregation-note">Aggregation: {result.aggregation_method}. {result.overall_assessment.score_interpretation}</p>

      <h4 className="video-timeline-title">Sampled frame timeline</h4>
      <ol className="video-frame-list">
        {result.frames.map((frame, index) => {
          const suspicious = frame.prediction === "potentially_manipulated";
          return <li className={`video-frame-item${suspicious ? " video-frame-suspicious" : ""}`} key={`${frame.timestamp_seconds}-${index}`}>
            <time>{formatTimestamp(frame.timestamp_seconds)}</time>
            <div className="video-frame-track"><span style={{ width: `${frame.fake_class_score === null ? 0 : frame.fake_class_score * 100}%` }} /></div>
            <strong>{frame.fake_class_score === null ? frame.status.replace("_", " ") : frame.fake_class_score.toFixed(4)}</strong>
            <small>{frame.prediction ? ASSESSMENTS[frame.prediction] : frame.reason}</small>
          </li>;
        })}
      </ol>
      {result.skipped_frames.length > 0 && <p className="video-frame-errors"><strong>Skipped frames:</strong> {result.skipped_frames.map(frame => `${formatTimestamp(frame.timestamp_seconds)} — ${frame.reason}`).join(" · ")}</p>}
      {result.failed_frames.length > 0 && <p className="video-frame-errors"><strong>Failed frames:</strong> {result.failed_frames.map(frame => `${formatTimestamp(frame.timestamp_seconds)} — ${frame.reason}`).join(" · ")}</p>}
      <p className="video-model-note">{result.model.name} · {result.model.version}. The model analyses face crops and may miss manipulations between sampled frames, non-face edits, or methods unlike its training data. Scores are not calibrated confidence, and this is not a universal AI-generated video detector.</p>
    </div>}
  </section>;
}
