"use client";

import { ChangeEvent, DragEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { canRunProtectionExperiment, ModelReadiness, ModelReadinessResponse } from "./model-readiness";

const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const API_URL = process.env.NEXT_PUBLIC_API_URL || "";

type FaceResult = {
  index: number;
  bounding_box: { pixel: { x_min: number; y_min: number; x_max: number; y_max: number }; normalized: { x_min: number; y_min: number; x_max: number; y_max: number } };
  alignment: { success: boolean; width: number; height: number; crop_base64: string };
};
type DetectionResult = { success: boolean; face_count: number; image: { width: number; height: number }; faces: FaceResult[]; message: string };
type ProtectionResult = { success: boolean; face_count: number; protected_image: { format: string; filename: string; base64: string }; metrics: { facenet_cosine_similarity: number; arcface_cosine_similarity: number; psnr_db: number; ssim: number; perturbation: { epsilon_max_pixel_values: number; measured_linf_pixel_values: number; mean_absolute_pixel_values: number }; processing_time_seconds: number; interpretation: string }; message: string };

function Icon({ name, size = 20 }: { name: string; size?: number }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true as const };
  if (name === "arrow") return <svg {...common}><path d="M5 12h14M13 6l6 6-6 6" /></svg>;
  if (name === "shield") return <svg {...common}><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z" /><path d="m9 12 2 2 4-4" /></svg>;
  if (name === "upload") return <svg {...common}><path d="M12 16V4m-5 5 5-5 5 5" /><path d="M20 16.5v3a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 19.5v-3" /></svg>;
  if (name === "spark") return <svg {...common}><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z" /><path d="m19 14 1.1 2.9L23 18l-2.9 1.1L19 22l-1.1-2.9L15 18l2.9-1.1L19 14Z" /></svg>;
  if (name === "lock") return <svg {...common}><rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 1 1 8 0v3m-4 5v2" /></svg>;
  if (name === "image") return <svg {...common}><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21" /></svg>;
  if (name === "check") return <svg {...common}><path d="m5 12 4 4L19 6" /></svg>;
  if (name === "close") return <svg {...common}><path d="m18 6-12 12M6 6l12 12" /></svg>;
  return <svg {...common}><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01" /></svg>;
}

function Brand({ footer = false }: { footer?: boolean }) {
  return <a href="#top" className={`brand${footer ? " brand-footer" : ""}`} aria-label="FaceShield AI home"><span className="brand-mark"><Icon name="shield" size={20} /></span><span>face<span className="brand-light">shield</span><span className="brand-ai"> AI</span></span></a>;
}

function UploadWorkspace() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const preview = useMemo(() => file ? URL.createObjectURL(file) : "", [file]);
  const [error, setError] = useState("");
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [protection, setProtection] = useState<ProtectionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [protecting, setProtecting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [modelStatus, setModelStatus] = useState<ModelReadinessResponse | null>(null);
  const [modelStatusLoading, setModelStatusLoading] = useState(true);
  const [modelStatusError, setModelStatusError] = useState("");

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const refreshModelStatus = useCallback(async (refresh = false) => {
    setModelStatusLoading(true);
    setModelStatusError("");
    try {
      const response = await fetch(`${API_URL}/api/models/status${refresh ? "?refresh=true" : ""}`);
      const payload = await response.json().catch(() => null);
      if (!response.ok) throw new Error(payload?.detail || `Model readiness check failed (${response.status}).`);
      setModelStatus(payload as ModelReadinessResponse);
    } catch (cause) {
      setModelStatus(null);
      setModelStatusError(cause instanceof Error && cause.message === "Failed to fetch"
        ? "Could not connect to the FaceShield API. Start the backend and try again."
        : cause instanceof Error ? cause.message : "Model readiness check failed.");
    } finally {
      setModelStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => { void refreshModelStatus(); }, 0);
    return () => window.clearTimeout(timer);
  }, [refreshModelStatus]);

  function acceptFile(candidate?: File) {
    setError(""); setResult(null); setProtection(null);
    if (!candidate) return;
    const ext = candidate.name.split(".").pop()?.toLowerCase();
    if (!ACCEPTED_TYPES.includes(candidate.type) && !(ext === "jpg" || ext === "jpeg" || ext === "png" || ext === "webp")) {
      setError("That file type isn’t supported. Choose a JPG, PNG or WebP image."); return;
    }
    if (candidate.size > MAX_FILE_SIZE) { setError("This image is larger than 10 MB. Choose a smaller file to continue."); return; }
    setFile(candidate);
  }

  async function detectFaces() {
    if (!file || loading) return;
    setLoading(true); setError(""); setResult(null);
    try {
      const body = new FormData(); body.append("file", file);
      const response = await fetch(`${API_URL}/api/face/detect`, { method: "POST", body });
      const payload = await response.json().catch(() => null);
      if (!response.ok) throw new Error(payload?.detail || `Face detection failed (${response.status}).`);
      setResult(payload as DetectionResult);
    } catch (cause) {
      setError(cause instanceof Error && cause.message === "Failed to fetch" ? "Could not connect to the FaceShield API. Start the backend and try again." : cause instanceof Error ? cause.message : "Face detection failed. Please try again.");
    } finally { setLoading(false); }
  }

  async function protectFaces() {
    if (!file || protecting) return;
    setProtecting(true); setError(""); setProtection(null);
    try {
      const body = new FormData(); body.append("file", file);
      const response = await fetch(`${API_URL}/api/face/protect`, { method: "POST", body });
      const payload = await response.json().catch(() => null);
      if (!response.ok) throw new Error(payload?.detail || `Protection experiment failed (${response.status}).`);
      setProtection(payload as ProtectionResult);
    } catch (cause) {
      setError(cause instanceof Error && cause.message === "Failed to fetch" ? "Could not connect to the FaceShield API. Start the backend and try again." : cause instanceof Error ? cause.message : "Protection experiment failed. Please try again.");
    } finally { setProtecting(false); }
  }

  function onChange(event: ChangeEvent<HTMLInputElement>) { acceptFile(event.target.files?.[0]); event.target.value = ""; }
  function onDrop(event: DragEvent<HTMLDivElement>) { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files?.[0]); }

  return <section className="workspace-card" id="workspace" aria-labelledby="workspace-title">
    <div className="workspace-heading"><div><div className="eyebrow"><span className="status-dot"/> PRIVATE WORKSPACE</div><h2 id="workspace-title">Start with an image</h2><p>Your image stays yours. Choose a file to get started.</p></div><div className="workspace-lock"><Icon name="lock" size={17}/> Your privacy matters</div></div>
    <div className={`dropzone${dragging ? " dropzone-active" : ""}${file ? " has-file" : ""}`} onDragOver={event => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
      <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" onChange={onChange} className="sr-only" aria-label="Choose an image to protect" />
      {file && preview ? <div className="preview-wrap"><img className="image-preview" src={preview} alt={`Preview of ${file.name}`} /><div className="preview-shade"/><div className="preview-meta"><span className="preview-file"><Icon name="image" size={17}/><span><strong>{file.name}</strong><small>{(file.size / (1024 * 1024)).toFixed(file.size < 1024 * 1024 ? 2 : 1)} MB</small></span></span><button className="icon-button" type="button" onClick={() => { setFile(null); setError(""); setResult(null); setProtection(null); }} aria-label="Remove selected image"><Icon name="close" size={18}/></button></div><span className="preview-badge"><Icon name="check" size={14}/> Image ready</span></div> : <div className="drop-content"><div className="upload-icon"><Icon name="upload" size={24}/></div><h3>Drop your image here</h3><p>or <button type="button" className="text-button" onClick={() => inputRef.current?.click()}>browse files</button> from your device</p><span className="file-types">JPG, JPEG, PNG OR WEBP <i/> UP TO 10 MB</span></div>}
    </div>
    {error && <p className="upload-error" role="alert"><Icon name="alert" size={17}/>{error}</p>}
    {file && <button type="button" className="replace-link" onClick={() => inputRef.current?.click()}>Choose a different image</button>}
    <ModelReadiness status={modelStatus} loading={modelStatusLoading} error={modelStatusError} onRefresh={() => { void refreshModelStatus(true); }} />
    <div className="workspace-actions"><button type="button" className="protect-button" onClick={detectFaces} disabled={!file || loading || protecting}><span><Icon name={loading ? "spark" : "image"} size={19}/>{loading ? "Detecting faces…" : result ? "Detect again" : "Detect faces"}</span>{!loading && <Icon name="arrow" size={18}/>}</button><button type="button" className="protect-button" onClick={protectFaces} disabled={!file || protecting || loading || !canRunProtectionExperiment(modelStatus, modelStatusLoading, modelStatusError)}><span><Icon name={protecting ? "spark" : "shield"} size={19}/>{protecting ? "Running CPU experiment…" : protection ? "Run experiment again" : "Apply research protection"}</span>{!protecting && <Icon name="arrow" size={18}/>}</button></div>
    {result && <div className="engine-notice" role="status"><span className="notice-icon"><Icon name={result.face_count ? "check" : "image"} size={18}/></span><span><strong>{result.face_count ? `${result.face_count} face${result.face_count === 1 ? "" : "s"} detected` : "No face detected"}</strong><small>{result.face_count ? `${result.message}. Original image was not modified.` : "Try a clearer, front-facing photo with the face well lit and unobstructed."}</small>{result.faces.map(face => <div className="face-result" key={face.index}><strong>Face {face.index + 1} · aligned {face.alignment.width}×{face.alignment.height}</strong><small>Box: ({face.bounding_box.pixel.x_min}, {face.bounding_box.pixel.y_min}) to ({face.bounding_box.pixel.x_max}, {face.bounding_box.pixel.y_max}) px</small><img className="aligned-face" src={`data:image/jpeg;base64,${face.alignment.crop_base64}`} alt={`Aligned crop for face ${face.index + 1}`} /></div>)}</span></div>}
    {protecting && <p className="protection-status" role="status">Applying bounded FaceNet feature-disruption steps and measuring both evaluators on CPU…</p>}
    {protection && preview && <div className="protection-result" role="status"><div className="comparison-images"><figure><img src={preview} alt="Original uploaded image"/><figcaption>Original</figcaption></figure><figure><img src={`data:${protection.protected_image.format};base64,${protection.protected_image.base64}`} alt="Protected image output"/><figcaption>Protected experiment output</figcaption></figure></div><a className="download-protected" href={`data:${protection.protected_image.format};base64,${protection.protected_image.base64}`} download={protection.protected_image.filename}>Download protected image <Icon name="arrow" size={16}/></a><div className="metric-grid"><div><small>FaceNet cosine · surrogate</small><strong>{protection.metrics.facenet_cosine_similarity.toFixed(4)}</strong></div><div><small>ArcFace cosine · independent evaluator</small><strong>{protection.metrics.arcface_cosine_similarity.toFixed(4)}</strong></div><div><small>PSNR · SSIM</small><strong>{protection.metrics.psnr_db.toFixed(2)} dB · {protection.metrics.ssim.toFixed(4)}</strong></div><div><small>Measured L∞ · mean absolute change</small><strong>{protection.metrics.perturbation.measured_linf_pixel_values} · {protection.metrics.perturbation.mean_absolute_pixel_values.toFixed(3)} px</strong></div><div><small>CPU processing time · faces</small><strong>{protection.metrics.processing_time_seconds.toFixed(2)} s · {protection.face_count}</strong></div></div><p className="protection-caveat">{protection.message} {protection.metrics.interpretation}</p></div>}
    <p className="workspace-footnote"><Icon name="lock" size={13}/> Image handling is being designed with privacy in mind. <a href="#privacy">Learn more</a></p>
  </section>;
}

const features = [
  { icon: "lock", title: "Privacy at the center", copy: "Thoughtfully designed around the sensitivity of your personal images." },
  { icon: "spark", title: "No account required", copy: "A straightforward first experience, with no sign-up getting in your way." },
  { icon: "shield", title: "Identity protection", copy: "Built with one purpose: helping you take control of your facial identity." },
  { icon: "image", title: "Simple by design", copy: "A clear, approachable workflow that makes image protection feel effortless." },
];

export default function Home() {
  return <main id="top">
    <header className="site-header"><div className="header-inner"><Brand/><nav className="main-nav" aria-label="Main navigation"><a href="#how-it-works">How it works</a><a href="#features">Features</a><a href="#privacy">Privacy</a></nav><a className="nav-cta" href="#workspace">Get started <Icon name="arrow" size={15}/></a></div></header>
    <section className="hero"><div className="hero-glow"/><div className="hero-grid"><div className="hero-copy"><div className="eyebrow hero-eyebrow"><span className="eyebrow-line"/> A NEW KIND OF IMAGE PRIVACY</div><h1>Your face is yours<br/>to <span>protect.</span></h1><p className="hero-description">Your face tells your story. FaceShield AI is being built to help keep your facial identity in your hands in a world of AI.</p><div className="hero-actions"><a className="primary-button" href="#workspace">Protect your image <Icon name="arrow" size={17}/></a><a className="quiet-link" href="#how-it-works">See how it works <span>↓</span></a></div><div className="hero-reassurance"><span className="mini-shield"><Icon name="shield" size={15}/></span>Designed with your privacy in mind</div></div>
      <div className="hero-visual" aria-hidden="true"><div className="visual-orbit orbit-one"/><div className="visual-orbit orbit-two"/><div className="visual-core"><div className="face-outline"><svg viewBox="0 0 180 220" fill="none"><path d="M90 17c-38 0-61 31-61 72v27c0 42 28 76 61 76s61-34 61-76V89c0-41-23-72-61-72Z"/><path d="M62 94c7-5 15-5 22 0m12 0c7-5 15-5 22 0M76 133c9 8 19 8 28 0"/><path d="M30 86c2-31 17-57 39-69m81 69c-2-31-17-57-39-69"/></svg></div><div className="scan-line"/><span className="visual-caption">IDENTITY · SECURED</span></div><span className="orbit-point point-a"/><span className="orbit-point point-b"/><span className="orbit-point point-c"/><span className="visual-label label-top"><span/> YOUR IMAGE</span><span className="visual-label label-bottom">CONTROL, RETURNED <Icon name="shield" size={15}/></span><div className="visual-coordinate">38° 54′ 17.4″ N<br/>77° 02′ 12.0″ W</div></div>
      <div className="hero-bottom-note"><span className="bottom-rule"/>A little more control.<br/>A lot more peace of mind.</div></div>
      <div className="hero-scroll" aria-hidden="true">SCROLL TO EXPLORE <span>↓</span></div>
    </section>
    <section className="workspace-section"><div className="section-intro"><div className="eyebrow"><span className="section-index">01</span> YOUR FIRST STEP</div><h2>A safer relationship<br/>with your image.</h2><p>Protection starts with a choice. Select an image below and explore the FaceShield experience.</p></div><UploadWorkspace/></section>
    <section className="how-section" id="how-it-works"><div className="section-heading-row"><div><div className="eyebrow"><span className="section-index">02</span> THE PROCESS</div><h2>Simple steps.<br/><span>More control.</span></h2></div><p>Explore detection and an experimental, model-specific feature-disruption pipeline.</p></div><div className="steps-grid"><article className="step-card"><div className="step-top"><span className="step-number">01</span><span className="step-icon"><Icon name="upload" size={20}/></span></div><h3>Upload your image</h3><p>Choose a personal photo. Face processing runs through the local research API.</p><span className="step-state current"><i/> AVAILABLE NOW</span></article><article className="step-card"><div className="step-top"><span className="step-number">02</span><span className="step-icon"><Icon name="spark" size={20}/></span></div><h3>Run a protection experiment</h3><p>A bounded perturbation optimizes against FaceNet and reports independent ArcFace results.</p><span className="step-state current"><i/> EXPERIMENTAL</span></article><article className="step-card"><div className="step-top"><span className="step-number">03</span><span className="step-icon"><Icon name="image" size={20}/></span></div><h3>Review and download</h3><p>Compare the output and inspect image-quality and model-specific similarity metrics.</p><span className="step-state current"><i/> AVAILABLE NOW</span></article></div><div className="planned-note"><Icon name="alert" size={16}/> Experimental similarity changes do not establish general identity protection.</div></section>
    <section className="features-section" id="features"><div className="features-heading"><div className="eyebrow"><span className="section-index">03</span> MADE FOR YOUR PEACE OF MIND</div><h2>Protection should<br/>feel <span>personal.</span></h2><p>Considered from the first click to the last detail.</p></div><div className="features-grid">{features.map((feature, index) => <article className="feature-card" key={feature.title}><span className="feature-index">0{index + 1}</span><span className="feature-icon"><Icon name={feature.icon} size={21}/></span><h3>{feature.title}</h3><p>{feature.copy}</p></article>)}</div></section>
    <section className="privacy-section" id="privacy"><div className="privacy-art" aria-hidden="true"><div className="privacy-ring ring-outer"/><div className="privacy-ring ring-middle"/><div className="privacy-ring ring-inner"><Icon name="lock" size={30}/></div><span className="privacy-spark spark-one"/><span className="privacy-spark spark-two"/><span className="privacy-spark spark-three"/></div><div className="privacy-copy"><div className="eyebrow"><span className="section-index">04</span> A PROMISE IN PROGRESS</div><h2>Your image is<br/><span>personal.</span> We know.</h2><p>Facial images deserve thoughtful care. We’re designing FaceShield AI with privacy in mind, and we’ll be clear about how images are handled as the product develops.</p><p className="privacy-note"><Icon name="info" size={16}/> Image processing and storage practices are still being developed. We don’t claim automatic deletion or zero storage.</p></div></section>
    <section className="closing-cta"><div className="closing-glow"/><span className="closing-icon"><Icon name="shield" size={22}/></span><div><div className="eyebrow">YOUR IDENTITY. YOUR CALL.</div><h2>Take the first step.</h2><p>Explore the FaceShield image workspace.</p></div><a className="primary-button" href="#workspace">Get started <Icon name="arrow" size={17}/></a></section>
    <footer className="site-footer"><div className="footer-main"><div className="footer-brand"><Brand footer/><p>Your face. Your identity.<br/>Your control.</p></div><div className="footer-links"><div><span className="footer-label">PRODUCT</span><a href="#how-it-works">How it works</a><a href="#features">Features</a><a href="#workspace">Get started</a></div><div><span className="footer-label">COMPANY</span><a href="#privacy">Privacy</a><a href="#top">About FaceShield</a></div></div></div><div className="footer-bottom"><span>© 2026 FaceShield AI. All rights reserved.</span><span><Icon name="shield" size={14}/> Built around your right to choose.</span></div></footer>
  </main>;
}
