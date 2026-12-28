import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import Module from "node:module";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

const componentPath = path.resolve("app/model-readiness.tsx");
const source = fs.readFileSync(componentPath, "utf8");
const compiled = ts.transpileModule(source, {
  compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX,
    module: ts.ModuleKind.CommonJS,
    target: ts.ScriptTarget.ES2022,
    esModuleInterop: true,
  },
}).outputText;
const componentModule = new Module(componentPath);
componentModule.filename = componentPath;
componentModule.paths = Module._nodeModulePaths(path.dirname(componentPath));
componentModule._compile(compiled, componentPath);
const { ModelReadiness, canRunProtectionExperiment } = componentModule.exports;

const availableStatus = {
  success: true,
  checked_at: "2026-12-20T12:00:00+00:00",
  capabilities: {
    face_detection: true,
    face_alignment: true,
    protection_experiment: true,
    independent_auraface_evaluation: true,
    independent_arcface_evaluation: true,
    image_deepfake_detection: true,
  },
  summary: { status: "operational", available_models: 4, model_count: 5 },
  models: [
    { id: "mediapipe_face_landmarker", name: "MediaPipe Face Landmarker", available: true, loaded: true, file_present: true, status: "available", source: "Local project model", capabilities: ["Face detection and alignment"], reason: null },
    { id: "facenet_vggface2", name: "FaceNet InceptionResnetV1 · VGGFace2", available: true, loaded: true, file_present: true, status: "available", source: "Local model cache", capabilities: ["Protection experiment and FaceNet surrogate evaluation"], reason: null },
    { id: "auraface", name: "AuraFace · 512-dimensional recognition model", available: true, ready: true, loaded: true, file_present: true, status: "available", source: "Local project model", capabilities: ["Independent AuraFace evaluation"], reason: null },
    { id: "xception_ffpp_c23", name: "DeepfakeBench Xception (FaceForensics++ c23)", available: true, ready: true, loaded: true, file_present: true, status: "available", source: "Local user cache", capabilities: ["Image facial manipulation analysis"], reason: null },
  ],
};

function render(props) {
  return renderToStaticMarkup(React.createElement(ModelReadiness, {
    status: null,
    loading: false,
    error: "",
    onRefresh() {},
    ...props,
  }));
}

test("renders every available model and enables protection only when capability is ready", () => {
  const html = render({ status: availableStatus });
  assert.match(html, /Model readiness/);
  assert.match(html, /Backend operational/);
  assert.match(html, /AuraFace/);
  assert.match(html, /DeepfakeBench Xception/);
  assert.equal((html.match(/>Available<\/span>/g) || []).length, 4);
  assert.equal(canRunProtectionExperiment(availableStatus, false, ""), true);
});

test("renders missing model status and explains unavailable protection", () => {
  const missing = {
    ...availableStatus,
    capabilities: { ...availableStatus.capabilities, protection_experiment: false },
    models: availableStatus.models.map((model) => model.id === "facenet_vggface2"
      ? { ...model, available: false, loaded: false, file_present: false, status: "missing", reason: "Model file is missing from its configured local location." }
      : model),
  };
  const html = render({ status: missing });
  assert.match(html, />Missing<\/span>/);
  assert.match(html, /protection experiment is unavailable/i);
  assert.equal(canRunProtectionExperiment(missing, false, ""), false);
});

test("reports missing Xception independently from identity protection readiness", () => {
  const missing = {
    ...availableStatus,
    capabilities: { ...availableStatus.capabilities, image_deepfake_detection: false },
    models: availableStatus.models.map((model) => model.id === "xception_ffpp_c23"
      ? { ...model, available: false, loaded: false, file_present: false, status: "missing", reason: "Checkpoint is missing." }
      : model),
  };
  const html = render({ status: missing });
  assert.match(html, /Configured local user cache/);
  assert.match(html, /Image manipulation analysis is unavailable/);
  assert.equal(canRunProtectionExperiment(missing, false, ""), true);
});

test("renders loading and error indicators and keeps protection disabled", () => {
  const loadingHtml = render({ loading: true });
  assert.match(loadingHtml, />Loading<\/span>/);
  assert.equal(canRunProtectionExperiment(availableStatus, true, ""), false);

  const errorHtml = render({ error: "API unavailable" });
  assert.match(errorHtml, />Error<\/span>/);
  assert.match(errorHtml, /API unavailable/);
  assert.equal(canRunProtectionExperiment(availableStatus, false, "API unavailable"), false);
});
