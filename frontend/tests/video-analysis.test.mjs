import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import Module from "node:module";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

const componentPath = path.resolve("app/components/VideoAnalysis.tsx");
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
const defaultRequire = componentModule.require.bind(componentModule);
componentModule.require = (request) => request === "../lib/api"
  ? { api: { upload: async () => ({}) }, userFacingApiError: (_error, fallback) => fallback }
  : defaultRequire(request);
componentModule._compile(compiled, componentPath);
const { VideoAnalysis } = componentModule.exports;

test("renders the bounded video upload and disabled analysis state", () => {
  const html = renderToStaticMarkup(React.createElement(VideoAnalysis));
  assert.match(html, /Choose a video/);
  assert.match(html, /\.mp4,.mov,.webm/);
  assert.match(html, /100 MB and 120 seconds/);
  assert.match(html, /at most 30 frames/);
  assert.match(html, /disabled/);
});
