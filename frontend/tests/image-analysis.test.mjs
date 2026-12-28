import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import Module from "node:module";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

const componentPath = path.resolve("app/components/ImageAnalysis.tsx");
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
const { ImageAnalysis } = componentModule.exports;

test("shows the facial-manipulation scope and disables analysis without an upload", () => {
  const html = renderToStaticMarkup(React.createElement(ImageAnalysis, { file: null }));
  assert.match(html, /Analyse for facial manipulation/);
  assert.match(html, /does not detect every AI-generated image/);
  assert.match(html, /disabled/);
});

test("enables the separate image-analysis action when an image is selected", () => {
  const html = renderToStaticMarkup(React.createElement(ImageAnalysis, {
    file: { name: "portrait.png", size: 512, lastModified: 1 },
  }));
  assert.match(html, /Analyse image/);
  assert.doesNotMatch(html, /disabled/);
});
