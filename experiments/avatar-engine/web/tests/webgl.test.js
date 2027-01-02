import test from "node:test";
import assert from "node:assert/strict";

import { createRenderer, updatePreviewErrors, watchContext } from "../src/webgl.js";

test("WebGL initialization failures are surfaced with context", () => {
  const unavailable = { WebGLRenderer: class { constructor() { throw new Error("Failed to create WebGL context"); } } };
  assert.throws(() => createRenderer(unavailable, {}), /WebGL initialization failed: Failed to create WebGL context/);

  const noContext = { WebGLRenderer: class { getContext() { return null; } } };
  assert.throws(() => createRenderer(noContext, {}), /browser did not provide a WebGL context/);
});

test("WebGL context loss pauses and restoration resumes rendering state", () => {
  const listeners = new Map();
  const canvas = {
    addEventListener(name, callback) { listeners.set(name, callback); },
    removeEventListener(name) { listeners.delete(name); },
  };
  const events = [];
  const remove = watchContext(canvas, () => events.push("lost"), () => events.push("restored"));
  let prevented = false;
  listeners.get("webglcontextlost")({ preventDefault() { prevented = true; } });
  listeners.get("webglcontextrestored")();
  assert.equal(prevented, true);
  assert.deepEqual(events, ["lost", "restored"]);
  remove();
  assert.equal(listeners.size, 0);
});

test("tracker polling errors do not clear a rendering error", () => {
  const first = updatePreviewErrors({ render: "WebGL initialization failed", tracker: "", avatar: "" }, "tracker", "");
  assert.equal(first.message, "WebGL initialization failed");
  const second = updatePreviewErrors(first.errors, "tracker", "Tracker disconnected");
  assert.equal(second.message, "WebGL initialization failed Tracker disconnected");
});
