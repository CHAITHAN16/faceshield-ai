export function createRenderer(THREE, canvas) {
  try {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "low-power" });
    if (!renderer.getContext()) throw new Error("The browser did not provide a WebGL context.");
    return renderer;
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`WebGL initialization failed: ${detail}`);
  }
}

export function watchContext(canvas, onLost, onRestored) {
  const lost = (event) => {
    event.preventDefault();
    onLost(event);
  };
  canvas.addEventListener("webglcontextlost", lost, false);
  canvas.addEventListener("webglcontextrestored", onRestored, false);
  return () => {
    canvas.removeEventListener("webglcontextlost", lost, false);
    canvas.removeEventListener("webglcontextrestored", onRestored, false);
  };
}

export function updatePreviewErrors(errors, source, message) {
  const next = { ...errors, [source]: message };
  return { errors: next, message: Object.values(next).filter(Boolean).join(" ") };
}
