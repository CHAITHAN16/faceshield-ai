const MAX_VRM_BYTES = 150 * 1024 * 1024;

export async function readLocalVrm(file: File): Promise<ArrayBuffer> {
  if (!file.name.toLowerCase().endsWith(".vrm")) throw new Error("Choose a local .vrm avatar file.");
  if (file.size < 20 || file.size > MAX_VRM_BYTES) throw new Error("VRM files must be between 20 bytes and 150 MiB.");
  const bytes = await file.arrayBuffer();
  const data = new Uint8Array(bytes);
  const view = new DataView(bytes);
  const magic = String.fromCharCode(data[0], data[1], data[2], data[3]);
  if (magic !== "glTF" || view.getUint32(4, true) !== 2 || view.getUint32(8, true) !== data.byteLength) {
    throw new Error("Invalid VRM container. Expected binary glTF 2.0.");
  }
  const jsonLength = view.getUint32(12, true);
  if (view.getUint32(16, true) !== 0x4e4f534a || jsonLength < 2 || 20 + jsonLength > data.byteLength) {
    throw new Error("VRM container has a missing or truncated JSON chunk.");
  }
  let gltf: { buffers?: Array<{ uri?: string }>; images?: Array<{ uri?: string }> };
  try {
    gltf = JSON.parse(new TextDecoder().decode(data.subarray(20, 20 + jsonLength)).trim());
  } catch {
    throw new Error("VRM container has malformed JSON.");
  }
  for (const resource of [...(gltf.buffers ?? []), ...(gltf.images ?? [])]) {
    if (resource.uri && !resource.uri.startsWith("data:")) {
      throw new Error("VRM external resource URLs are not loaded. Choose a self-contained local VRM file.");
    }
  }
  return bytes;
}
