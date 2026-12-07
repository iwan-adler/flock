// IDX file parsing (the MNIST container format). Images become Float32 in [0, 1].
export function parseImages(buf) {
  const u = new Uint8Array(buf);
  const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
  if (dv.getUint32(0) !== 0x00000803) throw new Error('not an idx3 image file');
  const n = dv.getUint32(4), rows = dv.getUint32(8), cols = dv.getUint32(12);
  return { n, rows, cols, pixels: u.subarray(16, 16 + n * rows * cols) };
}

export function parseLabels(buf) {
  const u = new Uint8Array(buf);
  const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
  if (dv.getUint32(0) !== 0x00000801) throw new Error('not an idx1 label file');
  return u.subarray(8, 8 + dv.getUint32(4));
}

export function toFloat(pixels) {
  const f = new Float32Array(pixels.length);
  for (let i = 0; i < pixels.length; i++) f[i] = pixels[i] / 255;
  return f;
}
