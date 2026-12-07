// 8-bit gradient compression with per-block scales and stochastic rounding.
//
// Stochastic rounding makes the quantizer unbiased (E[dequant(q(x))] = x), which
// is what lets SGD tolerate it: the error behaves like extra gradient noise
// instead of a systematic drift. Cuts all-reduce traffic by ~3.9x.

export const BLOCK = 256;

export function encodedSize(n) {
  const blocks = Math.ceil(n / BLOCK);
  return 4 + blocks * 4 + n; // [n u32][scales f32 x blocks][int8 x n]
}

/** Quantize x into a new ArrayBuffer. rand() in [0,1). */
export function encode(x, rand) {
  const n = x.length, blocks = Math.ceil(n / BLOCK);
  const buf = new ArrayBuffer(encodedSize(n));
  new Uint32Array(buf, 0, 1)[0] = n;
  const scales = new Float32Array(buf, 4, blocks);
  const q = new Int8Array(buf, 4 + blocks * 4, n);
  for (let b = 0; b < blocks; b++) {
    const lo = b * BLOCK, hi = Math.min(n, lo + BLOCK);
    let m = 0;
    for (let i = lo; i < hi; i++) { const a = Math.abs(x[i]); if (a > m) m = a; }
    const s = m / 127;
    scales[b] = s;
    if (s === 0) continue;
    const inv = 1 / s;
    for (let i = lo; i < hi; i++) {
      const v = x[i] * inv;
      const f = Math.floor(v);
      q[i] = f + (rand() < v - f ? 1 : 0);
    }
  }
  return buf;
}

/** Dequantize into out (or a new array). If add is true, accumulate instead of overwrite. */
export function decode(buf, out, add = false) {
  const n = new Uint32Array(buf, 0, 1)[0], blocks = Math.ceil(n / BLOCK);
  const scales = new Float32Array(buf, 4, blocks);
  const q = new Int8Array(buf, 4 + blocks * 4, n);
  out = out || new Float32Array(n);
  for (let b = 0; b < blocks; b++) {
    const s = scales[b], lo = b * BLOCK, hi = Math.min(n, lo + BLOCK);
    if (add) for (let i = lo; i < hi; i++) out[i] += q[i] * s;
    else for (let i = lo; i < hi; i++) out[i] = q[i] * s;
  }
  return out;
}
