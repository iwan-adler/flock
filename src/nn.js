// A small convolutional network with hand-written forward and backward passes.
// Runs unchanged in the browser (each phone) and in Node (the evaluator).
//
//   28x28x1 -> conv5x5(8) -> relu -> maxpool2 -> conv5x5(16) -> relu -> maxpool2
//           -> dense(784 -> 64) -> relu -> dense(64 -> 10) -> softmax
//
// All parameters live in ONE Float32Array so a whole model or gradient is a
// single flat buffer: that is what gets averaged across devices.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand) {
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

const C1 = 8, C2 = 16, K = 5, P = 2, H1 = 64;

/** Parameter layout: name -> [offset, length, fan_in] */
export function layout() {
  const shapes = [
    ['w1', C1 * 1 * K * K, 1 * K * K], ['b1', C1, 0],
    ['w2', C2 * C1 * K * K, C1 * K * K], ['b2', C2, 0],
    ['w3', H1 * C2 * 7 * 7, C2 * 7 * 7], ['b3', H1, 0],
    ['w4', 10 * H1, H1], ['b4', 10, 0],
  ];
  const out = {};
  let off = 0;
  for (const [name, n, fanIn] of shapes) { out[name] = [off, n, fanIn]; off += n; }
  out.size = off;
  return out;
}

export const L = layout();
export const NPARAMS = L.size;

export function initParams(seed) {
  const rand = mulberry32(seed);
  const p = new Float32Array(NPARAMS);
  for (const [name, spec] of Object.entries(L)) {
    if (name === 'size') continue;
    const [off, n, fanIn] = spec;
    if (fanIn === 0) continue;
    const std = Math.sqrt(2 / fanIn); // He init for ReLU
    for (let i = 0; i < n; i++) p[off + i] = gaussian(rand) * std;
  }
  return p;
}

const view = (buf, name) => buf.subarray(L[name][0], L[name][0] + L[name][1]);

// ---------------------------------------------------------------- conv via im2col
function im2col(x, C, H, W, col) {
  // col[(c*K+ky)*K+kx][y*W+x] = x[c][y+ky-P][x+kx-P] (zero padded)
  const HW = H * W;
  for (let c = 0; c < C; c++)
    for (let ky = 0; ky < K; ky++)
      for (let kx = 0; kx < K; kx++) {
        const row = ((c * K + ky) * K + kx) * HW;
        for (let y = 0; y < H; y++) {
          const sy = y + ky - P;
          const dst = row + y * W;
          if (sy < 0 || sy >= H) { col.fill(0, dst, dst + W); continue; }
          const src = c * HW + sy * W;
          for (let xx = 0; xx < W; xx++) {
            const sx = xx + kx - P;
            col[dst + xx] = sx >= 0 && sx < W ? x[src + sx] : 0;
          }
        }
      }
}

function col2im(dcol, C, H, W, dx) {
  const HW = H * W;
  dx.fill(0);
  for (let c = 0; c < C; c++)
    for (let ky = 0; ky < K; ky++)
      for (let kx = 0; kx < K; kx++) {
        const row = ((c * K + ky) * K + kx) * HW;
        for (let y = 0; y < H; y++) {
          const sy = y + ky - P;
          if (sy < 0 || sy >= H) continue;
          const src = row + y * W, dst = c * HW + sy * W;
          for (let xx = 0; xx < W; xx++) {
            const sx = xx + kx - P;
            if (sx >= 0 && sx < W) dx[dst + sx] += dcol[src + xx];
          }
        }
      }
}

// out[o][j] = b[o] + sum_r w[o][r] * col[r][j]
function convForward(col, R, N, w, b, O, out) {
  for (let o = 0; o < O; o++) {
    const orow = o * N;
    out.fill(b[o], orow, orow + N);
    for (let r = 0; r < R; r++) {
      const wv = w[o * R + r];
      if (wv === 0) continue;
      const crow = r * N;
      for (let j = 0; j < N; j++) out[orow + j] += wv * col[crow + j];
    }
  }
}

function convBackward(col, R, N, w, O, dout, dw, db, dcol) {
  for (let o = 0; o < O; o++) {
    const orow = o * N;
    let s = 0;
    for (let j = 0; j < N; j++) s += dout[orow + j];
    db[o] += s;
    for (let r = 0; r < R; r++) {
      const crow = r * N;
      let acc = 0;
      for (let j = 0; j < N; j++) acc += dout[orow + j] * col[crow + j];
      dw[o * R + r] += acc;
    }
  }
  if (!dcol) return;
  dcol.fill(0);
  for (let o = 0; o < O; o++) {
    const orow = o * N;
    for (let r = 0; r < R; r++) {
      const wv = w[o * R + r];
      const crow = r * N;
      for (let j = 0; j < N; j++) dcol[crow + j] += wv * dout[orow + j];
    }
  }
}

function reluPool(x, C, H, W, out, arg) {
  // relu then 2x2 max pool; arg remembers the winning input index (-1 if all <= 0)
  const Ho = H >> 1, Wo = W >> 1;
  for (let c = 0; c < C; c++)
    for (let y = 0; y < Ho; y++)
      for (let xx = 0; xx < Wo; xx++) {
        let best = 0, bi = -1;
        for (let dy = 0; dy < 2; dy++)
          for (let dx = 0; dx < 2; dx++) {
            const i = c * H * W + (2 * y + dy) * W + 2 * xx + dx;
            if (x[i] > best) { best = x[i]; bi = i; }
          }
        const o = c * Ho * Wo + y * Wo + xx;
        out[o] = best;
        arg[o] = bi;
      }
}

/** Scratch buffers for one sample; reused across samples. */
export function workspace() {
  return {
    col1: new Float32Array(1 * K * K * 784), a1: new Float32Array(C1 * 784),
    p1: new Float32Array(C1 * 196), g1: new Int32Array(C1 * 196),
    col2: new Float32Array(C1 * K * K * 196), a2: new Float32Array(C2 * 196),
    p2: new Float32Array(C2 * 49), g2: new Int32Array(C2 * 49),
    h: new Float32Array(H1), z: new Float32Array(10), prob: new Float32Array(10),
    dz: new Float32Array(10), dh: new Float32Array(H1), dp2: new Float32Array(C2 * 49),
    da2: new Float32Array(C2 * 196), dcol2: new Float32Array(C1 * K * K * 196),
    dp1: new Float32Array(C1 * 196), da1: new Float32Array(C1 * 784),
  };
}

function forward(params, x, ws) {
  const w1 = view(params, 'w1'), b1 = view(params, 'b1'), w2 = view(params, 'w2'), b2 = view(params, 'b2');
  const w3 = view(params, 'w3'), b3 = view(params, 'b3'), w4 = view(params, 'w4'), b4 = view(params, 'b4');
  im2col(x, 1, 28, 28, ws.col1);
  convForward(ws.col1, K * K, 784, w1, b1, C1, ws.a1);
  reluPool(ws.a1, C1, 28, 28, ws.p1, ws.g1);
  im2col(ws.p1, C1, 14, 14, ws.col2);
  convForward(ws.col2, C1 * K * K, 196, w2, b2, C2, ws.a2);
  reluPool(ws.a2, C2, 14, 14, ws.p2, ws.g2);
  const D = C2 * 49;
  for (let i = 0; i < H1; i++) {
    let s = b3[i];
    const row = i * D;
    for (let j = 0; j < D; j++) s += w3[row + j] * ws.p2[j];
    ws.h[i] = s > 0 ? s : 0;
  }
  let max = -Infinity;
  for (let i = 0; i < 10; i++) {
    let s = b4[i];
    for (let j = 0; j < H1; j++) s += w4[i * H1 + j] * ws.h[j];
    ws.z[i] = s;
    if (s > max) max = s;
  }
  let sum = 0;
  for (let i = 0; i < 10; i++) { ws.prob[i] = Math.exp(ws.z[i] - max); sum += ws.prob[i]; }
  for (let i = 0; i < 10; i++) ws.prob[i] /= sum;
  return ws.prob;
}

export function predict(params, x, ws = workspace()) {
  const p = forward(params, x, ws);
  let best = 0;
  for (let i = 1; i < 10; i++) if (p[i] > p[best]) best = i;
  return best;
}

/**
 * Add the gradient of the summed cross-entropy loss over a batch into `grad`.
 * images: Float32Array of n*784 in [0,1]; labels: Uint8Array of n.
 * Returns the summed loss.
 */
export function accumulateGradient(params, images, labels, idx, grad, ws = workspace()) {
  const w2 = view(params, 'w2'), w3 = view(params, 'w3'), w4 = view(params, 'w4');
  const gw1 = view(grad, 'w1'), gb1 = view(grad, 'b1'), gw2 = view(grad, 'w2'), gb2 = view(grad, 'b2');
  const gw3 = view(grad, 'w3'), gb3 = view(grad, 'b3'), gw4 = view(grad, 'w4'), gb4 = view(grad, 'b4');
  const D = C2 * 49;
  let loss = 0;
  for (const n of idx) {
    const x = images.subarray(n * 784, n * 784 + 784);
    const prob = forward(params, x, ws);
    const y = labels[n];
    loss -= Math.log(Math.max(prob[y], 1e-12));
    for (let i = 0; i < 10; i++) ws.dz[i] = prob[i] - (i === y ? 1 : 0);
    // dense 4
    ws.dh.fill(0);
    for (let i = 0; i < 10; i++) {
      const d = ws.dz[i];
      gb4[i] += d;
      for (let j = 0; j < H1; j++) { gw4[i * H1 + j] += d * ws.h[j]; ws.dh[j] += d * w4[i * H1 + j]; }
    }
    // dense 3 (+relu)
    ws.dp2.fill(0);
    for (let i = 0; i < H1; i++) {
      if (ws.h[i] <= 0) continue;
      const d = ws.dh[i];
      gb3[i] += d;
      const row = i * D;
      for (let j = 0; j < D; j++) { gw3[row + j] += d * ws.p2[j]; ws.dp2[j] += d * w3[row + j]; }
    }
    // pool2 + relu -> conv2
    ws.da2.fill(0);
    for (let i = 0; i < D; i++) if (ws.g2[i] >= 0) ws.da2[ws.g2[i]] = ws.dp2[i];
    convBackward(ws.col2, C1 * K * K, 196, w2, C2, ws.da2, gw2, gb2, ws.dcol2);
    col2im(ws.dcol2, C1, 14, 14, ws.dp1);
    // pool1 + relu -> conv1
    ws.da1.fill(0);
    for (let i = 0; i < C1 * 196; i++) if (ws.g1[i] >= 0) ws.da1[ws.g1[i]] = ws.dp1[i];
    convBackward(ws.col1, K * K, 784, null, C1, ws.da1, gw1, gb1, null);
  }
  return loss;
}

/** SGD with momentum and weight decay. grad is already averaged. */
export function sgdStep(params, momentum, grad, lr, mu = 0.9, wd = 5e-4) {
  for (let i = 0; i < params.length; i++) {
    const g = grad[i] + wd * params[i];
    momentum[i] = mu * momentum[i] + g;
    params[i] -= lr * momentum[i];
  }
}

export function accuracy(params, images, labels, n = labels.length) {
  const ws = workspace();
  let ok = 0;
  for (let i = 0; i < n; i++) if (predict(params, images.subarray(i * 784, i * 784 + 784), ws) === labels[i]) ok++;
  return ok / n;
}

/** FNV-1a over the raw bytes: lets every device prove it holds bit-identical weights. */
export function checksum(f32) {
  const u = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let h = 0x811c9dc5;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 0x01000193);
  return (h >>> 0).toString(16).padStart(8, '0');
}
