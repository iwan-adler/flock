// Runs in a Web Worker on each phone: owns this device's data shard and its
// replica of the model, so the page (and the network code) never blocks on math.
import * as nn from './nn.js';

let images, labels, params, momentum, step = 0;
const ws = nn.workspace();

function hash32(a, b) {
  let h = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ b;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

const handlers = {
  init({ seed, shard }) {
    const dv = new DataView(shard);
    const n = dv.getUint32(0, true);
    labels = new Uint8Array(shard, 4, n);
    const px = new Uint8Array(shard, 4 + n, n * 784);
    images = new Float32Array(n * 784);
    for (let i = 0; i < px.length; i++) images[i] = px[i] / 255;
    params = nn.initParams(seed);
    momentum = new Float32Array(nn.NPARAMS);
    step = 0;
    return { samples: n, nparams: nn.NPARAMS, checksum: nn.checksum(params) };
  },
  // gradient SUM over `batch` local samples, with [loss sum, count] appended
  grad({ at, batch, salt, slowdown = 1 }) {
    const rand = nn.mulberry32(hash32(salt, at));
    const idx = Array.from({ length: batch }, () => Math.floor(rand() * labels.length));
    const vec = new Float32Array(nn.NPARAMS + 2);
    const t0 = performance.now();
    const loss = nn.accumulateGradient(params, images, labels, idx, vec.subarray(0, nn.NPARAMS), ws);
    vec[nn.NPARAMS] = loss;
    vec[nn.NPARAMS + 1] = batch;
    // simulate a slower phone (benchmarks): stay busy for (slowdown - 1) x the real compute time
    const spent = performance.now() - t0;
    while (performance.now() - t0 < spent * slowdown);
    return { vec, ms: performance.now() - t0, transfer: [vec.buffer] };
  },
  apply({ sum, lr }) {
    const count = sum[nn.NPARAMS + 1];
    const g = sum.subarray(0, nn.NPARAMS);
    for (let i = 0; i < g.length; i++) g[i] /= count;
    nn.sgdStep(params, momentum, g, lr);
    step++;
    return { step, loss: sum[nn.NPARAMS] / count, count, checksum: nn.checksum(params) };
  },
  status() { return { step, checksum: nn.checksum(params) }; },
  getState() {
    const buf = new Float32Array(1 + 2 * nn.NPARAMS);
    new Uint32Array(buf.buffer, 0, 1)[0] = step;
    buf.set(params, 1);
    buf.set(momentum, 1 + nn.NPARAMS);
    return { state: buf.buffer, transfer: [buf.buffer] };
  },
  setState({ state }) {
    const f = new Float32Array(state);
    step = new Uint32Array(state, 0, 1)[0];
    params = f.slice(1, 1 + nn.NPARAMS);
    momentum = f.slice(1 + nn.NPARAMS);
    return { step, checksum: nn.checksum(params) };
  },
  params() { const p = params.slice(); return { params: p, step, transfer: [p.buffer] }; },
};

self.onmessage = (e) => {
  const { id, op, args } = e.data;
  const out = handlers[op](args || {});
  const transfer = out.transfer || [];
  delete out.transfer;
  self.postMessage({ id, out }, transfer);
};
