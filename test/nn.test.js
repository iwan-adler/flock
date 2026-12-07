import { test } from 'node:test';
import assert from 'node:assert/strict';
import { initParams, accumulateGradient, NPARAMS, L, mulberry32, checksum } from '../src/nn.js';

function batch(n, seed) {
  const r = mulberry32(seed);
  const images = new Float32Array(n * 784).map(() => (r() < 0.3 ? r() : 0));
  const labels = new Uint8Array(n).map(() => Math.floor(r() * 10));
  return { images, labels, idx: [...Array(n).keys()] };
}

test('backward pass matches finite differences in every layer', () => {
  // float64 copy of the loss for clean finite differences is not available, so
  // use a modest step and compare relative error on the largest-gradient entries
  const params = initParams(1);
  const { images, labels, idx } = batch(3, 2);
  const grad = new Float32Array(NPARAMS);
  accumulateGradient(params, images, labels, idx, grad);
  const loss = (p) => accumulateGradient(p, images, labels, idx, new Float32Array(NPARAMS));
  for (const name of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4']) {
    const [off, n] = L[name];
    // pick the 3 coordinates with the largest analytic gradient in this layer
    const order = [...Array(n).keys()].sort((a, b) => Math.abs(grad[off + b]) - Math.abs(grad[off + a])).slice(0, 3);
    for (const i of order) {
      const eps = 1e-2;
      const p = params.slice();
      p[off + i] += eps; const lp = loss(p);
      p[off + i] -= 2 * eps; const lm = loss(p);
      const num = (lp - lm) / (2 * eps), ana = grad[off + i];
      const rel = Math.abs(num - ana) / Math.max(1e-3, Math.abs(num) + Math.abs(ana));
      assert.ok(rel < 0.05, `${name}[${i}] analytic ${ana} vs numeric ${num} (rel ${rel.toFixed(3)})`);
    }
  }
});

test('initialisation is deterministic from a seed', () => {
  assert.equal(checksum(initParams(7)), checksum(initParams(7)));
  assert.notEqual(checksum(initParams(7)), checksum(initParams(8)));
});
