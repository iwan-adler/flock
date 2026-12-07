import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Ring, Aborted } from '../src/ring.js';
import { encode, decode } from '../src/quant.js';
import { mulberry32 } from '../src/nn.js';

// An in-memory network with random latency, so messages arrive out of order.
function network(ids, seed, { drop = () => false } = {}) {
  const r = mulberry32(seed);
  const rings = {};
  for (const id of ids) {
    rings[id] = new Ring({
      me: id, rand: mulberry32(seed + id.length),
      send: (to, buf) => { if (!drop(id, to)) setTimeout(() => rings[to].deliver(id, buf), r() * 5); },
      timeoutMs: 300,
    });
  }
  return rings;
}

function vectors(ids, n, seed) {
  const r = mulberry32(seed);
  return Object.fromEntries(ids.map((id) => [id, Float32Array.from({ length: n }, () => r() * 2 - 1)]));
}

for (const N of [2, 3, 5, 8]) {
  test(`ring of ${N} computes the sum, bit-identical on every device`, async () => {
    const ids = Array.from({ length: N }, (_, i) => `p${i}`);
    const rings = network(ids, N);
    for (const id of ids) rings[id].setView(1);
    const n = 1003; // not divisible by N
    const v = vectors(ids, n, 9);
    const res = await Promise.all(ids.map((id) => rings[id].allReduce(ids, 1, v[id])));
    for (let i = 0; i < n; i++) {
      const want = ids.reduce((s, id) => s + v[id][i], 0);
      assert.ok(Math.abs(res[0][i] - want) < 1e-5);
    }
    for (const x of res) assert.deepEqual(Buffer.from(x.buffer), Buffer.from(res[0].buffer));
    // bandwidth: each device sends 2(N-1)/N of the vector (+ headers)
    const sent = rings.p0.bytesSent - 2 * (N - 1) * 16;
    assert.ok(Math.abs(sent - (2 * (N - 1) / N) * n * 4) <= 2 * N * 4);
  });
}

test('8-bit compression: identical replicas, small error, ~4x less traffic', async () => {
  const ids = ['a', 'b', 'c', 'd'];
  const plain = network(ids, 1), comp = network(ids, 1);
  for (const id of ids) { plain[id].setView(1); comp[id].setView(1); comp[id].compress = true; }
  const v = vectors(ids, 4096, 3);
  await Promise.all(ids.map((id) => plain[id].allReduce(ids, 1, v[id])));
  const res = await Promise.all(ids.map((id) => comp[id].allReduce(ids, 1, v[id])));
  for (const x of res) assert.deepEqual(Buffer.from(x.buffer), Buffer.from(res[0].buffer));
  let err = 0;
  for (let i = 0; i < 4096; i++) err = Math.max(err, Math.abs(res[0][i] - ids.reduce((s, id) => s + v[id][i], 0)));
  assert.ok(err < 0.1, `max error ${err}`); // 4 values in [-1,1], 8 bits per hop
  assert.ok(plain.a.bytesSent / comp.a.bytesSent > 3.5);
});

test('stochastic rounding is unbiased', () => {
  const r = mulberry32(5);
  const x = Float32Array.from({ length: 256 }, (_, i) => (i === 0 ? 1 : 0.0037)); // far below one step (1/127)
  let mean = 0;
  for (let t = 0; t < 2000; t++) mean += decode(encode(x, r))[1];
  assert.ok(Math.abs(mean / 2000 - 0.0037) < 3e-4);
});

test('a view change aborts the in-flight reduction; a dead neighbour times out', async () => {
  const ids = ['a', 'b', 'c'];
  const rings = network(ids, 2, { drop: (from) => from === 'c' }); // c's messages are lost
  for (const id of ids) rings[id].setView(1);
  const v = vectors(ids, 100, 1);
  const pa = rings.a.allReduce(ids, 1, v.a);
  const pb = rings.b.allReduce(ids, 1, v.b);
  rings.a.setView(2);
  await assert.rejects(pa, Aborted);
  await assert.rejects(pb, /timeout/);
  // stale messages from view 1 are ignored after the change
  rings.b.setView(2);
  rings.b.deliver('a', new Uint32Array([1, 1, 0, 0]).buffer);
  assert.equal(rings.b.inbox.size, 0);
});
