// Ring all-reduce over an unreliable, asynchronous message transport.
//
// N devices in a ring each hold a vector (here: a gradient). After 2(N-1)
// rounds, every device holds the elementwise SUM of all N vectors, and every
// device sent and received only 2(N-1)/N of one vector, however large N is.
// This is the algorithm NCCL and Horovod use between GPUs; here the links are
// WebRTC data channels between phones.
//
//   reduce-scatter: the vector is cut into N chunks. In round k, device r sends
//     chunk (r-k) to its right neighbour and adds the chunk (r-k-1) it receives
//     from the left. After N-1 rounds, device r owns the full sum of chunk r+1.
//   all-gather: N-1 more rounds pass the finished chunks around the ring.
//
// Every device ends with BIT-IDENTICAL results: each chunk is summed exactly
// once, in one fixed order, by its owner, and then only copied. That is what
// keeps model replicas from drifting apart without ever comparing them.

import { encode, decode } from './quant.js';

export class Aborted extends Error {}

const HDR = 16; // [view u32][step u32][round u32][kind u32]

export function chunkBounds(n, parts, c) {
  const base = Math.floor(n / parts), extra = n % parts;
  const lo = c * base + Math.min(c, extra);
  return [lo, lo + base + (c < extra ? 1 : 0)];
}

/**
 * One device's side of the ring.
 *   send(toId, ArrayBuffer)  delivers a message to a peer (any order, may fail)
 *   deliver(fromId, buf)     must be called by the transport for every message
 */
export class Ring {
  constructor({ me, send, compress = false, rand = Math.random, timeoutMs = 10000 }) {
    this.me = me;
    this.send = send;
    this.compress = compress;
    this.rand = rand;
    this.timeoutMs = timeoutMs;
    this.inbox = new Map();   // "view/step/round" -> ArrayBuffer (arrived early)
    this.waiting = null;      // { key, resolve, reject }
    this.view = -1;
    this.bytesSent = 0;
  }

  deliver(from, buf) {
    const h = new Uint32Array(buf, 0, 4);
    if (h[0] !== this.view) return; // stale message from an abandoned view
    const key = `${h[0]}/${h[1]}/${h[2]}`;
    const body = buf.slice(HDR);
    if (this.waiting && this.waiting.key === key) {
      const w = this.waiting;
      this.waiting = null;
      w.resolve(body);
    } else this.inbox.set(key, body);
  }

  /** Abandon whatever is in flight (membership changed). */
  setView(view) {
    this.view = view;
    this.inbox.clear();
    if (this.waiting) { const w = this.waiting; this.waiting = null; w.reject(new Aborted(`view changed to ${view}`)); }
  }

  _recv(step, round) {
    const key = `${this.view}/${step}/${round}`;
    const got = this.inbox.get(key);
    if (got) { this.inbox.delete(key); return Promise.resolve(got); }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.waiting && this.waiting.key === key) { this.waiting = null; reject(new Error(`timeout waiting for ${key}`)); }
      }, this.timeoutMs);
      this.waiting = {
        key,
        resolve: (b) => { clearTimeout(timer); resolve(b); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      };
    });
  }

  _pack(step, round, body) {
    const out = new Uint8Array(HDR + body.byteLength);
    new Uint32Array(out.buffer, 0, 4).set([this.view, step, round, 0]);
    out.set(new Uint8Array(body), HDR);
    this.bytesSent += out.byteLength;
    return out.buffer;
  }

  _encodeChunk(x) {
    return this.compress ? encode(x, this.rand) : x.slice().buffer;
  }

  _decodeInto(body, out, add) {
    if (this.compress) return decode(body, out, add);
    const v = new Float32Array(body);
    if (add) for (let i = 0; i < v.length; i++) out[i] += v[i];
    else out.set(v);
  }

  /**
   * Sum `vec` across `members` (ordered ids, all running the same view/step).
   * Resolves with a new Float32Array holding the sum. Rejects with Aborted if
   * the view changes, or with an Error if a neighbour goes silent.
   */
  async allReduce(members, step, vec, view = this.view) {
    // a caller still holding an older view must not touch the current one's messages
    if (view !== this.view) throw new Aborted(`view ${view} is no longer current`);
    const N = members.length;
    const out = Float32Array.from(vec);
    if (N === 1) return out;
    const r = members.indexOf(this.me);
    if (r < 0) throw new Error('not a member of this view');
    const right = members[(r + 1) % N];
    const mod = (a) => ((a % N) + N) % N;
    const chunk = (c) => out.subarray(...chunkBounds(out.length, N, c));
    let round = 0;
    for (let k = 0; k < N - 1; k++, round++) {
      this.send(right, this._pack(step, round, this._encodeChunk(chunk(mod(r - k)))));
      const body = await this._recv(step, round);
      this._decodeInto(body, chunk(mod(r - k - 1)), true);
    }
    // r now owns the full sum of chunk r+1. With compression, the owner keeps the
    // dequantized value it sends, so every replica ends with the same numbers.
    for (let k = 0; k < N - 1; k++, round++) {
      const c = chunk(mod(r + 1 - k));
      const enc = this._encodeChunk(c);
      if (this.compress) decode(enc, c);
      this.send(right, this._pack(step, round, enc));
      const body = await this._recv(step, round);
      this._decodeInto(body, chunk(mod(r - k)), false);
    }
    return out;
  }
}
