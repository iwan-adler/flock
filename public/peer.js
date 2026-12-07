// The phone side of flock: signaling, WebRTC links to ring neighbours, and the
// training loop. Gradient math runs in a Web Worker (src/trainer-worker.js);
// this thread only moves bytes.
import { Ring, Aborted } from '../src/ring.js';

const FRAG = 16 * 1024; // data channel message size that every browser accepts

class Worker2 {
  constructor() {
    this.w = new Worker(new URL('../src/trainer-worker.js', import.meta.url), { type: 'module' });
    this.n = 0;
    this.pending = new Map();
    this.w.onmessage = (e) => { const p = this.pending.get(e.data.id); this.pending.delete(e.data.id); p(e.data.out); };
  }
  call(op, args, transfer = []) {
    const id = ++this.n;
    return new Promise((res) => { this.pending.set(id, res); this.w.postMessage({ id, op, args }, transfer); });
  }
}

/** One WebRTC data channel to another phone, with fragmentation. */
class Link {
  constructor(peer, remote, initiator) {
    this.peer = peer;
    this.remote = remote;
    this.pc = new RTCPeerConnection({ iceServers: peer.iceServers });
    this.queue = [];
    this.parts = [];
    this.msgId = 0;
    this.closed = false;
    this.pc.onicecandidate = (e) => e.candidate && peer.signal(remote, { candidate: e.candidate.toJSON() });
    this.pc.onconnectionstatechange = () => {
      if (['failed', 'closed', 'disconnected'].includes(this.pc.connectionState)) this._fail();
    };
    if (initiator) {
      this._setup(this.pc.createDataChannel('ring', { ordered: true }));
      this.pc.createOffer().then((o) => this.pc.setLocalDescription(o)).then(() => peer.signal(remote, { sdp: this.pc.localDescription.toJSON() }));
    } else this.pc.ondatachannel = (e) => this._setup(e.channel);
    this.opened = new Promise((res) => (this._open = res));
  }

  _setup(dc) {
    this.dc = dc;
    dc.binaryType = 'arraybuffer';
    dc.onopen = () => { this._open(); for (const b of this.queue.splice(0)) this.send(b); };
    dc.onclose = () => this._fail();
    dc.onmessage = (e) => this._frag(e.data);
  }

  async onSignal(data) {
    if (data.sdp) {
      await this.pc.setRemoteDescription(data.sdp);
      if (data.sdp.type === 'offer') {
        await this.pc.setLocalDescription(await this.pc.createAnswer());
        this.peer.signal(this.remote, { sdp: this.pc.localDescription.toJSON() });
      }
    } else if (data.candidate) await this.pc.addIceCandidate(data.candidate).catch(() => {});
  }

  send(buf) {
    if (!this.dc || this.dc.readyState !== 'open') return void this.queue.push(buf);
    const n = Math.ceil(buf.byteLength / FRAG) || 1, id = ++this.msgId;
    for (let i = 0; i < n; i++) {
      const body = new Uint8Array(buf, i * FRAG, Math.min(FRAG, buf.byteLength - i * FRAG));
      const m = new Uint8Array(8 + body.length);
      new Uint32Array(m.buffer, 0, 2).set([id, (i << 16) | n]);
      m.set(body, 8);
      this.dc.send(m.buffer);
    }
    this.peer.stats.bytesOut += buf.byteLength;
  }

  _frag(data) {
    const [, idxN] = new Uint32Array(data, 0, 2);
    const i = idxN >>> 16, n = idxN & 0xffff;
    this.parts[i] = new Uint8Array(data, 8);
    if (i !== n - 1) return;
    const total = this.parts.reduce((s, p) => s + p.length, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const p of this.parts) { out.set(p, off); off += p.length; }
    this.parts = [];
    this.peer.stats.bytesIn += total;
    this.peer.ring.deliver(this.remote, out.buffer);
  }

  _fail() {
    if (this.closed) return;
    this.closed = true;
    this.peer.linkFailed(this.remote);
  }

  close() { this.closed = true; try { this.pc.close(); } catch {} }
}

export class Peer {
  constructor({ url, onUpdate = () => {}, slowdown = 1 }) {
    this.url = url;
    this.slowdown = slowdown;
    this.onUpdate = onUpdate;
    this.links = new Map();
    this.linkWaiters = {};
    this.iceServers = [];
    this.stats = { bytesOut: 0, bytesIn: 0, step: 0, loss: null, computeMs: 0, commMs: 0, batch: 0, rank: -1, members: 0, view: 0, status: 'connecting' };
    this.worker = new Worker2();
    this.ring = new Ring({ me: '', send: (to, buf) => this.links.get(to)?.send(buf), timeoutMs: 8000 });
    this.view = null;
    this.waitState = null;
  }

  update(patch) { Object.assign(this.stats, patch); this.onUpdate(this.stats); }

  start() {
    this.ws = new WebSocket(this.url);
    this.ws.binaryType = 'arraybuffer';
    this.ws.onmessage = (e) => (typeof e.data === 'string' ? this.onMessage(JSON.parse(e.data)) : this.onBinary(e.data));
    this.ws.onclose = () => this.update({ status: 'disconnected' });
    this.ws.onopen = () => this.send({ t: 'hello', ua: navigator.userAgent, cores: navigator.hardwareConcurrency || 1 });
  }

  send(msg) { if (this.ws.readyState === 1) this.ws.send(JSON.stringify(msg)); }
  signal(to, data) { this.send({ t: 'signal', to, data }); }

  link(remote) {
    let l = this.links.get(remote);
    if (!l || l.closed) {
      l = new Link(this, remote, this.id < remote);
      this.links.set(remote, l);
    }
    return l;
  }

  linkFailed(remote) {
    if (this.view && this.view.members.includes(remote)) this.send({ t: 'suspect', view: this.view.view, peer: remote });
  }

  async onMessage(m) {
    if (m.t === 'welcome') {
      this.id = m.id;
      this.ring.me = m.id;
      this.config = m.config;
      this.iceServers = m.config.iceServers || [];
      this.ring.compress = !!m.config.compress;
      this.update({ status: 'downloading data', id: m.id });
      const shard = await fetch(m.shardUrl).then((r) => r.arrayBuffer());
      const info = await this.worker.call('init', { seed: m.config.seed, shard }, [shard]);
      this.update({ status: 'waiting for the swarm', samples: info.samples });
      this.send({ t: 'data-ready' });
    } else if (m.t === 'signal') {
      // the lower id initiates; an offer from a lower id creates our side here
      let l = this.links.get(m.from);
      if (!l || l.closed || (m.data.sdp && m.data.sdp.type === 'offer')) {
        if (l) l.close();
        l = new Link(this, m.from, false);
        this.links.set(m.from, l);
        for (const f of (this.linkWaiters[m.from] || []).splice(0)) f(l);
      }
      await l.onSignal(m.data);
    } else if (m.t === 'view') {
      this.view = m;
      this.ring.setView(m.view); // aborts any reduction in flight
      const r = m.members.indexOf(this.id);
      this.update({ status: 'joining ring', rank: r, members: m.members.length, view: m.view, batch: m.batches[r] });
      const N = m.members.length;
      const nbrs = N > 1 ? [...new Set([m.members[(r + 1) % N], m.members[(r - 1 + N) % N]])] : [];
      for (const [id, l] of this.links) if (!m.members.includes(id)) { l.close(); this.links.delete(id); }
      await Promise.all(nbrs.map((id) => (this.id < id ? this.link(id) : this.waitLink(id)).opened));
      if (this.view.view !== m.view) return;
      const st = await this.worker.call('status');
      this.send({ t: 'joined', view: m.view, step: st.step, checksum: st.checksum });
    } else if (m.t === 'start') {
      if (!this.view || m.view !== this.view.view) return;
      if (m.source === this.id && m.needState.length) {
        const { state } = await this.worker.call('getState');
        const out = new Uint8Array(8 + state.byteLength);
        new Uint32Array(out.buffer, 0, 2).set([1, m.view]);
        out.set(new Uint8Array(state), 8);
        this.ws.send(out.buffer);
      }
      if (m.needState.includes(this.id)) {
        this.update({ status: 'syncing model' });
        const state = await new Promise((res) => (this.waitState = { view: m.view, res }));
        if (!state) return;
        await this.worker.call('setState', { state }, [state]);
      }
      this.lr = m.lr;
      this.loop(m.view);
    } else if (m.t === 'stop') {
      this.view = null;
      this.ring.setView(-1);
      this.update({ status: 'stopped' });
    }
  }

  waitLink(id) {
    // the higher id waits for the lower id's offer to create the link
    const l = this.links.get(id);
    if (l && !l.closed) return l;
    return { opened: new Promise((res) => (this.linkWaiters[id] ||= []).push(res)).then((x) => x.opened) };
  }

  onBinary(buf) {
    const [kind, view] = new Uint32Array(buf, 0, 2);
    if (kind === 1 && this.waitState && this.waitState.view === view) {
      const w = this.waitState;
      this.waitState = null;
      w.res(buf.slice(8));
    }
  }

  async loop(view) {
    const v = this.view, r = v.members.indexOf(this.id), batch = v.batches[r];
    this.update({ status: 'training' });
    while (this.view === v) {
      const st = await this.worker.call('status');
      const at = st.step + 1;
      const t0 = performance.now();
      const { vec, ms } = await this.worker.call('grad', { at, batch, salt: v.salts[r], slowdown: this.slowdown });
      const t1 = performance.now();
      if (this.view !== v) return;
      let sum;
      try {
        sum = await this.ring.allReduce(v.members, at, vec, v.view);
      } catch (e) {
        if (!(e instanceof Aborted) && this.view === v) this.send({ t: 'suspect', view, reason: String(e.message) });
        return;
      }
      const t2 = performance.now();
      if (this.view !== v) return;
      const res = await this.worker.call('apply', { sum, lr: this.lr }, [sum.buffer]);
      this.update({ step: res.step, loss: res.loss, computeMs: ms, commMs: t2 - t1, stepMs: t2 - t0 });
      this.send({ t: 'step', view, step: res.step, loss: res.loss, count: res.count, batch, computeMs: ms, commMs: t2 - t1, checksum: res.checksum, bytesOut: this.stats.bytesOut });
      if (r === 0 && res.step % this.config.evalEvery === 0) {
        const { params } = await this.worker.call('params');
        const out = new Uint8Array(8 + params.byteLength);
        new Uint32Array(out.buffer, 0, 2).set([2, res.step]);
        out.set(new Uint8Array(params.buffer), 8);
        this.ws.send(out.buffer);
      }
    }
  }
}
