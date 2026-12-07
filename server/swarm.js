// The coordinator. It never sees a gradient: it introduces phones to each other
// (WebRTC signaling), decides who is in the ring (membership "views"), balances
// batch sizes so slow phones don't stall fast ones, and re-syncs the model to
// phones that join late. All training traffic flows phone-to-phone.
import { NPARAMS, checksum } from '../src/nn.js';

export class Swarm {
  constructor({ seed = 1, perPeerBatch = 32, baseLr = 0.05, compress = false, evalEvery = 25, joinTimeoutMs = 6000, rebalance = true, maxSteps = 0, log = () => {} } = {}) {
    this.cfg = { seed, perPeerBatch, baseLr, compress, evalEvery, joinTimeoutMs, rebalance, maxSteps };
    this.finished = new Promise((r) => (this._finish = r));
    this.log = log;
    this.peers = new Map();       // id -> { conn, order, ready, speed, shard, last }
    this.order = 0;
    this.view = { view: 0, members: [], batches: [], salts: [] };
    this.joinedReports = null;    // id -> { step, checksum } for the view being installed
    this.needState = [];
    this.running = false;
    this.history = [];            // { step, loss, members, ms, t }
    this.evals = [];              // { step, acc, t }
    this.events = [];             // { t, text }
    this.stepReports = new Map(); // step -> Map(id -> checksum)
    this.divergences = 0;
    this.verifiedSteps = 0;
    this.t0 = Date.now();
    this.onParams = null;         // (step, Float32Array) => void
  }

  event(text) { this.events.push({ t: (Date.now() - this.t0) / 1000, text }); this.log(text); }

  // ------------------------------------------------------------------ connections
  connect(conn) {
    const id = 'p' + (++this.order).toString().padStart(3, '0');
    const p = { id, conn, order: this.order, ready: false, speed: null, shard: (this.order - 1) % 10, stats: {}, alive: true };
    this.peers.set(id, p);
    conn.on('message', (m) => (typeof m === 'string' ? this.onMessage(p, JSON.parse(m)) : this.onBinary(p, m)));
    conn.on('close', () => this.disconnect(p, 'left'));
    conn.on('pong', () => (p.alive = true));
    return p;
  }

  disconnect(p, why) {
    if (!this.peers.has(p.id)) return;
    this.peers.delete(p.id);
    this.event(`${p.id} ${why}`);
    if (this.view.members.includes(p.id)) this.reconfigure(`${p.id} ${why}`);
  }

  send(p, msg) { p.conn.send(JSON.stringify(msg)); }

  onMessage(p, m) {
    switch (m.t) {
      case 'hello':
        p.ua = m.ua;
        this.send(p, { t: 'welcome', id: p.id, shardUrl: `/data/shard/${p.shard}`, config: { seed: this.cfg.seed, compress: this.cfg.compress, evalEvery: this.cfg.evalEvery } });
        this.event(`${p.id} connected`);
        break;
      case 'data-ready':
        p.ready = true;
        this.reconfigure(`${p.id} joined`);
        break;
      case 'signal': {
        const to = this.peers.get(m.to);
        if (to) this.send(to, { t: 'signal', from: p.id, data: m.data });
        break;
      }
      case 'joined': this.onJoined(p, m); break;
      case 'step': this.onStep(p, m); break;
      case 'suspect': if (m.view === this.view.view) this.suspect(p, m); break;
    }
  }

  onBinary(p, buf) {
    const kind = buf.readUInt32LE(0), tag = buf.readUInt32LE(4);
    if (kind === 1 && tag === this.view.view) {
      // model state from the sync source: forward to every phone that needs it
      for (const id of this.needState) { const q = this.peers.get(id); if (q) q.conn.send(buf); }
    } else if (kind === 2 && this.onParams) {
      const f = new Float32Array(buf.buffer.slice(buf.byteOffset + 8, buf.byteOffset + buf.length));
      this.onParams(tag, f);
    }
  }

  // ------------------------------------------------------------------ membership
  reconfigure(reason) {
    clearTimeout(this.reconfTimer);
    // debounce: phones often arrive (or vanish) in bursts
    this.reconfTimer = setTimeout(() => this.installView(reason), 150);
  }

  installView(reason) {
    clearTimeout(this.joinTimer);
    const members = [...this.peers.values()].filter((p) => p.ready).sort((a, b) => a.order - b.order);
    const v = this.view.view + 1;
    const batches = this.allocate(members);
    // a fresh random salt per (view, member) so no two phones ever draw the same samples
    const salts = members.map((_, i) => (Math.imul(v, 0x9e3779b1) ^ Math.imul(i + 1, 0x85ebca77)) >>> 0);
    this.view = { view: v, members: members.map((p) => p.id), batches, salts };
    this.joinedReports = new Map();
    this.running = false;
    if (!members.length) return;
    this.event(`view ${v}: ${members.length} phone${members.length > 1 ? 's' : ''} [${reason}] batches ${batches.join('/')}`);
    for (const p of members) this.send(p, { t: 'view', ...this.view });
    this.joinTimer = setTimeout(() => {
      // anyone who couldn't join the ring in time is dropped from this view
      const missing = this.view.members.filter((id) => !this.joinedReports.has(id));
      for (const id of missing) { const p = this.peers.get(id); if (p) p.ready = false; this.event(`${id} could not join the ring; benched`); setTimeout(() => { if (this.peers.has(id)) { p.ready = true; this.reconfigure(`${id} retry`); } }, 5000); }
      if (missing.length) this.reconfigure('join timeout');
    }, this.cfg.joinTimeoutMs);
  }

  /** Split the global batch in proportion to each phone's measured speed. */
  allocate(members) {
    const G = this.cfg.perPeerBatch * members.length;
    const known = members.filter((p) => p.speed);
    const avg = known.length ? known.reduce((s, p) => s + p.speed, 0) / known.length : 1;
    const speeds = members.map((p) => p.speed || avg);
    const tot = speeds.reduce((a, b) => a + b, 0);
    const b = speeds.map((s) => Math.max(4, Math.round((G * s) / tot)));
    return b;
  }

  onJoined(p, m) {
    if (m.view !== this.view.view || !this.joinedReports) return;
    this.joinedReports.set(p.id, { step: m.step, checksum: m.checksum });
    if (this.joinedReports.size < this.view.members.length) return;
    clearTimeout(this.joinTimer);
    // The model to continue from: any member that finished the most steps. All
    // members that completed step s hold bit-identical weights, so any one will do.
    let source = null;
    for (const id of this.view.members) {
      const r = this.joinedReports.get(id);
      if (!source || r.step > this.joinedReports.get(source).step) source = id;
    }
    const src = this.joinedReports.get(source);
    this.needState = this.view.members.filter((id) => {
      const r = this.joinedReports.get(id);
      return r.step !== src.step || r.checksum !== src.checksum;
    });
    if (this.needState.length) this.event(`syncing model (step ${src.step}) from ${source} to ${this.needState.join(', ')}`);
    const G = this.view.batches.reduce((a, b) => a + b, 0);
    const lr = this.cfg.baseLr * Math.sqrt(G / this.cfg.perPeerBatch);
    this.running = true;
    this.viewStart = { t: Date.now(), step: src.step };
    for (const id of this.view.members) this.send(this.peers.get(id), { t: 'start', view: this.view.view, step: src.step, source, needState: this.needState, lr });
  }

  suspect(p, m) {
    // a ring link broke or timed out: find out who is actually gone
    this.event(`${p.id} reports a broken ring (${m.reason || 'link down ' + (m.peer || '')})`);
    for (const id of this.view.members) { const q = this.peers.get(id); if (q) { q.alive = false; q.conn.ping(); } }
    setTimeout(() => {
      for (const id of this.view.members) { const q = this.peers.get(id); if (q && !q.alive) { q.conn.close(); this.disconnect(q, 'unresponsive'); } }
      this.reconfigure('ring repair');
    }, 1500);
  }

  // ------------------------------------------------------------------ progress
  onStep(p, m) {
    if (m.view !== this.view.view) return;
    const speed = m.batch / Math.max(1, m.computeMs); // samples per ms
    p.speed = p.speed ? 0.9 * p.speed + 0.1 * speed : speed;
    p.stats = { step: m.step, computeMs: m.computeMs, commMs: m.commMs, batch: m.batch, bytesOut: m.bytesOut };
    // every member reports a checksum of its weights after every step: verify the replicas agree
    let reps = this.stepReports.get(m.step);
    if (!reps) this.stepReports.set(m.step, (reps = new Map()));
    reps.set(p.id, m.checksum);
    if (reps.size === this.view.members.length) {
      if (new Set(reps.values()).size !== 1) { this.divergences++; this.event(`replicas DIVERGED at step ${m.step}`); }
      else this.verifiedSteps++;
      this.stepReports.delete(m.step);
      for (const s of this.stepReports.keys()) if (s < m.step - 5) this.stepReports.delete(s);
    }
    if (p.id === this.view.members[0]) {
      this.history.push({ step: m.step, loss: m.loss, members: this.view.members.length, global: m.count, t: (Date.now() - this.t0) / 1000 });
      this.maybeRebalance(m.step);
      if (this.cfg.maxSteps && m.step >= this.cfg.maxSteps && this.running) {
        this.running = false;
        for (const id of this.view.members) { const q = this.peers.get(id); if (q) this.send(q, { t: 'stop' }); }
        this.event(`finished at step ${m.step}`);
        this._finish(m.step);
      }
    }
  }

  maybeRebalance(step) {
    if (!this.cfg.rebalance || step - this.viewStart.step < 30) return;
    const members = this.view.members.map((id) => this.peers.get(id));
    if (members.some((p) => !p || !p.speed)) return;
    const ms = members.map((p, i) => this.view.batches[i] / p.speed);
    const hi = Math.max(...ms), lo = Math.min(...ms);
    // only worth a view change if the new split differs noticeably from the current one
    const next = this.allocate(members);
    const moved = Math.max(...next.map((b, i) => Math.abs(b - this.view.batches[i])));
    if (hi / lo > 1.5 && moved >= Math.max(3, 0.15 * this.cfg.perPeerBatch)) {
      this.reconfigure(`rebalance: slowest phone takes ${(hi / lo).toFixed(1)}x longer`);
    }
  }

  snapshot() {
    return {
      view: this.view,
      running: this.running,
      peers: [...this.peers.values()].map((p) => ({ id: p.id, ready: p.ready, ua: p.ua, speed: p.speed, ...p.stats, inRing: this.view.members.includes(p.id) })),
      history: this.history.slice(-600),
      evals: this.evals,
      events: this.events.slice(-30),
      divergences: this.divergences,
      verifiedSteps: this.verifiedSteps,
      nparams: NPARAMS,
      compress: this.cfg.compress,
    };
  }
}

export { checksum };
