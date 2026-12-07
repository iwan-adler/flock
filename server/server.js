// flock coordinator: serves the phone page and dashboard, data shards, and the
// signaling WebSocket. Usage: node server/server.js [--port 8080] [--int8]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { Worker } from 'node:worker_threads';
import { fileURLToPath } from 'node:url';
import { attach } from './ws.js';
import { Swarm } from './swarm.js';
import { parseImages, parseLabels } from '../src/mnist.js';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml' };
const SHARDS = 10;

export function loadShards(dir = path.join(ROOT, 'data')) {
  const img = parseImages(fs.readFileSync(path.join(dir, 'train-images-idx3-ubyte')));
  const lab = parseLabels(fs.readFileSync(path.join(dir, 'train-labels-idx1-ubyte')));
  const per = Math.floor(img.n / SHARDS);
  return Array.from({ length: SHARDS }, (_, s) => {
    const buf = Buffer.alloc(4 + per + per * 784);
    buf.writeUInt32LE(per, 0);
    buf.set(lab.subarray(s * per, (s + 1) * per), 4);
    buf.set(img.pixels.subarray(s * per * 784, (s + 1) * per * 784), 4 + per);
    return buf;
  });
}

export function startServer({ port = 8080, swarmOpts = {}, evalN = 2000, quiet = false } = {}) {
  const shards = loadShards();
  const swarm = new Swarm({ ...swarmOpts, log: quiet ? () => {} : (t) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${t}`) });
  const evaluator = new Worker(path.join(ROOT, 'server/evaluator.js'), {
    workerData: { images: path.join(ROOT, 'data/t10k-images-idx3-ubyte'), labels: path.join(ROOT, 'data/t10k-labels-idx1-ubyte') },
  });
  let evalBusy = false;
  swarm.latestParams = null;
  swarm.onParams = (step, params) => {
    swarm.latestParams = { step, params };
    if (evalBusy) return;
    evalBusy = true;
    evaluator.postMessage({ step, params, n: evalN });
  };
  evaluator.on('message', (r) => { evalBusy = false; swarm.evals.push({ step: r.step, acc: r.acc, t: (Date.now() - swarm.t0) / 1000 }); });
  swarm.evaluate = (params, n = 10000) => new Promise((res) => {
    const w = new Worker(path.join(ROOT, 'server/evaluator.js'), { workerData: { images: path.join(ROOT, 'data/t10k-images-idx3-ubyte'), labels: path.join(ROOT, 'data/t10k-labels-idx1-ubyte') } });
    w.once('message', (r) => { w.terminate(); res(r.acc); });
    w.postMessage({ step: 0, params, n });
  });

  const observers = new Set();
  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://x');
    const m = u.pathname.match(/^\/data\/shard\/(\d+)$/);
    if (m) {
      const s = shards[Number(m[1]) % SHARDS];
      res.writeHead(200, { 'content-type': 'application/octet-stream', 'content-length': s.length });
      return res.end(s);
    }
    if (u.pathname === '/api/state') {
      res.writeHead(200, { 'content-type': 'application/json' });
      return res.end(JSON.stringify(swarm.snapshot()));
    }
    let file = u.pathname === '/' ? '/public/index.html' : u.pathname === '/dashboard' ? '/public/dashboard.html' : u.pathname;
    if (!/^\/(public|src)\/[\w.-]+$/.test(file)) { res.writeHead(404); return res.end('not found'); }
    fs.readFile(path.join(ROOT, file), (err, data) => {
      if (err) { res.writeHead(404); return res.end('not found'); }
      res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cache-control': 'no-store' });
      res.end(data);
    });
  });
  attach(server, '/ws', (conn, req) => {
    if (new URL(req.url, 'http://x').searchParams.has('observe')) {
      observers.add(conn);
      conn.on('close', () => observers.delete(conn));
      return;
    }
    swarm.connect(conn);
  });
  const tick = setInterval(() => { if (observers.size) { const s = JSON.stringify(swarm.snapshot()); for (const o of observers) o.send(s); } }, 500);
  const ready = new Promise((r) => server.listen(port, '0.0.0.0', r));
  return {
    swarm, server, ready,
    close: () => { clearInterval(tick); evaluator.terminate(); for (const p of swarm.peers.values()) p.conn.close(); for (const o of observers) o.close(); server.close(); },
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const port = Number(args[args.indexOf('--port') + 1]) || 8080;
  const { ready } = startServer({ port, swarmOpts: { compress: args.includes('--int8') } });
  await ready;
  const ips = Object.values(os.networkInterfaces()).flat().filter((i) => i && i.family === 'IPv4' && !i.internal).map((i) => i.address);
  console.log(`flock coordinator on :${port}`);
  for (const ip of ips) console.log(`  phones:    http://${ip}:${port}/\n  dashboard: http://${ip}:${port}/dashboard`);
}
