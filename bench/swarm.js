// Runs real swarms: every "phone" is a separate headless Chrome profile with its
// own Web Worker and real WebRTC data channels to its ring neighbours.
//   node bench/swarm.js [scenario...]    scenarios: scaling hetero churn int8
// Writes bench/results.json and bench/*.svg.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { startServer } from '../server/server.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME || (fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined);
let port = 8200;

async function swarmRun({ phones, steps, throttle = [], swarmOpts = {}, script = async () => {} }) {
  const srv = startServer({ port: ++port, quiet: true, swarmOpts: { maxSteps: steps, ...swarmOpts } });
  await srv.ready;
  const browser = await chromium.launch({ executablePath: CHROME, args: ['--disable-features=WebRtcHideLocalIpsWithMdns'] });
  const pages = [];
  const addPhone = async (i) => {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    page.on('pageerror', (e) => console.error(`phone ${i}:`, e.message));
    // a slower phone: its worker takes `throttle[i]` times as long per sample
    await page.goto(`http://127.0.0.1:${port}/${throttle[i] ? `?slow=${throttle[i]}` : ''}`);
    pages.push({ page, ctx });
    return { page, ctx };
  };
  for (let i = 0; i < phones; i++) await addPhone(i);
  const t0 = Date.now();
  const sw = srv.swarm;
  const scripted = script({ sw, pages, addPhone, waitStep: (s) => waitFor(() => (sw.history.at(-1)?.step || 0) >= s) });
  await Promise.race([sw.finished, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 15 * 60e3))]);
  await scripted;
  const wall = (Date.now() - t0) / 1000;
  // final model from any live phone, scored on the full 10k test set
  const live = [];
  for (const p of pages) if (!p.page.isClosed()) live.push(p.page);
  const params = await live[0].evaluate(async () => Array.from((await window.flock.worker.call('params')).params));
  const acc = await sw.evaluate(Float32Array.from(params), 10000);
  const out = {
    phones, steps, wall, testAccuracy: acc, divergences: sw.divergences, verifiedSteps: sw.verifiedSteps,
    bytesPerPhonePerStep: mean(sw.snapshot().peers.filter((p) => p.bytesOut).map((p) => p.bytesOut / p.step)),
    history: sw.history, evals: sw.evals, events: sw.events, compress: sw.cfg.compress,
    stepMs: mean(sw.history.slice(-50).map((h, i, a) => (i ? (h.t - a[i - 1].t) * 1000 : null)).filter((x) => x != null)),
  };
  await browser.close();
  srv.close();
  return out;
}

const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
async function waitFor(cond) { while (!cond()) await new Promise((r) => setTimeout(r, 100)); }

const scenarios = {
  // same number of optimizer steps; more phones = bigger global batch
  async scaling() {
    const res = {};
    for (const n of [1, 2, 4]) {
      res[n] = await swarmRun({ phones: n, steps: 300 });
      log(`scaling ${n} phones: acc ${res[n].testAccuracy}, ${res[n].wall.toFixed(0)}s, ${res[n].stepMs.toFixed(0)} ms/step`);
    }
    return res;
  },
  // one phone 4x slower: with and without speed-proportional batches
  async hetero() {
    const res = {};
    for (const rebalance of [false, true]) {
      const r = await swarmRun({ phones: 3, steps: 150, throttle: [0, 0, 4], swarmOpts: { rebalance } });
      res[rebalance ? 'balanced' : 'equal'] = r;
      log(`hetero rebalance=${rebalance}: ${r.stepMs.toFixed(0)} ms/step, acc ${r.testAccuracy}`);
    }
    return res;
  },
  // phones leave mid-training (tab killed) and join late (gets the model synced)
  async churn() {
    const r = await swarmRun({
      phones: 4, steps: 300,
      script: async ({ pages, addPhone, waitStep }) => {
        await waitStep(80);
        await pages[1].ctx.close();          // a phone dies mid-step
        await waitStep(160);
        await addPhone(4);                   // a new phone joins late
        await waitStep(220);
        await pages[3].ctx.close();
      },
    });
    log(`churn: acc ${r.testAccuracy}, divergences ${r.divergences}, verified ${r.verifiedSteps} steps`);
    for (const e of r.events) log(`   ${e.t.toFixed(1)}s ${e.text}`);
    return r;
  },
  async int8() {
    const res = {};
    for (const compress of [false, true]) {
      res[compress ? 'int8' : 'float32'] = await swarmRun({ phones: 4, steps: 300, swarmOpts: { compress } });
      const r = res[compress ? 'int8' : 'float32'];
      log(`${compress ? 'int8' : 'float32'}: ${(r.bytesPerPhonePerStep / 1024).toFixed(1)} KiB/phone/step, acc ${r.testAccuracy}`);
    }
    return res;
  },
};

function log(s) { console.log(s); }

const want = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(scenarios);
const file = path.join(HERE, 'results.json');
const results = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {};
for (const name of want) {
  results[name] = await scenarios[name]();
  fs.writeFileSync(file, JSON.stringify(results, null, 1));
}
process.exit(0);
