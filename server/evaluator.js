// Worker thread: scores the swarm's model on held-out MNIST test digits,
// off the coordinator's event loop.
import { parentPort, workerData } from 'node:worker_threads';
import fs from 'node:fs';
import { accuracy } from '../src/nn.js';
import { parseImages, parseLabels, toFloat } from '../src/mnist.js';

const imgs = toFloat(parseImages(fs.readFileSync(workerData.images)).pixels);
const labels = parseLabels(fs.readFileSync(workerData.labels));
parentPort.on('message', ({ step, params, n }) => {
  const t0 = performance.now();
  const acc = accuracy(params, imgs, labels, Math.min(n, labels.length));
  parentPort.postMessage({ step, acc, n: Math.min(n, labels.length), ms: performance.now() - t0 });
});
