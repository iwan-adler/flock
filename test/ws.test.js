import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { attach } from '../server/ws.js';

test('websocket server talks to the standard client: text, large binary, close', async () => {
  const server = http.createServer();
  attach(server, '/ws', (conn) => conn.on('message', (m) => conn.send(typeof m === 'string' ? m.toUpperCase() : m.reverse())));
  await new Promise((r) => server.listen(0, r));
  const ws = new WebSocket(`ws://127.0.0.1:${server.address().port}/ws`);
  ws.binaryType = 'arraybuffer';
  const got = [];
  const done = new Promise((r) => { ws.onmessage = (e) => { got.push(e.data); if (got.length === 2) r(); }; });
  await new Promise((r) => (ws.onopen = r));
  ws.send('hello');
  const big = new Uint8Array(300000).map((_, i) => i % 251); // > 64 KiB: 8-byte length
  ws.send(big);
  await done;
  assert.equal(got[0], 'HELLO');
  assert.deepEqual(new Uint8Array(got[1]), big.slice().reverse());
  ws.close();
  server.close();
});
