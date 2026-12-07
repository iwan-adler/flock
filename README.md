# flock

**Turn a room full of phones into one training cluster.** Open a web page on any
phone and it joins a swarm that trains one neural network together: every phone
computes gradients on its own slice of the data, and the phones average them
*directly with each other* over WebRTC, with a ring all-reduce, the algorithm
GPU clusters use. The server never sees a gradient. It only introduces the
phones to each other.

Phones die, sleep, and walk out of the room, so the swarm is built for it: a
phone can vanish mid-step and the others re-form the ring and keep going in
about 0.2 s; a phone that joins late gets the current model streamed to it and
starts contributing on the next step; a slow phone gets a smaller share of the
batch instead of stalling everyone. After every single step, every phone proves
it holds **bit-identical** weights.

![dashboard](docs/dashboard.png)

```
npm install
./scripts/fetch-mnist.sh            # MNIST, 11 MB
npm start                           # coordinator on :8080
# phones:    open http://<your-laptop-ip>:8080/ on each phone (same Wi-Fi)
# dashboard: http://<your-laptop-ip>:8080/dashboard
```

No frameworks: the CNN (forward and backward), the ring all-reduce, 8-bit
gradient compression, the WebSocket server and the membership protocol are all
written from scratch. The only dependency is Playwright, for the benchmarks.

<img src="docs/phone.png" width="260" align="right">

## How it works

**The model** (`src/nn.js`) is a small CNN, conv5x5(8) → pool → conv5x5(16) →
pool → dense(64) → dense(10), 54,314 parameters, with a hand-written backward
pass (checked against finite differences in `test/nn.test.js`). All parameters
live in one `Float32Array`, so a gradient is one flat buffer. It trains in a
Web Worker so the phone's page stays responsive.

**Ring all-reduce** (`src/ring.js`). N phones sit in a ring. The gradient is cut
into N chunks. In N−1 rounds of *reduce-scatter*, each phone sends one chunk to
its right neighbour and adds the chunk arriving from its left; afterwards phone
r owns the complete sum of chunk r+1. N−1 rounds of *all-gather* pass the
finished chunks around. Every phone sends `2(N−1)/N` gradients' worth of data
per step, **independent of how many phones there are**: with 4 phones each one
sends 318 KiB per step, not 3 × 212 KiB.

**Bit-identical replicas, for free.** Each chunk's sum is computed exactly once,
in one fixed order, by its owner, and then only copied. So every phone applies
the *same* float32 update and the replicas never drift, without ever comparing
weights. The coordinator checks anyway: each phone reports an FNV hash of its
weights after every step, and the dashboard counts verified steps
(0 divergences in every benchmark run).

**Membership** (`server/swarm.js`). The coordinator keeps a numbered *view*:
the ordered list of phones in the ring, each phone's batch size and a sampling
seed. When anyone joins or leaves:

1. it installs view v+1; every phone aborts any all-reduce in flight (messages
   carry the view number, so stragglers from the old ring are ignored),
2. phones open WebRTC data channels to their new neighbours and report the last
   step they completed and the hash of their weights,
3. the coordinator picks a phone with the highest step as the source (all of
   them are identical) and streams its weights and optimizer state to every
   phone that is behind, including newcomers,
4. everyone resumes from the same step.

A phone that dies mid-step is noticed by its WebSocket closing or by a
neighbour timing out on a chunk; the coordinator pings the ring to find who is
really gone.

**Slow phones.** Synchronous training waits for the slowest phone. Each phone
reports its compute speed; when the slowest one takes 1.5x longer than the
fastest, the coordinator re-splits the global batch in proportion to speed
(phones send the *sum* of their gradients and a sample count, so unequal
batches still average correctly).

**Compression** (`src/quant.js`, `--int8`). Gradients travel as int8 with one
scale per 256 values and *stochastic rounding*, which is unbiased: the error is
just a little extra gradient noise. 3.9x less traffic.

**Zero-dependency server.** `server/ws.js` is an RFC 6455 WebSocket server
(handshake, masking, fragmentation, ping/pong) in under 100 lines, tested against
Node's built-in WebSocket client.

## Benchmarks

`node bench/swarm.js` launches real swarms: every phone is a separate headless
Chrome profile with its own Web Worker and real WebRTC data channels on
localhost. All runs on one 4-vCPU cloud VM, so the "phones" share four cores.

**Scaling** (300 steps, 32 samples per phone per step, `bench/results.json`):

| phones | global batch | ms / step | samples / s | test accuracy |
|---:|---:|---:|---:|---:|
| 1 | 32 | 145 | 221 | 93.0% |
| 2 | 64 | 174 | 368 | 96.1% |
| 4 | 128 | 246 | 520 | 97.8% |

Throughput grows 2.4x with 4 phones even though they share the same 4 cores
here; on real phones each brings its own CPU, and the only shared cost is the
ring traffic.

**A slow phone** (3 phones, one simulated as 4x slower):

| | batches | ms / step |
|---|---|---:|
| equal batches | 32 / 32 / 32 | 575 |
| speed-proportional | 44 / 41 / 11 (chosen automatically after 30 steps) | **254** |

**Phones dying and joining** (4 phones, 300 steps): at step 80 a phone's browser
is killed mid-step; at step 161 a new phone joins; at step 220 another dies.

```
 20.6s  p002 left
 20.8s  view 2: 3 phones [p002 left]                 step 80 -> 81 took 0.39 s (normal: 0.22 s)
 36.2s  view 3: 4 phones [p005 joined]
 36.2s  syncing model (step 161) from p001 to p005    p005 trains from step 162
 51.6s  p004 left
 51.8s  view 4: 3 phones [p004 left]
 69.4s  finished at step 300: 97.6% test accuracy, 300/300 steps verified bit-identical
```

**Compression** (4 phones, 300 steps):

| gradients as | sent per phone per step | test accuracy |
|---|---:|---:|
| float32 | 318 KiB | 97.8% |
| int8 + stochastic rounding | 81 KiB | 97.3% |

## Tests

```
npm test                           # gradient check, ring all-reduce (2-8 devices, out-of-order
                                   # delivery, aborts, dead neighbours), int8 bias, WebSocket server
node bench/swarm.js churn          # the end-to-end swarm above
```

## Layout

```
src/nn.js              CNN with hand-written backprop, SGD, weight hashing
src/ring.js            ring all-reduce over any message transport
src/quant.js           int8 compression with stochastic rounding
src/trainer-worker.js  per-phone Web Worker: data shard + model replica
public/peer.js         phone side: signaling, WebRTC links, training loop
public/index.html      what a phone shows
public/dashboard.html  live ring, loss/accuracy, per-phone stats
server/swarm.js        membership views, batch balancing, model sync, verification
server/ws.js           WebSocket server from scratch
server/server.js       HTTP, data shards, evaluator thread
bench/swarm.js         headless-Chrome swarms: scaling, slow phone, churn, int8
```

## Limits

* Phones must reach each other directly. On one Wi-Fi network that works; across
  networks you would add a TURN server (`iceServers` is passed through).
* The coordinator is a single point of failure; the phones are not.
* MNIST and a small CNN keep a phone's step around 100 ms. The protocol does not
  care about model size, but phone memory and bandwidth do.

MIT licensed.
