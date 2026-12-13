# Splitting a model across machines

`serve --mesh` runs one model whose decoder layers are split into contiguous
spans: the serving machine (the head) holds the first span, each worker
(`tachyon-cli worker`) holds the next one. This is pipeline parallelism. Every
machine keeps only its own layers' weights and its own KV and recurrent state;
per token the head runs its span, sends the boundary state to the first
worker, takes the result back, sends it to the next worker, and so on. The
last worker returns the next token (greedy requests) or the logits (sampled
requests).

Each stage runs the same layer code as a single machine, the boundary is
copied bit for bit, and the head cuts a prompt into the same prefill chunks one
machine does (a row's bits depend on the chunk it was computed in), so a split
model produces the same tokens as one machine holding all of it at the same
`TACHYON_PREFILL_CHUNK`.

## When it helps

It buys capacity, not speed. A model that does not fit in one machine's
memory can run at all; a single request is never faster than on one machine
that holds the whole model, because the stages run one after another and every
worker adds a network round trip to every decode token:

```text
per token = sum of stage compute + one round trip per worker
```

The round trip carries about 24 KiB each way for Qwen4-35B-A3B (four bf16
streams of 2048 plus the pending residual). Measure it before splitting:

```sh
tachyon-cli mesh-ping worker-host:9101
```

Two processes on one Mac over loopback: 24 KiB each way, p50 0.06 ms per round
trip. A wired network adds a fraction of a millisecond per worker; Wi-Fi adds
milliseconds with spikes, so prefer a cable.

Sampled requests (temperature above 0, logprobs, structured output) bring the
full logits back from the last worker, about 1 MB per token; greedy requests
bring back one token id.

Without `--mesh-split` the head splits the layers in proportion to the memory
each machine offers (`--mesh-mem-gb` on the head, `--mem-gb` on a worker,
three quarters of physical memory by default) and refuses to split a model
that fits on the head alone.

`--mesh-balance B` plans by preference instead, from 0 (speed) to 1 (economy
of the head's memory). At 0 the head keeps as many leading layers as its
offer holds, and a model that fits runs on the head alone: workers that get
no layer stay out of the pipeline. At 1 it keeps as few as leave the rest
within the workers' offers. In between its share moves linearly. The workers
split what the head leaves in proportion to their offers.

The desktop app has these settings under Server settings, Mesh: the workers, a
token generator, and the balance as a slider from speed to save memory. It
also runs a worker; see "From the desktop app" below.

## Run

A worker either holds its own copy of the head's checkpoint or gets its
layers from the head (see "Layers from the head" below). The head compares
copies by `config.json`, weight index, shard sizes and shard headers (tensor
bytes are not compared). Pick one token of at least 16 characters and use it
everywhere:

```sh
export TACHYON_MESH_TOKEN=$(openssl rand -hex 16)
```

On each worker:

```sh
tachyon-cli worker --listen 0.0.0.0:9101
```

On the head:

```sh
tachyon-cli serve --mesh worker-a:9101,worker-b:9101
tachyon-cli serve --mesh worker-a:9101 --mesh-split 0..20,20..40
```

The head lists its workers in pipeline order; with `--mesh-split` the first
span is the head's. A worker started with `--layers A..B` loads that span at
once and accepts only it; without `--layers` it loads the span the head
assigns and keeps it loaded for the next head.

A worker started with `--cache DIR` needs no copy:

```sh
tachyon-cli worker --listen 0.0.0.0:9101 --cache ~/.cache/tachyon-mesh
```

Two processes on one machine, for testing:

```sh
tachyon-cli worker --layers 20..40 &
tachyon-cli serve --mesh 127.0.0.1:9101 --mesh-split 0..20,20..40
```

`TACHYON_MESH_TRACE=1` on the head prints every step: local time, each
worker's wall and compute time, and the total.

## Layers from the head

A worker with `--cache DIR` takes a head whose checkpoint it lacks: once the
head assigns its span, the worker asks for the parts that span needs and the
head sends them over the same encrypted link. The parts are `config.json`,
the tensors outside the decoder layers (embedding, output head, norms; the
vision tower stays behind, since no stage loads it) and one safetensors file
per decoder layer, with the tensors' bytes as they are in the head's shards.
The worker keeps them in `DIR/<head's checkpoint fingerprint>/` with a weight
index of what it has and loads its stage from there as from a checkpoint.

- Only the missing parts travel. The next head with the same checkpoint
  sends nothing, and a new span sends only the layers the worker does not
  hold.
- A part arrives in a `.part` file; an interrupted transfer resumes where it
  stopped on the next connection. A part whose SHA-256 differs from the
  head's is deleted and sent again next time.
- The cache holds at most `--cache-gb` (default: the memory the worker
  offers). To fit a span it drops the checkpoints of other heads, the one used
  longest ago first, then this checkpoint's layers outside the span; a span
  that still does not fit fails its load with the shortfall. It counts and
  drops only its own folders (a fingerprint name with its `.used` marker), so
  anything else in `DIR` stays.
- The head sends a worker only the parts of the span it assigned, one worker
  at a time, after its own layers are loaded. Both sides print progress at
  every tenth: `mesh: worker ADDR has X of Y GB` on the head, `mesh worker:
  received X of Y GB` on the worker.
- A worker with its own copy loads from it for a head with the same
  checkpoint and receives only for a head with another one. Without
  `--cache`, a head with another checkpoint is refused as before.

## Workers without MLX

`tachyon-worker` holds a span on the CPU with the portable backend, on any
system it builds for: Linux, Windows, Android. The head stays on MLX.

```sh
cargo build --release -p tachyon-portable --features mesh --bin tachyon-worker
tachyon-worker --listen 0.0.0.0:9101 --model DIR --layers 36..40
```

A CPU worker is much slower than MLX. On aarch64 run it with
`--kernels neon-i8` (int8 dot products, `docs/BACKENDS.md`): the same tokens
as `cpu`, about three times faster on an Apple Silicon CPU. Measured with
Qwen4-35B-A3B, an MLX head on layers 0..36 and a worker on 36..40, three
chat requests of 96, 96 and 60 tokens (median decode step):

| worker | worker compute, 4 layers | whole mesh |
|---|---|---|
| Apple Silicon CPU, same Mac, `cpu` | 28 ms | 24.5 tok/s |
| Apple Silicon CPU, same Mac, `neon-i8` | 10 ms | 43.8 tok/s |
| Snapdragon 860 phone over USB, `cpu` | 321 ms | 2.9 tok/s |
| Snapdragon 860 phone over USB, `neon-i8` | 177 ms | 5.1 tok/s |

The same Mac on MLX runs 36 layers in 12 to 20 ms. Give a CPU worker only
the layers that fit nowhere faster. Some Android phones run a process started
from `adb shell` at background clocks, so a phone worker there can be several
times slower than the same phone in a foreground app.

It takes the same `--listen`, `--model`, `--layers`, `--mem-gb`, `--cache` and
`--cache-gb` as `tachyon-cli worker`, and `--kernels` to pick a portable
kernel set. It
computes in f32 and sends bf16 boundaries; its rows are close to an MLX
stage's but not equal, so a mesh with a CPU worker can pick other tokens than
one machine, and its attention is dense where MLX uses sparse attention at
long context.

On an Android phone (arm64), build with the NDK and run the worker from
`adb shell`:

```sh
NDK=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK/aarch64-linux-android30-clang
export CC_aarch64_linux_android=$NDK/aarch64-linux-android30-clang
export CXX_aarch64_linux_android=$NDK/aarch64-linux-android30-clang++
export AR_aarch64_linux_android=$NDK/llvm-ar
export CXXSTDLIB_aarch64_linux_android=c++_static
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-lc++abi"
cargo build --release --target aarch64-linux-android \
  -p tachyon-portable --features mesh --bin tachyon-worker

tools/mesh/push_span.py SERIAL 36..40
adb -s SERIAL push target/aarch64-linux-android/release/tachyon-worker /data/local/tmp/
adb -s SERIAL forward tcp:9201 tcp:9101
adb -s SERIAL shell "cd /data/local/tmp && TACHYON_MESH_TOKEN=... \
  ./tachyon-worker --model /data/local/tmp/qwen4-35b --layers 36..40 \
  --kernels neon-i8"
tachyon-cli serve --mesh 127.0.0.1:9201 --mesh-split 0..36,36..40
```

A worker reads only its own layers' bytes, but checks the checkpoint by
every shard's size and header. `tools/mesh/push_span.py` copies a span to a
device as sparse shards: real sizes and headers, and only the span's tensor
bytes. Most Qwen4-35B-A3B layers hold about 0.5 GB; layer 1 holds 11 GB of
n-gram embedding tables, of which a token reads a few rows; the embedding and
the output head add 0.3 GB each to the first and the last span.

`adb forward` carries the link over USB; over Wi-Fi, listen on `0.0.0.0` with
a token instead. A phone with its screen off throttles the worker and its
network: keep the screen on while it serves.

## From the desktop app

On a worker, the Server page shares the computer as a mesh worker. The app
runs `tachyon-cli worker` (on a computer without MLX, `tachyon-worker` found
next to `tachyon-cli` or on `PATH`) with the profile's checkpoint when it is
on this computer, a cache in the app's data folder, and these settings from
Server settings, Mesh:

| setting | flag | default |
|---|---|---|
| Address as a worker | `--listen` | `0.0.0.0:9101` |
| Memory offered as a worker, GB | `--mem-gb` | three quarters of physical memory |
| Disk for received layers, GB | `--cache-gb` | the memory offered |
| Mesh token | `TACHYON_MESH_TOKEN` | none; required |

So a computer with no copy of the model can be shared as it is: the head
sends the layers. The card shows the layers being received and the share
received, then the space received layers take; Forget deletes them while the
worker is stopped.

The token goes to the worker's environment, never its arguments or the log.
The card shows from the worker's output whether it listens, the head it
serves, the layers it holds and the last connection it turned away. The
worker takes the same model lock as the server, so one computer serves the
model or holds layers for another, not both at once.

While the worker listens beyond loopback the app announces it over mDNS as
`_tachyon-mesh._tcp` under the host name `tachyon-worker-<host>.local`. TXT
carries `v`, `model` (the checkpoint folder name), `backend` and `mem` (the
bytes it offers for layers, once the worker has said), and no secret: anyone
on the network can see that a worker is there, its port, its model and how
much memory it offers, but only a peer with the token gets past the handshake.
A head's model board reads `mem` to tell whether the mesh holds a model. On the
head, Find next to Workers lists the announced workers, this computer's own
left out, and adds the ticked ones in the order they are ticked, which is the
pipeline order. A worker started from a terminal is not announced; type its
address in.

## Behaviour

- Prefill follows one machine's chunk plan: chunks that stop at chat turn
  boundaries, then the prompt's last token alone. Every stage keeps snapshots
  of its state where a later prompt continues (the end of the system prefix,
  the generation header, the end of the chunk grid; the newest three). A
  prompt that continues one, such as the next chat turn, restores it on every
  stage and prefills only the rest; any other prompt starts from an empty
  sequence. The runtime stats show the restored length (`prefix_hit`).
- Every request starts with a ping to each worker. A worker that restarted,
  or a link that died while idle, is reconnected there and the prompt is
  prefilled from the start; the request does not fail.
- If a worker drops during a request, that request fails with an error naming
  the worker, and the next one reconnects. TCP keepalive finds a peer that
  vanished without closing (sleep, power, cable) in about a minute; a step
  that gets no answer in 5 minutes fails.
- A worker serves one head at a time; a second head is told it is busy.
  Handshakes run apart from the head being served, and one that does not
  finish within 30 seconds is closed.
- Not available with `--mesh`: `--ablation`, speculative decoding, the
  engine's prefix snapshot store (its budget, disk restore and SSD
  persistence).

## Security

- Every connection opens with the Noise handshake
  `Noise_NNpsk0_25519_AESGCM_BLAKE2s`: fresh X25519 keys on both ends and
  `TACHYON_MESH_TOKEN` as the pre-shared key. A peer without the token fails
  it; the token never crosses the network. The head, every worker and
  `mesh-ping` refuse to start without a token, loopback included: otherwise
  any local process could drive a worker or take its port first.
- After the handshake every frame travels in AES-256-GCM records: token
  ids, activations and logits can be neither read nor altered on the path,
  and a record that was changed, dropped or replayed closes the link. A worker
  describes itself (host name, memory offer, checkpoint fingerprint) only
  inside the encrypted session.
- One recorded handshake lets an attacker test token guesses offline, so the
  token must be long and random (`openssl rand -hex 16`), not a word.
- A worker holds at most 16 handshakes at a time, 4 from one address, each
  closed after 15 s, so one host cannot keep the head out by opening
  connections that never finish.
- Encryption runs on the AES instructions of ARMv8 and x86-64 CPUs (ring's
  AES-GCM). Sealing and opening 16 MiB, a 1024-token prefill chunk's
  boundary, takes 5 ms on an Apple Silicon Mac and 15 ms on a Snapdragon 855
  phone. Over loopback on the Mac, TCP included, `mesh-ping` measures 0.08 ms
  for a decode step's round trip (24 KiB each way) and 11 ms for a prefill
  chunk's (16 MiB each way).

## Limits

- Qwen4 only. The head runs on MLX (Apple Silicon); workers run on MLX or,
  with `tachyon-worker`, on any CPU the portable backend builds for.
- The head relays every boundary (a star), so each worker costs one round trip
  per token. A ring that passes the boundary from worker to worker would halve
  the hops.
- Prefill runs the stages one chunk at a time, one after another; chunks are
  not yet overlapped across stages.
