# ADR 0002: execution model - one MLX owner thread, one boundary per segment

Date: 2026-12-04
Status: accepted
Supersedes: none
Related: `docs/adr/0001-language.md`, `docs/ARCHITECTURE.md`, `CONTRIBUTING.md`

## Context

MLX is a lazy, stream-bound C++ graph runtime. Arrays are refcounted handles; an
array is created on the stream of the thread that made it, and every operation
queues work onto that stream. `mx.eval`/`mx.async_eval` are the only
synchronisation boundaries. The host is Rust and must drive MLX without a
Python interpreter and without per-op FFI.

Three properties of the upstream API drive the design:

1. **Stream affinity is per thread.** MLX's default stream is a `thread_local`.
   A Rust task that migrates threads silently changes the stream; an array
   created on one stream and evaluated on another is a correctness bug, not a
   performance bug.
2. **Handles are not thread-safe.** `mlx-rs` models `Array`/`Stream` as
   `!Send + !Sync`; capturing arrays in closures that escape the creating
   thread is documented UB/segfault. The same holds for the C++ objects behind
   any binding, unless the binding adds its own locking, which MLX does not.
3. **Evaluation is a graph-wide wait.** An `eval` at the wrong granularity
   either serialises the GPU (per-op commits) or loses CPU/GPU overlap
   (too late or too many waits). The measured knee is one commit per decode
   step with a 2048 MiB per-command-buffer cap: +11.9-13.7% MoE decode,
   +2-2.6% dense, +12-14% at 32k context versus MLX defaults.

The Python prototype confirmed the levers but also confirmed that the host
thread is the invariant that holds them together: Python's GIL and per-op
object churn made a 16 ms decode step noisy, and a task that migrated threads
changed the stream under it.

## Decision

**One inference worker thread owns every MLX object for its model instance.**
No other thread constructs, evaluates, or drops an MLX array. All cross-thread
communication is by message, never by shared handle.

The decision has seven parts.

### 1. One-owner thread

- `tachyon-engine` starts a dedicated OS thread per model instance (the
  "inference worker"). That thread builds the graph, loads weights into MLX
  buffers, owns the KV/GDN/PLE state, and runs prefill and decode.
- The worker is a plain `std::thread` with an explicit stream; it is not a
  `tokio` task, not a rayon worker, and not a thread pool member. Nothing
  migrates it. The supported entry point is
  `tachyon_engine::worker::generate_on_thread`; the graph is built on that
  thread and only token ids cross back (`rust/tachyon-engine/src/worker.rs`).
- The MLX stream belongs to the worker thread. It is created there and never
  stored in a `Send` struct.

### 2. `!Send` arrays

- `MlxArray` and `MlxStream` are `!Send + !Sync`
  (`rust/tachyon-mlx/src/lib.rs`: `PhantomData<*const ()>`). This is a
  compile-time contract, not a convention: any code that tries to move an
  array into a `tokio` task, an `axum` handler, or a channel fails to compile.
- `clone` is a refcount bump, not a copy. Buffers are never duplicated across
  threads; sharing is by handing the owning worker a job, not a pointer.
- The C++ side stores `std::shared_ptr<mlx::core::array>`; the `unsafe` FFI
  surface is the only place a raw handle exists, and it is private to
  `tachyon-mlx`.

### 3. One `cxx` boundary per graph segment

- The host crosses into C++ once per **graph segment** (a layer segment or a
  whole decode step), never once per scalar op. Target <=300 bridge calls per
  token at <=50 ns each.
- Segment boundaries are chosen where a Python/MLX op would otherwise be
  dispatched per element: embedding, attention block, MoE block, norm/RoPE,
  lm_head + sampling. The C++ side builds the MLX graph for that segment and
  returns a handle or a small result.
- Every C++ entry point catches `std::exception` and returns
  `Status { code, message }`; Rust converts it to `tachyon_core::Error`.
  No exception crosses the boundary (`rust/tachyon-mlx/src/bridge.h`,
  ADR 0001 evidence update).
- `cxx` is used over the MLX **C++** API, not `mlx-c`: the C wrapper lags the
  C++ surface for `compile`, `fast::metal_kernel` and dtype coverage
  (`docs/adr/0001-language.md` evidence update).

### 4. One eval per token

- Decode builds the whole step graph (all layers plus sampling to argmax),
  then commits exactly once. `mx.eval` is a synchronisation point; the step
  must have finished before it runs, and a failed step evaluates nothing.
  This is `ModelGraph::step_token` in `rust/tachyon-engine/src/decode.rs`.
- The step is submitted with `async_eval`. Where the model supports a device
  step (the default), the next step is submitted before the current token is
  read (`read_token`, same file): the step is still committed once, but the
  wait overlaps with the next step's CPU graph construction. Without that
  overlap the measured cost is +19% fp16 / +50% 4-bit.
- Sampling is in-graph. Only the argmax token id (or the sampled id) crosses
  to the host; there is no per-token host-side distribution work and no second
  device sync. Invariant: one device sync per decode token,
  at sampling readout.
- Prefill is the exception: it commits per chunk, not per token, because a
  chunk is the scheduling unit.
- A trace must show one eval per token and
  no per-op sync. A patch that adds a sync must pay for it with a measured
  win under the interleaved benchmark rules (`CONTRIBUTING.md`).

### 5. Deterministic mode

- Determinism is a first-class mode, not a debug flag. It is required for
  parity (max-abs <=1e-3 and 128 identical greedy tokens) and for
  reproducible evals.
- In deterministic mode:
  - quantized matmul uses a fixed block shape (`rows_exact` / padding) rather
    than the M-dependent `qmv`/`qmv_wide`/`qmv_mma`/`splitk` dispatch;
  - split-K is fixed (no adaptive split-K reduction order);
  - reductions avoid atomics and nondeterministic accumulation order;
  - RNG state is an explicit per-sequence graph input, not a global;
  - batch composition does not change a sequence's logits.
- Rationale: MLX's quantized GEMM dispatch is not batch-invariant; 30-38 of
  256 greedy tokens can flip between batch-size-1 and batch-size-N on the same
  rows. The contract is bitwise
  bs1-vs-bsN, decode-vs-prefill, and chunked-vs-full prefill, with the cost of
  the mode published, not hidden.
- Default serving may use the fast dispatch; deterministic mode is the
  reference and the parity gate. Both use the same step/commit structure; only
  kernel selection and reduction order differ.

### 6. Command channel

- Tokio (serving) and the CLI own admission, HTTP/SSE, and cancellation. They
  talk to the worker over a bounded channel of plain `Send` commands:
  `Load`, `Prefill`, `Decode`, `Cancel`, `Snapshot`, `Shutdown`.
- A command carries token ids, sampling parameters, and a reply channel. It
  never carries an `MlxArray`, a stream, or a raw pointer.
- Replies carry ids, logits slices copied to `Vec<f32>` where the API needs
  them, finish reasons, and metrics. Copying logits out is the only bulk
  movement, and only at the request boundary.
- Backpressure is the channel bound: the scheduler cannot outrun the worker,
  so admission and queueing stay in the control plane (the server's bounded
  request queue, `rust/tachyon-serve/src/engine.rs`) and never block the
  worker.
- Cancellation is checked between prefill chunks (`DecodeGraph::set_cancel`,
  `rust/tachyon-engine/src/decode.rs`) and after every decoded token, where
  the server's token callback stops the generation
  (`rust/tachyon-serve/src/engine.rs`). A cancelled request stops at the next
  boundary; a request cancelled while queued never starts.

### 7. Command-buffer caps are configuration

`tachyon_core::mlx_env::init_buffer_caps` sets `MLX_MAX_MB_PER_BUFFER=2048`
and `MLX_MAX_OPS_PER_BUFFER=60` before MLX creates its Metal device, and the
CLI and every bench binary call it as the first statement of `main`
(`rust/tachyon-core/src/mlx_env.rs`, listed in `docs/CONFIG.md`). A value
already in the environment wins; a value set after the device exists is
never seen. The cache of freed buffers (`TACHYON_CACHE_LIMIT_MB`) and the
wired limit (`TACHYON_WIRED_MB`) are separate handles set at model load; the
engine and mesh workers both apply them, so a worker stage and a `serve`
process cap MLX the same way. The defaults are the measured configuration,
not preferences: 1024 MB does nothing, 4096 MB is slightly worse than
2048 MB. One commit per decode step and `async_eval` are how the decode loop
is written (section 4), not switches.

## Options considered

| Option | Verdict | Why |
|---|---|---|
| A. One owner thread, message passing (chosen) | accepted | matches stream affinity; compile-time `!Send` enforcement; zero shared state |
| B. Per-op FFI from tokio tasks | rejected | ~500 ops/token, ~1 us each (MLX #5021); stream migration; no graph to overlap |
| C. `mlx-rs` as the core binding | rejected | pins older MLX; `!Send` closures are documented UB; coverage gaps |
| D. Thread pool, one stream per worker, arrays shared | rejected | MLX has no cross-stream array safety; any sharing is a data race by construction |
| E. Separate process per model | deferred | valid for isolation, but adds IPC and a second copy of weights; not the hot path |

## Consequences

- **Positive.** Stream affinity is encoded in types; no lock on the hot path;
  one commit boundary is auditable; the benchmark's one-eval invariant is a
  code property, not a review checklist; cancellation and admission are
  control-plane concerns.
- **Negative.** Single-stream decode is serialised by design. That is already
  the physics: decode reads every active weight per token and is
  bandwidth-bound. Concurrency lives in continuous batching inside the worker,
  not in parallel decode threads.
- **Operational.** One process per checkpoint; two 32 GB loads at once can
  push macOS into a compressor/watchdog panic. Tests that load
  the checkpoint are opt-in, serialised, and gated on `TACHYON_RUN_QWEN4=1`.
- **Testing.** Model-free tests exercise the decision layers (speculation
  policy, sampling, prefix store, queue admission) as pure functions; the owner-thread rule is checked by
  compile-fail/`!Send` assertions in `tachyon-mlx`, not by runtime races.

## Evidence

- `rust/tachyon-mlx/src/lib.rs`: `MlxArray`/`MlxStream` are `!Send + !Sync`;
  the bridge returns `Status`, never throws.
- `rust/tachyon-engine/src/worker.rs`: `generate_on_thread` is the only way a
  graph reaches a fresh thread; ids are the only thing that crosses back.
- `rust/tachyon-engine/src/decode.rs`: `ModelGraph::step_token` commits each
  decode step once; `read_token` submits the next step before reading the
  current token.
- `rust/tachyon-cli/src/main.rs`: `MLX_BUFFER_CAPS` are installed before MLX
  initialises.
- `CONTRIBUTING.md`: exactness and benchmark rules.

## Revisit triggers

- MLX gains a documented cross-thread array/stream API with explicit
  ownership, and the barrier cost is measured below the current commit cost.
- Continuous batching requires an array to be visible to a second thread
  (e.g. a separate sampler thread) and a measured win survives the added
  synchronisation.
- A backend other than MLX (CUDA/Torch) needs a different ownership model;
  it gets its own ADR, not an exception here.
- Deterministic mode is measured to cost more than the published budget on a
  gate workload, forcing a split into "parity-only" and "serving" modes.
