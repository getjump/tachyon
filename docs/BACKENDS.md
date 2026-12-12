# Backends

tachyon serves one model family (Qwen4-MoE, the MLX 4-bit affine checkpoint)
through interchangeable backends. Everything above the backend is shared:
HTTP and MCP surfaces, chat templates, tool calls, structured output, host
sampling, stop sequences and cancellation.

## Three seams

| Seam | Trait | Who implements it | Activations live |
|---|---|---|---|
| Graph | `tachyon_engine::worker::DecodeGraph` (+ `tachyon_serve::Introspect`) | `mlx` (`ModelGraph`), `torch` (`TorchGraph`), `portable` (`PortableGraph`) | on the device |
| Device | `tachyon_portable::Device` | `Host` (the CPU); GPU backends | on the device; the logits are read back once per step |
| Kernel | `tachyon_portable::Kernels` | `cpu` (reference), `neon-i8` (aarch64); CPU kernel sets | on the host |

A graph backend owns the whole forward pass: prefill and decode in, logits or
a token out. `mlx` and `torch` are graph backends with forwards of their own.

The portable backend writes its forward pass once, against `Device`: weights,
activations, the KV cache and the recurrent states are device buffers, and a
step reads back only the logits. A GPU backend implements `Device` and gets
that forward, the sequence handling and the parity tests for free.

`Host` is the `Device` on the CPU. It hands the quantized linear, attention and
the delta rule to a kernel set, so a CPU kernel set (SIMD, AMX, ...) can
replace one of them and leave the rest to the reference.

## Build matrix

| Target | Command (in `rust/`) | Backends in the binary |
|---|---|---|
| macOS, Apple silicon | `cargo build --release -p tachyon-cli` | `mlx` (default), `cpu`, `neon-i8`, `mock` |
| Linux, Windows, any CPU | `cargo build --release -p tachyon-cli --no-default-features --features portable` | `cpu` (default), `neon-i8` on aarch64 CPUs with the dot-product instructions, `mock` |
| Linux with libtorch (CUDA or ROCm), experimental | `cargo build --release -p tachyon-cli --no-default-features --features torch,portable` | `torch` (default), `cpu`, `neon-i8` on aarch64 as above, `mock` |
| HTTP layer only | `cargo build -p tachyon-cli --no-default-features` | `mock` |

The `mlx` feature links MLX (`MLX_ROOT`, see `RUN.md`). Without it no crate in
the build depends on `tachyon-mlx`, Metal or any other native library, apart
from the C code `tokenizers` compiles.

`tachyon-cli probe` prints the backends compiled into a binary, the default
first. `--backend NAME` or `TACHYON_BACKEND=NAME` picks one for `serve`.

## The portable backend

`rust/tachyon-portable`. Pure Rust, threads via rayon.

- **Weights** are read in place from the memory-mapped safetensors shards:
  no copy at load, and pages a step does not need are never read. 2-, 4- and
  8-bit affine weights with any group size, and dense BF16/F16/F32.
- **Numerics**: f32 activations and accumulation throughout. On the tiny
  fixture (below) the logits stay within 8.4e-6 of the f32 reference over 9
  steps, with the same greedy tokens. On the 35B checkpoint its greedy output
  matched `mlx` token for token on two chat prompts (8 and 48 generated
  tokens).
- **Forward**: hyper-connection streams, GatedDeltaNet (recurrent form), gated
  full attention with partial RoPE, top-k MoE with the gated shared expert,
  and the n-gram PLE site, over `Device` operations. Attention is dense at
  every length: QSA sparse attention is not ported, as in the torch backend.
- **Host tables**: the token embedding and the n-gram tables (11.8 GB of the
  32 GB 35B checkpoint) stay in the host mapping on every device. A step
  gathers the rows it needs there and uploads them: 40 KB per token on the
  35B checkpoint.
- **Prefill** runs in chunks (`TACHYON_PORTABLE_CHUNK`, default 256 tokens)
  and stops at a chunk boundary on cancellation.
- **Sequence reuse**: a prompt that extends the previous sequence (a chat turn
  that resends the history) continues from the resident state; any other
  prompt starts over. There is no snapshot store and no radix cache.
- **Threads**: `RAYON_NUM_THREADS` (default: all cores).
- **Low memory**: nothing is copied from the checkpoint, so the process itself
  holds only activations, the KV cache, the recurrent states and the router
  matrices (about 0.17 GB on the 35B checkpoint at a short context); the
  weights are page cache the OS can drop. A decode step reads about 1.8 GB of
  weights (1.25 GB outside the routed experts, every step, plus 8 experts in
  each of 40 layers), so in less RAM than that every step goes back to disk.
  To keep the disk busy with large requests instead of one page fault at a
  time, two threads hint ranges with `MADV_WILLNEED`: first the experts a
  step routed to, which it waits for, then the weights of the next two
  layers. The expert banks and host tables are marked `MADV_RANDOM` so a
  fault does not read the neighbouring experts or table rows
  (`TACHYON_PORTABLE_PREFETCH`, docs/CONFIG.md).

  With `TACHYON_PORTABLE_RESIDENT=1` the 1.25 GB every step reads is copied
  into process memory at load and its file pages are dropped, so under a
  cap only experts and table rows compete for the page cache. The process
  then needs about 1.5 GB of its own, so this is for caps from 2 GB.

  Measured on a 4-core Zen 2 APU with 14 GB and a PCIe 3 NVMe SSD (2.2 GB/s
  sequential), the 35B checkpoint, a 32-token prompt and 16 decode steps,
  the process in a cgroup with `MemoryMax` and swap off, the checkpoint's
  pages dropped from the page cache before each cold run; same greedy tokens
  in every run:

  | memory cap | decode tok/s, read-ahead off | on | on + resident | disk read per token, off | on | on + resident | prefill 32 tokens, off | on |
  |---|---|---|---|---|---|---|---|---|
  | 1 GB | 0.29 | 0.88 | - | 2.32 GB | 1.52 GB | - | 13.8 s | 7.9 s |
  | 2 GB | 0.46 | 1.61 | 1.63 | 1.28 GB | 0.52 GB | 0.45 GB | 13.6 s | 7.6 s |
  | 2.5 GB | 0.86 | 1.86 | 1.87 | 0.64 GB | 0.41 GB | 0.34 GB | 13.9 s | 7.7 s |
  | 3 GB | 1.08 | 1.95 | 2.06 | 0.47 GB | 0.30 GB | 0.26 GB | 13.7 s | 7.4 s |
  | none, cold | 2.00 | 2.56 | | 0.10 GB | 0.07 GB | | 13.3 s | 7.6 s |
  | none, warm | 2.78 | 2.73 | 2.76 | 0 | 0 | 0 | 5.8 s | 5.6 s |

  With everything in the page cache read-ahead costs about 2% of decode
  speed (the hints still walk the cache); resident weights take that back,
  since only experts are then hinted. A slower disk scales the capped rows by
  its bandwidth: in 1 GB every step reads about 1.5 GB.

  Reading the next layer's experts ahead from a router prediction does not
  pay off here: the next layer's router on this layer's MoE input names 58%
  of the experts it then picks, and its own MLP input mixed before the
  mixer names 74%, but the wrong picks cost as much disk time and cache as
  the right ones save. Replayed on a routing trace, a decayed use count (LFU)
  keeps no more hits than recency (LRU) at any per-layer cache size, and the
  page cache already evicts roughly by recency.

  Holding the routed experts in process memory instead does not beat the
  page cache either. A per-layer cache that reads each missing expert with
  direct I/O and runs it as it arrives, while the cached ones run, reads the
  same bytes per token and decodes 3-10% slower in 2-3 GB, within noise of
  it in 1 GB, and 15% slower with RAM to spare, since direct reads skip pages
  that are already cached.
- **Experts in one batch**: a step submits the gate and up projections of
  every selected expert as one parallel batch, then their down projections,
  so the 8 experts of a token share two thread-pool rounds instead of 24.

### `neon-i8`: int8 dot products on aarch64

`--backend neon-i8` runs the 4-bit linears on the `SDOT` instructions of
ARMv8.2+ CPUs (Apple silicon, Cortex-A76 and later; the set is listed only
when the CPU has `dotprod`). Each input row is quantized once per linear in
blocks of 32 values to two int8 levels, `x ~ u * (254 * hi + lo)` with one f32
unit `u` per block: about 15 bits, finer than bf16. The weight group's affine
bias uses the exact f32 sum of the input group. Linears with other bit widths
or group sizes off a multiple of 32, attention and the GatedDeltaNet recurrence
run the reference.

- **Numerics**: within 5.5e-4 of the f32 truth on the tiny fixture, same
  greedy tokens (bound 2e-3 in `tests/parity_tiny.rs`).
- **Speed** (`tachyon-portable-run` on the 35B checkpoint, Apple silicon CPU,
  all cores, prompts of 8 and 128 tokens, 32 decode tokens, two interleaved
  rounds): decode 125-158 ms a token on `cpu`, 69-83 ms on `neon-i8`; prefill
  13-25 tok/s and 23-31 tok/s.
- **Android**: some phones run a process started from `adb shell` at
  background clocks, and CPU-bound decode then varies several times between
  runs; measure from a foreground app.

Not supported: probes, steering, ablation, device sampling, speculative
decoding. Those stay with `mlx`.

## The torch backend

`rust/tachyon-torch`. The forward pass is C++ ATen over libtorch, on CUDA or
CPU, reading the same 4-bit affine checkpoint. A ROCm libtorch is detected at
build time (`torch_hip`, device string `cuda`) and runs the same code on an
MI300X-class GPU (gfx942). Quantized linears run on
torch's int4 pack (`_weight_int4pack_mm`, compute capability 8.0 or newer on
NVIDIA, gfx942 on AMD); the n-gram tables stay in the host mapping.

- Build with `--features torch`; libtorch comes from `TORCH_ROOT` or the
  Python in `TACHYON_TORCH_PYTHON` (`RUN.md`). Without it the crate builds a
  stub and the backend is absent from `probe`.
- `TACHYON_TORCH_DEVICE` picks `cpu`, `cuda[:N]` or `mps`.
- One sequence at a time; every prefill starts over. Not supported: prefix
  snapshots, device sampling, probes, steering, ablation, QSA sparse
  attention. Speculative decoding exists for greedy decode only (below).
- On ROCm the graph path is compiled in only when the build sees
  `TACHYON_TORCH_HIP_GRAPH=1` (it needs the HIP headers: `ROCM_PATH`, else
  `/opt/rocm`); `TACHYON_TORCH_GRAPH=1` then works as on CUDA. If the loader
  cannot find `libamdhip64.so.N`, link that soname to the `libamdhip64.so`
  next to libtorch. Kernel launches cost more on AMD than on NVIDIA, so the
  graph matters more there.
- `TACHYON_TORCH_TK=1` replaces the graph decode's ATen ops with the
  backend's own kernels (`tachyon-torch/src/tk`, one source for nvcc and
  hipcc): 4-bit matrix-vector products straight on the checkpoint's MLX
  layout with the norm, conv, gate and residual steps fused into them, about
  ten launches per layer instead of about a hundred and fifty. Prefill and
  verify passes keep ATen except for the MoE block, which runs through the
  same kernels (the routed experts are stored once, in their layout). The
  kernels round where the ATen code holds a bf16 tensor, so the difference
  from the ATen graph is the size of a reduction-order change. Built for the
  Qwen4-35B-A3B geometry only; another one is refused at load. On an RTX 5090
  (greedy, 128 tokens after a 47 to 55-token chat prompt, CUDA 12.8) the
  decode runs at 330 to 342 tok/s against 101 to 103 for the ATen graph, and
  at 338 against 96 after a 4096-token prompt. Speculative decoding with the
  MTP head is slower than plain decoding with the kernels for now (150 to
  185 tok/s), because the verify pass still runs on ATen.
- `TACHYON_TORCH_FUSED_NORM=1` runs the RMS norms as one fused ATen kernel
  instead of seven small ones: far fewer launches per token, rounding-level
  differences from the default (opt-in, like the graph).
- On CUDA, `TACHYON_TORCH_GRAPH=1` captures a single-token decode step in a
  CUDA graph (the build needs the CUDA toolkit: `CUDA_HOME`, else
  `/usr/local/cuda`; without it the switch fails with a message). The step keeps no shape or host value that changes per token:
  the position and token live in device buffers, the KV cache is preallocated
  and attended whole under an additive mask (batched matmul over the grouped
  heads, softmax in f32, so decode speed does not fall with the context), the
  chosen experts are gathered on the device, and the n-gram rows are looked up on the host before each replay. The
  graph is captured again when the KV cache grows. Its attention differs
  from the eager SDPA call, so greedy tokens are not bit-identical to the
  default decode (the same size of difference as switching the SDPA backend;
  teacher-forced loss on real text matches), which is why it is opt-in. Eager decode issues one
  launch per ATen op (about 2.5k per token) and reads the expert ids back once
  per layer. Prefill sorts the token-expert pairs on the device and reads only
  the per-expert counts back.
- `TACHYON_TORCH_MTP=<dir>` loads the converted multi-token-prediction head
  (`model.safetensors` and `MTP.json`) and `TACHYON_TORCH_SPEC=<n>` (1 to 6)
  makes greedy decode (`decode_token`; sampled decode is unchanged) run
  verify passes: the head drafts `n` tokens, one pass takes the pending token
  and the drafts through the model, keeps the longest prefix the model agrees
  with plus its own next token, and rewinds the recurrent state to that point.
  The pass is device ops only (on CUDA with `TACHYON_TORCH_GRAPH=1` it replays
  as one captured graph per `n`), so a round costs one host sync; without the
  graph the rows run eagerly and the speed-up is small. Two or three drafts per
  pass is the useful range: the head's acceptance falls quickly with the
  position and every extra row adds to the pass. A pass over
  several rows runs different kernels from the one-row step, so greedy tokens
  are the model's own choices up to the same rounding noise as the graph
  decode, not bit-identical: opt-in, like `TACHYON_TORCH_GRAPH`. Fewer than
  eight rows per pass (`n` at most 6) keep the deltanet on its recurrence.

## Adding an accelerator

Each backend lives in a module of `tachyon-portable` behind a cargo feature
named after it (`cuda`, `rocm`, `vulkan`, `wgpu`, `metal`, ...), registered in
`available()` and `PortableGraph::load`. The default build keeps zero native
dependencies.

### A GPU: implement `Device`

1. **Transfers and weights.** `upload`, `download`, `len`. `weight` is called
   once per linear layer at load with a view of the mapped checkpoint (2-, 4-
   or 8-bit affine, or dense); `experts` once per MoE layer with all of its
   experts, to upload as one tensor. On the 35B checkpoint the device holds
   about 19.5 GB of weights; the host tables above never reach it.
2. **`linear` and `moe`.** These have no default. `moe` takes the router
   input and returns the weighted sum of the chosen experts, so routing stays
   on the device. `reference::moe` defines it.
3. **Everything else has a default** that downloads its inputs, runs the
   reference and uploads the result. With the first two steps done the whole
   model runs and must match the reference; the test device `Minimal` in
   `tests/parity_tiny.rs` is that starting point. Each default costs a round
   trip per call, and a decode step on the 35B checkpoint makes over 700 of
   those calls, so move operations onto the device in order of their share
   of the step. A decode step is device-resident when its only download is
   the logits.

The KV cache grows through `append`; a device that preallocates it does so
behind that call, and `len` reports the logical length. The `append` and
`attention` defaults move the whole cache on every call, so they come off the
defaults early. A device that queues work waits in `sync`, which runs after
every prefill chunk without logits, so errors and cancellation land on the
chunk that caused them. Buffers are f32 as far as the trait sees; a device
that stores another precision claims the matching parity bound.

### A CPU kernel set: implement `Kernels`

For CPU instruction sets. `Host` calls it for `linear`, `attention` and `gdn`
with host slices; `prepare` sees every weight once at load, keyed by
`Linear::id`. A GPU behind this trait pays a host round trip on every call,
so GPUs go behind `Device`.

## Acceptance for a backend PR

- **Parity.** `cargo test -p tachyon-portable --features NAME` runs the
  end-to-end test on the tiny fixture for every backend in the build: the
  same greedy token as the reference on every step, and max |logits - f32
  truth| within the backend's bound in `tests/parity_tiny.rs`. `cpu` holds
  1e-4; any other backend defaults to 0.19, 1.5 times the distance of mlx_lm
  with bf16 activations on the same fixture. A backend that accumulates in
  f32 claims the tight bound there.
- **Speed.** Before and after numbers from `tachyon-portable-run` on the real
  checkpoint, same machine, same prompt lengths: decode tok/s and prefill
  tok/s, with the device and driver versions. A device PR also lists the
  `Device` defaults it still uses.
- **Fallback.** A backend whose device is absent at runtime fails at load
  with a message that names the device; it never falls back silently.

The tiny fixture is `rust/tachyon-torch/fixtures/tiny`: a 4-layer, 3.9 MB
checkpoint with the full architecture, made by
`rust/tachyon-torch/fixtures/gen_tiny.py`, with logits from mlx_lm in bf16 and
from the same weights in f32.

## Measuring

```bash
cd rust
cargo build --release -p tachyon-portable --bins
TACHYON_PROMPT_LEN=128 TACHYON_TOKENS=16 ./target/release/tachyon-portable-run cpu
```

It prints one JSON line per prompt length: load time, prefill tok/s, time to
first token and median decode tok/s. The checkpoint comes from
`TACHYON_QWEN4_DIR` (default `~/.cache/qwen4-35b`).
