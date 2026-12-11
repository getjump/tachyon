# Backends

tachyon serves one model family (Qwen4-MoE, the MLX 4-bit affine checkpoint)
through interchangeable backends. Everything above the backend is shared:
HTTP and MCP surfaces, chat templates, tool calls, structured output, host
sampling, stop sequences and cancellation.

## Two seams

| Seam | Trait | Who implements it | Activations live |
|---|---|---|---|
| Graph | `tachyon_engine::worker::DecodeGraph` (+ `tachyon_serve::Introspect`) | `mlx` (`ModelGraph`), `torch` (`TorchGraph`), `portable` (`PortableGraph`) | on the device |
| Kernel | `tachyon_portable::Kernels` | `cpu` (reference); accelerators | on the host, per call |

A graph backend owns the whole forward pass: prefill and decode in, logits or
a token out. It is the end state for a fast platform.

The kernel seam lives inside the portable backend. Its forward pass is written
once in plain Rust and calls a kernel set for the three operations that
dominate its time. An accelerator can override one operation, measure the
gain, and leave the rest to the reference.

## Build matrix

| Target | Command (in `rust/`) | Backends in the binary |
|---|---|---|
| macOS, Apple silicon | `cargo build --release -p tachyon-cli` | `mlx` (default), `cpu`, `mock` |
| Linux, Windows, any CPU | `cargo build --release -p tachyon-cli --no-default-features --features portable` | `cpu` (default), `mock` |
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
  and the n-gram PLE site. Attention is dense at every length: QSA sparse
  attention is not ported, as in the torch backend.
- **Prefill** runs in chunks (`TACHYON_PORTABLE_CHUNK`, default 256 tokens)
  and stops at a chunk boundary on cancellation.
- **Sequence reuse**: a prompt that extends the previous sequence (a chat turn
  that resends the history) continues from the resident state; any other
  prompt starts over. There is no snapshot store and no radix cache.
- **Threads**: `RAYON_NUM_THREADS` (default: all cores).

Not supported: probes, steering, ablation, device sampling, speculative
decoding. Those stay with `mlx`.

## Adding an accelerator

1. **A kernel set.** Implement `Kernels` in a module of `tachyon-portable`
   behind a cargo feature named after it (`cuda`, `rocm`, `vulkan`, `metal`,
   ...), and register it in `kernels::available()` and `kernels::create()`.
   The default build keeps zero native dependencies.
2. **Start with `linear`.** The quantized matmul is most of a decode step.
   `prepare` is called once per weight at load: upload or repack there, keyed
   by `Linear::id`. Activations arrive as host slices, so each call copies `x`
   in and `y` out: a few KB per token at batch 1.
3. **Then `attention` and `gdn`.** Both are sequence-level: `gdn` receives all
   tokens of a prefill chunk, so a chunked (WY) form fits behind it.
4. **Then a graph backend.** When host round trips dominate, move the whole
   forward to the device behind `DecodeGraph`, as `mlx` and `torch` do, and
   keep the portable backend as its numeric reference.

Operations not on the trait (norms, RoPE, convolutions, routing) are cheap at
batch 1. A PR that moves one onto the trait states the measured share of step
time it removes.

## Acceptance for a kernel-set PR

- **Parity.** `cargo test -p tachyon-portable --features NAME` runs the
  end-to-end test on the tiny fixture for every kernel set in the build: the
  same greedy token as the reference on every step, and max |logits - f32
  truth| within the set's bound in `tests/parity_tiny.rs`. `cpu` holds 1e-4;
  any other set defaults to 0.19, 1.5 times the distance of mlx_lm with bf16
  activations on the same fixture. A set that accumulates in f32 claims the
  tight bound there.
- **Speed.** Before and after numbers from `tachyon-portable-run` on the real
  checkpoint, same machine, same prompt lengths: decode tok/s and prefill
  tok/s, with the device and driver versions.
- **Fallback.** A set whose device is absent at runtime fails in `create` with
  a message that names the device; it never falls back silently.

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
