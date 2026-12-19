<h1><img src="docs/assets/banner.png" alt="tachyon: latency-first LLM inference" width="100%"></h1>

[![ci](https://github.com/getjump/tachyon/actions/workflows/ci.yml/badge.svg)](https://github.com/getjump/tachyon/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/getjump/tachyon?include_prereleases&sort=semver)](https://github.com/getjump/tachyon/releases)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A latency-first LLM inference engine and server in Rust, with no Python at
runtime. On Apple Silicon the math runs in MLX (C++/Metal) through a thin
`cxx` bridge: the fast path, and where the numbers below come from. On Linux,
Windows, Intel Macs and Android a portable backend in plain Rust serves the
same model on the CPU, slower; it is also the reference that accelerator
backends (CUDA, ROCm, Vulkan, ...) are built and checked against
(`docs/BACKENDS.md`).

Status: research-grade. One model family is supported end to end,
Qwen4-35B-A3B (hybrid gated-delta attention + MoE, 4-bit MLX checkpoint).
ZAYA1.5-8B also loads and serves, without prefix reuse or speculative
decoding (`docs/ZAYA.md`). Models, backends and measured speed are listed in
[Models and speed](#models-and-speed). APIs, flags and on-disk formats can
change without notice.

## What it does

- **Native decode loop.** One MLX owner thread, one commit per decode step,
  in-graph sampling, no per-op host round trips (`docs/adr/0002-execution-model.md`).
- **OpenAI and Anthropic compatible server.** `/v1/chat/completions`,
  `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models`, plus `/health`, `/ready`, `/metrics`. Streaming over SSE,
  reasoning returned inline, as a separate field or hidden. Optional MCP
  endpoint for introspection and runtime control (`serve --mcp`).
  Native tool calls and JSON Schema structured output (`docs/API.md`).
- **Prefix reuse.** Prompt-prefix snapshots in RAM, with optional SSD
  persistence, so an agent's repeated system prompt is not prefilled again.
- **Speculative decoding** that keeps greedy output exact: an MTP draft head
  or a DFlash draft model.
- **Memory first.** A hard budget instead of swapping, preallocated KV,
  no-copy mmap weights, and a mode that streams experts from disk.
- **Sampling.** Temperature, top-k, top-p, min-p, seeded RNG, logprobs,
  presence/frequency penalties and a reasoning loop guard.
- **Directional ablation.** An optional runtime sidecar that projects one
  direction out of the residual stream, e.g. to suppress refusals, without
  rewriting weights. Off by default; no sidecar ships (`docs/ABLATION.md`).
- **Portable backend.** `--backend cpu`: the whole forward pass in plain
  Rust with weights read in place from the mmapped checkpoint, behind a
  kernel interface that GPU backends fill in one operation at a time
  (`docs/BACKENDS.md`). `--backend neon-i8` runs its 4-bit linears on int8
  dot products on aarch64 CPUs (phones, Apple silicon), about twice as fast.
- **Split across machines.** `serve --mesh` spreads the layers over several
  Macs (`tachyon-cli worker`, the same tokens as one machine) and CPU workers
  on Linux, Windows or Android phones (`tachyon-worker`), so a model larger
  than one machine runs; links are encrypted (`docs/MESH.md`).
- **Experimental.** A libtorch backend for NVIDIA and AMD GPUs
  (`--features torch`, `--backend torch`; `docs/BACKENDS.md`) and a GPU + ANE
  prefill split (`TACHYON_ANE_PREFILL`).

## Models and speed

| model | checkpoint | backends | not supported |
|---|---|---|---|
| Qwen4-35B-A3B | `mlx-community/Qwen4-35B-A3B-4bit`: affine 4-bit, group 64, 32 GB | `mlx`; `cpu` and `neon-i8` (portable); split across machines (`docs/MESH.md`); `torch` (experimental) | on `cpu` and `neon-i8`: speculative decoding, prefix snapshots, probes, steering, ablation; on `torch`: prefix snapshots, probes, steering, ablation, sparse attention past the indexer budget, speculative decoding of sampled requests |
| Muse Glimmer 1.5 30B | the `UD-Q4_K_XL` GGUF (all matrices `Q4_K`, 17 GB), read as is: no requantizing | `mlx`; `cpu` and `neon-i8` (portable) | vision and video; on `cpu` and `neon-i8`: speculative decoding (`docs/RUN.md`) |
| ZAYA1.5-8B | `Zyphra/ZAYA1.5-8B-Diffusion`: bf16, 18 GB, quantized to 8 bits at load (9.4 GB resident) | `mlx` | prefix reuse, speculative decoding, the diffusion canvas (`docs/ZAYA.md`) |

Speed at batch 1, greedy, speculative decoding off:

| model | backend | hardware | decode tok/s | prefill | how measured |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | `mlx` | M4 Pro 48 GB | 84-87 at a 34-token prompt, ~71 at 18.4k, 52-58 at 33k-42k | 8.7k tokens in 10.4 s (~840 tok/s) | `qwen4_speed` (short prompt); coding-agent turns through `serve` (long contexts) |
| Qwen4-35B-A3B | `mlx`, `TACHYON_MEM_BUDGET` 3 / 8 / 16 GB | M4 Pro 48 GB | ~5 / 9-14 / 14-17, cold | | routed experts that do not fit the budget are read from the SSD |
| Qwen4-35B-A3B | `mlx` on layers 0..36 + `neon-i8` worker on 36..40 | one M4 Pro 48 GB | 43.8 | | `docs/MESH.md`, three chat requests |
| Qwen4-35B-A3B | `neon-i8` | Apple silicon CPU, all cores | 12-14.5 (69-83 ms/token) | 23-31 tok/s | `tachyon-portable-run`, prompts of 8 and 128 tokens (`docs/BACKENDS.md`) |
| Qwen4-35B-A3B | `cpu` | Apple silicon CPU, all cores | 6.3-8 (125-158 ms/token) | 13-25 tok/s | same |
| Qwen4-35B-A3B | `cpu` | 4-core Zen 2 APU, 14 GB, NVMe SSD | 2.6 warm; 0.7 in a 1 GB memory cap | 32 tokens in 5.9 s, warm | `docs/BACKENDS.md` |
| Qwen4-35B-A3B | `torch` (experimental), `TACHYON_TORCH_TK=1` (fused kernels, built with nvcc) | RTX 5090 32 GB, torch 2.11, CUDA 12.8 | 330-342; 338 after a 4,096-token prompt | 4,096 tokens in 2.35 s | `tachyon-torch-run` (`rust/tachyon-torch`), 128 tokens after three chat prompts of 47-55 tokens (`docs/BACKENDS.md`) |
| Qwen4-35B-A3B | `torch` (experimental), `TACHYON_TORCH_GRAPH=1` | RTX 5090 32 GB, torch 2.11, CUDA 12.8 | 101-103; 96 after a 4,096-token prompt | 4,096 tokens in 1.83 s | same; greedy tokens differ from eager decode in the last bits |
| Qwen4-35B-A3B | `torch` (experimental), `TACHYON_TORCH_TK=1` (fused kernels, built with hipcc) | MI300X 192 GB, torch 2.11, ROCm 7.2 | 214-218; 210 after a 4,096-token prompt | 4,096 tokens in 10.6 s as the first prompt of a process | `tachyon-torch-run`, 128 tokens after three chat prompts of 47-55 tokens; built with `TACHYON_TORCH_HIP_GRAPH=1` |
| Qwen4-35B-A3B | `torch` (experimental), `TACHYON_TORCH_GRAPH=1` | MI300X 192 GB, torch 2.11, ROCm 7.2 | 38.4-38.9; 37.7 after a 4,096-token prompt; 45 with `TACHYON_TORCH_FUSED_NORM=1` in an earlier build | 4,096 tokens in 12.3 s as the first prompt of a process; ~2,500 tok/s warm, eager | same |
| ZAYA1.5-8B, 8-bit | `mlx` | M4 Pro 48 GB | ~108 | 1k tokens at ~2,800 tok/s | engine lookahead test (`docs/ZAYA.md`), idle machine |

The short-prompt Qwen4 `mlx` numbers were taken while other processes were
swapping; treat them as +-5%. Speculative decoding (MTP head, DFlash draft)
is not in the table: its gain depends on the prompt. On the `torch` backend,
two MTP drafts per pass (`TACHYON_TORCH_SPEC=2`) sped up the ATen graph on
the same chat prompts in an earlier build, 1.41x on the RTX 5090 and 1.59x on
the MI300X, with rounding-level differences from plain greedy decode. With
the fused kernels the verify pass runs on them too and keeps the plain greedy
tokens: one MTP draft per pass (`TACHYON_TORCH_SPEC=1`) decodes 448-462 tok/s
on the RTX 5090 against 330 plain on those prompts (`docs/BACKENDS.md`). The `torch` backend is
experimental: it serves one sequence at a time and may change or go away.

Speed claims that compare two arms follow the rules in `CONTRIBUTING.md`:
interleaved A/B arms in one process, token-hash parity, no swap.

## Report your hardware

The table above covers the machines we have. One command measures yours and
writes a report we can tune against: per-phase timings, a timeline that opens
in Perfetto, the machine's CPU, GPU, memory, power and thermal state, and on
`mlx` a per-op profile of a decode step. It holds no user, host or path names.

```bash
cd rust && cargo build --release -p tachyon-cli
./target/release/tachyon-cli report    # off Apple Silicon: --backend cpu
```

It takes a few minutes and ends with a link to a pre-filled
[device report](https://github.com/getjump/tachyon/issues/new?template=device-report.yml)
issue: attach the `.json` and submit. Every report helps, an already listed
machine included. Presets, fields and privacy: `docs/REPORT.md`.

`tachyon-cli doctor` checks the machine with the same probe and prints a fix
for every problem; it exits 1 when a check fails.

## Requirements

- For the MLX backend: macOS on Apple Silicon, with 48 GB of unified memory
  for the 35B model (it is ~32 GB resident).
- Rust (edition 2024) and Python 3 for the MLX library.
- Elsewhere (Linux, Windows, Intel Macs, Android): Rust only, and the portable
  backend. It reads the weights through the page cache, so ~32 GB of free RAM
  keeps them resident; with less it runs, reading from disk.
- Linux with an NVIDIA or AMD GPU (experimental `torch` backend): libtorch
  from an installed `torch` Python package or `TORCH_ROOT`, and about 19 GB
  of GPU memory; the n-gram tables (11 GB) stay in host RAM. The fused
  kernels (`TACHYON_TORCH_TK`) also need nvcc or hipcc at build time
  (`docs/BACKENDS.md`).
- The 4-bit MLX checkpoint `mlx-community/Qwen4-35B-A3B-4bit` (affine, group
  64): `tachyon-cli run mlx-community/Qwen4-35B-A3B-4bit` downloads it into
  `~/.cache/qwen4-35b` (or the directory named by `TACHYON_QWEN4_DIR`) when
  it is missing (`docs/RUN.md`).

## Install

Two parts; take either or both. The engine (CLI) is the server everything
talks to. The desktop app is a tray app that manages models and the server;
on first start it downloads the engine itself if there is none.

Engine, macOS and Linux:

```bash
curl -fsSL https://tachyon.getjump.me/install.sh | sh
# or
brew install getjump/tap/tachyon
```

The install script verifies each download with minisign against a key
embedded in the script (`minisign` must be installed), installs atomically and
keeps the two newest engine versions.

Desktop app, Apple Silicon Mac or x86_64 Linux:

```bash
curl -fsSL https://tachyon.getjump.me/install.sh | sh -s -- --desktop
```

Share on the network gives the desktop app two tokens: the share token in the
QR link (chat only) and a separate agent token, made when coding agents are
turned on, that permits `/agent/...` on that computer. Turning agents off
disables the agent token, and New token replaces both; a remote agent launch
stays inside the Agents working folder (`docs/API.md`, "Desktop app").

Windows, and every file by hand: the
[latest release](https://github.com/getjump/tachyon/releases/latest) carries
the engine archives (MLX on Apple Silicon, the CPU backend elsewhere), the
desktop installers (`.dmg`, `.msi`, `-setup.exe`, `.deb`, `.rpm`,
`.AppImage`), `SHA256SUMS`, minisign signatures and build provenance.
[docs/INSTALL.md](docs/INSTALL.md) has the table per platform and the install
script's options.

## Quick start

One command from a model name to a first token:

```bash
tachyon-cli run mlx-community/Qwen4-35B-A3B-4bit
```

It pulls the model into the default checkpoint directory when it is
missing, prints the memory plan where the build's planner covers the
checkpoint, loads the engine and opens an interactive chat in the
terminal. Ctrl-C stops the current generation first and exits on the
second press; `/exit` leaves the chat.
`tachyon-cli run --serve mlx-community/Qwen4-35B-A3B-4bit` only serves,
like `serve`, and a local directory works as the argument too
(`tachyon-cli run ~/.cache/qwen4-35b`).

## Build and run

```bash
python3 -m venv .venv && .venv/bin/pip install mlx==0.32.5
cd rust
cargo build --release -p tachyon-cli
./target/release/tachyon-cli probe
./target/release/tachyon-cli serve --addr 127.0.0.1:9000
```

`build.rs` finds MLX in `.venv` at the repo root; set `MLX_ROOT` to the `mlx`
package directory to use another install. Load takes ~10 s. Then:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":16}'
```

Without Apple Silicon, build without MLX and serve on the CPU:

```bash
cd rust
cargo build --release -p tachyon-cli --no-default-features --features portable
./target/release/tachyon-cli serve --backend cpu --addr 127.0.0.1:9000
```

`docs/RUN.md` covers server flags, coding-agent setup and troubleshooting;
`harness/ondemand/` runs the server as an on-demand LaunchAgent that loads the
model on the first request and unloads it when idle.

## Tests

```bash
cd rust
cargo test --workspace
```

Tests that load the 32 GB checkpoint are marked `#[ignore]` and also need
`TACHYON_RUN_QWEN4=1`; run them with `-- --ignored` (and one test thread) so a
test that did not run is not mistaken for one that passed. Tests that only
read `tokenizer.json` or shard headers run whenever the checkpoint directory
exists. Never run the model tests beside another process that holds the
model: two 32 GB loads at once can push macOS into a watchdog panic.
`CONTRIBUTING.md` has the details, including what CI runs.

## Layout

```text
rust/
  tachyon-core/      shared types: dtypes, configs, quant specs
  tachyon-mlx/       MLX bridge (cxx), direct Metal kernels, probe
  tachyon-model/     Qwen4 loader, graph, tokenizer, sampler
  tachyon-engine/    decode loop, prefill, prefix store, speculation
  tachyon-serve/     HTTP/SSE server, API adapters, MCP
  tachyon-cli/       probe, serve, run, pull, worker, mcp bridge, ablation sidecar tools
  tachyon-mesh/      layer split across machines: protocol, worker, pipeline
  tachyon-bench/     interleaved benchmark harness and probes
  tachyon-testkit/   unit, property, differential and chaos tests
  tachyon-formats/   GGUF parser and reference decoders
  tachyon-portable/  portable backend: plain-Rust forward pass, kernel interface
  tachyon-torch/     libtorch backend (experimental)
  tachyon-io/        file and SSD I/O helpers
  tachyon-hf/        Hugging Face client and resumable, verified model downloader
  tachyon-desktop/   tray app: downloads, runs and configures the server (own workspace)
  tachyon-ggml/      llama.cpp for the Android app's on-device mode (own workspace)
bench/               mlx-lm comparison and agent-session replay scripts
harness/             on-demand LaunchAgent, quality and soak harnesses
tools/               bench guard, ANE model builder
third_party/         license texts of copied code (see NOTICE)
docs/                user and contributor docs, ADRs
```

## Documentation

| doc | what |
|---|---|
| `docs/RUN.md` | model, build, serve, clients, on-demand mode, troubleshooting |
| `docs/CONFIG.md` | flags and environment variables |
| `docs/API.md` | endpoints and request fields |
| `docs/MCP.md` | MCP tools, limits, intervention vectors |
| `docs/CODING-AGENTS.md` | coding agents as clients: Claude Code, Codex, OpenCode, omp, Aider, editors; endpoints, snippets, verification |
| `docs/ARCHITECTURE.md` | request path, threading, prefix reuse, memory, crates |
| `docs/ABLATION.md` | directional ablation sidecar: training and serving |
| `docs/BACKENDS.md` | backends, build matrix, adding an accelerator |
| `docs/ZAYA.md` | ZAYA1.5-8B: architecture as implemented, decode path, parity |
| `docs/MESH.md` | splitting a model across machines |
| `docs/REPORT.md` | device reports: run the workload, what the file holds, how to share it |
| `rust/tachyon-desktop/README.md` | tray app: models, server, profiles, coding agents; Android app and phone page |
| `rust/tachyon-ggml/README.md` | the phone's own model: llama.cpp on the CPU and the Adreno GPU |
| `docs/adr/` | architecture decisions |
| `docs/ROADMAP.md` | where the project is going |
| `docs/BRAND.md` | mark, wordmark, colour and type tokens, voice, images |
| `CONTRIBUTING.md` | tests, exactness and benchmark rules |
| `AGENTS.md` | the same rules, written for coding agents |
| `SECURITY.md` | network exposure, MCP control, reporting issues |

The docs are also published as a site, built from `docs/` with mdBook
(`mdbook serve docs` previews it locally).

## Non-goals

Training, fine-tuning, a model hub, running the tachyon engine on a phone. A
phone is a client: the Android app and the page that Safari opens talk to a
server on a Mac (`rust/tachyon-desktop/README.md`). An Android build with the
`ondevice` feature also runs a small model on the phone itself, through
llama.cpp rather than the tachyon engine (`rust/tachyon-ggml/README.md`).

## License

Apache-2.0, see `LICENSE`. Third-party components and their licenses are
listed in `NOTICE`.
