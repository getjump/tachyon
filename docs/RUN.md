# Running tachyon

## Model

tachyon serves a 4-bit MLX conversion of Qwen4-35B-A3B
(`Qwen4MoeForConditionalGeneration`, affine quantization, group 64): 32.15 GB
in 7 safetensors shards, plus `config.json`, `tokenizer.json` and
`chat_template.jinja`, published as `mlx-community/Qwen4-35B-A3B-4bit`:

```bash
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/.cache/qwen4-35b
```

Another directory works too: pass `--model DIR` or point `TACHYON_QWEN4_DIR`
at it. Before reading weights, tachyon checks `architectures` in the root
`config.json`. Qwen4 checkpoints declare `Qwen4MoeForConditionalGeneration`
or `Qwen4MoeForCausalLM`. Single-machine MLX and torch also serve
`ZayaForCausalLM` from bf16 weights; portable and mesh serve Qwen4 only. A
missing or unrecognized architecture is an error, not a fallback to Qwen4.

It needs ~28.5 GB resident (`tachyon-cli plan` prints the figure for your
settings), so a 48 GB Mac is the practical minimum without a memory budget. On a smaller machine set `TACHYON_MEM_BUDGET` (GB): the loader
keeps hot experts in RAM and reads the rest from disk, slower but without
swapping (`docs/CONFIG.md`). When the budget holds every expert, the load
reads them all before the server reports ready, so the first request runs at
full speed; otherwise the load prints a warning with the budget that would.

## Experimental Vulkan on Linux

The optional Vulkan backend runs dense and GGUF matrix products on a hardware
Vulkan 1.2 compute device. It prefers an integrated GPU. Attention, recurrent
state, routing and affine-quantized products run on the host. The backend
caches up to 3 GiB of reusable weights and stages routed experts in batches.
GPU floating-point reductions can change logits and greedy choices. This path
does not implement speculative decoding.

Install a C++17 compiler, Vulkan headers and loader, a hardware driver and
`glslc`. Run these commands from `rust/` with `TACHYON_QWEN4_DIR` pointing
to the directory containing both Qwen4-35B-A3B UD-IQ4_XS GGUF shards.

```bash
cargo build --release -p tachyon-cli --no-default-features --features vulkan
./target/release/tachyon-cli probe
./target/release/tachyon-cli serve --backend vulkan --addr 127.0.0.1:9000
```

For an integrated GPU with ample shared memory, select `--backend vulkan-resident`
to reuse expert weights across decode steps. At load time the backend copies
compatible banks into GPU memory and reports the resident matrix count.
This increases startup time and avoids repeated copies during generation.
The extra allocation limit is the smaller of 17 GiB and 75% of the device-local
heap, in addition to the standard weight cache. Standard staging handles
unsupported devices, banks that do not fit and calls that mix banks.
On systems with limited RAM or signs of swapping, use `--backend vulkan`.

Set `TACHYON_VULKAN_FUSED=1` with `vulkan-resident` to chain dependent
projections during single-token decode. Each resident routed expert group,
shared expert pair and combining hyper-connection uses one submission.
The GPU evaluates SiLU, mixes streams and combines selected experts.
The CPU evaluates single-output F32 gates in the shader’s reduction order.
Floating-point contraction and GPU exponentials can change logits
and generated tokens. Leave the variable unset for the exact path. Prompt
batches and layers without compatible resident weights use the standard path.

The probe lists compiled backends. Loading a model verifies device access.
Stop the server before running the checkpoint checks or measuring decode.

```bash
TACHYON_RUN_QWEN4=1 cargo test --release -p tachyon-portable --features vulkan -- --test-threads=1
TACHYON_PROMPT_IDS=248045,846,198,3710,369,220,17,10,17,30,248046,198,248045,74455,198,248068 \
TACHYON_TOKENS=64 cargo run --release -p tachyon-portable --features vulkan --bin tachyon-portable-run -- vulkan
```

## Build

```bash
python3 -m venv .venv && .venv/bin/pip install mlx==0.32.5
cd rust
cargo build --release -p tachyon-cli
./target/release/tachyon-cli probe
```

`probe` prints the backends in the binary, the MLX version, the device and a
small quantized-matmul timing; if it fails, the MLX install is the problem,
not the model. `tachyon-cli --version` prints the version; quote it in bug
reports.

Prebuilt archives are attached to each GitHub release: `aarch64-apple-darwin`
includes MLX and its Metal library next to the binary (`lib/`), the others
carry the portable `cpu` backend only. Unpack and run `bin/tachyon-cli` from
the archive; `SHA256SUMS` lists the checksums.

Without Apple Silicon (Linux, Windows, Intel Macs) build without MLX; no
Python is needed:

```bash
cd rust
cargo build --release -p tachyon-cli --no-default-features --features portable
./target/release/tachyon-cli serve --backend cpu
```

The `cpu` backend is the default in such a build. It is much slower than
`mlx`, has no prefix snapshots, speculative decoding, probes or ablation, and
attends densely at every length (`docs/BACKENDS.md`).

With an NVIDIA GPU (and libtorch from a PyTorch wheel) add the `torch`
feature. The build finds libtorch through `TORCH_ROOT` or the Python named by
`TACHYON_TORCH_PYTHON`; without either it compiles a stub, `probe` does not
list `torch`, and `--backend torch` exits with a message naming the cause:

```bash
python3 -m venv /opt/torch && /opt/torch/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
cd rust
export TACHYON_TORCH_PYTHON=/opt/torch/bin/python
export CUDA_HOME=/usr/local/cuda   # toolkit for the opt-in CUDA-graph decode (TACHYON_TORCH_GRAPH=1)
cargo build --release -p tachyon-cli --no-default-features --features torch,portable
TACHYON_TORCH_DEVICE=cuda ./target/release/tachyon-cli serve --backend torch
```

`torch` is the default backend of a build that has it linked, ahead of `cpu`.
It serves the same 4-bit checkpoint, one sequence at a time, without prefix
snapshots, device sampling, speculative decoding, probes or ablation
(`docs/BACKENDS.md`).

## Serve

```bash
cd rust
./target/release/tachyon-cli serve --addr 127.0.0.1:9000
```

Wait for `tachyon serve: ready on http://127.0.0.1:9000/v1`. Load takes about
10 s. Run one model process at a time: two copies of the weights do not fit.

Before it reads a weight byte, `serve` prints a `memory plan:` line and checks
it against this machine's memory (less 2 GB kept for the system) or
`TACHYON_MEM_BUDGET`. A plan that does not fit is refused: `serve` exits 1
with the number that does not fit and the knobs that change it, instead of
loading into swap. Earlier versions loaded anyway. `serve --force-load` loads
despite the plan and logs that it did (`docs/CONFIG.md`, "Memory plan before
load"); a script or service that starts `serve` on a machine the plan rejects
needs the flag or a budget. `tachyon-cli plan` prints the plan without loading.

To serve other machines, listen on their network with a token; clients send
it as their API key:

```bash
TACHYON_API_TOKEN="$(openssl rand -hex 24)" ./target/release/tachyon-cli serve --addr 0.0.0.0:9000
```

Without a token `serve` refuses any address but loopback. The connection is
plain `http`: over an untrusted network use a tunnel or a TLS proxy
(`docs/API.md`, "Authentication"). The desktop app does this for you with
Share on the network.

Past the checkpoint's indexer budget (2048 tokens) the model switches to
sparse (picked-key) attention, as the reference does; tachyon runs it on the
GPU (`TACHYON_QSA`, on by default). Without the indexer weights or Metal it
refuses those lengths unless `TACHYON_DENSE_LONG` allows a dense fallback,
which diverges from the reference above the budget (`docs/CONFIG.md`).

Prefix reuse is on by default: a prompt that extends an earlier one restores
a snapshot and prefills only the new tokens, so an agent's long system prompt
is paid for once. Snapshots also persist on disk across restarts
(`docs/CONFIG.md`, "Prefix reuse").

## Clients

Any OpenAI-compatible client works with base URL `http://127.0.0.1:9000/v1`,
any API key, and model `qwen4-35b`. Anthropic Messages clients use base URL
`http://127.0.0.1:9000`. Endpoints and request fields: `docs/API.md`.
Agent-by-agent setup for Claude Code, Codex, OpenCode, omp, Aider and
editors, with snippets and checks: [Coding agents](CODING-AGENTS.md).

```bash
curl -s http://127.0.0.1:9000/v1/models
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":16}'
```

Clients that send no sampling parameters get greedy decoding. For reasoning
models that can loop; set defaults that match the model card:

```bash
TACHYON_SAMPLING_DEFAULTS='{"temperature":1.0,"top_p":0.95,"top_k":20}' \
  ./target/release/tachyon-cli serve
```

`harness/omp/` holds a profile for [omp](https://omp.sh)
(a terminal coding agent from Stencil Labs). It points at the on-demand
proxy (`127.0.0.1:9010`, below); for a server started by hand, change
`baseUrl` in `harness/omp/models.yml` to port 9000.

```bash
PI_CODING_AGENT_DIR="$PWD/harness/omp" omp --model tachyon/qwen4-35b
```

## Desktop app

`rust/tachyon-desktop` is a tray app that downloads models, runs
`tachyon-cli serve` with a chosen profile and opens coding agents pointed at
it. It does not link MLX and runs on macOS, Windows and Linux; away from an
Apple Silicon Mac it runs the Mock profile or connects to a remote server.
It is optional and does not carry the engine: it uses the `tachyon-cli` it
finds, or downloads and checks the engine of its own version (Preferences,
Engine).

The same app shares a running server on the local network behind a token; an
Android app (built from the same crate) and any phone browser, iPhone Safari
included, use it as a chat client. Built with the `ondevice` feature, the
Android app also runs small models on the phone itself through llama.cpp
(`rust/tachyon-ggml/README.md`): a short list of GGUF models, or any GGUF
file of a public Hugging Face repo. With the `tachyon` feature it also runs
Qwen3.5 0.8B and 2B (4-bit MLX checkpoints) on tachyon's own portable
runtime, on the phone's CPU. Build and usage:
`rust/tachyon-desktop/README.md`; the share listener: `docs/API.md`.

Prebuilt engine and app, and the install script's options
(`--cli`, `--desktop`, `TACHYON_*` variables): [Install](INSTALL.md).

## Several machines

`serve --mesh` splits the model's layers between this machine and
`tachyon-cli worker` processes on others, so a model larger than one machine's
memory runs; it does not make one machine's model faster. Setup, link check
and limits: `docs/MESH.md`.

## On demand

`harness/ondemand/` runs tachyon as a macOS LaunchAgent: a small proxy listens
on `127.0.0.1:9010`, starts the server on the first request, and stops it
after 15 idle minutes so the 32 GB are free the rest of the time.
`harness/ondemand/install.sh` builds, pins the binary and loads the agent;
`--uninstall` removes it.

## Device report

`tachyon-cli doctor` checks the machine first with the same probe the report
uses: OS, chip, total and free memory, swap, free disk in the checkpoint
directory (`--model DIR`, as `serve`) and the prefix-snapshot directory,
portable CPU features, MLX and Metal. It prints one line per check with a fix
for each problem and exits 1 when a check fails; `--json` prints the checks
for tools. docs/REPORT.md lists them.

`tachyon-cli report` runs a fixed workload on the backend `serve` would use
and writes a report of this machine: per-phase timings, a Perfetto timeline,
system readings and, on `mlx`, an op profile. Share it through the link it
prints; that is how tachyon gets tuned for hardware we do not have
(`docs/REPORT.md`).

```bash
cd rust
./target/release/tachyon-cli report            # --quick for a short run, --full for a long one
./target/release/tachyon-cli report --backend cpu
```

## Troubleshooting

- `checkpoint absent`: pass `--model DIR` or set `TACHYON_QWEN4_DIR`.
- `model_not_found`: the request `model` must equal `--model-id`
  (`qwen4-35b` by default).
- `address already in use`: another server holds the port; stop it rather
  than loading a second copy of the weights.
- `is reachable from other machines`: a non-loopback `--addr` needs
  `TACHYON_API_TOKEN` (or `--api-token`).
- Empty or garbled output: check that the checkpoint directory has
  `tokenizer.json` and `chat_template.jinja`.
- Heavy swapping during load: close large apps or set `TACHYON_MEM_BUDGET`.
