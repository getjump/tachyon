# Configuration

`tachyon-cli serve` takes a few flags; everything else is an environment
variable read once at startup. Unset means the default in the table. Variables
not listed here are experiment switches: they can change or disappear without
notice.

## `serve` flags

| flag | default | meaning |
|---|---|---|
| `--model DIR` | `$TACHYON_QWEN4_DIR`, else `~/.cache/qwen4-35b` | checkpoint directory |
| `--tokenizer FILE` | `DIR/tokenizer.json` | tokenizer override |
| `--model-id ID` | `qwen4-35b` | id served in `/v1/models` and expected in requests |
| `--addr HOST:PORT` | `127.0.0.1:9000` | listen address |
| `--backend mlx\|torch\|cpu\|mock` | `$TACHYON_BACKEND`, else the first backend in the build: `mlx`, `torch` when linked, else `cpu` | `cpu` is the portable backend (`docs/BACKENDS.md`); `torch` runs libtorch on CUDA or CPU (`TACHYON_TORCH_DEVICE`); `mock` serves without a model (tests, client wiring) |
| `--reasoning inline\|field\|hidden` | `inline` | Chat Completions reasoning: in `content` inside think tags, in `reasoning_content`, or dropped |
| `--mcp` | off | MCP endpoint at `/mcp`, read-only tools |
| `--mcp-control` | off | MCP tools that change sampling defaults, caches, switches and steering |
| `--mcp-token TOKEN` | `$TACHYON_MCP_TOKEN` | bearer token required by `/mcp` |
| `--mcp-host HOST` | | extra allowed `Host` for `/mcp` (repeatable) |
| `--ablation FILE` | `$TACHYON_ABLATION` | directional ablation sidecar applied at runtime (`mlx` only) |
| `--ablation-default on\|off` | `on` | whether the plain model id uses the sidecar |
| `--nice` | `$TACHYON_NICE`, else off | back off when the rest of the machine needs memory, GPU or disk (see [Nice mode](#nice-mode)) |

MCP steering tools read vector files only from `TACHYON_MCP_DATA_DIR`; without
it they accept inline vectors only.

`tachyon-cli mcp [--url URL] [--token TOKEN]` bridges MCP over stdio to a
running server's `/mcp`; it never loads a model.

## Model and device

| variable | default | meaning |
|---|---|---|
| `TACHYON_QWEN4_DIR` | `~/.cache/qwen4-35b` | checkpoint directory (also used by tests and benches) |
| `TACHYON_TOKENIZER` | `<dir>/tokenizer.json` | tokenizer used by tests |
| `TACHYON_DEVICE` | GPU | `cpu` forces the MLX CPU device |
| `TACHYON_TORCH_DEVICE` | `cuda` when present, else `cpu` | device of the `torch` backend: `cpu`, `cuda`, `cuda:N` or `mps` |
| `TACHYON_TORCH_INT4` | `1` | `0` keeps the `torch` backend's linears as dequantized bf16 (4x the memory; debugging) |
| `TACHYON_TORCH_GRAPH` | `0` | `1` replays the `torch` backend's single-token decode as a captured CUDA graph, about 2.5x faster (and flat in the context length) on a CUDA build with the toolkit found at build time; greedy tokens then differ from the eager decode in the last bits (`docs/BACKENDS.md`) |
| `TACHYON_TORCH_FUSED_NORM` | `0` | `1` runs the `torch` backend's RMS norms as one fused ATen kernel instead of seven small ones; fewer kernel launches per token (most visible with the graph, and on ROCm), greedy tokens can differ from the default in the last bits (`docs/BACKENDS.md`) |
| `TACHYON_TORCH_MOE_GATHER` | `0` | `1` makes the eager `torch` decode pick the routed experts on the device instead of reading their ids back; the graph decode always does |
| `TACHYON_TORCH_MTP` | unset | directory of the converted MTP head (`model.safetensors`, `MTP.json`) for the `torch` backend; loaded next to the checkpoint when set |
| `TACHYON_TORCH_SPEC` | `0` | `1`..`6`: drafts per verify pass of the `torch` backend's greedy decode, drafted by the MTP head (needs `TACHYON_TORCH_MTP`); several tokens per pass, rounding-level differences from plain decode, sampled decode unchanged; pays off with `TACHYON_TORCH_GRAPH=1`, 2 or 3 is the useful range |
| `TACHYON_TORCH_GDN_CHUNK` | `64` | chunk of the `torch` backend's GatedDeltaNet prefill; `0` runs the token recurrence |
| `TACHYON_QSA` | `1` | sparse (picked-key) attention past the indexer budget, as in the reference; `0` turns it off. Needs Metal and the checkpoint's indexer weights |
| `TACHYON_DENSE_LONG` | `0` | when QSA is off or unavailable, serve prompts past the indexer budget with dense attention: `1` unlimited, `N` up to N tokens, `0` refuse. Diverges from the reference above the budget |
| `TACHYON_DEVICE_SAMPLING` | `1` | `0` moves plain sampling (no logprobs, no structured output) from the GPU to the host |
| `TACHYON_ANE_PREFILL` | `0` | `1` splits prefill between the GPU and the Neural Engine (experimental; needs the Core ML models built by `tools/ane`) |

## Portable backend

| variable | default | meaning |
|---|---|---|
| `TACHYON_PORTABLE_CHUNK` | `256` | prefill chunk in tokens; cancellation is checked between chunks |
| `RAYON_NUM_THREADS` | all cores | worker threads |

## Memory

| variable | default | meaning |
|---|---|---|
| `TACHYON_MEM_BUDGET` | unset | total budget in GB. When set, the loader plans prefill chunk, prefix slots, MLX cache and an expert cache to fit it, and streams the remaining routed experts from disk |
| `TACHYON_MAX_CONTEXT` | from the plan | longest context the budget plan must hold |
| `TACHYON_CACHE_LIMIT_MB` | `1024` | MLX buffer cache limit |
| `TACHYON_WIRED_MB` | unset | MLX wired limit in MB, or `max` for the recommended working set |
| `TACHYON_WEIGHTS_MMAP` | `0` | `1` maps weights as no-copy views instead of reading them (macOS) |
| `TACHYON_MLOCK_WEIGHTS` | `0` | `1` locks weight buffers in RAM |
| `TACHYON_IDLE_CLEAR_CACHE` | `0` | `1` returns MLX's cache of freed buffers to the system between requests |
| `MLX_MAX_MB_PER_BUFFER` | `2048` | MLX command-buffer size cap, set by `tachyon-cli` unless already in the environment |
| `MLX_MAX_OPS_PER_BUFFER` | `60` | MLX command-buffer op cap, same rule |

## Prefix reuse

| variable | default | meaning |
|---|---|---|
| `TACHYON_PREFIX` | `1` | `0` disables prompt-prefix snapshots |
| `TACHYON_PREFIX_SLOTS` | `8` (or the budget plan) | snapshots kept in RAM |
| `TACHYON_PREFIX_BUDGET` | `131072` | cap on the summed token length of RAM snapshots; the newest is always kept |
| `TACHYON_PREFIX_DISK` | `1` | `0` disables on-disk snapshots |
| `TACHYON_PREFIX_DISK_DIR` | `~/.cache/tachyon/prefix` | on-disk snapshot directory |
| `TACHYON_PREFIX_DISK_GB` | `16` | on-disk snapshot budget |
| `TACHYON_PREFIX_DISK_RESERVE_GB` | `8` | stop writing snapshots while less than this much plus the file would remain free on the volume |
| `TACHYON_PREFIX_DISK_IDLE_S` | `30`, `0` in nice mode | seconds without requests before RAM snapshots are written to disk |
| `TACHYON_PREFILL_CHUNK` | from the plan | prefill chunk length in tokens |

A snapshot is keyed by the checkpoint, the ablation sidecar and the switches
that change numerics, so a restart with different settings never restores a
mismatched state.

## Nice mode

With `--nice` or `TACHYON_NICE=1` the server watches memory pressure, swap,
its own footprint, thermal pressure, scheduler and GPU latency, disk queue
depth and load, paces decode and prefill, sheds caches, waits while memory
is short and exits (code 75) after sustained critical memory. Details,
signals and log lines: [NICE.md](NICE.md).

| variable | default | meaning |
|---|---|---|
| `TACHYON_NICE` | off | `1` turns nice mode on (same as `--nice`) |
| `TACHYON_NICE_SHARE` | `0.5` | share of physical RAM the process footprint should stay under |
| `TACHYON_NICE_CALM_S` | `5` | calm seconds before stepping one level down |
| `TACHYON_NICE_HOLD_S` | `60` | longest wait per request while memory is short |
| `TACHYON_NICE_EXIT_S` | `5` | seconds of critical memory before the process exits with code 75; `off` never exits |
| `TACHYON_NICE_GPU_PRIORITY` | `2` | Metal queue priority for the default GPU stream (1 is Metal's default); `off` leaves it |
| `TACHYON_NICE_LIMITS` | see NICE.md | thresholds, `key=value,...`: `swapout_shed`, `swapout_hold`, `thrash`, `hiccup_ms`, `gpu_ms`, `disk_qd`, `load`, `thermal` |
| `TACHYON_NICE_SIGNALS` | unset | file of `key=value` that overrides measured signals each tick (tests) |

The on-demand launcher (`harness/ondemand`) has matching flags: `--nice`,
`--nice-unload-seconds`, `--nice-headroom-gb`.

## Speculative decoding

| variable | default | meaning |
|---|---|---|
| `TACHYON_MTP` | unset | directory of an MTP draft head; enables MTP rounds |
| `TACHYON_DFLASH` | unset | directory of a DFlash draft model; enables DFlash rounds (takes precedence over `TACHYON_MTP`) |
| `TACHYON_DFLASH_WIDTH` | draft block size | DFlash verification width (the next token plus proposals), at least 2 |
| `TACHYON_DFLASH_CONF_CUM` | unset | cut each DFlash block before the first proposal whose cumulative draft probability (product of the pick probabilities) falls below this value; unset: no cut |
| `TACHYON_DFLASH_SAMPLED` | `0` | `1` also drafts sampled requests (temperature above 0, `1 <= top_k <= 256`) with DFlash, using speculative sampling |
| `TACHYON_DFLASH_SAMPLE_DRAFT` | `walk` | proposals of sampled rounds: `walk` draws them from the draft's transition scores, `point` takes the greedy walk |
| `TACHYON_DFLASH_DRAFT_T` | the request's temperature | temperature of the `walk` draws |
| `TACHYON_DFLASH_VERIFY` | `block` | acceptance rule of sampled rounds: `block` (block verification) or `token` (token-wise rejection) |

Both keep greedy output identical to plain decoding. Sampled DFlash rounds
keep the output distribution of plain sampling; for a given seed the text
differs from a plain sampled run. Their speed on the model is not measured yet.

A DFlash draft is the Hugging Face repo `RadixArk/Qwen4-35B-A3B-Dflash2` as
downloaded. An MTP head directory holds `model.safetensors` (the checkpoint's `mtp.*` tensors,
quantized to 4-bit, group 64) and `MTP.json` (`{"layer": N, "bits": 4,
"group_size": 64}`, the main-model layer index the head is stored as); no
conversion script ships yet.

On 34 short prompts (192 greedy tokens), `TACHYON_DFLASH_WIDTH=8` with
`TACHYON_DFLASH_CONF_CUM` between 0.4 and 0.6 ran at about 1.26x plain decoding,
against 1.12x for a fixed width of 4. At 20k tokens of context and more, DFlash
measured slower than plain decoding.

## Sampling and loops

| variable | default | meaning |
|---|---|---|
| `TACHYON_SAMPLING_DEFAULTS` | unset | JSON object of sampling defaults for requests that do not set them, e.g. `{"temperature":1.0,"top_p":0.95,"top_k":20}` |
| `TACHYON_SAMPLING_DEFAULTS_OFF` | unset | overrides of the above for requests with reasoning off |
| `TACHYON_LOOP_GUARD` | `1` | `0` turns off the reasoning loop guard, which closes a reasoning block that keeps repeating itself |
| `TACHYON_LOOP_ESCALATE` | unset | JSON penalties a detected loop switches to before reasoning is closed, e.g. `{"presence_penalty":1.5}` |

## Desktop app

| variable | default | meaning |
|---|---|---|
| `TACHYON_CLI` | unset | path to `tachyon-cli`. The path set in Preferences wins; without either the app looks next to its executable, in a `target/release` of a parent folder, then on `PATH` |
| `HF_TOKEN`, `HF_HOME`, `HF_ENDPOINT` | Hugging Face defaults | token, token directory and mirror for model downloads |

`tachyon-desktop --hidden` starts in the tray without opening the window.

## Tests

| variable | default | meaning |
|---|---|---|
| `TACHYON_RUN_QWEN4` | unset | `1` runs the tests that load the 32 GB checkpoint |
| `MLX_ROOT` | `.venv/.../site-packages/mlx` | MLX install the build links against (builds with the `mlx` feature) |
