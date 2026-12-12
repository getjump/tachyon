# Configuration

`tachyon-cli serve` takes a few flags; everything else is an environment
variable read once at startup. Unset means the default in the table. Variables
not listed here are experiment switches: they can change or disappear without
notice.

`tachyon-cli knobs` lists every `TACHYON_*` variable the build reads, the
experimental ones included, with its kind, default, current value, whether it
can change output bits and the MCP toggle that changes it live. `--json`
prints the same for tools (`{"schema": 1, "knobs": [...]}`; a secret shows
only `"value": "set"`). `--check` reports variables in the environment that
are unknown, no longer read (with the one that took over) or malformed, and
exits 1 if there are any; `serve`, `worker`, `ablate` and `probe` print that
report on stderr at start. The registry is `rust/tachyon-core/src/knobs.json`;
`cargo test -p tachyon-core` fails when it and the sources or these docs
disagree.

## `serve` flags

| flag | default | meaning |
|---|---|---|
| `--model DIR` | `$TACHYON_QWEN4_DIR`, else `~/.cache/qwen4-35b` | checkpoint directory |
| `--tokenizer FILE` | `DIR/tokenizer.json` | tokenizer override |
| `--model-id ID` | `qwen4-35b` | id served in `/v1/models` and expected in requests |
| `--addr HOST:PORT` | `127.0.0.1:9000` | listen address; any address but loopback needs `--api-token` |
| `--api-token TOKEN` | `$TACHYON_API_TOKEN` | token every request must carry as `Authorization: Bearer` or `x-api-key`; `/health` and `/ready` stay open (`docs/API.md`, "Authentication"). Prefer the variable: a flag is visible in the process list |
| `--backend mlx\|torch\|cpu\|neon-i8\|mock` | `$TACHYON_BACKEND`, else the first backend in the build: `mlx`, `torch` when linked, else `cpu` | `cpu` is the portable backend (`docs/BACKENDS.md`); `neon-i8` is the same backend with int8 dot-product kernels, on aarch64 CPUs that have them; `torch` runs libtorch on CUDA, ROCm or CPU (`TACHYON_TORCH_DEVICE`, experimental); `mock` serves without a model (tests, client wiring) |
| `--reasoning inline\|field\|hidden` | `inline` | Chat Completions reasoning: in `content` inside think tags, in `reasoning_content`, or dropped |
| `--mcp` | off | MCP endpoint at `/mcp`, read-only tools |
| `--mcp-control` | off | MCP tools that change sampling defaults, caches, switches and steering |
| `--mcp-token TOKEN` | `$TACHYON_MCP_TOKEN`, else the API token | bearer token required by `/mcp` |
| `--mcp-host HOST` | | extra allowed `Host` for `/mcp` (repeatable) |
| `--ablation FILE` | `$TACHYON_ABLATION` | directional ablation sidecar applied at runtime (`mlx` only) |
| `--ablation-default on\|off` | `on` | whether the plain model id uses the sidecar |
| `--nice` | `$TACHYON_NICE`, else off | back off when the rest of the machine needs memory, GPU or disk (see [Nice mode](#nice-mode)) |
| `--mesh HOST:PORT,...` | off | split the model's layers between this machine and these workers, in pipeline order (`mlx` only; `docs/MESH.md`) |
| `--mesh-split A..B,...` | split by memory | explicit spans, the first one this machine's: `0..20,20..40` |
| `--mesh-mem-gb N` | three quarters of RAM | memory this machine offers to the split by memory |
| `--mesh-balance B` | off: split in proportion to memory | plan by preference from 0 (speed: keep the most layers here, run alone when the model fits) to 1 (economy: keep the fewest); not with `--mesh-split` |
| `--allow-host HOST` | | extra `Host` name the server answers (repeatable; `--mcp-host` adds to the same list). IP literals and `localhost` are always served, and so is any name on a request that carries the `--api-token`; every other name needs listing, this computer's own included; `*` serves any. See `docs/API.md`, "Browser guard" |
| `--allow-origin ORIGIN` | | extra browser `Origin` allowed to call the API (repeatable), e.g. `https://chat.example.com`; `*` allows any |
| `--max-queue N` | `64` | generations that may wait for the engine; past it a request gets 429 with `Retry-After` |
| `--max-tokens-limit N` | `131072` | ceiling on `max_tokens` (`max_output_tokens` on Responses); a larger request gets 400 |
| `--max-body-mb N` | `8` | request body limit in MiB; a larger body gets 413 |

MCP steering tools read vector files only from `TACHYON_MCP_DATA_DIR`; without
it they accept inline vectors only.

`tachyon-cli mcp [--url URL] [--token TOKEN]` bridges MCP over stdio to a
running server's `/mcp`; it never loads a model. The token defaults to
`$TACHYON_MCP_TOKEN`, else `$TACHYON_API_TOKEN`.

## `report` flags

`tachyon-cli report` runs a fixed workload and writes a device report
(`docs/REPORT.md`). `--backend`, `--model` and `--tokenizer` work as for
`serve`.

| flag | default | meaning |
|---|---|---|
| `--quick`, `--full` | standard preset | smaller or larger workload; the CPU backends run a lighter one per preset |
| `--out FILE` | `tachyon-report-<backend>-<UTC time>.json` | report path; the Markdown summary is written next to it as `.md` |
| `--lens N,N,..` | per preset (`128,512,2048` on `mlx`) | prompt lengths of the prefill scenarios, tokens, at least 16 |
| `--depth-tokens N` | per preset (32 on `mlx`) | tokens decoded after each prefill |
| `--tokens N` | per preset (256 on `mlx`) | tokens of the long decode |
| `--reps N` | per preset (3 on `mlx`) | repetitions of every scenario, interleaved |
| `--sustain SECS` | 0 (120 with `--full`) | back-to-back decode after the scenarios |
| `--no-profile` | profile on (`mlx`, Qwen4) | skip the decode-step op profile |
| `--sample-ms MS` | `250` | system sampling interval |

## Mesh

`tachyon-cli worker` holds a span of layers for a `serve --mesh` head on MLX,
`tachyon-worker` (crate `tachyon-portable`, feature `mesh`) on any CPU;
`tachyon-cli mesh-ping HOST:PORT` measures the link to a running worker
without loading anything (`docs/MESH.md`).

| flag or variable | default | meaning |
|---|---|---|
| `worker --listen HOST:PORT` | `127.0.0.1:9101` | worker listen address |
| `worker --model DIR` | as `serve` | checkpoint; must match the head's |
| `worker --layers A..B` | assigned by the head | load this span at start and accept only it |
| `worker --mem-gb N` | three quarters of RAM | memory offered to the head's split |
| `tachyon-worker --kernels NAME` | `cpu` | portable kernel set of a CPU worker (`neon-i8` on aarch64 CPUs with dot products, about three times faster); it takes `--listen`, `--model`, `--layers` and `--mem-gb` like `worker` |
| `mesh-ping --bytes N` | `24576` | bytes carried each way per round trip |
| `mesh-ping --count N` | `200` | round trips measured |
| `TACHYON_MESH_TOKEN` | none: required | shared secret of a head and its workers (the Noise pre-shared key that authenticates and encrypts their links), at least 16 random characters; the head, every worker and `mesh-ping` refuse to start without it, loopback included |
| `TACHYON_MESH_TRACE` | `0` | `1` prints per-step stage and link timings on the head |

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
| `TACHYON_TORCH_TK` | `0` | `1` runs the `torch` backend's single-token decode through its own fused CUDA/HIP kernels (about ten per layer) and the MoE block of every pass through them; implies `TACHYON_TORCH_GRAPH=1`. Needs a build that compiled them (below) and the Qwen4-35B-A3B geometry; the routed experts are then kept only in the kernels' layout. Rounding-level differences from the ATen decode (`docs/BACKENDS.md`) |
| `TACHYON_TORCH_GDN_CHUNK` | `64` | chunk of the `torch` backend's GatedDeltaNet prefill; `0` runs the token recurrence |
| `TACHYON_QSA` | `1` | sparse (picked-key) attention past the indexer budget, as in the reference; `0` turns it off. Needs Metal and the checkpoint's indexer weights |
| `TACHYON_DENSE_LONG` | `0` | when QSA is off or unavailable, serve prompts past the indexer budget with dense attention: `1` unlimited, `N` up to N tokens, `0` refuse. Diverges from the reference above the budget |
| `TACHYON_FUSED` | `1` | `0` runs every model op by op instead of on the fused Metal kernels and traced layers: the reference path for A/B and bug reports (Qwen4 decode and prefill, the expert cache's one-position steps, ZAYA). Always off without Metal |
| `TACHYON_DEVICE_SAMPLING` | `1` | `0` moves plain sampling (no logprobs, no structured output) from the GPU to the host |
| `TACHYON_ANE_PREFILL` | `0` | `1` splits prefill between the GPU and the Neural Engine (experimental; needs the Core ML models built by `tools/ane`) |

Build-time variables of the `torch` backend's fused kernels (`src/tk` in
`tachyon-torch`, compiled on Linux next to the graph build: nvcc from the CUDA
toolkit, or hipcc from `ROCM_PATH` with `TACHYON_TORCH_HIP_GRAPH=1`). If the
compiler fails on them, the build warns and goes on without them:

| variable | default | meaning |
|---|---|---|
| `TACHYON_TORCH_CUDA_ARCH` | `native` | nvcc `-arch` of the kernels: `sm_90`, `sm_120`, ...; `native` needs a GPU on the build machine |
| `TACHYON_TORCH_HIP_ARCH` | `native` | hipcc `--offload-arch`: `gfx942`, `gfx1100`, ... |
| `TACHYON_TORCH_TK_WARP` | `64` on ROCm | `32` for wave32 targets (RDNA) |
| `TACHYON_TORCH_TK_BUILD` | `1` | `0` builds without the kernels |

## Concurrent requests

| variable | default | meaning |
|---|---|---|
| `TACHYON_BATCH` | `0` | `1` decodes concurrent requests together instead of one after another. Each request gets the tokens it would get served alone |
| `TACHYON_BATCH_MAX` | `4` | most requests decoded together, at most 16 |
| `TACHYON_BATCH_TOKENS` | `65536` | most tokens (prompts plus tokens generated so far) the requests decoded together may hold; a request whose prompt would pass it waits. A request alone is never refused for its size |

Batching covers greedy and plain sampled requests (the GPU sampler, with
presence and frequency penalties) on the `mlx` backend. Requests that ask for
logprobs, structured output or interventions, requests on an ablated model id,
and every request while DFlash or MTP rounds are on run one at a time, after
the requests being decoded finish. Requests wait in arrival order: a request
that does not fit waits for room, and the requests behind it wait too. Waiting
requests count toward `--max-queue`.

With four concurrent 256-token requests on an M4 Pro, batching took the
aggregate decode from about 75 to about 130 tok/s and the worst time to first
token from about 10 s to under 1 s; a single request decodes at the same
speed with it on or off.

## Portable backend

| variable | default | meaning |
|---|---|---|
| `TACHYON_PORTABLE_CHUNK` | `256` | prefill chunk in tokens; cancellation is checked between chunks |
| `TACHYON_PORTABLE_PREFETCH` | `2` | threads that read ahead, on the host backends (`cpu`, `neon-i8`), the experts a step routed to and, after them, the weights of the next two layers (`MADV_WILLNEED`); with it on, the expert banks and host tables are also marked random-access. `0` leaves paging to the OS. Matters when the checkpoint does not fit in RAM (see docs/BACKENDS.md); Unix only |
| `TACHYON_PORTABLE_RESIDENT` | `0` | `1` copies the weights every step reads (all but the routed experts, the token embedding and the n-gram tables: about 1.25 GB on the 35B checkpoint) into process memory at load and drops their file pages, so under memory pressure the OS evicts experts instead of them. The process then holds about 1.5 GB on the 35B: for memory caps from 2 GB (docs/BACKENDS.md); Linux drops the file pages, elsewhere the OS evicts them as usual |
| `RAYON_NUM_THREADS` | all cores | worker threads |

## ZAYA

Read when `--model` points at a ZAYA checkpoint (`docs/ZAYA.md`).

| variable | default | meaning |
|---|---|---|
| `TACHYON_ZAYA_DIR` | `~/.cache/zaya1.5-8b-diffusion` | checkpoint directory for tests and benches |
| `TACHYON_ZAYA_BITS` | `8` | load precision: `16` (bf16), `8` or `4` (affine MLX quantization of linears, experts, embedding and head; 4 bits does not pass parity) |
| `TACHYON_ZAYA_GROUP` | `64` | quantization group size |
| `TACHYON_ZAYA_HEAD_BITS` | unset | LM head at `4`, `5`, `6` or `8` bits as its own copy (the embedding lookup keeps `TACHYON_ZAYA_BITS`); `6` and `5` stay within the 8-bit parity bounds (teacher-forced greedy 63/64 and 60/64), `4` at group 64 does not |
| `TACHYON_ZAYA_EXPERT_BITS` | unset | experts at `4` or `8` bits independently of `TACHYON_ZAYA_BITS`; `4` stays within the 8-bit parity bounds with a larger worst top-64 logit difference (about 8 against 1.6) |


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

## Expert cache

With `TACHYON_MEM_BUDGET`, the routed experts that do not fit the budget stay
on disk and a per-layer cache holds the rest. Outputs match the resident model
bit for bit; these knobs change only speed and what the cache keeps.

The load logs the plan (`tachyon: fat-free budget ...`) and a
`fat-free warning` when the budget leaves experts on disk, with the budget
that would hold them all, or when the plan's GPU memory exceeds what Metal
recommends for the device (`recommendedMaxWorkingSetSize`, a share of RAM).

| variable | default | meaning |
|---|---|---|
| `TACHYON_IO_THREADS` | `8` | reader threads for expert reads from disk |
| `TACHYON_MOE_SIDE` | `expert` | `expert` loads an expert's scales and biases with its weights; `layer` keeps every layer's scales and biases resident |
| `TACHYON_MOE_POLICY` | `lru` | eviction inside a layer: `lru` or `lfu` (decayed use count, ties by recency) |
| `TACHYON_MOE_HALF_LIFE` | `512` | LFU half-life, in positions of that layer |

| `TACHYON_MOE_SPECULATE` | `auto` | decode maps expert ids to cache slots on the GPU and checks the ids afterwards: `auto` per layer while its miss rate stays low, `1` always, `0` never (read the ids first) |
| `TACHYON_MOE_SPEC_MISS` | `0.8` | miss-rate threshold for `auto` (moving average of a layer's step misses) |
| `TACHYON_MOE_SPEC_LAG` | `1` | layers between a mapped step and the check of its ids |
| `TACHYON_MOE_WARM` | `1` | reads at load every expert of the layers whose cache share holds all of them, so a budget that fits every expert decodes at full speed from the first request (with `TACHYON_DFLASH` or `TACHYON_MTP`, after the draft is loaded); `0` starts with an empty cache that fills as requests route to experts |
| `TACHYON_MOE_TRACE` | unset | file that receives the routed expert ids of every counted layer step, for offline replay of eviction policies; the portable host backends write the same format for every layer step |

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
measured slower than plain decoding: a round verifying 8 rows costs about 3.7
plain steps there. A give-up guard, always on, limits that loss. Each request
starts with 4 plain steps that measure a plain step; after 12 rounds in a row
that accept nothing, or once rounds cost more than 1.15 plain steps a token,
the request takes plain steps and tries drafting again after 64 tokens
(doubling after each failed try, up to 1024). At 20.5-21.5k tokens of context
(320 greedy tokens) it takes width 8 from 0.47x to 0.73x of plain decoding and
width 4 from 0.73x to 0.84x; on short prompts it never fired.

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

Building the Android app with `--features ondevice` reads these
(`rust/tachyon-ggml/README.md`):

| variable | default | meaning |
|---|---|---|
| `TACHYON_GGML_VENDOR` | `rust/tachyon-ggml/vendor` | llama.cpp, KleidiAI and OpenCL-Headers sources fetched by `fetch.sh` |
| `TACHYON_GGML_ARM_ARCH` | `armv8.2-a+dotprod+fp16` | `-march` of ggml's CPU code; the app refuses on-device mode on a CPU without these features |
| `NDK_HOME`, `ANDROID_NDK_HOME` | unset | the NDK |

## Debugging

| variable | default | meaning |
|---|---|---|
| `TACHYON_DUMP_REQUEST` | unset | file the server overwrites with the body of each Chat Completions request |
| `TACHYON_DUMP_PROMPT` | unset | file the server overwrites with each rendered prompt, the text the model sees |

Both files hold the conversation in clear text.

## Tests

| variable | default | meaning |
|---|---|---|
| `TACHYON_RUN_QWEN4` | unset | `1` runs the tests that load the 32 GB checkpoint |
| `TACHYON_RUN_ZAYA` | unset | `1` runs the tests that load the ZAYA checkpoint |
| `TACHYON_MESH_CUT`, `TACHYON_MESH_STEPS` | `20`, `48` | layer where the mesh split test cuts the model, and decode steps it compares |
| `MLX_ROOT` | `.venv/.../site-packages/mlx` | MLX install the build links against (builds with the `mlx` feature) |
