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
| `--mcp-host HOST` | | extra allowed `Host`, merged into the same guard as `--allow-host` (repeatable); `/mcp` is also bounded by `--max-body-mb` |
| `--ablation FILE` | `$TACHYON_ABLATION` | directional ablation sidecar applied at runtime (`mlx` only) |
| `--ablation-default on\|off` | `on` | whether the plain model id uses the sidecar |
| `--nice` | `$TACHYON_NICE`, else off | back off when the rest of the machine needs memory, GPU or disk (see [Nice mode](#nice-mode)) |
| `--mesh HOST:PORT,...` | off | split the model's layers between this machine and these workers, in pipeline order (`mlx` only; `docs/MESH.md`) |
| `--mesh-split A..B,...` | split by memory | explicit spans, the first one this machine's: `0..20,20..40` |
| `--mesh-mem-gb N` | three quarters of RAM | memory this machine offers to the split by memory |
| `--mesh-balance B` | off: split in proportion to memory | plan by preference from 0 (speed: keep the most layers here, run alone when the model fits) to 1 (economy: keep the fewest); not with `--mesh-split` |
| `--allow-host HOST` | | extra `Host` name the server answers (repeatable; `--mcp-host` adds to the same list). IP literals and `localhost` are always served, and so is any name on a request that carries the `--api-token`; every other name needs listing, this computer's own included; `*` serves any. See `docs/API.md`, "Browser guard" |
| `--allow-origin ORIGIN` | | extra browser `Origin` allowed to call the API (repeatable), e.g. `https://chat.example.com`; `*` allows any. An allowed origin also gets the CORS preflight answer, so a browser page can call the API |
| `--max-queue N` | `64` | generations that may wait for the engine; past it a request gets 429 with `Retry-After` |
| `--max-tokens-limit N` | `131072` | ceiling on `max_tokens` (`max_output_tokens` on Responses); a larger request gets 400 |
| `--max-body-mb N` | `8` | request body limit in MiB for every route, `/mcp` included; a larger body gets 413 |

MCP steering tools read vector files only from `TACHYON_MCP_DATA_DIR`; without
it they accept inline vectors only.

`tachyon-cli mcp [--url URL] [--token TOKEN]` bridges MCP over stdio to a
running server's `/mcp`; it never loads a model. The token defaults to
`$TACHYON_MCP_TOKEN`, else `$TACHYON_API_TOKEN`.

## `doctor`

`tachyon-cli doctor [--json] [--model DIR]` checks the machine with the same
probe as `report`, without loading a model: OS, chip, total and free memory,
swap, free disk in the checkpoint directory (`--model` as in `serve`, default
`TACHYON_QWEN4_DIR` or `~/.cache/qwen4-35b`), free disk in the prefix-snapshot
directory against `TACHYON_PREFIX_DISK_RESERVE_GB` (skipped with
`TACHYON_PREFIX_DISK=0`), the CPU features the portable kernels use, and MLX
and Metal. One `ok`, `warn` or `fail` line per check with a fix; a check the
OS has no probe for is `skip` (not checked), not `warn`. It exits 1 when any
check fails. The memory line compares total memory with the checkpoint's
`plan` (a fixed 28.5 GB when the checkpoint is absent or the build has no
MLX); low free memory is only a warning, because a running `serve` holds its
weights and the figure is low while it is up. Sizes are decimal GB. `--json` prints the checks for
tools (`{"schema": 1, "status": ..., "checks": [...]}`).

## `pull`

`tachyon-cli pull OWNER/REPO[:REVISION]` downloads a model into the
checkpoint directory (`TACHYON_QWEN4_DIR` or `~/.cache/qwen4-35b`), resumes
partial files, verifies every file (size and SHA-256 against the LFS object id
for LFS files, size and git blob oid for the rest), and refuses a repository
whose `config.json` architecture the binary does not serve before fetching
weights. It reads `HF_TOKEN` for gated repositories (sent as bearer auth and
never printed) and `HF_ENDPOINT` for a mirror. It does not read `HF_HOME`: a
token saved by `hf auth login` works in the desktop app but not in `pull`.

## `run`

`tachyon-cli run OWNER/REPO[:REVISION]` or `tachyon-cli run DIR` pulls the
model when it is missing (see `pull` above), prints the memory plan, loads
the engine and opens an interactive terminal chat (`docs/RUN.md`). With no
argument it uses the default checkpoint directory. Ctrl-C stops the
current generation first and exits on the second press; `/exit` leaves.

| flag | default | meaning |
|---|---|---|
| `--serve` | off | only serve, like `serve`; every `serve` flag is forwarded |
| `--max-tokens N` | `4096` | tokens per chat answer, reasoning included (chat mode only) |
| `--hide-reasoning` | off | chat only: replace streamed reasoning with a `[thinking...]` notice |
| `--backend`, `--model-id`, `--tokenizer`, `--ablation`, `--ablation-default`, `--nice`, `--force-load` | as `serve` | load shaping, in both modes |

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
| `TACHYON_ABLATION_ANY_CHECKPOINT` | `0` | `1` applies an ablation sidecar that names a different checkpoint, with a warning; by default the load refuses it before reading any weight (`docs/ABLATION.md`, "Checkpoint binding") |
| `TACHYON_TOKENIZER` | `<dir>/tokenizer.json` | tokenizer used by tests |
| `TACHYON_CRASH_DIR` | `$XDG_STATE_HOME/tachyon/crashes` (else `~/.local/state/tachyon/crashes`) on Linux, `tachyon-crashes` in the temp directory elsewhere | where an engine crash bundle goes: version, backend, model id, settings, the panic and the last engine log lines (up to 64 lines or 16 KB, each cut at 512 bytes), never prompt or reply text; written by temp file and rename, the newest 20 stay; the desktop app sets `crashes/` in its data folder. A panic or engine error is caught; a C++ abort or a kill ends the process with no bundle (see `docs/API.md`) |
| `TACHYON_DEVICE` | GPU | `cpu` forces the MLX CPU device |
| `TACHYON_TORCH_DEVICE` | `cuda` when present, else `cpu` | device of the `torch` backend: `cpu`, `cuda`, `cuda:N` or `mps` |
| `TACHYON_TORCH_INT4` | `1` | `0` keeps the `torch` backend's linears as dequantized bf16 (4x the memory; debugging). With `1`, a linear whose shape cannot be packed warns once on stderr and runs dense bf16 instead of failing the load |
| `TACHYON_TORCH_DISABLE` | `0` | build-time: `1` builds `tachyon-torch` as its stub instead of linking libtorch, so the backend is absent from `probe` |
| `TACHYON_TORCH_CXX11_ABI` | `1` | build-time: `0` compiles the torch bridge with the old C++ ABI to match a `TORCH_ROOT` build; any other value uses the new ABI |
| `TACHYON_TORCH_GRAPH` | `0` | `1` replays the `torch` backend's single-token decode as a captured CUDA graph, about 2.5x faster (and flat in the context length) on a CUDA build with the toolkit found at build time; greedy tokens then differ from the eager decode in the last bits (`docs/BACKENDS.md`). The same switch captures the ZAYA decode step |
| `TACHYON_TORCH_FUSED_NORM` | `0` | `1` runs the `torch` backend's RMS norms as one fused ATen kernel instead of seven small ones; fewer kernel launches per token (most visible with the graph, and on ROCm), greedy tokens can differ from the default in the last bits (`docs/BACKENDS.md`); applies to ZAYA as well |
| `TACHYON_TORCH_GRAPH_BODY` | `0` | `1` runs the ZAYA decode step as the graph's ops (device-side expert gather, masked attention over the whole KV buffer) on any device without capturing it; for checking that step on a CPU, not for speed |
| `TACHYON_TORCH_PREFILL_CHUNK` | `4096` | rows per forward of the ZAYA prefill on the `torch` backend; longer prompts run in chunks |
| `TACHYON_TORCH_MOE_GATHER` | `0` | `1` makes the eager `torch` decode pick the routed experts on the device instead of reading their ids back; the graph decode always does |
| `TACHYON_TORCH_MTP` | unset | directory of the converted MTP head (`model.safetensors`, `MTP.json`) for the `torch` backend; loaded next to the checkpoint when set |
| `TACHYON_TORCH_DFLASH` | unset | directory of a DFlash 2 block draft (`config.json`, `model.safetensors`) for the `torch` backend, loaded next to the checkpoint when set; every greedy verify pass then takes a whole block (8 rows) and `TACHYON_TORCH_SPEC=0` turns that off (`n` verifies the first `n` of its 7 proposals); not together with `TACHYON_TORCH_MTP` or `TACHYON_TORCH_TK` |
| `TACHYON_TORCH_SPEC` | `0` | `1`..`6`: drafts per verify pass of the `torch` backend's greedy decode, drafted by the MTP head (needs `TACHYON_TORCH_MTP`); several tokens per pass, sampled decode unchanged; pays off with `TACHYON_TORCH_GRAPH=1`. With `TACHYON_TORCH_TK=1` the pass runs on the fused kernels, commits exactly the tokens plain decoding would, and `1` is the fastest; on the ATen graph rounding-level differences from plain decode, 2 or 3 is the useful range. With `TACHYON_TORCH_DFLASH` it defaults to on with the whole block, `1`..`7` verify that many proposals (`3` was the fastest on an RTX 5090, 1.59x of plain decode; the whole block 1.23x) |
| `TACHYON_TORCH_TK` | `0` | `1` runs the `torch` backend's single-token decode through its own fused CUDA/HIP kernels (about ten per layer) and the MoE block of every pass through them; implies `TACHYON_TORCH_GRAPH=1`. Needs a build that compiled them (below) and the Qwen4-35B-A3B geometry; the routed experts are then kept only in the kernels' layout. Rounding-level differences from the ATen decode (`docs/BACKENDS.md`) |
| `TACHYON_TORCH_GDN_CHUNK` | `64` | chunk of the `torch` backend's GatedDeltaNet prefill; `0` runs the token recurrence |
| `TACHYON_QSA` | `1` | sparse (picked-key) attention past the indexer budget, as in the reference; `0` turns it off. Needs Metal and the checkpoint's indexer weights |
| `TACHYON_DENSE_LONG` | `0` | when QSA is off or unavailable, serve prompts past the indexer budget with dense attention: `1` unlimited, `N` up to N tokens, `0` refuse. Diverges from the reference above the budget |
| `TACHYON_FUSED` | `1` | `0` runs every model op by op instead of on the fused Metal kernels and traced layers: the reference path for A/B and bug reports (Qwen4 decode and prefill, the expert cache's one-position steps, ZAYA). Always off without Metal |
| `TACHYON_KV_BITS` | `16` | Attention KV precision for Qwen4: `16` keeps bf16 keys and values; `8` stores completed 256-token blocks as int8 with one f32 scale per block and KV head (the partial tail block stays bf16). Opt-in, changes output bits; snapshots, prefix sharing, COW, batched decode, exact verification and memory admission use the same blocks (a block that fills while a rollback mark can still return into it keeps its bf16 rows). Any other value means `16` |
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
| `TACHYON_BATCH` | `0` | `1` decodes concurrent requests together instead of one after another. Each request gets the tokens it would get served alone. With a draft (`TACHYON_DFLASH`) a request drafts while it is the only one; once another queues it stops drafting and they decode together |
| `TACHYON_BATCH_MAX` | `4` | most requests decoded together, at most 16 |
| `TACHYON_BATCH_TOKENS` | `65536` | most tokens (prompts plus tokens generated so far) the requests decoded together may hold; a request whose prompt would pass it waits. A request alone is never refused for its size |

Batching covers greedy and plain sampled requests (the GPU sampler, with
presence and frequency penalties) on the `mlx` backend. Requests that ask for
logprobs, structured output or interventions, requests on an ablated model id,
and every request while DFlash or MTP rounds are on run one at a time, after
the requests being decoded finish. Requests wait in arrival order: a request
that does not fit waits for room, and the requests behind it wait too. Waiting
requests count toward `--max-queue`.

While a request prefills in a batch, each scheduler step advances one prefill
chunk (the step's token budget) and decodes the requests already running
between chunks, so a long prompt does not stall them. A chunk is never split,
so every request still gets the tokens it would get served alone. MTP rounds
(`TACHYON_MTP`) are the exception: they run one request at a time, so with
`TACHYON_BATCH=1` and `TACHYON_MTP` set, prefill remains a barrier and
`split_prefill_supported` is false. DFlash (`TACHYON_DFLASH`) supports split
prefill.

With a memory limit (the `TACHYON_MEM_BUDGET` plan on MLX Qwen4), admission
also checks memory. Each request reserves its recurrent state copies (two while the decode step
ahead holds the previous state) plus KV for its maximum length (prompt plus
`max_tokens` tokens) at the capacity the graph allocates: the prompt reserve
with `KV_DECODE_HEADROOM`, rounded up to `KV_STEP`, or the geometric growth
capacity with its bounded slack when `max_tokens` passes that reserve. The
charge is against the limit less the committed part of the plan: resident
weights, the expert cache budget, the prefix snapshot share (or the physical
bytes the snapshot store actually holds, if larger; blocks shared with a live
cache are charged to that request only while a request owns it, blocks shared
with parked requests are charged to them, and a pool's snapshot-only blocks
plus free slab rows (less live/parked unallocated reservations already charged
to those requests) are charged once across snapshots sharing it), scratch,
MLX cache and runtime overhead.
Admission evicts prefix snapshots above the plan's share and
re-reads the memory budget before it decides: a request that cannot fit even
alone is rejected with 400 `memory_limit_exceeded` naming the bytes it needs
and the bytes available, before any prefill, and a request that does not fit
beside the held ones waits in arrival order (after the same eviction and
re-read).

When memory runs short, the engine first evicts prefix snapshots above the
plan's snapshot share. If memory is still short during an interleaved prefill,
the incoming (newest) request's prefill is suspended and requeued before any
older held request is preempted. A resuming request is newer than every held
one, so pressure drops it back to preempted before any held request is
preempted. Otherwise the newest held request is preempted: its KV is dropped
and it waits, then resumes when memory frees by replaying its prompt and
accepted tokens in chunks between other requests' decode steps (with the same
GPU command-buffer timeout retry as a normal prefill), never drawing during
replay. Greedy tokens match an uninterrupted run and the other requests'
tokens do not change. A sampled request restores its sampling parameters, the
penalties in force (including loop-guard escalations) and the counts of its
device draws; a seeded request advances its key past those draws, while an
unseeded request continues with a fresh key. Two drafter cases are exceptions
to the chunked, non-drawing replay: with `TACHYON_MTP`, split prefill is
unavailable, so a preempted request uses the synchronous fallback
(`resume_prefill`), prefilling through the MTP drafter (drawing during replay)
and stalling other held requests, with no GPU-timeout retry; with sampled
DFlash rounds (`TACHYON_DFLASH_SAMPLED=1`), `park()` hands the rounds' sampler
to the device with a seed from the rounds' generator, while resume restarts
from the request seed, so a seeded sampled DFlash request does not continue
the same random stream after preemption (greedy output is unaffected). A
preempted request that still cannot fit alone after snapshots above the plan's
share are evicted and memory is shed fails with `memory_limit_exceeded` even
if it has already streamed output. A cancelled request releases its KV before
the step's decode. No separate switch: the limit is `TACHYON_MEM_BUDGET`;
without a limit only the token budget applies.

With four concurrent 256-token requests on an M4 Pro, batching took the
aggregate decode from about 75 to about 130 tok/s and the worst time to first
token from about 10 s to under 1 s; a single request decodes at the same
speed with it on or off.

## Portable backend

| variable | default | meaning |
|---|---|---|
| `TACHYON_PORTABLE_CHUNK` | `256` | prefill chunk in tokens; cancellation is checked between chunks |
| `TACHYON_PORTABLE_PREFETCH` | `2` | threads that read ahead, on the host backends (`cpu`, `neon-i8`), the experts a step routed to and, after them, the weights of the next two layers (`MADV_WILLNEED`); with it on, the expert banks and host tables are also marked random-access. `0` leaves paging to the OS; at most 64 threads. Matters when the checkpoint does not fit in RAM (see docs/BACKENDS.md); Unix only |
| `TACHYON_PORTABLE_RESIDENT` | `0` | `1` copies the weights every step reads (all but the routed experts, the token embedding and the n-gram tables: about 1.25 GB on the 35B checkpoint) into process memory at load and drops their file pages, so under memory pressure the OS evicts experts instead of them. The process then holds about 1.5 GB on the 35B: for memory caps from 2 GB (docs/BACKENDS.md); Linux drops the file pages, elsewhere the OS evicts them as usual |
| `RAYON_NUM_THREADS` | all cores | worker threads |

## ZAYA

Read when `--model` points at a ZAYA checkpoint (`docs/ZAYA.md`).

| variable | default | meaning |
|---|---|---|
| `TACHYON_ZAYA_DIR` | `~/.cache/zaya1.5-8b-diffusion` | checkpoint directory for tests and benches |
| `TACHYON_GLIMMER_DIR` | `~/.cache/muse-glimmer-1.5-30b` | Muse Glimmer checkpoint directory (the GGUF, `tokenizer.json`, optionally `config.json`) for tests and benches |
| `TACHYON_ZAYA_BITS` | `8` | load precision: `16` (bf16), `8` or `4` (affine MLX quantization of linears, experts, embedding and head; 4 bits does not pass parity) |
| `TACHYON_ZAYA_GROUP` | `64` | quantization group size; must be positive and divide `hidden_size`, `num_attention_heads * head_dim` and `moe_intermediate_size` for the weights the load quantizes |
| `TACHYON_ZAYA_HEAD_BITS` | unset | LM head at `4`, `5`, `6` or `8` bits as its own copy (the embedding lookup keeps `TACHYON_ZAYA_BITS`); `6` and `5` stay within the 8-bit parity bounds (teacher-forced greedy 63/64 and 60/64), `4` at group 64 does not |
| `TACHYON_ZAYA_EXPERT_BITS` | unset | experts at `4` or `8` bits independently of `TACHYON_ZAYA_BITS`; `4` stays within the 8-bit parity bounds with a larger worst top-64 logit difference (about 8 against 1.6) |


## Memory

| variable | default | meaning |
|---|---|---|
| `TACHYON_MEM_BUDGET` | unset | total budget in GB. When set, the loader plans prefill chunk, prefix slots, MLX cache and an expert cache to fit it, and streams the remaining routed experts from disk |
| `TACHYON_MAX_CONTEXT` | from the plan | longest context the budget plan must hold |
| `TACHYON_CACHE_LIMIT_MB` | `1024` | MLX buffer cache limit; the engine, the mesh worker and the desktop's spawned servers apply it at load |
| `TACHYON_WIRED_MB` | unset | MLX wired limit in MB, or `max` for the recommended working set; applied at load next to the cache limit, by the engine and by mesh workers |
| `TACHYON_WEIGHTS_MMAP` | `0` | `1` maps weights as no-copy views instead of reading them (macOS) |
| `TACHYON_MLOCK_WEIGHTS` | `0` | `1` locks weight buffers in RAM |
| `TACHYON_IDLE_CLEAR_CACHE` | `0` | `1` returns MLX's cache of freed buffers to the system between requests |
| `MLX_MAX_MB_PER_BUFFER` | `2048` | MLX command-buffer size cap, set by `tachyon_core::mlx_env::init_buffer_caps` unless already in the environment |
| `MLX_MAX_OPS_PER_BUFFER` | `60` | MLX command-buffer op cap, same rule |

`tachyon_core::mlx_env::init_buffer_caps` sets both caps before MLX reads its
environment; the CLI and every bench binary call it as the first statement of
`main`, so a probe or a bench measures the same configuration as `serve`.

### Memory plan before load

`serve` prints one `memory plan:` line before it loads anything: the weights
that stay in memory and the routed experts read on demand, the KV cache at the
configured context, the state and runtime overhead, and the budget the plan was
checked against: the `TACHYON_MEM_BUDGET` value, or this machine's memory less
2 GB kept for the system when the variable is unset. Sizes are decimal GB
(1e9 bytes), as in `TACHYON_MEM_BUDGET` and `tachyon-cli doctor`. A plan above
this machine's memory (less the same 2 GB) is refused too, even when the
budget itself is larger. The numbers come from the checkpoint headers and the
same planner the loader applies after the load, so no weight byte is read to
make the plan. The plan counts device memory, not the file: the vision tower
is not loaded, and the PLE n-gram tables stay out of it while `TACHYON_PLE_HOST`
reads them from the checkpoint file; `TACHYON_PLE_HOST=0` puts them on the
device and into the plan. A draft model (`TACHYON_DFLASH`, else `TACHYON_MTP`)
adds its `.safetensors` size, an upper bound when `TACHYON_DFLASH_BITS`
quantizes it at load. With `TACHYON_WEIGHTS_MMAP=1` (macOS) the weights the
loader maps from the checkpoint files (large single-segment tensors at an
aligned address or in the aligned sidecar) are file-backed and paged by the
system, so the unbudgeted plan lists them as read on demand and does not count
them as resident.

Refusing an over-budget plan is the default: earlier versions loaded and
swapped. When the plan does not fit, `serve` stops before reading a weight byte
and names the number that does not fit and the knobs that change it:
`TACHYON_MEM_BUDGET`, `TACHYON_PREFIX_SLOTS` and `TACHYON_PREFILL_CHUNK`
without a budget; with one, `TACHYON_MEM_BUDGET`, `TACHYON_MAX_CONTEXT` and
`TACHYON_PREFIX_SLOTS`. `serve --force-load` overrides a refused plan or an
invalid `TACHYON_MEM_BUDGET`: the process logs that it ignored the plan and
loads anyway, and the loader's own budget check still runs after the load. A
plan above this machine's memory is a swap risk; a budget is the supported way
to serve a checkpoint larger than RAM. If the plan itself cannot be made (the
checkpoint's headers do not fit the planner), `serve` prints
`memory plan unavailable` and loads without the check; the loader reports any
real problem with the files.

Exit codes, for `plan` and for `serve`'s refusal: `0` the plan fits (`serve`
loads), `1` the plan does not fit, `2` an error: a bad argument, an invalid
`TACHYON_MEM_BUDGET` or other knob value, or (`plan` only) a checkpoint it
cannot plan. `serve` exits 2 for every other startup error as well.

`tachyon-cli plan [--model DIR] [--json]` prints the same plan without loading
and uses the exit codes above. The desktop app runs it for the selected
profile, so the start warning and the stopped-server status line show the
server's plan rather than a separate estimate.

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
| `TACHYON_IO_THREADS` | `8` | reader threads for expert reads from disk; at most 64 |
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
| `TACHYON_PREFIX_LIVE` | `0` | `1` continues a prompt that extends the previous request's whole sequence (its prompt and every token it fed back) from the live cache, with the DFlash draft's context: an agent's next turn prefills only what follows the reply. Not exact: the reply's rows keep the bits of the steps that decoded them, so output can differ from a cold run |
| `TACHYON_PREFIX_BUDGET` | `131072` | cap on the summed token length of RAM snapshots; the newest is always kept |
| `TACHYON_PREFIX_DISK` | `1` | `0` disables on-disk snapshots |
| `TACHYON_PREFIX_DISK_DIR` | `~/.cache/tachyon/prefix` | on-disk snapshot directory |
| `TACHYON_PREFIX_DISK_GB` | `16` | on-disk snapshot budget |
| `TACHYON_PREFIX_DISK_RESERVE_GB` | `8` | stop writing snapshots while less than this much plus the file would remain free on the volume |
| `TACHYON_PREFIX_DISK_IDLE_S` | `30`, `0` in nice mode | seconds without requests before RAM snapshots are written to disk |
| `TACHYON_PREFILL_CHUNK` | from the plan | prefill chunk length in tokens; after a GPU command-buffer timeout the retry for that request halves it (see the timeout counters in `API.md`) and the configured value is restored afterwards |

A snapshot is keyed by the checkpoint, the ablation sidecar and the switches
that change numerics, so a restart with different settings never restores a
mismatched state. Attention KV is held in fixed 256-token blocks with a block
table and reference counts per sequence: a restored snapshot or cloned cache
shares the blocks of its prefix with the cache it came from, and the first
write to a shared block copies it. A pool compacts and shrinks its slab when
its live blocks plus reservations are much smaller than its capacity, and a
mapped disk restore copies KV into blocks and drops the mapping after the copy
is evaluated. There is no switch for this; it is the cache's only layout.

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
| `TACHYON_DFLASH` | unset | directory of a DFlash draft model; enables DFlash rounds (takes precedence over `TACHYON_MTP`). On Muse Glimmer it names the DFlash 2 drafter of that model (`Muse-Glimmer-1.5-30B-assistant`); it reads the target's raw token-table rows and the raw head product, and the residual stream entering layers `target_layer_ids + 1`; unset decodes plainly |
| `TACHYON_DFLASH_WIDTH` | draft block size | DFlash verification width (the next token plus proposals), at least 2 |
| `TACHYON_DFLASH_CONF_CUM` | unset | cut each DFlash block before the first proposal whose cumulative draft probability (product of the pick probabilities) falls below this value; unset: no cut |
| `TACHYON_DFLASH_COPY` | unset | copy chain: when the last `n` tokens occurred earlier in the prompt or output, verify that earlier continuation instead of drafting (code edits, agent turns quoting files); unset or `0`: off. On Muse Glimmer it also works without a draft: with `TACHYON_DFLASH` unset and this set, rounds verify copied continuations only and every other step is a plain step |
| `TACHYON_DFLASH_BITS` | `4` | precision of the draft's projections: `4` or `8` quantizes them at load (affine, groups of 64), `16` keeps bf16; the draft only proposes, so the output does not change |
| `TACHYON_DFLASH_SAMPLED` | `0` | `1` also drafts sampled requests (temperature above 0, `1 <= top_k <= 256`) with DFlash, using speculative sampling |
| `TACHYON_DFLASH_SAMPLE_DRAFT` | `walk` | proposals of sampled rounds: `walk` draws them from the draft's transition scores, `point` takes the greedy walk |
| `TACHYON_DFLASH_DRAFT_T` | the request's temperature | temperature of the `walk` draws |
| `TACHYON_DFLASH_VERIFY` | `block` | acceptance rule of sampled rounds: `block` (block verification) or `token` (token-wise rejection) |
| `TACHYON_VERIFY_EVAL_LAYERS` | `1` | layers the K-row verify builds before it submits them to the GPU, so the GPU runs the first layers while the host builds the rest of the graph; `0` builds the whole graph first. Evaluation boundaries change no kernel, so the output bits are the same |
| `TACHYON_VERIFY_EXACT` | `1` | `0` verifies drafted rows (Qwen4 and Muse Glimmer) with batched kernels: on the fused path the dense projections (GDN and attention projections, the LM head) run as MLX's multi-row quantized matmul, which reads each weight tile once for every row but rounds a few outputs per thousand differently from the one-row kernel, and past the QSA indexer's key budget all rows pick their keys in one multi-position selection and attend in one sparse kernel, as prefill does, so greedy output can depart from plain decoding; `1` gives every verified row the bits of a decode step |
| `TACHYON_ROWS_PAD` | `0` | batch-invariant rows (experimental): `P > 0` makes a decode step round like the K-row verification instead of the verification replaying the one-row kernels. Quantized products of up to 16 rows run padded to at least `P` rows through MLX's multi-row matmul, whose rows never mix (a weight shape whose rows round differently somewhere in `P..16` pads to 16, reported once on stderr), and the hyper-connection mix runs on per-position matrix tiles. Verification then costs about what `TACHYON_VERIFY_EXACT=0` costs and greedy output stays identical to plain decoding in this mode, but plain decoding's own bits change and a decode step costs more; `4` is the smallest pad from which MLX 0.32.5 on Apple M4 Pro dispatches one kernel. There, at `4`: an 8-row verification 30.6 ms (39.5 with the exact rows kernels, 29.0 with `TACHYON_VERIFY_EXACT=0`), a decode step 16.3 ms (13.7); DFlash width 8 over 37 prompts of 256 tokens 98.3 tokens/s against 92.2 exact (one pass), and plain decoding without a draft about a fifth slower |

Both keep greedy output identical to plain decoding (unless
`TACHYON_VERIFY_EXACT=0`; with `TACHYON_ROWS_PAD`, to plain decoding in that
mode). Sampled DFlash rounds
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
that accept nothing, or once rounds cost more per token than a plain step,
the request takes plain steps and tries drafting again after 64 tokens
(doubling after each try that is still slower, up to 1024). At 20.5-21.5k tokens of context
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
| `TACHYON_CLI` | unset | path to `tachyon-cli`. The path set in Settings, Engine wins; without either the app looks next to its executable, in a `target/release` of a parent folder, then on `PATH` |
| `HF_TOKEN`, `HF_ENDPOINT` | Hugging Face defaults | token and mirror for model downloads; `tachyon-cli pull` reads these too |
| `HF_HOME` | Hugging Face default | token directory for the desktop app; `tachyon-cli pull` does not read it |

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
| `TACHYON_GLIMMER_DRAFT_DIR` | unset | Muse Glimmer DFlash-2 drafter directory for the drafting tests and `glimmer_dflash` bench |
| `TACHYON_GLIMMER_PRECISIONS` | `bf16` | comma list of activation precisions the real-checkpoint Glimmer checks run |
| `TACHYON_GLIMMER_REF` | unset | directory with the llama.cpp reference captures the real-checkpoint Glimmer checks compare with |
| `TACHYON_RUN_GLIMMER` | unset | `1` runs the tests that load the Muse Glimmer GGUF |
| `TACHYON_MESH_CUT`, `TACHYON_MESH_STEPS` | `20`, `48` | layer where the mesh split test cuts the model, and decode steps it compares |
| `MLX_ROOT` | `.venv/.../site-packages/mlx` | MLX install the build links against (builds with the `mlx` feature) |

## Benchmark programs

The benchmark programs (`rust/tachyon-bench` bins, the `probe_*` examples of
`tachyon-mlx`, `tools/bench-guard.sh`, the Python harnesses) are not product
code and read no knobs of the registry above. They share two flags and one
override:

| flag | meaning |
|---|---|
| `--force` | run past a refusal of the host guard (another model process, free memory below the plan or unreadable). The only override: the refusals it passed are recorded in the result's `guard` block, and a forced quality or soak run cannot pass its gate |
| `--result-json PATH` | where a Rust probe writes its result JSON (`runs/<probe>.json` by default): the guard block, `valid`/`invalid` and the probe's own `results` |

The environment equivalents a Rust probe also reads (the `--force` switch,
a memory plan of your own, and `qwen4_dflash`'s former memory-only switch,
kept as a deprecated alias that sets the plan to 0) are listed in the
`tachyon_bench::guard` module documentation.

`CONTRIBUTING.md`, "Performance claims", has the rules.
