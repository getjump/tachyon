# Device reports

tachyon is tuned on a few machines. A device report tells us how it runs on
yours: one command runs a fixed workload with the backend `serve` would use
and writes one file with the machine's facts, per-phase timings, a timeline
and, on `mlx`, where a decode step spends its time. Reports from many
machines decide which kernels, chunk sizes and defaults to tune next.

## Run it

```bash
cd rust
cargo build --release -p tachyon-cli
./target/release/tachyon-cli report
```

Without Apple Silicon build the portable binary and run the CPU backend
(`neon-i8` on aarch64 CPUs with dot-product instructions):

```bash
cd rust
cargo build --release -p tachyon-cli --no-default-features --features portable
./target/release/tachyon-cli report --backend cpu
```

The model is the one `serve` loads (`--model DIR`, else `TACHYON_QWEN4_DIR`,
else `~/.cache/qwen4-35b`; `docs/RUN.md`). Close other heavy apps, stay on
AC power and leave the machine alone until the command prints its summary.
`TACHYON_*` variables apply as they do for `serve` and are recorded in the
report.

| preset | flag | `mlx` workload | CPU workload |
|---|---|---|---|
| quick | `--quick` | prompts of 128 tokens, 64-token decode, 1 rep, no profile | 64 tokens, 16-token decode |
| standard | (default) | 128, 512 and 2048 tokens, 256-token decode, 3 reps, op profile | 128 and 512 tokens, 64-token decode, 2 reps |
| full | `--full` | adds 8192 tokens, 512-token decode, 5 reps, 120 s sustained decode | adds 2048 tokens, 60 s sustained |

The CPU backends are 10-100x slower than `mlx`, so their presets are
smaller; even so a standard CPU run takes minutes, and `--quick` is the one
to try first on a slow machine.

Flags override a preset:

| flag | meaning |
|---|---|
| `--backend B` | `mlx`, `cpu`, `neon-i8` or `mock` (default: `TACHYON_BACKEND`, else the first backend in the build) |
| `--model DIR`, `--tokenizer FILE` | checkpoint, as for `serve` |
| `--out FILE` | report path (default `tachyon-report-<backend>-<UTC time>.json` in the current directory); the summary goes next to it as `.md` |
| `--lens N,N,..` | prompt lengths of the prefill scenarios, tokens (at least 16) |
| `--depth-tokens N` | tokens decoded after each prefill |
| `--tokens N` | tokens of the long decode |
| `--reps N` | repetitions of every scenario |
| `--sustain SECS` | back-to-back decode after the scenarios, to expose throttling |
| `--no-profile` | skip the op profile |
| `--sample-ms MS` | system sampling interval (default 250) |

`--backend mock` runs the whole pipeline without a model in a second; it
checks the build, not the hardware.

## What runs (workload `v1`)

All requests are greedy with thinking off; prompts are synthetic text from a
fixed word list, different in every request so no prefix snapshot is hit.

1. Load the model (timed).
2. Three warmups: the first request (its TTFT is reported as `cold_ttft_ms`:
   kernel compilation and first allocations) and two notes prompts whose
   token counts fit the words-per-token rate used to size the prompts.
3. `reps` rounds, interleaved: one prefill scenario per prompt length (the
   prompt, then `depth_tokens` of decode at that depth), then the long
   decode.
4. Optionally the sustained decode.
5. On `mlx` with Qwen4, the op profile: the parts of one decode step timed on
   the loaded weights (graph build, Metal encoding and device wait per part,
   over every layer that has it), and quantized matmuls at M = 1..256.

A sampler thread reads the process and the machine every `--sample-ms`:
memory footprint (macOS) or RSS (Linux), CPU time, thermal pressure, memory
pressure, swap, GPU utilization (macOS: the GPU's registry counters; Linux:
`gpu_busy_percent` of AMD cards), and on Linux the hottest thermal zone and
the mean CPU clock.

## The file

The report is a Chrome trace in the JSON object format: open it at
<https://ui.perfetto.dev> (or `chrome://tracing`) to see the load, every
request split into prefill and decode, the gap between streamed chunks, and
the sampler's counters on one timeline. The report itself is the
`tachyon_report` object in the same file:

| field | what |
|---|---|
| `schema`, `workload`, `created_utc`, `settings` | report version, workload version, when, with which settings |
| `build` | version, commit, target, debug or release, features, backends |
| `device` | OS, CPU (brand, clusters, caches, features such as `dotprod`, `i8mm`, `avx2`, `avx512vnni`), memory and swap, GPU, power source and power mode, machine model; on `mlx` the MLX version, Metal architecture and a quantized-matmul timing |
| `knobs` | `TACHYON_*` variables that were set; secrets as `"set"` |
| `model` | checkpoint directory name, architecture, quantization, size, a hash of its config and index |
| `load` | load seconds, memory after load |
| `runtime.before`, `runtime.after` | the engine's `runtime_stats`: fused path, prefix cache, MoE cache, MLX memory |
| `cold_ttft_ms` | TTFT of the first request |
| `aggregates[]` | per scenario: medians and ranges of TTFT, prefill tok/s and decode tok/s, chunk-gap percentiles, whether greedy output was identical across reps, throttling drift of the sustained run, the decode path the engine took |
| `runs[]` | every request: client-side TTFT, total, decode and end-to-end rates, chunk-gap percentiles, a hash of the output text, and the engine's own trace of it |
| `profile` | the op profile, or why there is none |
| `system` | a reading at start, and summaries of the samples over the measured scenarios and over the whole run |
| `sample_output` | the start of the last long decode, to spot broken numerics |
| `warnings` | conditions that make the numbers unrepresentative: debug build, battery, low power mode, a busy machine, heavy thermal pressure, swapping, nondeterministic greedy output, failed requests |

TTFT and decode rates come from the engine when it reports them (`runs[].engine`)
and from the client side of the stream otherwise; both are kept. Chunk gaps
are measured between streamed text chunks, which are single tokens on plain
decode and whole accepted drafts under speculative decoding.

### What it does not contain

No user name, host name, serial number, network address or file path: the
home directory, user and host names are replaced in every string before the
file is written (`~`, `<user>`, `<host>`). Prompts are synthetic. The file is
plain JSON; read it before you share it.

## Share it

`tachyon-cli report` ends with a link to a new issue on
<https://github.com/getjump/tachyon/issues> with the device-report form filled
in (title, device, OS, backend, model and, when it fits, the summary). Attach
the `.json` file (drag it into the form), check the summary and submit. One
issue per report: each one carries its own labels and discussion, and the
`device-report` label lists them all:
<https://github.com/getjump/tachyon/issues?q=label%3Adevice-report>.

A machine that is already listed is still worth a report: another OS
version, power mode or backend changes the numbers.

## Reading reports

Every number in `aggregates` is comparable across reports with the same
`workload`, `settings.preset` and `settings.backend`. Before comparing two
reports check their `warnings` and `system.measured`: a run that swapped or
throttled measures the machine's limits, not the engine.

```bash
jq '.tachyon_report.aggregates[] | {scenario, ttft_ms, prefill_tok_s, decode_tok_s}' report.json
jq '.tachyon_report.profile.decode_parts | sort_by(-.total_ms) | .[:10]' report.json
```

## Limits

- Backends: `mlx`, `cpu`, `neon-i8` and `mock`. Split models (`serve --mesh`),
  the libtorch backend and the phone app's on-device model are not covered.
- The op profile exists for Qwen4 on `mlx` only; its rows are timed in
  isolation and do not add up to a full step.
- GPU utilization and GPU memory are machine-wide, not per process.
- Linux has no thermal-pressure level; the hottest zone's temperature and
  the CPU clock stand in for it. Windows reports little beyond timings.
