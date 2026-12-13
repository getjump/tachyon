# Contributing

## Device reports

You can help without writing code: run `tachyon-cli report` on your machine
and attach the file it writes to a
[device report](https://github.com/getjump/tachyon/issues/new?template=device-report.yml)
issue. Reports from many machines decide which kernels, chunk sizes and
defaults to tune next. `docs/REPORT.md` describes the workload, the file and
what it leaves out.

## Build

macOS on Apple Silicon, Rust (edition 2024), Python 3 for the MLX library.

```bash
python3 -m venv .venv && .venv/bin/pip install mlx==0.32.5
cd rust
cargo build --workspace --all-targets
```

`build.rs` finds MLX in `.venv` at the repo root; `MLX_ROOT` overrides it.

The Rust version is pinned in `rust/rust-toolchain.toml`, which also covers
`rust/tachyon-desktop` and `rust/tachyon-ggml`. With rustup, the first
`cargo` command in `rust/` asks you to run
`rustup toolchain install` there; CI reads the version from the same file, so
local builds and every workflow job use one compiler. The file lists no
targets: add what you cross-build for (`rustup target add ...`). Fuzzing needs
nightly: `cargo +nightly fuzz run <target>`. Bump the version in its own change
after a clean `cargo clippy --workspace --all-targets -- -D warnings` on it.
`rust-version` in `rust/Cargo.toml` is the oldest compiler the code supports,
not the one CI uses.

MLX is pinned in the workflows and in these docs. A change to the pin has to
update every place and commit the version report of
`bench/mlx-versions/run.sh` (`docs/BENCH.md`, "Bumping MLX"); CI checks both.

On any other platform, or to check that a change keeps the build portable,
build without MLX: no Python, Metal or native library is involved.

```bash
cd rust
cargo build -p tachyon-cli --no-default-features --features portable
cargo test -p tachyon-portable -p tachyon-core
cargo test --no-default-features -p tachyon-model -p tachyon-engine -p tachyon-serve
```

Cargo features: `mlx` (default in `tachyon-model`, `tachyon-engine`,
`tachyon-serve` and `tachyon-cli`) links MLX; `portable` (default in
`tachyon-cli`) adds the CPU backend. Code that calls MLX sits behind
`#[cfg(feature = "mlx")]`. `docs/BACKENDS.md` describes how an accelerator
backend plugs in and what its PR must show.

## Release builds

The rust workspace builds `--release` with the profiles in `rust/Cargo.toml`:
`opt-level = 3`, thin LTO, one codegen unit, and unwinding panics. The engine's
crash bundles come from `catch_unwind` in `tachyon-serve`, so `panic = "abort"`
would lose them; the desktop app has its own profile in
`rust/tachyon-desktop/Cargo.toml`. `cargo bench` inherits the release profile,
so benches measure the code that ships.

Thin LTO with a single codegen unit changes build time and binary size
relative to Cargo's defaults; it is performance-neutral or better, not a
speedup to quote. Any "faster" claim still has to pass the protocol in
`docs/BENCH.md`.

## Tests

The model-free gate is:

```bash
cd rust
cargo test --workspace
```

It covers unit, integration, property, differential (tokenizer against
Python goldens), chaos (failing prefill, cache exhaustion, panicking sampler)
and fuzz-smoke tests. Tests that read only `tokenizer.json` or shard headers
also run when the checkpoint directory exists. On a Mac with MLX the command
also builds the MLX-linked crates; without MLX use the portable commands
above instead. CI's MLX job compiles the workspace tests but does not run
them, because hosted macOS runners have no full Metal GPU.

Tests that load the 32 GB checkpoint are `#[ignore]`d as well as opt-in: the
`#[ignore]` keeps a test that did not run from reporting `ok`, so select them
with `-- --ignored`. Run them alone, one process, never beside another
process that holds the model:

```bash
cd rust
TACHYON_RUN_QWEN4=1 cargo test -p tachyon-model -- --ignored --test-threads=1
TACHYON_RUN_QWEN4=1 cargo test -p tachyon-engine --lib -- --ignored --test-threads=1
TACHYON_RUN_QWEN4=1 cargo test --release -p tachyon-mesh --features mlx --test qwen4_split
cargo test -p tachyon-portable --features mesh
```

What CI runs (`.github/workflows/ci.yml`): rustfmt and clippy `-D warnings`;
the portable server build and parity tests on five OSes (ubuntu-latest,
ubuntu-24.04-arm, windows-latest, windows-11-arm, macos-15), with the mesh
transport, the format decoders, `tachyon-io` on every OS but Windows (its file
layer uses `std::os::unix`), the test kit with `--no-default-features`, and
the model, engine and server tests without MLX; an Apple Silicon job that
builds the workspace and compiles every test with MLX, then runs clippy; the
desktop app and bundle, the Android `cargo check`, the Python harnesses, the
UI smoke test, cargo-deny and a secret scan. The Metal job that runs the
`#[ignore]`d checkpoint tests is opt-in and commented out in the workflow.

Fuzz targets live in `rust/tachyon-testkit/fuzz` (seed corpora checked in)
and `rust/tachyon-formats/fuzz`; run them with `cargo fuzz run <target>`.

The desktop app's UI has a smoke test that needs no build, model or app
window. It opens every page of the desktop UI, the quick prompt, Tachy and the
phone page in headless Chrome against a fake backend, sends a chat, opens
Models, Best open models, and fails on any uncaught error, unhandled rejection,
`console.error`, failed request, or call of a command that has no answer in
`tools/ui-smoke/fixtures.js`. Needs Node 22 and Chrome (`CHROME_BIN` if it is
not in a usual place):

```bash
cd tools/ui-smoke
npm ci
node smoke.mjs        # screenshots go to tools/ui-smoke/out
```

A new Tauri command that the UI calls needs a line in `fixtures.js`; the test
reads the command list from `generate_handler!` in `src/lib.rs` and the pages
from the nav in `ui/index.html`.

## Changes that touch numerics

A change to the model graph, a kernel or the decode loop must keep the output
identical: the same greedy tokens (the benches print a token hash) and, for
the parity tests, the same logits. If a change trades exactness for speed it
has to be opt-in behind a switch and say so.

## Performance claims

A speed number in a commit or a doc needs:

- both arms in one process, interleaved A B A B, so thermal drift and
  background load hit both equally;
- the same token hash in both arms;
- no swap during the run (`tools/bench-guard.sh` takes the GPU lock and marks
  a run invalid past 256 MB of swap-outs);
- the median and the spread over at least 5 repetitions, the machine, the
  MLX version and the exact command.

`rust/tachyon-bench` has the harness (`BenchConfig`, `RunResult`,
`token_hash`); `qwen4_speed` is the canonical decode/prefill probe.

Every bench entry point runs `tools/bench-guard.sh` first: the Rust probes
in `rust/tachyon-bench`, the kernel probes in `rust/tachyon-mlx/examples`
(`probe_*`, which load no model and so have no memory plan, but still refuse a
host where another process holds the GPU), and the Python harnesses. It
refuses to start when another model process holds the lock or free memory is
below the run's plan (or cannot be read), unless `--force` is given. During
the run it samples swap-outs and GPU utilization, and more than 256 MiB of
swap-outs marks the run invalid.

Every run leaves a JSON with the same `guard` block (the preflight record, the
overridden refusals, the samples, the swap delta and an `invalid` flag): the
harnesses write it into their report, and a Rust probe writes
`runs/<probe>.json` (`--result-json PATH` chooses another file; schema
`tachyon-bench-result/1`, with `valid`, `invalid`, `invalid_reason` and
`completed` at the top). A probe that panics, or that swapped past the limit,
is invalid in that file, and a swapped probe exits 4. A probe with its own
argument parser reads its arguments through `tachyon_bench::guard::args()`,
which drops `--force` and `--result-json`. `--force` is the only override
of a refusal (`qwen4_dflash`'s former memory-only switch remains as a
deprecated alias that only sets the memory plan to 0, see `docs/CONFIG.md`);
a new bench entry point calls `tachyon_bench::guard::start()` (or
`start_with_plan(0)` without a model) and adds no override of its own.

Start a bench that loads a model with `tools/bench-guard.sh run -- COMMAND`.
`run` holds the model lock for the whole command, so a second guarded start is
refused while the first loads; the bench's own preflight (`check`, which takes
no lock) recognises the wrapper as the lock owner and passes. Without `run`,
two benches started within the same model-load window can both pass. A
`--force` run never takes over or removes a lock held by another live process.
A client-side harness (quality, soak, http_bench) names the server it measures
(`--server-port`, or the port in its `--base-url`) so the preflight does not
refuse that server.

## Style

Run `cargo fmt`; new code adds no compiler or clippy warnings. Commit
messages: a `component: what changed` subject, a body that says why.
