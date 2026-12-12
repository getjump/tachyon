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

## Tests

The default gate needs no model:

```bash
cd rust
cargo test --workspace
```

It covers unit, integration, property, differential (tokenizer against
Python goldens), chaos (failing prefill, cache exhaustion, panicking sampler)
and fuzz-smoke tests. Tests that read only `tokenizer.json` or shard headers
also run when the checkpoint directory exists.

Tests that load the 32 GB checkpoint are opt-in. Run them alone, one process,
never beside another process that holds the model:

```bash
cd rust
TACHYON_RUN_QWEN4=1 cargo test -p tachyon-model -- --test-threads=1
TACHYON_RUN_QWEN4=1 cargo test -p tachyon-engine --lib -- --ignored --test-threads=1
TACHYON_RUN_QWEN4=1 cargo test --release -p tachyon-mesh --features mlx --test qwen4_split
cargo test -p tachyon-portable --features mesh
```

Fuzz targets live in `rust/tachyon-testkit/fuzz` (seed corpora checked in)
and `rust/tachyon-formats/fuzz`; run them with `cargo fuzz run <target>`.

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

## Style

Run `cargo fmt`; new code adds no compiler or clippy warnings. Commit
messages: a `component: what changed` subject, a body that says why.
