# tachyon: notes for coding agents

tachyon is a latency-first LLM inference engine and server. The host is Rust
(`rust/`, one cargo workspace, plus `rust/tachyon-desktop/` and
`rust/tachyon-ggml/` with their own);
the math runs in MLX through a `cxx` bridge on Apple Silicon, or in plain
Rust in the portable backend anywhere else. `README.md` has the layout,
`docs/ARCHITECTURE.md` the request path. These rules repeat
`CONTRIBUTING.md` for agents; when the two disagree, `CONTRIBUTING.md` wins.

## Build and test

On Apple Silicon, with MLX in `.venv` at the repository root (or `MLX_ROOT`
naming the `mlx` package directory):

```bash
python3 -m venv .venv && .venv/bin/pip install mlx==0.32.5
cd rust && cargo build --workspace --all-targets && cargo test --workspace
```

Anywhere, without MLX, Python or Metal:

```bash
cd rust
cargo build -p tachyon-cli --no-default-features --features portable
cargo test -p tachyon-portable -p tachyon-core
cargo test --no-default-features -p tachyon-model -p tachyon-engine -p tachyon-serve
```

`cargo test --workspace` needs no model, but on a Mac with MLX it includes
the MLX-linked crates; `CONTRIBUTING.md` gives the without-MLX commands CI
runs. Tests that load the 32 GB checkpoint are `#[ignore]`d and opt-in:
`TACHYON_RUN_QWEN4=1 cargo test -p tachyon-model -- --ignored
--test-threads=1` runs them. Run them alone, one process, never beside
another process that holds the model.

CI (`.github/workflows/ci.yml`) runs rustfmt, clippy with `-D warnings`, the
portable tests on five OSes, the format decoders, `tachyon-io` where it
builds (not Windows), the test kit without MLX, the portable backend with the
mesh transport, the MLX build and clippy with the tests compiled only, the
desktop app, the Python harness tests, cargo-deny and a secret scan. The
Metal/checkpoint job is opt-in and commented out. Run the matching commands
before you call a change done.

## Agent gate

`scripts/gate.sh` is the fast PR bar: rustfmt (workspace and desktop), portable clippy
with `-D warnings`, and portable/core tests. The full MLX/workspace CI jobs stay in
`.github/workflows/ci.yml`.

## Rules

- **Exact output.** A change to the model graph, a kernel or the decode loop
  keeps greedy tokens identical (the benches print a token hash) and parity
  logits unchanged. A change that trades exactness for speed is opt-in behind
  a switch and says so.
- **Speed claims** follow "Performance claims" in `CONTRIBUTING.md`: both
  arms interleaved in one process, same token hash, no swap, median and
  spread over at least 5 runs, with the machine and the exact command.
- **Docs in the same change.** A new flag, environment variable, endpoint or
  default is documented in `docs/CONFIG.md`, `docs/API.md`, `docs/RUN.md` or
  `README.md`, and the commit message names it.
- **Write for a public repository.** State the conclusion and how to
  reproduce it. A measurement is its setup and its result. No paths from your
  machine, host names, run logs, dates of runs or notes to yourself; paths
  come from `tachyon_model::default_checkpoint_dir()`, environment variables
  or the repository layout.
- **Copied or ported code** names its origin and license in a header, gets an
  entry in `NOTICE`, and its license text goes to `third_party/`. Code from
  copyleft projects is not copied.
- **Style.** `cargo fmt`; no new compiler or clippy warnings; comments say
  why, not what. Commit subject `component: what changed`, body says why.
- **Small changes.** Keep a change to one purpose; do not reformat or rename
  code you were not asked to touch.

## Local instructions

If `AGENTS.local.md` exists in the repository root, read it as well:
maintainers keep untracked, machine-specific instructions there.
