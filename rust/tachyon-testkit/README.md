# tachyon-testkit

Runnable test suite for the tachyon engine. It covers the pure layers
(`tachyon-core`, `tachyon-engine` cache/commit/worker, `tachyon-model`
tokenizer/sampler) and never loads a 32 GB checkpoint.

**Safety:** nothing here calls `Model::load_dir`, `TACHYON_RUN_QWEN4=1`, or any
test that allocates model weights. The only filesystem inputs are
`tokenizer.json`, `config.json`, and safetensors *headers* (8-byte length + JSON).

## Layout

| Path | Suite |
| --- | --- |
| `tests/unit_sampler.rs` | greedy sampler: ties, NaN, empty, determinism |
| `tests/unit_tokenizer.rs` | chat rendering, fixture encode/decode, IO errors |
| `tests/unit_config.rs` | config parsing, vision wrapper, quantization, invalid configs |
| `tests/unit_layout.rs` | KV/GDN/PLE byte math, state regions, bounds |
| `tests/integration_worker.rs` | prefill/decode call counts, error propagation, cancellation |
| `tests/integration_cache.rs` | append/rollback, fork, prefix fork, CoW, pool exhaustion |
| `tests/integration_commit.rs` | one eval per step, sync/async, env policy, buffer cap |
| `tests/property_invariants.rs` | proptest: block table, shape math, sampler, region bounds |
| `tests/differential_tokenizer.rs` | Rust vs Python golden JSON (ids, tokens, decoded) |
| `tests/chaos_faults.rs` | failing graph, cache exhaustion, poisoned lock, cancelled generation |
| `tests/fuzz_smoke.rs` | corpus + deterministic mutations must not panic |
| `tests/mlx_smoke.rs` | opt-in MLX probe/array roundtrip (no weights) |
| `data/tokenizer_fixture.json` | hermetic WordLevel tokenizer (no checkpoint needed) |
| `data/golden/*.json` | Python-generated goldens, provenance in `scripts/` |
| `fuzz/` | cargo-fuzz crate, targets, seed corpus, runner script |

## Exact commands

From the repository root:

```bash
# Everything except the opt-in MLX tests.
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml

# One suite at a time.
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test unit_sampler
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test unit_tokenizer
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test unit_config
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test unit_layout
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test integration_worker
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test integration_cache
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test integration_commit
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test property_invariants
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test differential_tokenizer
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test chaos_faults
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test fuzz_smoke

# Opt-in MLX runtime checks (initialises Metal; still no model load).
TACHYON_RUN_MLX=1 cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test mlx_smoke

# Concise output.
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml -- --nocapture
```

### Workspace membership

The crate is a workspace member, so the same commands work from `rust/` as
`cargo test -p tachyon-testkit`.

## Dependencies

`tachyon-testkit`:

```toml
[dependencies]
tachyon-core = { path = "../tachyon-core", version = "0.0.1" }
tachyon-engine = { path = "../tachyon-engine", version = "0.0.1" }
tachyon-model = { path = "../tachyon-model", version = "0.0.1" }
tachyon-mlx = { path = "../tachyon-mlx", version = "0.0.1" }
serde_json = "1"

[dev-dependencies]
proptest = "1"
tempfile = "3"
tokenizers = "0.21"
```

`tokenizers` is only used by the differential test to compare token *strings*
against the Python golden (the wrapper in `tachyon-model` exposes ids/decoded
text but not per-id token text).

## Fuzzing

The hermetic smoke test runs in normal `cargo test`:

```bash
cargo test --manifest-path rust/tachyon-testkit/Cargo.toml --test fuzz_smoke
```

The real libFuzzer targets live in `rust/tachyon-testkit/fuzz/` and require a
nightly toolchain plus `cargo-fuzz`:

```bash
cargo install cargo-fuzz
rustup toolchain install nightly
cd rust/tachyon-testkit/fuzz
cargo fuzz list                       # loader_header, tokenizer, config
FUZZ_SECONDS=120 ./fuzz.sh            # all targets, checked-in corpus
cargo fuzz run loader_header -- -max_total_time=60
```

Corpus seeds: `fuzz/corpus/{loader_header,tokenizer,config}/`. The fuzzer writes
to `fuzz/artifacts/` and `fuzz/target/`; both are disposable. A successful run
also appends new units to the corpus directories, so prune them (or copy the
corpus to a scratch directory) before committing.

### Known finding: tokenizer decoder deserialization panic

A 10 s `tokenizer` run found a panic inside the pinned `tokenizers` 0.21.4
deserializer (`decoders/mod.rs:90`, `.expect("Helper")`) on a crafted
`decoder` object. The minimised input is checked in as
`fuzz/findings/tokenizer_decoder_panic.json` and is deliberately **not** in the
corpus so the hermetic smoke test stays green:

```bash
cd rust/tachyon-testkit/fuzz
DYLD_LIBRARY_PATH=../../../.venv/lib/python3.15/site-packages/mlx/lib \
  cargo fuzz run tokenizer findings/tokenizer_decoder_panic.json
```

Consequence: `Tokenizer::from_file` can panic on hostile tokenizer JSON rather
than return `Error::Io`. The loader-header and config targets are clean
(67k and 461k executions in 8 s each). Fixing the tokenizer panic belongs to
`tachyon-model`/the dependency, not this test kit.


## Regenerating goldens

Goldens are checked in. Regenerate with a Python that has `tokenizers` and
`transformers` (the repository venv does):

```bash
.venv/bin/python rust/tachyon-testkit/scripts/generate_goldens.py
```

`TACHYON_TOKENIZER=/path/to/tokenizer.json` overrides the Qwen tokenizer source.
The script reads `tokenizer.json`/`tokenizer_config.json` only; no weights.

The differential test skips the real-Qwen cases when the tokenizer JSON is not
present and always runs the hermetic fixture cases.
