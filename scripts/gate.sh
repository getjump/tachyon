#!/usr/bin/env bash
# tachyon gate: rustfmt, portable clippy (-D warnings), portable/core tests.
# Full MLX/workspace jobs stay in CI; this is the fast PR bar for executors.
set -euo pipefail
cd "$(dirname "$0")/../rust"
echo "gate: cargo fmt (workspace)"
cargo fmt --all --check
if [ -f tachyon-desktop/Cargo.toml ]; then
  echo "gate: cargo fmt (desktop)"
  (cd tachyon-desktop && cargo fmt --all --check)
fi
echo "gate: cargo clippy portable"
cargo clippy --locked -p tachyon-cli -p tachyon-portable -p tachyon-core \
  --no-default-features --features portable --all-targets -- -D warnings
echo "gate: cargo test portable/core"
cargo test --locked -p tachyon-portable -p tachyon-core
echo "gate: ok"
