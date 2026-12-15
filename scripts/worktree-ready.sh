#!/usr/bin/env bash
# Prepare a fresh tachyon worktree: fetch locked crates; MLX stays opt-in.
set -euo pipefail
W="${1:-$PWD}"
cd "$W/rust"
cargo fetch --locked
echo "ready: tachyon worktree ready in $W"
