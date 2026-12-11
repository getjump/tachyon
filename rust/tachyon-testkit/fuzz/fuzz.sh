#!/usr/bin/env bash
# Run every fuzz target against the checked-in corpus.
#
# Requires: nightly Rust toolchain and `cargo install cargo-fuzz`.
# Each target runs for $FUZZ_SECONDS (default 60) and never loads a model.
set -euo pipefail

cd "$(dirname "$0")"

seconds="${FUZZ_SECONDS:-60}"
targets=("loader_header" "tokenizer" "config")

# The fuzz binaries link tachyon-model -> tachyon-mlx, so make libmlx.dylib
# resolvable at load time. Mirrors tachyon-mlx/build.rs discovery.
mlx_root="${MLX_ROOT:-}"
if [[ -z "$mlx_root" ]]; then
  shopt -s nullglob
  for candidate in ../../../.venv/lib/python3.*/site-packages/mlx; do
    if [[ -f "$candidate/lib/libmlx.dylib" ]]; then
      mlx_root="$candidate"
      break
    fi
  done
fi
if [[ -n "$mlx_root" && -d "$mlx_root/lib" ]]; then
  export DYLD_LIBRARY_PATH="$mlx_root/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

if ! command -v cargo-fuzz >/dev/null 2>&1; then
  echo "cargo-fuzz not installed; run: cargo install cargo-fuzz" >&2
  exit 1
fi

failed=0
for target in "${targets[@]}"; do
  echo "== fuzzing $target for ${seconds}s"
  if ! cargo fuzz run "$target" -- -max_total_time="${seconds}" -print_final_stats=1; then
    failed=1
  fi
done

if [[ "$failed" -ne 0 ]]; then
  echo "at least one target found a crash; see fuzz/artifacts/" >&2
  exit 1
fi
