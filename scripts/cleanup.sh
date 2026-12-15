#!/usr/bin/env bash
# tachyon sweep hook: only prune stale git worktree metadata.
# Never remove cargo target/ or caches from here.
set -euo pipefail
cd "$(dirname "$0")/.."
git worktree prune
echo "cleanup: pruned worktrees (caches left intact)"
