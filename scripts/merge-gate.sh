#!/usr/bin/env bash
# agent-fleet [merge] gate. Runs in the base branch tree with the PR head sha as $1.
# Tests the result of merging the head into the base in a throwaway worktree, so the
# base checkout is left exactly where it was found.
set -euo pipefail
SHA="${1:?usage: merge-gate.sh <head-sha>}"
BASE_TREE="$PWD"

if ! git -C "$BASE_TREE" cat-file -e "${SHA}^{commit}" 2>/dev/null; then
  git -C "$BASE_TREE" fetch --no-tags origin "$SHA"
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/merge-gate.XXXXXX")"
TREE="$TMP/tree"
cleanup() {
  cd "$BASE_TREE" 2>/dev/null || true
  git -C "$BASE_TREE" worktree remove --force "$TREE" >/dev/null 2>&1 || true
  rm -rf "$TMP"
}
trap cleanup EXIT

git -C "$BASE_TREE" worktree add --detach "$TREE" HEAD >/dev/null
if ! git -C "$TREE" -c user.name="agent-fleet gate" -c user.email="gate@localhost" \
    merge --no-ff --no-edit "$SHA" >/dev/null; then
  echo "merge-gate: merge conflict between base and $SHA" >&2
  exit 1
fi

cd "$TREE"
if [ -f scripts/worktree-ready.sh ]; then
  bash scripts/worktree-ready.sh "$TREE"
fi
if [ ! -f scripts/gate.sh ]; then
  echo "merge-gate: scripts/gate.sh missing at $SHA" >&2
  exit 1
fi
bash scripts/gate.sh
