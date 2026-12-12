#!/usr/bin/env bash
# Checks every FILE.sig in DIR against the release key with minisign. The
# .sig files are Tauri's format: base64 of a minisign signature; the key file
# is base64 of a minisign public key, as `cargo tauri signer generate` prints
# it. Fails if any file other than SHA256SUMS, latest.json and the .sig files
# has no signature.
#
# usage: tools/release/verify-sigs.sh KEY.pub DIR
set -euo pipefail

key=${1:?usage: verify-sigs.sh KEY.pub DIR}
dir=${2:?usage: verify-sigs.sh KEY.pub DIR}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base64 -d < "$key" > "$tmp/key.pub"

n=0
for f in "$dir"/*; do
  case "$f" in *.sig|*/SHA256SUMS|*/latest.json) continue ;; esac
  [ -s "$f.sig" ] || { echo "verify-sigs: $f has no signature" >&2; exit 1; }
  base64 -d < "$f.sig" > "$tmp/sig"
  minisign -Vq -p "$tmp/key.pub" -x "$tmp/sig" -m "$f" \
    || { echo "verify-sigs: $f does not match its signature" >&2; exit 1; }
  n=$((n + 1))
done
[ "$n" -gt 0 ] || { echo "verify-sigs: nothing to check in $dir" >&2; exit 1; }
echo "verify-sigs: $n files signed by the release key"
