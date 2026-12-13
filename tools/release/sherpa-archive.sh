#!/usr/bin/env bash
# Downloads the sherpa-onnx static library that the desktop app links for
# TRIPLE and checks it against the SHA-256 pinned in sherpa-onnx.sha256. The
# crate's build script downloads the same archive without any check, so a
# build that exports SHERPA_ONNX_ARCHIVE_DIR=DIR (what this prints) links only
# the pinned bytes.
#
# The version comes from rust/tachyon-desktop/Cargo.lock; bumping sherpa-onnx
# there fails here until the new archives' hashes are in sherpa-onnx.sha256.
#
# usage: tools/release/sherpa-archive.sh TRIPLE DIR
set -euo pipefail

target=${1:?usage: sherpa-archive.sh TRIPLE DIR}
dir=${2:?usage: sherpa-archive.sh TRIPLE DIR}
here=$(cd "$(dirname "$0")" && pwd)
lock=$here/../../rust/tachyon-desktop/Cargo.lock

version=$(awk '/^name = "sherpa-onnx-sys"$/ { getline; gsub(/[^0-9.]/, "", $0); print; exit }' "$lock")
[ -n "$version" ] || { echo "sherpa-archive: sherpa-onnx-sys is not in $lock" >&2; exit 1; }

case "$target" in
  aarch64-apple-darwin) variant=osx-arm64-static-lib ;;
  x86_64-unknown-linux-gnu) variant=linux-x64-static-lib ;;
  x86_64-pc-windows-msvc) variant=win-x64-static-MT-Release-lib ;;
  *) echo "sherpa-archive: no archive known for $target" >&2; exit 2 ;;
esac
name=sherpa-onnx-v$version-$variant.tar.bz2

want=$(awk -v n="$name" '$2 == n { print $1 }' "$here/sherpa-onnx.sha256")
[ -n "$want" ] || { echo "sherpa-archive: no pinned SHA-256 for $name in tools/release/sherpa-onnx.sha256" >&2; exit 1; }

mkdir -p "$dir"
curl --fail --silent --show-error --location --retry 3 --output "$dir/$name" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$version/$name"

# Hashed from stdin: given a path with a backslash (Windows), sha256sum
# escapes its output line and the hash gains a leading backslash.
if command -v sha256sum > /dev/null; then
  got=$(sha256sum < "$dir/$name" | cut -d' ' -f1)
else
  got=$(shasum -a 256 < "$dir/$name" | cut -d' ' -f1)
fi
if [ "$got" != "$want" ]; then
  rm -f "$dir/$name"
  echo "sherpa-archive: $name is $got, pinned $want" >&2
  exit 1
fi
echo "sherpa-archive: $name matches its pinned SHA-256" >&2
echo "$dir"
