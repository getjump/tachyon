#!/usr/bin/env bash
set -euo pipefail

LLAMA_CPP_COMMIT=1579b02545274244eb159d204218d8dfab37baf0
OPENCL_HEADERS_COMMIT=669be0b6da0d23988025586045d9514d5a893bcd
KLEIDIAI_TAG=v1.32.0
KLEIDIAI_MD5=05f1953428ffe8e8c7f585dc6d508887

here="$(cd "$(dirname "$0")" && pwd)"
vendor="${TACHYON_GGML_VENDOR:-$here/vendor}"
mkdir -p "$vendor"

checkout() {
  local url="$1" dir="$2" commit="$3"
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$commit" ]; then
    echo "$dir: $commit"
    return
  fi
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$url" "$commit"
  git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
  echo "$dir: $commit"
}

checkout https://github.com/ggml-org/llama.cpp.git "$vendor/llama.cpp" "$LLAMA_CPP_COMMIT"
checkout https://github.com/KhronosGroup/OpenCL-Headers.git "$vendor/OpenCL-Headers" "$OPENCL_HEADERS_COMMIT"

if [ ! -f "$vendor/kleidiai/CMakeLists.txt" ]; then
  archive="$vendor/kleidiai-$KLEIDIAI_TAG-src.tar.gz"
  curl -fsSL -o "$archive" "https://github.com/ARM-software/kleidiai/releases/download/$KLEIDIAI_TAG/kleidiai-$KLEIDIAI_TAG-src.tar.gz"
  sum="$(md5 -q "$archive" 2>/dev/null || md5sum "$archive" | cut -d' ' -f1)"
  if [ "$sum" != "$KLEIDIAI_MD5" ]; then
    echo "kleidiai archive checksum mismatch: $sum" >&2
    exit 1
  fi
  rm -rf "$vendor/kleidiai"
  mkdir -p "$vendor/kleidiai"
  tar -xzf "$archive" -C "$vendor/kleidiai" --strip-components 1
  rm -f "$archive"
fi
echo "$vendor/kleidiai: $KLEIDIAI_TAG"
