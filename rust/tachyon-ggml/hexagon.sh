#!/usr/bin/env bash
# Builds what the `hexagon` feature needs from the Hexagon SDK, inside the
# public Snapdragon toolchain image: the NPU libraries that run on the
# Hexagon DSP, the generated FastRPC stub for the ARM side, and the SDK
# headers that side includes. Needs Docker; run fetch.sh first.
set -euo pipefail

IMAGE="${TACHYON_HEXAGON_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"
ARCHS="${TACHYON_HTP_ARCHS:-v73 v75 v79 v81}"

here="$(cd "$(dirname "$0")" && pwd)"
vendor="${TACHYON_GGML_VENDOR:-$here/vendor}"
llama="$vendor/llama.cpp"
out="$vendor/hexagon"
if [ ! -f "$llama/ggml/src/ggml-hexagon/htp/htp_iface.idl" ]; then
  echo "llama.cpp sources are missing at $llama: run fetch.sh first" >&2
  exit 1
fi
rm -rf "$out"
mkdir -p "$out"

docker run --rm --platform linux/amd64 -u "$(id -u):$(id -g)" \
  -e ARCHS="$ARCHS" \
  -v "$llama:/src:ro" -v "$out:/out" \
  "$IMAGE" bash -euo pipefail -c '
htp=/src/ggml/src/ggml-hexagon/htp
mkdir -p /out/lib /out/gen /out/sdk
for v in $ARCHS; do
  b=/tmp/htp-$v
  cmake -G Ninja -S "$htp" -B "$b" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$htp/cmake-toolchain.cmake" \
    -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
    -DDSP_VERSION="$v" -DPREBUILT_LIB_DIR="toolv21_$v" \
    -DCMAKE_INSTALL_PREFIX=/tmp/inst -DCMAKE_INSTALL_LIBDIR=/out/lib \
    -DPython3_EXECUTABLE="$(command -v python3)" > "$b.log" 2>&1 || { cat "$b.log"; exit 1; }
  cmake --build "$b" -j "$(nproc)" >> "$b.log" 2>&1 || { tail -n 60 "$b.log"; exit 1; }
  cmake --install "$b" >> "$b.log" 2>&1
  echo "built libggml-htp-$v.so"
done
b=/tmp/htp-${ARCHS##* }
cp "$b/htp_iface.h" "$b/htp_iface_stub.c" /out/gen/
cc="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++ --target=aarch64-linux-android34"
inc="-I/src/ggml/include -I/src/ggml/src -I/src/ggml/src/ggml-hexagon -I$htp -I/out/gen -I$HEXAGON_SDK_ROOT/incs -I$HEXAGON_SDK_ROOT/incs/stddef -I$HEXAGON_SDK_ROOT/utils/examples"
deps=$(for f in /src/ggml/src/ggml-hexagon/ggml-hexagon.cpp /src/ggml/src/ggml-hexagon/htp-drv.cpp; do
  $cc -std=c++17 $inc -M "$f"; done
  ${cc%++} -x c $inc -M /out/gen/htp_iface_stub.c)
for f in $(echo "$deps" | tr " \\\\" "\n\n" | grep "^$HEXAGON_SDK_ROOT/" | sort -u); do
  rel=${f#$HEXAGON_SDK_ROOT/}
  mkdir -p "/out/sdk/$(dirname "$rel")"
  cp "$f" "/out/sdk/$rel"
done
cp "$HEXAGON_SDK_ROOT/hexagon_sdk.json" /out/sdk/ 2>/dev/null || true
ls /out/lib
'
git -C "$llama" rev-parse HEAD > "$out/llama-commit"
echo "$out: $(ls "$out/lib" | tr '\n' ' ')"
