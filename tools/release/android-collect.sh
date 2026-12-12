#!/usr/bin/env bash
# Copies the unsigned release APK of `cargo tauri android build --apk
# --target aarch64` to OUT/Tachyon-VERSION-android-arm64-unsigned.apk and
# checks it: package me.getjump.tachyon, versionName VERSION, native code for
# arm64-v8a only, and the Hexagon NPU libraries (embedded in the app's Rust
# library) exactly when FEATURES has npu.
# Warns above 30 MB, the most IzzyOnDroid takes without asking. Build tools:
# the newest in $ANDROID_HOME/build-tools.
#
# usage: tools/release/android-collect.sh --version X.Y.Z --features LIST \
#          --apk FILE --out DIR
set -euo pipefail

version='' features='' apk='' out=''
while [ $# -gt 0 ]; do
  case "$1" in
    --version) version=$2; shift 2 ;;
    --features) features=$2; shift 2 ;;
    --apk) apk=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    *) echo "android-collect: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$version" ] && [ -f "$apk" ] && [ -n "$out" ] \
  || { echo "android-collect: --version, --apk FILE and --out DIR are required" >&2; exit 2; }
sdk=${ANDROID_HOME:-${ANDROID_SDK_ROOT:?ANDROID_HOME is not set}}
bt=$(find "$sdk/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)

badging=$("$bt/aapt2" dump badging "$apk" | sed -n 1p)
package=$(sed -n "s/.* name='\([^']*\)'.*/\1/p" <<<"$badging")
name=$(sed -n "s/.* versionName='\([^']*\)'.*/\1/p" <<<"$badging")
code=$(sed -n "s/.* versionCode='\([^']*\)'.*/\1/p" <<<"$badging")
echo "$package $name ($code)"
[ "$package" = me.getjump.tachyon ] || { echo "android-collect: package is $package" >&2; exit 1; }
[ "$name" = "$version" ] || { echo "android-collect: versionName $name, expected $version" >&2; exit 1; }

entries=$(unzip -Z1 "$apk")
abis=$( (grep '^lib/' <<<"$entries" || true) | cut -d/ -f2 | sort -u | tr '\n' ' ')
[ "$abis" = "arm64-v8a " ] || { echo "android-collect: native code for: $abis" >&2; exit 1; }
grep '^lib/' <<<"$entries"
htp=$(unzip -p "$apk" lib/arm64-v8a/libtachyon_desktop_lib.so \
  | LC_ALL=C grep -a -o 'libggml-htp-v[0-9]*\.so' | sort -u | tr '\n' ' ' | sed 's/ $//' || true)
echo "NPU libraries: ${htp:-none}"
case ",$features," in
  *,npu,*) [ -n "$htp" ] || { echo "android-collect: built with npu but has no NPU libraries" >&2; exit 1; } ;;
  *) [ -z "$htp" ] || { echo "android-collect: built without npu but has $htp" >&2; exit 1; } ;;
esac

mkdir -p "$out"
dest="$out/Tachyon-$version-android-arm64-unsigned.apk"
cp "$apk" "$dest"
size=$(wc -c < "$dest" | tr -d ' ')
echo "$dest: $size bytes"
if [ "$size" -gt $((30 * 1024 * 1024)) ]; then
  echo "::warning::the APK is $size bytes, above the 30 MB IzzyOnDroid takes without asking"
fi
