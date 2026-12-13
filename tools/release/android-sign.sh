#!/usr/bin/env bash
# Signs the Android APKs in DIR with the release keystore: each
# NAME-unsigned.apk becomes NAME.apk and the unsigned file goes. APK
# signature schemes v2 and v3 (the app needs Android 7, so no v1; no v4
# .idsig). Fails unless the signer's certificate has the SHA-256 in CERT, the
# fingerprint committed when the keystore was made, and unless the native
# libraries stay aligned to 16 KB pages. Build tools: the newest in
# $ANDROID_HOME/build-tools.
#
# The keystore comes from the environment, never from the tree:
# ANDROID_KEYSTORE_B64 (the keystore file, base64), ANDROID_KEYSTORE_PASSWORD,
# ANDROID_KEY_ALIAS, ANDROID_KEY_PASSWORD.
#
# usage: tools/release/android-sign.sh CERT DIR
set -euo pipefail

cert=${1:?usage: android-sign.sh CERT DIR}
dir=${2:?usage: android-sign.sh CERT DIR}
: "${ANDROID_KEYSTORE_B64:?}" "${ANDROID_KEYSTORE_PASSWORD:?}" "${ANDROID_KEY_ALIAS:?}" "${ANDROID_KEY_PASSWORD:?}"
sdk=${ANDROID_HOME:-${ANDROID_SDK_ROOT:?ANDROID_HOME is not set}}
bt=$(find "$sdk/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)
want=$(sed 's/.*SHA256://' "$cert" | tr -d '[:space:]:' | tr '[:upper:]' '[:lower:]')
[ -n "$want" ] || { echo "android-sign: $cert is empty" >&2; exit 1; }

shopt -s nullglob
apks=("$dir"/*-unsigned.apk)
[ ${#apks[@]} -gt 0 ] || { echo "android-sign: no *-unsigned.apk in $dir" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(umask 077 && printf '%s' "$ANDROID_KEYSTORE_B64" | base64 -d > "$tmp/release.keystore")

for f in "${apks[@]}"; do
  signed=${f%-unsigned.apk}.apk
  "$bt/zipalign" -c -P 16 4 "$f" || { echo "android-sign: $f is not aligned" >&2; exit 1; }
  "$bt/apksigner" sign --ks "$tmp/release.keystore" --ks-key-alias "$ANDROID_KEY_ALIAS" \
    --ks-pass env:ANDROID_KEYSTORE_PASSWORD --key-pass env:ANDROID_KEY_PASSWORD \
    --v1-signing-enabled false --v2-signing-enabled true --v3-signing-enabled true \
    --v4-signing-enabled false --out "$signed" "$f"
  "$bt/zipalign" -c -P 16 4 "$signed" || { echo "android-sign: $signed lost its alignment" >&2; rm -f "$signed"; exit 1; }
  # Build-tools 37 labels the line "V3.0 Signer: certificate SHA-256 digest:".
  got=$("$bt/apksigner" verify --min-sdk-version 24 --print-certs "$signed" \
    | sed -n 's/.*certificate SHA-256 digest: *//p' | sed -n '1p' | tr -d '[:space:]:' \
    | tr '[:upper:]' '[:lower:]')
  if [ "$got" != "$want" ]; then
    echo "android-sign: $signed is signed by certificate $got, expected $want ($cert)" >&2
    rm -f "$signed"
    exit 1
  fi
  rm -f "$f"
  echo "$signed: signer certificate SHA-256 $got"
done
