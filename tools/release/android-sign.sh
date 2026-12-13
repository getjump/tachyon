#!/usr/bin/env bash
# Signs the Android APKs in DIR with the release keystore: each
# NAME-unsigned.apk becomes NAME.apk and the unsigned file goes. APK
# signature schemes v2 and v3 (the app needs Android 7, so no v1; no v4
# .idsig). Fails unless the signer's certificate has the SHA-256 in CERT, the
# fingerprint committed when the keystore was made, and unless the native
# libraries stay aligned to 16 KB pages. Build tools:
# $ANDROID_HOME/build-tools/$ANDROID_BUILD_TOOLS_VERSION when it is set (the
# release workflow installs and exports 36.0.0), otherwise the newest in
# $ANDROID_HOME/build-tools.
#
# The keystore comes from the environment, never from the tree:
# ANDROID_KEYSTORE_B64 (the keystore file, base64), ANDROID_KEYSTORE_PASSWORD,
# ANDROID_KEY_ALIAS, ANDROID_KEY_PASSWORD.
#
# usage: tools/release/android-sign.sh CERT DIR
#        tools/release/android-sign.sh --self-test
#
# --self-test needs no release secret: it makes a throwaway PKCS12 key and a
# tiny aligned zip, then signs it through this same code path. Nothing runs
# apksigner before a tag is pushed otherwise, so this is what CI runs against
# the runner's build-tools: it fails when the verify output stops carrying the
# digest in a form read below, when zipalign rejects the archive, or when a
# certificate other than the expected one passes.
set -euo pipefail

work=''
cleanup() { [ -n "$work" ] && rm -rf "$work"; }
trap cleanup EXIT

usage() { echo "usage: android-sign.sh CERT DIR | android-sign.sh --self-test" >&2; exit 2; }

build_tools() {
  local sdk=${ANDROID_HOME:-${ANDROID_SDK_ROOT:?ANDROID_HOME is not set}} bt
  if [ -n "${ANDROID_BUILD_TOOLS_VERSION:-}" ]; then
    bt=$sdk/build-tools/$ANDROID_BUILD_TOOLS_VERSION
    [ -d "$bt" ] \
      || { echo "android-sign: build-tools $ANDROID_BUILD_TOOLS_VERSION is not installed in $sdk/build-tools" >&2; return 1; }
  else
    bt=$(find "$sdk/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)
    [ -n "$bt" ] || { echo "android-sign: no build-tools in $sdk/build-tools" >&2; return 1; }
  fi
  echo "$bt"
}

sign_release() {
  local cert=$1 dir=$2 bt want f signed got
  : "${ANDROID_KEYSTORE_B64:?}" "${ANDROID_KEYSTORE_PASSWORD:?}" "${ANDROID_KEY_ALIAS:?}" "${ANDROID_KEY_PASSWORD:?}"
  bt=$(build_tools) || exit 1
  want=$(sed 's/.*SHA256://' "$cert" | tr -d '[:space:]:' | tr '[:upper:]' '[:lower:]')
  [ -n "$want" ] || { echo "android-sign: $cert is empty" >&2; exit 1; }

  shopt -s nullglob
  local -a apks=("$dir"/*-unsigned.apk)
  [ ${#apks[@]} -gt 0 ] || { echo "android-sign: no *-unsigned.apk in $dir" >&2; exit 1; }

  work=$(mktemp -d)
  # Set here too: a trap from the caller is reset in a subshell, and the
  # self-test calls this function in one.
  trap cleanup EXIT
  (umask 077 && printf '%s' "$ANDROID_KEYSTORE_B64" | base64 -d > "$work/release.keystore")

  for f in "${apks[@]}"; do
    signed=${f%-unsigned.apk}.apk
    "$bt/zipalign" -c -P 16 4 "$f" || { echo "android-sign: $f is not aligned" >&2; exit 1; }
    # min-sdk is stated because apksigner otherwise parses the APK's binary
    # manifest (the self-test's zip has none); verify below demands 24 and
    # every scheme is explicit, so the value only feeds that check.
    "$bt/apksigner" sign --min-sdk-version 24 \
      --ks "$work/release.keystore" --ks-key-alias "$ANDROID_KEY_ALIAS" \
      --ks-pass env:ANDROID_KEYSTORE_PASSWORD --key-pass env:ANDROID_KEY_PASSWORD \
      --v1-signing-enabled false --v2-signing-enabled true --v3-signing-enabled true \
      --v4-signing-enabled false --out "$signed" "$f"
    "$bt/zipalign" -c -P 16 4 "$signed" || { echo "android-sign: $signed lost its alignment" >&2; rm -f "$signed"; exit 1; }
    # Build-tools 37 labels the line "V3.0 Signer: certificate SHA-256 digest:",
    # 36 "Signer #1 certificate SHA-256 digest:"; the sed reads both.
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
}

self_test() {
  local bt fp zero crypt_b64 tool
  local -a missing=()
  for tool in keytool openssl zip; do
    command -v "$tool" > /dev/null || missing+=("$tool")
  done
  [ ${#missing[@]} -eq 0 ] || { echo "android-sign: --self-test needs ${missing[*]}" >&2; exit 2; }
  bt=$(build_tools) || exit 1
  work=$(mktemp -d)

  keytool -genkeypair -keystore "$work/selftest.keystore" -storetype PKCS12 \
    -storepass changeit -keypass changeit -alias dryrun -keyalg RSA -keysize 2048 \
    -validity 1 -dname CN=dryrun -noprompt > /dev/null
  keytool -exportcert -keystore "$work/selftest.keystore" -storepass changeit \
    -alias dryrun -file "$work/selftest.der" > /dev/null
  # CERT's shape is "SHA256: AA:BB:...". openssl prints
  # "<label> Fingerprint=AA:BB:..." and the label's case moved between 1.1
  # and 3.x, hence the cut at the last '='.
  fp=$(openssl x509 -inform der -in "$work/selftest.der" -noout -fingerprint -sha256 | sed 's/^[^=]*=//')
  printf 'SHA256: %s\n' "$fp" > "$work/cert.sha256"
  zero=$(printf '0%.0s' {1..64})
  printf 'SHA256: %s\n' "$zero" > "$work/wrong.sha256"

  # The manifest is a placeholder: sign states the min sdk, so nothing parses
  # it. zipalign turns the zip into the aligned input a release APK must be.
  mkdir "$work/raw" "$work/apk"
  printf 'self-test\n' > "$work/raw/AndroidManifest.xml"
  (cd "$work/raw" && zip -q -X -0 ../selftest.zip AndroidManifest.xml)
  "$bt/zipalign" -f -P 16 4 "$work/selftest.zip" "$work/apk/selftest-unsigned.apk"

  crypt_b64=$(base64 < "$work/selftest.keystore" | tr -d '\n')
  (
    ANDROID_KEYSTORE_B64=$crypt_b64 ANDROID_KEYSTORE_PASSWORD=changeit \
    ANDROID_KEY_ALIAS=dryrun ANDROID_KEY_PASSWORD=changeit \
      sign_release "$work/cert.sha256" "$work/apk"
  ) || { echo "android-sign: --self-test: signing failed" >&2; exit 1; }

  # A fresh unsigned APK: the successful run renamed and removed its input.
  "$bt/zipalign" -f -P 16 4 "$work/selftest.zip" "$work/apk/selftest-unsigned.apk"
  # Expected to fail, and the only proof that the digest compared is the one
  # apksigner printed rather than an empty match.
  if (
    ANDROID_KEYSTORE_B64=$crypt_b64 ANDROID_KEYSTORE_PASSWORD=changeit \
    ANDROID_KEY_ALIAS=dryrun ANDROID_KEY_PASSWORD=changeit \
      sign_release "$work/wrong.sha256" "$work/apk"
  ) 2> /dev/null; then
    echo "android-sign: --self-test: a certificate that does not match the fingerprint was accepted" >&2
    exit 1
  fi

  echo "android-sign: --self-test passed on $(basename "$bt"): signed, verified, wrong certificate rejected"
}

case "${1:-}" in
  --self-test) self_test ;;
  -*) usage ;;
  *) [ $# -eq 2 ] || usage; sign_release "$1" "$2" ;;
esac
