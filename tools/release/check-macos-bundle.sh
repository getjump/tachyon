#!/usr/bin/env bash
# Checks a built Tachyon.app against what the app needs from macOS: a valid
# signature, the microphone entitlement and usage text (without them macOS
# gives the app silence and shows no prompt), and a minimum system version
# equal to the one in the Tauri config.
#
# With --stable the signature must also be made by a certificate: an ad-hoc
# signature identifies the app by its code hash, so every update loses the
# microphone, Accessibility and Keychain grants of the build before.
# --cert FILE implies --stable and also requires the signing certificate's
# SHA-256 to be the one in FILE (a line `SHA256: AA:BB:...`, as in
# tools/release/macos-cert.sha256).
#
# usage: tools/release/check-macos-bundle.sh [--stable | --cert FILE] Tachyon.app tauri.conf.json
set -euo pipefail

usage='usage: check-macos-bundle.sh [--stable | --cert FILE] Tachyon.app tauri.conf.json'
stable=false
cert=''
case "${1:-}" in
  --stable) stable=true; shift ;;
  --cert) stable=true; cert=${2:?$usage}; shift 2 ;;
esac
app=${1:?$usage}
config=${2:?$usage}
plist=$app/Contents/Info.plist
fail() { echo "check-macos-bundle: $*" >&2; exit 1; }

codesign --verify --deep --strict --verbose=2 "$app" || fail "the signature of $app is not valid"

# The XML dump has no whitespace worth keeping between the key and its value.
entitlements=$(codesign -d --entitlements :- "$app" 2> /dev/null | tr -d '[:space:]')
case "$entitlements" in
  *'<key>com.apple.security.device.audio-input</key><true/>'*) ;;
  *) fail "the microphone entitlement com.apple.security.device.audio-input is not set" ;;
esac

[ -n "$(plutil -extract NSMicrophoneUsageDescription raw -o - "$plist")" ] \
  || fail "NSMicrophoneUsageDescription is empty"

want=$(jq -er '.bundle.macOS.minimumSystemVersion' "$config")
got=$(plutil -extract LSMinimumSystemVersion raw -o - "$plist")
[ "$got" = "$want" ] || fail "LSMinimumSystemVersion is $got, the config says $want"

if $stable; then
  requirement=$(codesign -d -r- "$app" 2>&1)
  case "$requirement" in
    *cdhash*) fail "the signature is ad-hoc (designated requirement is a code hash): $requirement" ;;
  esac
fi
suffix=''
$stable && suffix=', certificate signature'
if [ -n "$cert" ]; then
  fp_want=$(sed -n 's/^SHA256: *//p' "$cert")
  [ -n "$fp_want" ] || fail "$cert holds no 'SHA256:' line"
  dir=$(mktemp -d)
  trap 'rm -rf "$dir"' EXIT
  # codesign writes the chain as cert0 (the leaf), cert1, ...
  codesign -d --extract-certificates="$dir/cert" "$app" 2> /dev/null
  fp_got=$(openssl x509 -inform DER -in "$dir/cert0" -noout -fingerprint -sha256 | sed 's/^.*=//')
  [ "$fp_got" = "$fp_want" ] || fail "signed by the certificate with SHA-256 $fp_got, not the one in $cert"
  suffix=', certificate matches'
fi
echo "check-macos-bundle: $app ok (minimum macOS $got$suffix)"
