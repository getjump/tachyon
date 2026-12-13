#!/usr/bin/env bash
# Builds rust/tachyon-desktop's Tachyon.app with the certificate the released
# app is signed with, so macOS keeps the app's Microphone, Accessibility,
# Screen Recording and Keychain grants from one build to the next. An ad-hoc
# build is identified by the hash of that very build: after a rebuild macOS no
# longer matches the grant it holds and the microphone hands the app silence
# without asking again.
#
# The certificate and its password are in the login Keychain, as the generic
# passwords tachyon-macos-signing-p12 (base64 PKCS12) and
# tachyon-macos-signing-password. The certificate is imported into a keychain
# of its own and must be the one whose SHA-256 is in
# tools/release/macos-cert.sha256; anything else is refused.
#
# codesign signs only with a certificate trusted for code signing, and trust is
# a system-wide change, so the first run prints the one command that makes it
# and stops before building. Run the command, then this script again.
#
# usage: tools/dev/build-macos-app.sh [--adhoc]
set -euo pipefail

usage='usage: tools/dev/build-macos-app.sh [--adhoc]'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
keychain=${TACHYON_SIGNING_KEYCHAIN:-$HOME/Library/Keychains/tachyon-release.keychain-db}
pem=${TACHYON_SIGNING_PEM:-$HOME/Library/Keychains/tachyon-release.pem}
p12_service=tachyon-macos-signing-p12
password_service=tachyon-macos-signing-password
keychain_password_service=tachyon-release-keychain-password
cert_file=$root/tools/release/macos-cert.sha256
config=$root/rust/tachyon-desktop/tauri.conf.json
app=$root/rust/tachyon-desktop/target/release/bundle/macos/Tachyon.app
# The released app to compare the designated requirement with; not required.
released_app=${TACHYON_RELEASED_APP:-/Applications/Tachyon.app}

adhoc=false
case "${1:-}" in
  --adhoc) adhoc=true; shift ;;
  -h | --help)
    echo "$usage"
    exit 0
    ;;
  '') ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac
if [ $# -ne 0 ]; then
  echo "$usage" >&2
  exit 2
fi

die() {
  echo "build-macos-app: $*" >&2
  exit 1
}

[ "$(uname -s)" = Darwin ] || die "this builds a macOS bundle; run it on macOS"
command -v cargo > /dev/null || die "cargo is not on PATH"
command -v jq > /dev/null || die "jq is not on PATH (tools/release/check-macos-bundle.sh reads the config with it)"
command -v openssl > /dev/null || die "openssl is not on PATH"
[ -f "$cert_file" ] || die "$cert_file is missing"
want=$(sed -n 's/^SHA256: *//p' "$cert_file")
[ -n "$want" ] || die "$cert_file holds no 'SHA256:' line"
[ -f "$config" ] || die "$config is missing"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# The one-line designated requirement codesign records for an app, or nothing.
requirement() {
  codesign -d -r- "$1" 2>&1 | sed -n 's/^#* *designated => //p'
}

# Prints the local app's requirement next to the released one's.
compare_requirements() {
  local local_req released_req reason
  reason="the released app is not signed with the pinned certificate"
  [ "$1" = adhoc ] && reason="this build is ad-hoc, so its requirement is the hash of this build"
  local_req=$(requirement "$app")
  echo "build-macos-app: local    designated => $local_req"
  if [ ! -d "$released_app" ]; then
    echo "build-macos-app: no released app at $released_app; set TACHYON_RELEASED_APP to compare with one"
    return 0
  fi
  released_req=$(requirement "$released_app")
  echo "build-macos-app: released designated => $released_req ($released_app)"
  if [ "$local_req" = "$released_req" ]; then
    echo "build-macos-app: the two designated requirements match, so macOS keeps the app's grants across the two builds"
  else
    echo "build-macos-app: the two designated requirements differ, so macOS treats the two builds as two apps; $reason"
  fi
}

if $adhoc; then
  echo "build-macos-app: ad-hoc build: macOS drops the app's grants at every rebuild"
  (
    cd "$root/rust/tachyon-desktop"
    env -u APPLE_SIGNING_IDENTITY cargo tauri build --bundles app
  )
  [ -d "$app" ] || die "the build produced no $app"
  bash "$root/tools/release/check-macos-bundle.sh" "$app" "$config"
  compare_requirements adhoc
  exit 0
fi

# True when the keychain holds a certificate whose SHA-256 is the pinned one;
# leaves that certificate in $tmp/pinned.pem for the trust step.
cert_matches_pinned() {
  local f got
  rm -f "$tmp"/cert*.pem "$tmp/pinned.pem"
  security find-certificate -a -p "$keychain" > "$tmp/certs.pem" 2> /dev/null || return 1
  awk -v d="$tmp" '/-----BEGIN CERTIFICATE-----/ { n++ } n { print > (d "/cert" n ".pem") }' "$tmp/certs.pem"
  for f in "$tmp"/cert*.pem; do
    [ -e "$f" ] || continue
    got=$(openssl x509 -in "$f" -noout -fingerprint -sha256 2> /dev/null | sed 's/^.*=//') || continue
    if [ "$got" = "$want" ]; then
      cp "$f" "$tmp/pinned.pem"
      return 0
    fi
  done
  return 1
}

# Names of the keychain's identities that codesign accepts; empty when the
# certificate is imported but not trusted for code signing.
trusted_identities() {
  security find-identity -v -p codesigning "$keychain" 2> /dev/null \
    | sed -n 's/^ *[0-9]*) [0-9A-F]* "\(.*\)"$/\1/p'
}

keychain_password() {
  security find-generic-password -s "$keychain_password_service" -w 2> /dev/null
}

add_to_search_list() {
  local k listed=()
  while IFS= read -r k; do
    k=${k#"${k%%[![:space:]]*}"}
    k=${k#\"}
    k=${k%\"}
    [ -n "$k" ] && [ -e "$k" ] || continue
    [ "$k" = "$keychain" ] && continue
    listed+=("$k")
  done < <(security list-keychains -d user)
  # Appended, not prepended: the first keychain is where new items go, and the
  # login keychain stays the machine's default.
  if [ ${#listed[@]} -eq 0 ]; then
    security list-keychains -d user -s "$keychain"
  else
    security list-keychains -d user -s "${listed[@]}" "$keychain"
  fi
}

import_certificate() {
  local certpw pw
  certpw=$(security find-generic-password -s "$password_service" -w) \
    || die "no Keychain item $password_service holds the certificate's password"
  [ -n "$certpw" ] || die "the Keychain item $password_service is empty"
  security find-generic-password -s "$p12_service" -w | base64 -D > "$tmp/signing.p12" \
    || die "no Keychain item $p12_service holds the certificate (base64 PKCS12)"
  [ -s "$tmp/signing.p12" ] || die "the Keychain item $p12_service is empty"

  pw=$(openssl rand -hex 24)
  security create-keychain -p "$pw" "$keychain"
  security set-keychain-settings -lut 21600 "$keychain"
  security unlock-keychain -p "$pw" "$keychain"
  if ! security import "$tmp/signing.p12" -k "$keychain" -P "$certpw" \
    -T /usr/bin/codesign -T /usr/bin/security; then
    security delete-keychain "$keychain" 2> /dev/null || true
    die "cannot import $p12_service: is $password_service its password?"
  fi
  rm -f "$tmp/signing.p12"
  security set-key-partition-list -S apple-tool:,apple: -s -k "$pw" "$keychain" > /dev/null
  # The keychain password only locks this imported certificate; the certificate
  # password itself stays in its own Keychain item.
  security add-generic-password -U -a tachyon -s "$keychain_password_service" -w "$pw" > /dev/null
  add_to_search_list
}

pinned=false
if [ -e "$keychain" ]; then
  if pw=$(keychain_password) && [ -n "$pw" ] \
    && security unlock-keychain -p "$pw" "$keychain" 2> /dev/null \
    && cert_matches_pinned; then
    pinned=true
  else
    echo "build-macos-app: $keychain holds no usable pinned certificate; recreating it"
    security delete-keychain "$keychain" 2> /dev/null || true
  fi
fi

if ! $pinned; then
  import_certificate
  if ! cert_matches_pinned; then
    security delete-keychain "$keychain" 2> /dev/null || true
    die "the certificate in $p12_service does not match $cert_file; refusing to sign with it"
  fi
fi
# codesign looks the identity up in the user search list, not in the keychain
# named on this script's command line, so make sure it is there.
add_to_search_list

identity=$(trusted_identities)
identity=${identity%%$'\n'*}
if [ -z "$identity" ]; then
  mkdir -p -- "$(dirname -- "$pem")"
  cp "$tmp/pinned.pem" "$pem"
  cat >&2 << EOF
build-macos-app: the pinned certificate is in $keychain but not trusted for code signing, so codesign will not use it.
build-macos-app: trust it once (this changes the whole system's trust settings), then run this script again:
  sudo security add-trusted-cert -d -r trustRoot -p codeSign -k /Library/Keychains/System.keychain "$pem"
EOF
  exit 1
fi

echo "build-macos-app: signing with \"$identity\""
(
  cd "$root/rust/tachyon-desktop"
  APPLE_SIGNING_IDENTITY="$identity" cargo tauri build --bundles app
)
[ -d "$app" ] || die "the build produced no $app"

bash "$root/tools/release/check-macos-bundle.sh" --stable "$app" "$config"

# --stable only says the signature is not ad-hoc; make sure it is the pinned
# certificate that made it.
codesign -d --extract-certificates="$tmp/app-cert" "$app" > /dev/null 2>&1 \
  || die "cannot read the signing certificate of $app"
got=$(openssl x509 -inform DER -in "$tmp/app-cert0" -noout -fingerprint -sha256 | sed 's/^.*=//')
[ "$got" = "$want" ] || die "the app is signed by the certificate with SHA-256 $got, not the pinned one"
echo "build-macos-app: the app is signed by the pinned certificate (SHA-256 $want)"

compare_requirements pinned
