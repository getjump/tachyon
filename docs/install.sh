#!/bin/sh
# Installs the tachyon engine (tachyon-cli, tachyon-worker) from a GitHub
# release, and on macOS optionally the desktop app.
#
#   curl -fsSL https://tachyon.getjump.me/install.sh | sh
#   curl -fsSL https://tachyon.getjump.me/install.sh | sh -s -- --desktop
#
# Environment: TACHYON_VERSION (default: the latest release),
# TACHYON_PREFIX (default: ~/.local/share/tachyon), TACHYON_BIN_DIR
# (default: ~/.local/bin), TACHYON_DOWNLOAD_BASE (a mirror of the release
# downloads; needs TACHYON_VERSION). Files are checked against the release's
# SHA256SUMS. Downloads made this way carry no quarantine flag, so macOS runs
# the binaries and the app without a Gatekeeper prompt.
set -eu

repo=getjump/tachyon
prefix=${TACHYON_PREFIX:-$HOME/.local/share/tachyon}
bin_dir=${TACHYON_BIN_DIR:-$HOME/.local/bin}
base=${TACHYON_DOWNLOAD_BASE:-https://github.com/$repo/releases/download}
version=${TACHYON_VERSION:-}
desktop=0

for arg in "$@"; do
  case "$arg" in
    --desktop) desktop=1 ;;
    -h|--help) sed -n '2,15p' "$0" 2>/dev/null || true; exit 0 ;;
    *) echo "install: unknown option $arg" >&2; exit 2 ;;
  esac
done

say() { printf '%s\n' "$*"; }
die() { printf 'install: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target=aarch64-apple-darwin ;;
  Darwin-x86_64) target=x86_64-apple-darwin ;;
  Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
  Linux-aarch64|Linux-arm64) target=aarch64-unknown-linux-gnu ;;
  *) die "no prebuilt engine for $(uname -s) $(uname -m); see https://github.com/$repo/releases" ;;
esac
[ "$desktop" = 0 ] || [ "$(uname -s)" = Darwin ] \
  || die "--desktop is for macOS; on Linux use the .deb, .rpm or .AppImage from the release page"

command -v curl >/dev/null || die "curl is required"
if command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null; then sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
else die "sha256sum or shasum is required"; fi

if [ -z "$version" ]; then
  [ -z "${TACHYON_DOWNLOAD_BASE:-}" ] || die "TACHYON_DOWNLOAD_BASE needs TACHYON_VERSION"
  url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest") \
    || die "cannot reach GitHub"
  version=${url##*/v}
  case "$version" in [0-9]*) ;; *) die "no published release found" ;; esac
fi
version=${version#v}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

fetch() {
  curl -fSL --progress-bar -o "$tmp/$1" "$base/v$version/$1" || die "download of $1 failed"
  want=$(awk -v f="$1" '$2 == f || $2 == "*" f {print $1}' "$tmp/SHA256SUMS")
  [ -n "$want" ] || die "$1 is not listed in SHA256SUMS"
  [ "$(sha "$tmp/$1")" = "$want" ] || die "$1 does not match SHA256SUMS"
}

say "tachyon $version for $target"
curl -fsSL -o "$tmp/SHA256SUMS" "$base/v$version/SHA256SUMS" || die "no SHA256SUMS for v$version"

name="tachyon-$version-$target"
fetch "$name.tar.gz"
mkdir -p "$prefix" "$bin_dir"
tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
rm -rf "${prefix:?}/$version"
mv "$tmp/$name" "$prefix/$version"
ln -sfn "$version" "$prefix/current"
for b in tachyon-cli tachyon-worker; do
  [ -x "$prefix/current/bin/$b" ] && ln -sfn "$prefix/current/bin/$b" "$bin_dir/$b"
done
for old in "$prefix"/*; do
  case "${old##*/}" in "$version"|current) ;; [0-9]*) rm -rf "$old" ;; esac
done
say "engine: $bin_dir/tachyon-cli -> $prefix/$version"

if [ "$desktop" = 1 ]; then
  app="Tachyon-$version-$target.app.tar.gz"
  fetch "$app"
  apps=/Applications
  [ -w "$apps" ] || { apps=$HOME/Applications; mkdir -p "$apps"; }
  tar -xzf "$tmp/$app" -C "$tmp"
  rm -rf "$apps/Tachyon.app"
  mv "$tmp/Tachyon.app" "$apps/Tachyon.app"
  say "desktop app: $apps/Tachyon.app"
fi

case ":$PATH:" in
  *":$bin_dir:"*) ;;
  *) say "add $bin_dir to PATH, e.g.: echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.profile" ;;
esac
"$bin_dir/tachyon-cli" --version 2>/dev/null || true
