#!/bin/sh
# Installs tachyon from a GitHub release: the engine (tachyon-cli and
# tachyon-worker), the desktop app, or both.
#
#   curl -fsSL https://tachyon.getjump.me/install.sh | sh                  # engine
#   curl -fsSL https://tachyon.getjump.me/install.sh | sh -s -- --desktop  # app
#   curl -fsSL https://tachyon.getjump.me/install.sh | sh -s -- --cli --desktop
#
# The desktop app needs no separate engine: on first start it offers to
# download the engine of its own version, or uses a tachyon-cli on PATH.
#
# Environment: TACHYON_VERSION (default: the latest release),
# TACHYON_PREFIX (default: ~/.local/share/tachyon), TACHYON_BIN_DIR
# (default: ~/.local/bin), TACHYON_APP_DIR (macOS app; default: /Applications,
# or ~/Applications when that is not writable), TACHYON_DOWNLOAD_BASE (a
# mirror of the release downloads; needs TACHYON_VERSION). Files are checked against the release's
# SHA256SUMS. Downloads made this way carry no quarantine flag, so macOS runs
# them without a Gatekeeper prompt.
set -eu

repo=getjump/tachyon
prefix=${TACHYON_PREFIX:-$HOME/.local/share/tachyon}
bin_dir=${TACHYON_BIN_DIR:-$HOME/.local/bin}
base=${TACHYON_DOWNLOAD_BASE:-https://github.com/$repo/releases/download}
version=${TACHYON_VERSION:-}
cli=0
desktop=0

for arg in "$@"; do
  case "$arg" in
    --cli) cli=1 ;;
    --desktop) desktop=1 ;;
    -h|--help)
      echo "usage: install.sh [--cli] [--desktop]   (default: --cli)"
      echo "env: TACHYON_VERSION TACHYON_PREFIX TACHYON_BIN_DIR TACHYON_APP_DIR TACHYON_DOWNLOAD_BASE"
      exit 0 ;;
    *) echo "install: unknown option $arg (try --help)" >&2; exit 2 ;;
  esac
done
[ "$cli" = 1 ] || [ "$desktop" = 1 ] || cli=1

say() { printf '%s\n' "$*"; }
die() { printf 'install: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target=aarch64-apple-darwin ;;
  Darwin-x86_64) target=x86_64-apple-darwin ;;
  Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
  Linux-aarch64|Linux-arm64) target=aarch64-unknown-linux-gnu ;;
  *) die "no prebuilt build for $(uname -s) $(uname -m); see https://github.com/$repo/releases" ;;
esac
if [ "$desktop" = 1 ]; then
  case "$target" in
    aarch64-apple-darwin|x86_64-unknown-linux-gnu) ;;
    *) die "the desktop app is built for Apple Silicon Macs and x86_64 Linux; on $target install the engine (--cli)" ;;
  esac
fi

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
mkdir -p "$prefix" "$bin_dir"

if [ "$cli" = 1 ]; then
  name="tachyon-$version-$target"
  fetch "$name.tar.gz"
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
fi

if [ "$desktop" = 1 ]; then
  case "$target" in
    *apple-darwin)
      app="Tachyon-$version-$target.app.tar.gz"
      fetch "$app"
      apps=${TACHYON_APP_DIR:-/Applications}
      [ -n "${TACHYON_APP_DIR:-}" ] || [ -w "$apps" ] || apps=$HOME/Applications
      mkdir -p "$apps"
      tar -xzf "$tmp/$app" -C "$tmp"
      rm -rf "$apps/Tachyon.app"
      mv "$tmp/Tachyon.app" "$apps/Tachyon.app"
      say "desktop app: $apps/Tachyon.app"
      ;;
    *linux*)
      app="Tachyon-$version-$target.AppImage"
      fetch "$app"
      chmod +x "$tmp/$app"
      mv "$tmp/$app" "$prefix/Tachyon.AppImage"
      ln -sfn "$prefix/Tachyon.AppImage" "$bin_dir/tachyon-desktop"
      say "desktop app: $bin_dir/tachyon-desktop -> $prefix/Tachyon.AppImage (needs FUSE 2: libfuse2)"
      ;;
  esac
fi

case ":$PATH:" in
  *":$bin_dir:"*) ;;
  *) say "add $bin_dir to PATH, e.g.: echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.profile" ;;
esac
if [ "$cli" = 1 ]; then "$bin_dir/tachyon-cli" --version 2>/dev/null || true; fi
