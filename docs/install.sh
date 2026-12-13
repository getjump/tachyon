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
# or ~/Applications when that is not writable), TACHYON_KEEP_VERSIONS (how
# many installed engine versions to keep; default 2), TACHYON_DOWNLOAD_BASE (a
# mirror of the release downloads; needs TACHYON_VERSION and must carry the
# .sig files). Every file is checked against the release's minisign signature,
# and minisign must be installed: a SHA256SUMS file comes from the same origin
# and proves nothing about who built the file. Downloads made this way carry
# no quarantine flag, so macOS runs them without a Gatekeeper prompt.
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

keep=${TACHYON_KEEP_VERSIONS:-2}
case "$keep" in ''|*[!0-9]*) die "TACHYON_KEEP_VERSIONS must be a positive integer" ;; esac
[ "$keep" -ge 1 ] || die "TACHYON_KEEP_VERSIONS must be a positive integer"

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
command -v minisign >/dev/null \
  || die "minisign is required to verify the release signature (brew install minisign, apt-get install minisign)"

if [ -z "$version" ]; then
  [ -z "${TACHYON_DOWNLOAD_BASE:-}" ] || die "TACHYON_DOWNLOAD_BASE needs TACHYON_VERSION"
  url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest") \
    || die "cannot reach GitHub"
  version=${url##*/v}
  case "$version" in [0-9]*) ;; *) die "no published release found" ;; esac
fi
version=${version#v}

tmp=$(mktemp -d)
stage=
old=
appnew=
appold=
cleanup() {
  rm -rf "$tmp"
  [ -z "$stage" ] || rm -rf "$stage"
  [ -z "$appnew" ] || rm -rf "$appnew"
  # Interrupted between moving the installed tree aside and the new one in:
  # put the old one back instead of leaving nothing behind.
  if [ -n "$appold" ] && [ -e "$appold" ] && [ ! -e "${apps:-}/Tachyon.app" ]; then
    mv "$appold" "${apps:-}/Tachyon.app" 2>/dev/null || true
  fi
  [ -z "$appold" ] || rm -rf "$appold"
  if [ -n "$old" ] && [ -e "$old" ] && [ ! -e "$prefix/$version" ]; then
    mv "$old" "$prefix/$version" 2>/dev/null || true
  fi
  [ -z "$old" ] || rm -rf "$old"
}
trap cleanup EXIT INT TERM

# The release key (tools/release/release-key.pub), base64 as `cargo tauri
# signer generate` prints it. It is embedded rather than downloaded so the
# download base cannot supply a key of its own.
release_key=dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDc2Mjk4RDZFMDU1NDBENEYKUldSUERWUUZibzBwZGdmbk1RZlh4SmVxQlNHeTJlRkYxb2FkWTZCanpoSDNWOWMyMWJJd2tUUmoK
printf '%s' "$release_key" | base64 -d > "$tmp/release.pub" \
  || die "cannot write the release key"

fetch() {
  curl -fSL --progress-bar -o "$tmp/$1" "$base/v$version/$1" || die "download of $1 failed"
  curl -fsSL -o "$tmp/$1.sig" "$base/v$version/$1.sig" \
    || die "no signature for $1; refusing to install it unverified"
  base64 -d < "$tmp/$1.sig" > "$tmp/$1.sig.bin" \
    || die "cannot read the signature for $1"
  minisign -Vq -p "$tmp/release.pub" -x "$tmp/$1.sig.bin" -m "$tmp/$1" \
    || die "$1 does not match the release signature"
}

say "tachyon $version for $target"
mkdir -p "$prefix" "$bin_dir"

if [ "$cli" = 1 ]; then
  name="tachyon-$version-$target"
  fetch "$name.tar.gz"
  # Unpack into staging on the install filesystem, then swap it in with
  # renames: a failed unpack or move leaves the installed version untouched,
  # and the old tree is restored if the swap fails.
  stage=$prefix/.stage.$$
  rm -rf "$stage"
  mkdir -p "$stage"
  tar -xzf "$tmp/$name.tar.gz" -C "$stage" || die "$name.tar.gz does not unpack"
  [ -d "$stage/$name" ] || die "$name.tar.gz does not contain $name"
  old=$prefix/.$version.old.$$
  if [ -e "$prefix/$version" ]; then
    mv "$prefix/$version" "$old" || die "cannot move the installed $version aside"
  fi
  if mv "$stage/$name" "$prefix/$version"; then
    rm -rf "$old"
  else
    [ -e "$old" ] && mv "$old" "$prefix/$version"
    die "cannot install $version under $prefix"
  fi
  ln -sfn "$version" "$prefix/current"
  for b in tachyon-cli tachyon-worker; do
    [ -x "$prefix/current/bin/$b" ] && ln -sfn "$prefix/current/bin/$b" "$bin_dir/$b"
  done
  # Keep the newest $keep versions; prune one at a time, newest first, so an
  # interrupted prune never removes the version that is current or newer.
  n=0
  ls -1dt "$prefix"/* 2>/dev/null | while IFS= read -r old; do
    case ${old##*/} in current|"$version") continue ;; esac
    case ${old##*/} in [0-9]*) ;; *) continue ;; esac
    n=$((n + 1))
    [ "$n" -lt "$keep" ] || rm -rf "$old"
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
      tar -xzf "$tmp/$app" -C "$tmp" || die "$app does not unpack"
      [ -d "$tmp/Tachyon.app" ] || die "$app does not contain Tachyon.app"
      # Copy into staging on the destination filesystem, then swap the old
      # bundle out and back in with renames so the app is never missing.
      appnew=$apps/.Tachyon.app.new.$$
      appold=$apps/.Tachyon.app.old.$$
      rm -rf "$appnew" "$appold"
      mv "$tmp/Tachyon.app" "$appnew" || die "cannot stage Tachyon.app in $apps"
      if [ -e "$apps/Tachyon.app" ]; then
        mv "$apps/Tachyon.app" "$appold" || die "cannot move the installed Tachyon.app aside"
      fi
      if mv "$appnew" "$apps/Tachyon.app"; then
        rm -rf "$appold"
      else
        [ -e "$appold" ] && mv "$appold" "$apps/Tachyon.app"
        die "cannot install Tachyon.app under $apps"
      fi
      say "desktop app: $apps/Tachyon.app"
      ;;
    *linux*)
      app="Tachyon-$version-$target.AppImage"
      fetch "$app"
      chmod +x "$tmp/$app"
      # Stage beside the target so the rename into place is atomic.
      appnew=$prefix/.Tachyon.AppImage.new.$$
      rm -rf "$appnew"
      if mv "$tmp/$app" "$appnew" && mv "$appnew" "$prefix/Tachyon.AppImage"; then
        :
      else
        rm -rf "$appnew"
        die "cannot install $prefix/Tachyon.AppImage"
      fi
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
