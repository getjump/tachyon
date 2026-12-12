#!/usr/bin/env bash
# Writes the Tauri updater feed (latest.json, static format) for the desktop
# bundles in DIR to stdout. Each bundle needs its .sig beside it. The updater
# looks up "OS-ARCH-INSTALLER" first, then "OS-ARCH".
#
# usage: tools/release/latest-json.sh --version X.Y.Z --repo OWNER/NAME \
#          --dir DIR --notes FILE
set -euo pipefail

version='' repo='' dir='' notes=''
while [ $# -gt 0 ]; do
  case "$1" in
    --version) version=$2; shift 2 ;;
    --repo) repo=$2; shift 2 ;;
    --dir) dir=$2; shift 2 ;;
    --notes) notes=$2; shift 2 ;;
    *) echo "latest-json: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$version" ] && [ -n "$repo" ] && [ -d "$dir" ] && [ -f "$notes" ] \
  || { echo "latest-json: --version, --repo, --dir DIR and --notes FILE are required" >&2; exit 2; }

entries="
darwin-aarch64-app|Tachyon-$version-aarch64-apple-darwin.app.tar.gz
darwin-aarch64|Tachyon-$version-aarch64-apple-darwin.app.tar.gz
linux-x86_64-appimage|Tachyon-$version-x86_64-unknown-linux-gnu.AppImage
linux-x86_64-deb|Tachyon-$version-x86_64-unknown-linux-gnu.deb
linux-x86_64-rpm|Tachyon-$version-x86_64-unknown-linux-gnu.rpm
windows-x86_64-nsis|Tachyon-$version-x86_64-pc-windows-msvc-setup.exe
windows-x86_64-msi|Tachyon-$version-x86_64-pc-windows-msvc.msi
windows-x86_64|Tachyon-$version-x86_64-pc-windows-msvc-setup.exe
"

platforms='{}'
while IFS='|' read -r key file; do
  [ -n "$key" ] || continue
  if [ ! -f "$dir/$file" ]; then
    echo "latest-json: $file is missing, $key left out" >&2
    continue
  fi
  [ -s "$dir/$file.sig" ] || { echo "latest-json: $file has no signature" >&2; exit 1; }
  platforms=$(jq --arg key "$key" \
    --arg url "https://github.com/$repo/releases/download/v$version/$file" \
    --rawfile sig "$dir/$file.sig" \
    '.[$key] = {signature: ($sig | rtrimstr("\n")), url: $url}' <<<"$platforms")
done <<<"$entries"
[ "$platforms" != '{}' ] || { echo "latest-json: no desktop bundles in $dir" >&2; exit 1; }

jq -n --arg version "$version" --rawfile notes "$notes" \
  --arg date "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson platforms "$platforms" \
  '{version: $version, notes: $notes, pub_date: $date, platforms: $platforms}'
