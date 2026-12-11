#!/usr/bin/env bash
# Copies the desktop bundles of one target out of Tauri's bundle folder under
# release names (Tachyon-X.Y.Z-TARGET.EXT). On macOS the app also goes into a
# .app.tar.gz, which is what the in-app updater installs.
#
# usage: tools/release/desktop-collect.sh --target TRIPLE --version X.Y.Z \
#          --bundle DIR --out DIR
set -euo pipefail

target='' version='' bundle='' out=''
while [ $# -gt 0 ]; do
  case "$1" in
    --target) target=$2; shift 2 ;;
    --version) version=$2; shift 2 ;;
    --bundle) bundle=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    *) echo "desktop-collect: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$target" ] && [ -n "$version" ] && [ -d "$bundle" ] && [ -n "$out" ] \
  || { echo "desktop-collect: --target, --version, --bundle DIR and --out are required" >&2; exit 2; }
mkdir -p "$out"
name="Tachyon-$version-$target"

one() {
  local pattern=$1 dest=$2 found
  found=$(find "$bundle" -path "$pattern" -print -quit)
  [ -n "$found" ] || { echo "desktop-collect: nothing matches $pattern in $bundle" >&2; exit 1; }
  cp "$found" "$out/$dest"
  echo "$out/$dest"
}

case "$target" in
  *apple*)
    [ -d "$bundle/macos/Tachyon.app" ] || { echo "desktop-collect: no Tachyon.app in $bundle/macos" >&2; exit 1; }
    COPYFILE_DISABLE=1 tar -C "$bundle/macos" -czf "$out/$name.app.tar.gz" Tachyon.app
    echo "$out/$name.app.tar.gz"
    one "*/dmg/*.dmg" "$name.dmg"
    ;;
  *linux*)
    one "*/appimage/*.AppImage" "$name.AppImage"
    one "*/deb/*.deb" "$name.deb"
    one "*/rpm/*.rpm" "$name.rpm"
    ;;
  *windows*)
    one "*/msi/*.msi" "$name.msi"
    one "*/nsis/*-setup.exe" "$name-setup.exe"
    ;;
  *) echo "desktop-collect: no desktop bundles for $target" >&2; exit 2 ;;
esac
