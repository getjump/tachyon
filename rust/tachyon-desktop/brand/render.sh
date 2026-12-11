#!/bin/sh
# Renders the app and tray icons from the SVG sources in this folder.
# Needs rsvg-convert (librsvg); iconutil (macOS) for icon.icns.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../icons"
mkdir -p "$out"
png() { rsvg-convert -w "$2" -h "$2" "$here/$1" -o "$3"; }
png tray-tile.svg 32 "$out/32x32.png"
png app-icon.svg 128 "$out/128x128.png"
png app-icon.svg 256 "$out/128x128@2x.png"
png app-icon.svg 512 "$out/icon.png"
png mark-mono.svg 44 "$out/tray.png"
sed 's/<g fill="#000000">/<g fill="#000000" opacity="0.42">/' "$here/mark-mono.svg" > "$out/.tray-idle.svg"
rsvg-convert -w 44 -h 44 "$out/.tray-idle.svg" -o "$out/tray-idle.png"
rm -f "$out/.tray-idle.svg"
png tray-tile.svg 64 "$out/tray-color.png"
png tray-tile-idle.svg 64 "$out/tray-color-idle.png"
tmp=$(mktemp -d)
for n in 16 24 32 48; do png tray-tile.svg $n "$tmp/$n.png"; done
for n in 64 256; do png app-icon.svg $n "$tmp/$n.png"; done
python3 -I - "$tmp" "$out/icon.ico" <<'PY'
import struct, sys, os
tmp, dest = sys.argv[1], sys.argv[2]
sizes = [16, 24, 32, 48, 64, 256]
blobs = [open(os.path.join(tmp, f"{n}.png"), "rb").read() for n in sizes]
off = 6 + 16 * len(sizes)
head = struct.pack("<HHH", 0, 1, len(sizes))
dirs = b""
for n, b in zip(sizes, blobs):
    dirs += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(b), off)
    off += len(b)
open(dest, "wb").write(head + dirs + b"".join(blobs))
PY
if command -v iconutil >/dev/null 2>&1; then
  set_dir="$tmp/icon.iconset"
  mkdir -p "$set_dir"
  for n in 16 32 128 256 512; do
    src=app-icon.svg; [ $n -le 32 ] && src=tray-tile.svg
    png $src $n "$set_dir/icon_${n}x${n}.png"
    png $src $((n * 2)) "$set_dir/icon_${n}x${n}@2x.png"
  done
  iconutil -c icns "$set_dir" -o "$out/icon.icns"
fi
rm -rf "$tmp"
echo "icons written to $out"
