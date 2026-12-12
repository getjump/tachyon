#!/usr/bin/env bash
# Renders the social preview (1280x640) and the README banner (2560x640) from
# wake.html and banner.html into docs/assets/. Needs Google Chrome (set
# CHROME to its binary elsewhere than macOS); the fonts, Space Grotesk and
# JetBrains Mono (both OFL), load from Google Fonts at render time.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../../docs/assets"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
shot() { "$chrome" --headless=new --disable-gpu --hide-scrollbars --virtual-time-budget=8000 "$@" >/dev/null 2>&1; }
mkdir -p "$out"
shot --window-size=1280,640 --screenshot="$out/social-preview.png" "file://$here/wake.html"
shot --force-device-scale-factor=2 --window-size=1280,320 --screenshot="$out/banner.png" "file://$here/banner.html"
ls -l "$out/social-preview.png" "$out/banner.png"
