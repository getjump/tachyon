#!/bin/bash
# Pin the current tachyon build and (re)install the on-demand LaunchAgent.
#   harness/ondemand/install.sh            build release tachyon-cli, pin it, (re)load the agent
#   harness/ondemand/install.sh --no-build pin the binary already in rust/target/release
#   harness/ondemand/install.sh --uninstall
# The pinned copy keeps serving while the working tree changes; rerun to update.
set -euo pipefail
LABEL=dev.tachyon.ondemand
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SHARE="$HOME/.local/share/tachyon-ondemand"
STATE="$HOME/.local/state/tachyon-ondemand"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
SIDECAR_SRC="${TACHYON_ABLATION_SRC:-}"
DOMAIN="gui/$(id -u)"

if [ "${1:-}" = "--uninstall" ]; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  for _ in $(seq 1 60); do launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break; sleep 0.5; done
  rm -f "$PLIST"
  echo "removed $LABEL (pinned files stay in $SHARE, logs in $STATE)"
  exit 0
fi

if [ "${1:-}" != "--no-build" ]; then
  (cd "$REPO/rust" && cargo build --release -p tachyon-cli)
fi
BIN_SRC="$REPO/rust/target/release/tachyon-cli"
[ -x "$BIN_SRC" ] || { echo "no $BIN_SRC" >&2; exit 1; }
if [ -n "$SIDECAR_SRC" ]; then
  [ -f "$SIDECAR_SRC" ] || { echo "no ablation sidecar $SIDECAR_SRC" >&2; exit 1; }
  MODELS="qwen4-35b,qwen4-35b-abliterated"
else
  MODELS="qwen4-35b"
fi

mkdir -p "$SHARE/bin" "$STATE" "$(dirname "$PLIST")"
# Stop the agent first: the running backend holds the old binary. bootout is
# asynchronous; bootstrapping before the old job is gone fails with EIO.
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
for _ in $(seq 1 60); do launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break; sleep 0.5; done
install -m 755 "$BIN_SRC" "$SHARE/bin/tachyon-cli.new" && mv -f "$SHARE/bin/tachyon-cli.new" "$SHARE/bin/tachyon-cli"
if [ -n "$SIDECAR_SRC" ]; then
  install -m 644 "$SIDECAR_SRC" "$SHARE/ablation.safetensors"
else
  rm -f "$SHARE/ablation.safetensors"
fi
install -m 644 "$HERE/tachyon_ondemand.py" "$SHARE/tachyon_ondemand.py"
{
  echo "installed: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "repo: $REPO"
  echo "branch: $(git -C "$REPO" branch --show-current 2>/dev/null || true)"
  echo "head: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || true)"
  echo "uncommitted_diff_sha256: $(git -C "$REPO" diff HEAD 2>/dev/null | shasum -a 256 | cut -c1-16)"
  echo "binary_sha256: $(shasum -a 256 "$SHARE/bin/tachyon-cli" | cut -c1-16)"
  echo "ablation_src: ${SIDECAR_SRC:-none}"
  [ -z "$SIDECAR_SRC" ] || echo "ablation_sha256: $(shasum -a 256 "$SHARE/ablation.safetensors" | cut -c1-16)"
} > "$SHARE/BUILD-INFO"

NO_ABLATION=()
[ -n "$SIDECAR_SRC" ] || NO_ABLATION=(-e '/@ABLATION_FILE@/d' -e '/--ablation-default/d')
sed ${NO_ABLATION[@]+"${NO_ABLATION[@]}"} -e "s|@LAUNCHER_PATH@|$SHARE/tachyon_ondemand.py|" -e "s|@HOME@|$HOME|g" \
    -e "s|@TACHYON_CLI@|$SHARE/bin/tachyon-cli|" -e "s|@ABLATION_FILE@|$SHARE/ablation.safetensors|" \
    -e "s|@MODELS@|$MODELS|" \
    "$HERE/dev.tachyon.ondemand.plist.template" > "$PLIST"
plutil -lint "$PLIST" >/dev/null
launchctl bootstrap "$DOMAIN" "$PLIST"
cat "$SHARE/BUILD-INFO"
echo "loaded $LABEL: http://127.0.0.1:9010/v1 (models $MODELS), MCP http://127.0.0.1:9010/mcp"
