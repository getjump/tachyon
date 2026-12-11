#!/usr/bin/env bash
# Run one GPU bench at a time (a 32 GB Qwen4 run or any timed Metal kernel):
# take the ondemand model lock, record swapouts, fail the run past 256 MB of
# swapouts. GUARD_WAIT=<seconds> queues for the lock instead of refusing;
# GUARD_TAG names the caller in the lock and the log.
set -euo pipefail
LOCK=/tmp/tachyon-qwen4.lock
WAIT="${GUARD_WAIT:-0}"
TAG="${GUARD_TAG:-bench}"
busy() {
  lsof -nP -iTCP:9011 -sTCP:LISTEN >/dev/null 2>&1 && { echo "ondemand backend on :9011"; return 0; }
  pgrep -x tachyon-cli >/dev/null && { echo "tachyon-cli running"; return 0; }
  pgrep -x 'qwen4_[A-Za-z0-9_]+' >/dev/null && { echo "a qwen4 bench process is running"; return 0; }
  return 1
}
take() {
  # A lock left by a killed guard (owner pid gone) is stale; the ondemand
  # server's lock has no owner file and is never touched here.
  if [ -f "$LOCK/owner" ]; then
    read -r pid _ < "$LOCK/owner" || true
    if [ -n "${pid:-}" ] && ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null || true
    fi
  fi
  mkdir "$LOCK" 2>/dev/null
}
deadline=$(( $(date +%s) + WAIT ))
while :; do
  why=$(busy || true)
  if [ -z "$why" ] && take; then break; fi
  [ -z "$why" ] && why="lock held by $(cat "$LOCK/owner" 2>/dev/null || echo ondemand)"
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "guard: $why; refusing" >&2; exit 3; fi
  sleep 15
done
echo "$$ $TAG $(date +%T)" > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
export MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER:-2048}"
export MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-60}"
swapouts() { vm_stat | awk '/Swapouts/{gsub("\\.","",$2);print $2}'; }
gpu() { ioreg -r -c IOAccelerator -d 1 | grep -o '"Device Utilization %"=[0-9]*' | head -1; }
echo "guard: [$TAG] start $(date +%T) $(gpu) load=$(sysctl -n vm.loadavg)"
s0=$(swapouts)
set +e
"$@"
rc=$?
set -e
s1=$(swapouts)
echo "METRIC swapouts=$((s1 - s0)) rc=$rc end=$(date +%T) $(gpu)"
[ "$rc" -eq 0 ] || exit "$rc"
[ $((s1 - s0)) -le 16384 ] || { echo "guard: swapped, run invalid" >&2; exit 4; }
