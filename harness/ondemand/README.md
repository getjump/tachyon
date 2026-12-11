# tachyon on-demand launcher

`tachyon_ondemand.py` (Python 3.9 stdlib only) sits in front of `tachyon-cli serve`:
reverse proxy + process supervisor + small MCP gateway. The ~30 GB model is loaded
on the first request that needs it and unloaded after an idle period.

- Listens on `127.0.0.1:9010` (`--listen`); the backend runs on `127.0.0.1:9011` (`--backend-port`).
  Port `backend-port + 1` is used briefly at startup for the mock MCP probe.
- Answered without loading the model: `GET /v1/models` (static, `owned_by: tachyon`),
  `GET /v1/models/<id>`, `GET /health` and `GET /status` (launcher JSON: state, pid, uptime,
  idle, active requests, lock owner, last error), and `/mcp` (gateway).
- Everything under `/v1/` and the generation paths (`/chat/completions`, `/completions`,
  `/responses`, `/messages`) start the backend and are streamed through (SSE flushed per chunk).
  Other paths (`/ready`, `/metrics`) are forwarded only if the backend is already running, else 503 `backend_stopped`.
- Model lock: `mkdir /tmp/tachyon-qwen4.lock` before spawning, `rmdir` on stop. If someone else holds it,
  waits `--lock-wait-seconds`, then 503 `model_busy`. Never removes a lock it does not own.
- Memory: the LaunchAgent runs the backend with `TACHYON_MLOCK_WEIGHTS=1`, `TACHYON_IDLE_CLEAR_CACHE=1`,
  `TACHYON_CACHE_LIMIT_MB=256`, `TACHYON_PREFIX_BUDGET=196608` and without `TACHYON_WIRED_MB`.
  Under memory pressure the GPU driver can take a residency set away, and the next command buffer then
  fails with `kIOGPUCommandBufferCallbackErrorTimeout`. `mlock` on the weight buffers (~19 GB, logged as
  "weights locked in RAM") keeps them resident, so macOS compresses and swaps other processes instead of
  the model. With the weights locked, `TACHYON_WIRED_MB=max` only keeps the KV, the prefix snapshots and
  the MLX buffer cache wired longer, with no speed gain. The cache cap and clear cut the idle footprint by
  about 1 GB. Agent clients such as omp send a side request on the same prefix after each turn; the
  eviction keeps the system-prefix anchor and the two newest tips, which needs a budget of
  anchor + 2 x context: the default 131,072 holds ~49k contexts, 196,608 (~4.2 GB of RAM snapshots at most)
  holds 64k.
- A reply carrying `kIOGPUCommandBuffer` (after such an error Metal ignores every later submission of the
  process) makes the launcher unload the backend; the next request starts a fresh one.
  Below `--min-available-gb` (free + inactive) the launcher starts anyway only with `--swap-reserve-gb R`
  and only if the swap volume keeps R GB free after the whole deficit is swapped; else 503 `insufficient_memory`.
  The n-gram tables (11.5 GB) stay evictable page cache by design: a token reads 16 of their rows.
- `ProcessType` is `Interactive`. With none set, launchd applies its default resource limits to the job and its
  children. The backend then hit `kIOGPUCommandBufferCallbackErrorTimeout` six seconds into an 8 862-token
  prompt, twice. The same binary, args and env started from a shell served it (41 s cold, 2 s warm).
  With `Interactive` the agent serves it too (44 s cold including load, 2 s warm), and the model loads in
  9.6 s instead of 28-31 s.
- Stop: SIGTERM, then SIGKILL after 15 s, then the lock stays held until the process has exited (up to
  300 s). A backend killed inside a GPU submit kept ~35 GB of Metal memory for about 60 s after SIGKILL;
  releasing the lock earlier would let the next request load a second copy on top of it.
- MCP gateway at `/mcp` (Streamable HTTP, JSON responses): `initialize`, `tools/list`, `ping` answered locally
  from a cache of the backend's tool list (taken from a `--backend mock` run at launcher start, stored in
  `<state-dir>/mcp_cache.json`) plus gateway tools `tachyon_status` and `tachyon_unload`. Any other `tools/call`
  starts the backend and is forwarded; start failures come back as a tool result with `isError: true`.
  A successful `toggle {name: ablation, value: bool}` is saved to `<state-dir>/toggles.json` and re-applied after every backend start.

## Usage

    python3 tachyon_ondemand.py [flags] -- /path/to/tachyon-cli serve --ablation FILE --mcp-control

The launcher appends `--addr 127.0.0.1:<backend-port>` itself.

| flag | default |
|---|---|
| `--listen` | `127.0.0.1:9010` |
| `--backend-port` | `9011` |
| `--idle-seconds` | `900` |
| `--lock` | `/tmp/tachyon-qwen4.lock` |
| `--lock-wait-seconds` | `30` |
| `--start-timeout-seconds` | `600` |
| `--state-dir` | `~/.local/state/tachyon-ondemand` |
| `--models` | `qwen4-35b,qwen4-35b-abliterated` |
| `--nice` | off: pass `--nice` to the backend, never start into swap (`--swap-reserve-gb` is ignored), unload when idle under memory pressure (docs/NICE.md) |
| `--nice-unload-seconds` | `30`: how long memory pressure must last while idle before the unload |
| `--nice-headroom-gb` | `6`: with `--nice`, free memory left to the system on top of `--min-available-gb` |

## Files and logs (`<state-dir>`)

- `launcher.log`: launcher stderr when run by launchd (see the plist).
- `backend.log`: backend stdout+stderr of the current run. Each start renames the old one to `backend.<UTC mtime>.log`; the newest `--keep-logs` (default 20) are kept, at most `--keep-logs-mb` (default 2048) together.
- `mcp_probe.log`: output of the mock probe. `state.json`: `{launcher_pid, backend_pid, lock_owned}` used for crash recovery.

### Per-request prefix-cache line (`backend.log`)

`tachyon-serve` prints one line per generation request (finished, cancelled mid-decode or in prefill):

    2026-01-15T14:03:22.123+00:00 tachyon: prefix prompt=42216 cached=32076 hit_kind=anchor candidates=2 store=6/114000 miss=evicted lost=40963 prefill_ms=17156 decode_ms_tok=48.3 out=1566 finish=stop

| field | meaning |
|---|---|
| leading timestamp | local wall-clock time the request finished, ISO 8601 with ms and UTC offset; also on the `tachyon: reasoning loop` lines |
| `id` | per-process request number (`r1`, `r2`, ...; resets on restart), also on the reasoning-loop lines |
| `prompt`, `out` | prompt tokens, generated tokens |
| `cached`, `hit_kind` | tokens taken from a snapshot and its role: `none` (cold), `anchor` (system prefix, first split), `tip` (a turn's last split / tail grid), `crossing` (`TACHYON_PREFIX_EVERY`), `disk` (SSD restore) |
| `candidates` | RAM snapshots of the current ablation mode that are strict token prefixes of the prompt (snapshots are tagged by mode and kept across `qwen4-35b` / `qwen4-35b-abliterated` flips; both share one budget) |
| `store` | `snapshots/tokens` held in RAM when the request arrived |
| `miss`, `lost` | why the longest reusable prefix was not used, and its length: `none` (nothing lost), `no-candidate` (no stored snapshot shares a prefix), `evicted` (a snapshot the plan would continue from was dropped by the slot/token budget), `key-mismatch` (a prefix on a boundary but under other split points), `off-grid` (a prefix not on the chunk grid), `disabled` (`TACHYON_PREFIX=0`, MTP/DFlash prefill, one-token prompt), `other` |
| `prefill_ms` | time to the first token (prefill plus the first step) |
| `decode_ms_tok` | ms per token after the first |

`evicted` and `key-mismatch` need the dropped snapshot to have been seen by this process: the last 32 drops are
remembered by token hash and length. The same fields are in the MCP `traces` tool as `prefix_hit_kind`,
`prefix_miss`, `prefix_lost_tokens`. Example: `grep 'tachyon: prefix' backend.log | grep -v 'miss=none'`.

On start the launcher kills an orphan backend left by a dead previous launcher and removes the stale lock it owned.
SIGTERM/SIGINT stops the backend, releases the lock and exits 0.

## LaunchAgent

`install.sh` builds, pins and loads it. An ablation sidecar is optional: with
`TACHYON_ABLATION_SRC=FILE` the server also lists `qwen4-35b-abliterated`;
without it the plist drops the `--ablation` arguments. By hand, without a
sidecar:

    sed -e '/@ABLATION_FILE@/d' -e '/--ablation-default/d' \
        -e "s|@LAUNCHER_PATH@|$PWD/tachyon_ondemand.py|" -e "s|@HOME@|$HOME|g" \
        -e "s|@TACHYON_CLI@|/path/to/tachyon-cli|" -e "s|@MODELS@|qwen4-35b|" \
        dev.tachyon.ondemand.plist.template > ~/Library/LaunchAgents/dev.tachyon.ondemand.plist
    mkdir -p ~/.local/state/tachyon-ondemand
    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/dev.tachyon.ondemand.plist

Remove:

    launchctl bootout gui/$(id -u)/dev.tachyon.ondemand
    rm ~/Library/LaunchAgents/dev.tachyon.ondemand.plist

## Tests

    cd harness/ondemand && /usr/bin/python3 -m unittest -v test_ondemand

Uses `fake_backend.py` and temp lock/state dirs; no model is loaded (about 25 s).
