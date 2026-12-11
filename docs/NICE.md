# Nice mode: share the machine instead of owning it

`tachyon-cli serve --nice` (or `TACHYON_NICE=1`) makes the server back off when
the rest of the machine needs memory, GPU time or disk, instead of letting macOS
compress and swap everything else and the UI stutter. Without the flag nothing
changes: no sampler thread, no pauses, the hooks return at once.

What it can and cannot do:

- The resident weights stay. Qwen4-35B-A3B holds 19.7 GB after load (18.1 GB
  routed experts, 1.6 GB dense); each layer's experts are one `[256, ...]`
  tensor that Metal keeps resident whole for every command buffer that reads
  it, and paging it out under the GPU ends in
  `kIOGPUCommandBufferCallbackErrorTimeout`. So `TACHYON_MLOCK_WEIGHTS=1`
  stays on and the release valve is giving the whole process back: the
  launcher unloads an idle backend under memory pressure, and a backend that
  sees critical memory for 5 s while it holds a tenth of RAM or more exits
  by itself (code 75), in-flight request included. A smaller resident set
  needs the expert cache (`TACHYON_MEM_BUDGET`, CONFIG.md "Memory").
- Everything above the weights is shed under pressure: the MLX buffer cache,
  freed-but-retained malloc pages, RAM prefix snapshots that are already on
  the SSD (and, under hold, all but the newest).
- GPU and CPU time are given back by pausing between decode steps and prefill
  chunks (a duty cycle) and by running MLX's queue at background GPU priority.

## Signals

A sampler thread (`tachyon-nice`) reads these every 500 ms; rates are over the
last ~2 s (5 readings), latencies are the median of those readings. No
privileges are needed.

| signal | source | raises to |
|---|---|---|
| memory pressure | `kern.memorystatus_vm_pressure_level` (1 normal, 2 warn, 4 critical) | warn: shed, critical: hold |
| swap-out rate | `host_statistics64(HOST_VM_INFO64).swapouts` | >= 4 MB/s: shed, >= 64 MB/s: hold |
| own footprint over the share | `proc_pid_rusage` `ri_phys_footprint` vs `TACHYON_NICE_SHARE` x `hw.memsize` | shed |
| thrash: swap-in + decompression | same VM counters | >= 256 MB/s: ease |
| thermal pressure | `notify_get_state("com.apple.system.thermalpressurelevel")` | >= 1 (moderate): ease |
| scheduler hiccup | lateness of the sampler's own 20 ms sleeps | >= 25 ms: ease |
| GPU latency for others | a 256-byte fill on a private default-priority Metal queue, commit to completion, only while a request runs | >= 20 ms: ease |
| disk queue depth | IOKit `IOBlockStorageDriver` Statistics, total read+write time per second | >= 16: ease |
| CPU load | `getloadavg` 1-min / `hw.ncpu` | >= 2.0 per core: ease |
| user idle time | IOKit `IOHIDSystem` `HIDIdleTime` | in the stderr line only, not served over HTTP |
| disk MB/s, own disk MB/s, page-ins | IOKit, `proc_pid_rusage` | reported only |

The signals above are read on macOS. Elsewhere the sampler sees only the
load average and its own scheduler hiccups, and the GPU probe and queue
priority need the `mlx` backend.

The level rises at once and falls one step per calm period
(`TACHYON_NICE_CALM_S`, default 5 s) during which the signals ask for less.

## Levels and actions

| level | duty | on entry and every 10 s while in it |
|---|---|---|
| normal | 1.0 | - |
| ease | 0.6 | - |
| shed | 0.4 | clear the MLX cache, `malloc_zone_pressure_relief`, drop RAM prefix snapshots already on the SSD |
| hold | 0.25 after the wait | the same, plus drop every RAM snapshot but the newest; the worker waits at the next step or chunk boundary (and a new request before its prefill) until the level drops, at most `TACHYON_NICE_HOLD_S` (default 60 s) per request |

- Decode: after each step the worker sleeps `est / duty`, where `est` is the
  running step time measured on unpaused steps (every 32nd step is unpaused to
  refresh it). The decode loop keeps one step in flight, so a sleep shorter
  than the step would be hidden behind it.
- Prefill: before submitting the next chunk the worker sleeps
  `busy x (1 - duty) / duty`, where `busy` is the time since the previous
  submit. The chunk size does not change with the level: it sets the prefix
  split points, which must stay the same for warm and cold runs to agree.
- Shedding runs on the inference thread at a step boundary, before a prefill,
  or on the idle tick of `tachyon-cli serve` (every 5 s between requests).
  The log line says what it freed:
  `tachyon nice: shed freed 1.21 GB (prefix snapshots dropped 2, kept 1)`.
- Prefix snapshots go to the SSD at the first idle tick after a request
  (`TACHYON_PREFIX_DISK_IDLE_S` defaults to 0 under nice instead of 30), so a
  shed rarely loses one. The export copies the snapshot to host memory first,
  so at shed or hold the write is postponed. Each write is the whole snapshot
  (~1 GB at 50k tokens); writing only the new KV tail would cut SSD wear.
- Exit: when memory is critical (pressure level 4, or swap-out >= 64 MB/s)
  without a break for `TACHYON_NICE_EXIT_S` (default 5 s) and the process
  footprint is at least 10% of RAM, the sampler logs
  `tachyon nice: critical memory for 5 s while this process holds 22.7 GB; exiting to give it back (...)`
  and calls `_exit(75)`. Pausing does not help here: the locked weights stay
  locked while the worker waits, and the kernel keeps pushing everything else
  out. RAM prefix snapshots not yet on the SSD are lost.
- GPU priority: on the first request the default GPU stream's command queue
  gets `setGPUPriority:2` (private API, checked with `respondsToSelector:`;
  the log says `GPU queue priority 1 -> 2` or that it is unavailable).
  Other streams keep the default.

## Knobs

| env | default | |
|---|---|---|
| `TACHYON_NICE` | off | `1` turns nice mode on (same as `--nice`) |
| `TACHYON_NICE_SHARE` | 0.5 | share of physical RAM the footprint should stay under |
| `TACHYON_NICE_CALM_S` | 5 | calm period before stepping one level down |
| `TACHYON_NICE_HOLD_S` | 60 | longest wait in hold per request |
| `TACHYON_NICE_EXIT_S` | 5 | seconds of critical memory before the process exits, `off` to never exit |
| `TACHYON_NICE_GPU_PRIORITY` | 2 | queue priority (1 is Metal's default), `off` to leave it |
| `TACHYON_NICE_LIMITS` | see the signal table | `swapout_shed=4,swapout_hold=64,thrash=256,hiccup_ms=25,gpu_ms=20,disk_qd=16,load=2,thermal=1` |
| `TACHYON_NICE_SIGNALS` | unset | a file of `key=value` that overrides measured values each tick (`pressure`, `swapout`, `swapin`, `decomp`, `footprint_gb`, `thermal`, `hiccup_ms`, `gpu_ms`, `disk_qd`, `load`): for tests |

## Observability

- Every level change is one stderr line with the reasons and every signal:
  `tachyon nice: normal -> shed (pressure; pressure 2, swapout 0.0 MB/s, ...)`.
- `GET /nice`: level, reasons, the signals, time spent per level, paused and
  held seconds, sheds and freed bytes, GPU priority result.
- `/metrics`: `tachyon_nice_level`, `tachyon_nice_paused_seconds_total`,
  `tachyon_nice_held_seconds_total`, `tachyon_nice_sheds_total`,
  `tachyon_nice_freed_bytes_total` and gauges for the main signals.

## Launcher

`tachyon_ondemand.py --nice` passes `--nice` to the backend, never starts it
into swap (`--swap-reserve-gb` is ignored; below `--min-available-gb` plus
`--nice-headroom-gb`, default 6, it answers 503 `insufficient_memory`), and
unloads the backend when it has had no
request for `--nice-unload-seconds` (default 30) while the backend reports shed
or hold for a memory reason (pressure, critical, swapout); when the backend
does not answer `/nice` it falls back to the kernel pressure level. The next
request loads it again. A footprint over the share alone never unloads: that
is the weights, and unloading only helps when the system is short. A backend
that exited with code 75 shows up in `/status` `last_error` as having given
memory back; the next request loads it again if the memory is there.

## Measurements

Qwen4-35B-A3B 4-bit, `TACHYON_MLOCK_WEIGHTS=1`, 48 GB machine with 22.2 GB
available (free + inactive + speculative + purgeable) and 12.8 of 14.3 GB swap
in use before the start, one 16k-token request:

- During the load the sampler went normal -> ease (disk queue depth 22.6,
  3.4 GB/s own reads) -> shed (pressure 2, decompression 2.1 GB/s, the system
  compressing other processes to make room).
- At the first request: `GPU queue priority 1 -> 2` on the device's command
  queue; GPU probe 1.6 ms during prefill.
- shed -> hold at footprint 22.7 GB with swap-out 150 MB/s, then pressure 4
  and swap-out 1.7 GB/s within seconds. Hold did not stop it (the weights
  stay locked), which is why the exit above exists; an external watchdog
  killed this run before it did.
- With `--nice`, the launcher's default need (22 + 6 GB) would have refused
  this start.

Not measured yet: decode tok/s at normal (sampler overhead), ease and shed;
GPU probe latency with and without priority 2 under a competing GPU load;
footprint released by a shed after a long-context request. They need a
machine with the model's 20 GB plus headroom free.
