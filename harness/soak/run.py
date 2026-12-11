#!/usr/bin/env python3
"""Sustained-performance harness: 10-minute soak, wall J/token, p99,
thermal validity and token-hash stability.

Emits one ``tachyon-soak/1`` report (``schema.json``). Two backends:

* ``--dry-run`` synthesises the soak from a fixture (default
  ``fixtures/dryrun.json``) on a virtual clock: no sleeps, no MLX, no model.
* ``--runner-cmd`` starts one long-lived child that owns the model and streams
  per-bucket measurements.

Safety: the 32 GB checkpoint is never loaded here. ``TACHYON_RUN_QWEN4=1`` and
a runner command naming ``qwen4`` are refused. ``gate`` is true only for a real
run on a quiet host with limits applied; dry-run reports are schema evidence,
not quotable results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "tachyon-soak/1"
SCHEMA_PATH = Path(__file__).resolve().with_name("schema.json")
FIXTURE_DIR = Path(__file__).resolve().with_name("fixtures")
DEFAULT_FIXTURE = FIXTURE_DIR / "dryrun.json"
MASK64 = (1 << 64) - 1
DEFAULT_PROMPT = "Write a short Python function that reverses a linked list."


# --------------------------------------------------------------------------- #
# primitives shared with rust/tachyon-bench
# --------------------------------------------------------------------------- #


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    p = min(100.0, max(0.0, p))
    return ordered[int(round((len(ordered) - 1) * p / 100.0))]


def summary_stats(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p50": 0.0, "p95": 0.0,
                "p99": 0.0, "min": 0.0, "max": 0.0, "sd": 0.0}
    return {
        "n": n,
        "mean": round(statistics.fmean(clean), 6),
        "median": round(statistics.median(clean), 6),
        "p50": round(percentile(clean, 50.0), 6),
        "p95": round(percentile(clean, 95.0), 6),
        "p99": round(percentile(clean, 99.0), 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
        "sd": round(statistics.stdev(clean), 6) if n >= 2 else 0.0,
    }


def finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return True


def _run_quiet(argv: Sequence[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def physical_memory_bytes() -> int:
    out = _run_quiet(["sysctl", "-n", "hw.memsize"])
    try:
        return int(out.strip()) if out else 0
    except (ValueError, AttributeError):
        return 0


def cpu_name() -> str:
    out = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
    return out.strip() if out else platform.processor() or platform.machine()


def _vm_stat() -> tuple[int, dict[str, int]]:
    out = _run_quiet(["vm_stat"])
    if not out:
        return 16384, {}
    match = re.search(r"page size of (\d+) bytes", out)
    page_size = int(match.group(1)) if match else 16384
    fields: dict[str, int] = {}
    for line in out.splitlines()[1:]:
        m = re.match(r'\s*"?([^":]+?)"?:\s+(\d+)\.\s*$', line)
        if m:
            fields[m.group(1).strip()] = int(m.group(2))
    return page_size, fields


def _swap_used_bytes() -> int:
    out = _run_quiet(["sysctl", "-n", "vm.swapusage"])
    if not out:
        return 0
    match = re.search(r"used\s*=\s*([\d.]+)\s*([MG])", out)
    if not match:
        return 0
    value = float(match.group(1))
    return int(value * (1e9 if match.group(2) == "G" else 1e6))


def read_snapshot() -> dict[str, int]:
    page_size, fields = _vm_stat()
    return {
        "swapouts": fields.get("Swapouts", 0),
        "swap_used_bytes": _swap_used_bytes(),
        "wired_bytes": fields.get("Pages wired down", 0) * page_size,
    }


def read_thermal() -> dict[str, Any]:
    """Best-effort thermal probe: no sudo, no powermetrics."""
    result: dict[str, Any] = {
        "cpu_speed_limit": None,
        "thermal_level": None,
        "pressure": None,
        "note": "no thermal data",
        "source": "pmset",
    }
    out = _run_quiet(["pmset", "-g", "therm"])
    if out:
        limit = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
        if limit:
            result["cpu_speed_limit"] = int(limit.group(1))
        if re.search(r"thermal warning level", out):
            result["note"] = "thermal warning recorded"
        elif re.search(r"thermal pressure", out):
            result["note"] = "thermal pressure reported"
        else:
            result["note"] = "no thermal data"
    else:
        result["note"] = "pmset unavailable"
    level = _run_quiet(["sysctl", "-n", "machdep.xcpm.cpu_thermal_level"])
    if level and level.strip().isdigit():
        result["thermal_level"] = int(level.strip())
        result["source"] = "pmset+sysctl"
    return result


def memory_limits(args: argparse.Namespace) -> dict[str, int | None]:
    ram = physical_memory_bytes()
    if args.cap_gb is not None:
        memory = int(args.cap_gb * 1e9)
        cache = int(args.cap_gb * 0.10 * 1e9)
        wired = int(args.cap_gb * 0.85 * 1e9)
    elif ram:
        memory = int(ram * 0.95)
        cache = int(ram * 0.10)
        wired = int(ram * 0.85)
    else:
        memory = cache = wired = None
    return {
        "max_mb_per_buffer": args.max_mb_per_buffer,
        "memory_limit_bytes": memory,
        "cache_limit_bytes": cache,
        "wired_limit_bytes": wired,
    }


def env_block(args: argparse.Namespace, info: dict[str, Any],
              limits: dict[str, int | None], simulated: bool,
              before: dict[str, int]) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "physical_memory_bytes": physical_memory_bytes(),
        "backend": info.get("backend"),
        "model": info.get("model"),
        "model_sha256": info.get("model_sha256"),
        "mlx_version": info.get("mlx_version"),
        "runner_cmd": info.get("runner_cmd"),
        "max_mb_per_buffer": args.max_mb_per_buffer,
        "memory_limit_bytes": limits["memory_limit_bytes"],
        "cache_limit_bytes": limits["cache_limit_bytes"],
        "wired_limit_bytes": limits["wired_limit_bytes"],
        "memory_cap_gb": args.cap_gb,
        "limits_applied": bool(info.get("limits_applied", simulated)),
        "limits_source": info.get("limits_source", "synthetic" if simulated
                                  else "runner-hello"),
        "quiet_host": bool(simulated or before["swap_used_bytes"] == 0),
        "swapouts_before": int(before["swapouts"]),
        "swap_used_bytes_before": int(before["swap_used_bytes"]),
    }


# --------------------------------------------------------------------------- #
# fixture
# --------------------------------------------------------------------------- #


def load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{what}: cannot read {path}: {exc}") from exc


def _int(value: Any, where: str, minimum: int = 0) -> int:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SystemExit(f"{where}: expected a number")
    number = int(value)
    if number < minimum:
        raise SystemExit(f"{where}: must be >= {minimum}")
    return number


def _float(value: Any, where: str, minimum: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SystemExit(f"{where}: expected a number")
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise SystemExit(f"{where}: invalid number {value!r}")
    return number


def load_fixture(path: Path) -> dict[str, Any]:
    fixture = load_json(path, "fixture")
    if not isinstance(fixture, dict) or fixture.get("schema") != "tachyon-soak-fixture/1":
        raise SystemExit("fixture: schema must be tachyon-soak-fixture/1")
    template = fixture.get("template")
    if not isinstance(template, dict):
        raise SystemExit("fixture: template block is required")
    for key in ("decode_tps", "itl_ms_p50", "itl_ms_p95", "itl_ms_p99",
                "peak_wired_bytes", "requests", "generated_tokens", "swapouts"):
        if key not in template:
            raise SystemExit(f"fixture: template.{key} is required")
    _float(template["decode_tps"], "template.decode_tps")
    for key in ("itl_ms_p50", "itl_ms_p95", "itl_ms_p99"):
        _float(template[key], f"template.{key}")
    if not (template["itl_ms_p50"] <= template["itl_ms_p95"] <= template["itl_ms_p99"]):
        raise SystemExit("fixture: template ITL percentiles must be ordered")
    _int(template["peak_wired_bytes"], "template.peak_wired_bytes")
    _int(template["requests"], "template.requests")
    _int(template["generated_tokens"], "template.generated_tokens", 1)
    _int(template["swapouts"], "template.swapouts")
    if template.get("wall_watts") is not None:
        _float(template["wall_watts"], "template.wall_watts")
    if not isinstance(fixture.get("events", []), list):
        raise SystemExit("fixture: events must be a list")
    if not isinstance(fixture.get("drift", {}), dict):
        raise SystemExit("fixture: drift must be an object")
    if "token_hash" not in fixture:
        raise SystemExit("fixture: token_hash is required")
    _int(fixture["token_hash"], "fixture.token_hash")
    if fixture["token_hash"] > MASK64:
        raise SystemExit("fixture: token_hash outside u64")
    return fixture


# --------------------------------------------------------------------------- #
# dry-run synthesis
# --------------------------------------------------------------------------- #


def synth_buckets(fixture: dict[str, Any], duration_s: float,
                  bucket_s: float) -> list[dict[str, Any]]:
    template = fixture["template"]
    drift = fixture.get("drift", {})
    events = fixture.get("events", [])
    count = max(1, int(math.ceil(duration_s / bucket_s)))
    buckets: list[dict[str, Any]] = []
    for i in range(count):
        t_end = min(duration_s, (i + 1) * bucket_s)
        t_start = t_end - bucket_s
        if t_end <= 0:
            break
        tps = template["decode_tps"] * (1.0 + float(drift.get("tps_pct_per_bucket", 0.0)) * i)
        p50 = template["itl_ms_p50"] * (1.0 + float(drift.get("itl_p50_pct_per_bucket", 0.0)) * i)
        p95 = template["itl_ms_p95"] * (1.0 + float(drift.get("itl_p95_pct_per_bucket", 0.0)) * i)
        p99 = template["itl_ms_p99"] * (1.0 + float(drift.get("itl_p99_pct_per_bucket", 0.0)) * i)
        p50, p95, p99 = max(0.0, p50), max(0.0, p95), max(0.0, p99)
        p95 = max(p50, p95)
        p99 = max(p95, p99)
        wired = template["peak_wired_bytes"] * (1.0 + float(drift.get("wired_pct_per_bucket", 0.0)) * i)
        swapouts = template["swapouts"] + int(float(drift.get("swapouts_per_bucket", 0.0)) * i)
        tokens = int(round(template["generated_tokens"]
                           * (1.0 + float(drift.get("tokens_pct_per_bucket", 0.0)) * i)))
        watts = template.get("wall_watts")
        if watts is not None:
            watts = float(watts) * (1.0 + float(drift.get("wall_watts_pct_per_bucket", 0.0)) * i)
        speed = template.get("cpu_speed_limit")
        level = template.get("thermal_level")
        pressure = template.get("pressure")
        for event in events:
            if not isinstance(event, dict):
                continue
            when = float(event.get("t_s", float(event.get("bucket", 0)) * bucket_s))
            if t_end > when:
                speed = event.get("cpu_speed_limit", speed)
                level = event.get("thermal_level", level)
                pressure = event.get("pressure", pressure)
        token = fixture["token_hash"]
        if "token_hash_change_bucket" in fixture and i >= int(fixture["token_hash_change_bucket"]):
            token = (token + 1) & MASK64
        buckets.append({
            "t_s": round(t_end, 6),
            "requests": _int(template["requests"], "template.requests"),
            "generated_tokens": max(0, tokens),
            "wall_s": round(min(bucket_s, duration_s - t_start), 6),
            "decode_tps": round(max(0.0, tps), 6),
            "itl_ms_p50": round(p50, 6),
            "itl_ms_p95": round(p95, 6),
            "itl_ms_p99": round(p99, 6),
            "peak_wired_bytes": max(0, int(wired)),
            "swapouts": max(0, swapouts),
            "wall_watts": round(max(0.0, watts), 6) if watts is not None else None,
            "token_hash": token,
            "cpu_speed_limit": speed,
            "thermal_level": level,
            "pressure": pressure,
        })
    if not buckets:
        raise SystemExit("fixture: duration produced no buckets")
    return buckets


def synth_thermal(fixture: dict[str, Any], duration_s: float,
                  interval_s: float) -> list[dict[str, Any]]:
    template = fixture["template"]
    events = fixture.get("events", [])
    samples: list[dict[str, Any]] = []
    t = 0.0
    while t < duration_s - 1e-9:
        t += interval_s
        speed = template.get("cpu_speed_limit")
        level = template.get("thermal_level")
        pressure = template.get("pressure")
        for event in events:
            if not isinstance(event, dict):
                continue
            when = float(event.get("t_s", float(event.get("bucket", 0)) * 10.0))
            if t > when:
                speed = event.get("cpu_speed_limit", speed)
                level = event.get("thermal_level", level)
                pressure = event.get("pressure", pressure)
        samples.append({
            "t_s": round(min(t, duration_s), 6),
            "phase": "soak",
            "cpu_speed_limit": speed,
            "thermal_level": level,
            "pressure": pressure,
            "note": "synthetic" if pressure is None else pressure,
            "source": "synthetic",
        })
    return samples


# --------------------------------------------------------------------------- #
# runner backend
# --------------------------------------------------------------------------- #


class RunnerError(RuntimeError):
    pass


class ThermalSampler:
    """1 Hz pmset/sysctl sampling while the child owns the model."""

    def __init__(self, interval_s: float) -> None:
        self.interval_s = max(0.05, interval_s)
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = 0.0

    def start(self) -> None:
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            probe = read_thermal()
            self.samples.append({
                "t_s": round(time.monotonic() - self._start, 6),
                "phase": "soak",
                "cpu_speed_limit": probe["cpu_speed_limit"],
                "thermal_level": probe["thermal_level"],
                "pressure": probe["pressure"],
                "note": probe["note"],
                "source": probe["source"],
            })

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.samples


class RunnerClient:
    """Newline-delimited JSON child; stdout is protocol-only.

    A reader thread drains stdout into a queue. ``select`` on a text-mode
    pipe is unsafe: read-ahead can buffer several lines in user space while
    the fd itself is quiet, which deadlocks a burst of bucket messages.
    """

    def __init__(self, cmd: str, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        self._stderr = tempfile.TemporaryFile(mode="w+")
        self.proc = subprocess.Popen(
            cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._stderr, text=True, bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        self._serial = 0

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)

    def _stderr_tail(self) -> str:
        try:
            self._stderr.flush()
            self._stderr.seek(0)
            return self._stderr.read()[-2000:]
        except Exception:
            return ""

    def send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def read(self) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty as exc:
            raise RunnerError(f"runner timeout after {self.timeout_s:g}s") from exc
        if line is None:
            raise RunnerError(f"runner exited: {self._stderr_tail().strip()}")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RunnerError(f"runner non-JSON stdout: {line.rstrip()!r}") from exc
        if not isinstance(message, dict):
            raise RunnerError("runner message is not an object")
        if message.get("type") == "error":
            raise RunnerError(
                f"runner error id={message.get('id')}: {message.get('message')}"
            )
        return message

    def call(self, message: dict[str, Any], want: str) -> dict[str, Any]:
        self._serial += 1
        message = dict(message)
        message["id"] = self._serial
        self.send(message)
        reply = self.read()
        if reply.get("type") != want:
            raise RunnerError(f"wanted {want!r}, got {reply.get('type')!r}")
        if reply.get("id") != self._serial:
            raise RunnerError(f"reply id {reply.get('id')!r} != {self._serial}")
        return reply

    def close(self) -> None:
        try:
            self.send({"type": "shutdown"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        finally:
            try:
                self._stderr.close()
            except Exception:
                pass


def _bucket_from_message(message: dict[str, Any], index: int) -> dict[str, Any]:
    def need(key: str) -> Any:
        if key not in message:
            raise RunnerError(f"bucket[{index}]: missing {key}")
        return message[key]

    itl = message.get("itl_ms")
    if not isinstance(itl, dict):
        itl = {}
    p50 = float(itl["p50"] if "p50" in itl else need("itl_ms_p50"))
    p95 = float(itl["p95"] if "p95" in itl else need("itl_ms_p95"))
    p99 = float(itl["p99"] if "p99" in itl else need("itl_ms_p99"))
    if not (0 <= p50 <= p95 <= p99):
        raise RunnerError(f"bucket[{index}]: ITL percentiles not ordered")
    thermal = message.get("thermal")
    if not isinstance(thermal, dict):
        thermal = {}
    return {
        "t_s": float(need("t_s")),
        "requests": int(need("requests")),
        "generated_tokens": int(need("generated_tokens")),
        "wall_s": float(need("wall_s")),
        "decode_tps": float(need("decode_tps")),
        "itl_ms_p50": p50,
        "itl_ms_p95": p95,
        "itl_ms_p99": p99,
        "peak_wired_bytes": int(need("peak_wired_bytes")),
        "swapouts": int(need("swapouts")),
        "wall_watts": (float(message["wall_watts"])
                       if message.get("wall_watts") is not None else None),
        "token_hash": int(need("token_hash")),
        "cpu_speed_limit": thermal.get("cpu_speed_limit"),
        "thermal_level": thermal.get("thermal_level"),
        "pressure": thermal.get("pressure"),
    }


def collect_runner(args: argparse.Namespace,
                   limits: dict[str, int | None]) -> tuple[list[dict[str, Any]],
                                                    list[dict[str, Any]],
                                                    list[dict[str, Any]],
                                                    dict[str, Any]]:
    client = RunnerClient(args.runner_cmd, args.runner_timeout_s)
    sampler = ThermalSampler(args.interval_s)
    try:
        ready = client.call({
            "type": "hello",
            "protocol": SCHEMA_VERSION,
            "limits": limits,
            "config": {"workload": args.workload, "concurrency": args.concurrency,
                       "duration_s": args.duration_s, "warmup_s": args.warmup_s,
                       "bucket_s": args.bucket_s, "interval_s": args.interval_s},
        }, "ready")
        info = {
            "backend": ready.get("backend", "runner"),
            "model": ready.get("model"),
            "model_sha256": ready.get("model_sha256"),
            "mlx_version": ready.get("mlx_version"),
            "runner_cmd": args.runner_cmd,
            "limits_applied": bool(ready.get("limits_applied")),
            "limits_source": "runner-hello",
        }
        sampler.start()
        serial = client._serial + 1
        client._serial = serial
        client.send({
            "type": "soak",
            "id": serial,
            "duration_s": args.duration_s,
            "warmup_s": args.warmup_s,
            "interval_s": args.interval_s,
            "bucket_s": args.bucket_s,
            "concurrency": args.concurrency,
            "workload": args.workload,
            "max_tokens": args.max_tokens,
            "prompt_tokens": args.prompt_tokens,
            "prompt": args.prompt,
            "temperature": args.temperature,
            "seed": args.seed,
        })
        buckets: list[dict[str, Any]] = []
        thermal: list[dict[str, Any]] = []
        while True:
            message = client.read()
            kind = message.get("type")
            if message.get("id") != serial:
                raise RunnerError(f"soak message id {message.get('id')!r} != {serial}")
            if kind == "bucket":
                bucket = _bucket_from_message(message, len(buckets))
                buckets.append(bucket)
                for sample in message.get("thermal_samples", []) or []:
                    thermal.append({
                        "t_s": float(sample["t_s"]),
                        "phase": "soak",
                        "cpu_speed_limit": sample.get("cpu_speed_limit"),
                        "thermal_level": sample.get("thermal_level"),
                        "pressure": sample.get("pressure"),
                        "note": sample.get("note"),
                        "source": sample.get("source", "runner"),
                    })
            elif kind == "done":
                break
            else:
                raise RunnerError(f"unexpected soak message {kind!r}")
        if not buckets:
            raise RunnerError("runner produced no buckets")
        harness_thermal = sampler.stop()
        return buckets, thermal, harness_thermal, info
    finally:
        sampler.stop()
        client.close()


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #


def thermal_invalid(sample: dict[str, Any], min_speed_limit: int,
                    serious_level: int) -> str | None:
    speed = sample.get("cpu_speed_limit")
    if isinstance(speed, (int, float)) and speed < min_speed_limit:
        return f"CPU_Speed_Limit {speed} < {min_speed_limit}"
    level = sample.get("thermal_level")
    if isinstance(level, (int, float)) and level >= serious_level:
        return f"thermal_level {level} >= {serious_level}"
    pressure = sample.get("pressure")
    if isinstance(pressure, str) and pressure.lower() in ("serious", "critical"):
        return f"thermal pressure {pressure}"
    return None


def _median_or_none(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def score(args: argparse.Namespace, buckets: list[dict[str, Any]],
          thermal: list[dict[str, Any]], before: dict[str, int],
          after: dict[str, int], info: dict[str, Any],
          limits: dict[str, int | None], simulated: bool,
          mode: str, power_source: str | None) -> dict[str, Any]:
    tps = [float(b["decode_tps"]) for b in buckets]
    p99s = [float(b["itl_ms_p99"]) for b in buckets]
    p50s = [float(b["itl_ms_p50"]) for b in buckets]
    p95s = [float(b["itl_ms_p95"]) for b in buckets]
    generated = sum(int(b["generated_tokens"]) for b in buckets)
    requests = sum(int(b["requests"]) for b in buckets)
    wall_s = sum(float(b["wall_s"]) for b in buckets)

    window = max(1, int(round(60.0 / max(args.bucket_s, 1e-9))))
    if len(p99s) >= 2 * window:
        first_p99 = statistics.median(p99s[:window])
        last_p99 = statistics.median(p99s[-window:])
    elif len(p99s) >= 2:
        split = max(1, len(p99s) // 2)
        first_p99 = statistics.median(p99s[:split])
        last_p99 = statistics.median(p99s[split:])
    else:
        first_p99 = last_p99 = p99s[0]
    decay = last_p99 / first_p99 if first_p99 > 0 else None

    first_wired = int(buckets[0]["peak_wired_bytes"])
    last_wired = int(buckets[-1]["peak_wired_bytes"])
    peak_wired = max(int(b["peak_wired_bytes"]) for b in buckets)
    wired_growth = (
        (last_wired - first_wired) / first_wired * 100.0 if first_wired > 0 else 0.0
    )

    swapouts_delta = int(after["swapouts"]) - int(before["swapouts"])
    swap_used_delta = int(after["swap_used_bytes"]) - int(before["swap_used_bytes"])
    per_bucket_swap_ok = all(
        int(b["swapouts"]) <= int(buckets[0]["swapouts"]) for b in buckets
    )
    swap_ok = swapouts_delta == 0 and swap_used_delta <= 0 and per_bucket_swap_ok

    hashes = [int(b["token_hash"]) for b in buckets]
    unique_hashes = sorted(set(hashes))
    hash_stable = len(unique_hashes) == 1

    watts = [b.get("wall_watts") for b in buckets]
    sampled_energy = all(isinstance(w, (int, float)) for w in watts)
    wall_joules = (
        sum(float(w) * float(b["wall_s"]) for w, b in zip(watts, buckets))
        if sampled_energy else None
    )
    j_per_token = (wall_joules / generated) if wall_joules is not None and generated else None
    comparable_to_b1 = args.workload == "dependent_chain" and args.concurrency == 1
    energy_ok = sampled_energy and j_per_token is not None and j_per_token > 0
    if not args.require_energy:
        energy_ok = True

    invalid_events: list[dict[str, Any]] = []
    for sample in thermal:
        reason = thermal_invalid(sample, args.min_speed_limit, args.thermal_serious_level)
        if reason:
            invalid_events.append({**sample, "reason": reason})
    thermal_ok = not invalid_events

    if len(tps) >= 4:
        edge = max(1, len(tps) // 4)
        head = statistics.median(tps[:edge])
        tail = statistics.median(tps[-edge:])
        retention = round(tail / head * 100.0, 3) if head > 0 else None
    else:
        retention = None

    final_median = statistics.median(tps)
    settle_s = None
    for i, value in enumerate(tps):
        if all(v >= 0.95 * final_median for v in tps[i:]):
            settle_s = float(buckets[i]["t_s"])
            break

    expected_buckets = max(1, int(math.ceil(args.duration_s / args.bucket_s)))
    complete = len(buckets) == expected_buckets and all(
        int(b["generated_tokens"]) > 0 for b in buckets
    )

    assertions: list[dict[str, Any]] = [
        {"name": "zero_swap", "ok": swap_ok,
         "detail": f"swapouts_delta={swapouts_delta} "
                   f"swap_used_delta={swap_used_delta} per_bucket_ok={per_bucket_swap_ok}"},
        {"name": "wired_growth_le_2pct", "ok": wired_growth <= 2.0 + 1e-9,
         "detail": f"{wired_growth:+.3f}% over {wall_s:.0f}s "
                   f"({first_wired} -> {last_wired} bytes)"},
        {"name": "thermal_valid", "ok": thermal_ok,
         "detail": (f"{len(invalid_events)} invalid event(s)"
                    if invalid_events else
                    f"{len(thermal)} samples, no speed-limit/thermal event")},
        {"name": "itl_p99_no_decay",
         "ok": decay is not None and decay <= 1.2 + 1e-9,
         "detail": (f"last/first minute p99 ratio={decay:.4f}"
                    if decay is not None else "no p99 data")},
        {"name": "token_hash_stable", "ok": hash_stable,
         "detail": f"{len(unique_hashes)} unique hash(es) over {len(hashes)} buckets"},
        {"name": "wall_energy_measured", "ok": energy_ok,
         "detail": (f"{j_per_token:.6f} J/token from {power_source or 'unknown'}"
                    if j_per_token is not None else "wall energy unavailable")},
        {"name": "bucket_completeness", "ok": complete,
         "detail": f"{len(buckets)}/{expected_buckets} buckets, "
                   f"{generated} tokens"},
        {"name": "finite_metrics", "ok": finite(buckets), "detail": "no NaN/Inf"},
    ]

    env = env_block(args, info, limits, simulated, before)
    gate = (not simulated) and env["quiet_host"] and env["limits_applied"]
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "simulated": bool(simulated),
        "gate": bool(gate),
        "ok": all(item["ok"] for item in assertions),
        "env": env,
        "config": {
            "duration_s": args.duration_s,
            "warmup_s": args.warmup_s,
            "interval_s": args.interval_s,
            "bucket_s": args.bucket_s,
            "concurrency": args.concurrency,
            "workload": args.workload,
            "max_tokens": args.max_tokens,
            "prompt_tokens": args.prompt_tokens,
            "temperature": args.temperature,
            "seed": args.seed,
            "swap_gate": True,
            "min_speed_limit": args.min_speed_limit,
            "thermal_serious_level": args.thermal_serious_level,
            "require_energy": bool(args.require_energy),
            "max_mb_per_buffer": args.max_mb_per_buffer,
            "runner_timeout_s": args.runner_timeout_s,
            "prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
        },
        "swap": {
            "before": {k: int(before[k]) for k in
                       ("swapouts", "swap_used_bytes", "wired_bytes")},
            "after": {k: int(after[k]) for k in
                      ("swapouts", "swap_used_bytes", "wired_bytes")},
            "swapouts_delta": int(swapouts_delta),
            "swap_used_bytes_delta": int(swap_used_delta),
            "ok": bool(swap_ok),
            "source": "synthetic" if simulated else "vm_stat",
        },
        "energy": {
            "source": power_source if sampled_energy else None,
            "wall_joules": round(wall_joules, 6) if wall_joules is not None else None,
            "generated_tokens": generated,
            "j_per_token": round(j_per_token, 9) if j_per_token is not None else None,
            "j_per_1k_tokens": (round(j_per_token * 1000.0, 6)
                                if j_per_token is not None else None),
            "comparable_to_b1": bool(comparable_to_b1),
            "note": ("B=1 wall energy" if comparable_to_b1
                     else "batch energy; not comparable to B=1 wall J/token"),
            "sampled": bool(sampled_energy),
            "ok": bool(energy_ok),
        },
        "thermal": {
            "samples": thermal,
            "invalid_events": invalid_events,
            "valid": bool(thermal_ok),
            "peak_wired_bytes": int(peak_wired),
            "source": "synthetic" if simulated else "pmset",
        },
        "samples": buckets,
        "metrics": {
            "wall_s": round(wall_s, 6),
            "requests": requests,
            "generated_tokens": generated,
            "decode_tps": summary_stats(tps),
            "itl_ms": {
                "p50": round(statistics.median(p50s), 6),
                "p95": round(percentile(p95s, 95.0), 6),
                "p99": round(max(p99s), 6),
                "max": round(max(p99s), 6),
            },
            "itl_p99_first_min_ms": round(first_p99, 6),
            "itl_p99_last_min_ms": round(last_p99, 6),
            "itl_p99_decay_ratio": round(decay, 6) if decay is not None else None,
            "peak_wired_bytes": int(peak_wired),
            "wired_growth_pct": round(wired_growth, 6),
            "swapouts_delta": int(swapouts_delta),
            "swap_used_bytes_delta": int(swap_used_delta),
            "retention_pct": retention,
            "time_to_settle_s": settle_s,
            "token_hash": hashes[0],
            "token_hash_stable": bool(hash_stable),
            "token_hashes": hashes,
        },
        "assertions": assertions,
    }
    return report


# --------------------------------------------------------------------------- #
# report validation
# --------------------------------------------------------------------------- #


def validate_report(report: Any) -> list[str]:
    errors: list[str] = []

    def require(where: str, obj: Any, key: str, kind: type | tuple[type, ...],
                nullable: bool = False) -> None:
        if not isinstance(obj, dict):
            errors.append(f"{where}: expected object")
            return
        if key not in obj:
            errors.append(f"{where}: missing {key!r}")
            return
        value = obj[key]
        if value is None and nullable:
            return
        if not isinstance(value, kind):
            errors.append(f"{where}.{key}: expected {kind}, got {type(value).__name__}")

    if not isinstance(report, dict):
        return ["report: expected object"]
    for key, kind in (
        ("schema", str), ("generated_at", str), ("mode", str),
        ("simulated", bool), ("gate", bool), ("ok", bool), ("env", dict),
        ("config", dict), ("swap", dict), ("energy", dict), ("thermal", dict),
        ("samples", list), ("metrics", dict), ("assertions", list),
    ):
        require("report", report, key, kind)
    if errors:
        return errors
    if report["schema"] != SCHEMA_VERSION:
        errors.append(f"report.schema: {report['schema']!r} != {SCHEMA_VERSION!r}")
    if report["mode"] not in ("dry-run", "runner"):
        errors.append(f"report.mode: bad {report['mode']!r}")

    for key, kind in (
        ("python", str), ("platform", str), ("machine", str), ("cpu", str),
        ("physical_memory_bytes", int), ("max_mb_per_buffer", int),
        ("limits_applied", bool), ("limits_source", str), ("quiet_host", bool),
        ("swapouts_before", int), ("swap_used_bytes_before", int),
    ):
        require("report.env", report["env"], key, kind)

    config = report["config"]
    for key, kind in (
        ("duration_s", (int, float)), ("warmup_s", (int, float)),
        ("interval_s", (int, float)), ("bucket_s", (int, float)),
        ("concurrency", int), ("workload", str), ("max_tokens", int),
        ("prompt_tokens", int), ("temperature", (int, float)), ("seed", int),
        ("swap_gate", bool), ("min_speed_limit", int),
        ("thermal_serious_level", int), ("require_energy", bool),
        ("max_mb_per_buffer", int), ("runner_timeout_s", (int, float)),
        ("prompt_sha256", str),
    ):
        require("report.config", config, key, kind)
    if config.get("workload") not in ("queue_batched", "dependent_chain"):
        errors.append(f"report.config.workload: bad {config.get('workload')!r}")
    if isinstance(config.get("duration_s"), (int, float)) and config["duration_s"] <= 0:
        errors.append("report.config.duration_s: must be > 0")
    if isinstance(config.get("bucket_s"), (int, float)) and config["bucket_s"] <= 0:
        errors.append("report.config.bucket_s: must be > 0")

    for block in ("swap", "energy"):
        for key in ("before", "after") if block == "swap" else ():
            if isinstance(report[block].get(key), dict):
                for field in ("swapouts", "swap_used_bytes", "wired_bytes"):
                    require(f"report.{block}.{key}", report[block][key], field, int)
    for key, kind in (("swapouts_delta", int), ("swap_used_bytes_delta", int),
                      ("ok", bool), ("source", str)):
        require("report.swap", report["swap"], key, kind)

    for key, kind in (
        ("source", str), ("wall_joules", (int, float)), ("generated_tokens", int),
        ("j_per_token", (int, float)), ("j_per_1k_tokens", (int, float)),
        ("comparable_to_b1", bool), ("note", str), ("sampled", bool),
        ("ok", bool),
    ):
        require("report.energy", report["energy"], key, kind,
                nullable=key in ("source", "wall_joules", "j_per_token",
                                 "j_per_1k_tokens"))
    if report["energy"].get("sampled") != (
        report["energy"].get("wall_joules") is not None
    ):
        errors.append("report.energy.sampled: inconsistent with wall_joules")

    for key, kind in (("samples", list), ("invalid_events", list),
                      ("valid", bool), ("peak_wired_bytes", int),
                      ("source", str)):
        require("report.thermal", report["thermal"], key, kind)
    for i, sample in enumerate(report["thermal"].get("samples") or []):
        where = f"report.thermal.samples[{i}]"
        for key, kind in (("t_s", (int, float)), ("phase", str),
                          ("cpu_speed_limit", int), ("thermal_level", int),
                          ("pressure", str), ("note", str), ("source", str)):
            require(where, sample, key, kind,
                    nullable=key in ("cpu_speed_limit", "thermal_level",
                                     "pressure", "note"))
    if report["thermal"].get("valid") != (not report["thermal"].get("invalid_events")):
        errors.append("report.thermal.valid: does not match invalid_events")

    if not report["samples"]:
        errors.append("report.samples: empty")
    for i, bucket in enumerate(report["samples"]):
        where = f"report.samples[{i}]"
        for key, kind in (
            ("t_s", (int, float)), ("requests", int), ("generated_tokens", int),
            ("wall_s", (int, float)), ("decode_tps", (int, float)),
            ("itl_ms_p50", (int, float)), ("itl_ms_p95", (int, float)),
            ("itl_ms_p99", (int, float)), ("peak_wired_bytes", int),
            ("swapouts", int), ("wall_watts", (int, float)),
            ("token_hash", int), ("cpu_speed_limit", int),
            ("thermal_level", int), ("pressure", str),
        ):
            require(where, bucket, key, kind,
                    nullable=key in ("wall_watts", "cpu_speed_limit",
                                     "thermal_level", "pressure"))
        if isinstance(bucket, dict):
            if not (bucket.get("itl_ms_p50", 0) <= bucket.get("itl_ms_p95", 0)
                    <= bucket.get("itl_ms_p99", 0)):
                errors.append(f"{where}: ITL percentiles not ordered")
            if isinstance(bucket.get("token_hash"), int) and not (
                0 <= bucket["token_hash"] <= MASK64
            ):
                errors.append(f"{where}.token_hash: outside u64")
            if isinstance(bucket.get("wall_s"), (int, float)) and bucket["wall_s"] <= 0:
                errors.append(f"{where}.wall_s: must be > 0")

    metrics = report["metrics"]
    for key, kind in (
        ("wall_s", (int, float)), ("requests", int), ("generated_tokens", int),
        ("decode_tps", dict), ("itl_ms", dict),
        ("itl_p99_first_min_ms", (int, float)),
        ("itl_p99_last_min_ms", (int, float)),
        ("itl_p99_decay_ratio", (int, float)), ("peak_wired_bytes", int),
        ("wired_growth_pct", (int, float)), ("swapouts_delta", int),
        ("swap_used_bytes_delta", int), ("retention_pct", (int, float)),
        ("time_to_settle_s", (int, float)), ("token_hash", int),
        ("token_hash_stable", bool), ("token_hashes", list),
    ):
        require("report.metrics", metrics, key, kind,
                nullable=key in ("itl_p99_decay_ratio", "retention_pct",
                                 "time_to_settle_s"))
    if isinstance(metrics.get("decode_tps"), dict):
        for key in ("n", "mean", "median", "p50", "p95", "p99", "min", "max", "sd"):
            require("report.metrics.decode_tps", metrics["decode_tps"], key,
                    (int, float))
    if isinstance(metrics.get("itl_ms"), dict):
        for key in ("p50", "p95", "p99", "max"):
            require("report.metrics.itl_ms", metrics["itl_ms"], key, (int, float))
        p50, p95, p99 = (metrics["itl_ms"].get(k) for k in ("p50", "p95", "p99"))
        if None not in (p50, p95, p99) and not (p50 <= p95 <= p99):
            errors.append("report.metrics.itl_ms: percentiles not ordered")

    for i, assertion in enumerate(report["assertions"]):
        where = f"report.assertions[{i}]"
        require(where, assertion, "name", str)
        require(where, assertion, "ok", bool)
        require(where, assertion, "detail", str)
    if report.get("ok") != all(
        item.get("ok") for item in report["assertions"] if isinstance(item, dict)
    ):
        errors.append("report.ok: does not match assertions")
    if not finite(report):
        errors.append("report: NaN or Inf present")
    return errors


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Soak: 10-minute sustained run, wall J/token, p99, thermal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="synthesise from a fixture; no sleeps, no model")
    mode.add_argument("--runner-cmd",
                      help="model-owned child; newline-delimited JSON protocol")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--duration-s", type=float, default=600.0,
                        help="measured steady state (10 minutes)")
    parser.add_argument("--warmup-s", type=float, default=30.0)
    parser.add_argument("--interval-s", type=float, default=1.0,
                        help="thermal/power sampling interval")
    parser.add_argument("--bucket-s", type=float, default=10.0,
                        help="ITL/token bucket width")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--workload", choices=("queue_batched", "dependent_chain"),
                        default="queue_batched")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-speed-limit", type=int, default=100,
                        help="CPU_Speed_Limit below this invalidates the run")
    parser.add_argument("--thermal-serious-level", type=int, default=2,
                        help="thermal level at/above this invalidates the run")
    parser.add_argument("--require-energy", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="fail the gate when wall J/token is unavailable")
    parser.add_argument("--max-mb-per-buffer", type=int, default=2048)
    parser.add_argument("--cap-gb", type=float, default=None)
    parser.add_argument("--runner-timeout-s", type=float, default=7200.0)
    parser.add_argument("--out", help="write JSON here (default stdout)")
    parser.add_argument("--validate", metavar="PATH")
    parser.add_argument("--print-schema", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def log(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, file=sys.stderr)


def check_safety(args: argparse.Namespace) -> str | None:
    if os.environ.get("TACHYON_RUN_QWEN4") == "1":
        return "refusing: TACHYON_RUN_QWEN4=1 (32 GB checkpoint)"
    if args.runner_cmd and "qwen4" in args.runner_cmd.lower():
        return "refusing: runner command names qwen4 (32 GB checkpoint)"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.print_schema:
        if not SCHEMA_PATH.exists():
            print(f"missing schema file: {SCHEMA_PATH}", file=sys.stderr)
            return 2
        print(SCHEMA_PATH.read_text())
        return 0

    if args.validate:
        try:
            report = json.loads(Path(args.validate).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(json.dumps({"ok": False, "errors": [str(exc)]}))
            return 2
        errors = validate_report(report)
        assertions_ok = bool(report.get("ok")) if isinstance(report, dict) else False
        print(json.dumps({"ok": not errors, "assertions_ok": assertions_ok,
                          "errors": errors}, indent=2))
        return 0 if not errors else 1

    if not args.dry_run and not args.runner_cmd:
        print("choose --dry-run or --runner-cmd", file=sys.stderr)
        return 2
    refusal = check_safety(args)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2

    for name, value, minimum, strict in (
        ("--duration-s", args.duration_s, 0.0, True),
        ("--warmup-s", args.warmup_s, 0.0, False),
        ("--interval-s", args.interval_s, 0.0, True),
        ("--bucket-s", args.bucket_s, 0.0, True),
        ("--concurrency", args.concurrency, 1, False),
        ("--max-tokens", args.max_tokens, 1, False),
        ("--prompt-tokens", args.prompt_tokens, 1, False),
        ("--temperature", args.temperature, 0.0, False),
        ("--min-speed-limit", args.min_speed_limit, 1, False),
        ("--thermal-serious-level", args.thermal_serious_level, 1, False),
        ("--max-mb-per-buffer", args.max_mb_per_buffer, 1, False),
        ("--runner-timeout-s", args.runner_timeout_s, 0.0, True),
    ):
        if value < minimum or (strict and value <= minimum):
            print(f"{name} must be {'>' if strict else '>='} {minimum}", file=sys.stderr)
            return 2
    if args.cap_gb is not None and args.cap_gb <= 0:
        print("--cap-gb must be > 0", file=sys.stderr)
        return 2
    if args.workload == "dependent_chain" and args.concurrency != 1:
        print("--workload dependent_chain requires --concurrency 1", file=sys.stderr)
        return 2

    limits = memory_limits(args)
    if args.dry_run:
        try:
            fixture = load_fixture(Path(args.fixture))
        except SystemExit as exc:
            print(f"soak: {exc}", file=sys.stderr)
            return 2
        buckets = synth_buckets(fixture, args.duration_s, args.bucket_s)
        thermal = synth_thermal(fixture, args.duration_s, args.interval_s)
        info = {
            "backend": "fixture",
            "model": None,
            "model_sha256": None,
            "mlx_version": None,
            "runner_cmd": None,
            "limits_applied": True,
            "limits_source": "synthetic",
        }
        before = {"swapouts": 0, "swap_used_bytes": 0, "wired_bytes": 0}
        after = {
            "swapouts": int(buckets[-1]["swapouts"]),
            "swap_used_bytes": 0,
            "wired_bytes": max(int(b["peak_wired_bytes"]) for b in buckets),
        }
        mode, simulated = "dry-run", True
        power_source = fixture.get("power_source", "wall_meter")
    else:
        before = read_snapshot()
        os.environ["MLX_MAX_MB_PER_BUFFER"] = str(args.max_mb_per_buffer)
        try:
            buckets, thermal, harness_thermal, info = collect_runner(args, limits)
        except RunnerError as exc:
            print(f"soak: {exc}", file=sys.stderr)
            return 2
        after = read_snapshot()
        if not thermal:
            thermal = harness_thermal
        if not thermal:
            thermal = [{
                "t_s": b["t_s"], "phase": "soak",
                "cpu_speed_limit": b["cpu_speed_limit"],
                "thermal_level": b["thermal_level"],
                "pressure": b["pressure"], "note": None,
                "source": "runner",
            } for b in buckets]
        mode, simulated = "runner", False
        power_source = info.get("power_source", "runner")

    report = score(args, buckets, thermal, before, after, info, limits,
                   simulated, mode, power_source)
    errors = validate_report(report)
    if errors:
        print("internal schema violation:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=out.parent, prefix=out.name,
                                         suffix=".tmp", delete=False) as handle:
            handle.write(text)
            temp_name = handle.name
        os.replace(temp_name, out)
        log(f"wrote {out}", args.quiet)
    else:
        sys.stdout.write(text)

    metrics = report["metrics"]
    log(
        f"soak: mode={mode} {args.duration_s:g}s buckets={len(buckets)} "
        f"tps={metrics['decode_tps']['median']:.1f} "
        f"p99={metrics['itl_ms']['p99']:.2f}ms "
        f"retention={metrics['retention_pct']}% "
        f"j/token={report['energy']['j_per_token']} "
        f"thermal_valid={report['thermal']['valid']} "
        f"ok={report['ok']} gate={report['gate']}",
        args.quiet,
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
