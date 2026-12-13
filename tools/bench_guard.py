#!/usr/bin/env python3
"""Python binding for `tools/bench-guard.sh`, the one bench preflight.

The shell script holds every rule (busy host, memory plan, swap and GPU
sampling); this module only runs it and shapes the JSON that harnesses embed,
so Python and Rust entry points agree on the record.

A run that swapped more than 256 MiB is invalid, matching the rule in
CONTRIBUTING.md ("Performance claims"). A checked run that read no host sample
at all is invalid too: nothing was measured, so nothing can be certified.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, Sequence

SCRIPT = Path(__file__).resolve().with_name("bench-guard.sh")
SWAP_LIMIT_BYTES = 256 * 1024 * 1024


class GuardRefused(RuntimeError):
    """The preflight refused to start the bench."""


def _script() -> str:
    # TACHYON_BENCH_GUARD points at another copy of the script (or a stub in
    # tests), as it does for the Rust probes.
    return os.environ.get("TACHYON_BENCH_GUARD") or str(SCRIPT)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([_script(), *args], capture_output=True, text=True)


def _json_line(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return None


def server_ports(command: str | None, explicit: Iterable[int] = ()) -> list[int]:
    """Local ports of the servers a client-side harness measures.

    `explicit` ports come first; then every `--base-url URL` or `--url URL`
    in `command` (a runner command line) adds its port. A harness that only
    talks to a server must pass these to `check`, or the preflight refuses the
    very server under test.
    """
    ports = [int(port) for port in explicit]
    try:
        words = shlex.split(command or "")
    except ValueError:
        words = (command or "").split()
    for index, word in enumerate(words):
        value = None
        for flag in ("--base-url", "--url"):
            if word == flag and index + 1 < len(words):
                value = words[index + 1]
            elif word.startswith(flag + "="):
                value = word.split("=", 1)[1]
        if value:
            try:
                port = urllib.parse.urlparse(value).port
            except ValueError:
                port = None
            if port and port not in ports:
                ports.append(port)
    return ports


def check(plan_mb: int, force: bool = False,
          allow_pids: Sequence[int] = (), allow_ports: Sequence[int] = ()) -> dict[str, Any]:
    """Run the preflight; raise `GuardRefused` when it refuses.

    `allow_pids`/`allow_ports` name the process this bench measures (its
    server, its launcher), so a client-side bench is not blocked by the model
    it talks to.
    """
    argv = ["check", "--json", "--plan-mb", str(int(plan_mb))]
    for pid in allow_pids:
        argv += ["--allow-pid", str(int(pid))]
    for port in allow_ports:
        argv += ["--allow-port", str(int(port))]
    if force:
        argv.append("--force")
    try:
        proc = _run(*argv)
    except OSError as exc:
        raise GuardRefused(f"cannot run {SCRIPT}: {exc}") from exc
    record = _json_line(proc.stdout) or {}
    if proc.returncode != 0 or not record.get("ok"):
        reasons = record.get("refusals") or [proc.stderr.strip() or "preflight failed"]
        raise GuardRefused("; ".join(str(reason) for reason in reasons))
    return record


def sample() -> dict[str, Any]:
    """One host sample; unknown fields are None so a caller never guesses."""
    try:
        proc = _run("sample", "--json")
    except OSError:
        proc = None
    data = _json_line(proc.stdout) if proc else None
    return {
        "swapouts": (data or {}).get("swapouts"),
        "page_size": (data or {}).get("page_size"),
        "gpu_util": (data or {}).get("gpu_util"),
        "free_mb": (data or {}).get("free_mb"),
    }


def swap_invalid(delta_pages: int, page_size: int | None) -> tuple[bool, str | None]:
    """Mark a run invalid past 256 MiB of swap-outs, as CONTRIBUTING.md says."""
    delta_bytes = max(0, int(delta_pages)) * int(page_size or 4096)
    if delta_bytes > SWAP_LIMIT_BYTES:
        return True, f"swapped {delta_bytes // (1024 * 1024)} MiB"
    return False, None


class Sampler(threading.Thread):
    """Samples swap-outs and GPU utilization while a run is in flight."""

    def __init__(self, period: float = 2.0) -> None:
        super().__init__(daemon=True)
        self.period = period
        self.samples: list[dict[str, Any]] = []
        self._halt = threading.Event()
        self._t0 = time.monotonic()

    def _record(self) -> None:
        raw = sample()
        self.samples.append({
            "t_s": round(time.monotonic() - self._t0, 3),
            "swapouts": raw["swapouts"],
            "gpu_util": raw["gpu_util"],
        })

    def run(self) -> None:
        self._record()
        while not self._halt.wait(self.period):
            self._record()

    def stop(self) -> list[dict[str, Any]]:
        self._halt.set()
        self.join(timeout=2.0)
        self._record()
        return list(self.samples)


def summarize(samples: Iterable[dict[str, Any]],
              page_size: int | None) -> dict[str, Any]:
    """Swap delta, GPU utilization and the invalid flag over `samples`."""
    known = [s for s in samples if isinstance(s.get("swapouts"), int)]
    samples = [
        {"t_s": float(s.get("t_s", 0.0)), "swapouts": int(s["swapouts"]),
         "gpu_util": s.get("gpu_util")}
        for s in known
    ]
    delta = samples[-1]["swapouts"] - samples[0]["swapouts"] if samples else 0
    if not samples:
        # No readable sample means nothing was measured: a swap-free run and a
        # run whose `vm_stat` parsing failed must not both report valid.
        invalid, reason = True, "no readable host samples"
    else:
        invalid, reason = swap_invalid(delta, page_size)
    gpu = [float(s["gpu_util"]) for s in samples
           if isinstance(s.get("gpu_util"), (int, float))]
    gpu.sort()
    return {
        "samples": samples,
        "swapouts_delta": int(delta),
        "swapout_bytes": int(max(0, delta) * int(page_size or 4096)),
        "gpu_util_p50": gpu[len(gpu) // 2] if gpu else None,
        "gpu_util_max": gpu[-1] if gpu else None,
        "invalid": invalid,
        "invalid_reason": reason,
    }


def record(checked: bool, preflight: dict[str, Any] | None = None,
           samples: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """The `guard` block every benchmark report embeds.

    Dry runs pass `checked=False`: nothing is sampled and the block says so.
    """
    out: dict[str, Any] = {
        "checked": bool(checked),
        "forced": False,
        "plan_mb": 0,
        "free_mb": None,
        "busy": None,
        "refusals": [],
        "samples": [],
        "swapouts_delta": 0,
        "swapout_bytes": 0,
        "gpu_util_p50": None,
        "gpu_util_max": None,
        "invalid": False,
        "invalid_reason": None,
    }
    if checked:
        preflight = preflight or {}
        out.update({
            "forced": bool(preflight.get("forced", False)),
            "plan_mb": int(preflight.get("plan_mb") or 0),
            "free_mb": preflight.get("free_mb"),
            "busy": preflight.get("busy"),
            "refusals": [str(reason) for reason in preflight.get("refusals") or []],
        })
        out.update(summarize(samples, preflight.get("page_size")))
    return out
