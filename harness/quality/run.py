#!/usr/bin/env python3
"""Quality gate harness (KLD @16/32/64k, RULER, GSM8K/C-Eval smoke).

Emits one ``tachyon-quality/1`` report (``schema.json``). Two backends:

* ``--dry-run`` replays a fixture (default ``fixtures/dryrun.json``) and never
  imports MLX or touches a checkpoint.
* ``--runner-cmd`` starts one long-lived child that owns the model and streams
  newline-delimited JSON measurements. The harness scores them.

Safety: no model path is accepted here. ``--runner-cmd`` is refused when
``TACHYON_RUN_QWEN4=1`` or when it names ``qwen4``; the 32 GB checkpoint is
never loaded by this harness. A real run is a gate only on a quiet host
(``gate`` in the report), never in dry-run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import queue
import re
import statistics
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "tachyon-quality/1"
SCHEMA_PATH = Path(__file__).resolve().with_name("schema.json")
FIXTURE_DIR = Path(__file__).resolve().with_name("fixtures")
DEFAULT_FIXTURE = FIXTURE_DIR / "dryrun.json"
MASK64 = (1 << 64) - 1
DEFAULT_CONTEXTS = (16384, 32768, 65536)
RULER_TASKS_FULL = (
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe",
    "qa_1", "qa_2",
)
RULER_TASKS_SMOKE = (
    "niah_single_1", "niah_multikey_1", "niah_multivalue", "vt", "qa_1",
)
DEFAULT_TASKS = ("gsm8k", "ceval")
TASK_SHOTS = {"gsm8k": 8, "ceval": 5}


# --------------------------------------------------------------------------- #
# primitives shared with rust/tachyon-bench
# --------------------------------------------------------------------------- #


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile, ties-to-even index (Rust ``percentile``)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    p = min(100.0, max(0.0, p))
    index = int(round((len(ordered) - 1) * p / 100.0))
    return ordered[index]


def summary_stats(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "min": 0.0,
                "max": 0.0, "sd": 0.0, "ci95": 0.0}
    mean = statistics.fmean(clean)
    sd = statistics.stdev(clean) if n >= 2 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "median": round(statistics.median(clean), 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
        "sd": round(sd, 6),
        "ci95": round(ci95, 6),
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


def swap_state() -> tuple[int, int]:
    """(swapouts, swap_used_bytes) from vm_stat/sysctl; (0, 0) on failure."""
    swapouts = 0
    out = _run_quiet(["vm_stat"])
    if out:
        for line in out.splitlines():
            if "Swapouts" in line:
                digits = "".join(ch for ch in line.split(":")[-1] if ch.isdigit())
                if digits:
                    swapouts = int(digits)
                break
    used = 0
    out = _run_quiet(["sysctl", "-n", "vm.swapusage"])
    if out:
        import re
        match = re.search(r"used\s*=\s*([\d.]+)\s*([MG])", out)
        if match:
            used = int(float(match.group(1)) * (1e9 if match.group(2) == "G" else 1e6))
    return swapouts, used


def memory_limits(args: argparse.Namespace) -> dict[str, int | None]:
    ram = physical_memory_bytes()
    cap_gb = args.cap_gb
    if cap_gb is not None:
        memory = int(cap_gb * 1e9)
        cache = int(cap_gb * 0.10 * 1e9)
        wired = int(cap_gb * 0.85 * 1e9)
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
              limits: dict[str, int | None], simulated: bool) -> dict[str, Any]:
    if simulated:
        swapouts_before, swap_used_before = 0, 0
        quiet = True
    else:
        swapouts_before, swap_used_before = swap_state()
        quiet = swap_used_before == 0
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
        "quiet_host": bool(quiet),
        "swapouts_before": int(swapouts_before),
        "swap_used_bytes_before": int(swap_used_before),
    }


# --------------------------------------------------------------------------- #
# fixture / baseline loading
# --------------------------------------------------------------------------- #


def load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{what}: cannot read {path}: {exc}") from exc


def _number_list(value: Any, where: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise SystemExit(f"{where}: expected a non-empty list")
    out: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise SystemExit(f"{where}: non-numeric sample {item!r}")
        number = float(item)
        if not math.isfinite(number) or number < 0:
            raise SystemExit(f"{where}: invalid KLD sample {item!r}")
        out.append(number)
    return out


def load_fixture(path: Path, contexts: Sequence[int], tasks: Sequence[str],
                 ruler_tasks: Sequence[str]) -> dict[str, Any]:
    fixture = load_json(path, "fixture")
    if not isinstance(fixture, dict) or fixture.get("schema") != "tachyon-quality-fixture/1":
        raise SystemExit(f"fixture: schema must be tachyon-quality-fixture/1")
    kld = fixture.get("kld")
    ruler = fixture.get("ruler")
    task_data = fixture.get("tasks")
    if not isinstance(kld, dict) or not isinstance(ruler, dict) or not isinstance(task_data, dict):
        raise SystemExit("fixture: kld/ruler/tasks blocks are required")
    for ctx in contexts:
        key = str(ctx)
        if key not in kld or "samples" not in kld[key]:
            raise SystemExit(f"fixture: kld.{key}.samples is required")
        _number_list(kld[key]["samples"], f"fixture.kld.{key}.samples")
        if key not in ruler or not isinstance(ruler[key], dict):
            raise SystemExit(f"fixture: ruler.{key} is required")
        for task in ruler_tasks:
            score = ruler[key].get(task)
            if not isinstance(score, (int, float)) or not (0.0 <= float(score) <= 1.0):
                raise SystemExit(f"fixture: ruler.{key}.{task} must be 0..1")
    for task in tasks:
        block = task_data.get(task)
        if not isinstance(block, dict):
            raise SystemExit(f"fixture: tasks.{task} is required")
        if "score" not in block and "correct" not in block:
            raise SystemExit(f"fixture: tasks.{task}.score or .correct is required")
    hashes = fixture.get("token_hashes", [])
    if hashes and (not isinstance(hashes, list) or not all(
        isinstance(h, int) and 0 <= h <= MASK64 for h in hashes
    )):
        raise SystemExit("fixture: token_hashes must be u64 integers")
    return fixture


def baseline_from_report(report: dict[str, Any]) -> dict[str, Any]:
    ruler: dict[str, dict[str, float]] = {}
    for block in report.get("ruler", {}).get("contexts", []):
        ruler[str(block["context_tokens"])] = {
            task["task"]: float(task["accuracy"]) for task in block.get("tasks", [])
        }
    tasks = {
        name: {"score": float(block["score"])}
        for name, block in report.get("tasks", {}).items()
        if isinstance(block, dict) and "score" in block
    }
    return {"ruler": ruler, "tasks": tasks}


def load_baseline(args: argparse.Namespace, fixture: dict[str, Any] | None) -> dict[str, Any]:
    if args.baseline:
        raw = load_json(Path(args.baseline), "baseline")
        if not isinstance(raw, dict):
            raise SystemExit("baseline: expected an object")
        if raw.get("schema") == SCHEMA_VERSION:
            return baseline_from_report(raw)
        return {"ruler": raw.get("ruler", {}), "tasks": raw.get("tasks", {})}
    if fixture is not None:
        base = fixture.get("baseline", {})
        if isinstance(base, dict):
            return {"ruler": base.get("ruler", {}), "tasks": base.get("tasks", {})}
    return {"ruler": {}, "tasks": {}}


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #


def kld_threshold(context_tokens: int, threshold_64k: float) -> float:
    """KV drift grows ~linearly with context (2x per doubling): scale from 64k."""
    return threshold_64k * (context_tokens / 65536.0)


def score_kld(context_tokens: int, samples: Sequence[float],
              threshold_64k: float) -> dict[str, Any]:
    stats = summary_stats(samples)
    threshold = kld_threshold(context_tokens, threshold_64k)
    ok = stats["mean"] <= threshold + 1e-12
    return {
        "context_tokens": context_tokens,
        "n": stats["n"],
        "mean": stats["mean"],
        "median": stats["median"],
        "max": stats["max"],
        "sd": stats["sd"],
        "ci95": stats["ci95"],
        "p95": round(percentile(samples, 95.0), 6),
        "threshold": round(threshold, 6),
        "ok": bool(ok),
    }


def score_ruler_context(context_tokens: int, scores: dict[str, float],
                        baseline: dict[str, float], tasks: Sequence[str],
                        max_drop_points: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        accuracy = float(scores[task])
        base = baseline.get(task)
        drop = None
        ok = True
        if isinstance(base, (int, float)):
            drop = round((float(base) - accuracy) * 100.0, 4)
            ok = drop <= max_drop_points + 1e-9
        rows.append({
            "task": task,
            "accuracy": round(accuracy, 6),
            "baseline": round(float(base), 6) if isinstance(base, (int, float)) else None,
            "drop_points": drop,
            "ok": bool(ok),
        })
    aggregate = sum(float(scores[t]) for t in tasks) / len(tasks)
    comparable = [t for t in tasks if t in baseline]
    baseline_aggregate = (
        sum(float(baseline[t]) for t in comparable) / len(comparable)
        if comparable else None
    )
    drop = (
        round((baseline_aggregate - aggregate) * 100.0, 4)
        if baseline_aggregate is not None else None
    )
    return {
        "context_tokens": context_tokens,
        "n": len(tasks),
        "tasks": rows,
        "aggregate": round(aggregate, 6),
        "baseline_aggregate": round(baseline_aggregate, 6) if baseline_aggregate is not None else None,
        "drop_points": drop,
        "ok": all(row["ok"] for row in rows),
    }


def score_task(name: str, data: dict[str, Any], baseline: dict[str, Any] | None,
               max_drop_points: float) -> dict[str, Any]:
    n = int(data.get("n", 0))
    correct = int(data.get("correct", 0))
    if "score" in data:
        score = float(data["score"])
    elif n:
        score = correct / n
    else:
        raise SystemExit(f"task {name}: no score")
    if not (0.0 <= score <= 1.0):
        raise SystemExit(f"task {name}: score outside 0..1")
    base = None
    if isinstance(baseline, dict) and isinstance(baseline.get("score"), (int, float)):
        base = float(baseline["score"])
    drop = round((base - score) * 100.0, 4) if base is not None else None
    ok = True if drop is None else drop <= max_drop_points + 1e-9
    return {
        "name": name,
        "n": n,
        "correct": correct,
        "score": round(score, 6),
        "baseline": round(base, 6) if base is not None else None,
        "drop_points": drop,
        "ok": bool(ok),
    }


def _fmt_drop(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}pt"


def evaluator_config(args: argparse.Namespace, contexts: Sequence[int],
                     ruler_tasks: Sequence[str]) -> dict[str, Any]:
    effective_threshold = (
        args.kld_q4_threshold_64k if args.kv_quant == "q4" else args.kld_threshold_64k
    )
    return {
        "contexts": list(contexts),
        "kld_samples": args.kld_samples,
        "kld_threshold_64k": effective_threshold,
        "kv_quant": args.kv_quant,
        "quant": args.quant,
        "ruler_tasks": list(ruler_tasks),
        "ruler_n": args.ruler_n,
        "task_names": list(args.tasks),
        "task_n": args.task_n,
        "max_drop_points": args.max_drop_points,
        "task_max_drop_points": args.task_max_drop_points,
        "seed": args.seed,
        "max_mb_per_buffer": args.max_mb_per_buffer,
        "runner_timeout_s": args.runner_timeout_s,
        "suite_sha256": hashlib.sha256(json.dumps({
            "contexts": list(contexts),
            "kld_threshold_64k": effective_threshold,
            "kv_quant": args.kv_quant,
            "quant": args.quant,
            "ruler_tasks": list(ruler_tasks),
            "ruler_n": args.ruler_n,
            "task_names": list(args.tasks),
            "task_n": args.task_n,
        }, sort_keys=True).encode()).hexdigest(),
    }


def build_report(args: argparse.Namespace, mode: str, simulated: bool,
                 data: dict[str, Any], baseline: dict[str, Any],
                 info: dict[str, Any], limits: dict[str, int | None],
                 contexts: Sequence[int], ruler_tasks: Sequence[str]) -> dict[str, Any]:
    config = evaluator_config(args, contexts, ruler_tasks)
    effective_threshold = config["kld_threshold_64k"]

    kld_rows = [
        score_kld(ctx, data["kld"][str(ctx)]["samples"], effective_threshold)
        for ctx in contexts
    ]
    ruler_rows = [
        score_ruler_context(
            ctx,
            data["ruler"][str(ctx)]["scores"],
            baseline.get("ruler", {}).get(str(ctx), {}),
            ruler_tasks,
            args.max_drop_points,
        )
        for ctx in contexts
    ]
    task_rows = {
        name: score_task(name, data["tasks"][name],
                         baseline.get("tasks", {}).get(name),
                         args.task_max_drop_points)
        for name in args.tasks
    }

    hashes = [int(h) for h in data.get("token_hashes", [])]
    unique_hashes = sorted(set(hashes))
    stable = len(unique_hashes) <= 1 and bool(hashes)

    kld_ok = all(row["ok"] for row in kld_rows)
    ruler_ok = all(row["ok"] for row in ruler_rows)
    tasks_ok = all(row["ok"] for row in task_rows.values())

    assertions: list[dict[str, Any]] = [
        {
            "name": "kld_gate",
            "ok": kld_ok,
            "detail": "; ".join(
                f"{row['context_tokens'] // 1024}k mean={row['mean']:.4f} "
                f"<= {row['threshold']:.4f}" for row in kld_rows
            ),
        },
        {
            "name": "kld_q4_audit",
            "ok": kld_ok if args.kv_quant == "q4" else True,
            "detail": (
                "per-model KV-4bit audit recorded" if args.kv_quant == "q4"
                else f"not applicable (kv_quant={args.kv_quant})"
            ),
        },
        {
            "name": "ruler_no_regression",
            "ok": ruler_ok,
            "detail": "; ".join(
                f"{row['context_tokens'] // 1024}k drop={_fmt_drop(row['drop_points'])}"
                for row in ruler_rows
            ),
        },
        {
            "name": "ruler_tasks_complete",
            "ok": all(len(data["ruler"][str(ctx)]["scores"]) == len(ruler_tasks)
                      for ctx in contexts),
            "detail": f"{len(ruler_tasks)} tasks at {len(contexts)} contexts",
        },
        {
            "name": "task_no_regression",
            "ok": tasks_ok,
            "detail": "; ".join(
                f"{name}: score={row['score']:.4f} "
                f"drop={_fmt_drop(row['drop_points'])}"
                for name, row in task_rows.items()
            ),
        },
        {
            "name": "token_hash_stable",
            "ok": stable,
            "detail": f"{len(unique_hashes)} unique hash(es) over {len(hashes)} checks",
        },
        {
            "name": "finite_metrics",
            "ok": finite({"kld": kld_rows, "ruler": ruler_rows, "tasks": task_rows}),
            "detail": "no NaN/Inf",
        },
    ]

    env = env_block(args, info, limits, simulated)
    gate = (not simulated) and env["limits_applied"] and env["quiet_host"]

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "simulated": bool(simulated),
        "gate": bool(gate),
        "ok": all(item["ok"] for item in assertions),
        "env": env,
        "config": config,
        "kld": {
            "reference": "fp16-kv",
            "candidate": args.kv_quant,
            "threshold_64k": effective_threshold,
            "contexts": kld_rows,
            "ok": kld_ok,
        },
        "ruler": {
            "contexts": ruler_rows,
            "ok": ruler_ok,
        },
        "tasks": task_rows,
        "determinism": {
            "token_hashes": hashes,
            "unique": len(unique_hashes),
            "stable": stable,
            "ok": stable,
        },
        "assertions": assertions,
    }
    return report


# --------------------------------------------------------------------------- #
# dry-run collection
# --------------------------------------------------------------------------- #


def collect_dry_run(args: argparse.Namespace, fixture: dict[str, Any],
                    contexts: Sequence[int],
                    ruler_tasks: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    hashes = fixture.get("token_hashes", [0x9E3779B97F4A7C15])
    data = {
        "kld": {
            str(ctx): {"samples": _number_list(fixture["kld"][str(ctx)]["samples"],
                                               f"kld.{ctx}")}
            for ctx in contexts
        },
        "ruler": {
            str(ctx): {
                "n": args.ruler_n,
                "scores": {task: float(fixture["ruler"][str(ctx)][task])
                           for task in ruler_tasks},
            }
            for ctx in contexts
        },
        "tasks": {
            task: {
                "n": int(fixture["tasks"][task].get("n", args.task_n)),
                "correct": int(fixture["tasks"][task].get("correct", 0)),
                "score": float(fixture["tasks"][task]["score"])
                if "score" in fixture["tasks"][task] else None,
            }
            for task in args.tasks
        },
        "token_hashes": [int(h) for h in hashes],
    }
    for name, block in data["tasks"].items():
        if block["score"] is None:
            block["score"] = block["correct"] / block["n"] if block["n"] else 0.0
        if block["n"] == 0:
            block["n"] = 1
    info = {
        "backend": "fixture",
        "model": None,
        "model_sha256": None,
        "mlx_version": None,
        "runner_cmd": None,
        "limits_applied": True,
        "limits_source": "synthetic",
    }
    return data, info


# --------------------------------------------------------------------------- #
# runner backend
# --------------------------------------------------------------------------- #


class RunnerError(RuntimeError):
    pass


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


def collect_runner(args: argparse.Namespace, contexts: Sequence[int],
                   ruler_tasks: Sequence[str],
                   limits: dict[str, int | None]) -> tuple[dict[str, Any], dict[str, Any]]:
    client = RunnerClient(args.runner_cmd, args.runner_timeout_s)
    hashes: list[int] = []
    try:
        ready = client.call({
            "type": "hello",
            "protocol": SCHEMA_VERSION,
            "limits": limits,
            "config": {"contexts": list(contexts), "ruler_tasks": list(ruler_tasks),
                       "tasks": list(args.tasks), "kv_quant": args.kv_quant},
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
        data: dict[str, Any] = {"kld": {}, "ruler": {}, "tasks": {}}
        for ctx in contexts:
            reply = client.call({
                "type": "kld", "context_tokens": ctx,
                "samples": args.kld_samples, "kv_quant": args.kv_quant,
            }, "kld")
            samples = _number_list(reply.get("samples"), f"kld {ctx}")
            data["kld"][str(ctx)] = {"samples": samples}
            hashes.extend(int(h) for h in reply.get("token_hashes", []))
        for ctx in contexts:
            reply = client.call({
                "type": "ruler", "context_tokens": ctx,
                "tasks": list(ruler_tasks), "n": args.ruler_n,
            }, "ruler")
            scores = reply.get("scores")
            if not isinstance(scores, dict):
                raise RunnerError(f"ruler {ctx}: missing scores")
            missing = [t for t in ruler_tasks if t not in scores]
            if missing:
                raise RunnerError(f"ruler {ctx}: missing tasks {missing}")
            clean = {}
            for task in ruler_tasks:
                value = float(scores[task])
                if not (0.0 <= value <= 1.0):
                    raise RunnerError(f"ruler {ctx}.{task}: outside 0..1")
                clean[task] = value
            data["ruler"][str(ctx)] = {"n": int(reply.get("n", args.ruler_n)),
                                       "scores": clean}
            hashes.extend(int(h) for h in reply.get("token_hashes", []))
        for task in args.tasks:
            reply = client.call({
                "type": "task", "task": task, "n": args.task_n,
                "shots": TASK_SHOTS.get(task, 0), "temperature": 0.0,
            }, "task")
            n = int(reply.get("n", args.task_n))
            correct = int(reply.get("correct", 0))
            score = float(reply.get("score", correct / n if n else 0.0))
            data["tasks"][task] = {"n": n, "correct": correct, "score": score}
            if "token_hash" in reply:
                hashes.append(int(reply["token_hash"]))
        data["token_hashes"] = hashes
        return data, info
    finally:
        client.close()


# --------------------------------------------------------------------------- #
# report validation
# --------------------------------------------------------------------------- #


def validate_report(report: Any) -> list[str]:
    """Structural + invariant validation; no jsonschema dependency."""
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
        ("config", dict), ("kld", dict), ("ruler", dict), ("tasks", dict),
        ("determinism", dict), ("assertions", list),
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
    for key in ("model", "model_sha256", "mlx_version", "runner_cmd",
                "memory_limit_bytes", "cache_limit_bytes", "wired_limit_bytes",
                "memory_cap_gb", "backend"):
        if key in report["env"]:
            value = report["env"][key]
            if value is not None and not isinstance(value, (str, int, float)):
                errors.append(f"report.env.{key}: bad type {type(value).__name__}")

    config = report["config"]
    for key, kind in (
        ("contexts", list), ("kld_samples", int), ("kld_threshold_64k", (int, float)),
        ("kv_quant", str), ("quant", str), ("ruler_tasks", list),
        ("ruler_n", int), ("task_names", list), ("task_n", int),
        ("max_drop_points", (int, float)), ("task_max_drop_points", (int, float)),
        ("seed", int), ("max_mb_per_buffer", int), ("runner_timeout_s", (int, float)),
        ("suite_sha256", str),
    ):
        require("report.config", config, key, kind)
    if not config.get("contexts"):
        errors.append("report.config.contexts: empty")
    if not config.get("ruler_tasks"):
        errors.append("report.config.ruler_tasks: empty")
    if not config.get("task_names"):
        errors.append("report.config.task_names: empty")

    contexts = report["kld"].get("contexts")
    if not isinstance(contexts, list) or not contexts:
        errors.append("report.kld.contexts: empty")
    else:
        if [row.get("context_tokens") for row in contexts] != list(config.get("contexts", [])):
            errors.append("report.kld.contexts: does not match config.contexts")
        for i, row in enumerate(contexts):
            where = f"report.kld.contexts[{i}]"
            for key, kind in (("context_tokens", int), ("n", int),
                              ("mean", (int, float)), ("median", (int, float)),
                              ("max", (int, float)), ("sd", (int, float)),
                              ("ci95", (int, float)), ("p95", (int, float)),
                              ("threshold", (int, float)), ("ok", bool)):
                require(where, row, key, kind)
            if isinstance(row.get("mean"), (int, float)) and isinstance(
                row.get("threshold"), (int, float)
            ):
                if row["ok"] != (row["mean"] <= row["threshold"] + 1e-12):
                    errors.append(f"{where}.ok: inconsistent with mean/threshold")
                if row["mean"] < 0 or row["threshold"] < 0:
                    errors.append(f"{where}: negative KLD/threshold")
    if report["kld"].get("ok") != all(
        row.get("ok") for row in contexts or [] if isinstance(row, dict)
    ):
        errors.append("report.kld.ok: does not match contexts")

    ruler_contexts = report["ruler"].get("contexts")
    if not isinstance(ruler_contexts, list) or not ruler_contexts:
        errors.append("report.ruler.contexts: empty")
    else:
        if [row.get("context_tokens") for row in ruler_contexts] != list(config.get("contexts", [])):
            errors.append("report.ruler.contexts: does not match config.contexts")
        for i, block in enumerate(ruler_contexts):
            where = f"report.ruler.contexts[{i}]"
            for key, kind in (("context_tokens", int), ("n", int),
                              ("tasks", list), ("aggregate", (int, float)),
                              ("drop_points", (int, float)), ("ok", bool)):
                require(where, block, key, kind, nullable=key == "drop_points")
            if isinstance(block.get("tasks"), list) and not block["tasks"]:
                errors.append(f"{where}.tasks: empty")
            for j, row in enumerate(block.get("tasks") or []):
                rwhere = f"{where}.tasks[{j}]"
                for key, kind in (("task", str), ("accuracy", (int, float)),
                                  ("drop_points", (int, float)), ("ok", bool)):
                    require(rwhere, row, key, kind, nullable=key == "drop_points")
                if isinstance(row.get("accuracy"), (int, float)) and not (
                    0.0 <= row["accuracy"] <= 1.0
                ):
                    errors.append(f"{rwhere}.accuracy: outside 0..1")
            if isinstance(block.get("tasks"), list) and block.get("ok") != all(
                row.get("ok") for row in block["tasks"] if isinstance(row, dict)
            ):
                errors.append(f"{where}.ok: does not match tasks")
    if report["ruler"].get("ok") != all(
        row.get("ok") for row in ruler_contexts or [] if isinstance(row, dict)
    ):
        errors.append("report.ruler.ok: does not match contexts")

    tasks = report["tasks"]
    if not isinstance(tasks, dict) or not tasks:
        errors.append("report.tasks: empty")
    else:
        for name, row in tasks.items():
            where = f"report.tasks.{name}"
            for key, kind in (("name", str), ("n", int), ("correct", int),
                              ("score", (int, float)), ("baseline", (int, float)),
                              ("drop_points", (int, float)), ("ok", bool)):
                require(where, row, key, kind,
                        nullable=key in ("baseline", "drop_points"))
            if isinstance(row.get("score"), (int, float)) and not (
                0.0 <= row["score"] <= 1.0
            ):
                errors.append(f"{where}.score: outside 0..1")

    det = report["determinism"]
    for key, kind in (("token_hashes", list), ("unique", int),
                      ("stable", bool), ("ok", bool)):
        require("report.determinism", det, key, kind)
    for i, value in enumerate(det.get("token_hashes") or []):
        if not isinstance(value, int) or not (0 <= value <= MASK64):
            errors.append(f"report.determinism.token_hashes[{i}]: outside u64")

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


def parse_contexts(text: str) -> tuple[int, ...]:
    values = sorted({int(part) for part in text.split(",") if part.strip()})
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("contexts must be positive integers")
    return tuple(values)


def parse_ruler_tasks(text: str) -> tuple[str, ...]:
    lowered = text.strip().lower()
    if lowered == "full":
        return RULER_TASKS_FULL
    if lowered == "smoke":
        return RULER_TASKS_SMOKE
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("ruler tasks are empty")
    return values


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quality gate: KLD @16/32/64k, RULER, GSM8K/C-Eval.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="replay a fixture; never imports MLX or loads a model")
    mode.add_argument("--runner-cmd",
                      help="model-owned child; newline-delimited JSON protocol")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE),
                        help="dry-run fixture")
    parser.add_argument("--baseline",
                        help="prior tachyon-quality/1 report or fixture-style baseline")
    parser.add_argument("--contexts", type=parse_contexts,
                        default=DEFAULT_CONTEXTS,
                        help="comma-separated context lengths")
    parser.add_argument("--kld-samples", type=int, default=8)
    parser.add_argument("--kld-threshold-64k", type=float, default=0.02,
                        help="q8 KV KLD gate at 64k (scaled linearly to 16/32k)")
    parser.add_argument("--kld-q4-threshold-64k", type=float, default=0.04,
                        help="per-model KV-4bit audit threshold at 64k")
    parser.add_argument("--kv-quant", choices=("q8", "q4", "none"), default="q8")
    parser.add_argument("--quant", default="affine-4bit-g64")
    parser.add_argument("--ruler-tasks", type=parse_ruler_tasks,
                        default=RULER_TASKS_SMOKE,
                        help="'smoke', 'full', or a comma-separated list")
    parser.add_argument("--ruler-n", type=int, default=50)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS),
                        choices=list(DEFAULT_TASKS))
    parser.add_argument("--task-n", type=int, default=64)
    parser.add_argument("--max-drop-points", type=float, default=2.0)
    parser.add_argument("--task-max-drop-points", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-mb-per-buffer", type=int, default=2048)
    parser.add_argument("--cap-gb", type=float, default=None)
    parser.add_argument("--runner-timeout-s", type=float, default=3600.0)
    parser.add_argument("--out", help="write JSON here (default stdout)")
    parser.add_argument("--validate", metavar="PATH",
                        help="validate a report and exit")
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
        ("--kld-samples", args.kld_samples, 1, False),
        ("--kld-threshold-64k", args.kld_threshold_64k, 0.0, True),
        ("--kld-q4-threshold-64k", args.kld_q4_threshold_64k, 0.0, True),
        ("--ruler-n", args.ruler_n, 1, False),
        ("--task-n", args.task_n, 1, False),
        ("--max-drop-points", args.max_drop_points, 0.0, False),
        ("--task-max-drop-points", args.task_max_drop_points, 0.0, False),
        ("--max-mb-per-buffer", args.max_mb_per_buffer, 1, False),
        ("--runner-timeout-s", args.runner_timeout_s, 0.0, True),
    ):
        if value < minimum or (strict and value <= minimum):
            print(f"{name} must be {'>' if strict else '>='} {minimum}", file=sys.stderr)
            return 2
    if args.cap_gb is not None and args.cap_gb <= 0:
        print("--cap-gb must be > 0", file=sys.stderr)
        return 2

    contexts = args.contexts
    limits = memory_limits(args)
    try:
        if args.dry_run:
            fixture = load_fixture(Path(args.fixture), contexts, args.tasks,
                                   args.ruler_tasks)
            data, info = collect_dry_run(args, fixture, contexts, args.ruler_tasks)
            baseline = load_baseline(args, fixture)
            mode, simulated = "dry-run", True
        else:
            os.environ["MLX_MAX_MB_PER_BUFFER"] = str(args.max_mb_per_buffer)
            data, info = collect_runner(args, contexts, args.ruler_tasks, limits)
            baseline = load_baseline(args, None)
            mode, simulated = "runner", False
    except (SystemExit, RunnerError) as exc:
        print(f"quality: {exc}", file=sys.stderr)
        return 2

    report = build_report(args, mode, simulated, data, baseline, info, limits,
                          contexts, args.ruler_tasks)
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

    summary = ", ".join(
        f"{row['context_tokens'] // 1024}k KLD={row['mean']:.4f}"
        for row in report["kld"]["contexts"]
    )
    log(
        f"quality: mode={mode} contexts={len(contexts)} {summary} "
        f"ruler_ok={report['ruler']['ok']} "
        f"tasks_ok={all(row['ok'] for row in report['tasks'].values())} "
        f"ok={report['ok']} gate={report['gate']}",
        args.quiet,
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
