#!/usr/bin/env python3
"""Real-model runner for ``harness/quality/run.py`` and ``harness/soak/run.py``.

The harness never loads a checkpoint. This child owns a served model (an
OpenAI-compatible ``/v1/completions`` endpoint) and answers the newline-
delimited JSON protocol on stdin/stdout. Stdout is protocol-only; logs go to
stderr.

Quality messages:

* ``kld`` compares the top-k next-token distributions of the candidate server
  with a reference recorded earlier and returns the KL divergence
  (reference || candidate) in nats/token. It needs ``--reference-file``. The
  reference is recorded by a separate pass (``--record-reference FILE`` with
  ``--reference-url``) so only one 32 GB model is resident at a time.
* ``determinism`` repeats one canary request and returns the token hash of
  each repeat; the same request must give the same hash.
* ``ruler`` builds deterministic NIAH-style retrieval prompts and scores exact
  answers.
* ``task`` reads GSM8K/C-Eval JSONL from ``--task-data`` and scores answers.

Soak messages: ``soak`` issues streaming completions and emits one bucket per
``bucket_s`` with TTFT/ITL, tokens, swap and wired memory. A wall meter is not
read here; leave ``--require-energy`` off unless another process supplies it.

The model family (``qwen4``, ``zaya`` or ``glimmer``) comes from ``--model-dir``'s
config.json or ``--family``; ``families.py`` holds each family's reference
implementation, logprobs dialect and defaults (``docs/QUALITY.md``).

No model path is hardcoded. The gate in the harness needs the checkpoint
SHA-256, a real backend and a quiet host, so a fixture or a fake HTTP server
cannot produce ``gate=true``.

Example, reference pass first (the reference is the MLX implementation in
``.venv``; stop its server before starting the candidate):

    python3 harness/quality/runner.py --record-reference kld-ref.json \
        --reference-url http://127.0.0.1:8000 --contexts 16384,32768 \
        --kld-samples 8 --tokenizer "$TACHYON_QWEN4_DIR"
    python3 harness/quality/runner.py --base-url http://127.0.0.1:9000 \
        --reference-file kld-ref.json --model-dir "$TACHYON_QWEN4_DIR" \
        --backend mlx --tokenizer "$TACHYON_QWEN4_DIR"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import families  # noqa: E402  (next to this file)

TOP_K = 5
REFERENCE_SCHEMA = "tachyon-kld-reference/2"
# The few-shot prompts separate examples with this line; a model that keeps
# going starts the next example here, so generation stops before it.
FEWSHOT_STOP = ["\nQuestion:"]
FILLER = (
    "The clerk recorded the shelf number and the time in the daily ledger.",
    "A routine inspection found the archive room dry and orderly.",
    "The registry entry notes a quiet week with no unusual requests.",
    "Page after page repeats the same columns in a careful hand.",
    "The index lists the same drawers under several older headings.",
    "Nothing in the record suggests a change to the standing procedure.",
)
KEYS = ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT",
        "GOLF", "HOTEL", "INDIA", "JULIET", "KILO", "LIMA")
VALUES = ("ORCHID", "FALCON", "CINDER", "HARBOR", "MAPLE", "EMBER",
          "QUARTZ", "SABLE", "TUNDRA", "VELVET", "WILLOW", "ZEPHYR")
RULER_SMOKE = ("niah_single_1", "niah_multikey_1", "niah_multivalue",
               "vt", "qa_1")
RULER_TASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe",
    "qa_1", "qa_2",
)


class RunnerError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


def _headers(token: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _post(url: str, payload: dict[str, Any], token: str | None,
          timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers=_headers(token),
                                     method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise RunnerError(f"{url}: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        raise RunnerError(f"{url}: {exc}") from exc


def _get(url: str, token: str | None, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(url, headers=_headers(token), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise RunnerError(f"{url}: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        raise RunnerError(f"{url}: {exc}") from exc


def _stream(url: str, payload: dict[str, Any], token: str | None,
            timeout: float) -> dict[str, Any]:
    """One streaming completion; returns text, usage, TTFT and inter-token gaps."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers=_headers(token),
                                     method="POST")
    started = time.monotonic()
    first: float | None = None
    marks: list[float] = []
    pieces: list[str] = []
    usage: dict[str, Any] | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    frame = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if frame.get("usage"):
                    usage = frame["usage"]
                for choice in frame.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    if text:
                        now = time.monotonic()
                        if first is None:
                            first = now - started
                        marks.append(now)
                        pieces.append(text)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:800]
        raise RunnerError(f"{url}: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise RunnerError(f"{url}: {exc}") from exc
    wall = time.monotonic() - started
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    tokens = int((usage or {}).get("completion_tokens") or len(pieces))
    return {
        "text": "".join(pieces),
        "tokens": tokens,
        "wall_s": wall,
        "ttft_s": first if first is not None else wall,
        "itl_s": gaps,
        "usage": usage,
    }


class Client:
    def __init__(self, base_url: str, token: str | None, dialect: str,
                 timeout: float, model: str | None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.dialect = dialect
        self.timeout = timeout
        self.model = model

    def completion(self, prompt: str, max_tokens: int, seed: int,
                   logprobs: bool, stop: list[str] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max(1, max_tokens),
            "temperature": 0.0,
            "seed": seed,
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)
        if logprobs:
            if self.dialect == "tachyon":
                payload["logprobs"] = TOP_K
            else:
                payload["logprobs"] = True
                payload["top_logprobs"] = TOP_K
        return _post(f"{self.base_url}/v1/completions", payload, self.token,
                     self.timeout)

    def stream(self, prompt: str, max_tokens: int, seed: int,
               temperature: float) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max(1, max_tokens),
            "temperature": float(temperature),
            "seed": seed,
            "stream": True,
        }
        return _stream(f"{self.base_url}/v1/completions", payload, self.token,
                       self.timeout)


# --------------------------------------------------------------------------- #
# distributions
# --------------------------------------------------------------------------- #


def positions(response: dict[str, Any]) -> list[tuple[str, dict[str, float]]]:
    """(generated token, top-k logprob map) per generated position."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RunnerError("completion response has no choices")
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, dict):
        raise RunnerError("completion response has no logprobs")
    out: list[tuple[str, dict[str, float]]] = []
    content = logprobs.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            token = str(item.get("token", ""))
            mapping: dict[str, float] = {}
            top = item.get("top_logprobs")
            if isinstance(top, list):
                for entry in top:
                    if isinstance(entry, dict) and "token" in entry:
                        mapping[str(entry["token"])] = float(entry["logprob"])
            elif isinstance(top, dict):
                mapping = {str(k): float(v) for k, v in top.items()}
            out.append((token, mapping))
        return out
    tokens = logprobs.get("tokens")
    tops = logprobs.get("top_logprobs")
    if isinstance(tokens, list) and isinstance(tops, list):
        for token, top in zip(tokens, tops):
            if isinstance(top, dict):
                out.append((str(token), {str(k): float(v) for k, v in top.items()}))
    return out


def token_key(token: str, tokenizer) -> Any:
    """A comparable key: the token id when a tokenizer maps the piece."""
    if tokenizer is None:
        return token
    try:
        tid = tokenizer.convert_tokens_to_ids(token)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            return tid
    except Exception:
        pass
    try:
        ids = tokenizer.encode(token, add_special_tokens=False)
    except Exception:
        return token
    return ids[0] if len(ids) == 1 else token


def keyed_positions(positions: list[tuple[str, dict[str, float]]],
                    tokenizer) -> list[tuple[Any, dict[Any, float]]]:
    out: list[tuple[Any, dict[Any, float]]] = []
    for token, mapping in positions:
        keyed: dict[Any, float] = {}
        for piece, value in mapping.items():
            key = token_key(piece, tokenizer)
            keyed[key] = max(keyed.get(key, float("-inf")), value)
        out.append((token_key(token, tokenizer), keyed))
    return out


def _logsumexp(values: list[float]) -> float:
    peak = max(values)
    return peak + math.log(sum(math.exp(value - peak) for value in values))


def kld_top(reference: dict[str, float], candidate: dict[str, float]) -> float | None:
    """KL(reference || candidate) over the shared top-k support, in nats."""
    common = sorted(set(reference) & set(candidate))
    if len(common) < 2:
        return None
    r_values = [reference[token] for token in common]
    c_values = [candidate[token] for token in common]
    r_lse = _logsumexp(r_values)
    c_lse = _logsumexp(c_values)
    total = 0.0
    for token, r_value, c_value in zip(common, r_values, c_values):
        p = math.exp(r_value - r_lse)
        q = math.exp(c_value - c_lse)
        if p > 0.0 and q > 0.0:
            total += p * math.log(p / q)
    return total if math.isfinite(total) and total >= 0.0 else None


def token_hash(text: str) -> int:
    value = 0xCBF29CE484222325
    for byte in text.encode():
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


# --------------------------------------------------------------------------- #
# prompts and scoring
# --------------------------------------------------------------------------- #


def load_tokenizer(path: str | None):
    if not path:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RunnerError("--tokenizer needs transformers in this Python") from exc
    return AutoTokenizer.from_pretrained(path)


def _filler_ids(tokenizer, count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    ids: list[int] = []
    while len(ids) < count:
        ids.extend(tokenizer.encode(rng.choice(FILLER), add_special_tokens=False))
    return ids[:count]


def build_context(target: int, seed: int, tokenizer) -> str:
    if tokenizer is not None:
        return tokenizer.decode(_filler_ids(tokenizer, target, seed))
    rng = random.Random(seed)
    pieces: list[str] = []
    while sum(len(p) for p in pieces) < target * 4:
        pieces.append(rng.choice(FILLER))
    return " ".join(pieces)[: target * 4]


def _code(rng: random.Random) -> str:
    return rng.choice(VALUES)


def _key(rng: random.Random) -> str:
    return rng.choice(KEYS)


def build_ruler(task: str, target: int, seed: int, trial: int,
                tokenizer) -> tuple[str, list[str]]:
    """Return (prompt, expected answer pieces) for one RULER-style example."""
    # crc32, not len() or hash(): sibling tasks (niah_single_1/2/3) must not share
    # a prompt, and the seed must not change between processes.
    rng = random.Random((seed * 1000003 + trial * 7919
                         + zlib.crc32(task.encode())) & 0x7FFFFFFF)
    key = _key(rng)
    value = _code(rng)
    if task.startswith("niah_single"):
        needle = f"The secret code for {key} is {value}."
        question = f"\n\nQuestion: What is the secret code for {key}?\nAnswer:"
        expected = [value]
    elif task.startswith("niah_multikey"):
        other = _key(rng)
        other_value = _code(rng)
        needle = (f"The secret code for {key} is {value}. "
                  f"The secret code for {other} is {other_value}.")
        question = f"\n\nQuestion: What is the secret code for {key}?\nAnswer:"
        expected = [value]
    elif task in ("niah_multivalue", "niah_multiquery"):
        first = _code(rng)
        second = _code(rng)
        needle = f"The secret codes for {key} are {first} and {second}."
        question = f"\n\nQuestion: List both secret codes for {key}.\nAnswer:"
        expected = [first, second]
    elif task in ("cwe", "fwe"):
        words = [f"W{chr(65 + i)}{rng.randrange(10)}" for i in range(3)]
        if task == "cwe":
            needle = " ".join(word for word in words for _ in range(3)) + "."
            question = ("\n\nQuestion: List all words that appear exactly three "
                        "times.\nAnswer:")
            expected = list(words)
        else:
            needle = " ".join([words[0]] * 5 + words[1:] + words[1:]) + "."
            question = "\n\nQuestion: Which word appears most often?\nAnswer:"
            expected = [words[0]]
    elif task == "vt":
        start = _code(rng)
        steps = [f"x0 = {start}"]
        steps += [f"x{i} = x{i - 1}" for i in range(1, 5)]
        needle = " ".join(step + "." for step in steps)
        question = "\n\nQuestion: What is the final value of x4?\nAnswer:"
        expected = [start]
    elif task.startswith("qa"):
        subject = _key(rng).lower()
        year = str(1900 + rng.randrange(100))
        needle = f"The {subject} observatory was completed in {year}."
        question = f"\n\nQuestion: In what year was the {subject} observatory completed?\nAnswer:"
        expected = [year]
    else:
        raise RunnerError(f"runner does not implement RULER task {task!r}")

    if tokenizer is not None:
        needle_ids = tokenizer.encode(needle, add_special_tokens=False)
        question_ids = tokenizer.encode(question, add_special_tokens=False)
        body_count = max(0, target - len(needle_ids) - len(question_ids))
        body = _filler_ids(tokenizer, body_count, seed + trial)
        slot = min(len(body), max(0, len(body) // 2))
        ids = body[:slot] + needle_ids + body[slot:] + question_ids
        return tokenizer.decode(ids), expected

    needle_at = max(1, int(target * 4 * 0.5))
    body = build_context(target, seed + trial, None)
    body = body[:needle_at] + " " + needle + " " + body[needle_at:]
    return body + question, expected


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def answer_matches(output: str, expected: list[str]) -> bool:
    text = _normal(output)
    return all(_normal(item) in text for item in expected)


def extract_number(text: str) -> str | None:
    # The first "####" is the answer to the asked question; later ones belong
    # to examples a model invents after it.
    head, marker, tail = text.partition("####")
    match = re.search(r"-?\d[\d,]*", tail if marker else text)
    return match.group(0).replace(",", "") if match else None


def extract_choice(text: str) -> str | None:
    match = re.search(r"\b([A-D])\b", text.upper())
    return match.group(1) if match else None


def load_task(data_dir: str, name: str) -> list[dict[str, Any]]:
    path = Path(data_dir) / f"{name}.jsonl"
    if not path.exists():
        raise RunnerError(f"task data missing: {path}")
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                if not isinstance(row, dict) or "prompt" not in row or "answer" not in row:
                    raise ValueError(f"{path}: expected prompt and answer")
                rows.append(row)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RunnerError(f"{path}: {exc}") from exc
    if not rows:
        raise RunnerError(f"{path}: empty")
    return rows


def score_task(name: str, rows: list[dict[str, Any]], shots: int, n: int,
               client: Client, seed: int) -> dict[str, Any]:
    if shots >= len(rows):
        raise RunnerError(f"{name}: {len(rows)} rows cannot provide {shots} shots")
    examples = rows[:shots]
    probes = rows[shots:shots + n]
    if not probes:
        raise RunnerError(f"{name}: no rows left after {shots} shots")
    prefix = "".join(
        f"Question: {row['prompt']}\nAnswer: {row['answer']}\n\n"
        for row in examples
    )
    correct = 0
    hashes: list[int] = []
    for index, row in enumerate(probes):
        prompt = prefix + f"Question: {row['prompt']}\nAnswer:"
        max_tokens = 256 if name == "gsm8k" else 8
        reply = client.completion(prompt, max_tokens, seed + index,
                                  logprobs=False, stop=FEWSHOT_STOP)
        choices = reply.get("choices") or [{}]
        text = str(choices[0].get("text") or "")
        hashes.append(token_hash(text))
        if name == "gsm8k":
            got = extract_number(text)
            want = extract_number(str(row["answer"]))
            correct += int(got is not None and want is not None and got == want)
        else:
            got = extract_choice(text)
            want = extract_choice(str(row["answer"]))
            correct += int(got is not None and want is not None and got == want)
    return {"n": len(probes), "correct": correct, "score": correct / len(probes),
            "token_hash": token_hash("".join(str(h) for h in hashes))}


# --------------------------------------------------------------------------- #
# checkpoint and host facts
# --------------------------------------------------------------------------- #


def model_sha256(directory: str | None) -> str | None:
    if not directory:
        return None
    path = Path(directory)
    files = sorted(path.glob("*.safetensors")) + sorted(path.glob("*.gguf"))
    index = path / "model.safetensors.index.json"
    if index.exists():
        files.append(index)
    if not files:
        return None
    digest = hashlib.sha256()
    for file in files:
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def mlx_version() -> str | None:
    try:
        return metadata.version("mlx")
    except metadata.PackageNotFoundError:
        return None


def vm_state() -> tuple[int, int]:
    """(swapouts, wired bytes) from vm_stat; (0, 0) elsewhere."""
    try:
        proc = subprocess.run(["vm_stat"], capture_output=True, text=True,
                              timeout=5.0)
    except (OSError, subprocess.SubprocessError):
        return 0, 0
    if proc.returncode != 0:
        return 0, 0
    match = re.search(r"page size of (\d+) bytes", proc.stdout)
    page = int(match.group(1)) if match else 16384
    swapouts = 0
    wired = 0
    for line in proc.stdout.splitlines():
        key, _, raw = line.partition(":")
        value = raw.strip().rstrip(".").replace(",", "")
        if not value.isdigit():
            continue
        if key.strip() == "Swapouts":
            swapouts = int(value)
        elif key.strip() == "Pages wired down":
            wired = int(value) * page
    return swapouts, wired


# --------------------------------------------------------------------------- #
# protocol handlers
# --------------------------------------------------------------------------- #


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * min(100.0, max(0.0, p)) / 100.0))
    return ordered[index]


def _record_positions(response: dict[str, Any], tokenizer) -> list[dict[str, Any]]:
    """Reference positions in a JSON-safe shape: token key and top-k pairs."""
    out = []
    for key, mapping in keyed_positions(positions(response), tokenizer):
        out.append({"token": key, "top": [[k, v] for k, v in mapping.items()]})
    return out


def _prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def record_reference(path: str, client: Client, contexts: list[int],
                     samples: int, seed: int, tokenizer, log,
                     family: "families.Family | None" = None,
                     limit: int | None = None) -> None:
    """Reference pass: write what KLD needs from the reference server to a file.

    The candidate pass reads this file, so the two models never have to be
    resident together.
    """
    check_contexts(contexts, limit)
    record: dict[str, Any] = {
        "schema": REFERENCE_SCHEMA,
        "family": family.name if family else None,
        "reference": family.reference if family else None,
        "seed": seed,
        "samples": samples,
        "keyed_by": "token_id" if tokenizer is not None else "text",
        "contexts": {},
    }
    for target in contexts:
        prompt = build_context(target, seed, tokenizer)
        reply = client.completion(prompt, samples, seed, logprobs=True)
        record["contexts"][str(target)] = {
            "prompt_sha256": _prompt_sha(prompt),
            "prompt_tokens": int((reply.get("usage") or {}).get("prompt_tokens") or 0),
            "positions": _record_positions(reply, tokenizer),
        }
        log(f"reference:{target}: {len(record['contexts'][str(target)]['positions'])} positions")
    out = Path(path)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, out)


def check_contexts(contexts: list[int], limit: int | None) -> None:
    """Refuse a context the checkpoint's config says it cannot hold."""
    if limit is None:
        return
    over = [ctx for ctx in contexts if ctx > limit]
    if over:
        raise RunnerError(f"contexts {over} exceed max_position_embeddings "
                          f"{limit} of the checkpoint; drop them (a blocked "
                          "length is recorded as blocked, not as a pass)")


def load_reference(path: str) -> dict[str, Any]:
    try:
        record = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RunnerError(f"{path}: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema") != REFERENCE_SCHEMA:
        raise RunnerError(f"{path}: not a {REFERENCE_SCHEMA} file")
    return record


def _reference_positions(entry: dict[str, Any]) -> list[tuple[Any, dict[Any, float]]]:
    return [(item["token"], {k: float(v) for k, v in item["top"]})
            for item in entry["positions"]]


def handle_kld(message: dict[str, Any], client: Client,
               reference: dict[str, Any] | None, tokenizer, log,
               family: "families.Family | None" = None) -> dict[str, Any]:
    if reference is None:
        raise RunnerError("kld needs --reference-file (record the reference "
                          "first with --record-reference and --reference-url)")
    target = int(message["context_tokens"])
    samples = int(message.get("samples", 8))
    seed = int(message.get("seed", 0))
    stream = str(message.get("stream", f"kld:{target}"))
    if family is not None and reference.get("family") != family.name:
        raise RunnerError(f"{stream}: reference was recorded for family "
                          f"{reference.get('family')!r}, this candidate is "
                          f"{family.name!r}")
    entry = (reference.get("contexts") or {}).get(str(target))
    if entry is None:
        raise RunnerError(f"{stream}: reference file has no context {target}")
    if int(reference.get("seed", seed)) != seed:
        raise RunnerError(f"{stream}: reference recorded with seed "
                          f"{reference.get('seed')}, asked for {seed}")
    keyed_by = "token_id" if tokenizer is not None else "text"
    if reference.get("keyed_by") != keyed_by:
        raise RunnerError(f"{stream}: reference is keyed by "
                          f"{reference.get('keyed_by')}, this pass by {keyed_by}; "
                          "use the same --tokenizer setting in both passes")
    ref_positions = _reference_positions(entry)
    if len(ref_positions) < samples:
        raise RunnerError(f"{stream}: reference has {len(ref_positions)} "
                          f"positions, {samples} asked for")
    prompt = build_context(target, seed, tokenizer)
    if _prompt_sha(prompt) != entry["prompt_sha256"]:
        raise RunnerError(f"{stream}: the prompt differs from the one the "
                          "reference saw (tokenizer or seed changed)")
    cand = client.completion(prompt, samples, seed, logprobs=True)
    prompt_tokens = int((cand.get("usage") or {}).get("prompt_tokens") or 0)
    ref_prompt_tokens = int(entry.get("prompt_tokens") or 0)
    if prompt_tokens != ref_prompt_tokens:
        raise RunnerError(f"{stream}: candidate saw {prompt_tokens} prompt "
                          f"tokens, reference {ref_prompt_tokens}")
    # Byte-level and decoded token spellings differ between implementations;
    # a tokenizer makes both sides key on the same token id.
    cand_positions = keyed_positions(positions(cand), tokenizer)
    values: list[float] = []
    dropped = 0
    diverged_at: int | None = None
    for index, ((ref_token, ref_map), (cand_token, cand_map)) in enumerate(
        zip(ref_positions[:samples], cand_positions)
    ):
        # Both servers saw the same prefix up to and including this position,
        # so its distributions are comparable even when the sampled tokens
        # differ: score it, then stop, because later prefixes differ.
        value = kld_top(ref_map, cand_map)
        if value is None:
            dropped += 1
            log(f"{stream}: fewer than 2 shared top-k tokens at {index}")
        else:
            values.append(value)
        if ref_token != cand_token:
            diverged_at = index
            log(f"{stream}: greedy tokens diverge at {index}; stop")
            break
    if not values:
        raise RunnerError(f"{stream}: no comparable top-k distribution")
    return {
        "type": "kld",
        "context_tokens": target,
        "prompt_tokens": prompt_tokens,
        "requested": samples,
        "dropped": dropped,
        "diverged_at": diverged_at,
        "samples": [round(value, 9) for value in values],
        "token_hashes": [token_hash("".join(
            str(token) for token, _ in cand_positions))],
    }


def handle_determinism(message: dict[str, Any], client: Client, tokenizer,
                       log) -> dict[str, Any]:
    """Repeat one request and return each repeat's token hash.

    Greedy decoding of the same prompt must give the same hash every time;
    hashes of different prompts say nothing about determinism.
    """
    target = int(message["context_tokens"])
    repeats = int(message.get("repeats", 2))
    seed = int(message.get("seed", 0))
    if repeats < 2:
        raise RunnerError("determinism needs at least 2 repeats")
    prompt = build_context(target, seed, tokenizer)
    hashes = []
    for _ in range(repeats):
        reply = client.completion(prompt, 16, seed, logprobs=False)
        choices = reply.get("choices") or [{}]
        hashes.append(token_hash(str(choices[0].get("text") or "")))
    log(f"determinism:{target}: {len(set(hashes))} distinct in {repeats}")
    return {"type": "determinism", "context_tokens": target,
            "token_hashes": hashes}


def handle_ruler(message: dict[str, Any], client: Client, tokenizer,
                 log) -> dict[str, Any]:
    target = int(message["context_tokens"])
    tasks = list(message.get("tasks") or RULER_SMOKE)
    trials = int(message.get("n", 1))
    seed = int(message.get("seed", 0))
    unsupported = [task for task in tasks if task not in RULER_TASKS]
    if unsupported:
        raise RunnerError(f"runner does not implement RULER tasks {unsupported}")
    scores: dict[str, float] = {}
    hashes: list[int] = []
    for task in tasks:
        correct = 0
        for trial in range(trials):
            prompt, expected = build_ruler(task, target, seed, trial, tokenizer)
            reply = client.completion(prompt, 32, seed + trial, logprobs=False)
            choices = reply.get("choices") or [{}]
            text = str(choices[0].get("text") or "")
            hashes.append(token_hash(text))
            correct += int(answer_matches(text, expected))
        scores[task] = correct / trials
        log(f"ruler:{target}: {task} {correct}/{trials}")
    return {"type": "ruler", "context_tokens": target, "n": trials,
            "scores": scores, "token_hashes": hashes}


def handle_task(message: dict[str, Any], client: Client, data_dir: str | None,
                log) -> dict[str, Any]:
    name = str(message.get("task"))
    if name not in ("gsm8k", "ceval"):
        raise RunnerError(f"unknown task {name!r}")
    if not data_dir:
        raise RunnerError("task scoring needs --task-data DIR")
    rows = load_task(data_dir, name)
    result = score_task(name, rows, int(message.get("shots", 0)),
                        int(message.get("n", 1)), client,
                        int(message.get("seed", 0)))
    log(f"task:{name}: {result['correct']}/{result['n']}")
    return {"type": "task", "task": name, **result}


def handle_soak(message: dict[str, Any], client: Client, log) -> None:
    duration = float(message.get("duration_s", 60.0))
    bucket_s = float(message.get("bucket_s", 10.0))
    warmup = float(message.get("warmup_s", 0.0))
    concurrency = max(1, int(message.get("concurrency", 1)))
    prompt = str(message.get("prompt", ""))
    max_tokens = int(message.get("max_tokens", 64))
    temperature = float(message.get("temperature", 0.0))
    seed = int(message.get("seed", 0))
    buckets = max(1, int(math.ceil(duration / bucket_s)))
    message_id = message.get("id")

    def one() -> dict[str, Any]:
        return client.stream(prompt, max_tokens, seed, temperature)

    if warmup > 0:
        until = time.monotonic() + warmup
        while time.monotonic() < until:
            one()

    started = time.monotonic()
    for index in range(buckets):
        bucket_start = time.monotonic()
        deadline = bucket_start + bucket_s
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            while time.monotonic() < deadline:
                futures = [pool.submit(one) for _ in range(concurrency)]
                for future in futures:
                    results.append(future.result())
        wall = time.monotonic() - bucket_start
        tokens = sum(int(result["tokens"]) for result in results)
        gaps = [gap for result in results for gap in result["itl_s"]]
        decode = sum(max(0.0, result["wall_s"] - result["ttft_s"])
                     for result in results)
        swapouts, wired = vm_state()
        first = results[0] if results else {"text": "", "tokens": 0,
                                            "wall_s": wall, "ttft_s": wall}
        emit({
            "type": "bucket",
            "id": message_id,
            "t_s": time.monotonic() - started,
            "requests": len(results),
            "generated_tokens": tokens,
            "wall_s": wall,
            "decode_tps": tokens / decode if decode > 0 else 0.0,
            "itl_ms": {
                "p50": percentile(gaps, 50.0) * 1000.0,
                "p95": percentile(gaps, 95.0) * 1000.0,
                "p99": percentile(gaps, 99.0) * 1000.0,
            },
            "peak_wired_bytes": wired,
            "swapouts": swapouts,
            "wall_watts": None,
            "token_hash": token_hash(str(first["text"])),
            "thermal": None,
        })
        log(f"soak: bucket {index + 1}/{buckets} {len(results)} requests "
            f"{tokens} tokens")
    emit({"type": "done", "id": message_id})


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def emit(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run() -> int:
    parser = argparse.ArgumentParser(
        description="Real-model protocol runner for the quality and soak harnesses.",
    )
    parser.add_argument("--base-url",
                        default=os.environ.get("TACHYON_QUALITY_URL",
                                               "http://127.0.0.1:9000"))
    parser.add_argument("--reference-url",
                        default=os.environ.get("TACHYON_QUALITY_REFERENCE_URL"),
                        help="reference server; only used by --record-reference")
    parser.add_argument("--record-reference", metavar="FILE",
                        help="reference pass: record top-k logprobs from "
                             "--reference-url to FILE and exit")
    parser.add_argument("--reference-file", metavar="FILE",
                        help="candidate pass: reference recorded by "
                             "--record-reference")
    parser.add_argument("--contexts", default="16384,32768,65536",
                        help="context lengths for --record-reference")
    parser.add_argument("--kld-samples", type=int, default=8,
                        help="positions for --record-reference")
    parser.add_argument("--seed", type=int, default=1234,
                        help="seed for --record-reference")
    parser.add_argument("--family", default="auto",
                        help="model family: auto (from --model-dir's config.json) "
                             "or one of " + ", ".join(families.FAMILIES))
    parser.add_argument("--served-kv-quant", choices=("q8", "q4", "none"),
                        default=None,
                        help="KV quantization the served candidate runs with "
                             "(default: the family's engine default); "
                             "the runner cannot change it, so a harness asking "
                             "for another value is refused")
    parser.add_argument("--api-token",
                        default=os.environ.get("TACHYON_API_TOKEN"))
    parser.add_argument("--reference-token",
                        default=os.environ.get("TACHYON_REFERENCE_TOKEN"))
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--reference-model-id", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--model-sha256", default=None)
    parser.add_argument("--backend", default="http")
    parser.add_argument("--mlx-version", default=None)
    parser.add_argument("--limits-applied", action="store_true",
                        help="the served model runs under MLX memory limits")
    parser.add_argument("--candidate-dialect", choices=("tachyon", "mlx"),
                        default="tachyon")
    parser.add_argument("--reference-dialect", choices=("tachyon", "mlx"),
                        default=None,
                        help="logprobs dialect of the reference server "
                             "(default: the family's reference)")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--task-data", default=None)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    args = parser.parse_args()

    try:
        family, architectures = families.resolve(args.family, args.model_dir)
    except families.FamilyError as exc:
        log(f"runner: {exc}")
        return 2
    max_context = families.max_position(families.read_config(args.model_dir))
    served_kv_quant = args.served_kv_quant or family.served_kv_quant
    reference_dialect = args.reference_dialect or family.reference_dialect
    tokenizer = load_tokenizer(args.tokenizer)
    if args.record_reference:
        if not args.reference_url:
            log("runner: --record-reference needs --reference-url")
            return 2
        try:
            contexts = [int(part) for part in args.contexts.split(",") if part.strip()]
            ref_client = Client(args.reference_url, args.reference_token,
                                reference_dialect, args.timeout_s,
                                args.reference_model_id)
            record_reference(args.record_reference, ref_client, contexts,
                             args.kld_samples, args.seed, tokenizer, log,
                             family=family, limit=max_context)
        except (RunnerError, ValueError) as exc:
            log(f"runner: {exc}")
            return 2
        return 0
    try:
        models = _get(f"{args.base_url.rstrip('/')}/v1/models", args.api_token,
                      min(args.timeout_s, 30.0))
    except RunnerError as exc:
        log(f"runner: {exc}")
        return 2
    data = models.get("data") if isinstance(models, dict) else None
    model_id = args.model_id
    if not model_id and isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            model_id = first.get("id")
    client = Client(args.base_url, args.api_token, args.candidate_dialect,
                    args.timeout_s, model_id)
    try:
        reference = load_reference(args.reference_file) if args.reference_file else None
    except RunnerError as exc:
        log(f"runner: {exc}")
        return 2
    limits_applied = bool(args.limits_applied
                          or os.environ.get("TACHYON_QUALITY_LIMITS_APPLIED") == "1")
    sha = args.model_sha256 or model_sha256(args.model_dir)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            log(f"runner: non-JSON stdin {line!r}")
            return 2
        kind = message.get("type")
        message_id = message.get("id")
        try:
            if kind == "hello":
                config = message.get("config") or {}
                asked_family = config.get("family")
                if asked_family not in (None, "auto") and asked_family != family.name:
                    raise RunnerError(
                        f"harness asked for family={asked_family}, the served "
                        f"checkpoint is {family.name}")
                check_contexts([int(c) for c in config.get("contexts") or []],
                               max_context)
                asked = config.get("kv_quant")
                if asked is not None and asked != served_kv_quant:
                    # The runner talks to a server it did not start; it cannot
                    # apply a KV mode, so refuse rather than label another one.
                    raise RunnerError(
                        f"harness asked for kv_quant={asked}, the served "
                        f"candidate is declared {served_kv_quant}")
                emit({
                    "type": "ready",
                    "id": message_id,
                    "protocol": message.get("protocol"),
                    "backend": args.backend,
                    "model": model_id,
                    "model_sha256": sha,
                    "mlx_version": args.mlx_version or mlx_version(),
                    "limits_applied": limits_applied,
                    "kv_quant": served_kv_quant,
                    "family": family.name,
                    "architectures": architectures,
                    "quant": family.quant,
                    "reference": family.reference,
                    "max_position_embeddings": max_context,
                })
            elif kind == "kld":
                reply = handle_kld(message, client, reference, tokenizer, log,
                                   family)
                emit({**reply, "id": message_id})
            elif kind == "determinism":
                reply = handle_determinism(message, client, tokenizer, log)
                emit({**reply, "id": message_id})
            elif kind == "ruler":
                reply = handle_ruler(message, client, tokenizer, log)
                emit({**reply, "id": message_id})
            elif kind == "task":
                reply = handle_task(message, client, args.task_data, log)
                emit({**reply, "id": message_id})
            elif kind == "soak":
                handle_soak(message, client, log)
            elif kind == "shutdown":
                emit({"type": "bye", "id": message_id})
                break
            else:
                raise RunnerError(f"unknown message {kind!r}")
        except RunnerError as exc:
            emit({"type": "error", "id": message_id, "message": str(exc)})
            log(f"runner: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
