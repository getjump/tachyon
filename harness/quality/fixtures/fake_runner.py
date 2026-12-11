#!/usr/bin/env python3
"""Non-model child that replays the dry-run fixture over the quality protocol.

Used by the harness self-tests to prove the runner path without loading any
weights. Stdout is protocol-only.
"""

import json
import sys
from pathlib import Path

FIXTURE = json.loads(Path(__file__).with_name("dryrun.json").read_text())
HASH = 0x9E3779B97F4A7C15


def emit(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    message = json.loads(line)
    kind = message.get("type")
    if kind == "hello":
        emit({"type": "ready", "id": message.get("id"),
              "protocol": "tachyon-quality/1", "backend": "fake",
              "model": "/tmp/fake", "model_sha256": "0" * 64,
              "mlx_version": "0.0", "limits_applied": True})
    elif kind == "kld":
        key = str(message["context_tokens"])
        emit({"type": "kld", "id": message["id"],
              "context_tokens": message["context_tokens"],
              "samples": FIXTURE["kld"][key]["samples"],
              "token_hashes": [HASH]})
    elif kind == "ruler":
        key = str(message["context_tokens"])
        emit({"type": "ruler", "id": message["id"],
              "context_tokens": message["context_tokens"],
              "n": message["n"], "scores": FIXTURE["ruler"][key],
              "token_hashes": [HASH]})
    elif kind == "task":
        block = FIXTURE["tasks"][message["task"]]
        emit({"type": "task", "id": message["id"], "task": message["task"],
              "n": block["n"], "correct": block["correct"],
              "score": block["score"], "token_hash": HASH})
    elif kind == "shutdown":
        emit({"type": "bye", "id": message.get("id")})
        break
