#!/usr/bin/env python3
"""Non-model child that replays the soak fixture over the soak protocol.

Used by the harness self-tests to prove the runner path without loading any
weights. Stdout is protocol-only.
"""

import json
import sys

HASH = 0x9E3779B97F4A7C15
TEMPLATE = {
    "requests": 80,
    "generated_tokens": 5120,
    "decode_tps": 86.5,
    "itl_ms": {"p50": 11.4, "p95": 13.2, "p99": 15.6},
    "peak_wired_bytes": 31500000000,
    "swapouts": 0,
    "wall_watts": 31.2,
}


def emit(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    message = json.loads(line)
    kind = message.get("type")
    if kind == "hello":
        emit({"type": "ready", "id": message.get("id"),
              "protocol": "tachyon-soak/1", "backend": "fake",
              "model": "/tmp/fake", "model_sha256": "0" * 64,
              "mlx_version": "0.0", "limits_applied": True})
    elif kind == "soak":
        count = max(1, round(message["duration_s"] / message["bucket_s"]))
        for i in range(count):
            emit({"type": "bucket", "id": message["id"],
                  "t_s": (i + 1) * message["bucket_s"],
                  "wall_s": message["bucket_s"],
                  **TEMPLATE, "token_hash": HASH,
                  "thermal": {"cpu_speed_limit": 100, "thermal_level": 0,
                              "pressure": "nominal"}})
        emit({"type": "done", "id": message["id"]})
    elif kind == "shutdown":
        emit({"type": "bye", "id": message.get("id")})
        break
