#!/usr/bin/env python3
"""Speed of mlx-lm on the canonical Qwen4 workload, for comparison with tachyon.

Mirrors ``qwen4_speed`` (34-token chat prompt, 128 greedy tokens, cold first
request, one 8-token warmup, median of ``--reps`` runs) and ``prefill_lengths``
(prompt + golden tokens cycled to N ids, time to the first token). Uses
mlx-lm's own ``stream_generate``, so the numbers are what an mlx-lm user gets.

    .venv/bin/python bench/competitors/mlx_lm_speed.py --model ~/.cache/qwen4-35b
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import bench_guard  # the one host preflight, shared with the Rust probes

GOLDEN = REPO / "rust/tachyon-bench/golden"


def patch_qwen4():
    """Teach a mlx-lm dev build that carries `qwen4_exp` to read this checkpoint."""
    from mlx_lm import utils as mlx_utils
    import mlx_lm.models.qwen4_exp.checkpoint as checkpoint

    mlx_utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
    orig_sanitize = checkpoint.sanitize

    def sanitize(model, weights):
        weights = {k: v for k, v in weights.items() if not k.startswith("model.vision_tower.")}
        return orig_sanitize(model, weights)

    checkpoint.sanitize = sanitize


def load_model(path):
    from mlx_lm import load

    patch_qwen4()
    return load(path)


def run(model, tokenizer, ids, max_tokens):
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=0.0)
    stamps, tokens = [], []
    t0 = time.perf_counter()
    for response in stream_generate(model, tokenizer, ids, max_tokens=max_tokens, sampler=sampler):
        stamps.append(time.perf_counter())
        tokens.append(int(response.token))
        if len(tokens) >= max_tokens:
            break
    ttft = (stamps[0] - t0) * 1e3
    gaps = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
    decode = (len(tokens) - 1) / (stamps[-1] - stamps[0]) if len(tokens) > 1 else 0.0
    return ttft, decode, gaps, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / ".cache/qwen4-35b"))
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--lengths", default="34,128,512,1024,2040")
    ap.add_argument("--plan-mb", type=int,
                    default=int(os.environ.get("GUARD_PLAN_MB", "32768")),
                    help="free memory the run needs in MiB")
    ap.add_argument("--force", action="store_true",
                    help="start despite a busy host or low free memory; "
                         "the override is recorded in the JSON")
    args = ap.parse_args()

    try:
        preflight = bench_guard.check(args.plan_mb, args.force)
    except bench_guard.GuardRefused as exc:
        print(f"guard: refusing: {exc}", file=sys.stderr)
        sys.exit(3)
    if preflight["forced"]:
        print(f"guard: FORCED: {'; '.join(preflight['refusals'])}",
              file=sys.stderr)
    sampler = bench_guard.Sampler(2.0)
    sampler.start()

    import mlx.core as mx
    import mlx_lm

    prompt = json.loads((GOLDEN / "prompt_ids.json").read_text())
    golden = json.loads((GOLDEN / "tokens128.json").read_text())

    t = time.perf_counter()
    model, tokenizer = load_model(args.model)
    mx.eval(model.parameters())
    print(f"METRIC load_s={time.perf_counter() - t:.2f}")
    print(f"INFO mlx_lm={mlx_lm.__version__} mlx={mx.__version__}")

    cold, _, _, _ = run(model, tokenizer, prompt, 1)
    print(f"METRIC cold_ttft_ms={cold:.4f}")
    run(model, tokenizer, prompt, 8)

    runs = [run(model, tokenizer, prompt, args.tokens) for _ in range(args.reps)]
    ttft = statistics.median(r[0] for r in runs)
    decode = statistics.median(r[1] for r in runs)
    itl = statistics.median(statistics.median(r[2]) for r in runs)
    same = all(r[3] == golden[: args.tokens] for r in runs)
    print(f"METRIC decode_tok_s={decode:.4f}")
    print(f"METRIC prefill_tok_s={len(prompt) / ttft * 1e3:.4f}")
    print(f"METRIC ttft_ms={ttft:.4f}")
    print(f"METRIC itl_p50_ms={itl:.4f}")
    print(f"METRIC tokens_match_golden={int(same)}")

    ids = prompt + golden
    for n in [int(v) for v in args.lengths.split(",")]:
        p = [ids[i % len(ids)] for i in range(n)]
        for _ in range(3):
            run(model, tokenizer, p, 1)
        ms = statistics.median(run(model, tokenizer, p, 1)[0] for _ in range(args.reps))
        print(f"METRIC ttft_{n}_ms={ms:.2f}")

    guard = bench_guard.record(True, preflight, sampler.stop())
    print("GUARD_JSON " + json.dumps(guard))
    sys.exit(0 if not guard["invalid"] else 4)


if __name__ == "__main__":
    main()
