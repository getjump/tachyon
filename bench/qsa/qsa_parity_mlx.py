#!/usr/bin/env python3
"""Greedy tokens of mlx_lm on a long prompt (past the QSA key budget), for the
Rust side ``rust/tachyon-bench/src/bin/qwen4_qsa_parity.rs``.

Loads the real checkpoint (32 GB): run it alone, with nothing else holding
the model. From the repo root:

    .venv/bin/python -I bench/qsa/qsa_parity_mlx.py \\
        --model ~/.cache/qwen4-35b --tokens 4096 --gen 64 \\
        --out bench/results/qsa_parity_4096.json

The prompt is the first ``--tokens`` ids of ``--text`` (default: the repo's
docs, concatenated), with no chat template. Generation is
``mlx_lm.generate.generate_step`` with the greedy sampler and the default
``prefill_step_size`` (2048): ``prompt[:-1]`` in 2048-token chunks, then the
last prompt token as a one-token step, then one-token decode steps. The JSON
holds the ids, the tokens and the top 5 log-probabilities of every step.
"""

import argparse
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def default_text() -> str:
    parts = [REPO / "README.md"]
    parts += sorted((REPO / "docs").glob("*.md"))
    return "\n\n".join(p.read_text() for p in parts if p.is_file())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(Path.home() / ".cache/qwen4-35b"))
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--gen", type=int, default=64)
    p.add_argument("--prefill-step-size", type=int, default=2048)
    p.add_argument("--text", help="prompt source text file (default: repo docs)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import mlx.core as mx
    import mlx_lm.models.qwen4_exp.checkpoint as checkpoint
    from mlx_lm import load
    from mlx_lm import utils as mlx_utils
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    # As rust/tachyon-bench/golden/capture.py: the checkpoint's model_type and
    # its vision tower.
    mlx_utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
    orig_sanitize = checkpoint.sanitize

    def sanitize(model, weights):
        weights = {
            k: v for k, v in weights.items() if not k.startswith("model.vision_tower.")
        }
        return orig_sanitize(model, weights)

    checkpoint.sanitize = sanitize

    model, tokenizer = load(args.model)
    mx.eval(model.parameters())
    cfg = model.args if hasattr(model, "args") else None

    text = Path(args.text).read_text() if args.text else default_text()
    ids = [int(t) for t in tokenizer.encode(text)]
    if len(ids) < args.tokens:
        raise SystemExit(f"the text has {len(ids)} tokens, fewer than --tokens {args.tokens}")
    ids = ids[: args.tokens]

    sampler = make_sampler(temp=0.0)
    tokens, steps = [], []
    t0 = time.perf_counter()
    first = None
    for token, logprobs in generate_step(
        mx.array(ids, dtype=mx.uint32),
        model,
        max_tokens=args.gen,
        sampler=sampler,
        prefill_step_size=args.prefill_step_size,
    ):
        if first is None:
            first = time.perf_counter() - t0
        lp = logprobs.astype(mx.float32)
        top = mx.argsort(-lp)[:5]
        steps.append(
            {
                "top_ids": [int(i) for i in top.tolist()],
                "top_logprobs": [float(v) for v in lp[top].tolist()],
            }
        )
        tokens.append(int(token))
    total = time.perf_counter() - t0

    out = {
        "model": str(Path(args.model).resolve()),
        "mlx": mx.__version__,
        "prompt_tokens": len(ids),
        "prefill_step_size": args.prefill_step_size,
        "indexer_budget": getattr(getattr(cfg, "text_config", cfg), "indexer_budget", None)
        if cfg is not None
        else None,
        "prompt_ids": ids,
        "tokens": tokens,
        "steps": steps,
        "seconds_to_first_token": first,
        "seconds_total": total,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.out}: {len(ids)} prompt ids, {len(tokens)} tokens, "
          f"first token {first:.2f} s, total {total:.2f} s")
    print("text:", repr(tokenizer.decode(tokens)))


if __name__ == "__main__":
    main()
