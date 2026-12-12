#!/usr/bin/env python3
"""Capture golden artifacts for the Rust Qwen4 graph.

Run from the repo root; the exact command is recorded in ``README.md``:

    .venv/bin/python rust/tachyon-bench/golden/capture.py \
        --model ~/.cache/qwen4-35b \
        --out rust/tachyon-bench/golden

Artifacts:

- ``prompt_ids.json``: 34 token ids from the chat template.
- ``logits8.f32``: fp32 logits for the first 8 prompt ids, shape
  ``[8, 248320]``, row-major little-endian, one row per position.
- ``logits8.meta.json``: shape/dtype/min/max plus the 8 input ids.
- ``tokens128.json``: 128 greedy token ids for the same prompt.
"""

import argparse
import hashlib
import json
from pathlib import Path


def model_label(path: Path) -> str:
    path = path.expanduser().resolve()
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return path.as_posix()


BENCH_PROMPT = "Write a short Python function that reverses a linked list."
ARTIFACTS = (
    "prompt_ids.json",
    "logits8.f32",
    "logits8.meta.json",
    "tokens128.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(Path("~/.cache/qwen4-35b").expanduser()))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm import utils as mlx_utils
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    import mlx_lm.models.qwen4_exp.checkpoint as checkpoint

    # mlx-lm ships qwen4_exp but not the qwen4_moe alias used by the checkpoint.
    mlx_utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")

    # The 4-bit checkpoint also ships model.vision_tower.*; the text port drops
    # model.visual.* but not this prefix.
    orig_sanitize = checkpoint.sanitize

    def sanitize(model, weights):
        weights = {
            key: value
            for key, value in weights.items()
            if not key.startswith("model.vision_tower.")
        }
        return orig_sanitize(model, weights)

    checkpoint.sanitize = sanitize

    model, tokenizer = load(args.model)
    mx.eval(model.parameters())

    config = json.loads((Path(args.model) / "config.json").read_text())
    vocab_size = config["text_config"]["vocab_size"]

    messages = [{"role": "user", "content": BENCH_PROMPT}]
    templated = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True
    )
    prompt_ids = (
        list(templated) if isinstance(templated, list) else tokenizer.encode(templated)
    )
    prompt_ids = [int(token) for token in prompt_ids]
    assert len(prompt_ids) == 34, f"chat template returned {len(prompt_ids)} ids"

    # --- logits at the first 8 prompt positions -----------------------------
    inputs = prompt_ids[:8]
    logits = model(mx.array([inputs], dtype=mx.int32))
    logits = logits.astype(mx.float32)
    mx.eval(logits)
    logits_np = np.array(logits)
    assert logits_np.ndim == 3 and logits_np.shape[0] == 1, logits_np.shape
    logits_np = logits_np[0]
    assert logits_np.shape == (8, vocab_size), logits_np.shape

    raw = np.ascontiguousarray(logits_np, dtype=np.float32)
    (out / "logits8.f32").write_bytes(raw.tobytes())

    meta = {
        "file": "logits8.f32",
        "shape": [8, vocab_size],
        "dtype": "float32",
        "byte_order": "little",
        "order": "C",
        "count": int(raw.size),
        "min": float(raw.min()),
        "max": float(raw.max()),
        "prompt_ids": inputs,
        "model": model_label(Path(args.model)),
        "mlx": mx.__version__,
    }
    (out / "logits8.meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    (out / "prompt_ids.json").write_text(json.dumps(prompt_ids, indent=2) + "\n")

    # --- 128 greedy tokens --------------------------------------------------
    sampler = make_sampler(temp=0.0)
    tokens = []
    finish_reason = None
    for response in stream_generate(
        model,
        tokenizer,
        prompt_ids,
        max_tokens=args.max_tokens,
        sampler=sampler,
    ):
        tokens.append(int(response.token))
        finish_reason = response.finish_reason
        if len(tokens) >= args.max_tokens:
            break
    assert len(tokens) == args.max_tokens, (
        f"generation stopped at {len(tokens)} tokens ({finish_reason})"
    )
    (out / "tokens128.json").write_text(json.dumps(tokens, indent=2) + "\n")

    for name in ARTIFACTS:
        path = out / name
        print(f"{name}\t{path.stat().st_size}\t{sha256_file(path)}")


if __name__ == "__main__":
    main()
