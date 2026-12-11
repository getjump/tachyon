#!/usr/bin/env python3
"""Regenerate the tokenizer golden files from the Python `tokenizers` library.

Run with a Python that has `tokenizers` (and, for chat prompts, `transformers`):

    .venv/bin/python rust/tachyon-testkit/scripts/generate_goldens.py

The fixtures are checked in; this script only documents provenance. It never
loads model weights.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "golden"
DEFAULT_QWEN_DIR = pathlib.Path.home() / ".cache" / "qwen4-35b"

FIXTURE_CASES = [
    "",
    "hello world",
    "the quick brown fox",
    "hello <|im_start|>world<|im_end|>",
    "  hello\tworld\n",
    "héllo wörld",
    "hello, world!",
]

QWEN_CASES = [
    "",
    "hello world",
    "Write a short Python function that reverses a linked list.",
    "def f(x):\n    return x * 2\n",
    "héllo 世界",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
]

CHAT_CASES = [
    "Write a short Python function that reverses a linked list.",
    "What is the capital of France?",
]


def encode_case(tok: Tokenizer, text: str) -> dict:
    enc = tok.encode(text)
    return {
        "text": text,
        "ids": enc.ids,
        "tokens": enc.tokens,
        "decoded": tok.decode(enc.ids, skip_special_tokens=False),
    }


def main() -> int:
    GOLDEN.mkdir(parents=True, exist_ok=True)

    fixture = Tokenizer.from_file(str(ROOT / "data" / "tokenizer_fixture.json"))
    fixture_golden = {"cases": [encode_case(fixture, t) for t in FIXTURE_CASES]}
    (GOLDEN / "tokenizer_fixture.golden.json").write_text(
        json.dumps(fixture_golden, indent=2, ensure_ascii=False) + "\n"
    )

    qwen_json = pathlib.Path(
        os.environ.get("TACHYON_TOKENIZER", DEFAULT_QWEN_DIR / "tokenizer.json")
    )
    if not qwen_json.is_file():
        print(f"qwen tokenizer missing at {qwen_json}; skipping", file=sys.stderr)
        return 1

    qwen = Tokenizer.from_file(str(qwen_json))
    qwen_golden: dict = {"cases": [encode_case(qwen, t) for t in QWEN_CASES]}

    # Chat prompt ids: the Qwen4 Jinja template rendered through transformers
    # (metadata only, no weights).
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        chat_tok = AutoTokenizer.from_pretrained(str(qwen_json.parent))
        chats = []
        for user in CHAT_CASES:
            rendered = chat_tok.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = chat_tok.encode(rendered, add_special_tokens=False)
            chats.append(
                {
                    "user": user,
                    "rendered": rendered,
                    "ids": enc,
                    "decoded": chat_tok.decode(enc, skip_special_tokens=False),
                }
            )
        qwen_golden["chat"] = chats
    except Exception as exc:  # pragma: no cover - optional provenance
        print(f"transformers chat template unavailable: {exc}", file=sys.stderr)

    (GOLDEN / "qwen4_tokenizer.golden.json").write_text(
        json.dumps(qwen_golden, indent=2, ensure_ascii=False) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
