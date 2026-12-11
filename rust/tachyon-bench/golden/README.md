# Golden artifacts - Qwen4-35B-A3B 4-bit

Parity oracle for the Rust Qwen4 graph. Captured with the Python/MLX stack;
the Rust side only reads these files.

## Exact capture command

Run from the repo root:

```sh
.venv/bin/python rust/tachyon-bench/golden/capture.py \
  --model ~/.cache/qwen4-35b \
  --out rust/tachyon-bench/golden
```

## Environment

- Python 3.15.2, MLX `0.32.4`, `mlx-lm` from `.venv`
- Checkpoint `~/.cache/qwen4-35b` (`Qwen4MoeForConditionalGeneration`,
  affine 4-bit group 64, text vocab 248320, bf16 compute)
- Model remapped `qwen4_moe` -> `qwen4_exp`; `model.vision_tower.*` weights
  dropped (text-only).
- Prompt: `Write a short Python function that reverses a linked list.`
  rendered with the checkpoint chat template (`add_generation_prompt=True`).

## Artifacts

| file | bytes | sha256 | contents |
|---|---:|---|---|
| `prompt_ids.json` | 273 | `8089367bcbd194e0d05dd7ec63cd73ce82034a9e55133ce0af76c23f287f2a08` | 34 chat-template token ids |
| `logits8.f32` | 7946240 | `873b9ca23ef5bfc2bcf14be4767058127a912c6c4de98c6c4212f2134e693d8b` | fp32 logits, shape `[8, 248320]`, C order, little-endian |
| `logits8.meta.json` | 349 | `5341f73cbbef9c5a82db4f862da2e3790ca6c5bd80a1daa12a3189fcb5c2f2e3` | shape / dtype / min / max / input ids |
| `tokens128.json` | 962 | `123b92f2d9ce92d9d7d88084173e93d8b7a51b3ee3a20aa1ce91a68843e8da6f` | 128 greedy token ids |

`logits8.f32` is one row per prompt position `i in [0, 8)` for
`prompt_ids[0..8] = [248045, 8678, 198, 24342, 286, 4879, 369, 716]`;
row `i` predicts the token after position `i`.

Minimum `-14.9375`, maximum `9.125`; row argmax
`[25, 271, 6065, 3296, 198, 198, 198, 198]`.

`tokens128.json` is `stream_generate` with `--max-tokens 128` and
`make_sampler(temp=0.0)`; it ran to the full 128 tokens without EOS.

## Precision note

The checkpoint computes in bf16, so the "fp32" file is the model's bf16 logits
upcast to `float32`: every value is exactly bf16-representable. A Rust graph
that accumulates in fp32 will differ by bf16 rounding; the `<=1e-3` parity gate
should compare against logits rounded to bf16 (or with a tolerance derived from
bf16) rather than against unrounded fp32.

## Determinism

Two independent 113-158 s captures produced byte-identical artifacts for all
four hashes above. Capture is load -> one 8-token forward -> greedy decode; no
sampling RNG is involved.

## Reader

```python
import json, numpy as np
meta = json.load(open("rust/tachyon-bench/golden/logits8.meta.json"))
logits = np.fromfile("rust/tachyon-bench/golden/logits8.f32", dtype="<f4")
logits = logits.reshape(meta["shape"])   # (8, 248320)
```
