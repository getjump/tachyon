"""Reference capture for the ZAYA parity tests (HF transformers, torch, bf16).

Run with a venv that has torch and transformers>=5.22 (the HF model class is
`ZayaForCausalLM`, no remote code):

    python capture.py --model ~/.cache/zaya1.5-8b-diffusion --out .

Writes, next to this script:

- `prompt.json`: the rendered prompt text and its token ids;
- `prefill_top.json`: for the last 8 prompt positions, the top-64 logits
  (ids and values, f32) and the logsumexp of the full row;
- `greedy.json`: 64 greedy tokens decoded with the HF cache;
- `experts.json`: the expert index per layer for every prompt position.

The bf16 logits come from torch on CPU; tachyon's MLX path is compared
against them with a tolerance, not bit for bit.
"""

import argparse
import json
import pathlib
import time

import torch
from transformers import AutoTokenizer, ZayaForCausalLM

PROMPT_MESSAGES = [
    {"role": "user", "content": "Write a Python function that checks whether a number is prime."},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--greedy", type=int, default=64)
    args = ap.parse_args()
    out = pathlib.Path(args.out)

    tok = AutoTokenizer.from_pretrained(args.model)
    text = tok.apply_chat_template(
        PROMPT_MESSAGES, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tok(text, add_special_tokens=False)["input_ids"]
    (out / "prompt.json").write_text(json.dumps({"text": text, "ids": ids}, indent=1))
    print(f"prompt: {len(ids)} tokens")

    t0 = time.time()
    model = ZayaForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    print(f"load {time.time() - t0:.1f}s")

    experts = {}

    def hook(index):
        def fn(module, inputs, output):
            experts[index] = output[2].reshape(-1).tolist()  # router_indices

        return fn

    handles = [
        layer.mlp.gate.register_forward_hook(hook(i)) for i, layer in enumerate(model.model.layers)
    ]
    x = torch.tensor([ids], device=args.device)
    with torch.no_grad():
        t0 = time.time()
        logits = model(x).logits[0].float()
        print(f"prefill {time.time() - t0:.1f}s")
    for h in handles:
        h.remove()
    # The router maps the skip class to index 0 and zero weight; record the
    # raw choice too so a skip is visible.
    (out / "experts.json").write_text(json.dumps([experts[i] for i in range(len(experts))]))

    rows = []
    for pos in range(len(ids) - 8, len(ids)):
        row = logits[pos]
        top = torch.topk(row, 64)
        rows.append(
            {
                "pos": pos,
                "ids": top.indices.tolist(),
                "logits": top.values.tolist(),
                "logsumexp": torch.logsumexp(row, 0).item(),
            }
        )
    (out / "prefill_top.json").write_text(json.dumps(rows))

    with torch.no_grad():
        t0 = time.time()
        gen = model.generate(x, max_new_tokens=args.greedy, do_sample=False, use_cache=True)
        print(f"greedy {time.time() - t0:.1f}s")
    new = gen[0, len(ids):].tolist()
    (out / "greedy.json").write_text(
        json.dumps({"tokens": new, "text": tok.decode(new)}, indent=1)
    )
    print(tok.decode(new))


if __name__ == "__main__":
    main()
