"""Build `logits.json`, the Muse Glimmer golden logits, from llama-server (llama.cpp).

    .venv/bin/python rust/tachyon-model/src/muse_glimmer/golden/capture_logits.py \
        --gguf <model.gguf> --checkpoint <dir with the tokenizer and chat template> \
        --out rust/tachyon-model/src/muse_glimmer/golden/logits.json

On a shared machine run it through `tools/bench-guard.sh --plan-mb 22000 --`.
The script starts its own `llama-server` (the first one on PATH, or
`--llama-server`) on a local port and stops it at the end. One request greedily
decodes 64 tokens (temperature 0) after a chat prompt rendered by the
checkpoint's Jinja template, with the top-5 log-probabilities of every step.

`--reference <ref.json>` skips the server and converts a response saved in the
same shape: `{"prompt": ids, "tokens": ids, "probs": [{"top_logprobs":
[{"id", "logprob"}, ...]}, ...]}`.

llama-server returns log-probabilities, not logits. Row `i` of `rows` is the
distribution of generated token `i`, which is the row at position
`len(prompt) - 1 + i` of a prefill of `prompt + tokens[:-1]` (teacher
forcing). `rows[].logits` hold `logit - logsumexp(row)` for the top-5 ids; the
row's logsumexp is not known, so it is `null`, and the file says
`"kind": "logprobs"`. The test shifts its own row by its logsumexp before it
compares. Differences between entries are exact logit differences.

Builds that do not know the checkpoint's pre-tokenizer (`inkling2`) refuse to
load it, so the script overrides that one key; it also passes
`--no-jinja --chat-template chatml` because the build cannot parse the
checkpoint's template. Both only change how the server would handle text: the
script sends token ids.
"""
import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

DATE = "2026-12-19"
QUESTION = "Explain in two sentences how a sliding-window attention layer differs from a full one."
TOP = 5
STEPS = 64
ROWS = (0, 1, 7, 15, 31, 63)


def post(port, path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def serve_and_ask(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    text = tok.apply_chat_template(
        [{"role": "user", "content": QUESTION}],
        tokenize=False,
        add_generation_prompt=True,
        current_date=DATE,
        reasoning_effort="low",
    )
    prompt = tok.encode(text, add_special_tokens=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tempfile.TemporaryFile()
    server = subprocess.Popen(
        [
            args.llama_server, "-m", args.gguf, "-ngl", "99", "-c", "4096", "-np", "1",
            "--host", "127.0.0.1", "--port", str(port), "--no-cache-prompt",
            "--override-kv", "tokenizer.ggml.pre=str:default",
            "--no-jinja", "--chat-template", "chatml",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 2400
        while True:
            if server.poll() is not None:
                log.seek(0)
                tail = log.read().decode(errors="replace").splitlines()[-15:]
                sys.exit("llama-server exited while loading:\n" + "\n".join(tail))
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() > deadline:
                sys.exit("llama-server did not become ready in 40 minutes")
            time.sleep(2)
        answer = post(
            port,
            "/completion",
            {
                "prompt": prompt,
                "n_predict": STEPS,
                "temperature": 0,
                "top_k": 1,
                "seed": 0,
                "n_probs": TOP,
                "post_sampling_probs": False,
                "return_tokens": True,
                "cache_prompt": False,
            },
        )
    finally:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
    return {
        "prompt": prompt,
        "tokens": answer["tokens"],
        "probs": answer["completion_probabilities"],
    }


def convert(ref):
    prompt, tokens = ref["prompt"], ref["tokens"]
    rows = []
    for i in ROWS:
        if i >= len(tokens):
            continue
        top = sorted(ref["probs"][i]["top_logprobs"], key=lambda e: -e["logprob"])
        if top[0]["id"] != tokens[i]:
            sys.exit(f"step {i}: the greedy token is not the top-1 entry")
        rows.append(
            {
                "pos": len(prompt) - 1 + i,
                "ids": [e["id"] for e in top],
                "logits": [e["logprob"] for e in top],
                "logsumexp": None,
            }
        )
    return {
        "kind": "logprobs",
        "reference": "llama-server (llama.cpp), Q4_K GGUF, temperature 0, pre-sampling log-probabilities",
        "prompt_ids": prompt,
        "logits_ids": prompt + tokens[:-1],
        "rows": rows,
        "tokens": tokens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--gguf")
    ap.add_argument("--checkpoint")
    ap.add_argument("--llama-server", default=shutil.which("llama-server"))
    args = ap.parse_args()
    if args.reference:
        ref = json.load(open(args.reference))
    else:
        if not (args.gguf and args.checkpoint and args.llama_server):
            sys.exit("pass --gguf, --checkpoint and a llama-server, or --reference")
        ref = serve_and_ask(args)
    out = convert(ref)
    with open(args.out, "w") as f:
        json.dump(out, f)
        f.write("\n")
    print(f"{len(out['prompt_ids'])} prompt tokens, {len(out['rows'])} rows, {len(out['tokens'])} greedy tokens")


if __name__ == "__main__":
    main()
