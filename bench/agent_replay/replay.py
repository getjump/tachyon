#!/usr/bin/env python3
"""Replays a recorded agent session against one OpenAI-compatible server (stdlib only).

Every engine gets the same request sequence with identical contexts (the recorded
assistant turns, not its own outputs) and the recorded session headers, back to
back, greedy, a fixed output budget:

    python3 replay.py --dir sessions/omp-01 --url http://127.0.0.1:9000 --model qwen4-35b --label tachyon
    python3 replay.py --dir sessions/omp-01 --url http://127.0.0.1:8080 --model <name> --label splash

One JSON line per request (ttft_s, decode_tok_s, prompt/cached/completion tokens,
loop flag), then a summary line. Engines are compared on per-request TTFT (the
latency an agent user feels), decode at depth and the session wall time.
"""
import argparse
import glob
import json
import os
import re
import statistics
import time
import urllib.request


def loop_flag(text, n=8, times=4):
    """True if some n-word sequence repeats `times` times: the repetition loop seen in DFlash agents."""
    words = re.findall(r"\S+", text)
    counts = {}
    for i in range(len(words) - n + 1):
        key = tuple(words[i : i + n])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= times:
            return True
    return False


def run(url, rec, model, max_tokens):
    body = dict(rec["body"])
    body.update(model=model, stream=True, temperature=0, stream_options={"include_usage": True})
    body.pop("max_completion_tokens", None)
    body["max_tokens"] = max_tokens
    for k in ("top_p", "top_k", "seed", "n"):
        body.pop(k, None)
    headers = {**rec.get("headers", {}), "Content-Type": "application/json"}
    req = urllib.request.Request(url.rstrip("/") + rec["path"], data=json.dumps(body).encode(),
                                 headers=headers)
    t0 = time.perf_counter()
    t_first = t_last = None
    usage = None
    text = []
    chunks = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if d.get("tool_calls"):
                    piece += json.dumps(d["tool_calls"])
                piece += ch.get("text") or ""
                if piece:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
                    text.append(piece)
    usage = usage or {}
    n = usage.get("completion_tokens") or chunks
    details = usage.get("prompt_tokens_details") or {}
    out = "".join(text)
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "completion_tokens": n,
        "ttft_s": round(t_first - t0, 4) if t_first else None,
        "decode_tok_s": round((n - 1) / (t_last - t_first), 2) if n > 1 and t_last and t_last > t_first else None,
        "e2e_s": round((t_last or time.perf_counter()) - t0, 3),
        "loop": loop_flag(out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.dir, "[0-9]*.json")))]
    rows = []
    t0 = time.perf_counter()
    for i, rec in enumerate(recs, 1):
        try:
            r = run(a.url, rec, a.model, a.max_tokens)
        except Exception as e:  # a failed request is a result, not a crash
            r = {"error": f"{type(e).__name__}: {e}"[:300]}
        r = {"label": a.label, "req": i, **r}
        rows.append(r)
        print(json.dumps(r), flush=True)
    ok = [r for r in rows if r.get("ttft_s") is not None]
    ttft = [r["ttft_s"] for r in ok]
    dec = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s")]
    print(json.dumps({
        "label": a.label, "summary": True, "requests": len(rows), "failed": len(rows) - len(ok),
        "wall_s": round(time.perf_counter() - t0, 2),
        "ttft_first_s": ttft[0] if ttft else None,
        "ttft_rest_median_s": round(statistics.median(ttft[1:]), 3) if len(ttft) > 1 else None,
        "ttft_rest_max_s": max(ttft[1:]) if len(ttft) > 1 else None,
        "decode_median_tok_s": round(statistics.median(dec), 2) if dec else None,
        "loops": sum(1 for r in ok if r.get("loop")),
    }), flush=True)


if __name__ == "__main__":
    main()
