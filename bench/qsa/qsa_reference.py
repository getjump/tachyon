#!/usr/bin/env python3
"""QSA parity oracle on synthetic tensors (no checkpoint).

Runs the reference ``mlx_lm`` code on deterministic inputs and records an
FNV-1a 64 hash of every output, so the Rust port
(``rust/tachyon-model/src/qwen4/qsa.rs``, tests ``qsa_*_match_reference``) can
regenerate the same inputs and check its bits:

- ``kernel``: ``mlx_lm.kernels.sparse_attention.indexed_attention``;
- ``indexer``: ``QSAIndexer.__call__`` with a ``KVCache`` over prefill chunks
  and decode steps across the key budget (``tok`` and ``valid``);
- ``attention``: ``Attention.__call__`` with ``CacheList(KVCache(), KVCache())``
  (dense below the budget, the sparse kernel / take + SDPA / masked SDPA past
  it), the model's mask (``"causal"`` for S > 1, ``None`` for S = 1).

Regenerate the golden file (run from the repo root):

    .venv/bin/python -I bench/qsa/qsa_reference.py golden \\
        --out rust/tachyon-model/src/qwen4/golden/qsa_reference.json \\
        [--dump /tmp/qsa-ref]

Max-abs diff against a Rust dump (``TACHYON_QSA_DUMP=/tmp/qsa-got cargo test
-p tachyon-model qsa_``):

    .venv/bin/python -I bench/qsa/qsa_reference.py compare \\
        --ref /tmp/qsa-ref --got /tmp/qsa-got

Inputs: ``rnd(seed, n, scale)`` is splitmix64 of ``(seed << 32) + i``, its top
24 bits as a float in [-scale, scale) (exact in f32, ``scale`` a power of two),
then ``astype(bfloat16)`` in MLX on both sides.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.kernels import sparse_attention
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import Attention, QSAIndexer

M64 = (1 << 64) - 1

# Kernel cases: production head layout (16 heads, 2 kv heads, 256 dims).
KERNEL_CASES = [
    dict(name="kernel_topk2052", heads=16, kv_heads=2, dim=256, L=37, N=900,
         topk=2052, scale=0.0625, seed=11),
    dict(name="kernel_topk68", heads=16, kv_heads=2, dim=256, L=5, N=300,
         topk=68, scale=0.0625, seed=12),
]

INDEXER = dict(hidden=256, n_heads=4, head_dim=128, budget=64, ratio=4,
               rope_dim=64, theta=1.0e7, eps=1e-6)

INDEXER_CASES = [
    dict(name="indexer_chunks", batch=1, seed=21,
         schedule=[50, 37, 1, 1, 1, 1, 1, 1, 16, 17, 1, 1, 3, 2, 1]),
    dict(name="indexer_two_key_blocks", batch=1, seed=22,
         schedule=[1024] * 16 + [32, 1, 1, 20, 1]),
    dict(name="indexer_batch2", batch=2, seed=23, schedule=[30, 40, 1, 1, 5]),
    # The checkpoint's budget: k = 512 picks, 2052 positions per query.
    dict(name="indexer_budget2048", batch=1, seed=24, budget=2048,
         schedule=[2048, 2048, 1, 1, 17, 2048, 1]),
]

ATTENTION = dict(heads=16, kv_heads=2, head_dim=256)

ATTENTION_CASES = [
    dict(name="attention_kernel", batch=1, seed=31,
         schedule=[50, 37, 1, 1, 1, 20, 1, 2, 1]),
    dict(name="attention_masked_batch2", batch=2, seed=32, schedule=[30, 40, 1, 1]),
    dict(name="attention_below_then_above", batch=1, seed=33,
         schedule=[30, 20, 30, 1, 1]),
    dict(name="attention_budget2048", batch=1, seed=34, budget=2048,
         schedule=[2048, 2047, 1, 1, 1, 30, 1]),
]


def rnd(seed: int, n: int, scale: float) -> np.ndarray:
    i = np.arange(n, dtype=np.uint64)
    z = np.uint64((seed << 32) & M64) + i
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    top = (z >> np.uint64(40)).astype(np.int64) - (1 << 23)
    return (top.astype(np.float64) / float(1 << 23) * scale).astype(np.float32)


def irnd(seed: int, n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.uint64)
    z = np.uint64((seed << 32) & M64) + i
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(33)).astype(np.int64)


def bf16(seed: int, shape, scale: float) -> mx.array:
    n = int(np.prod(shape))
    return mx.array(rnd(seed, n, scale).reshape(shape)).astype(mx.bfloat16)


def fnv(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & M64
    return f"{h:016x}"


def raw(a: mx.array) -> bytes:
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16)).astype("<u2").tobytes()
    if a.dtype == mx.bool_:
        return np.array(a).astype(np.uint8).tobytes()
    if a.dtype == mx.int32:
        return np.array(a).astype("<i4").tobytes()
    raise ValueError(f"no hash for {a.dtype}")


class Recorder:
    def __init__(self, dump: Path | None):
        self.dump = dump
        if dump is not None:
            dump.mkdir(parents=True, exist_ok=True)

    def entry(self, tag: str, a: mx.array) -> dict:
        mx.eval(a)
        data = raw(a)
        if self.dump is not None:
            (self.dump / f"{tag}.bin").write_bytes(data)
        return {"shape": list(a.shape), "dtype": str(a.dtype).split(".")[-1],
                "fnv": fnv(data)}


def kernel_case(case: dict, rec: Recorder) -> dict:
    H, G, D = case["heads"], case["kv_heads"], case["dim"]
    L, N, K, s = case["L"], case["N"], case["topk"], case["seed"]
    q = bf16(s * 10 + 1, (H, L, D), 2.0)
    k = bf16(s * 10 + 2, (G, N, D), 2.0)
    v = bf16(s * 10 + 3, (G, N, D), 2.0)
    idx = (irnd(s * 10 + 4, L * K) % (N + 64) - 32).reshape(L, K)
    idx[0, :] = -1
    idx = mx.array(idx.astype(np.int32))
    out = sparse_attention.indexed_attention(q, k, v, idx, case["scale"])
    assert out is not None, "indexed_attention refused the inputs"
    return {**case, "out": rec.entry(case["name"], out)}


def text_args(batch_heads: dict, budget: int | None = None) -> SimpleNamespace:
    ix = dict(INDEXER, budget=budget or INDEXER["budget"])
    return SimpleNamespace(
        hidden_size=ix["hidden"],
        num_attention_heads=batch_heads["heads"],
        num_key_value_heads=batch_heads["kv_heads"],
        head_dim=batch_heads["head_dim"],
        rms_norm_eps=ix["eps"],
        partial_rotary_factor=ix["rope_dim"] / batch_heads["head_dim"],
        rope_theta=ix["theta"],
        indexer_n_heads=ix["n_heads"],
        indexer_kv_heads=1,
        indexer_head_dim=ix["head_dim"],
        indexer_budget=ix["budget"],
        indexer_compress_ratio=ix["ratio"],
        sparse_attention=True,
        sparse_prefill_min_context=32768,
        sparse_prefill_fused=True,
    )


def set_indexer(indexer: QSAIndexer, seed: int) -> None:
    ix = INDEXER
    rows = (ix["n_heads"] + 1) * ix["head_dim"]
    indexer.index_qk_proj.weight = bf16(seed * 100 + 1, (rows, ix["hidden"]), 0.125)
    indexer.q_layernorm.weight = bf16(seed * 100 + 2, (ix["head_dim"],), 2.0)
    indexer.k_layernorm.weight = bf16(seed * 100 + 3, (ix["head_dim"],), 2.0)


def indexer_case(case: dict, rec: Recorder) -> dict:
    args = text_args(ATTENTION, case.get("budget"))
    indexer = QSAIndexer(args)
    set_indexer(indexer, case["seed"])
    nn.quantize(indexer, group_size=64, bits=4)
    indexer.eval()
    cache = KVCache()
    steps = []
    B = case["batch"]
    for j, S in enumerate(case["schedule"]):
        x = bf16(case["seed"] * 100 + 10 + j, (B, S, INDEXER["hidden"]), 4.0)
        sel = indexer(x, cache)
        if sel is None:
            mx.eval(cache.keys, cache.values)
            steps.append({"s": S, "selected": False})
            continue
        tok, valid = sel
        tag = f"{case['name']}.{j}"
        steps.append({"s": S, "selected": True,
                      "tok": rec.entry(tag + ".tok", tok),
                      "valid": rec.entry(tag + ".valid", valid)})
    return {**case, "steps": steps}


def attention_case(case: dict, rec: Recorder) -> dict:
    args = text_args(ATTENTION, case.get("budget"))
    attn = Attention(args)
    s = case["seed"]
    hd, nh, nkv, hid = ATTENTION["head_dim"], ATTENTION["heads"], ATTENTION["kv_heads"], INDEXER["hidden"]
    attn.q_proj.weight = bf16(s * 100 + 4, (nh * hd * 2, hid), 0.125)
    attn.k_proj.weight = bf16(s * 100 + 5, (nkv * hd, hid), 0.125)
    attn.v_proj.weight = bf16(s * 100 + 6, (nkv * hd, hid), 0.125)
    attn.o_proj.weight = bf16(s * 100 + 7, (hid, nh * hd), 0.125)
    attn.q_norm.weight = bf16(s * 100 + 8, (hd,), 2.0)
    attn.k_norm.weight = bf16(s * 100 + 9, (hd,), 2.0)
    set_indexer(attn.indexer, s)
    nn.quantize(attn, group_size=64, bits=4)
    attn.eval()
    cache = CacheList(KVCache(), KVCache())
    steps = []
    B = case["batch"]
    for j, S in enumerate(case["schedule"]):
        x = bf16(s * 100 + 10 + j, (B, S, hid), 4.0)
        mask = "causal" if S > 1 else None
        out = attn(x, mask=mask, cache=cache)
        steps.append({"s": S, "out": rec.entry(f"{case['name']}.{j}", out)})
    return {**case, "steps": steps}


def golden(args) -> None:
    rec = Recorder(Path(args.dump) if args.dump else None)
    result = {
        "mlx": mx.__version__,
        "variant": sparse_attention.default_variant(),
        "architecture": mx.device_info(mx.gpu).get("architecture", ""),
        "indexer": INDEXER,
        "attention": ATTENTION,
        "kernel_cases": [kernel_case(c, rec) for c in KERNEL_CASES],
        "indexer_cases": [indexer_case(c, rec) for c in INDEXER_CASES],
        "attention_cases": [attention_case(c, rec) for c in ATTENTION_CASES],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {out}")


def compare(args) -> None:
    ref, got = Path(args.ref), Path(args.got)
    worst = 0.0
    names = sorted(p.name for p in ref.glob("*.bin"))
    missing = 0
    for name in names:
        g = got / name
        if not g.is_file():
            missing += 1
            continue
        a, b = (ref / name).read_bytes(), g.read_bytes()
        if name.endswith((".tok.bin", ".valid.bin")):
            dt = np.int32 if name.endswith(".tok.bin") else np.uint8
            x, y = np.frombuffer(a, dt), np.frombuffer(b, dt)
            diff = int(np.count_nonzero(x != y)) if x.shape == y.shape else -1
            print(f"{name}: {x.size} entries, {diff} differ")
            if diff:
                first = int(np.argmax(x != y)) if diff > 0 else -1
                print(f"  first difference at flat index {first}")
                worst = max(worst, float("inf"))
            continue
        x = np.frombuffer(a, np.uint16).astype(np.uint32) << 16
        y = np.frombuffer(b, np.uint16).astype(np.uint32) << 16
        x, y = x.view(np.float32), y.view(np.float32)
        if x.shape != y.shape:
            print(f"{name}: shape differs")
            worst = float("inf")
            continue
        d = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0
        bits = int(np.count_nonzero(np.frombuffer(a, np.uint16) != np.frombuffer(b, np.uint16)))
        print(f"{name}: {x.size} values, max abs diff {d}, {bits} bit patterns differ")
        worst = max(worst, d)
    print(f"files {len(names)}, missing in got {missing}, worst max abs diff {worst}")
    sys.exit(0 if worst == 0.0 and missing == 0 else 1)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("golden")
    g.add_argument("--out", required=True)
    g.add_argument("--dump")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--got", required=True)
    args = p.parse_args()
    golden(args) if args.cmd == "golden" else compare(args)


if __name__ == "__main__":
    main()
