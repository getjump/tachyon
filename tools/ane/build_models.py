#!/usr/bin/env python3
"""Build the Core ML models of the GPU+ANE prefill split from the checkpoint, offline.

  python3 tools/ane/build_models.py --ckpt ~/.cache/qwen4-35b [--s 1024] [--ratio 0.45] [--jobs 3] [--out ROOT]

Per layer and compiled row count S: GDN layers get `qkvz` (in_proj_qkv + in_proj_z sharing one input, one Core ML call) and
`out` (out_proj, two K=2048 halves summed); full-attention layers get `q` (q_proj) and `o` (o_proj, ksplit2). Every model
computes the ANE share of the output columns, [n_gpu, N) of the projection, from exact fp16 dequantised weights; the GPU keeps
columns [0, n_gpu) on the 4-bit kernel. Split rule n_gpu = round(ratio * N / 64) * 64 (recorded in the manifest, which the
engine trusts over its own arithmetic). Models are compiled (.mlmodelc) here so the engine only loads.

Output dir: ROOT/<ident>-r<pct>-s<S..>/ with manifest.json and a copy of the bridge library the engine loads; ident =
ckpt.identity (FNV-1a 64 of the weight index and shard sizes), the engine recomputes it and refuses a dir that does not match.
"""
import argparse, ctypes, json, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ckpt as ckmod

BUILD_VERSION = 1
BLOCK_MB = 4.0


def n_gpu(n, r):
    return int(round(r * n / 64)) * 64


def dir_name(ident, pct, ss):
    return f"{ident:016x}-r{pct:03d}-s{'_'.join(str(s) for s in ss)}"


def build_one(job):
    """job: dict(out, tensors=[(prefix, n0, n1)], s, ksplit, ck)."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types as miltypes
    c = ckmod.Ckpt(job["ck"])
    mats = [c.dequant(p, n0, n1) for p, n0, n1 in job["tensors"]]
    k = mats[0].shape[1]
    assert all(m.shape[1] == k for m in mats)
    s = job["s"]
    blist = []
    for mi, m in enumerate(mats):
        n = m.shape[0]
        nb = max(1, int(np.ceil(n * k * 2 / (BLOCK_MB * 1024 * 1024))))
        bd = (np.linspace(0, n, nb + 1).astype(int) // 8) * 8
        bd[-1] = n
        blist += [(mi, int(bd[i]), int(bd[i + 1])) for i in range(nb)]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s), dtype=miltypes.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        outs = []
        for i, (mi, lo, hi) in enumerate(blist):
            if job["ksplit"]:
                kc = k // 2
                y = None
                for j in range(2):
                    xs = mb.slice_by_index(x=x, begin=[0, j * kc, 0, 0], end=[1, (j + 1) * kc, 1, s])
                    wj = mats[mi][lo:hi, j * kc:(j + 1) * kc].astype(np.float16).reshape(hi - lo, kc, 1, 1)
                    yj = mb.conv(x=xs, weight=mb.const(val=wj), strides=[1, 1])
                    y = yj if y is None else mb.add(x=y, y=yj)
            else:
                w16 = mats[mi][lo:hi].astype(np.float16).reshape(hi - lo, k, 1, 1)
                y = mb.conv(x=x, weight=mb.const(val=w16), strides=[1, 1], name=f"blk{i:03d}")
            outs.append(mb.identity(x=y, name=f"y{i:03d}"))
        return tuple(outs)

    m = ct.convert(prog, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE, minimum_deployment_target=ct.target.iOS18)
    pkg = job["out"] + ".mlpackage"
    shutil.rmtree(pkg, ignore_errors=True)
    m.save(pkg)
    lib = ctypes.CDLL(job["lib"])
    lib.ane_compile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    err = ctypes.create_string_buffer(1024)
    if lib.ane_compile(pkg.encode(), (job["out"] + ".mlmodelc").encode(), err, 1024) != 0:
        raise RuntimeError(f"compile {pkg}: {err.value.decode()}")
    shutil.rmtree(pkg)
    return job["out"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.expanduser("~/.cache/qwen4-35b"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/tachyon/ane"))
    ap.add_argument("--s", type=int, nargs="+", default=[1024])
    ap.add_argument("--ratio", type=float, default=0.45, help="GPU share of the output columns")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--layers", type=int, nargs="*", help="only these layers (testing)")
    ap.add_argument("--lib", default=os.path.join(HERE, "build", "libane_bridge.dylib"))
    a = ap.parse_args()
    pct = int(round(a.ratio * 100))
    ratio = pct / 100.0
    ident = ckmod.identity(a.ckpt)
    ss = sorted(a.s)
    root = os.path.join(a.out, dir_name(ident, pct, ss))
    os.makedirs(root, exist_ok=True)
    ck = ckmod.Ckpt(a.ckpt)
    cfg = json.load(open(f"{a.ckpt}/config.json"))["text_config"]
    types = cfg["layer_types"]
    entries, jobs = [], []
    for li, lt in enumerate(types):
        if a.layers and li not in a.layers:
            continue
        if lt == "linear_attention":
            p = f"model.layers.{li}.linear_attn."
            ops = [("qkvz", [p + "in_proj_qkv", p + "in_proj_z"], False), ("out", [p + "out_proj"], True)]
        else:
            p = f"model.layers.{li}.self_attn."
            ops = [("q", [p + "q_proj"], False), ("o", [p + "o_proj"], True)]
        for name, tensors, ksplit in ops:
            shapes = [ck.shape(t + ".weight") for t in tensors]
            ns = [sh[0] for sh in shapes]
            k = shapes[0][1] * 8
            ngs = [n_gpu(n, ratio) for n in ns]
            for s in ss:
                fn = f"l{li:02d}_{name}_s{s}"
                entries.append(dict(layer=li, op=name, s=s, file=fn + ".mlmodelc", k=k, n=ns, n_gpu=ngs,
                                    ane_rows=sum(n - g for n, g in zip(ns, ngs)), ksplit=ksplit))
                if not os.path.isdir(os.path.join(root, fn + ".mlmodelc")):
                    jobs.append(dict(out=os.path.join(root, fn), s=s, ksplit=ksplit, ck=a.ckpt, lib=a.lib,
                                     tensors=[(t, g, n) for t, n, g in zip(tensors, ns, ngs)]))
    print(f"{len(entries)} models, {len(jobs)} to build, dir {root}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, out in enumerate(ex.map(build_one, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {os.path.basename(out)} {time.time() - t0:.0f}s", flush=True)
    man = dict(version=BUILD_VERSION, ckpt_identity=f"{ident:016x}", ratio_pct=pct, s=ss, layers=len(types),
               split_rule="n_gpu=round(ratio*N/64)*64; ANE columns [n_gpu,N); outputs of one model are the ANE blocks of each tensor in order",
               models=entries)
    json.dump(man, open(os.path.join(root, "manifest.json"), "w"), indent=1)
    shutil.copy2(a.lib, os.path.join(root, "libane_bridge.dylib"))
    print(f"done {len(entries)} models in {time.time() - t0:.0f}s: {root}")


if __name__ == "__main__":
    main()
