#!/usr/bin/env python3
"""Copy to an Android device over adb only what a mesh worker for layers A..B
reads (docs/MESH.md):

    tools/mesh/push_span.py SERIAL A..B [SRC_DIR] [DEVICE_DIR]

SRC_DIR defaults to TACHYON_QWEN4_DIR or ~/.cache/qwen4-35b, DEVICE_DIR to
/data/local/tmp/qwen4-35b. Every shard becomes a sparse file of its real size
with its real header, so the checkpoint fingerprint matches the head's; the
byte ranges of the span's tensors (with the embedding on a first span, the
mixer and lm_head on a last one) are copied in, 1 MiB aligned. Copied ranges
are recorded on the device, so a rerun or another span skips them."""
import json, os, re, struct, subprocess, sys, tempfile

if len(sys.argv) < 3:
    sys.exit(__doc__)
serial, span = sys.argv[1], sys.argv[2]
a, b = map(int, span.split(".."))
SRC = sys.argv[3] if len(sys.argv) > 3 else os.environ.get(
    "TACHYON_QWEN4_DIR", os.path.expanduser("~/.cache/qwen4-35b"))
DST = sys.argv[4] if len(sys.argv) > 4 else "/data/local/tmp/qwen4-35b"
MIB = 1 << 20


def adb(*args, out=False):
    r = subprocess.run(["adb", "-s", serial, *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"adb {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip() if out else None


cfg = json.load(open(f"{SRC}/config.json"))
n_layers = cfg.get("text_config", cfg)["num_hidden_layers"]
idx = json.load(open(f"{SRC}/model.safetensors.index.json"))


def wanted(name):
    m = re.match(r"(?:language_model\.)?model\.layers\.(\d+)\.", name)
    if m:
        return a <= int(m.group(1)) < b
    if "vision" in name:
        return False
    if name.startswith("model.embed_tokens"):
        return a == 0
    if name.startswith(("lm_head", "model.hyper_connection_mixer", "model.norm")):
        return b == n_layers
    return False


adb("shell", f"mkdir -p {DST}")
adb("push", f"{SRC}/config.json", f"{SRC}/model.safetensors.index.json", DST + "/")
done = set(adb("shell", f"cat {DST}/.ranges 2>/dev/null || true", out=True).split())
total = 0
for shard in sorted(set(idx["weight_map"].values())):
    path = f"{SRC}/{shard}"
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    base = 8 + n
    spans = sorted(
        (base + t["data_offsets"][0], base + t["data_offsets"][1])
        for k, t in head.items()
        if k != "__metadata__" and wanted(k)
    )
    ranges = []
    for lo, hi in spans:
        lo, hi = lo // MIB * MIB, min(size, -(-hi // MIB) * MIB)
        if ranges and lo <= ranges[-1][1] + 64 * MIB:
            ranges[-1][1] = max(ranges[-1][1], hi)
        else:
            ranges.append([lo, hi])
    have = adb("shell", f"stat -c %s {DST}/{shard} 2>/dev/null || echo 0", out=True)
    if have != str(size):
        adb("shell", f"rm -f {DST}/.ranges")
        done.clear()
        with tempfile.NamedTemporaryFile(delete=False) as t, open(path, "rb") as f:
            t.write(f.read(base))
        adb("push", t.name, f"{DST}/{shard}")
        adb("shell", f"truncate -s {size} {DST}/{shard}")
        os.unlink(t.name)
    for lo, hi in ranges:
        key = f"{shard}:{lo}:{hi}"
        if key in done:
            continue
        with tempfile.NamedTemporaryFile(delete=False) as t, open(path, "rb") as f:
            f.seek(lo)
            left = hi - lo
            while left:
                chunk = f.read(min(left, 64 * MIB))
                t.write(chunk)
                left -= len(chunk)
        print(f"{shard}: {(hi - lo) / 1e9:.2f} GB at {lo}", flush=True)
        adb("push", t.name, f"{DST}/.part")
        os.unlink(t.name)
        adb("shell", f"dd if={DST}/.part of={DST}/{shard} bs={MIB} seek={lo // MIB} conv=notrunc 2>/dev/null && rm {DST}/.part && echo {key} >> {DST}/.ranges")
        total += hi - lo
print(f"span {span}: {total / 1e9:.2f} GB copied")
print(adb("shell", f"du -sh {DST}", out=True))
