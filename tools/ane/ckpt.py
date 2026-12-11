"""Byte-range reader for the 4-bit affine g64 Qwen4 checkpoint (no model load) and the checkpoint identity."""
import json, os, struct
import numpy as np

FNV_OFF = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3


def fnv1a64(data, h=FNV_OFF):
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def identity(ck):
    """FNV-1a 64 over model.safetensors.index.json bytes then 'name:size\\n' of every sorted *.safetensors shard.
    The Rust loader (tachyon-model qwen4/ane.rs) computes the same value."""
    h = fnv1a64(open(f"{ck}/model.safetensors.index.json", "rb").read())
    for n in sorted(f for f in os.listdir(ck) if f.endswith(".safetensors")):
        h = fnv1a64(f"{n}:{os.path.getsize(os.path.join(ck, n))}\n".encode(), h)
    return h


class Ckpt:
    def __init__(self, ck):
        self.ck = ck
        self.idx = json.load(open(f"{ck}/model.safetensors.index.json"))["weight_map"]
        self.hdr = {}

    def _header(self, shard):
        if shard not in self.hdr:
            with open(f"{self.ck}/{shard}", "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.hdr[shard] = (n, json.loads(f.read(n)))
        return self.hdr[shard]

    def read_tensor(self, name):
        shard = self.idx[name]
        n, h = self._header(shard)
        meta = h[name]
        s, e = meta["data_offsets"]
        with open(f"{self.ck}/{shard}", "rb") as f:
            f.seek(8 + n + s)
            raw = f.read(e - s)
        dt = {"U32": np.uint32, "BF16": np.uint16}[meta["dtype"]]
        return np.frombuffer(raw, dtype=dt).reshape(meta["shape"])

    def shape(self, name):
        n, h = self._header(self.idx[name])
        return h[name]["shape"]

    def dequant(self, prefix, n0=0, n1=None):
        """Exact affine dequantisation (scales/biases bf16 -> f32 first) of output rows [n0,n1), f32 [n, K]."""
        wq = self.read_tensor(prefix + ".weight")
        sc = self.read_tensor(prefix + ".scales")
        bi = self.read_tensor(prefix + ".biases")
        n1 = wq.shape[0] if n1 is None else n1
        wq, sc, bi = wq[n0:n1], sc[n0:n1], bi[n0:n1]
        n, kw = wq.shape
        k = kw * 8
        q = ((wq[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).reshape(n, k).astype(np.float32)
        f = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
        return (q.reshape(n, k // 64, 64) * f(sc)[:, :, None] + f(bi)[:, :, None]).reshape(n, k)
