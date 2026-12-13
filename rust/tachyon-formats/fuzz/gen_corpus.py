#!/usr/bin/env python3
"""Regenerate the checked-in fuzz seed corpora.

Every seed is a few hundred bytes and is built byte by byte here so the corpus
does not depend on any external model files. The GGUF and safetensors layouts
match the fixtures in ../tests/: the crate has no encoder, so this script is the
only thing that writes the on-disk formats.

Run from this directory:

    python3 gen_corpus.py

The valid seeds parse; the truncated ones must be rejected.
"""

import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALIGNMENT = 32

GGML_Q4_K = 12
GGML_Q6_K = 14
Q4_K_BLOCK_BYTES = 144
Q6_K_BLOCK_BYTES = 210


# ---------------------------------------------------------------- GGUF

def u32(value: int) -> bytes:
    return struct.pack("<I", value)


def u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def ustr(text: str) -> bytes:
    raw = text.encode()
    return u64(len(raw)) + raw


def kv_u32(key: str, value: int) -> bytes:
    return ustr(key) + u32(4) + u32(value)


def kv_str(key: str, value: str) -> bytes:
    return ustr(key) + u32(8) + ustr(value)


def tensor(name: str, dims: list[int], ggml_type: int, offset: int) -> bytes:
    out = ustr(name) + u32(len(dims))
    for dim in dims:
        out += u64(dim)
    return out + u32(ggml_type) + u64(offset)


def gguf(version: int, kv: list[bytes], tensors: list[bytes], data: bytes) -> bytes:
    out = b"GGUF" + u32(version) + u64(len(tensors)) + u64(len(kv))
    for entry in kv:
        out += entry
    for entry in tensors:
        out += entry
    out += b"\0" * ((-len(out)) % ALIGNMENT)
    return out + data


def pattern(n: int, step: int) -> bytes:
    """Deterministic nonzero block payload; content is not validated by parse."""
    return bytes((i * step + 11) & 0xFF for i in range(n))


def minimal_gguf() -> bytes:
    kv = [kv_u32("general.alignment", ALIGNMENT), kv_str("general.name", "tachyon-fixture")]
    tensors = [tensor("token_embd.weight", [2, 2], 0, 0)]
    data = struct.pack("<4f", 1.0, -2.0, 3.5, 0.25)
    return gguf(3, kv, tensors, data)


def quant_gguf() -> bytes:
    kv = [kv_u32("general.alignment", ALIGNMENT)]
    tensors = [
        tensor("q4k.weight", [256], GGML_Q4_K, 0),
        tensor("q6k.weight", [256], GGML_Q6_K, Q4_K_BLOCK_BYTES),
    ]
    data = pattern(Q4_K_BLOCK_BYTES, 37) + pattern(Q6_K_BLOCK_BYTES, 53)
    return gguf(3, kv, tensors, data)


# ---------------------------------------------------------------- safetensors

def safetensors(entries: list[tuple[str, str, list[int], bytes]], metadata: dict[str, str]) -> bytes:
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    payload = bytearray()
    for name, dtype, shape, data in entries:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        payload += data
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    return u64(len(header_bytes)) + header_bytes + bytes(payload)


def two_tensor_safetensors() -> bytes:
    return safetensors(
        [
            ("a.weight", "F32", [2, 2], struct.pack("<4f", 1.0, -1.0, 0.5, 0.25)),
            ("b.weight", "F16", [3], bytes([0x00, 0x3C, 0x00, 0x40, 0x00, 0x42])),
        ],
        {"format": "pt"},
    )


def fp8_safetensors() -> bytes:
    return safetensors(
        [
            ("proj.weight", "F8_E4M3", [2, 4], pattern(8, 17)),
            ("proj.weight_scale", "F32", [1], struct.pack("<f", 0.125)),
        ],
        {"quant_method": "fp8"},
    )


# ---------------------------------------------------------------- corpus

def write(root: str, name: str, content: bytes) -> None:
    path = HERE / "corpus" / root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    print(f"{root}/{name}: {len(content)} bytes")


def main() -> None:
    minimal = minimal_gguf()
    quant = quant_gguf()
    two = two_tensor_safetensors()
    fp8 = fp8_safetensors()

    write("gguf_parse", "minimal_f32.gguf", minimal)
    write("gguf_parse", "quant_q4k_q6k.gguf", quant)
    write("gguf_parse", "truncated_header.gguf", minimal[:20])
    write("gguf_parse", "truncated_data.gguf", minimal[:-8])

    write("safetensors_parse", "two_tensor.safetensors", two)
    write("safetensors_parse", "fp8_e4m3.safetensors", fp8)
    write("safetensors_parse", "truncated_header.safetensors", two[:10])
    write("safetensors_parse", "truncated_payload.safetensors", two[:-4])

    write("dequant", "quant_q4k_q6k.gguf", quant)
    write("dequant", "minimal_f32.gguf", minimal)


if __name__ == "__main__":
    main()
