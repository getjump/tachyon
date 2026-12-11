"""A tiny MTP head for the tiny checkpoint, in the layout of the converted
Qwen4 head (`model.layers.<slot>.*` for its decoder layer, `mtp.*` for the
rest, `MTP.json` naming the slot). The layer is a copy of the tiny model's
full-attention layer and the projections are random: the head predicts nothing
useful, the tests only need it to run and to keep the state consistent.

Run with the repo's mlx venv:
    ../../../.venv/bin/python gen_tiny_mtp.py tiny tiny-mtp        # layer 2
    ../../../.venv/bin/python gen_tiny_mtp.py tiny-full tiny-full-mtp 3
"""

import json
import sys
from pathlib import Path

import mlx.core as mx

SLOT = 3


def main(src: Path, out: Path, layer: int = 2) -> None:
    mx.random.seed(20261211)
    weights = mx.load(str(src / "model.safetensors"))
    config = json.loads((src / "config.json").read_text())["text_config"]
    d, hc = config["hidden_size"], config["hc_count"]
    keep = {}
    for name, value in weights.items():
        head = f"model.layers.{layer}."
        if name.startswith(head) and ".ple." not in name:
            keep[f"model.layers.{SLOT}." + name[len(head):]] = value
        if name.startswith("model.hyper_connection_mixer."):
            keep["mtp." + name[len("model."):]] = value

    def quantized(prefix: str, rows: int, cols: int) -> None:
        w = (0.05 * mx.random.normal((rows, cols))).astype(mx.bfloat16)
        q, scales, biases = mx.quantize(w, group_size=64, bits=4)
        keep[prefix + ".weight"] = q
        keep[prefix + ".scales"] = scales
        keep[prefix + ".biases"] = biases

    quantized("mtp.fc_embedding", d, d)
    quantized("mtp.fc_hidden", d, d)
    keep["mtp.pre_fc_norm_embedding.weight"] = (
        1.0 + 0.2 * mx.random.normal((d,))
    ).astype(mx.bfloat16)
    keep["mtp.pre_fc_norm_hidden.weight"] = (
        1.0 + 0.2 * mx.random.normal((hc * d,))
    ).astype(mx.bfloat16)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "model.safetensors"), keep, {"format": "mlx"})
    (out / "MTP.json").write_text(json.dumps({"layer": SLOT, "bits": 4, "group_size": 64}) + "\n")
    print("wrote", out, len(keep), "tensors")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2)
