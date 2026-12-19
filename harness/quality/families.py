"""Model families the quality runner supports.

One table, keyed like `rust/tachyon-core/src/architecture.rs`: a checkpoint
belongs to the family whose `architectures` entry its `config.json` names. A
test keeps the two lists equal, so a family that `serve` learns also needs a
row here (and a release-checklist entry in `docs/QUALITY.md`).

The runner talks to `/v1/completions` with raw prompts, so no chat template is
involved. What differs per family is the independent implementation the
candidate is compared with, how that implementation spells its logprobs, the
KV-cache mode the engine can run, and the weight precision label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class FamilyError(RuntimeError):
    pass


@dataclass(frozen=True)
class Family:
    name: str
    # `architectures` entries of config.json that identify the family.
    architectures: tuple[str, ...]
    # The implementation a candidate is compared against, and its logprobs
    # dialect on /v1/completions ("mlx": logprobs=true + top_logprobs;
    # "tachyon": logprobs=K).
    reference: str
    reference_dialect: str
    # KV-cache mode the engine runs for this family (a label the runner
    # attests; the engine decides what it really does).
    served_kv_quant: str
    # Weight precision label of the candidate, for the report.
    quant: str
    # Environment variable that names the checkpoint directory.
    dir_env: str


FAMILIES: dict[str, Family] = {
    "qwen4": Family(
        name="qwen4",
        architectures=("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"),
        reference="mlx_lm (fp16 KV, same checkpoint), served by mlx_lm.server",
        reference_dialect="mlx",
        served_kv_quant="q8",
        quant="affine-4bit-g64",
        dir_env="TACHYON_QWEN4_DIR",
    ),
    "zaya": Family(
        name="zaya",
        architectures=("ZayaForCausalLM",),
        # mlx_lm does not serve ZAYA. The independent implementation is the
        # bf16 libtorch backend (ATen ops, no quantization), whose goldens
        # come from the HF transformers model; it speaks the tachyon dialect.
        reference="tachyon-cli serve --backend torch (bf16, unquantized)",
        reference_dialect="tachyon",
        # The engine quantizes ZAYA weights (TACHYON_ZAYA_BITS) and keeps the
        # KV cache and conv state unquantized.
        served_kv_quant="none",
        quant="affine-8bit-g64",
        dir_env="TACHYON_ZAYA_DIR",
    ),
    "glimmer": Family(
        name="glimmer",
        architectures=("MuseGlimmerForConditionalGeneration",),
        # llama.cpp reads the same Q4_K GGUF, so the weights are equal and the
        # KLD measures the kernels. It takes logprobs=K.
        reference="llama-server (same Q4_K GGUF)",
        reference_dialect="tachyon",
        served_kv_quant="none",
        quant="gguf-q4_k",
        dir_env="TACHYON_GLIMMER_DIR",
    ),
}


def family_for_architectures(names: list[str]) -> Family | None:
    """The one family the names identify; None for none or a mix."""
    found = {family.name for family in FAMILIES.values()
             if any(name in family.architectures for name in names)}
    return FAMILIES[found.pop()] if len(found) == 1 else None


def read_config(model_dir: str | None) -> dict[str, Any] | None:
    if not model_dir:
        return None
    path = Path(model_dir) / "config.json"
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def max_position(config: dict[str, Any] | None) -> int | None:
    """`max_position_embeddings`, top level first, then `text_config`."""
    if not config:
        return None
    for block in (config, config.get("text_config")):
        if isinstance(block, dict):
            value = block.get("max_position_embeddings")
            if isinstance(value, int) and value > 0:
                return value
    return None


def resolve(requested: str | None, model_dir: str | None) -> tuple[Family, list[str]]:
    """The family of this run and the architectures its config names.

    `requested` is `--family` ("auto" or None: take it from `--model-dir`).
    A requested family that the checkpoint's config contradicts is refused.
    """
    config = read_config(model_dir)
    names = [name for name in (config or {}).get("architectures", [])
             if isinstance(name, str)]
    detected = family_for_architectures(names) if config else None
    if requested in (None, "auto"):
        if detected is None:
            where = f"{model_dir}/config.json" if model_dir else "no --model-dir"
            raise FamilyError(
                f"cannot tell the model family from {where} (architectures "
                f"{names or 'unreadable'}); pass --family "
                f"{'|'.join(FAMILIES)} and a --model-dir of a supported checkpoint")
        return detected, names
    if requested not in FAMILIES:
        raise FamilyError(f"unknown family {requested!r}; supported: "
                          f"{', '.join(FAMILIES)}")
    if config is not None and detected is not None and detected.name != requested:
        raise FamilyError(f"--family {requested} but {model_dir}/config.json "
                          f"names {names} ({detected.name})")
    if config is not None and detected is None:
        raise FamilyError(f"{model_dir}/config.json architectures {names} are "
                          f"not a supported {requested} checkpoint")
    return FAMILIES[requested], names
