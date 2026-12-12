"""Tiny synthetic Qwen4 checkpoint in the MLX 4-bit affine g64 format, plus
mlx_lm reference logits, for the torch backend parity test.

Run with the repo's mlx venv (mlx + mlx_lm):
    ../../../.venv/bin/python gen_tiny.py tiny
and, for the MLX head parity test, `gen_tiny.py tiny-full full-last`.
Writes tiny/config.json, tiny/model.safetensors, tiny/reference.json and
tiny/reference_logits.f32 (one row of `vocab` f32 per step: the prefill's last
position, then each greedy decode step).
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map_with_path

from mlx_lm.models.qwen4_exp import Model, ModelArgs

TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "max_position_embeddings": 4096,
    "vocab_size": 512,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "rope_type": "default",
    },
    "eos_token_id": 7,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 64,
    "linear_value_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 64,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 64,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 1000,
    "ple_embed_dim": 256,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ],
    "output_gate_type": "sigmoid",
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}

PROMPT = [11, 300, 42, 7, 99, 7, 7, 250, 3, 480, 64, 17, 200]
DECODE_STEPS = 8


def main(out: Path, variant: str = "") -> None:
    if variant == "full-last":
        # A full-attention layer in the last slot, without a PLE: where an MTP
        # head's decoder layer is stored.
        TEXT["layer_types"] = [
            "linear_attention",
            "linear_attention",
            "full_attention",
            "full_attention",
        ]
    mx.random.seed(20261206)
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": TEXT,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
        "tie_word_embeddings": False,
    }
    model = Model(ModelArgs(model_type="qwen4_moe", text_config=TEXT))

    # Move the trivial inits so every term matters: norms around 1, a real
    # decay, a sharper lm_head so greedy choices are not near ties.
    def jitter(path, v):
        if path.endswith(("norm.weight", "layernorm.weight", "norm_key.weight",
                          "norm_query.weight", "norm_conv.weight")):
            return 1.0 + 0.2 * mx.random.normal(v.shape)
        if path.endswith("A_log"):
            return 0.5 * mx.random.normal(v.shape)
        if path.endswith("dt_bias"):
            return 0.5 * mx.random.normal(v.shape)
        if path.endswith("conv1d.weight"):
            return 0.5 * mx.random.normal(v.shape)
        if path == "lm_head.weight":
            return 6.0 * v
        return v

    model.update(tree_map_with_path(jitter, model.parameters()))
    model.set_dtype(mx.bfloat16)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: hasattr(m, "to_quantized")
        and not p.endswith("mlp.gate")
        and m.weight.shape[-1] % 64 == 0,
    )
    mx.eval(model.parameters())

    out.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights, {"format": "mlx"})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    cache = model.make_cache()
    rows = []
    logits = model(mx.array([PROMPT]), cache=cache)[0, -1].astype(mx.float32)
    rows.append(logits)
    tokens = []
    for _ in range(DECODE_STEPS):
        tok = int(mx.argmax(logits).item())
        tokens.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[0, -1].astype(mx.float32)
        rows.append(logits)
    ref = mx.stack(rows)
    mx.eval(ref)
    import numpy as np

    np.asarray(ref).astype("<f4").tofile(out / "reference_logits.f32")

    # The same weights with f32 activations on the CPU: the "truth" that bf16
    # implementations (MLX's and ours) both approximate. Teacher-forced along
    # the bf16 greedy tokens so the rows line up.
    mx.set_default_device(mx.cpu)
    model.update(
        tree_map_with_path(
            lambda _, v: v.astype(mx.float32) if v.dtype == mx.bfloat16 else v,
            model.parameters(),
        )
    )
    cache = model.make_cache()
    truth = [model(mx.array([PROMPT]), cache=cache)[0, -1]]
    for tok in tokens:
        truth.append(model(mx.array([[tok]]), cache=cache)[0, -1])
    truth = mx.stack(truth).astype(mx.float32)
    mx.eval(truth)
    np.asarray(truth).astype("<f4").tofile(out / "truth_f32_logits.f32")
    (out / "reference.json").write_text(
        json.dumps(
            {
                "prompt": PROMPT,
                "greedy": tokens,
                "rows": len(rows),
                "vocab": TEXT["vocab_size"],
                "device": str(mx.default_device()),
                "mlx": mx.__version__,
            },
            indent=2,
        )
        + "\n"
    )
    print("wrote", out, "greedy", tokens)


if __name__ == "__main__":
    main(
        Path(sys.argv[1] if len(sys.argv) > 1 else "tiny"),
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
