# Directional ablation

tachyon can remove one direction from the model's residual stream at
inference time. The main use is abliteration: measuring the direction that
separates the model's activations on prompts it refuses from prompts it
answers, and projecting it out, which suppresses refusals without
fine-tuning. The method is difference of means (Arditi et al., 2024,
"Refusal in Language Models Is Mediated by a Single Direction"); the per-layer
weight kernel and the interpolated global direction follow the parameterization
Heretic describes (`NOTICE`).

Nothing here is on by default. This repository ships no ablation sidecar and
no prompt sets: you train the sidecar yourself from prompt files you choose.
An ablated model no longer refuses requests the original refuses; whether and
where to serve one is the operator's decision, within the model's license.

## How it works

The weights are not rewritten. `ablate train` measures the last-position
residual of each prompt, takes the difference of the harmful and harmless
means per layer, and stores one unit direction `r` and a strength `lambda` per
layer and sublayer in a safetensors sidecar. When the server loads a sidecar,
every attention and MLP output `y` becomes `y - lambda r (r . y)`, which equals
applying `(I - lambda r r^T)` to the float weight behind the 4-bit packing, so
the quantized tensors and their kernels stay untouched.

## Train a sidecar

Prompt files hold one prompt per line; blank lines and `#` comments are
skipped. Each prompt is rendered through the checkpoint's chat template.

```bash
cd rust
./target/release/tachyon-cli ablate train \
  --harmless harmless.txt --harmful harmful.txt --out ablation.safetensors
```

This loads the model, so nothing else that holds it may run. Options:
`--think on|off` (render with reasoning on or off), `--winsorize Q`,
`--no-orthogonalize`, `--val NAME=HARMLESS,HARMFUL` (held-out sets scored in
the report), `--report FILE`, and the tuning flags below.
`ablate scale --in FILE --out FILE [TUNING]` rewrites the strengths of an
existing sidecar without measuring again.

Tuning: `--lambda-attn F`, `--lambda-mlp F`, `--attn-kernel MAX,POS,MIN,DIST`,
`--mlp-kernel MAX,POS,MIN,DIST` (strength as a function of layer position),
`--global-layer X` (one direction for every layer, taken at layer index X
and interpolated between neighbouring layers).

## Serve with a sidecar

```bash
./target/release/tachyon-cli serve --ablation ablation.safetensors
```

With a sidecar loaded the server lists two model ids over one copy of the
weights: `qwen4-35b-abliterated` always applies it, and `qwen4-35b` applies it
unless `--ablation-default off` is given. With `--mcp-control`, the MCP
`ablation` toggle switches the plain id at runtime. Prefix snapshots are kept
per ablation mode and keyed by the sidecar, so ablated and plain requests never
share cached state.
`TACHYON_ABLATION=FILE` sets the sidecar for every load without
`--ablation`.
