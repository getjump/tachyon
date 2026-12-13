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
the report), `--report FILE`, `--base-model NAME` (see below), and the tuning
flags below.
`ablate scale --in FILE --out FILE [TUNING]` rewrites the strengths of an
existing sidecar without measuring again; it keeps the checkpoint the sidecar
names.

Tuning: `--lambda-attn F`, `--lambda-mlp F`, `--attn-kernel MAX,POS,MIN,DIST`,
`--mlp-kernel MAX,POS,MIN,DIST` (strength as a function of layer position),
`--global-layer X` (one direction for every layer, taken at layer index X
and interpolated between neighbouring layers).

## Checkpoint binding

A direction is measured on one checkpoint and means nothing on another, even
one with the same shape, such as a fine-tune of the same base. The sidecar
metadata therefore names its checkpoint:

- `checkpoint`: 16 hex digits of a SHA-256 over every tensor in name order
  (name, dtype, shape, byte length and content: tensors of at most 4 KiB hashed
  whole, larger ones by 64 bytes at their start, middle and end), preceded by
  each shard's file name, recorded length and mtime, and by the lengths of
  `config.json` and `model.safetensors.index.json`. Moving the checkpoint
  directory keeps the id (the path is not hashed); replacing or renaming a
  shard, re-sharding, a rewrite that moves the mtime, or an edit that changes
  the config or index length does change it. A shard whose length differs
  from the length recorded when its header was read is rejected before any
  tensor is compared. This is not a full content hash: only samples of the
  weights are read, and the metadata is length and mtime, so a same-length
  in-place edit inside the mtime granularity can keep an id that should have
  changed.
- `base_model`: a readable name, `--base-model NAME` or the checkpoint
  directory's name.
- `source`: the prompt sets as `name@sha16` (file name and the first 16 hex
  digits of the SHA-256 of the file), the tuning, and no local paths.

`serve` and every other load compare `checkpoint` with the checkpoint being
loaded before any weight is read, and refuse a mismatch.
`TACHYON_ABLATION_ANY_CHECKPOINT=1` applies the sidecar anyway, with a warning.
A sidecar written before this field existed names no checkpoint: it still
loads, with a warning, on a matching hidden size and layer count. Train it
again to bind it.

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
