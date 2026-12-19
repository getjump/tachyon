# Adding a model family

A family is registered in two tables and one module of its own:

- `SPECS` in `rust/tachyon-core/src/architecture.rs`: the architecture names
  its checkpoints declare, its stable id, the backends that serve it, and
  how the desktop recognizes a usable cached checkpoint. `tachyon-core` is
  the lowest crate and the desktop app compiles the same file, so the CLI,
  the mesh, the server and the desktop all read these facts from one place.
- `FAMILIES` in `rust/tachyon-model/src/family.rs`: the config parser, the
  loader, the chat renderer and the golden files, each from the family's
  `src/<family>/family.rs`.

Nothing else lists families. The accepted architectures per backend, the
error text for an unsupported checkpoint, the desktop's model list and cache
scan, the memory plan gate and the chat shape the server uses all derive
from those two tables.

## What a family brings

| Piece | Where |
| --- | --- |
| Architecture names, id, backends, desktop cache rule, memory-plan flag | `SPECS` entry in `rust/tachyon-core/src/architecture.rs` |
| Config parser | the family's `Config::from_json_str`, adapted in `src/<family>/family.rs` |
| Loader (parity) | the family's `Model`, adapted to `ParityModel` in `src/<family>/family.rs` |
| Chat renderer | `src/<family>/template.rs` (or `chat_template.rs` for Qwen-shape families) |
| Golden files | `src/<family>/golden/`: `config.json`, `template_cases.json`, `logits.json` |
| Registry entry | `src/<family>/family.rs` `FAMILY`, listed in `FAMILIES` |
| Serving loader | one arm per backend in `load_backend` (`rust/tachyon-cli/src/main.rs`) |

## Checklist

1. Add the `Architecture` variant and its `SPECS` entry in
   `rust/tachyon-core/src/architecture.rs`: names (a checkpoint's
   `architectures` list must match one family only; `model_type` is not a
   fallback), id, `backends` (`Mlx`, `Torch`, `Portable`, `Mesh`: only the
   backends that have a loader), `cache_bits` (the quantization of a cached
   checkpoint the engine loads as is, `None` for one it quantizes on load),
   `memory_plan` (whether the memory planner and speed table describe it).
   Add the variant to the `variants()` list in that file's tests.
2. Write the family module `rust/tachyon-model/src/<family>/`: parse the
   config into `Geometry` (vocab, hidden, layers, experts, top-k, EOS ids;
   reject variants the graph does not implement), implement `ParityModel`
   for the loaded model (`prefill` returns every row of a fresh prefill,
   `step` the last row after one token, `bits` the load precision), and
   point `render` and `template` at the renderer and its `TemplateFamily`.
3. Define `FAMILY` in `src/<family>/family.rs` and append it to `FAMILIES` in
   `rust/tachyon-model/src/family.rs`.
4. Add the loader arm for each backend in `SPECS`: the compiler flags the
   exhaustive `match family` in `load_backend` for the MLX, torch and
   portable paths.
5. Capture the three golden files (commands below).
6. Run `cargo test -p tachyon-core --lib` and
   `cargo test -p tachyon-model --test family`.

What fails when a step is missing:

| Missing | Failure |
| --- | --- |
| `SPECS` entry for a variant | `architecture` unit test (`variants()` forces the variant into the list; `every_architecture_has_one_spec_and_stable_id`) |
| `FAMILIES` entry for a `SPECS` entry | `families_cover_every_architecture_exactly_once` (shared test), and `family::of` panics |
| Loader arm in `load_backend` | compile error (exhaustive `match`) in a build with that backend |
| Golden files or a template case that differs | `every_family_renders_its_template_cases`, `every_family_parses_its_golden_checkpoint` |
| Logit drift beyond the tolerances | `every_family_matches_its_golden_logits` (opt-in, needs the checkpoint) |

The desktop needs no edit: `catalog::supported` picks a backend's set from
`SPECS` and `caches.rs` reads `cache_bits`.

## Capturing the goldens

Qwen4 (the bench capture is the oracle; the family script keeps its top-64
rows and full-row logsumexp):

```sh
.venv/bin/python rust/tachyon-bench/golden/capture.py \
  --model ~/.cache/qwen4-35b --out rust/tachyon-bench/golden
.venv/bin/python rust/tachyon-model/src/qwen4/golden/logits.py \
  rust/tachyon-bench/golden rust/tachyon-model/src/qwen4/golden/logits.json
.venv/bin/python rust/tachyon-model/src/qwen4/golden/template_cases.py \
  ~/.cache/qwen4-35b rust/tachyon-model/src/qwen4/golden/template_cases.json
```

ZAYA (HF transformers, torch, bf16):

```sh
.venv/bin/python rust/tachyon-model/src/zaya/golden/capture.py \
  --model ~/.cache/zaya1.5-8b-diffusion --out rust/tachyon-model/src/zaya/golden
.venv/bin/python rust/tachyon-model/src/zaya/golden/logits.py
.venv/bin/python rust/tachyon-model/src/zaya/golden/template_cases.py \
  ~/.cache/zaya1.5-8b-diffusion rust/tachyon-model/src/zaya/golden/template_cases.json
```

Qwen3.5 (the portable backend serves it; this crate has no loader, so the
entry checks the template, the config and the golden shape, and
`TACHYON_RUN_QWEN35=1` fails for want of a loader). The goldens come from
the tiny fixture of `tachyon-torch` (its mlx_lm capture is the oracle; only
the prefill row fits the golden shape), the cases from any Qwen3.5
checkpoint's chat template (a `chat_template.jinja` file, or the
`chat_template` key of `tokenizer_config.json`), text chats and tools:

```sh
cp rust/tachyon-torch/fixtures/tiny-qwen3_5/config.json rust/tachyon-model/src/qwen3_5/golden/
.venv/bin/python rust/tachyon-model/src/qwen3_5/golden/logits.py \
  rust/tachyon-torch/fixtures/tiny-qwen3_5 rust/tachyon-model/src/qwen3_5/golden/logits.json
.venv/bin/python rust/tachyon-model/src/qwen3_5/golden/template_cases.py \
  <Qwen3.5 checkpoint dir> rust/tachyon-model/src/qwen3_5/golden/template_cases.json
```

`serve` takes the chat shape from the checkpoint's architecture: the
`template` field of the family's entry, read through
`tachyon_model::family::of(architecture)`. A family whose generation prompt
does not open the reasoning block by default also says so in
`TemplateFamily::thinks_by_default`, so the engine does not treat the first
answer tokens as reasoning. The tool-call parser (`tachyon-serve/src/output.rs`)
reads the `<tool_call><function=...><parameter=...>` XML that Qwen4 and Qwen3.5
both print; a family with another call syntax adds its tags there.

`config.json` is the reference checkpoint's own file, copied into
`golden/` (Qwen4 keeps it as `qwen4_35b_config.json`). The template cases are generated with the checkpoint's
`apply_chat_template` and stored with the messages, tools, kwargs and the
exact text; add cases by editing the script, never the JSON.

Muse Glimmer (the GGUF is the checkpoint; `llama-server` is the reference,
the template cases come from the original `chat_template.jinja`; run the
capture under `tools/bench-guard.sh --plan-mb 22000 --`):

```sh
cp <checkpoint dir>/config.json rust/tachyon-model/src/muse_glimmer/golden/
.venv/bin/python rust/tachyon-model/src/muse_glimmer/golden/template_cases.py \
  <checkpoint dir> rust/tachyon-model/src/muse_glimmer/golden/template_cases.json
.venv/bin/python rust/tachyon-model/src/muse_glimmer/golden/capture_logits.py \
  --gguf <model.gguf> --checkpoint <checkpoint dir> \
  --out rust/tachyon-model/src/muse_glimmer/golden/logits.json
```

## Golden formats

`template_cases.json` is an array of
`{name, messages, tools, kwargs, text}`. The shared test renders each case
with the family's `ChatTemplate` and requires byte equality.

`logits.json` is the common capture shape:

```json
{
  "prompt_ids": [ ... ],
  "logits_ids": [ ... ],
  "rows": [{"pos": 0, "ids": [ ... ], "logits": [ ... ], "logsumexp": 0.0}],
  "tokens": [ ... ]
}
```

- `prompt_ids` starts the greedy run; `logits_ids` is its prefix the rows
  were captured on, or `prompt_ids` plus teacher-forced greedy tokens.
- `rows[].pos` indexes a row of the prefill of `logits_ids`; `ids` and
  `logits` are the reference's top-k for that row, best first.
- `tokens` are the reference's teacher-forced greedy continuation.
- `"kind": "logprobs"` (optional) says `rows[].logits` are log-probabilities.
  llama-server returns those, not logits, so the capture cannot give a row's
  logsumexp (`null`). The shared test then shifts its own row by its logsumexp
  before it compares: argmax margins use differences, which are exact logit
  differences; the drift is `|ours - logsumexp(ours) - logprob|`.

## Tolerances

The shared test gates the argmax (one of the golden top-k ids within
`argmax_margin` of the reference top-1), the top-k logit drift when the
reference has a measured bound, and the teacher-forced greedy agreement.
`Tolerances` in `src/<family>/family.rs` holds the values; `docs/ZAYA.md`
records the measurements they come from.

| family | load | argmax margin | greedy | top-k logit drift |
| --- | --- | ---: | ---: | ---: |
| Qwen4 | 4-bit affine checkpoint (the oracle) | 0.0 | 1.0 | <= 1e-3 |
| ZAYA | bf16 | 0.0 | 1.0 | logged, not gated |
| ZAYA | 8-bit | 0.5 | >= 0.9 | logged, not gated |
| ZAYA | 4-bit | 1.5 | >= 0.75 | logged, not gated |
| Muse Glimmer | Q4_K GGUF read as 4-bit affine (reference: llama.cpp, log-probabilities) | 0.05 | >= 0.875 | <= 0.05 (measured 0.015) |
| Qwen3.5 | no loader here (the portable backend's parity tests bound it) | 0.0 | 1.0 | logged, not gated |

ZAYA also records a minimum expert agreement (>= 0.98 bf16, >= 0.95 8-bit,
>= 0.85 4-bit) in `Tolerances`. The shared test has no routing hook and does
not check it; `src/zaya/tests.rs` gates it from the same values.

The Qwen4 capture and the Rust graph agree exactly on every row; the 1e-3
bound is the one the existing parity test uses, not slack added here. ZAYA's
reference is torch bf16, so its top-k logits are logged without a bound while
the argmax and greedy gates decide parity.

## Running the shared test

```sh
cargo test -p tachyon-model --test family
TACHYON_RUN_QWEN4=1 cargo test --release -p tachyon-model --test family -- --test-threads=1 --nocapture
TACHYON_RUN_ZAYA=1 cargo test --release -p tachyon-model --test family -- --test-threads=1 --nocapture
```

The checkpoint tests load 32 GB (Qwen4) or 19 GB (ZAYA): one process at a
time, and `TACHYON_QWEN4_DIR` / `TACHYON_ZAYA_DIR` select another checkpoint
directory. Without the variable the family is skipped with a note; with
`TACHYON_RUN_*=1` set, a missing checkpoint or loader fails the test.
