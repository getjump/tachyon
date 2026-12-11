# ZAYA on tachyon

tachyon runs Zyphra's ZAYA1.5-8B-Diffusion (`ZayaForCausalLM`) as an
autoregressive model on MLX. The speculative mode the checkpoint is trained
for (a 16-row mask canvas plus draft heads) is ported for offline measurement
only. Neither the online loop nor serve uses it.

## Model

```bash
hf download Zyphra/ZAYA1.5-8B-Diffusion --local-dir ~/.cache/zaya1.5-8b-diffusion
cd rust
cargo build --release -p tachyon-cli
./target/release/tachyon-cli serve --model ~/.cache/zaya1.5-8b-diffusion --model-id zaya1.5-8b
```

`serve` recognizes the checkpoint by `model_type` in `config.json`. The bf16
checkpoint is 18 GB. Weights are quantized at load (`TACHYON_ZAYA_BITS`,
default 8, which keeps 9.4 GB resident). Switches are listed in
`docs/CONFIG.md`.

## Architecture as implemented

40 layers, hidden 2048. Every layer is CCA attention followed by a top-1 MoE.

- **Residual stream in f32**: `h = (emb + in_bias) * in_scale`. Each sublayer
  adds through `ResidualScaling`: `(h + hb) * hs + (r + rb) * rs`.
- **CCA attention** (compressed convolutional attention):
  - q `[8 x 128]` and k `[2 x 128]` projections;
  - two causal convolutions, depthwise with kernel 2 and then grouped with
    10 groups, both with bias, over `[2 previous pre-conv rows, chunk]`;
  - residuals `q_res = (q + repeat_kv(k)) / 2` and `k_res` = the mean over
    the 4 query heads of a kv head, summed in f32 like torch;
  - value `cat(v_cur(x_t), v_delayed(x_{t-1}))`;
  - L2 QK-norm to sqrt(128), with a per-kv-head temperature on k;
  - partial RoPE (64 of 128 dims, theta 5e6) and GQA 8/2.
- **Router**:
  - `down_proj` 2048 -> 256; from layer 1 on, plus `router_states_scale`
    times the previous layer's state;
  - RMSNorm and a GELU MLP over 17 classes;
  - softmax plus a balancing bias, then top-1. Class 16 is a skip expert with
    zero output.
- **Experts**: 16 SwiGLU experts 2048 -> 2048, gate and up stacked as
  `[16, 4096, 2048]`.
- **Head and tokenizer**: tied LM head, vocabulary 262272, Gemma3-style
  tokenizer.

Reference: HF transformers `models/zaya/modeling_zaya.py`.

## Code

| Piece | Path |
| --- | --- |
| Config; refuses variants it does not implement (sliding layers, top-k other than 1, CCA kernels other than (2, 2)) | `rust/tachyon-model/src/zaya/config.rs` |
| Model: CCA, router, experts, cache with mark and rollback, canvas and draft heads | `rust/tachyon-model/src/zaya/model.rs` |
| Fused decode kernels: CCA prelude, router, residual scaling with RMSNorm | `rust/tachyon-model/src/zaya/fused.rs` |
| Small-row expert kernel (bit-equal to MLX `gather_qmm`) | `rust/tachyon-model/src/zaya/gather.rs` |
| Chat template (a fixed Rust renderer, no Jinja) | `rust/tachyon-model/src/zaya/template.rs` |
| Torch golden capture and goldens | `rust/tachyon-model/src/zaya/golden/` |
| Decode graph with device-side token pick and lookahead | `rust/tachyon-engine/src/zaya.rs` |
| Serve backend | `rust/tachyon-serve/src/engine.rs` |
| `<zyphra_tool_call>` parsing | `rust/tachyon-serve/src/output.rs` |

## Decode path

Decode at batch 1 is bound by kernel dispatch, not memory bandwidth. A token
reads about 1.2 GB of weights at 8 bits. Every dependent MLX kernel costs
several microseconds whatever it does. The decode path is built to launch
fewer kernels.

- Each layer's pre-attention and post-attention halves are traced with
  `mx::compile` (`tachyon_mlx::Compiled`).
- The q, k, v_cur and v_delayed projections are one quantized matrix.
- The engine picks tokens on the device and submits step t+1 before it
  reads token t (lookahead). Greedy tokens and the cache after a rollback are
  the same with and without lookahead.
- For 1 to 32 rows (decode, verify, canvas), each layer runs five Metal
  kernels in place of the MLX op chains between the matmuls:
  - `zaya_cca_prelude`, one threadgroup per (head, row): both convolutions,
    the q/k residuals, the L2 norm with the k temperature, RoPE, the value
    layout, and the conv state and delayed value for the next step;
  - `zaya_router_down`: the 2048 -> 256 GEMV with its bias and the
    previous-state term;
  - `zaya_router_tail`, one threadgroup per row: RMSNorm, the GELU MLP,
    out_proj, softmax with the balancing bias, and the argmax (lowest index
    on ties, as in MLX);
  - `zaya_resnorm`, twice: residual scaling and the next RMSNorm (after the
    MoE it also applies the router weight).

  The kernels round to bf16 where the MLX graph does and follow MLX 0.32.5's
  RMSNorm, softmax and RoPE arithmetic. The compiled decode step goes from 106
  to 23 primitives per layer. `TACHYON_ZAYA_FUSED=0` keeps the MLX ops.
  `fused::Kernels::new` returns `None` for any other shape, and that model
  runs on MLX ops.
- For 2 to 32 rows, the routed experts run on a kernel that reads each
  expert's weights once for all rows routed to it (`TACHYON_ZAYA_GATHER=0`
  turns it off). Its output bits equal MLX `gather_qmm`; it is checked against
  MLX on first use and turns itself off on a mismatch. Past 32 rows (from 16
  with the kernel off), MLX runs the experts on rows sorted by expert.

## Parity

The opt-in tests load the checkpoint (`TACHYON_ZAYA_DIR`, default
`~/.cache/zaya1.5-8b-diffusion`). Run them alone, one process:

```bash
cd rust
TACHYON_RUN_ZAYA=1 cargo test --release -p tachyon-model --lib zaya -- --test-threads=1 --nocapture
TACHYON_RUN_ZAYA=1 TACHYON_ZAYA_BITS=8 cargo test --release -p tachyon-engine --lib zaya -- --test-threads=1 --nocapture
```

Against torch bf16 on CPU (`golden/capture.py`), with the chat-template
prompt "Write a Python function that checks whether a number is prime."
(29 tokens, thinking off). Greedy is teacher-forced: the reference's 64 tokens
are fed and our argmax is compared at each step.

| Check | bf16 | 8-bit, group 64 |
| --- | --- | --- |
| worst top-64 logit difference | 1.44 | 1.56 |
| router expert agreement (40 layers x 29 tokens) | 1156/1160 | 1154/1160 |
| greedy, teacher-forced 64 tokens | 64/64 | 63/64 (the miss is within the test's near-tie margin) |

At 4 bits one argmax is 3.8 logits off at the first position, so 4 bits is
not supported.

The fused path against the MLX-op path (8 bits, real text, `fused_parity`
tests):

| Check | Result |
| --- | --- |
| each kernel against the MLX ops it replaces, 1/8/24 rows | prelude and both resnorms: bit-equal. Router: same experts, state within 2^-6 of its largest value (the GEMV sums in another order) |
| whole model, 1/8/24 rows | argmax 1/1, 8/8, 24/24; experts 40/40, 320/320, 957/960 |
| 16-row canvas through the draft head | argmax 16/16 |
| one 8-row chunk against 8 single steps | argmax 8/8 on both paths |

The fused path is not bit-equal to the MLX-op path: the router GEMV's
summation order flips an expert on rare near-ties. The torch table above is
measured on the fused path, the default.

The chat template matches `apply_chat_template` of the shipped Jinja on 5
cases (thinking hybrid/on/off, system, multi-turn reasoning, tools with a call
and two results). Known divergences: JSON keys are sorted, so tool parameters
list alphabetically, and `<|` in data is escaped as in the Qwen renderer.

## Not done

- The online speculative loop and its serve wiring. Measured offline at batch
  1, its passes cost about as much as the tokens they save: the multi-row
  pass is dominated by reading the 9-10 distinct experts that 16-24 rows touch
  under top-1-of-16 routing.
- Prefix snapshots and the disk prefix store.
- 4-bit parity (one candidate is mixed precision with an 8-bit head and
  embedding).
