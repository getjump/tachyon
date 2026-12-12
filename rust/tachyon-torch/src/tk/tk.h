// Fused decode kernels for the torch backend (CUDA and ROCm), over the MLX
// 4-bit affine checkpoint layout. Host API: raw device pointers, the stream as
// a `cudaStream_t`/`hipStream_t` passed as `void*`. Every call enqueues its
// kernels and returns nullptr, or the launch error text.
//
// The geometry is fixed to the Qwen4-MoE configuration the bridge checks in
// `tk_supported()` (hidden 2048, 4 hyper streams, 16+16 heads of 128 for the
// deltanet, 16/2 heads of 256 for attention, 256 experts, top 8, 512 wide).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace tk {

/// A 4-bit affine weight in MLX layout: `q` [n, k/8] (eight nibbles per word,
/// value j at bits 4j..4j+3), `sb` [n, k/64] (scale bf16 in the low half,
/// bias bf16 in the high half). Value = q * scale + bias.
struct QW {
  const uint32_t* q;
  const uint32_t* sb;
};

/// Rows of the token embedding, repeated over the 4 hyper streams:
/// h [rows, 4 * 2048]. Also clears `amax[rows]` (may be null).
const char* embed(
    void* stream, const uint32_t* q, const uint16_t* s, const uint16_t* b,
    const int64_t* ids, int rows, uint16_t* h, unsigned long long* amax);

/// Hyper-connection input mix, first half: RMS over each 2048-wide stream of
/// h [8192] with weight nw, then the down projection (n = 256 or 260 rows,
/// 1/4 folded into the weight). Writes silu(low) [256], 2*sigmoid(comb) [4]
/// when n == 260, and the per-stream rstd [4].
const char* hc_down(
    void* stream, QW w, int n, const uint16_t* h, const uint16_t* nw, float eps,
    uint16_t* low, uint16_t* inject, float* rstd);

/// Second half: sigmoid(up(low)) [8192] times the normed streams, averaged
/// over the 4 streams into mixed [2048].
const char* hc_up_mix(
    void* stream, QW w, const uint16_t* low, const uint16_t* h, const uint16_t* nw,
    const float* rstd, uint16_t* mixed);

/// Deltanet input projections (qkv | z | b | a, 12352 rows) of x [2048]; the
/// 8192 qkv rows go through the causal conv (state [3, 8192] updated in
/// place, weights [8192, 4] f32) and silu. out [12352].
const char* gdn_in(
    void* stream, QW w, const uint16_t* x, uint16_t* conv_state, const float* conv_w,
    uint16_t* out);

/// One step of the gated delta rule for the 32 value heads (state [32, 128,
/// 128] f32 in place), then the per-head RMS norm and the z gate: o [4096].
const char* gdn_rec(
    void* stream, const uint16_t* gin, float* rec, const float* neg_a,
    const uint16_t* dt_bias, const uint16_t* norm_w, float eps, int gate_silu,
    uint16_t* o);

/// y = W x for W [2048, 4096], added into the 4 streams of h scaled by
/// inject [4]: h[s, n] += y[n] * inject[s].
const char* out_inject(
    void* stream, QW w, const uint16_t* x, const uint16_t* inject, uint16_t* h);

/// y = W x, W [n, 2048], stored as bf16.
const char* qmv_2048(void* stream, QW w, int n, const uint16_t* x, uint16_t* y);

/// Single-token attention for 16 query heads over 2 KV heads of 256: q/k RMS
/// norm, RoPE on the first 64 lanes at position ctl[1], the new K/V row
/// written at that position of the caches [2, cap, 256], softmax over
/// positions 0..pos, output times sigmoid(gate): out [4096]. Split over
/// chunks of 128 positions; cap is a multiple of 128 and scratch holds
/// attn_scratch_floats(cap) floats.
const char* attn_core(
    void* stream, const uint16_t* qkv, const uint16_t* qn, const uint16_t* kn,
    uint16_t* kc, uint16_t* vc, int cap, const int64_t* ctl, const float* inv_freq,
    float eps, float* scratch, uint16_t* out);

/// The scratch attn_core needs for a cache of cap rows, in floats.
size_t attn_scratch_floats(int cap);

/// Router logits [rows, 256] (f32, bf16 weights) and the shared expert gate
/// shg [rows] (bf16) of x [rows, 2048].
const char* moe_router(
    void* stream, const uint16_t* router, QW shg_w, const uint16_t* x, int rows,
    float* logits, uint16_t* shg);

/// Top 8 of the logits with softmax weights (ids, probs [rows, 8]), then
/// silu(gate) * up of the 8 chosen experts and the shared expert:
/// act [rows, 9, 512]. Stacked expert weights are [256 * 512, 2048].
const char* moe_gate_up(
    void* stream, QW gate_st, QW up_st, QW sh_gate, QW sh_up, const float* logits,
    const uint16_t* x, int rows, int32_t* ids, float* probs, uint16_t* act);

/// The weighted sum of the 8 experts' down projections plus the gated shared
/// expert. With `inject` the result is added into h's 4 streams (rows must be
/// 1); without, it is stored in out [rows, 2048]. Stacked [256 * 2048, 512].
const char* moe_down(
    void* stream, QW down_st, QW sh_down, const int32_t* ids, const float* probs,
    const uint16_t* shg, const uint16_t* act, int rows, const uint16_t* inject,
    uint16_t* h, uint16_t* out);

/// Output head over x [2048]: logits [vocab] (f32 of the bf16 result) and the
/// argmax folded into *amax (cleared beforehand by `embed`).
const char* lm_head(
    void* stream, QW w, int vocab, const uint16_t* x, float* logits, unsigned long long* amax);

/// The index held by an amax key, as int64.
const char* amax_index(void* stream, const unsigned long long* amax, int64_t* out);

/// Rows row0..row0+n of W (k wide, k a multiple of 64) as bf16 [n, k].
const char* dequant(void* stream, QW w, int64_t row0, int n, int k, uint16_t* out);

} // namespace tk
