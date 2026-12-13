//! Fused Metal kernels for ZAYA's small-row passes (decode, verify, canvas).
//!
//! A compiled decode step dispatched ~55 kernels per layer, ~2200 per token
//! (`zaya::model::probe::decode_step_primitives`), at a few µs each: most of
//! the step. These kernels replace whole stretches of it:
//!
//! - `zaya_cca_prelude`: everything between the QKV matmul and the KV append
//!   (both convs, the residual paths, L2 QK-norm, temperature, RoPE, value
//!   shift, next conv/value state); ~24 kernels -> 1. One threadgroup per
//!   (row, head): a head is exactly one group of the grouped conv.
//! - `zaya_router_down` + `zaya_router_tail`: the router MLP, softmax,
//!   balancing and argmax; ~15 kernels -> 2 (the 1 MB down projection needs
//!   the whole GPU, the 256-wide tail fits one threadgroup per row).
//! - `zaya_resnorm`: residual scaling, the expert weight and the next RMSNorm;
//!   3-4 kernels -> 1, twice per layer.
//!
//! Rounding follows the MLX ops they replace (bf16 where the graph rounds to
//! bf16, f32 where it stays f32; RMSNorm, softmax and RoPE as MLX 0.32's
//! kernels, erf as MLX's). Matvec and reduction orders differ from MLX's, so
//! f32 sums can differ in the last bit and an occasional bf16 value by one
//! unit; `fused_matches_reference_path` measures it and the torch parity
//! test is the arbiter. `TACHYON_FUSED=0` keeps the MLX path.
//!
//! Inputs must be row-contiguous, and a lazy array's layout is only known
//! once it is evaluated (the launch check sees unevaluated flags). So the
//! activations passed here are matmul, gather or kernel outputs, which are
//! written row-contiguous; the conv state, which may be a broadcast zero or
//! a slice from the MLX path, is made contiguous here.

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_QMM, MathMode, MetalOutput, MlxArray};

use super::config::ZayaConfig;

type R<T> = Result<T, Error>;

/// Most rows a fused pass takes (decode, spec verify, a 16-row canvas).
pub const MAX_ROWS: usize = 32;

/// MLX's `erf` (`kernels/erf.h`, `expm1f.h`, MLX 0.32.5; expm1f after
/// Norbert Juffa, BSD-2-Clause, copyright (c) 2015-2023 Norbert Juffa).
const ERF: &str = r#"
float zg_expm1f_scaled_unchecked(float a, float b) {
  float f, j, r, s, t, u, v, x, y;
  int i;
  j = fma(1.442695f, a, 12582912.f);
  j = j - 12582912.0f;
  i = (int)j;
  f = fma(j, -6.93145752e-1f, a);
  f = fma(j, -1.42860677e-6f, f);
  s = f * f;
  if (a == 0.0f)
    s = a;
  r = 1.97350979e-4f;
  r = fma(r, f, 1.39309070e-3f);
  r = fma(r, f, 8.33343994e-3f);
  r = fma(r, f, 4.16668020e-2f);
  r = fma(r, f, 1.66666716e-1f);
  r = fma(r, f, 4.99999970e-1f);
  u = (j == 1) ? (f + 0.5f) : f;
  v = fma(r, s, u);
  s = 0.5f * b;
  t = ldexp(s, i);
  y = t - s;
  x = (t - y) - s;
  r = fma(v, t, x) + y;
  r = r + r;
  if (j == 0)
    r = v;
  if (j == 1)
    r = v + v;
  return r;
}

float zg_expm1f(float a) {
  float r;
  r = zg_expm1f_scaled_unchecked(a, 1.0f);
  if (abs(a - 1.0f) > 88.0f) {
    r = pow(2, a);
    r = fma(r, r, -1.0f);
  }
  return r;
}

float zg_erf(float a) {
  float r, s, t, u;
  t = metal::abs(a);
  s = a * a;
  if (t > 0.927734375f) {
    r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
    u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
    r = metal::fma(r, s, u);
    r = metal::fma(r, t, -1.06777877e-1f);
    r = metal::fma(r, t, -6.34846687e-1f);
    r = metal::fma(r, t, -1.28717512e-1f);
    r = metal::fma(r, t, -t);
    r = -zg_expm1f(r);
    r = metal::copysign(r, a);
  } else {
    r = -5.96761703e-4f;
    r = metal::fma(r, s, 4.99119423e-3f);
    r = metal::fma(r, s, -2.67681349e-2f);
    r = metal::fma(r, s, 1.12819925e-1f);
    r = metal::fma(r, s, -3.76125336e-1f);
    r = metal::fma(r, s, 1.28379166e-1f);
    r = metal::fma(r, a, a);
  }
  return r;
}
"#;

const KERNELS: &str = r#"
typedef bfloat16_t T;

// ---------------------------------------------------------------- prelude

struct ZgPre {
  int S;
  int offset;
  float rope_base;  // log2(rope_theta), as MLX passes it
  float sqrt_d;
};

// Row r of the conv input [state (2 rows); qk (S rows)], channel ch.
inline T zg_conv_row(const device T* all, const device T* state, int r, int ch) {
  return r < 2 ? state[r * ZC + ch] : all[(r - 2) * ZW + ch];
}

// One threadgroup per (head g, row t), ZD threads, thread c = channel.
[[kernel]] void zaya_cca_prelude(
    const device T* all [[buffer(0)]],      // [S, ZW] qkv output
    const device T* state [[buffer(1)]],    // [2, ZC]
    const device T* vprev [[buffer(2)]],    // [1, ZHALF]
    const device float* dw0 [[buffer(3)]],  // [ZC]
    const device float* dw1 [[buffer(4)]],
    const device float* dwb [[buffer(5)]],
    const device T* grw [[buffer(6)]],      // [ZG, 2*ZD (tap, in), ZD out]
    const device float* grb [[buffer(7)]],  // [ZC]
    const device T* temp [[buffer(8)]],     // [ZKV]
    device T* qo [[buffer(9)]],             // [ZH, S, ZD]
    device T* ko [[buffer(10)]],            // [ZKV, S, ZD]
    device T* vo [[buffer(11)]],            // [ZKV, S, ZD]
    device T* state_o [[buffer(12)]],       // [2, ZC]
    device T* vprev_o [[buffer(13)]],       // [1, ZHALF]
    const constant ZgPre& p [[buffer(14)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint c = lid3.x;
  threadgroup float xs[2 * ZD];
  threadgroup float red[ZD / 32];
  threadgroup float rot[ZD];
  const int g = tg.x;
  const int t = tg.y;
  const int S = p.S;
  const int ch = g * ZD + c;

  // Depthwise conv (k=2) for conv rows t and t+1, f32 like the MLX graph:
  // (x0 * w0) + (x1 * w1), + bias, one bf16 rounding.
  {
    float x0 = float(zg_conv_row(all, state, t, ch));
    float x1 = float(zg_conv_row(all, state, t + 1, ch));
    float x2 = float(zg_conv_row(all, state, t + 2, ch));
    float w0 = dw0[ch];
    float w1 = dw1[ch];
    float b = dwb[ch];
    float a0 = x0 * w0;
    float a1 = x1 * w1;
    float d0 = a0 + a1;
    d0 = d0 + b;
    float a2 = x1 * w0;
    float a3 = x2 * w1;
    float d1 = a2 + a3;
    d1 = d1 + b;
    xs[c] = float(T(d0));
    xs[ZD + c] = float(T(d1));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Grouped conv (k=2): out[c] = sum_j W[g][j][c] * [dw(t) | dw(t+1)][j],
  // f32, + bias, one rounding.
  float acc = 0.0f;
  {
    const device T* wg = grw + size_t(g) * (2 * ZD * ZD) + c;
    for (int j = 0; j < 2 * ZD; j++) {
      acc += float(wg[j * ZD]) * xs[j];
    }
  }
  float grf = acc + grb[ch];
  T conv = T(grf);

  // Residual path: q_res = (q + k_rep) / 2, k_res = mean of its group's q_res.
  T res;
  if (g < ZH) {
    T q = all[t * ZW + ch];
    T k = all[t * ZW + (ZH + g / ZQPK) * ZD + c];
    res = T(T(q + k) * T(0.5f));
  } else {
    const int kvh = g - ZH;
    T k = all[t * ZW + ch];
    float sum = 0.0f;
    for (int j = 0; j < ZQPK; j++) {
      T q = all[t * ZW + (kvh * ZQPK + j) * ZD + c];
      sum += float(T(T(q + k) * T(0.5f)));
    }
    res = T(T(sum) * T(1.0f / float(ZQPK)));
  }
  T x = T(conv + res);

  // L2 QK-norm: x * sqrt(d) / max(||x||, eps), norm and scale rounded to
  // bf16 as in the reference.
  float xf = float(x);
  float sq = simd_sum(xf * xf);
  if (simd_lid == 0) {
    red[simd_gid] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < ZD / 32; i++) {
    total += red[i];
  }
  T nb = T(metal::precise::sqrt(total));
  T eps = T(0.0078125f);
  nb = nb > eps ? nb : eps;
  T scale = T(p.sqrt_d / float(nb));
  T y = T(x * scale);
  if (g >= ZH) {
    y = T(y * temp[g - ZH]);
  }

  // RoPE on the first 2*ZRH channels (non-traditional pairs c, c + ZRH),
  // as MLX's rope kernel.
  rot[c] = float(y);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  T outv = y;
  if (int(c) < 2 * ZRH) {
    const int i = int(c) < ZRH ? int(c) : int(c) - ZRH;
    float x1 = rot[i];
    float x2 = rot[i + ZRH];
    float d = static_cast<float>(i) / static_cast<float>(ZRH);
    float inv_freq = metal::exp2(-d * p.rope_base);
    float L = 1.0f * static_cast<float>(p.offset + t);
    float theta = L * inv_freq;
    float costheta = metal::fast::cos(theta);
    float sintheta = metal::fast::sin(theta);
    float r;
    if (int(c) < ZRH) {
      r = x1 * costheta - x2 * sintheta;
    } else {
      r = x1 * sintheta + x2 * costheta;
    }
    outv = static_cast<T>(r);
  }
  if (g < ZH) {
    qo[(size_t(g) * S + t) * ZD + c] = outv;
  } else {
    const int kvh = g - ZH;
    ko[(size_t(kvh) * S + t) * ZD + c] = outv;
    // Value head kvh: [v_current | v_delayed of the previous row].
    const int f = kvh * ZD + int(c);
    T v;
    if (f < ZHALF) {
      v = all[t * ZW + ZC + f];
    } else if (t == 0) {
      v = vprev[f - ZHALF];
    } else {
      v = all[(t - 1) * ZW + ZC + f];
    }
    vo[(size_t(kvh) * S + t) * ZD + c] = v;
    if (t == S - 1 && f >= ZHALF) {
      vprev_o[f - ZHALF] = all[t * ZW + ZC + f];
    }
  }
  if (t == S - 1) {
    state_o[ch] = zg_conv_row(all, state, S, ch);
    state_o[ZC + ch] = zg_conv_row(all, state, S + 1, ch);
  }
}

// ----------------------------------------------------------------- router

struct ZgDown {
  int S;
  int has_prev;
};

// state = bf16(bf16(x @ W^T) + b) [+ bf16(prev * scale)]: 2 simdgroups of
// 4 outputs per threadgroup, every row.
[[kernel]] void zaya_router_down(
    const device T* x [[buffer(0)]],      // [S, ZHID]
    const device T* w [[buffer(1)]],      // [ZRHID, ZHID]
    const device T* b [[buffer(2)]],      // [ZRHID]
    const device T* prev [[buffer(3)]],   // [S, ZRHID] (has_prev)
    const device T* scale [[buffer(4)]],  // [ZRHID] (has_prev)
    device T* state [[buffer(5)]],        // [S, ZRHID]
    const constant ZgDown& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int o0 = tg.x * 8 + simd_gid * 4;
  for (int r = 0; r < p.S; r++) {
    const device T* xr = x + size_t(r) * ZHID;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = simd_lid * 8; k < ZHID; k += 256) {
      float xv[8];
      for (int i = 0; i < 8; i++) {
        xv[i] = float(xr[k + i]);
      }
      for (int o = 0; o < 4; o++) {
        const device T* wr = w + size_t(o0 + o) * ZHID + k;
        for (int i = 0; i < 8; i++) {
          acc[o] += float(wr[i]) * xv[i];
        }
      }
    }
    for (int o = 0; o < 4; o++) {
      float s = simd_sum(acc[o]);
      if (simd_lid == 0) {
        const int oo = o0 + o;
        T v = T(s);
        v = T(v + b[oo]);
        if (p.has_prev) {
          v = T(v + T(prev[r * ZRHID + oo] * scale[oo]));
        }
        state[r * ZRHID + oo] = v;
      }
    }
  }
}

struct ZgTail {
  float eps;
};

// gelu(bf16(bf16(dot) + bias)) as the MLX graph: f32 math, erf, bf16.
inline float zg_gelu_bias(float dot, T bias) {
  T y = T(dot);
  y = T(y + bias);
  float x32 = float(y);
  float u = x32 * 0.70710677f;
  float e = zg_erf(u);
  float c1 = e + 1.0f;
  float c2 = c1 * 0.5f;
  float g = x32 * c2;
  return float(T(g));
}

// out[o] = gelu(dot(W[o], in) + b[o]) for o < ZRHID: ZRHID/32 simdgroups of
// 32 outputs, ZRHID/32 inputs per lane.
#define ZG_MATVEC(W, IN, OUT, BIAS)                                        \
  for (int k = 0; k < 32; k++) {                                           \
    const int o = simd_gid * 32 + k;                                       \
    float a = 0.0f;                                                        \
    for (int i = 0; i < ZRHID / 32; i++) {                                 \
      a += float(W[size_t(o) * ZRHID + simd_lid * (ZRHID / 32) + i]) *     \
          IN[simd_lid * (ZRHID / 32) + i];                                 \
    }                                                                      \
    a = simd_sum(a);                                                       \
    if (simd_lid == 0) {                                                   \
      OUT[o] = zg_gelu_bias(a, BIAS[o]);                                   \
    }                                                                      \
  }

// One threadgroup (ZRHID threads) per row: RMSNorm (as MLX rms_single_row
// with ZRHID/4 threads), fc1+gelu, fc2+gelu, out_proj, softmax (as MLX
// softmax_single_row), + balancing, argmax (first index on ties).
[[kernel]] void zaya_router_tail(
    const device T* state [[buffer(0)]],  // [S, ZRHID]
    const device T* nw [[buffer(1)]],     // [ZRHID]
    const device T* w1 [[buffer(2)]],
    const device T* b1 [[buffer(3)]],
    const device T* w2 [[buffer(4)]],
    const device T* b2 [[buffer(5)]],
    const device T* wo [[buffer(6)]],     // [ZE1, ZRHID]
    const device float* bal [[buffer(7)]],// [ZE1]
    device uint32_t* index [[buffer(8)]], // [S]
    device T* weight [[buffer(9)]],       // [S]
    const constant ZgTail& p [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint lid = lid3.x;
  threadgroup float local_sums[32];
  threadgroup float local_inv[1];
  threadgroup float ha[ZRHID];
  threadgroup float hb[ZRHID];
  // ZE1 = n_experts + 1 and n_experts < 128, so softmax indexes up to 127.
  threadgroup float logits[128];
  const int row = tg.x;

  // RMSNorm.
  {
    const device T* x = state + size_t(row) * ZRHID + lid * 4;
    const bool active = int(lid) * 4 < ZRHID;
    float acc = 0;
    float tx[4];
    for (int i = 0; i < 4; i++) {
      tx[i] = active ? float(x[i]) : 0.0f;
      acc += tx[i] * tx[i];
    }
    acc = simd_sum(acc);
    if (simd_gid == 0) {
      local_sums[simd_lid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lid == 0) {
      local_sums[simd_gid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
      acc = simd_sum(local_sums[simd_lid]);
      if (simd_lid == 0) {
        local_inv[0] = metal::precise::rsqrt(acc / float(ZRHID) + p.eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      for (int i = 0; i < 4; i++) {
        ha[lid * 4 + i] = float(nw[lid * 4 + i] * static_cast<T>(tx[i] * local_inv[0]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  ZG_MATVEC(w1, ha, hb, b1)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ZG_MATVEC(w2, hb, ha, b2)
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // out_proj (no bias), bf16 logits.
  for (int o = simd_gid; o < ZE1; o += ZRHID / 32) {
    float a = 0.0f;
    for (int i = 0; i < ZRHID / 32; i++) {
      a += float(wo[size_t(o) * ZRHID + simd_lid * (ZRHID / 32) + i]) *
          ha[simd_lid * (ZRHID / 32) + i];
    }
    a = simd_sum(a);
    if (simd_lid == 0) {
      logits[o] = float(T(a));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0) {
    // Softmax over ZE1 <= 128 values in f32, 4 per lane.
    float ld[4];
    for (int i = 0; i < 4; i++) {
      const int e = simd_lid * 4 + i;
      ld[i] = e < ZE1 ? logits[e] : Limits<float>::min;
    }
    float maxval = Limits<float>::finite_min;
    for (int i = 0; i < 4; i++) {
      maxval = (maxval < ld[i]) ? ld[i] : maxval;
    }
    maxval = simd_max(maxval);
    float normalizer = 0;
    for (int i = 0; i < 4; i++) {
      float exp_x = fast::exp(ld[i] - maxval);
      ld[i] = exp_x;
      normalizer += exp_x;
    }
    normalizer = simd_sum(normalizer);
    normalizer = 1 / normalizer;
    // bf16 probabilities, + balancing, argmax.
    float best = Limits<float>::min;
    int best_i = 0;
    T best_p = T(0.0f);
    for (int i = 0; i < 4; i++) {
      const int e = simd_lid * 4 + i;
      if (e < ZE1) {
        T pr = T(ld[i] * normalizer);
        float biased = float(pr) + bal[e];
        if (biased > best) {
          best = biased;
          best_i = e;
          best_p = pr;
        }
      }
    }
    // Lane-wise argmax, lowest index on ties.
    for (int off = 16; off > 0; off /= 2) {
      float ob = simd_shuffle_down(best, off);
      int oi = simd_shuffle_down(best_i, off);
      T op = simd_shuffle_down(best_p, off);
      if (int(simd_lid) + off < 32 && (ob > best || (ob == best && oi < best_i))) {
        best = ob;
        best_i = oi;
        best_p = op;
      }
    }
    if (simd_lid == 0) {
      const bool keep = best_i != ZE1 - 1;
      index[row] = keep ? uint32_t(best_i) : 0u;
      weight[row] = keep ? best_p : T(0.0f);
    }
  }
}

// ---------------------------------------------------------------- resnorm

struct ZgRes {
  int has_weight;
  float eps;
};

// One threadgroup (ZHID/4 threads, as MLX rms_single_row) per row:
// h' = (h [* w] + hb) * hs (bf16), r' = (r + rb) * rs (f32), r'' = h' + r'
// (f32 out), normed = RMSNorm(bf16(r'')) * norm_w.
[[kernel]] void zaya_resnorm(
    const device T* h [[buffer(0)]],        // [S, ZHID]
    const device float* res [[buffer(1)]],  // [S, ZHID]
    const device T* hbias [[buffer(2)]],
    const device T* hscale [[buffer(3)]],
    const device T* rbias [[buffer(4)]],
    const device T* rscale [[buffer(5)]],
    const device T* nw [[buffer(6)]],       // [ZHID]
    const device T* wrow [[buffer(7)]],     // [S] (has_weight)
    device float* res_o [[buffer(8)]],
    device T* normed [[buffer(9)]],
    const constant ZgRes& p [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint lid = lid3.x;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  const int row = tg.x;
  const size_t base = size_t(row) * ZHID + lid * 4;
  float acc = 0;
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    const int e = lid * 4 + i;
    T hh = h[base + i];
    if (p.has_weight) {
      hh = T(hh * wrow[row]);
    }
    hh = T(hh + hbias[e]);
    hh = T(hh * hscale[e]);
    float r = res[base + i] + float(rbias[e]);
    r = r * float(rscale[e]);
    float nr = float(hh) + r;
    res_o[base + i] = nr;
    thread_x[i] = float(T(nr));
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  if (simd_gid == 0) {
    local_sums[simd_lid] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lid == 0) {
    local_sums[simd_gid] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    acc = simd_sum(local_sums[simd_lid]);
    if (simd_lid == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc / float(ZHID) + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < 4; i++) {
    normed[base + i] = nw[lid * 4 + i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
  }
}
"#;

/// The compiled kernels for one model shape (thread-bound, like the model).
pub struct Kernels {
    prelude: FusedKernel,
    down: FusedKernel,
    tail: FusedKernel,
    resnorm: FusedKernel,
    h: usize,
    kv: usize,
    d: usize,
    hidden: usize,
    router_hidden: usize,
    experts1: usize,
    rope_base: f32,
    sqrt_d: f32,
    eps: f32,
}

/// The CCA weights the prelude reads.
pub struct CcaWeights<'a> {
    pub dw0: &'a MlxArray,
    pub dw1: &'a MlxArray,
    pub dw_b: &'a MlxArray,
    pub gr_w: &'a MlxArray,
    pub gr_b: &'a MlxArray,
    pub temp: &'a MlxArray,
}

/// The router weights.
pub struct RouterWeights<'a> {
    pub down_w: &'a MlxArray,
    pub down_b: &'a MlxArray,
    pub states_scale: Option<&'a MlxArray>,
    pub norm: &'a MlxArray,
    pub fc1_w: &'a MlxArray,
    pub fc1_b: &'a MlxArray,
    pub fc2_w: &'a MlxArray,
    pub fc2_b: &'a MlxArray,
    pub out_w: &'a MlxArray,
    pub balancing: &'a MlxArray,
}

/// `ZayaResidualScaling` parameters.
pub struct ScaleWeights<'a> {
    pub hb: &'a MlxArray,
    pub hs: &'a MlxArray,
    pub rb: &'a MlxArray,
    pub rs: &'a MlxArray,
}

fn params(words: &[[u8; 4]]) -> Vec<u8> {
    words.iter().flatten().copied().collect()
}

/// The MSL source for `cfg` (defines + kernels), without compiling it.
fn msl_source(cfg: &ZayaConfig) -> String {
    let (h, kv, d) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let rope_half = cfg.rope_dim / 2;
    let channels = (h + kv) * d;
    let half = kv * d / 2;
    let defines = format!(
        "#define ZH {h}\n#define ZKV {kv}\n#define ZD {d}\n#define ZRH {rope_half}\n\
         #define ZG (ZH + ZKV)\n#define ZC {channels}\n#define ZHALF {half}\n\
         #define ZW (ZC + 2 * ZHALF)\n#define ZQPK (ZH / ZKV)\n#define ZHID {hid}\n\
         #define ZRHID {rh}\n#define ZE1 {e1}\n",
        hid = cfg.hidden,
        rh = cfg.router_hidden,
        e1 = cfg.n_experts + 1,
    );
    format!("{METAL_QMM}\n{defines}\n{ERF}\n{KERNELS}")
}

impl Kernels {
    /// `None` when `TACHYON_FUSED=0` or the shape is not one these
    /// kernels take (they assume the shipped layout: head = conv group,
    /// value halves of one head each, router hidden 256).
    pub fn new(cfg: &ZayaConfig) -> R<Option<Self>> {
        if !crate::fused_enabled() {
            return Ok(None);
        }
        let (h, kv, d) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let rope_half = cfg.rope_dim / 2;
        let half = kv * d / 2;
        let supported = d % 32 == 0
            && d <= 1024
            && h.is_multiple_of(kv)
            && half.is_multiple_of(d)
            && rope_half * 2 <= d
            && rope_half > 0
            && cfg.hidden.is_multiple_of(256)
            && cfg.hidden / 4 <= 1024
            && cfg.router_hidden == 256
            && cfg.n_experts < 128;
        if !supported {
            return Ok(None);
        }
        let source = msl_source(cfg);
        let library = format!(
            "tachyon_zaya_fused_h{h}_kv{kv}_d{d}_r{rope_half}_x{}",
            cfg.hidden
        );
        let kernel =
            |name: &str| tachyon_mlx::fused_kernel(&library, &source, name, MathMode::Safe);
        Ok(Some(Self {
            prelude: kernel("zaya_cca_prelude")?,
            down: kernel("zaya_router_down")?,
            tail: kernel("zaya_router_tail")?,
            resnorm: kernel("zaya_resnorm")?,
            h,
            kv,
            d,
            hidden: cfg.hidden,
            router_hidden: cfg.router_hidden,
            experts1: cfg.n_experts + 1,
            rope_base: cfg.rope_theta.log2(),
            sqrt_d: (d as f32).sqrt(),
            eps: cfg.rms_eps,
        }))
    }

    /// Conv width (q and k channels).
    fn channels(&self) -> usize {
        (self.h + self.kv) * self.d
    }

    fn half(&self) -> usize {
        self.kv * self.d / 2
    }

    /// The CCA prelude after the QKV matmul: `all` `[s, C + 2*half]` and the
    /// conv/value state -> RoPE'd `q [1, H, s, D]`, `k [1, KV, s, D]`,
    /// `v [1, KV, s, D]`, the next conv state `[2, C]` and delayed value
    /// `[1, half]`. RoPE positions start at `offset`.
    pub fn cca_prelude(
        &self,
        all: &MlxArray,
        state: &MlxArray,
        vprev: &MlxArray,
        w: &CcaWeights,
        offset: usize,
    ) -> R<[MlxArray; 5]> {
        let s = all.shape()[0];
        let (h, kv, d) = (self.h, self.kv, self.d);
        let p = params(&[
            (s as i32).to_le_bytes(),
            (offset as i32).to_le_bytes(),
            self.rope_base.to_le_bytes(),
            self.sqrt_d.to_le_bytes(),
        ]);
        let bf = |shape: Vec<usize>| MetalOutput {
            shape,
            dtype: DType::BF16,
        };
        let state = state.contiguous()?;
        let vprev = vprev.contiguous()?;
        let out = self.prelude.launch(
            &[
                all, &state, &vprev, w.dw0, w.dw1, w.dw_b, w.gr_w, w.gr_b, w.temp,
            ],
            &[
                bf(vec![1, h, s, d]),
                bf(vec![1, kv, s, d]),
                bf(vec![1, kv, s, d]),
                bf(vec![2, self.channels()]),
                bf(vec![1, self.half()]),
            ],
            &p,
            [((h + kv) * d) as u32, s as u32, 1],
            [d as u32, 1, 1],
        )?;
        out.try_into()
            .map_err(|_| Error::Mlx("zaya_cca_prelude: expected 5 outputs".into()))
    }

    /// The router on normed rows `x [s, hidden]`: `(state [s, 256], index
    /// [s] uint32 (skip class -> 0), weight [s] bf16 (0 for skip))`.
    pub fn router(
        &self,
        x: &MlxArray,
        w: &RouterWeights,
        prev: Option<&MlxArray>,
    ) -> R<[MlxArray; 3]> {
        let s = x.shape()[0];
        let rh = self.router_hidden;
        let (prev_arr, scale_arr, has_prev) = match (prev, w.states_scale) {
            (Some(p), Some(sc)) => (p, sc, 1i32),
            _ => (w.down_b, w.down_b, 0i32),
        };
        let state = self
            .down
            .launch(
                &[x, w.down_w, w.down_b, prev_arr, scale_arr],
                &[MetalOutput {
                    shape: vec![s, rh],
                    dtype: DType::BF16,
                }],
                &params(&[(s as i32).to_le_bytes(), has_prev.to_le_bytes()]),
                [(rh / 8 * 64) as u32, 1, 1],
                [64, 1, 1],
            )?
            .remove(0);
        let mut out = self.tail.launch(
            &[
                &state,
                w.norm,
                w.fc1_w,
                w.fc1_b,
                w.fc2_w,
                w.fc2_b,
                w.out_w,
                w.balancing,
            ],
            &[
                MetalOutput {
                    shape: vec![s],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![s],
                    dtype: DType::BF16,
                },
            ],
            &params(&[self.eps.to_le_bytes()]),
            [(rh * s) as u32, 1, 1],
            [rh as u32, 1, 1],
        )?;
        let weight = out.remove(1);
        let index = out.remove(0);
        Ok([state, index, weight])
    }

    /// Residual scaling and the next RMSNorm: `h [s, hidden]` bf16 (times
    /// `weight` (`[s]` or `[s, 1]`) first if given), `residual [s, hidden]` f32 -> `(residual,
    /// RMSNorm(bf16(residual)) * norm)`.
    pub fn resnorm(
        &self,
        h: &MlxArray,
        residual: &MlxArray,
        sc: &ScaleWeights,
        norm: &MlxArray,
        weight: Option<&MlxArray>,
    ) -> R<[MlxArray; 2]> {
        let s = h.shape()[0];
        let hid = self.hidden;
        let (w, has) = match weight {
            Some(w) => (w, 1i32),
            None => (norm, 0i32),
        };
        let mut out = self.resnorm.launch(
            &[h, residual, sc.hb, sc.hs, sc.rb, sc.rs, norm, w],
            &[
                MetalOutput {
                    shape: vec![s, hid],
                    dtype: DType::F32,
                },
                MetalOutput {
                    shape: vec![s, hid],
                    dtype: DType::BF16,
                },
            ],
            &params(&[has.to_le_bytes(), self.eps.to_le_bytes()]),
            [(hid / 4 * s) as u32, 1, 1],
            [(hid / 4) as u32, 1, 1],
        )?;
        let normed = out.remove(1);
        let res = out.remove(0);
        Ok([res, normed])
    }

    /// Routed experts' count, for callers sizing the softmax.
    pub fn experts_plus_skip(&self) -> usize {
        self.experts1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Released layout with a router wide enough to overflow `logits[32]`.
    const CONFIG: &str = r#"{
      "architectures": ["ZayaForCausalLM"], "bos_token_id": 2, "cca_time0": 2,
      "cca_time1": 2, "eos_token_id": 106, "head_dim": 128, "hidden_size": 2048,
      "layer_types": ["hybrid", "hybrid"], "max_position_embeddings": 131072,
      "model_type": "zaya", "moe_intermediate_size": 2048, "num_attention_heads": 8,
      "num_experts": 32, "num_experts_per_tok": 1, "num_hidden_layers": 2,
      "num_key_value_heads": 2, "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-05,
      "rope_parameters": {"hybrid": {"partial_rotary_factor": 0.5, "rope_theta": 5000000,
        "rope_type": "default"}, "rope_type": "default"},
      "router_hidden_size": 256, "tie_word_embeddings": true, "vocab_size": 262272
    }"#;

    /// The router softmax indexes `logits[e]` for `e < ZE1 = n_experts + 1`,
    /// and `new` accepts `n_experts < 128`: the array must cover all of them.
    #[test]
    fn softmax_logits_hold_every_expert() {
        let cfg = ZayaConfig::from_json_str(CONFIG).unwrap();
        assert_eq!(cfg.n_experts, 32);
        let source = msl_source(&cfg);
        let marker = "threadgroup float logits[";
        let start = source.find(marker).expect("logits array") + marker.len();
        let end = start + source[start..].find(']').expect("array close");
        let len: usize = source[start..end].parse().expect("literal logits length");
        assert!(
            len > cfg.n_experts,
            "logits[{len}] < ZE1 = {}",
            cfg.n_experts + 1
        );
        assert!(
            len >= 128,
            "logits[{len}] does not cover ZE1 <= 128 (n_experts < 128)"
        );
    }
}
