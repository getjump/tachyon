// Fused decode kernels for the torch backend; see tk.h for the host API.
//
// Every kernel mirrors the rounding points of the ATen reference in
// torch_bridge.cc: an activation the reference holds as a bf16 tensor is
// rounded to bf16 here at the same place (`rbf`), accumulations run in f32.
// The int4 matrix-vector products follow MLX's affine form, per 32-value
// chunk: scale * sum(q * x) + bias * sum(x).

#include "tk_port.h"
#include "tk.h"

namespace tk {

// The supported geometry (checked by the bridge).
constexpr int D = 2048;
constexpr int HC = 4;
constexpr int HS = D * HC;  // the hyper streams of one row
constexpr int LOWRANK = 256;
constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
constexpr int KEYD = NK * DK;               // 2048
constexpr int VALD = NV * DV;               // 4096
constexpr int CONVC = 2 * KEYD + VALD;      // 8192
constexpr int GIN = CONVC + VALD + NV + NV; // 12352: qkv | z | b | a
constexpr int NH = 16, NKV = 2, HDIM = 256, ROPE = 64;
constexpr int QW_ROW = 2 * HDIM;            // q and its gate, per head
constexpr int ATT_K = NH * QW_ROW;          // 8192: the k rows start here
constexpr int ATT_V = ATT_K + NKV * HDIM;   // 8704
constexpr int E = 256, TOPK = 8, FF = 512, SLOTS = TOPK + 1;

__device__ __forceinline__ float neg_inf() { return bitsf(0xff800000u); }

// ---------------------------------------------------------------------------
// int4 matrix-vector core

// Eight bf16 values (one 16-byte word) as f32.
__device__ __forceinline__ void unpack8(const U4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[2 * j] = bitsf(w[j] << 16);
    v[2 * j + 1] = bitsf(w[j] & 0xffff0000u);
  }
}

// x row `r`, values 8e .. 8e + 7, as f32.
struct XRow {
  const uint16_t* x;
  int ld;
  __device__ __forceinline__ void load8(int r, int e, float (&v)[8]) const {
    unpack8(ld4(x + (size_t)r * ld + (size_t)e * 8), v);
  }
};

// sum_j q_j * x_j over the eight nibbles of one word.
__device__ __forceinline__ float qdot8(uint32_t w, const float (&x)[8]) {
  const uint32_t lo = w & 0x0f0f0f0fu;
  const uint32_t hi = (w >> 4) & 0x0f0f0f0fu;
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    a0 += (float)((lo >> (8 * b)) & 0xffu) * x[2 * b];
    a1 += (float)((hi >> (8 * b)) & 0xffu) * x[2 * b + 1];
  }
  return a0 + a1;
}

__device__ __forceinline__ uint32_t word(const U4& u, int i) {
  return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w;
}

__device__ __forceinline__ float sb_scale(uint32_t sb) { return bitsf(sb << 16); }
__device__ __forceinline__ float sb_bias(uint32_t sb) { return bitsf(sb & 0xffff0000u); }

// Dot products of NR weight rows (row bases q[i], sb[i] of a K-wide matrix)
// with R rows of x, split over a group of LG lanes: lane `lane` takes the
// 32-value chunks lane, lane + LG, ... Every lane of the group ends with the
// full sums.
template <int K, int LG, int NR, int R, class X>
__device__ __forceinline__ void qmv_acc(
    const X& x, const uint32_t* const (&q)[NR], const uint32_t* const (&sb)[NR], int lane,
    float (&acc)[R][NR]) {
  constexpr int CH = K / 32;
  static_assert(CH % LG == 0, "K must split evenly over the lane group");
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      acc[r][i] = 0.0f;
    }
  }
#pragma unroll 2
  for (int s = 0; s < CH / LG; ++s) {
    const int c = s * LG + lane;
    U4 qv[NR];
    uint32_t sv[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      qv[i] = ld4(q[i] + (size_t)c * 4);
      sv[i] = sb[i][c >> 1];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float d[NR];
#pragma unroll
      for (int i = 0; i < NR; ++i) {
        d[i] = 0.0f;
      }
      float xs = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float xv[8];
        x.load8(r, c * 4 + e, xv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          xs += xv[j];
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {
          d[i] += qdot8(word(qv[i], e), xv);
        }
      }
#pragma unroll
      for (int i = 0; i < NR; ++i) {
        acc[r][i] += sb_scale(sv[i]) * d[i] + sb_bias(sv[i]) * xs;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      acc[r][i] = group_sum<LG>(acc[r][i]);
    }
  }
}

template <int K>
__device__ __forceinline__ const uint32_t* qrow(const QW& w, int64_t row) {
  return w.q + (size_t)row * (K / 8);
}
template <int K>
__device__ __forceinline__ const uint32_t* sbrow(const QW& w, int64_t row) {
  return w.sb + (size_t)row * (K / 64);
}

// ---------------------------------------------------------------------------
// embedding

__global__ __launch_bounds__(kBlock) void k_embed(
    const uint32_t* q, const uint16_t* s, const uint16_t* b, const int64_t* ids,
    uint16_t* h, unsigned long long* amax) {
  const int r = bidy();
  const int j = bidx() * kBlock + tid();
  const int64_t id = ids[r];
  const uint32_t w = q[id * (D / 8) + j / 8];
  const float v = (float)((w >> (4 * (j % 8))) & 15u);
  const float sc = bf(s[id * (D / 64) + j / 64]);
  const float bi = bf(b[id * (D / 64) + j / 64]);
  const uint16_t e = tobf(add_rn(mul_rn(v, sc), bi));
#pragma unroll
  for (int st = 0; st < HC; ++st) {
    h[(size_t)r * HS + st * D + j] = e;
  }
  if (amax != nullptr && j == 0) {
    amax[r] = 0ull;
  }
}

// ---------------------------------------------------------------------------
// hyper-connection input mix (decode, one row)

// kHcRows rows per block. Thread t owns the 32-value chunk t of the 8192-wide
// row (HS / 32 == kBlock): it loads its part of h once, takes the stream RMS
// from one block reduction, normalizes in registers, and adds its chunk's
// share of every row; the rows' sums then go through the block.
constexpr int kHcRows = 2;

__global__ __launch_bounds__(kBlock) void k_hc_down(
    QW w, int n, const uint16_t* h, const uint16_t* nw, float eps, uint16_t* low,
    uint16_t* inject, float* rstd_out) {
  static_assert(HS / 32 == kBlock, "one 32-value chunk per thread");
  static_assert((D / 32) % TK_WARP == 0, "a warp stays inside one stream");
  constexpr int WPS = D / 32 / TK_WARP;  // warps per stream
  __shared__ float red[kWarps];
  __shared__ float rs[HC];
  __shared__ float part[kWarps][kHcRows];
  const int t = tid();
  const int warp = t / TK_WARP;
  const int lane = t % TK_WARP;
  float xv[4][8];
  float ss = 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    unpack8(ld4(h + (size_t)(t * 4 + e) * 8), xv[e]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ss += xv[e][i] * xv[e][i];
    }
  }
  ss = group_sum<TK_WARP>(ss);
  if (lane == 0) {
    red[warp] = ss;
  }
  sync();
  if (t < HC) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < WPS; ++i) {
      sum += red[t * WPS + i];
    }
    rs[t] = rsq(sum / (float)D + eps);
    if (bidx() == 0) {
      rstd_out[t] = rs[t];
    }
  }
  sync();
  const float r = rs[t / (D / 32)];
  float xs = 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    float wv[8];
    unpack8(ld4(nw + (size_t)(t * 4 + e) * 8), wv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xv[e][i] = rbf(rbf(xv[e][i] * r) * wv[i]);
      xs += xv[e][i];
    }
  }
  const int row0 = bidx() * kHcRows;
#pragma unroll
  for (int j = 0; j < kHcRows; ++j) {
    const int row = row0 + j < n ? row0 + j : n - 1;
    const U4 qv = ld4(qrow<HS>(w, row) + (size_t)t * 4);
    const uint32_t sv = sbrow<HS>(w, row)[t >> 1];
    float d = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      d += qdot8(word(qv, e), xv[e]);
    }
    const float a = group_sum<TK_WARP>(sb_scale(sv) * d + sb_bias(sv) * xs);
    if (lane == 0) {
      part[warp][j] = a;
    }
  }
  sync();
  if (t < kHcRows && row0 + t < n) {
    const int g = row0 + t;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
      sum += part[i][t];
    }
    const float y = rbf(sum);
    if (g < LOWRANK) {
      low[g] = tobf(silu(y));
    } else {
      inject[g - LOWRANK] = tobf(2.0f * rbf(sigmoid(y)));
    }
  }
}

// LG 8 (K = 256 is 8 chunks), the 4 stream rows of one output column per
// group, 32 columns per block.
__global__ __launch_bounds__(kBlock) void k_hc_up_mix(
    QW w, const uint16_t* low, const uint16_t* h, const uint16_t* nw, const float* rstd,
    uint16_t* mixed) {
  constexpr int LG = 8;
  const int lane = tid() % LG;
  const int j = bidx() * (kBlock / LG) + tid() / LG;
  const uint32_t* q[HC];
  const uint32_t* sb[HC];
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    q[s] = qrow<LOWRANK>(w, s * D + j);
    sb[s] = sbrow<LOWRANK>(w, s * D + j);
  }
  float acc[1][HC];
  qmv_acc<LOWRANK, LG, HC, 1>(XRow{low, LOWRANK}, q, sb, lane, acc);
  if (lane == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float wv = rbf(sigmoid(rbf(acc[0][s])));
      const float nv = rbf(rbf(bf(h[s * D + j]) * rstd[s]) * bf(nw[s * D + j]));
      sum += rbf(wv * nv);
    }
    mixed[j] = tobf(sum / (float)HC);
  }
}

// ---------------------------------------------------------------------------
// gated deltanet

// LG 16, two rows per group, 32 rows per block. Rows below CONVC go through
// the depthwise causal conv (4 taps, the state shifts in place) and silu.
__global__ __launch_bounds__(kBlock) void k_gdn_in(
    QW w, const uint16_t* x, uint16_t* cs, const float* cw, uint16_t* out) {
  constexpr int LG = 16, NR = 2;
  const int lane = tid() % LG;
  const int g = bidx() * (kBlock / LG) + tid() / LG;
  const uint32_t* q[NR];
  const uint32_t* sb[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int row = g * NR + i < GIN ? g * NR + i : GIN - 1;
    q[i] = qrow<D>(w, row);
    sb[i] = sbrow<D>(w, row);
  }
  float acc[1][NR];
  qmv_acc<D, LG, NR, 1>(XRow{x, D}, q, sb, lane, acc);
  if (lane != 0) {
    return;
  }
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int n = g * NR + i;
    if (n >= GIN) {
      continue;
    }
    const float y = rbf(acc[0][i]);
    if (n < CONVC) {
      const float i0 = bf(cs[n]);
      const float i1 = bf(cs[CONVC + n]);
      const float i2 = bf(cs[2 * CONVC + n]);
      float a = mul_rn(i0, cw[n * 4 + 0]);
      a = add_rn(a, mul_rn(i1, cw[n * 4 + 1]));
      a = add_rn(a, mul_rn(i2, cw[n * 4 + 2]));
      a = add_rn(a, mul_rn(y, cw[n * 4 + 3]));
      out[n] = tobf(silu(rbf(a)));
      cs[n] = cs[CONVC + n];
      cs[CONVC + n] = cs[2 * CONVC + n];
      cs[2 * CONVC + n] = tobf(y);
    } else {
      out[n] = tobf(y);
    }
  }
}

// One block per value head. 32 lanes share a state row (4 columns each) and
// a thread walks 16 rows of the head.
__global__ __launch_bounds__(kBlock) void k_gdn_rec(
    const uint16_t* gin, float* rec, const float* neg_a, const uint16_t* dt_bias,
    const uint16_t* norm_w, float eps, int gate_silu, uint16_t* o) {
  __shared__ float sq[DK];
  __shared__ float sk[DK];
  __shared__ float sy[DV];
  __shared__ float red[kWarps];
  const int hv = bidx();
  const int kh = hv / (NV / NK);
  const int t = tid();

  // The reference's scalars, computed in double: 1/sqrt(dk), 1/dk, 1e-6/dk.
  const float inv = 0.08838834764831845f;
  const float inv2 = 0.0078125f;
  const float eps_qk = 7.8125e-9f;
  float qv = 0.0f, kv = 0.0f;
  if (t < DK) {
    qv = bf(gin[kh * DK + t]);
    kv = bf(gin[KEYD + kh * DK + t]);
  }
  const float rq = rsq(block_sum(qv * qv, red) / (float)DK + eps_qk);
  const float rk = rsq(block_sum(kv * kv, red) / (float)DK + eps_qk);
  if (t < DK) {
    sq[t] = rbf(rbf(qv * rq) * inv2);
    sk[t] = rbf(rbf(kv * rk) * inv);
  }
  sync();

  const float beta = rbf(sigmoid(bf(gin[CONVC + VALD + hv])));
  const float av = rbf(bf(gin[CONVC + VALD + NV + hv]) + bf(dt_bias[hv]));
  const float sp = rbf(softplus(av));
  const float gdec = ex(mul_rn(neg_a[hv], sp));

  // 32 lanes span one state row (128 f32 = 512 bytes, 4 columns a lane);
  // a thread walks RPT rows, RSTEP apart.
  constexpr int RPI = TK_WARP / 32;          // rows per warp instruction
  constexpr int RPT = DV / (kWarps * RPI);   // rows per thread: 16
  constexpr int RSTEP = kWarps * RPI;
  const int lane = t % TK_WARP;
  const int c4 = (lane % 32) * 4;
  const int i0 = (t / TK_WARP) * RPI + lane / 32;
  float kq[4], kk[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    kq[j] = sq[c4 + j];
    kk[j] = sk[c4 + j];
  }
  float* base = rec + (size_t)hv * DV * DK + c4;
  float ysq = 0.0f;
#pragma unroll 4
  for (int u = 0; u < RPT; ++u) {
    const int i = i0 + u * RSTEP;
    float* p = base + (size_t)i * DK;
    const U4 v4 = ld4(p);
    float s[4] = {bitsf(v4.x), bitsf(v4.y), bitsf(v4.z), bitsf(v4.w)};
    float kvm = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s[j] = mul_rn(s[j], gdec);
      kvm += s[j] * kk[j];
    }
    kvm = group_sum<32>(kvm);
    const float vi = bf(gin[2 * KEYD + hv * DV + i]);
    const float delta = mul_rn(sub_rn(vi, kvm), beta);
    float y = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s[j] = add_rn(s[j], mul_rn(delta, kk[j]));
      y += s[j] * kq[j];
    }
    y = group_sum<32>(y);
    U4 o4;
    o4.x = fbits(s[0]);
    o4.y = fbits(s[1]);
    o4.z = fbits(s[2]);
    o4.w = fbits(s[3]);
    *reinterpret_cast<U4*>(p) = o4;
    const float yb = rbf(y);
    if (c4 == 0) {
      sy[i] = yb;
      ysq += yb * yb;
    }
  }
  const float ry = rsq(block_sum(ysq, red) / (float)DV + eps);
  if (t < DV) {
    const float yb = sy[t];
    const float on = rbf(rbf(yb * ry) * bf(norm_w[t]));
    const float z = bf(gin[CONVC + hv * DV + t]);
    const float act = gate_silu ? silu(z) : sigmoid(z);
    o[hv * DV + t] = tobf(on * act);
  }
}

// ---------------------------------------------------------------------------
// projections back into the hyper streams

// LG 32, one row per group, 8 rows per block; W [2048, 4096].
__global__ __launch_bounds__(kBlock) void k_out_inject(
    QW w, const uint16_t* x, const uint16_t* inject, uint16_t* h) {
  constexpr int LG = 32, K = 4096;
  const int lane = tid() % LG;
  const int n = bidx() * (kBlock / LG) + tid() / LG;
  const uint32_t* q[1] = {qrow<K>(w, n)};
  const uint32_t* sb[1] = {sbrow<K>(w, n)};
  float acc[1][1];
  qmv_acc<K, LG, 1, 1>(XRow{x, K}, q, sb, lane, acc);
  if (lane == 0) {
    const float y = rbf(acc[0][0]);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const int at = s * D + n;
      h[at] = tobf(bf(h[at]) + rbf(y * bf(inject[s])));
    }
  }
}

// LG 16, two rows per group, 32 rows per block; W [n, 2048].
__global__ __launch_bounds__(kBlock) void k_qmv_2048(QW w, int n, const uint16_t* x, uint16_t* y) {
  constexpr int LG = 16, NR = 2;
  const int lane = tid() % LG;
  const int g = bidx() * (kBlock / LG) + tid() / LG;
  const uint32_t* q[NR];
  const uint32_t* sb[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int row = g * NR + i < n ? g * NR + i : n - 1;
    q[i] = qrow<D>(w, row);
    sb[i] = sbrow<D>(w, row);
  }
  float acc[1][NR];
  qmv_acc<D, LG, NR, 1>(XRow{x, D}, q, sb, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      if (g * NR + i < n) {
        y[g * NR + i] = tobf(acc[0][i]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// attention (decode, one row)

// RMS norm of the 256 values held one per thread, times w, then RoPE on the
// first 64 lanes (non-traditional: lanes i and i + 32 rotate together).
__device__ __forceinline__ float norm_rope(
    float x, const uint16_t* w, float eps, float pos, const float* inv_freq, float* sx,
    float* red) {
  const int t = tid();
  const float r = rsq(block_sum(x * x, red) / (float)HDIM + eps);
  const float v = rbf(rbf(x * r) * bf(w[t]));
  sx[t] = v;
  sync();
  float out = v;
  if (t < ROPE) {
    const int half = ROPE / 2;
    const int f = t % half;
    const float ang = mul_rn(pos, inv_freq[f]);
    const float c = cs(ang), s = sn(ang);
    const float x1 = sx[f], x2 = sx[f + half];
    out = t < half ? rbf(sub_rn(mul_rn(x1, c), mul_rn(x2, s)))
                   : rbf(add_rn(mul_rn(x1, s), mul_rn(x2, c)));
  }
  sync();
  return out;
}

// DPL bf16 values at p as f32 (DPL 8 or 4).
template <int DPL>
__device__ __forceinline__ void ld_bf(const uint16_t* p, float (&v)[DPL]) {
  if constexpr (DPL == 8) {
    const U4 u = ld4(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = bitsf(w[j] << 16);
      v[2 * j + 1] = bitsf(w[j] & 0xffff0000u);
    }
  } else {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
#pragma unroll
    for (int j = 0; j < DPL / 2; ++j) {
      const uint32_t w = p32[j];
      v[2 * j] = bitsf(w << 16);
      v[2 * j + 1] = bitsf(w & 0xffff0000u);
    }
  }
}

// Single-token attention split over positions (flash decoding): grid (head,
// chunk of kAttnChunk positions), one thread per head dimension. The scratch
// holds the raw scores [NH, cap], each chunk's (max, sum of exp) [NH, nsplit, 2]
// and each chunk's weighted values [NH, nsplit, HDIM]. The softmax weights are
// rounded to bf16 over the global max and sum, as ATen's softmax would.
constexpr int kAttnChunk = 128;

__device__ __forceinline__ float* attn_ml(float* scratch, int cap) {
  return scratch + (size_t)NH * cap;
}

__device__ __forceinline__ float* attn_o(float* scratch, int cap) {
  return scratch + (size_t)NH * cap + (size_t)NH * (cap / kAttnChunk) * 2;
}

// q/k norm and RoPE, the new K/V row into the caches (chunk 0 of the first
// head of each KV group), the chunk's scores and its (max, sum of exp).
__global__ __launch_bounds__(kBlock) void k_attn_scores(
    const uint16_t* qkv, const uint16_t* qn, const uint16_t* kn, uint16_t* kc,
    uint16_t* vc, int cap, const int64_t* ctl, const float* inv_freq, float eps,
    float* scratch) {
  constexpr int DPL = HDIM / TK_WARP;
  static_assert(kBlock == HDIM, "one thread per head dimension");
  __shared__ float sx[HDIM];
  __shared__ float sq[HDIM];
  __shared__ float sk[HDIM];
  __shared__ float red[kWarps];
  const int hq = bidx();
  const int sp = bidy();
  const int g = hq / (NH / NKV);
  const int t = tid();
  const int pos = (int)ctl[1];
  const int p0 = sp * kAttnChunk;
  if (p0 > pos) {
    return;
  }
  const float posf = (float)pos;

  sq[t] = norm_rope(bf(qkv[hq * QW_ROW + t]), qn, eps, posf, inv_freq, sx, red);
  const float kt = norm_rope(bf(qkv[ATT_K + g * HDIM + t]), kn, eps, posf, inv_freq, sx, red);
  sk[t] = kt;
  if (sp == 0 && hq % (NH / NKV) == 0) {
    kc[((size_t)g * cap + pos) * HDIM + t] = tobf(kt);
    vc[((size_t)g * cap + pos) * HDIM + t] = tobf(bf(qkv[ATT_V + g * HDIM + t]));
  }
  sync();

  const int warp = t / TK_WARP;
  const int lane = t % TK_WARP;
  float qd[DPL];
#pragma unroll
  for (int i = 0; i < DPL; ++i) {
    qd[i] = sq[lane * DPL + i];
  }
  const float scale = 0.0625f;  // 1 / sqrt(256)
  const int p1 = pos + 1 < p0 + kAttnChunk ? pos + 1 : p0 + kAttnChunk;
  float* sc = scratch + (size_t)hq * cap;
  float mx = neg_inf();
  for (int p = p0 + warp; p < p1; p += kWarps) {
    float kd[DPL];
    if (p == pos) {
#pragma unroll
      for (int i = 0; i < DPL; ++i) {
        kd[i] = sk[lane * DPL + i];
      }
    } else {
      ld_bf<DPL>(kc + ((size_t)g * cap + p) * HDIM + lane * DPL, kd);
    }
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      dot += qd[i] * kd[i];
    }
    dot = group_sum<TK_WARP>(dot);
    const float s = mul_rn(rbf(dot), scale);
    if (lane == 0) {
      sc[p] = s;
    }
    mx = s > mx ? s : mx;
  }
  const float m = block_max(mx, red);
  float esum = 0.0f;
  for (int p = p0 + t; p < p1; p += kBlock) {
    esum += ex(sc[p] - m);
  }
  const float l = block_sum(esum, red);
  if (t == 0) {
    float* ml = attn_ml(scratch, cap) + ((size_t)hq * (cap / kAttnChunk) + sp) * 2;
    ml[0] = m;
    ml[1] = l;
  }
}

// The chunk's softmax weights over the global max and sum, times V.
__global__ __launch_bounds__(kBlock) void k_attn_values(
    const uint16_t* vc, int cap, const int64_t* ctl, float* scratch) {
  constexpr int DPL = HDIM / TK_WARP;
  __shared__ float red[kWarps];
  __shared__ float part[kWarps][HDIM];
  const int hq = bidx();
  const int sp = bidy();
  const int nsplit = cap / kAttnChunk;
  const int g = hq / (NH / NKV);
  const int t = tid();
  const int pos = (int)ctl[1];
  const int p0 = sp * kAttnChunk;
  if (p0 > pos) {
    return;
  }
  const int used = pos / kAttnChunk + 1;
  const float* ml = attn_ml(scratch, cap) + (size_t)hq * nsplit * 2;
  float mloc = neg_inf();
  for (int i = t; i < used; i += kBlock) {
    mloc = ml[2 * i] > mloc ? ml[2 * i] : mloc;
  }
  const float gm = block_max(mloc, red);
  float lsum = 0.0f;
  for (int i = t; i < used; i += kBlock) {
    lsum += ml[2 * i + 1] * ex(ml[2 * i] - gm);
  }
  const float gl = block_sum(lsum, red);

  const int warp = t / TK_WARP;
  const int lane = t % TK_WARP;
  const int p1 = pos + 1 < p0 + kAttnChunk ? pos + 1 : p0 + kAttnChunk;
  const float* sc = scratch + (size_t)hq * cap;
  float acc[DPL];
#pragma unroll
  for (int i = 0; i < DPL; ++i) {
    acc[i] = 0.0f;
  }
  for (int p = p0 + warp; p < p1; p += kWarps) {
    const float pr = rbf(ex(sc[p] - gm) / gl);
    float vd[DPL];
    ld_bf<DPL>(vc + ((size_t)g * cap + p) * HDIM + lane * DPL, vd);
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      acc[i] += pr * vd[i];
    }
  }
#pragma unroll
  for (int i = 0; i < DPL; ++i) {
    part[warp][lane * DPL + i] = acc[i];
  }
  sync();
  float o = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    o += part[w][t];
  }
  attn_o(scratch, cap)[((size_t)hq * nsplit + sp) * HDIM + t] = o;
}

// The chunks summed, times sigmoid(gate): grid (head).
__global__ __launch_bounds__(kBlock) void k_attn_out(
    const uint16_t* qkv, int cap, const int64_t* ctl, float* scratch, uint16_t* out) {
  const int hq = bidx();
  const int t = tid();
  const int used = (int)ctl[1] / kAttnChunk + 1;
  const float* po = attn_o(scratch, cap) + (size_t)hq * (cap / kAttnChunk) * HDIM;
  float o = 0.0f;
  for (int i = 0; i < used; ++i) {
    o += po[(size_t)i * HDIM + t];
  }
  const float gate = rbf(sigmoid(bf(qkv[hq * QW_ROW + HDIM + t])));
  out[hq * HDIM + t] = tobf(rbf(o) * gate);
}

// ---------------------------------------------------------------------------
// mixture of experts

// Rows 0..255: router logits (dense bf16 weights, f32 result); row 256: the
// shared expert gate (int4). LG 32, one row per group; grid.y = token.
__global__ __launch_bounds__(kBlock) void k_moe_router(
    const uint16_t* router, QW shg_w, const uint16_t* x, float* logits, uint16_t* shg) {
  constexpr int LG = 32;
  const int r = bidy();
  const int lane = tid() % LG;
  const int g = bidx() * (kBlock / LG) + tid() / LG;
  const uint16_t* xr = x + (size_t)r * D;
  if (g < E) {
    float a = 0.0f;
#pragma unroll
    for (int s = 0; s < D / 8 / LG; ++s) {
      const int e = s * LG + lane;
      float xv[8], wv[8];
      XRow{xr, 0}.load8(0, e, xv);
      XRow{router + (size_t)g * D, 0}.load8(0, e, wv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        a += xv[j] * wv[j];
      }
    }
    a = group_sum<LG>(a);
    if (lane == 0) {
      logits[r * E + g] = a;
    }
  } else if (g == E) {
    const uint32_t* q[1] = {shg_w.q};
    const uint32_t* sb[1] = {shg_w.sb};
    float acc[1][1];
    qmv_acc<D, LG, 1, 1>(XRow{xr, D}, q, sb, lane, acc);
    if (lane == 0) {
      shg[r] = tobf(acc[0][0]);
    }
  }
}

// The 8 largest logits of one row (descending, ties to the lower index) and
// their softmax weights; run by one whole warp, results in lane 0's arrays.
__device__ __forceinline__ void top8(const float* lg, int* ids, float* probs) {
  constexpr int NPL = E / TK_WARP;
  const int lane = tid() % TK_WARP;
  float v[NPL];
#pragma unroll
  for (int i = 0; i < NPL; ++i) {
    v[i] = lg[lane + TK_WARP * i];
  }
  float tv[TOPK];
  int ti[TOPK];
#pragma unroll 1
  for (int j = 0; j < TOPK; ++j) {
    float bv = neg_inf();
    int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < NPL; ++i) {
      const int idx = lane + TK_WARP * i;
      if (v[i] > bv || (v[i] == bv && idx < bi)) {
        bv = v[i];
        bi = idx;
      }
    }
#pragma unroll
    for (int o = TK_WARP / 2; o > 0; o >>= 1) {
      const float ov = shfl_xor(bv, o);
      const int oi = shfl_xor_i(bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    tv[j] = bv;
    ti[j] = bi;
#pragma unroll
    for (int i = 0; i < NPL; ++i) {
      if (lane + TK_WARP * i == bi) {
        v[i] = neg_inf();
      }
    }
  }
  if (lane == 0) {
    float e[TOPK];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      e[j] = ex(tv[j] - tv[0]);
      sum += e[j];
    }
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      ids[j] = ti[j];
      probs[j] = e[j] / sum;
    }
  }
}

// grid (FF / 16, SLOTS, tokens). LG 16; a group computes gate row n and up
// row n of its slot's expert (slot 8: the shared expert).
__global__ __launch_bounds__(kBlock) void k_moe_gate_up(
    QW gate_st, QW up_st, QW sh_gate, QW sh_up, const float* logits, const uint16_t* x,
    int32_t* ids, float* probs, uint16_t* act) {
  constexpr int LG = 16;
  __shared__ int sid[TOPK];
  __shared__ float sp[TOPK];
  const int slot = bidy();
  const int r = bidz();
  if (tid() < TK_WARP) {
    top8(logits + (size_t)r * E, sid, sp);
  }
  sync();
  if (bidx() == 0 && slot == 0 && tid() < TOPK) {
    ids[r * TOPK + tid()] = sid[tid()];
    probs[r * TOPK + tid()] = sp[tid()];
  }
  const int lane = tid() % LG;
  const int n = bidx() * (kBlock / LG) + tid() / LG;
  const uint32_t* q[2];
  const uint32_t* sb[2];
  if (slot < TOPK) {
    const int64_t row = (int64_t)sid[slot] * FF + n;
    q[0] = qrow<D>(gate_st, row);
    sb[0] = sbrow<D>(gate_st, row);
    q[1] = qrow<D>(up_st, row);
    sb[1] = sbrow<D>(up_st, row);
  } else {
    q[0] = qrow<D>(sh_gate, n);
    sb[0] = sbrow<D>(sh_gate, n);
    q[1] = qrow<D>(sh_up, n);
    sb[1] = sbrow<D>(sh_up, n);
  }
  float acc[1][2];
  qmv_acc<D, LG, 2, 1>(XRow{x + (size_t)r * D, D}, q, sb, lane, acc);
  if (lane == 0) {
    const float gv = rbf(acc[0][0]);
    const float uv = rbf(acc[0][1]);
    act[((size_t)r * SLOTS + slot) * FF + n] = tobf(rbf(silu(gv)) * uv);
  }
}

// grid (D / 16, 1, tokens). LG 16; a group computes output row n over all
// nine slots (K = 512 each: one chunk per lane per slot).
__global__ __launch_bounds__(kBlock) void k_moe_down(
    QW down_st, QW sh_down, const int32_t* ids, const float* probs, const uint16_t* shg,
    const uint16_t* act, const uint16_t* inject, uint16_t* h, uint16_t* out) {
  constexpr int LG = 16;
  const int r = bidz();
  const int lane = tid() % LG;
  const int n = bidx() * (kBlock / LG) + tid() / LG;
  static_assert(FF / 32 == LG, "one 32-value chunk per lane and slot");
  // The weight chunks of all nine slots first (they are independent loads),
  // then the activations slot by slot.
  U4 qv[SLOTS];
  uint32_t sv[SLOTS];
#pragma unroll
  for (int j = 0; j < SLOTS; ++j) {
    const QW& w = j < TOPK ? down_st : sh_down;
    const int64_t row = j < TOPK ? (int64_t)ids[r * TOPK + j] * D + n : n;
    qv[j] = ld4(qrow<FF>(w, row) + lane * 4);
    sv[j] = sbrow<FF>(w, row)[lane >> 1];
  }
  float acc[SLOTS];
#pragma unroll 3
  for (int j = 0; j < SLOTS; ++j) {
    const XRow x{act + ((size_t)r * SLOTS + j) * FF, FF};
    float d = 0.0f, xs = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float xv[8];
      x.load8(0, lane * 4 + e, xv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        xs += xv[k];
      }
      d += qdot8(word(qv[j], e), xv);
    }
    acc[j] = group_sum<LG>(sb_scale(sv[j]) * d + sb_bias(sv[j]) * xs);
  }
  if (lane != 0) {
    return;
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
    sum = add_rn(sum, mul_rn(rbf(acc[j]), probs[r * TOPK + j]));
  }
  const float routed = rbf(sum);
  const float shared = rbf(rbf(sigmoid(bf(shg[r]))) * rbf(acc[TOPK]));
  const float y = rbf(routed + shared);
  if (inject != nullptr) {
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const int at = s * D + n;
      h[at] = tobf(bf(h[at]) + rbf(y * bf(inject[s])));
    }
  } else {
    out[(size_t)r * D + n] = tobf(y);
  }
}

// ---------------------------------------------------------------------------
// output head

// A key that orders like the float, ties to the lower index.
__device__ __forceinline__ unsigned long long amax_key(float f, int n) {
  const uint32_t u = fbits(f);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)ord << 32) | (unsigned long long)(0xffffffffu - (uint32_t)n);
}

// LG 16, two rows per group, 32 rows per block.
__global__ __launch_bounds__(kBlock) void k_lm_head(
    QW w, int vocab, const uint16_t* x, float* logits, unsigned long long* amax) {
  constexpr int LG = 16, NR = 2;
  __shared__ unsigned long long best[kBlock / LG];
  const int lane = tid() % LG;
  const int grp = tid() / LG;
  const int g = bidx() * (kBlock / LG) + grp;
  const uint32_t* q[NR];
  const uint32_t* sb[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int row = g * NR + i < vocab ? g * NR + i : vocab - 1;
    q[i] = qrow<D>(w, row);
    sb[i] = sbrow<D>(w, row);
  }
  float acc[1][NR];
  qmv_acc<D, LG, NR, 1>(XRow{x, D}, q, sb, lane, acc);
  if (lane == 0) {
    unsigned long long b = 0ull;
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      const int n = g * NR + i;
      if (n < vocab) {
        const float l = rbf(acc[0][i]);
        logits[n] = l;
        const unsigned long long k = amax_key(l, n);
        b = k > b ? k : b;
      }
    }
    best[grp] = b;
  }
  sync();
  if (tid() == 0) {
    unsigned long long b = 0ull;
#pragma unroll
    for (int i = 0; i < kBlock / LG; ++i) {
      b = best[i] > b ? best[i] : b;
    }
    atomic_max_u64(amax, b);
  }
}

__global__ void k_amax_index(const unsigned long long* amax, int64_t* out) {
  if (tid() == 0) {
    out[0] = (int64_t)(0xffffffffu - (uint32_t)(amax[0] & 0xffffffffull));
  }
}

// One thread per weight word: eight bf16 values.
__global__ __launch_bounds__(kBlock) void k_dequant(QW w, int64_t row0, int n, int k, uint16_t* out) {
  const int64_t i = (int64_t)bidx() * kBlock + tid();
  const int64_t words = (int64_t)n * (k / 8);
  if (i >= words) {
    return;
  }
  const int64_t r = i / (k / 8);
  const int c = (int)(i % (k / 8));
  const uint32_t q = w.q[(row0 + r) * (k / 8) + c];
  const uint32_t sbv = w.sb[(row0 + r) * (k / 64) + c / 8];
  const float s = sb_scale(sbv), b = sb_bias(sbv);
  uint16_t* o = out + r * k + (int64_t)c * 8;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o[j] = tobf(add_rn(mul_rn((float)((q >> (4 * j)) & 15u), s), b));
  }
}

// ---------------------------------------------------------------------------
// host launchers

#if defined(TK_CHECK)
struct Dim {
  unsigned x, y, z;
};
template <class... P, class... A>
void launch(void (*)(P...), Dim, void*, A&&...) {}
#define TK_LAUNCH(k, grid, stream, ...) \
  do {                                  \
    launch(k, grid, stream, __VA_ARGS__); \
  } while (0)
static const char* status() { return nullptr; }
#elif defined(TK_AMD)
using Dim = dim3;
#define TK_LAUNCH(k, grid, stream, ...) \
  hipLaunchKernelGGL(k, grid, dim3(kBlock), 0, (hipStream_t)(stream), __VA_ARGS__)
static const char* status() {
  const hipError_t e = hipGetLastError();
  return e == hipSuccess ? nullptr : hipGetErrorString(e);
}
#else
using Dim = dim3;
#define TK_LAUNCH(k, grid, stream, ...) k<<<grid, kBlock, 0, (cudaStream_t)(stream)>>>(__VA_ARGS__)
static const char* status() {
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
#endif

static unsigned blocks(int64_t n, int per) { return (unsigned)((n + per - 1) / per); }

const char* embed(
    void* stream, const uint32_t* q, const uint16_t* s, const uint16_t* b, const int64_t* ids,
    int rows, uint16_t* h, unsigned long long* amax) {
  TK_LAUNCH(k_embed, (Dim{D / kBlock, (unsigned)rows, 1}), stream, q, s, b, ids, h, amax);
  return status();
}

const char* hc_down(
    void* stream, QW w, int n, const uint16_t* h, const uint16_t* nw, float eps, uint16_t* low,
    uint16_t* inject, float* rstd) {
  TK_LAUNCH(k_hc_down, (Dim{blocks(n, kHcRows), 1, 1}), stream, w, n, h, nw, eps, low, inject, rstd);
  return status();
}

const char* hc_up_mix(
    void* stream, QW w, const uint16_t* low, const uint16_t* h, const uint16_t* nw,
    const float* rstd, uint16_t* mixed) {
  TK_LAUNCH(k_hc_up_mix, (Dim{D / (kBlock / 8), 1, 1}), stream, w, low, h, nw, rstd, mixed);
  return status();
}

const char* gdn_in(
    void* stream, QW w, const uint16_t* x, uint16_t* conv_state, const float* conv_w,
    uint16_t* out) {
  TK_LAUNCH(k_gdn_in, (Dim{blocks(GIN, kBlock / 16 * 2), 1, 1}), stream, w, x, conv_state, conv_w, out);
  return status();
}

const char* gdn_rec(
    void* stream, const uint16_t* gin, float* rec, const float* neg_a, const uint16_t* dt_bias,
    const uint16_t* norm_w, float eps, int gate_silu, uint16_t* o) {
  TK_LAUNCH(k_gdn_rec, (Dim{NV, 1, 1}), stream, gin, rec, neg_a, dt_bias, norm_w, eps, gate_silu, o);
  return status();
}

const char* out_inject(void* stream, QW w, const uint16_t* x, const uint16_t* inject, uint16_t* h) {
  TK_LAUNCH(k_out_inject, (Dim{D / (kBlock / 32), 1, 1}), stream, w, x, inject, h);
  return status();
}

const char* qmv_2048(void* stream, QW w, int n, const uint16_t* x, uint16_t* y) {
  TK_LAUNCH(k_qmv_2048, (Dim{blocks(n, kBlock / 16 * 2), 1, 1}), stream, w, n, x, y);
  return status();
}

const char* attn_core(
    void* stream, const uint16_t* qkv, const uint16_t* qn, const uint16_t* kn, uint16_t* kc,
    uint16_t* vc, int cap, const int64_t* ctl, const float* inv_freq, float eps, float* scratch,
    uint16_t* out) {
  if (cap <= 0 || cap % kAttnChunk != 0) {
    return "attn_core: cap must be a positive multiple of 128";
  }
  const unsigned ns = (unsigned)(cap / kAttnChunk);
  TK_LAUNCH(k_attn_scores, (Dim{NH, ns, 1}), stream, qkv, qn, kn, kc, vc, cap, ctl, inv_freq, eps, scratch);
  TK_LAUNCH(k_attn_values, (Dim{NH, ns, 1}), stream, vc, cap, ctl, scratch);
  TK_LAUNCH(k_attn_out, (Dim{NH, 1, 1}), stream, qkv, cap, ctl, scratch, out);
  return status();
}

size_t attn_scratch_floats(int cap) {
  return (size_t)NH * cap + (size_t)NH * (cap / kAttnChunk) * (2 + HDIM);
}

const char* moe_router(
    void* stream, const uint16_t* router, QW shg_w, const uint16_t* x, int rows, float* logits,
    uint16_t* shg) {
  TK_LAUNCH(k_moe_router, (Dim{blocks(E + 1, kBlock / 32), (unsigned)rows, 1}), stream, router, shg_w, x, logits, shg);
  return status();
}

const char* moe_gate_up(
    void* stream, QW gate_st, QW up_st, QW sh_gate, QW sh_up, const float* logits,
    const uint16_t* x, int rows, int32_t* ids, float* probs, uint16_t* act) {
  TK_LAUNCH(k_moe_gate_up, (Dim{FF / (kBlock / 16), SLOTS, (unsigned)rows}), stream, gate_st, up_st, sh_gate, sh_up, logits, x, ids, probs, act);
  return status();
}

const char* moe_down(
    void* stream, QW down_st, QW sh_down, const int32_t* ids, const float* probs,
    const uint16_t* shg, const uint16_t* act, int rows, const uint16_t* inject, uint16_t* h,
    uint16_t* out) {
  TK_LAUNCH(k_moe_down, (Dim{D / (kBlock / 16), 1, (unsigned)rows}), stream, down_st, sh_down, ids, probs, shg, act, inject, h, out);
  return status();
}

const char* lm_head(
    void* stream, QW w, int vocab, const uint16_t* x, float* logits, unsigned long long* amax) {
  TK_LAUNCH(k_lm_head, (Dim{blocks(vocab, kBlock / 16 * 2), 1, 1}), stream, w, vocab, x, logits, amax);
  return status();
}

const char* amax_index(void* stream, const unsigned long long* amax, int64_t* out) {
  TK_LAUNCH(k_amax_index, (Dim{1, 1, 1}), stream, amax, out);
  return status();
}

const char* dequant(void* stream, QW w, int64_t row0, int n, int k, uint16_t* out) {
  TK_LAUNCH(k_dequant, (Dim{blocks((int64_t)n * (k / 8), kBlock), 1, 1}), stream, w, row0, n, k, out);
  return status();
}

} // namespace tk
