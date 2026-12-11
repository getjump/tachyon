// QSA decode block scores in one dispatch. The reference chain is
//   astype(f32) of the block keys, matmul(q [H,1,D], k^T [D,n]) (MLX folds the
//   heads into the rows of a steel GEMM: fp32 simdgroup 8x8x8 MMAs chained
//   over D in order), maximum(., 0), sum over the H heads (sequential from 0),
//   divide by sqrt(D).
// This kernel runs the same MMA chain on the bf16 keys read directly (the
// cast is exact) and the same epilogue, so the scores keep their bits and the
// f32 copy of every block key and four elementwise passes disappear.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

struct QsaScoreParams {
  uint n;       // blocks
  float denom;  // sqrt(D)
};

constant constexpr uint QS_SGS = 4;  // simdgroups per threadgroup
constant constexpr uint QS_D = 128;
constant constexpr uint QS_H = 4;

[[kernel, max_total_threads_per_threadgroup(QS_SGS * 32)]] void
tachyon_qsa_scores(
    const device float* q [[buffer(0)]],        // [B, H, D]
    const device ushort* keys [[buffer(1)]],    // [B, n, D] bf16
    device float* scores [[buffer(2)]],         // [B, n]
    constant QsaScoreParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float qs[8 * QS_D];
  threadgroup float kb[QS_SGS][8 * QS_D];
  threadgroup float ob[QS_SGS][64];

  const device float* qb = q + size_t(tgid.y) * QS_H * QS_D;
  for (uint i = lid; i < 8 * QS_D; i += QS_SGS * 32) {
    qs[i] = i < QS_H * QS_D ? qb[i] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col0 = (tgid.x * QS_SGS + simd_gid) * 8;
  if (col0 >= p.n) {
    return;
  }
  const device ushort* kr = keys + size_t(tgid.y) * p.n * QS_D;
  threadgroup float* kt = kb[simd_gid];
  for (uint i = simd_lid; i < 8 * QS_D; i += 32) {
    const uint c = i / QS_D;
    const uint row = min(col0 + c, p.n - 1);
    kt[i] = as_type<float>(uint(kr[size_t(row) * QS_D + (i % QS_D)]) << 16);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 acc = simdgroup_float8x8(0);
  for (uint k0 = 0; k0 < QS_D; k0 += 8) {
    simdgroup_float8x8 a;
    simdgroup_float8x8 b;
    simdgroup_load(a, qs + k0, QS_D);
    simdgroup_load(b, kt + k0, QS_D, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(acc, a, b, acc);
  }
  threadgroup float* o = ob[simd_gid];
  simdgroup_store(acc, o, 8);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lid < 8 && col0 + simd_lid < p.n) {
    float total = 0.0f;
    for (uint h = 0; h < QS_H; h++) {
      const float v = o[h * 8 + simd_lid];
      const float relu = (isnan(v) || v > 0.0f) ? v : 0.0f;
      total = total + relu;
    }
    scores[size_t(tgid.y) * p.n + col0 + simd_lid] = total / p.denom;
  }
}
