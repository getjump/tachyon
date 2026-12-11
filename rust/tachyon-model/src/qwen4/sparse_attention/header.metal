// Copied verbatim from mlx-lm, mlx_lm/kernels/sparse_attention.py, commit 3c5fda5c
// (https://github.com/ml-explore/mlx-lm). MIT License, Copyright (c) 2023 Apple Inc.
// Full license text: third_party/LICENSE.mlx-lm.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SMLA_UNROLL _Pragma("clang loop unroll(full)")
#define SMLA_CONST static constant constexpr const

// Lane layout of the fragments: a lane holds rows fm + 8 * i (i < F::kRows) and columns fn + j (j < F::kCols)
// of an F::kSize x F::kSize fragment, as value i * F::kCols + j.
template <typename F>
METAL_FUNC short2 smla_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * F::kCols;
  return short2{fn, fm};
}

// The lane's part of a 16 x COLS float32 tile (the scores s or the output o) whose rows are
// the threadgroup's heads (G used, the others padding). Each lane holds 2 rows and
// COLS / 4 columns of it:
// lane row r < 2 is head fm + 8 * r and lane column c < kCols is value c % F::kCols of
// fragment column c / F::kCols.
template <typename F, short COLS>
struct SmlaTile {
  SMLA_CONST short kM = 16 / F::kSize;  // fragments along the heads
  SMLA_CONST short kN = COLS / F::kSize;  // fragments along the columns
  SMLA_CONST short kCols = COLS / 4;  // columns per lane

  typename F::template frag<float> f[kM][kN];

  // The lane's value at its row r and column c: finds the fragment and the element within it.
  METAL_FUNC thread float& at(short r, short c) {
    thread float* v = reinterpret_cast<thread float*>(&f[r / F::kRows][c / F::kCols]);
    return v[(r % F::kRows) * F::kCols + c % F::kCols];
  }

  // The tile column (pick or latent column) that the lane's column c corresponds to.
  METAL_FUNC static short col(short c, short fn) {
    return (c / F::kCols) * F::kSize + fn + c % F::kCols;
  }
};

// One step of Q.K^T, dims c .. c + kStep: s[16 x 32] += q[16 x kStep] * k^T[kStep x 32].
//   s: the score tile, 16 heads x the simdgroup's 32 picks.
//   q: the lane's 2 query rows (heads fm, fm + 8), offset by F::q_offset to its first dim.
//   k: the lane's F::kKeys pick rows of the cache, offset by F::k_offset to its first dim.
//   c: the first dim of the step, the same for all lanes.
// Each lane loads only its own values; F::score puts them into fragments.
template <typename F, typename T>
METAL_FUNC void smla_score_step(
    thread SmlaTile<F, 32>& s,
    const thread metal::array<const device T*, 2>& q,
    const thread metal::array<const device T*, F::kKeys>& k,
    int c) {
  vec<T, F::kQVals> qv[2];
  vec<T, F::kKVals> kv[F::kKeys];
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    SMLA_UNROLL for (short j = 0; j < F::kQVals; j++) qv[i][j] = q[i][c + j];
  }
  SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
    SMLA_UNROLL for (short j = 0; j < F::kKVals; j++) kv[n][j] = k[n][c + j];
  }
  F::score(s, qv, kv);
}
