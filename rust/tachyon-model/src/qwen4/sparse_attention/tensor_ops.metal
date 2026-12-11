// Copied verbatim from mlx-lm, mlx_lm/kernels/sparse_attention.py, commit 3c5fda5c
// (https://github.com/ml-explore/mlx-lm). MIT License, Copyright (c) 2023 Apple Inc.
// Full license text: third_party/LICENSE.mlx-lm.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct SmlaFrag {
  // 16x16 fragments: a lane holds rows fm, fm + 8 and columns fn .. fn + 3, 8 values.
  SMLA_CONST short kSize = 16;
  SMLA_CONST short kRows = 2;
  SMLA_CONST short kCols = 4;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  // Q.K^T in steps of 16 dims. The lane loads dims fn .. fn + 3 of its 2 query rows and of
  // 4 picks: rows fm and fm + 8 of both 16-pick fragments.
  SMLA_CONST short kStep = 16;
  SMLA_CONST short kKeys = 4;  // picks per lane
  SMLA_CONST short kQVals = 4;  // dims per query row
  SMLA_CONST short kKVals = 4;  // dims per pick
  // Score column (of the simdgroup's 32 picks) of the lane's pick n.
  METAL_FUNC static short key(short n, short fn, short fm) {
    return (n / 2) * 16 + fm + 8 * (n % 2);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fn; }

  // Latent column (in the simdgroup's slice) of lane column c of the output tile.
  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  // c[16 x 32] += a[16 x 16] * b[16 x 32]: one matmul2d by the whole simdgroup, each lane
  // passing its 8 values of every fragment. b and c come as two 16x16 fragments along the
  // columns (b0, b1 and c0, c1).
  template <bool TB, typename AT, typename BT>
  METAL_FUNC static void mma(
      thread frag<float>& c0,
      thread frag<float>& c1,
      const thread frag<AT>& a,
      const thread frag<BT>& b0,
      const thread frag<BT>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      ca[i] = a[i];
      cb[i] = b0[i];
      cb[8 + i] = b1[i];
      cc[i] = c0[i];
      cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      c0[i] = cc[i];
      c1[i] = cc[8 + i];
    }
  }

  // s[16 x 32] += q[16 x 16] * k^T[16 x 32]: one product.
  //   s: the score tile, 16 heads x the simdgroup's 32 picks.
  //   q: dims fn .. fn + 3 of the lane's 2 query rows (heads fm, fm + 8).
  //   k: the same 4 dims of the lane's 4 picks (rows fm, fm + 8 of both pick fragments).
  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 4> (&q)[2],
      const thread vec<T, 4> (&k)[4]) {
    // Fragments: a is all 16 heads; b0, b1 are picks 0-15 and 16-31, as rows of k.
    frag<T> a, b0, b1;
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short j = 0; j < 4; j++) {
        a[i * 4 + j] = q[i][j];
        b0[i * 4 + j] = k[i][j];
        b1[i * 4 + j] = k[2 + i][j];
      }
    }
    mma<true>(s.f[0][0], s.f[0][1], a, b0, b1);
  }

  // o[16 x 32] += p[16 x 16] * v[16 x 32]: 32 latent columns from 16 picks, one product.
  //   o:  the output tile, 16 heads x the simdgroup's latent columns; updates its fragment
  //       columns n0, n0 + 1.
  //   p:  the probabilities of the 16 heads for the 16 picks, one fragment.
  //   v:  the 16 picks' rows of the latent cache, 32 columns as 2 fragments.
  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[1][N],
      short n0,
      const thread frag<float> (&p)[1],
      const thread frag<T> (&v)[2]) {
    mma<false>(o[0][n0], o[0][n0 + 1], p[0], v[0], v[1]);
  }
};
