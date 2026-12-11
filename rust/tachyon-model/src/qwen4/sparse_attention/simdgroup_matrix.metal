// Copied verbatim from mlx-lm, mlx_lm/kernels/sparse_attention.py, commit 3c5fda5c
// (https://github.com/ml-explore/mlx-lm). MIT License, Copyright (c) 2023 Apple Inc.
// Full license text: third_party/LICENSE.mlx-lm.

struct SmlaFrag {
  // 8x8 fragments: a lane holds row fm and columns fn, fn + 1, 2 values.
  SMLA_CONST short kSize = 8;
  SMLA_CONST short kRows = 1;
  SMLA_CONST short kCols = 2;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  // Q.K^T in steps of 8 dims. The lane loads dims fn, fn + 1 of its 2 query rows (its
  // values of Q) and dim fm of 8 picks, which are its score columns (its values of K^T:
  // row fm, columns fn, fn + 1 of each 8-pick fragment).
  SMLA_CONST short kStep = 8;
  SMLA_CONST short kKeys = 8;  // picks per lane
  SMLA_CONST short kQVals = 2;  // dims per query row
  SMLA_CONST short kKVals = 1;  // dims per pick
  // Score column (of the simdgroup's 32 picks) of the lane's pick n.
  METAL_FUNC static short key(short n, short fn, short fm) {
    return SmlaTile<SmlaFrag, 32>::col(n, fn);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fm; }

  // Latent column (in the simdgroup's slice) of lane column c of the output tile.
  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  // c[8 x 8] += a[8 x 8] * b[8 x 8]: one simdgroup_matrix product by the whole simdgroup,
  // each lane passing its 2 values of a, b and c.
  METAL_FUNC static void mma(
      thread frag<float>& c,
      const thread frag<float>& a,
      const thread frag<float>& b) {
    simdgroup_matrix<float, 8, 8> ma, mb, mc;
    reinterpret_cast<thread frag<float>&>(ma.thread_elements()) = a;
    reinterpret_cast<thread frag<float>&>(mb.thread_elements()) = b;
    reinterpret_cast<thread frag<float>&>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    c = reinterpret_cast<thread frag<float>&>(mc.thread_elements());
  }

  // s[16 x 32] += q[16 x 8] * k^T[8 x 32]: 2 x 4 products.
  //   s: the score tile, 16 heads x the simdgroup's 32 picks.
  //   q: dims fn, fn + 1 of the lane's 2 query rows (heads fm, fm + 8).
  //   k: dim fm of the lane's 8 picks.
  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 2> (&q)[2],
      const thread vec<T, 1> (&k)[8]) {
    // Fragments: a[i] is heads 8i .. 8i + 7, b[n] picks 8n .. 8n + 7 (two per lane).
    frag<float> a[2], b[4];
    SMLA_UNROLL for (short i = 0; i < 2; i++) a[i] = frag<float>(q[i]);
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      b[n] = frag<float>(float(k[2 * n][0]), float(k[2 * n + 1][0]));
    }
    // One product per (head fragment i, pick fragment n).
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short n = 0; n < 4; n++) mma(s.f[i][n], a[i], b[n]);
    }
  }

  // o[16 x 32] += p[16 x 8] * v[8 x 32]: 32 latent columns from 8 picks, 2 x 4 products.
  //   o:  the output tile, 16 heads x the simdgroup's latent columns; updates its fragment
  //       columns n0 .. n0 + 3.
  //   p:  the probabilities of the 16 heads for the 8 picks, one fragment per 8 heads.
  //   v:  the 8 picks' rows of the latent cache, 32 columns as 4 fragments.
  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[2][N],
      short n0,
      const thread frag<float> (&p)[2],
      const thread frag<T> (&v)[4]) {
    // One product per (latent fragment n, head fragment i).
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      const frag<float> b = frag<float>(v[n]);
      SMLA_UNROLL for (short i = 0; i < 2; i++) mma(o[i][n0 + n], p[i], b);
    }
  }
};
