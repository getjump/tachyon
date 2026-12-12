//! Larger row tiles for the sorted routed-expert matmul (prefill rows path).
//!
//! MLX's `affine_gather_qmm_rhs` (and `moe_qmm`'s replica of it) cuts every
//! expert's rows into 16-row tiles with 2 simdgroups (`BM=16, BN=32, BK=32,
//! WM=1, WN=2`). Each tile dequantizes its `32 x K` slab of the expert matrix
//! again, so an expert with 32 rows pays that twice. Here the same
//! `BlockMMA` code runs with taller tiles (`BM` 32/64/128), more simdgroups
//! and wider `BN`/`BK`. An output element of the steel `BlockMMA` is a chain
//! of 8x8-fragment `simdgroup_multiply_accumulate` over K in ascending order,
//! independent of the tile shape, of the other rows of the tile and of the
//! simdgroup layout, so every variant here gives MLX's bits (checked against
//! MLX on every shape by the tests and, on the real model, by logits hashes).
//!
//! Selected with `TACHYON_MOE_SORTED=<variant>` (default off = `moe_qmm`'s
//! kernel). The variant names are in [`VARIANTS`].

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_QMM, MathMode, MetalOutput, MlxArray};

use super::moe_qmm::{Case, MoeQmm, Quant, SortedGather, bits_equal, mlx_gather, params};

type R<T> = Result<T, Error>;

const LIBRARY: &str = "tachyon_qwen4_moe_sorted";

const KERNELS: &str = r#"
struct TqSorted {
  int M;
  int N;
  int K;
  int E;
};

struct TqList {
  int M;
  int N;
  int K;
  int E;
  int cap;
};

template <const int BM, const int BN, const int BK, const int WM, const int WN>
METAL_FUNC void tq_sorted_tile(
    const device bfloat16_t* x,
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device bfloat16_t* y,
    threadgroup bfloat16_t* Xs,
    threadgroup bfloat16_t* Ws,
    const int N,
    const int K,
    const int y_row,
    const int group,
    const short tgp_bm,
    uint3 tid,
    uint simd_group_id,
    uint simd_lane_id) {
  typedef bfloat16_t T;
  constexpr int group_size = 64;
  constexpr int bits = 4;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE, group_size, bits>;

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int K_it = K / BK;
  const size_t stride_w = size_t(N) * K_w;
  const size_t stride_s = size_t(N) * K_g;
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += y_col_long * K_w;
  scales += y_col_long * K_g;
  biases += y_col_long * K_g;

  thread mma_t mma_op(simd_group_id, simd_lane_id);
  thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      biases + group * stride_s,
      K,
      Ws,
      simd_group_id,
      simd_lane_id);

  if (tgp_bm == BM) {
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    mma_op.store_result(y, N);
  } else {
    gemm_loop_unaligned<false, true, true>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, short(BN), short(BK));
    mma_op.store_result_safe(y, N, short2(BN, tgp_bm));
  }
}

// HI-row tiles; a tile with at most LO rows runs the LO instantiation (same
// threadgroup, fewer MMA rows).
#define TQ_SORTED(name, HI, LO, BN, BK, WM, WN)                              \
  [[kernel]] void name(                                                      \
      const device bfloat16_t* x [[buffer(0)]],                              \
      const device uint32_t* w [[buffer(1)]],                                \
      const device bfloat16_t* scales [[buffer(2)]],                         \
      const device bfloat16_t* biases [[buffer(3)]],                         \
      const device int32_t* offsets [[buffer(4)]],                           \
      device bfloat16_t* y [[buffer(5)]],                                    \
      constant TqSorted& p [[buffer(6)]],                                    \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    threadgroup bfloat16_t Xs[HI * (BK + 8)];                                \
    threadgroup bfloat16_t Ws[BN * (BK + 8)];                                \
    int y_row;                                                               \
    int group;                                                               \
    short tgp_bm;                                                            \
    if (!schedule_row_tile<HI>(                                              \
            offsets, p.E, p.M, tid.y, simd_lid, y_row, group, tgp_bm)) {     \
      return;                                                                \
    }                                                                        \
    if (LO < HI && tgp_bm <= LO) {                                           \
      tq_sorted_tile<LO, BN, BK, WM, WN>(x, w, scales, biases, y, Xs, Ws,    \
          p.N, p.K, y_row, group, tgp_bm, tid, simd_gid, simd_lid);          \
    } else {                                                                 \
      tq_sorted_tile<HI, BN, BK, WM, WN>(x, w, scales, biases, y, Xs, Ws,    \
          p.N, p.K, y_row, group, tgp_bm, tid, simd_gid, simd_lid);          \
    }                                                                        \
  }

TQ_SORTED(tq_s_16x32_1x2, 16, 8, 32, 32, 1, 2)
TQ_SORTED(tq_s_32x32_1x2, 32, 16, 32, 32, 1, 2)
TQ_SORTED(tq_s_32x32_2x2, 32, 16, 32, 32, 2, 2)
TQ_SORTED(tq_s_64x32_2x2, 64, 32, 32, 32, 2, 2)
TQ_SORTED(tq_s_64x32_4x1, 64, 32, 32, 32, 4, 1)
TQ_SORTED(tq_s_32x64_2x2, 32, 16, 64, 32, 2, 2)
TQ_SORTED(tq_s_64x64_2x2, 64, 32, 64, 32, 2, 2)
TQ_SORTED(tq_s_32x32k64_2x2, 32, 16, 32, 64, 2, 2)
TQ_SORTED(tq_s_64x32k64_2x2, 64, 32, 32, 64, 2, 2)
TQ_SORTED(tq_s_64x64k64_2x2, 64, 32, 64, 64, 2, 2)
TQ_SORTED(tq_s_128x32_4x2, 128, 64, 32, 32, 4, 2)
TQ_SORTED(tq_s_128x64_4x2, 128, 64, 64, 32, 4, 2)

// Tail-aware schedule. An expert with `len` rows gets len/HI full HI-row tiles
// and a remainder `rem` that costs less MMA than one more HI tile:
//   POL & 4: rem > 64 cuts a 64-row tile (HI = 128);
//   POL & 2: rem > 32 cuts a 32-row tile (HI >= 64);
//   POL & 1: a last piece of 17..24 rows runs as 16 + (rest);
// what is left is one tile, run as the smallest of 8/16/32/64/128 rows.
template <int HI, int POL>
METAL_FUNC int tq_ntiles(int len) {
  const int full = len / HI;
  int rem = len - full * HI;
  int n = full;
  if ((POL & 4) && HI > 64 && rem > 64) {
    n++;
    rem -= 64;
  }
  if ((POL & 2) && HI > 32 && rem > 32) {
    n++;
    rem -= 32;
  }
  if (rem > 0) {
    n += ((POL & 1) && rem > 16 && rem <= 24) ? 2 : 1;
  }
  return n;
}

// Row offset inside the expert and rows of its tile `tl`.
template <int HI, int POL>
METAL_FUNC void tq_tile(int len, int tl, thread int& off, thread short& rows) {
  const int full = len / HI;
  if (tl < full) {
    off = tl * HI;
    rows = HI;
    return;
  }
  int j = tl - full;
  off = full * HI;
  int rem = len - off;
  if ((POL & 4) && HI > 64 && rem > 64) {
    if (j == 0) {
      rows = 64;
      return;
    }
    j--;
    off += 64;
    rem -= 64;
  }
  if ((POL & 2) && HI > 32 && rem > 32) {
    if (j == 0) {
      rows = 32;
      return;
    }
    j--;
    off += 32;
    rem -= 32;
  }
  if ((POL & 1) && rem > 16 && rem <= 24) {
    rows = short(j == 0 ? 16 : rem - 16);
    off += j == 0 ? 0 : 16;
    return;
  }
  rows = short(rem);
}

template <int HI, int POL>
METAL_FUNC bool tq_schedule(
    const device int32_t* offsets,
    const int num_groups,
    const int M,
    const int tile,
    const uint simd_lane_id,
    thread int& row,
    thread int& group,
    thread short& rows) {
  int tiles_before = 0;
  for (int e = 0; e < num_groups; e += 32) {
    const int g = e + simd_lane_id;
    int start = M;
    int end = M;
    if (g < num_groups) {
      start = offsets[g];
      end = g + 1 < num_groups ? offsets[g + 1] : M;
    }
    const int len = end - start;
    const int n = tq_ntiles<HI, POL>(len);
    const int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    const ushort owner_lane = ushort(simd_sum(int(tiles_through <= tile)));
    if (owner_lane < 32) {
      group = e + owner_lane;
      const int tl = tile - simd_shuffle(tiles_through - n, owner_lane);
      int off;
      tq_tile<HI, POL>(simd_shuffle(len, owner_lane), tl, off, rows);
      row = simd_shuffle(start, owner_lane) + off;
      return true;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
  }
  return false;
}

// One kernel; the tile's rows pick the instantiation (each with its own
// simdgroup layout `M x N`; all use the kernel's thread count).
#define TQ_CALL(R, BN, BK, WM, WN)                                                  \
  tq_sorted_tile<R, BN, BK, WM, WN>(x, w, scales, biases, y, Xs, Ws, p.N,    \
      p.K, y_row, group, tgp_bm, tid, simd_gid, simd_lid)

#define TQ_LAD(name, HI, POL, BN, BK, M8, N8, M16, N16, M32, N32, M64, N64, M128, N128) \
  [[kernel]] void name(                                                      \
      const device bfloat16_t* x [[buffer(0)]],                              \
      const device uint32_t* w [[buffer(1)]],                                \
      const device bfloat16_t* scales [[buffer(2)]],                         \
      const device bfloat16_t* biases [[buffer(3)]],                         \
      const device int32_t* offsets [[buffer(4)]],                           \
      device bfloat16_t* y [[buffer(5)]],                                    \
      constant TqSorted& p [[buffer(6)]],                                    \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    threadgroup bfloat16_t Xs[HI * (BK + 8)];                                \
    threadgroup bfloat16_t Ws[BN * (BK + 8)];                                \
    int y_row;                                                               \
    int group;                                                               \
    short tgp_bm;                                                            \
    if (!tq_schedule<HI, POL>(                                               \
            offsets, p.E, p.M, tid.y, simd_lid, y_row, group, tgp_bm)) {     \
      return;                                                                \
    }                                                                        \
    if (tgp_bm <= 8) {                                                       \
      TQ_CALL(8, BN, BK, M8, N8);                                                    \
    } else if (tgp_bm <= 16) {                                               \
      TQ_CALL(16, BN, BK, M16, N16);                                                 \
    } else if (tgp_bm <= 32 || HI <= 32) {                                   \
      TQ_CALL(32, BN, BK, M32, N32);                                                 \
    } else if (tgp_bm <= 64 || HI <= 64) {                                   \
      if constexpr (HI >= 64) {                                              \
        TQ_CALL(64, BN, BK, M64, N64);                                               \
      }                                                                      \
    } else {                                                                 \
      if constexpr (HI >= 128) {                                             \
        TQ_CALL(128, BN, BK, M128, N128);                                            \
      }                                                                      \
    }                                                                        \
  }

// 64 threads (a), 128 threads (b).
TQ_LAD(tq_a32p1_32, 32, 1, 32, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LAD(tq_a32p0_64, 32, 0, 64, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LAD(tq_a32p1_64, 32, 1, 64, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LAD(tq_a64p3_32, 64, 3, 32, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LAD(tq_a64p3_64, 64, 3, 64, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LAD(tq_b32p1_32, 32, 1, 32, 32, 1,4, 2,2, 2,2, 4,1, 4,1)
TQ_LAD(tq_b64p3_32, 64, 3, 32, 32, 1,4, 2,2, 2,2, 4,1, 4,1)
TQ_LAD(tq_b64p3_64, 64, 3, 64, 32, 1,4, 2,2, 2,2, 4,1, 4,1)
TQ_LAD(tq_b128p7_32, 128, 7, 32, 32, 1,4, 2,2, 2,2, 4,1, 4,1)
TQ_LAD(tq_b128p7_64, 128, 7, 64, 32, 1,4, 2,2, 2,2, 4,1, 4,1)
TQ_LAD(tq_b128p3_32, 128, 3, 32, 32, 1,4, 2,2, 2,2, 4,1, 4,1)

// The same schedule computed once per gather instead of once per threadgroup:
// one 256-thread threadgroup writes `tiles[t] = (row, expert, rows, 0)` for
// every tile t (rows = 0 past the last one).
#define TQ_LIST(name, HI, POL)                                               \
  [[kernel]] void name(                                                      \
      const device int32_t* offsets [[buffer(0)]],                           \
      device uint4* tiles [[buffer(1)]],                                     \
      constant TqList& p [[buffer(2)]],                                      \
      uint lid [[thread_position_in_threadgroup]],                           \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    threadgroup int sums[8];                                                 \
    threadgroup int carry;                                                   \
    if (lid == 0) {                                                          \
      carry = 0;                                                             \
    }                                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                         \
    for (int c = 0; c < p.E; c += 256) {                                     \
      const int g = c + int(lid);                                            \
      int start = p.M;                                                       \
      int end = p.M;                                                         \
      if (g < p.E) {                                                         \
        start = offsets[g];                                                  \
        end = g + 1 < p.E ? offsets[g + 1] : p.M;                            \
      }                                                                      \
      const int len = end - start;                                           \
      const int n = tq_ntiles<HI, POL>(len);                                 \
      const int incl = simd_prefix_inclusive_sum(n);                         \
      if (simd_lid == 31) {                                                  \
        sums[simd_gid] = incl;                                               \
      }                                                                      \
      threadgroup_barrier(mem_flags::mem_threadgroup);                       \
      int before = carry;                                                    \
      for (uint i = 0; i < simd_gid; i++) {                                  \
        before += sums[i];                                                   \
      }                                                                      \
      before += incl - n;                                                    \
      for (int j = 0; j < n; j++) {                                          \
        int off;                                                             \
        short rows;                                                          \
        tq_tile<HI, POL>(len, j, off, rows);                                 \
        if (before + j < p.cap) {                                              \
          tiles[before + j] = uint4(start + off, g, rows, 0);                \
        }                                                                    \
      }                                                                      \
      threadgroup_barrier(mem_flags::mem_threadgroup);                       \
      if (lid == 0) {                                                        \
        for (uint i = 0; i < 8; i++) {                                       \
          carry += sums[i];                                                  \
        }                                                                    \
      }                                                                      \
      threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                        \
    for (int i = carry + int(lid); i < p.cap; i += 256) {                      \
      tiles[i] = uint4(0);                                                   \
    }                                                                        \
  }

#define TQ_LADL(name, HI, POL, BN, BK, M8, N8, M16, N16, M32, N32, M64, N64, M128, N128) \
  [[kernel]] void name(                                                      \
      const device bfloat16_t* x [[buffer(0)]],                              \
      const device uint32_t* w [[buffer(1)]],                                \
      const device bfloat16_t* scales [[buffer(2)]],                         \
      const device bfloat16_t* biases [[buffer(3)]],                         \
      const device uint4* tiles [[buffer(4)]],                               \
      device bfloat16_t* y [[buffer(5)]],                                    \
      constant TqSorted& p [[buffer(6)]],                                    \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    threadgroup bfloat16_t Xs[HI * (BK + 8)];                                \
    threadgroup bfloat16_t Ws[BN * (BK + 8)];                                \
    const uint4 t = tiles[tid.y];                                            \
    if (t.z == 0) {                                                          \
      return;                                                                \
    }                                                                        \
    const int y_row = int(t.x);                                              \
    const int group = int(t.y);                                              \
    const short tgp_bm = short(t.z);                                         \
    if (tgp_bm <= 8) {                                                       \
      TQ_CALL(8, BN, BK, M8, N8);                                            \
    } else if (tgp_bm <= 16) {                                               \
      TQ_CALL(16, BN, BK, M16, N16);                                         \
    } else if (tgp_bm <= 32 || HI <= 32) {                                   \
      TQ_CALL(32, BN, BK, M32, N32);                                         \
    } else if (tgp_bm <= 64 || HI <= 64) {                                   \
      if constexpr (HI >= 64) {                                              \
        TQ_CALL(64, BN, BK, M64, N64);                                       \
      }                                                                      \
    } else {                                                                 \
      if constexpr (HI >= 128) {                                             \
        TQ_CALL(128, BN, BK, M128, N128);                                    \
      }                                                                      \
    }                                                                        \
  }

TQ_LIST(tq_list32p1, 32, 1)
TQ_LIST(tq_list32p0, 32, 0)
TQ_LIST(tq_list64p3, 64, 3)
TQ_LADL(tq_l32p1_32, 32, 1, 32, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LADL(tq_l32p1_16, 32, 1, 16, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LADL(tq_l32p1_64, 32, 1, 64, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LADL(tq_l32p0_64, 32, 0, 64, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LADL(tq_l64p3_32, 64, 3, 32, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
TQ_LADL(tq_l64p3_64, 64, 3, 64, 32, 1,2, 1,2, 1,2, 2,1, 2,1)
"#;

/// One tile shape: kernel name, rows of a full tile, columns of a tile and
/// threads per threadgroup.
#[derive(Clone, Copy, Debug)]
pub(super) struct Variant {
    pub name: &'static str,
    pub bm: usize,
    pub bn: usize,
    pub threads: u32,
    /// Tail-aware schedule (`tq_schedule`) instead of MLX's.
    pub tail: bool,
    /// The schedule comes from a tile list built by this kernel (empty = no
    /// list; the main kernel schedules itself).
    pub list: &'static str,
}

pub(super) const VARIANTS: &[Variant] = &[
    Variant {
        name: "tq_s_16x32_1x2",
        bm: 16,
        bn: 32,
        threads: 64,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_32x32_1x2",
        bm: 32,
        bn: 32,
        threads: 64,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_32x32_2x2",
        bm: 32,
        bn: 32,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_64x32_2x2",
        bm: 64,
        bn: 32,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_64x32_4x1",
        bm: 64,
        bn: 32,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_32x64_2x2",
        bm: 32,
        bn: 64,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_64x64_2x2",
        bm: 64,
        bn: 64,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_32x32k64_2x2",
        bm: 32,
        bn: 32,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_64x32k64_2x2",
        bm: 64,
        bn: 32,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_64x64k64_2x2",
        bm: 64,
        bn: 64,
        threads: 128,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_128x32_4x2",
        bm: 128,
        bn: 32,
        threads: 256,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_s_128x64_4x2",
        bm: 128,
        bn: 64,
        threads: 256,
        tail: false,
        list: "",
    },
    Variant {
        name: "tq_a32p1_32",
        bm: 32,
        bn: 32,
        threads: 64,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_a32p0_64",
        bm: 32,
        bn: 64,
        threads: 64,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_a32p1_64",
        bm: 32,
        bn: 64,
        threads: 64,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_a64p3_32",
        bm: 64,
        bn: 32,
        threads: 64,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_a64p3_64",
        bm: 64,
        bn: 64,
        threads: 64,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_b32p1_32",
        bm: 32,
        bn: 32,
        threads: 128,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_b64p3_32",
        bm: 64,
        bn: 32,
        threads: 128,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_b64p3_64",
        bm: 64,
        bn: 64,
        threads: 128,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_b128p7_32",
        bm: 128,
        bn: 32,
        threads: 128,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_b128p7_64",
        bm: 128,
        bn: 64,
        threads: 128,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_b128p3_32",
        bm: 128,
        bn: 32,
        threads: 128,
        tail: true,
        list: "",
    },
    Variant {
        name: "tq_l32p1_32",
        bm: 32,
        bn: 32,
        threads: 64,
        tail: true,
        list: "tq_list32p1",
    },
    Variant {
        name: "tq_l32p1_16",
        bm: 32,
        bn: 16,
        threads: 64,
        tail: true,
        list: "tq_list32p1",
    },
    Variant {
        name: "tq_l32p1_64",
        bm: 32,
        bn: 64,
        threads: 64,
        tail: true,
        list: "tq_list32p1",
    },
    Variant {
        name: "tq_l32p0_64",
        bm: 32,
        bn: 64,
        threads: 64,
        tail: true,
        list: "tq_list32p0",
    },
    Variant {
        name: "tq_l64p3_32",
        bm: 64,
        bn: 32,
        threads: 64,
        tail: true,
        list: "tq_list64p3",
    },
    Variant {
        name: "tq_l64p3_64",
        bm: 64,
        bn: 64,
        threads: 64,
        tail: true,
        list: "tq_list64p3",
    },
];

/// Compiled kernels of every variant.
pub(super) struct Sorted {
    source: String,
    kernels: RefCell<Vec<Option<FusedKernel>>>,
    lists: RefCell<std::collections::HashMap<&'static str, FusedKernel>>,
}

impl Sorted {
    pub(super) fn new() -> R<Self> {
        Ok(Self {
            source: format!("{METAL_QMM}\n{KERNELS}"),
            kernels: RefCell::new((0..VARIANTS.len()).map(|_| None).collect()),
            lists: RefCell::new(Default::default()),
        })
    }

    fn kernel(&self, variant: usize) -> R<()> {
        let mut k = self.kernels.borrow_mut();
        if k[variant].is_none() {
            k[variant] = Some(tachyon_mlx::fused_kernel(
                LIBRARY,
                &self.source,
                VARIANTS[variant].name,
                MathMode::Safe,
            )?);
        }
        Ok(())
    }

    /// `l` over the sorted rows `g`, with MLX's bits; `None` outside the
    /// covered shapes (same conditions as `moe_qmm`'s kernel).
    pub(super) fn run(
        &self,
        variant: usize,
        l: &Quant,
        g: &SortedGather,
        x: &MlxArray,
    ) -> R<Option<MlxArray>> {
        let variant = if variant == AUTO {
            auto_variant(l)
        } else {
            variant
        };
        let v = VARIANTS[variant];
        let Some(biases) = l.biases else {
            return Ok(None);
        };
        if l.bits != 4 || l.group_size != 64 || l.mode != "affine" || x.dtype() != "bfloat16" {
            return Ok(None);
        }
        let (w_shape, s_shape) = (l.weight.shape(), l.scales.shape());
        if w_shape.len() != 3 || l.weight.dtype() != "uint32" || w_shape[0] != g.experts {
            return Ok(None);
        }
        let (e, n, k) = (w_shape[0], w_shape[1], w_shape[2] * 8);
        // K tiles of 64 divide every model K (2048, 512); N % BN likewise.
        if n % v.bn != 0
            || k % 64 != 0
            || s_shape != [e, n, k / 64]
            || biases.shape() != s_shape
            || l.scales.dtype() != "bfloat16"
            || biases.dtype() != "bfloat16"
        {
            return Ok(None);
        }
        let shape = x.shape();
        let rank = shape.len();
        if rank < 2
            || shape[rank - 1] != k
            || shape[rank - 2] != 1
            || shape[..rank - 2] != g.shape[..]
        {
            return Ok(None);
        }
        let m = g.rows;
        let tiles_y = if v.tail {
            m.min(m.div_ceil(v.bm) + 2 * e)
        } else {
            m.min(m.div_ceil(v.bm) + e - 1)
        };
        let x = x.contiguous()?;
        let mut out_shape = shape.clone();
        out_shape[rank - 1] = n;
        self.kernel(variant)?;
        let cached = g
            .tiles
            .borrow()
            .as_ref()
            .filter(|(n, _)| *n == v.list)
            .map(|(_, t)| t.try_clone());
        let tiles_buf = if v.list.is_empty() {
            None
        } else if let Some(t) = cached {
            Some(t?)
        } else {
            let mut lists = self.lists.borrow_mut();
            if !lists.contains_key(v.list) {
                lists.insert(
                    v.list,
                    tachyon_mlx::fused_kernel(LIBRARY, &self.source, v.list, MathMode::Safe)?,
                );
            }
            let mut p = params(m, n, k, e);
            p.extend_from_slice(&(tiles_y as i32).to_le_bytes());
            let t = lists[v.list]
                .launch(
                    &[&g.offsets],
                    &[MetalOutput {
                        shape: vec![tiles_y, 4],
                        dtype: DType::U32,
                    }],
                    &p,
                    [256, 1, 1],
                    [256, 1, 1],
                )?
                .remove(0);
            *g.tiles.borrow_mut() = Some((v.list, t.try_clone()?));
            Some(t)
        };
        let kernels = self.kernels.borrow();
        let mut out = kernels[variant].as_ref().expect("built").launch(
            &[
                &x,
                l.weight,
                l.scales,
                biases,
                tiles_buf.as_ref().unwrap_or(&g.offsets),
            ],
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::BF16,
            }],
            &params(m, n, k, e),
            [(n / v.bn) as u32 * v.threads, tiles_y as u32, 1],
            [v.threads, 1, 1],
        )?;
        Ok(Some(out.remove(0)))
    }
}

/// The `auto` pseudo-variant: the best measured tile list kernel per shape.
const AUTO: usize = 1_000_000;

fn variant_index(name: &str) -> usize {
    VARIANTS
        .iter()
        .position(|x| x.name == name)
        .expect("variant")
}

/// Gate/up (`N = 512`, `K = 2048`): 32-column tiles; down (`N = 2048`,
/// `K = 512`, a short K loop): 64-column tiles.
fn auto_variant(l: &Quant) -> usize {
    if l.weight.shape().get(1).is_some_and(|&n| n >= 1024) {
        variant_index("tq_l32p1_64")
    } else {
        variant_index("tq_l32p1_32")
    }
}

/// Active variant index + 1; 0 = off; `usize::MAX` = not read yet.
static ACTIVE: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The variant selected by `TACHYON_MOE_SORTED` (a name from [`VARIANTS`],
/// `auto`, or `0`/unset for off), or the one set with
/// [`set_variant`].
pub(super) fn active() -> Option<usize> {
    let mut a = ACTIVE.load(Ordering::Relaxed);
    if a == usize::MAX {
        a = match std::env::var("TACHYON_MOE_SORTED") {
            Ok(v) if v == "auto" => AUTO + 1,
            Ok(v) if v != "0" && !v.is_empty() => {
                match VARIANTS
                    .iter()
                    .position(|x| x.name == v || x.name.trim_start_matches("tq_") == v)
                {
                    Some(i) => i + 1,
                    None => {
                        eprintln!("tachyon: TACHYON_MOE_SORTED={v}: unknown variant, off");
                        0
                    }
                }
            }
            _ => 0,
        };
        ACTIVE.store(a, Ordering::Relaxed);
    }
    a.checked_sub(1)
}

/// Select a variant by name (`None` = off) for this process.
pub fn set_variant(name: Option<&str>) -> bool {
    let a = match name {
        None => 0,
        Some("auto") => AUTO + 1,
        Some(n) => match VARIANTS
            .iter()
            .position(|x| x.name == n || x.name.trim_start_matches("tq_") == n)
        {
            Some(i) => i + 1,
            None => return false,
        },
    };
    ACTIVE.store(a, Ordering::Relaxed);
    true
}

static DUMP_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DUMP: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);

/// Append the rows-per-expert counts of every sorted gather prepared from now
/// on to `path` (one comma-separated line per `prepare`; `None` stops). This
/// evaluates the indices, so it is for a measuring pass only.
pub fn set_route_dump(path: Option<&std::path::Path>) {
    DUMP_ON.store(path.is_some(), Ordering::Relaxed);
    *DUMP.lock().unwrap() = path.map(|p| std::fs::File::create(p).expect("route dump file"));
}

pub(super) fn dump_routes(idx: &MlxArray, experts: usize) {
    use std::io::Write;
    if !DUMP_ON.load(Ordering::Relaxed) {
        return;
    }
    let mut f = DUMP.lock().unwrap();
    let Some(f) = f.as_mut() else { return };
    let ids = idx
        .astype(DType::I32)
        .and_then(|a| a.to_vec_i32())
        .expect("route dump");
    let mut counts = vec![0usize; experts];
    for &i in &ids {
        counts[i as usize] += 1;
    }
    let line: Vec<String> = counts.iter().map(|c| c.to_string()).collect();
    writeln!(f, "{}", line.join(",")).unwrap();
}

/// Names of the variants, for bench binaries.
pub fn variant_names() -> Vec<&'static str> {
    VARIANTS.iter().map(|v| v.name).collect()
}

thread_local! {
    static SHARED: OnceCell<Sorted> = const { OnceCell::new() };
}

thread_local! {
    /// First-use checks against MLX: `(variant, passed)`.
    static CHECKED: RefCell<Vec<(usize, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Whether `variant` gives MLX's `gather_qmm` bits here: both model shapes
/// (gate/up `512 x 2048`, down `2048 x 512`) over 8 experts with empty,
/// short, full and multi-tile experts. Run once per variant and process, like
/// `moe_qmm`'s own check (another MLX version can change the kernels these
/// tiles copy).
fn matches_mlx(s: &Sorted, variant: usize, q: &MoeQmm) -> R<bool> {
    let seen = CHECKED.with(|c| {
        c.borrow()
            .iter()
            .find(|(v, _)| *v == variant)
            .map(|&(_, ok)| ok)
    });
    if let Some(ok) = seen {
        return Ok(ok);
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut ok = true;
    'cases: for counts in [
        [0usize, 1, 7, 8, 9, 1, 4, 2],
        [0, 1, 7, 8, 9, 16, 17, 23],
        [40, 0, 33, 64, 1, 31, 96, 129],
    ] {
        for (n, k) in [(512usize, 2048usize), (2048, 512)] {
            let case = Case::new(&mut seed, counts.len(), n, k, &counts)?;
            let want = mlx_gather(&case.w, &case.x, &case.idx, true)?;
            let rows = q.prepare_rows(&case.idx, counts.len())?;
            let same = match s.run(variant, &(&case.w).into(), &rows, &case.x)? {
                Some(got) => bits_equal(&got, &want)?,
                None => false,
            };
            if !same {
                ok = false;
                break 'cases;
            }
        }
    }
    CHECKED.with(|c| c.borrow_mut().push((variant, ok)));
    Ok(ok)
}

/// `moe_qmm::forward` for the active variant: MLX's bits, or `None` (the
/// variant failed its first-use check and is switched off).
pub(super) fn forward(
    variant: usize,
    q: &MoeQmm,
    l: &Quant,
    g: &SortedGather,
    x: &MlxArray,
) -> R<Option<MlxArray>> {
    SHARED.with(|c| {
        let s = c.get_or_init(|| Sorted::new().expect("source assembly"));
        if !matches_mlx(s, variant, q)? {
            eprintln!("tachyon: TACHYON_MOE_SORTED kernel differs from MLX here; using the short-tile gather");
            set_variant(None);
            return Ok(None);
        }
        s.run(variant, l, g, x)
    })
}

#[cfg(test)]
mod tests {
    use super::super::moe_qmm::{self, Case, mlx_gather, next, random_experts, uniform_bf16};
    use super::*;

    fn diff(a: &MlxArray, b: &MlxArray) -> usize {
        assert_eq!(a.shape(), b.shape());
        let (a, b) = (
            a.astype(DType::F32).unwrap().to_vec_f32().unwrap(),
            b.astype(DType::F32).unwrap().to_vec_f32().unwrap(),
        );
        a.iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    }

    /// Top-8 of `e` experts for each of `s` positions, sorted; `skew` routes
    /// 3/4 of the picks to six hot experts.
    fn routed_ids(seed: &mut u64, s: usize, e: usize, top_k: usize, skew: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(s * top_k);
        for _ in 0..s {
            let mut picked: Vec<u32> = Vec::with_capacity(top_k);
            while picked.len() < top_k {
                let r = next(seed) as usize;
                let id = if skew && !r.is_multiple_of(4) {
                    (r / 4) % 6
                } else {
                    r % e
                } as u32;
                if !picked.contains(&id) {
                    picked.push(id);
                }
            }
            ids.extend(picked);
        }
        ids.sort_unstable();
        ids
    }

    fn idx_of(ids: &[u32], shape: &[usize]) -> MlxArray {
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        MlxArray::from_bytes(shape, DType::U32, &bytes).unwrap()
    }

    fn with_sorted<T>(f: impl FnOnce(&Sorted) -> T) -> T {
        SHARED.with(|c| f(c.get_or_init(|| Sorted::new().expect("sorted kernels"))))
    }

    /// Every variant against MLX's sorted gather: edge counts (empty, 1, 7,
    /// 8, 9, 15..17, 31..33, 63..65, 127..129 rows) and real-shape routing.
    #[test]
    fn variants_match_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let counts = [
            0usize, 1, 7, 8, 9, 15, 16, 17, 20, 24, 25, 31, 32, 33, 40, 47, 48, 49, 56, 63, 64, 65,
            80, 95, 96, 97, 127, 128, 129, 200, 0, 2, 4,
        ];
        let mut seed = 0x5eed_1234_5678_9abcu64;
        with_sorted(|s| {
            for (n, k) in [(512usize, 2048usize), (2048, 512)] {
                let case = Case::new(&mut seed, counts.len(), n, k, &counts).unwrap();
                let want = mlx_gather(&case.w, &case.x, &case.idx, true).unwrap();
                let g = moe_qmm::with_shared(|q| q.unwrap().prepare_rows(&case.idx, counts.len()))
                    .unwrap();
                for (i, v) in VARIANTS.iter().enumerate() {
                    let got = s
                        .run(i, &(&case.w).into(), &g, &case.x)
                        .unwrap()
                        .expect("covered");
                    assert_eq!(diff(&got, &want), 0, "edges {} N={n} K={k}", v.name);
                }
                let (e, top_k) = (256usize, 8usize);
                let w = random_experts(&mut seed, e, n, k).unwrap();
                for (rows, skew) in [
                    (128usize, false),
                    (1024, false),
                    (1024, true),
                    (2048, false),
                ] {
                    let ids = routed_ids(&mut seed, rows, e, top_k, skew);
                    let idx = idx_of(&ids, &[1, rows, top_k]);
                    let x = uniform_bf16(&mut seed, &[1, rows, top_k, 1, k], -2.0, 2.0).unwrap();
                    let want = mlx_gather(&w, &x, &idx, true).unwrap();
                    let g = moe_qmm::with_shared(|q| q.unwrap().prepare_rows(&idx, e)).unwrap();
                    for (i, v) in VARIANTS.iter().enumerate() {
                        let got = s.run(i, &(&w).into(), &g, &x).unwrap().expect("covered");
                        assert_eq!(
                            diff(&got, &want),
                            0,
                            "{} N={n} K={k} s={rows} skew={skew}",
                            v.name
                        );
                    }
                }
            }
        });
    }

    /// Every variant passes its first-use check against MLX (otherwise
    /// `forward` switches `TACHYON_MOE_SORTED` off at run time).
    #[test]
    fn first_use_check_passes() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        SHARED.with(|c| {
            let s = c.get_or_init(|| Sorted::new().unwrap());
            moe_qmm::with_shared(|q| {
                let q = q.unwrap();
                for v in (0..VARIANTS.len()).chain([AUTO]) {
                    assert!(matches_mlx(s, v, q).unwrap(), "variant {v}");
                }
                Ok(())
            })
            .unwrap();
        });
    }

    /// The `auto` policy, on real-shape routing.
    #[test]
    fn auto_matches_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let (e, top_k) = (256usize, 8usize);
        let mut seed = 0xa070_a070_1234_5678u64;
        for (n, k) in [(512usize, 2048usize), (2048, 512)] {
            let w = random_experts(&mut seed, e, n, k).unwrap();
            for (rows, skew) in [(192usize, false), (1024, true), (1024, false)] {
                let ids = routed_ids(&mut seed, rows, e, top_k, skew);
                let idx = idx_of(&ids, &[1, rows, top_k]);
                let x = uniform_bf16(&mut seed, &[1, rows, top_k, 1, k], -2.0, 2.0).unwrap();
                let want = mlx_gather(&w, &x, &idx, true).unwrap();
                let g = moe_qmm::with_shared(|q| q.unwrap().prepare_rows(&idx, e)).unwrap();
                let run = || {
                    moe_qmm::with_shared(|q| forward(AUTO, q.unwrap(), &(&w).into(), &g, &x))
                        .unwrap()
                        .expect("covered")
                };
                let got = run();
                // A second product on the same gather reuses its tile list.
                let again = run();
                assert!(g.tiles.borrow().is_some());
                assert_eq!(diff(&got, &want), 0, "auto N={n} s={rows} skew={skew}");
                assert_eq!(diff(&again, &want), 0, "auto (cached list) N={n} s={rows}");
            }
        }
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// Real routing counts from `TACHYON_ROUTE_COUNTS` (one line per layer:
    /// comma-separated rows per expert) when set.
    fn real_counts() -> Vec<Vec<usize>> {
        let Ok(p) = std::env::var("TACHYON_ROUTE_COUNTS") else {
            return vec![];
        };
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split(',').map(|v| v.trim().parse().unwrap()).collect())
            .collect()
    }

    /// Isolated TFLOPS of MLX, the production kernel and every variant at the
    /// real shapes, on uniform, balanced, skewed and (when given) real
    /// routing. Hold the model lock: `cargo test --release -p tachyon-model
    /// moe_sorted::tests::timing -- --ignored --nocapture`.
    /// `TACHYON_SORTED_ONLY=a,b` limits the variants, `TACHYON_SORTED_S=1024`
    /// the positions.
    #[test]
    #[ignore = "timing probe"]
    fn timing() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use std::time::Instant;
        let (e, top_k) = (256usize, 8usize);
        let (reps, per) = (15usize, 6usize);
        let sizes: Vec<usize> = std::env::var("TACHYON_SORTED_S")
            .unwrap_or_else(|_| "1024,2048".into())
            .split(',')
            .filter_map(|v| v.parse().ok())
            .collect();
        let only: Option<Vec<String>> = std::env::var("TACHYON_SORTED_ONLY")
            .ok()
            .map(|v| v.split(',').map(str::to_owned).collect());
        let chosen: Vec<usize> = (0..VARIANTS.len())
            .filter(|&i| {
                only.as_ref().is_none_or(|o| {
                    o.iter()
                        .any(|n| VARIANTS[i].name.trim_start_matches("tq_") == n)
                })
            })
            .collect();
        let real = real_counts();
        let mut seed = 0x5eed_0000_0000_0099u64;
        with_sorted(|s| {
            for (name, n, k) in [("gate|up", 512usize, 2048usize), ("down", 2048, 512)] {
                let w = random_experts(&mut seed, e, n, k).unwrap();
                for &sp in &sizes {
                    let rows = sp * top_k;
                    let ids_of = |c: &Vec<usize>| -> Vec<u32> {
                        c.iter()
                            .enumerate()
                            .flat_map(|(i, &c)| std::iter::repeat_n(i as u32, c))
                            .collect()
                    };
                    let mut dists: Vec<(String, Vec<Vec<u32>>)> = vec![
                        (
                            "uniform".into(),
                            vec![routed_ids(&mut seed, sp, e, top_k, false)],
                        ),
                        (
                            "skew".into(),
                            vec![routed_ids(&mut seed, sp, e, top_k, true)],
                        ),
                        (
                            "balanced".into(),
                            vec![(0..rows).map(|i| (i * e / rows) as u32).collect()],
                        ),
                    ];
                    let real_s: Vec<&Vec<usize>> = real
                        .iter()
                        .filter(|c| c.iter().sum::<usize>() == rows)
                        .collect();
                    if !real_s.is_empty() {
                        dists.push((
                            "real-all".into(),
                            real_s.iter().map(|c| ids_of(c)).collect(),
                        ));
                        // The same layers, only the experts of one size class.
                        for (cname, lo, hi) in [
                            ("hot>=128", 128usize, usize::MAX),
                            ("mid16-127", 16, 128),
                            ("cold1-15", 1, 16),
                        ] {
                            let groups = real_s
                                .iter()
                                .map(|c| {
                                    ids_of(
                                        &c.iter()
                                            .map(|&v| if v >= lo && v < hi { v } else { 0 })
                                            .collect(),
                                    )
                                })
                                .collect();
                            dists.push((format!("real-{cname}"), groups));
                        }
                    }
                    if let Ok(f) = std::env::var("TACHYON_SORTED_DISTS") {
                        dists.retain(|(n, _)| f.split(',').any(|x| n.contains(x)));
                    }
                    for (dname, groups) in dists {
                        let n_groups = groups.len();
                        let work: Vec<(MlxArray, MlxArray)> = groups
                            .iter()
                            .map(|ids| {
                                let idx = idx_of(ids, &[ids.len()]);
                                let x =
                                    uniform_bf16(&mut seed, &[ids.len(), 1, k], -2.0, 2.0).unwrap();
                                tachyon_mlx::eval(&[
                                    idx.try_clone().unwrap(),
                                    x.try_clone().unwrap(),
                                ])
                                .unwrap();
                                (idx, x)
                            })
                            .collect();
                        let per = if n_groups > 1 { 1 } else { per };
                        let flops = 2.0
                            * groups.iter().map(Vec::len).sum::<usize>() as f64
                            * n as f64
                            * k as f64;
                        let mut labels = vec!["mlx".to_string(), "prod".to_string()];
                        labels.extend(
                            chosen
                                .iter()
                                .map(|&i| VARIANTS[i].name.trim_start_matches("tq_").to_string()),
                        );
                        let mut times = vec![Vec::new(); labels.len()];
                        for rep in 0..reps + 3 {
                            for j in 0..labels.len() {
                                let v = (rep + j) % labels.len();
                                let skip_mlx =
                                    v == 0 && dname.starts_with("real-") && dname != "real-all";
                                let t = Instant::now();
                                let mut outs = Vec::new();
                                for _ in 0..per {
                                    if skip_mlx {
                                        break;
                                    }
                                    for (idx, x) in &work {
                                        outs.push(match v {
                                            0 => mlx_gather(&w, x, idx, true).unwrap(),
                                            _ => {
                                                let g = moe_qmm::with_shared(|q| {
                                                    q.unwrap().prepare_rows(idx, e)
                                                })
                                                .unwrap();
                                                if v == 1 {
                                                    moe_qmm::forward_default(&(&w).into(), x, &g)
                                                        .unwrap()
                                                        .unwrap()
                                                } else {
                                                    s.run(chosen[v - 2], &(&w).into(), &g, x)
                                                        .unwrap()
                                                        .unwrap()
                                                }
                                            }
                                        });
                                    }
                                }
                                if !outs.is_empty() {
                                    tachyon_mlx::eval(&outs).unwrap();
                                }
                                if rep >= 3 {
                                    times[v].push(t.elapsed().as_secs_f64() / per as f64);
                                }
                            }
                        }
                        let mut line = format!("{name} s={sp} {dname:<9}:");
                        for (label, t) in labels.iter().zip(times) {
                            let ms = median(t).max(1e-9) * 1e3;
                            line.push_str(&format!(
                                " {label}={ms:.3}ms/{:.2}TF",
                                flops / (ms * 1e-3) / 1e12
                            ));
                        }
                        eprintln!("{line}");
                    }
                }
            }
        });
    }
}
