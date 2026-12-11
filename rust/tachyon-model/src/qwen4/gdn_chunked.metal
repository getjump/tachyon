// Chunked gated-delta (GDN) prefill kernel, C = 8, 8x8 simdgroup_matrix.
//
// Ported from MLX PR #4020 "Adding metal kernels for the gated delta nets"
// (ml-explore/mlx, merge commit 8f76a0aa2bbf9c29698337078db333c9bea1c1bf),
// mlx/backend/metal/kernels/gated_delta_update.h, the non-NAX
// `gated_delta_fused_chunk` kernel. MLX is MIT licensed:
// Copyright (c) 2023 Apple Inc. (third_party/LICENSE.mlx). The macros and the per-chunk math below are
// the upstream text; only the kernel prologue was adapted to the
// `mx.fast.metal_kernel` body convention (the signature is generated) and the
// number of simdgroups per threadgroup is a template parameter (NSG).
//
// File layout: everything before the body marker line is the header handed to
// MLX (macros); everything after it is the kernel body.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define MLX_MTL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

#define AT(TILE, IDX) TILE.thread_elements()[IDX]
#define SUB(TILE0, TILE1, TILE2)                \
  {                                             \
    AT(TILE0, 0) = AT(TILE1, 0) - AT(TILE2, 0); \
    AT(TILE0, 1) = AT(TILE1, 1) - AT(TILE2, 1); \
  }
#define ADD(TILE0, TILE1, TILE2)                \
  {                                             \
    AT(TILE0, 0) = AT(TILE1, 0) + AT(TILE2, 0); \
    AT(TILE0, 1) = AT(TILE1, 1) + AT(TILE2, 1); \
  }
#define FMA(TILE0, S, TILE1, TILE2)                 \
  {                                                 \
    AT(TILE0, 0) = S * AT(TILE1, 0) + AT(TILE2, 0); \
    AT(TILE0, 1) = S * AT(TILE1, 1) + AT(TILE2, 1); \
  }

#define SCALE(TILE0, S) \
  {                     \
    AT(TILE0, 0) *= S;  \
    AT(TILE0, 1) *= S;  \
  }
#define SCALE2(TILE0, S0, S1) \
  {                           \
    AT(TILE0, 0) *= S0;       \
    AT(TILE0, 1) *= S1;       \
  }
#define SCALE_TRI(TILE0, S0, S1)            \
  {                                         \
    AT(TILE0, 0) *= fn > fm ? 0.f : S0;     \
    AT(TILE0, 1) *= fn + 1 > fm ? 0.f : S1; \
  }
#define SCALE_TRIEQ(TILE0, S0, S1)           \
  {                                          \
    AT(TILE0, 0) *= fn >= fm ? 0.f : S0;     \
    AT(TILE0, 1) *= fn + 1 >= fm ? 0.f : S1; \
  }

// lambdas are not supported in metal 14 so porting to macros.

// non transposed
#define LOAD_M(M, SRC, LD, B)                                                  \
  if constexpr (B) {                                                           \
    AT(M, 0) =                                                                 \
        static_cast<float>((fm < valid_rows) ? ((SRC)[fm * (LD) + fn]) : 0.f); \
    AT(M, 1) = static_cast<float>(                                             \
        (fm < valid_rows) ? ((SRC)[fm * (LD) + fn + 1]) : 0.f);                \
  } else {                                                                     \
    AT(M, 0) = static_cast<float>((SRC)[fm * (LD) + fn]);                      \
    AT(M, 1) = static_cast<float>((SRC)[fm * (LD) + fn + 1]);                  \
  }

// transposed load: sequence is the column -> mask fn / fn+1
#define LOAD_MT(M, SRC, LD, B)                                                 \
  if constexpr (B) {                                                           \
    AT(M, 0) =                                                                 \
        static_cast<float>((fn < valid_rows) ? ((SRC)[fn * (LD) + fm]) : 0.f); \
    AT(M, 1) = static_cast<float>(                                             \
        (fn + 1 < valid_rows) ? ((SRC)[(fn + 1) * (LD) + fm]) : 0.f);          \
  } else {                                                                     \
    AT(M, 0) = static_cast<float>((SRC)[fn * (LD) + fm]);                      \
    AT(M, 1) = static_cast<float>((SRC)[(fn + 1) * (LD) + fm]);                \
  }

#define PROCESS_CHUNK_SG(B, S_tile, VALID)                                     \
  {                                                                            \
    const short valid_rows = (VALID);                                          \
                                                                               \
    float g_val = (thread_index_in_simdgroup < (uint)valid_rows)               \
        ? metal::fast::log(                                                    \
              metal::max(                                                      \
                  static_cast<float>(                                          \
                      g_[thread_index_in_simdgroup * Hv + hv_idx]),            \
                  1e-6f))                                                      \
        : 0.0f;                                                                \
                                                                               \
    float gamma_val = simd_prefix_inclusive_sum(g_val);                        \
                                                                               \
    if (thread_index_in_simdgroup < C) {                                       \
      gamma[thread_index_in_simdgroup] = gamma_val;                            \
    }                                                                          \
    simdgroup_barrier(mem_flags::mem_threadgroup);                             \
                                                                               \
    float gamma_fm = metal::fast::exp(gamma[fm]);                              \
    float gamma_fmdfn = metal::fast::exp(gamma[fm] - gamma[fn]);               \
    float gamma_fmdfn1 = metal::fast::exp(gamma[fm] - gamma[fn + 1]);          \
    float gamma_Cdfn = metal::fast::exp(gamma[C - 1] - gamma[fn]);             \
    float gamma_Cdfn1 = metal::fast::exp(gamma[C - 1] - gamma[fn + 1]);        \
    float gamma_C = metal::fast::exp(gamma[C - 1]);                            \
                                                                               \
    float beta_fm = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;        \
                                                                               \
    KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(K_tile, k_ + kk, Dk * Hk, B)                                      \
      LOAD_MT(KT_tile, k_ + kk, Dk * Hk, B)                                    \
      simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);      \
    }                                                                          \
                                                                               \
    KKtK_tile = KKt_tile;                                                      \
    SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)                                   \
                                                                               \
    simdgroup_float8x8 Tinv, P;                                                \
    AT(P, 0) = AT(KKtK_tile, 0);                                               \
    AT(P, 1) = AT(KKtK_tile, 1);                                               \
    SUB(Tinv, I_tile, KKtK_tile)                                               \
                                                                               \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int step = 1; (1 << step) < C; step++) {                              \
      simdgroup_multiply(P, P, P);                                             \
      simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);                      \
    }                                                                          \
                                                                               \
    WS_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                     \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(K_tile, k_ + kk, Dk * Hk, B)                                      \
      SCALE(K_tile, beta_fm)                                                   \
      simdgroup_multiply(W_tile, Tinv, K_tile);                                \
      SCALE(W_tile, gamma_fm)                                                  \
      simdgroup_multiply_accumulate(WS_tile, W_tile, S_tile[kk / 8], WS_tile); \
    }                                                                          \
                                                                               \
    SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                                 \
                                                                               \
    LOAD_M(V_tile, v_ + dv_idx, Dv * Hv, B)                                    \
    SCALE(V_tile, beta_fm)                                                     \
    simdgroup_multiply(U_tile, Tinv, V_tile);                                  \
    SUB(delta_tile, U_tile, WS_tile)                                           \
                                                                               \
    tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(Q_tile, q_ + kk, Hk * Dk, B)                                      \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);       \
      SCALE(Q_tile, gamma_fm)                                                  \
      simdgroup_multiply_accumulate(                                           \
          tmp_tile, Q_tile, S_tile[kk / 8], tmp_tile);                         \
    }                                                                          \
                                                                               \
    SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                             \
                                                                               \
    simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);   \
                                                                               \
    if (fm < valid_rows) {                                                     \
      y[fm * Hv * Dv + dv_idx + fn] = static_cast<InT>(AT(out_tile, 0));       \
      y[fm * Hv * Dv + dv_idx + fn + 1] = static_cast<InT>(AT(out_tile, 1));   \
    }                                                                          \
                                                                               \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                                  \
      simdgroup_multiply(KD_tile, K_tile, delta_tile);                         \
      FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)                    \
    }                                                                          \
  }

// ---- tachyon extension (not upstream): DVT value tiles per simdgroup. -------
// The K-side work of a chunk (K K^T, (I+N)^-1, Q K^T, W = T K, the gamma
// vectors and every global load of q/k) does not depend on the value column,
// and the upstream kernel repeats it for each of the Dv/8 tiles. This variant
// computes it once per DVT tiles and runs only W S, Q S, K^T delta and the
// state update per tile. Same per-element arithmetic as the upstream macro.
#define PROCESS_CHUNK_DVT(B, VALID)                                            \
  {                                                                            \
    const short valid_rows = (VALID);                                          \
    float g_val = (thread_index_in_simdgroup < (uint)valid_rows)               \
        ? metal::fast::log(                                                    \
              metal::max(                                                      \
                  static_cast<float>(                                          \
                      g_[thread_index_in_simdgroup * Hv + hv_idx]),            \
                  1e-6f))                                                      \
        : 0.0f;                                                                \
    float gamma_val = simd_prefix_inclusive_sum(g_val);                        \
    if (thread_index_in_simdgroup < C) {                                       \
      gamma[thread_index_in_simdgroup] = gamma_val;                            \
    }                                                                          \
    simdgroup_barrier(mem_flags::mem_threadgroup);                             \
    float gamma_fm = metal::fast::exp(gamma[fm]);                              \
    float gamma_fmdfn = metal::fast::exp(gamma[fm] - gamma[fn]);               \
    float gamma_fmdfn1 = metal::fast::exp(gamma[fm] - gamma[fn + 1]);          \
    float gamma_Cdfn = metal::fast::exp(gamma[C - 1] - gamma[fn]);             \
    float gamma_Cdfn1 = metal::fast::exp(gamma[C - 1] - gamma[fn + 1]);        \
    float gamma_C = metal::fast::exp(gamma[C - 1]);                            \
    float beta_fm = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;        \
                                                                               \
    KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(K_tile, k_ + kk, Dk * Hk, B)                                      \
      LOAD_MT(KT_tile, k_ + kk, Dk * Hk, B)                                    \
      simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);      \
    }                                                                          \
    KKtK_tile = KKt_tile;                                                      \
    SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)                                   \
    simdgroup_float8x8 Tinv, P;                                                \
    AT(P, 0) = AT(KKtK_tile, 0);                                               \
    AT(P, 1) = AT(KKtK_tile, 1);                                               \
    SUB(Tinv, I_tile, KKtK_tile)                                               \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int step = 1; (1 << step) < C; step++) {                              \
      simdgroup_multiply(P, P, P);                                             \
      simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);                      \
    }                                                                          \
                                                                               \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int j = 0; j < DVT; j++) {                                            \
      WS_tile[j] = make_filled_simdgroup_matrix<float, 8>(0.f);                \
    }                                                                          \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(K_tile, k_ + kk, Dk * Hk, B)                                      \
      SCALE(K_tile, beta_fm)                                                   \
      simdgroup_multiply(W_tile, Tinv, K_tile);                                \
      SCALE(W_tile, gamma_fm)                                                  \
      MLX_MTL_PRAGMA_UNROLL                                                    \
      for (int j = 0; j < DVT; j++) {                                          \
        simdgroup_multiply_accumulate(                                         \
            WS_tile[j], W_tile, S_tile[j * (Dk / 8) + kk / 8], WS_tile[j]);    \
      }                                                                        \
    }                                                                          \
    SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                                 \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int j = 0; j < DVT; j++) {                                            \
      LOAD_M(V_tile, v_ + dv_idx + j * 8, Dv * Hv, B)                          \
      SCALE(V_tile, beta_fm)                                                   \
      simdgroup_multiply(U_tile, Tinv, V_tile);                                \
      SUB(delta_tile[j], U_tile, WS_tile[j])                                   \
      tmp_tile[j] = make_filled_simdgroup_matrix<float, 8>(0.f);               \
    }                                                                          \
                                                                               \
    QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(Q_tile, q_ + kk, Hk * Dk, B)                                      \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);       \
      SCALE(Q_tile, gamma_fm)                                                  \
      MLX_MTL_PRAGMA_UNROLL                                                    \
      for (int j = 0; j < DVT; j++) {                                          \
        simdgroup_multiply_accumulate(                                         \
            tmp_tile[j], Q_tile, S_tile[j * (Dk / 8) + kk / 8], tmp_tile[j]);  \
      }                                                                        \
    }                                                                          \
    SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                             \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int j = 0; j < DVT; j++) {                                            \
      simdgroup_multiply_accumulate(                                           \
          out_tile, QKt_tile, delta_tile[j], tmp_tile[j]);                     \
      if (fm < valid_rows) {                                                   \
        y[fm * Hv * Dv + dv_idx + j * 8 + fn] = static_cast<InT>(AT(out_tile, 0)); \
        y[fm * Hv * Dv + dv_idx + j * 8 + fn + 1] =                            \
            static_cast<InT>(AT(out_tile, 1));                                 \
      }                                                                        \
    }                                                                          \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                                  \
      MLX_MTL_PRAGMA_UNROLL                                                    \
      for (int j = 0; j < DVT; j++) {                                          \
        simdgroup_multiply(KD_tile, K_tile, delta_tile[j]);                    \
        FMA(S_tile[j * (Dk / 8) + kk / 8], gamma_C,                            \
            S_tile[j * (Dk / 8) + kk / 8], KD_tile)                            \
      }                                                                        \
    }                                                                          \
  }

//// BODY
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        const short qid = thread_index_in_simdgroup / 4;
        const short fm = (qid & 4) + ((thread_index_in_simdgroup / 2) % 4);
        const short fn = (qid & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;

        auto dv_idx = thread_position_in_grid.y * 8;
        const short sg_id = thread_position_in_threadgroup.y;

        // g: [B, T, Hv] f32 gate; beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        auto beta_ = beta + b_idx * T * Hv;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        simdgroup_float8x8 S_tile[Dk / 8];
        simdgroup_float8x8 V_tile, K_tile, KT_tile, Q_tile;
        simdgroup_float8x8 W_tile, U_tile;
        simdgroup_float8x8 WS_tile;
        simdgroup_float8x8 delta_tile;
        simdgroup_float8x8 tmp_tile;
        simdgroup_float8x8 QKt_tile;
        simdgroup_float8x8 out_tile;
        simdgroup_float8x8 KD_tile;
        simdgroup_float8x8 KKtK_tile, KKt_tile;

        threadgroup float gamma_all[C * NSG];
        threadgroup float* gamma = gamma_all + sg_id * C;

        simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
        AT(I_tile, 0) = (fm == fn) ? 1.0f : 0.0f;
        AT(I_tile, 1) = (fm == fn + 1) ? 1.0f : 0.0f;

        for (int kk = 0; kk < Dk; kk += 8) {
          simdgroup_load(S_tile[kk / 8], i_state + kk, Dk, ulong2(0, 0), true);
        }

        int t = 0;
        for (; t + C <= T; t += C) {
          PROCESS_CHUNK_SG(false, S_tile, C);
          q_ += C * Hk * Dk;
          k_ += C * Hk * Dk;
          v_ += C * Hv * Dv;
          beta_ += C * Hv;
          y += C * Hv * Dv;
          g_ += C * Hv;
        }
        if (t < T) {
          PROCESS_CHUNK_SG(true, S_tile, short(T - t));
        }

        for (int kk = 0; kk < Dk; kk += 8) {
          simdgroup_store(S_tile[kk / 8], o_state + kk, Dk, ulong2(0, 0), true);
        }

//// BODY_DVT
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        const short qid = thread_index_in_simdgroup / 4;
        const short fm = (qid & 4) + ((thread_index_in_simdgroup / 2) % 4);
        const short fn = (qid & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;

        auto dv_idx = thread_position_in_grid.y * 8 * DVT;
        const short sg_id = thread_position_in_threadgroup.y;

        auto g_ = g + b_idx * T * Hv;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        auto beta_ = beta + b_idx * T * Hv;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        simdgroup_float8x8 S_tile[DVT * (Dk / 8)];
        simdgroup_float8x8 V_tile, K_tile, KT_tile, Q_tile;
        simdgroup_float8x8 W_tile, U_tile;
        simdgroup_float8x8 WS_tile[DVT];
        simdgroup_float8x8 delta_tile[DVT];
        simdgroup_float8x8 tmp_tile[DVT];
        simdgroup_float8x8 QKt_tile;
        simdgroup_float8x8 out_tile;
        simdgroup_float8x8 KD_tile;
        simdgroup_float8x8 KKtK_tile, KKt_tile;

        threadgroup float gamma_all[C * NSG];
        threadgroup float* gamma = gamma_all + sg_id * C;

        simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
        AT(I_tile, 0) = (fm == fn) ? 1.0f : 0.0f;
        AT(I_tile, 1) = (fm == fn + 1) ? 1.0f : 0.0f;

        for (int j = 0; j < DVT; j++) {
          for (int kk = 0; kk < Dk; kk += 8) {
            simdgroup_load(S_tile[j * (Dk / 8) + kk / 8],
                           i_state + j * 8 * Dk + kk, Dk, ulong2(0, 0), true);
          }
        }

        int t = 0;
        for (; t + C <= T; t += C) {
          PROCESS_CHUNK_DVT(false, C);
          q_ += C * Hk * Dk;
          k_ += C * Hk * Dk;
          v_ += C * Hv * Dv;
          beta_ += C * Hv;
          y += C * Hv * Dv;
          g_ += C * Hv;
        }
        if (t < T) {
          PROCESS_CHUNK_DVT(true, short(T - t));
        }

        for (int j = 0; j < DVT; j++) {
          for (int kk = 0; kk < Dk; kk += 8) {
            simdgroup_store(S_tile[j * (Dk / 8) + kk / 8],
                            o_state + j * 8 * Dk + kk, Dk, ulong2(0, 0), true);
          }
        }
