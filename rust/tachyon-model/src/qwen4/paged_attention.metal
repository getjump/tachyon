// Paged attention kernels for the block-table KV cache.
//
// Adapted from MLX v0.32.5
// (https://github.com/ml-explore/mlx), mlx/backend/metal/kernels/sdpa_vector.h
// (MIT License, Copyright (c) 2023 Apple Inc.; third_party/LICENSE.mlx). The
// bf16/f16/f32 kernels (`single`, `two_pass_1`, `two_pass_2`) keep the
// upstream arithmetic, lane layout, reduction order and online-softmax steps
// (sdpa_vector, sdpa_vector_2pass_1 without the GQA/TK1 variants,
// sdpa_vector_2pass_2); only the key/value addressing reads the physical block
// from `table[token / BLOCK]` in the layer's slab instead of walking a
// contiguous pointer. So a bf16 decode step has the bits of MLX's own SDPA on
// the same rows.
//
// The int8 kernels (`gqa_i8`, `sparse_gqa_i8`) fuse dequantization into
// split-KV decode attention: a threadgroup owns one (kv head, split) and its
// simdgroups cover `HPT` query heads over `HPT` token sub-chunks, so each
// int8 row is loaded and dequantized once per `HPT` heads instead of once per
// query head. Dense and sparse (QSA picked-key) decode share the
// `two_pass_2` partial layout; they are not bit-identical to MLX SDPA over
// the dequantized rows (or to the earlier int8 kernels).
//
// The file holds five kernel bodies, split on the `// @@kernel: <name>`
// lines by cache/paged.rs (mx::fast::metal_kernel takes one body per kernel).

// @@kernel: single
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;

  typedef float U;

  thread U qv[qk_per_thread];
  thread U k[qk_per_thread];
  thread U o[v_per_thread];

  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];

  const int N = meta[0];
  const float scale = as_type<float>(uint(SCALE_BITS));
  const int gqa_factor = queries_shape[1] / k_slab_shape[2];
  const int64_t k_block_stride = k_slab_strides[0];
  const int64_t k_head_stride = k_slab_strides[2];
  const int64_t k_pos_stride = k_slab_strides[3];
  const int64_t v_block_stride = v_slab_strides[0];
  const int64_t v_head_stride = v_slab_strides[2];
  const int64_t v_pos_stride = v_slab_strides[3];

  const int q_batch_head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int kv_head_idx = q_batch_head_idx / gqa_factor;
  const int o_offset = q_batch_head_idx * tpg.y + q_seq_idx;
  const int q_offset = o_offset;
  const device T* qp = queries + q_offset * D + simd_lid * qk_per_thread;
  device T* op = out + o_offset * V + simd_gid * v_per_thread;

  for (int i = 0; i < qk_per_thread; i++) {
    qv[i] = static_cast<U>(scale) * qp[i];
  }
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0;
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;

  for (int i = simd_gid; i < N; i += BN) {
    const int lb = i / BLOCK;
    const int pos = i - lb * BLOCK;
    const int pb = table[lb];
    const device T* kp = k_slab + int64_t(pb) * k_block_stride +
        int64_t(kv_head_idx) * k_head_stride + int64_t(pos) * k_pos_stride +
        simd_lid * qk_per_thread;
    const device T* vp = v_slab + int64_t(pb) * v_block_stride +
        int64_t(kv_head_idx) * v_head_stride + int64_t(pos) * v_pos_stride +
        simd_lid * v_per_thread;
    for (int j = 0; j < qk_per_thread; j++) {
      k[j] = kp[j];
    }
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) {
      score += qv[j] * k[j];
    }
    score = simd_sum(score);

    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);

    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;

    for (int j = 0; j < v_per_thread; j++) {
      o[j] = o[j] * factor + exp_score * vp[j];
    }
  }

  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

  for (int i = 0; i < v_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; i++) {
      op[i] = static_cast<T>(o[i]);
    }
  }

// @@kernel: two_pass_1
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;
  const uint3 tptg = threads_per_threadgroup;
  const uint3 tiddg = thread_position_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr int TK = 4;

  typedef float U;

  thread U qv[qk_per_thread];
  thread U o[v_per_thread] = {0};

  const int N = meta[0];
  const float scale = as_type<float>(uint(SCALE_BITS));
  const int64_t k_block_stride = k_slab_strides[0];
  const int64_t k_head_stride = k_slab_strides[2];
  const int64_t k_pos_stride = k_slab_strides[3];
  const int64_t v_block_stride = v_slab_strides[0];
  const int64_t v_head_stride = v_slab_strides[2];
  const int64_t v_pos_stride = v_slab_strides[3];

  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y;
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_seq_len = tptg.z;
  const int q_seq_idx = tiddg.z;
  const int q_head_idx = gqa_factor * kv_head_idx + tiddg.y;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_batch_head_idx = batch_idx * num_q_heads + q_head_idx;
  const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;
  const int q_offset = o_offset;
  const device T* qp = queries + q_offset * D + simd_lid * qk_per_thread;
  const int kv_batch_head_idx = batch_idx * num_kv_heads + kv_head_idx;
  device T* op =
      out + o_offset * BLOCKS * V + block_idx * V + simd_lid * v_per_thread;
  device float* sp = sums + o_offset * BLOCKS + block_idx;
  device float* mp = maxs + o_offset * BLOCKS + block_idx;

  for (int i = 0; i < qk_per_thread; i++) {
    qv[i] = static_cast<U>(scale) * qp[i];
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;

  int i = block_idx;
  for (; i + (TK - 1) * BLOCKS < N; i += BLOCKS * TK) {
    T k_reg[TK][qk_per_thread];
    T v_reg[TK][v_per_thread];
    for (int t = 0; t < TK; t++) {
      const int ii = i + t * BLOCKS;
      const int lb = ii / BLOCK;
      const int pos = ii - lb * BLOCK;
      const int pb = table[lb];
      const device T* kp = k_slab + int64_t(pb) * k_block_stride +
          int64_t(kv_batch_head_idx) * k_head_stride +
          int64_t(pos) * k_pos_stride + simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k_reg[t][j] = kp[j];
      }
    }
    for (int t = 0; t < TK; t++) {
      const int ii = i + t * BLOCKS;
      const int lb = ii / BLOCK;
      const int pos = ii - lb * BLOCK;
      const int pb = table[lb];
      const device T* vp = v_slab + int64_t(pb) * v_block_stride +
          int64_t(kv_batch_head_idx) * v_head_stride +
          int64_t(pos) * v_pos_stride + simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        v_reg[t][j] = vp[j];
      }
    }
    for (int t = 0; t < TK; t++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv[j] * static_cast<U>(k_reg[t][j]);
      }
      score = simd_sum(score);

      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
      }
    }
  }

  for (; i < N; i += BLOCKS) {
    const int lb = i / BLOCK;
    const int pos = i - lb * BLOCK;
    const int pb = table[lb];
    const device T* kp = k_slab + int64_t(pb) * k_block_stride +
        int64_t(kv_batch_head_idx) * k_head_stride +
        int64_t(pos) * k_pos_stride + simd_lid * qk_per_thread;
    const device T* vp = v_slab + int64_t(pb) * v_block_stride +
        int64_t(kv_batch_head_idx) * v_head_stride +
        int64_t(pos) * v_pos_stride + simd_lid * v_per_thread;
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) {
      score += qv[j] * kp[j];
    }
    score = simd_sum(score);

    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < v_per_thread; j++) {
      o[j] = o[j] * factor + exp_score * vp[j];
    }
  }

  if (simd_lid == 0) {
    sp[0] = sum_exp_score;
    mp[0] = max_score;
  }
  for (int j = 0; j < v_per_thread; j++) {
    op[j] = static_cast<T>(o[j]);
  }

// @@kernel: two_pass_2
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;

  typedef float U;

  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];

  const int head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int q_offset = head_idx * tpg.y + q_seq_idx;
  const device T* part =
      partials + q_offset * BLOCKS * D + simd_gid * D + simd_lid * elem_per_thread;
  const device float* sm = sums + q_offset * BLOCKS;
  const device float* mx = maxs + q_offset * BLOCKS;
  device T* op = out + q_offset * D + simd_gid * elem_per_thread;

  U sum_exp_score = 0.0;
  U max_score = Limits<U>::finite_min;

  for (int b = 0; b < BLOCKS / BN; ++b) {
    max_score = max(max_score, mx[simd_lid + BN * b]);
  }
  max_score = simd_max(max_score);

  for (int b = 0; b < BLOCKS / BN; ++b) {
    U factor = fast::exp(mx[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sm[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  for (int b = 0; b < BLOCKS / BN; ++b) {
    U factor = fast::exp(mx[simd_gid] - max_score);
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * static_cast<U>(part[i]);
    }
    mx += BN;
    sm += BN;
    part += BN * D;
  }

  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      op[i] = static_cast<T>(o[i]);
    }
  }

// @@kernel: gqa_i8
  // Fused KV-dequant dense decode with split-KV and GQA-shared loads.
  // A threadgroup owns one (kv head, key split). Its `GQA` simdgroups cover
  // `HPT` query heads over `HPT` token sub-chunks; each simdgroup loads and
  // dequantizes a key and value row once and uses it for its `HPT` query
  // heads, so the slab is read GQA/HPT times per kv head instead of GQA times.
  // Partials use the `two_pass_2` layout with `BLOCKS * HPT` splits.
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tiddg = thread_position_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr int GQA = G;
  constexpr int HPT = H;
  constexpr int NT = GQA / HPT;

  typedef float U;

  const int N = meta[0];
  const int NQ = meta[1];
  const float scale = as_type<float>(uint(SCALE_BITS));
  const int g = tiddg.y;
  const int kv_head_idx = tid.x;
  const int block_idx = tid.z;
  const int base_head = kv_head_idx * GQA;
  const int cchunk = g / NT;
  const int h0 = (g % NT) * HPT;

  const int64_t k_i8_block_stride = k_i8_strides[0];
  const int64_t k_i8_head_stride = k_i8_strides[2];
  const int64_t k_i8_pos_stride = k_i8_strides[3];
  const int64_t v_i8_block_stride = v_i8_strides[0];
  const int64_t v_i8_head_stride = v_i8_strides[2];
  const int64_t v_i8_pos_stride = v_i8_strides[3];
  const int64_t k_tail_block_stride = k_tail_strides[0];
  const int64_t k_tail_head_stride = k_tail_strides[2];
  const int64_t k_tail_pos_stride = k_tail_strides[3];
  const int64_t v_tail_block_stride = v_tail_strides[0];
  const int64_t v_tail_head_stride = v_tail_strides[2];
  const int64_t v_tail_pos_stride = v_tail_strides[3];

  const int chunk = (N + BLOCKS - 1) / BLOCKS;
  const int kstart = block_idx * chunk;
  const int kend = min(N, kstart + chunk);
  const int sub = (chunk + HPT - 1) / HPT;
  const int s0 = kstart + cchunk * sub;
  const int s1 = min(kend, s0 + sub);

  thread T q[HPT][qk_per_thread];
  thread U o[HPT][v_per_thread];
  thread U max_score[HPT];
  thread U sum_exp_score[HPT];
  #pragma clang loop unroll(full)
  for (int h = 0; h < HPT; h++) {
    const device T* qp =
        queries + int64_t(base_head + h0 + h) * D + simd_lid * qk_per_thread;
    for (int j = 0; j < qk_per_thread; j++) {
      q[h][j] = qp[j];
    }
    max_score[h] = Limits<U>::finite_min;
    sum_exp_score[h] = 0;
    for (int j = 0; j < v_per_thread; j++) {
      o[h][j] = 0;
    }
  }

  const int i8_end = min(s1, NQ * BLOCK);
  int cur_lb = -1;
  const device S* kp_base = k_i8;
  const device S* vp_base = v_i8;
  U qk_scale = 0;
  U vs = 0;
  for (int i = s0; i < i8_end; i++) {
    const int lb = i / BLOCK;
    const int pos = i - lb * BLOCK;
    if (lb != cur_lb) {
      cur_lb = lb;
      const int pb = table[lb];
      const U ks = static_cast<U>(
          k_scales[int64_t(pb) * k_scales_strides[0] +
                   int64_t(kv_head_idx) * k_scales_strides[2]]);
      vs = static_cast<U>(
          v_scales[int64_t(pb) * v_scales_strides[0] +
                   int64_t(kv_head_idx) * v_scales_strides[2]]);
      qk_scale = ks * static_cast<U>(scale);
      kp_base = k_i8 + int64_t(pb) * k_i8_block_stride +
          int64_t(kv_head_idx) * k_i8_head_stride +
          int64_t(pos) * k_i8_pos_stride + simd_lid * qk_per_thread;
      vp_base = v_i8 + int64_t(pb) * v_i8_block_stride +
          int64_t(kv_head_idx) * v_i8_head_stride +
          int64_t(pos) * v_i8_pos_stride + simd_lid * v_per_thread;
    } else {
      kp_base += k_i8_pos_stride;
      vp_base += v_i8_pos_stride;
    }
    U kr[qk_per_thread];
    U vr[v_per_thread];
    const device char4* kp4 = reinterpret_cast<const device char4*>(kp_base);
    const device char4* vp4 = reinterpret_cast<const device char4*>(vp_base);
    for (int w = 0; w < qk_per_thread / 4; w++) {
      const char4 c = kp4[w];
      kr[w * 4 + 0] = static_cast<U>(c.x);
      kr[w * 4 + 1] = static_cast<U>(c.y);
      kr[w * 4 + 2] = static_cast<U>(c.z);
      kr[w * 4 + 3] = static_cast<U>(c.w);
    }
    for (int w = 0; w < v_per_thread / 4; w++) {
      const char4 c = vp4[w];
      vr[w * 4 + 0] = static_cast<U>(c.x);
      vr[w * 4 + 1] = static_cast<U>(c.y);
      vr[w * 4 + 2] = static_cast<U>(c.z);
      vr[w * 4 + 3] = static_cast<U>(c.w);
    }
    #pragma clang loop unroll(full)
    for (int h = 0; h < HPT; h++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += static_cast<U>(q[h][j]) * kr[j];
      }
      score = simd_sum(score) * qk_scale;
      U new_max = max(max_score[h], score);
      U factor = fast::exp(max_score[h] - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score[h] = new_max;
      sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
      const U wgt = exp_score * vs;
      for (int j = 0; j < v_per_thread; j++) {
        o[h][j] = o[h][j] * factor + wgt * vr[j];
      }
    }
  }

  for (int i = max(s0, i8_end); i < s1; i++) {
    const int lb = i / BLOCK;
    const int pos = i - lb * BLOCK;
    const int pb = table[lb];
    const device T* kp = k_tail + int64_t(pb) * k_tail_block_stride +
        int64_t(kv_head_idx) * k_tail_head_stride +
        int64_t(pos) * k_tail_pos_stride + simd_lid * qk_per_thread;
    const device T* vp = v_tail + int64_t(pb) * v_tail_block_stride +
        int64_t(kv_head_idx) * v_tail_head_stride +
        int64_t(pos) * v_tail_pos_stride + simd_lid * v_per_thread;
    U kr[qk_per_thread];
    U vr[v_per_thread];
    for (int j = 0; j < qk_per_thread; j++) {
      kr[j] = static_cast<U>(kp[j]);
    }
    for (int j = 0; j < v_per_thread; j++) {
      vr[j] = static_cast<U>(vp[j]);
    }
    #pragma clang loop unroll(full)
    for (int h = 0; h < HPT; h++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += static_cast<U>(q[h][j]) * kr[j];
      }
      score = simd_sum(score) * static_cast<U>(scale);
      U new_max = max(max_score[h], score);
      U factor = fast::exp(max_score[h] - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score[h] = new_max;
      sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
      for (int j = 0; j < v_per_thread; j++) {
        o[h][j] = o[h][j] * factor + exp_score * vr[j];
      }
    }
  }

  const int splits = BLOCKS * HPT;
  const int split = block_idx * HPT + cchunk;
  #pragma clang loop unroll(full)
  for (int h = 0; h < HPT; h++) {
    const int q_head_idx = base_head + h0 + h;
    device T* op = out + int64_t(q_head_idx) * splits * V +
        int64_t(split) * V + simd_lid * v_per_thread;
    device float* sp = sums + int64_t(q_head_idx) * splits + split;
    device float* mp = maxs + int64_t(q_head_idx) * splits + split;
    if (simd_lid == 0) {
      sp[0] = sum_exp_score[h];
      mp[0] = max_score[h];
    }
    for (int j = 0; j < v_per_thread; j++) {
      op[j] = static_cast<T>(o[h][j]);
    }
  }

// @@kernel: sparse_gqa_i8
  // Fused KV-dequant sparse (QSA picked-key) decode with split-KV and
  // GQA-shared loads. Same threadgroup and partial layout as `gqa_i8`; each
  // sub-chunk covers a slice of the picks, loads and dequantizes only those
  // rows, and skips invalid picks.
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tiddg = thread_position_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr int GQA = G;
  constexpr int HPT = H;
  constexpr int NT = GQA / HPT;

  typedef float U;

  const int N = meta[0];
  const int NQ = meta[1];
  const int P = tok_shape[2];
  const float scale = as_type<float>(uint(SCALE_BITS));
  const int g = tiddg.y;
  const int kv_head_idx = tid.x;
  const int block_idx = tid.z;
  const int base_head = kv_head_idx * GQA;
  const int cchunk = g / NT;
  const int h0 = (g % NT) * HPT;

  const int64_t k_i8_block_stride = k_i8_strides[0];
  const int64_t k_i8_head_stride = k_i8_strides[2];
  const int64_t k_i8_pos_stride = k_i8_strides[3];
  const int64_t v_i8_block_stride = v_i8_strides[0];
  const int64_t v_i8_head_stride = v_i8_strides[2];
  const int64_t v_i8_pos_stride = v_i8_strides[3];
  const int64_t k_tail_block_stride = k_tail_strides[0];
  const int64_t k_tail_head_stride = k_tail_strides[2];
  const int64_t k_tail_pos_stride = k_tail_strides[3];
  const int64_t v_tail_block_stride = v_tail_strides[0];
  const int64_t v_tail_head_stride = v_tail_strides[2];
  const int64_t v_tail_pos_stride = v_tail_strides[3];

  const int chunk = (P + BLOCKS - 1) / BLOCKS;
  const int pstart = block_idx * chunk;
  const int pend = min(P, pstart + chunk);
  const int sub = (chunk + HPT - 1) / HPT;
  const int p0 = pstart + cchunk * sub;
  const int p1 = min(pend, p0 + sub);

  thread T q[HPT][qk_per_thread];
  thread U o[HPT][v_per_thread];
  thread U max_score[HPT];
  thread U sum_exp_score[HPT];
  #pragma clang loop unroll(full)
  for (int h = 0; h < HPT; h++) {
    const device T* qp =
        queries + int64_t(base_head + h0 + h) * D + simd_lid * qk_per_thread;
    for (int j = 0; j < qk_per_thread; j++) {
      q[h][j] = qp[j];
    }
    max_score[h] = Limits<U>::finite_min;
    sum_exp_score[h] = 0;
    for (int j = 0; j < v_per_thread; j++) {
      o[h][j] = 0;
    }
  }

  for (int p = p0; p < p1; p++) {
    if (!valid[p * valid_strides[2]]) {
      continue;
    }
    const int t = clamp(int(tok[p * tok_strides[2]]), 0, N - 1);
    const int lb = t / BLOCK;
    const int pos = t - lb * BLOCK;
    const int pb = table[lb];
    U kr[qk_per_thread];
    U vr[v_per_thread];
    U qk_scale = static_cast<U>(scale);
    U vs = 1.0f;
    if (lb < NQ) {
      const U ks = static_cast<U>(
          k_scales[int64_t(pb) * k_scales_strides[0] +
                   int64_t(kv_head_idx) * k_scales_strides[2]]);
      vs = static_cast<U>(
          v_scales[int64_t(pb) * v_scales_strides[0] +
                   int64_t(kv_head_idx) * v_scales_strides[2]]);
      qk_scale = ks * static_cast<U>(scale);
      const device S* kp = k_i8 + int64_t(pb) * k_i8_block_stride +
          int64_t(kv_head_idx) * k_i8_head_stride +
          int64_t(pos) * k_i8_pos_stride + simd_lid * qk_per_thread;
      const device S* vp = v_i8 + int64_t(pb) * v_i8_block_stride +
          int64_t(kv_head_idx) * v_i8_head_stride +
          int64_t(pos) * v_i8_pos_stride + simd_lid * v_per_thread;
      const device char4* kp4 = reinterpret_cast<const device char4*>(kp);
      const device char4* vp4 = reinterpret_cast<const device char4*>(vp);
      for (int w = 0; w < qk_per_thread / 4; w++) {
        const char4 c = kp4[w];
        kr[w * 4 + 0] = static_cast<U>(c.x);
        kr[w * 4 + 1] = static_cast<U>(c.y);
        kr[w * 4 + 2] = static_cast<U>(c.z);
        kr[w * 4 + 3] = static_cast<U>(c.w);
      }
      for (int w = 0; w < v_per_thread / 4; w++) {
        const char4 c = vp4[w];
        vr[w * 4 + 0] = static_cast<U>(c.x);
        vr[w * 4 + 1] = static_cast<U>(c.y);
        vr[w * 4 + 2] = static_cast<U>(c.z);
        vr[w * 4 + 3] = static_cast<U>(c.w);
      }
    } else {
      const device T* kp = k_tail + int64_t(pb) * k_tail_block_stride +
          int64_t(kv_head_idx) * k_tail_head_stride +
          int64_t(pos) * k_tail_pos_stride + simd_lid * qk_per_thread;
      const device T* vp = v_tail + int64_t(pb) * v_tail_block_stride +
          int64_t(kv_head_idx) * v_tail_head_stride +
          int64_t(pos) * v_tail_pos_stride + simd_lid * v_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        kr[j] = static_cast<U>(kp[j]);
      }
      for (int j = 0; j < v_per_thread; j++) {
        vr[j] = static_cast<U>(vp[j]);
      }
    }
    #pragma clang loop unroll(full)
    for (int h = 0; h < HPT; h++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += static_cast<U>(q[h][j]) * kr[j];
      }
      score = simd_sum(score) * qk_scale;
      U new_max = max(max_score[h], score);
      U factor = fast::exp(max_score[h] - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score[h] = new_max;
      sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
      const U wgt = exp_score * vs;
      for (int j = 0; j < v_per_thread; j++) {
        o[h][j] = o[h][j] * factor + wgt * vr[j];
      }
    }
  }

  const int splits = BLOCKS * HPT;
  const int split = block_idx * HPT + cchunk;
  #pragma clang loop unroll(full)
  for (int h = 0; h < HPT; h++) {
    const int q_head_idx = base_head + h0 + h;
    device T* op = out + int64_t(q_head_idx) * splits * V +
        int64_t(split) * V + simd_lid * v_per_thread;
    device float* sp = sums + int64_t(q_head_idx) * splits + split;
    device float* mp = maxs + int64_t(q_head_idx) * splits + split;
    if (simd_lid == 0) {
      sp[0] = sum_exp_score[h];
      mp[0] = max_score[h];
    }
    for (int j = 0; j < v_per_thread; j++) {
      op[j] = static_cast<T>(o[h][j]);
    }
  }
