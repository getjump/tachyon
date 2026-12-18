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
// The int8 kernels (`single_i8`, `two_pass_1_i8`, `gather_i8`) dequantize
// int8 rows with their per-block per-head scales inside the loop. They use
// the same lane layout and online softmax but are not bit-identical to MLX
// SDPA over the dequantized rows.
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

// @@kernel: single_i8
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
  const int NQ = meta[1];
  const float scale = as_type<float>(uint(SCALE_BITS));
  const int gqa_factor = queries_shape[1] / k_i8_shape[2];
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
    if (lb < NQ) {
      const U ks = static_cast<U>(
          k_scales[int64_t(pb) * k_scales_strides[0] +
                   int64_t(kv_head_idx) * k_scales_strides[2]]);
      const device S* kp = k_i8 + int64_t(pb) * k_i8_block_stride +
          int64_t(kv_head_idx) * k_i8_head_stride +
          int64_t(pos) * k_i8_pos_stride + simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k[j] = static_cast<U>(kp[j]) * ks;
      }
    } else {
      const device T* kp = k_tail + int64_t(pb) * k_tail_block_stride +
          int64_t(kv_head_idx) * k_tail_head_stride +
          int64_t(pos) * k_tail_pos_stride + simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k[j] = static_cast<U>(kp[j]);
      }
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

    if (lb < NQ) {
      const U vs = static_cast<U>(
          v_scales[int64_t(pb) * v_scales_strides[0] +
                   int64_t(kv_head_idx) * v_scales_strides[2]]);
      const device S* vp = v_i8 + int64_t(pb) * v_i8_block_stride +
          int64_t(kv_head_idx) * v_i8_head_stride +
          int64_t(pos) * v_i8_pos_stride + simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * (static_cast<U>(vp[j]) * vs);
      }
    } else {
      const device T* vp = v_tail + int64_t(pb) * v_tail_block_stride +
          int64_t(kv_head_idx) * v_tail_head_stride +
          int64_t(pos) * v_tail_pos_stride + simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * static_cast<U>(vp[j]);
      }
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

// @@kernel: two_pass_1_i8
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
  const int NQ = meta[1];
  const float scale = as_type<float>(uint(SCALE_BITS));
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
    U k_reg[TK][qk_per_thread];
    U v_reg[TK][v_per_thread];
    for (int t = 0; t < TK; t++) {
      const int ii = i + t * BLOCKS;
      const int lb = ii / BLOCK;
      const int pos = ii - lb * BLOCK;
      const int pb = table[lb];
      if (lb < NQ) {
        const U ks = static_cast<U>(
            k_scales[int64_t(pb) * k_scales_strides[0] +
                     int64_t(kv_batch_head_idx) * k_scales_strides[2]]);
        const device S* kp = k_i8 + int64_t(pb) * k_i8_block_stride +
            int64_t(kv_batch_head_idx) * k_i8_head_stride +
            int64_t(pos) * k_i8_pos_stride + simd_lid * qk_per_thread;
        for (int j = 0; j < qk_per_thread; j++) {
          k_reg[t][j] = static_cast<U>(kp[j]) * ks;
        }
      } else {
        const device T* kp = k_tail + int64_t(pb) * k_tail_block_stride +
            int64_t(kv_batch_head_idx) * k_tail_head_stride +
            int64_t(pos) * k_tail_pos_stride + simd_lid * qk_per_thread;
        for (int j = 0; j < qk_per_thread; j++) {
          k_reg[t][j] = static_cast<U>(kp[j]);
        }
      }
    }
    for (int t = 0; t < TK; t++) {
      const int ii = i + t * BLOCKS;
      const int lb = ii / BLOCK;
      const int pos = ii - lb * BLOCK;
      const int pb = table[lb];
      if (lb < NQ) {
        const U vs = static_cast<U>(
            v_scales[int64_t(pb) * v_scales_strides[0] +
                     int64_t(kv_batch_head_idx) * v_scales_strides[2]]);
        const device S* vp = v_i8 + int64_t(pb) * v_i8_block_stride +
            int64_t(kv_batch_head_idx) * v_i8_head_stride +
            int64_t(pos) * v_i8_pos_stride + simd_lid * v_per_thread;
        for (int j = 0; j < v_per_thread; j++) {
          v_reg[t][j] = static_cast<U>(vp[j]) * vs;
        }
      } else {
        const device T* vp = v_tail + int64_t(pb) * v_tail_block_stride +
            int64_t(kv_batch_head_idx) * v_tail_head_stride +
            int64_t(pos) * v_tail_pos_stride + simd_lid * v_per_thread;
        for (int j = 0; j < v_per_thread; j++) {
          v_reg[t][j] = static_cast<U>(vp[j]);
        }
      }
    }
    for (int t = 0; t < TK; t++) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv[j] * k_reg[t][j];
      }
      score = simd_sum(score);

      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * v_reg[t][j];
      }
    }
  }

  for (; i < N; i += BLOCKS) {
    const int lb = i / BLOCK;
    const int pos = i - lb * BLOCK;
    const int pb = table[lb];
    U kq[qk_per_thread];
    if (lb < NQ) {
      const U ks = static_cast<U>(
          k_scales[int64_t(pb) * k_scales_strides[0] +
                   int64_t(kv_batch_head_idx) * k_scales_strides[2]]);
      const device S* kp = k_i8 + int64_t(pb) * k_i8_block_stride +
          int64_t(kv_batch_head_idx) * k_i8_head_stride +
          int64_t(pos) * k_i8_pos_stride + simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        kq[j] = static_cast<U>(kp[j]) * ks;
      }
    } else {
      const device T* kp = k_tail + int64_t(pb) * k_tail_block_stride +
          int64_t(kv_batch_head_idx) * k_tail_head_stride +
          int64_t(pos) * k_tail_pos_stride + simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        kq[j] = static_cast<U>(kp[j]);
      }
    }
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) {
      score += qv[j] * kq[j];
    }
    score = simd_sum(score);

    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    if (lb < NQ) {
      const U vs = static_cast<U>(
          v_scales[int64_t(pb) * v_scales_strides[0] +
                   int64_t(kv_batch_head_idx) * v_scales_strides[2]]);
      const device S* vp = v_i8 + int64_t(pb) * v_i8_block_stride +
          int64_t(kv_batch_head_idx) * v_i8_head_stride +
          int64_t(pos) * v_i8_pos_stride + simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * (static_cast<U>(vp[j]) * vs);
      }
    } else {
      const device T* vp = v_tail + int64_t(pb) * v_tail_block_stride +
          int64_t(kv_batch_head_idx) * v_tail_head_stride +
          int64_t(pos) * v_tail_pos_stride + simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * static_cast<U>(vp[j]);
      }
    }
  }

  if (simd_lid == 0) {
    sp[0] = sum_exp_score;
    mp[0] = max_score;
  }
  for (int j = 0; j < v_per_thread; j++) {
    op[j] = static_cast<T>(o[j]);
  }
