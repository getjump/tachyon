// Multi-row verification kernels: R rows (TQ_ROWS, 3..16) of one layer, each
// row with the bits of the one-position decode kernels in fused.metal.
//
// The contract is per-row accumulation order: a row's dot products keep the
// lane layout and reduction tree of the one-row kernel, so a weight tile read
// once serves every row without changing any row's bits (`tq_fast` and
// `qdot` accumulate per output row, independent of how many input vectors
// share the load). Rows are split into chunks of TQ_KC input vectors where
// registers or threadgroup memory would not hold them all; chunks run as
// grid dimensions of the same dispatch.
//
// Ideas of splash (Apache-2.0, github.com/incoai/splash at 26e237fd): rows
// grouped by expert so one weight tile serves every row routed to it.

struct TqVQmv {
  int in_size;
  int out_size;
  int rows;
};

// `tq_qmv_rows<K>` of fused.metal for the first `nrows` of K input vectors
// (the rest read row `nrows - 1` and store nothing).
template <int K>
METAL_FUNC void tq_vqmv_chunk(
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    device bfloat16_t* y,
    constant TqVQmv& p,
    int nrows,
    uint tile,
    uint simd_gid,
    uint simd_lid) {
  constexpr int bits = 4;
  constexpr int group_size = 64;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * 2;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  constexpr int RPS = 4;
  const int in_vec_size = p.in_size;
  const int out_vec_size = p.out_size;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tile * (2 * RPS) + simd_gid * RPS;
  if (out_row >= out_vec_size) {
    return;
  }
  const int last_row = min(RPS - 1, out_vec_size - 1 - out_row);

  thread float x_thread[K][values_per_thread];
  thread float result[K][RPS];
  for (int r = 0; r < K; r++) {
    for (int row = 0; row < RPS; row++) {
      result[r][row] = 0;
    }
  }
  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_vec_size_w +
      simd_lid * 2 * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;

  for (int k = 0; k < in_vec_size; k += block_size) {
    float sum[K];
    for (int r = 0; r < K; r++) {
      sum[r] = load_vector<bfloat16_t, float, values_per_thread, bits>(
          x + min(r, nrows - 1) * in_vec_size, x_thread[r]);
    }
    for (int row = 0; row < RPS; row++) {
      const int src = min(row, last_row);
      const device uint8_t* wl = ws + src * in_vec_size_w;
      float s = scales[src * in_vec_size_g];
      float b = biases[src * in_vec_size_g];
      for (int r = 0; r < K; r++) {
        result[r][row] +=
            qdot<float, values_per_thread, bits>(wl, x_thread[r], s, b, sum[r]);
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < RPS; row++) {
    for (int r = 0; r < K; r++) {
      float v = simd_sum(result[r][row]);
      if (simd_lid == 0 && row <= last_row && r < nrows) {
        y[r * out_vec_size + out_row + row] = static_cast<bfloat16_t>(v);
      }
    }
  }
}

[[kernel]] void tachyon_v_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* x [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]],
    constant TqVQmv& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int c0 = int(tid.x) * TQ_KC;
  tq_vqmv_chunk<TQ_KC>(
      w,
      scales,
      biases,
      x + size_t(c0) * p.in_size,
      y + size_t(c0) * p.out_size,
      p,
      min(TQ_KC, p.rows - c0),
      tid.y,
      simd_gid,
      simd_lid);
}

// `tq_rows4<K>` with the input vectors beyond `nrows` reading row `nrows - 1`.
template <int K>
METAL_FUNC void tq_vrows4(
    const device uint8_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    int in_vec_size,
    int local,
    int nrows,
    uint simd_lid,
    thread float* result) {
  constexpr int bits = 4;
  constexpr int group_size = 64;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * 2;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  thread float x_thread[K][values_per_thread];
  const device uint8_t* ws = w + local * in_vec_size_w + simd_lid * 2 * bytes_per_pack;
  scales += local * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += local * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  for (int k = 0; k < in_vec_size; k += block_size) {
    float sum[K];
    for (int r = 0; r < K; r++) {
      sum[r] = load_vector<bfloat16_t, float, values_per_thread, bits>(
          x + min(r, nrows - 1) * in_vec_size, x_thread[r]);
    }
    for (int row = 0; row < 4; row++) {
      const device uint8_t* wl = ws + row * in_vec_size_w;
      float s = scales[row * in_vec_size_g];
      float b = biases[row * in_vec_size_g];
      for (int r = 0; r < K; r++) {
        result[r * 4 + row] +=
            qdot<float, values_per_thread, bits>(wl, x_thread[r], s, b, sum[r]);
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }
}

struct TqVGdn {
  int hidden;
  int conv_dim;
  int value_dim;
  int heads;
  int rows;
};

[[kernel]] void tachyon_v_gdn_proj(
    const device uint32_t* w_qkv [[buffer(0)]],
    const device bfloat16_t* s_qkv [[buffer(1)]],
    const device bfloat16_t* b_qkv [[buffer(2)]],
    const device uint32_t* w_z [[buffer(3)]],
    const device bfloat16_t* s_z [[buffer(4)]],
    const device bfloat16_t* b_z [[buffer(5)]],
    const device uint32_t* w_b [[buffer(6)]],
    const device bfloat16_t* s_b [[buffer(7)]],
    const device bfloat16_t* b_b [[buffer(8)]],
    const device uint32_t* w_a [[buffer(9)]],
    const device bfloat16_t* s_a [[buffer(10)]],
    const device bfloat16_t* b_a [[buffer(11)]],
    const device bfloat16_t* x [[buffer(12)]],
    device bfloat16_t* qkv [[buffer(13)]],
    device bfloat16_t* z [[buffer(14)]],
    device bfloat16_t* b_raw [[buffer(15)]],
    device bfloat16_t* a_raw [[buffer(16)]],
    constant TqVGdn& p [[buffer(17)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int z_at = p.conv_dim;
  const int b_at = z_at + p.value_dim;
  const int a_at = b_at + p.heads;
  const int out_row = tid.y * 8 + simd_gid * 4;
  if (out_row >= a_at + p.heads) {
    return;
  }
  const int c0 = int(tid.x) * TQ_KC;
  const int nrows = min(TQ_KC, p.rows - c0);

  const device uint8_t* w = (const device uint8_t*)w_qkv;
  const device bfloat16_t* s = s_qkv;
  const device bfloat16_t* b = b_qkv;
  device bfloat16_t* out = qkv;
  int local = out_row;
  int stride = p.conv_dim;
  if (out_row >= a_at) {
    w = (const device uint8_t*)w_a;
    s = s_a;
    b = b_a;
    out = a_raw;
    local = out_row - a_at;
    stride = p.heads;
  } else if (out_row >= b_at) {
    w = (const device uint8_t*)w_b;
    s = s_b;
    b = b_b;
    out = b_raw;
    local = out_row - b_at;
    stride = p.heads;
  } else if (out_row >= z_at) {
    w = (const device uint8_t*)w_z;
    s = s_z;
    b = b_z;
    out = z;
    local = out_row - z_at;
    stride = p.value_dim;
  }

  thread float result[TQ_KC * 4] = {0};
  tq_vrows4<TQ_KC>(
      w, s, b, x + size_t(c0) * p.hidden, p.hidden, local, nrows, simd_lid, result);
  for (int i = 0; i < TQ_KC * 4; i++) {
    result[i] = simd_sum(result[i]);
  }
  if (simd_lid < 4) {
    for (int r = 0; r < TQ_KC; r++) {
      if (r < nrows) {
        out[size_t(c0 + r) * stride + local + int(simd_lid)] =
            static_cast<bfloat16_t>(result[r * 4 + simd_lid]);
      }
    }
  }
}

struct TqVMix {
  int hidden;
  int streams;
  int lowrank;
  int rows;
  float eps;
  int positions;
};

// `tachyon_mix_down2` for the position pair `2 * tid.x` of `positions`.
[[kernel]] void tachyon_v_mix_down(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* x [[buffer(3)]],
    device bfloat16_t* low [[buffer(4)]],
    device bfloat16_t* inject [[buffer(5)]],
    constant TqVMix& p [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float parts[2 * TQ_PAIR_BLOCKS * SIMD_SIZE * TQ_DOWN_ROWS];

  constexpr int values_per_thread = 16;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int R = TQ_DOWN_ROWS;
  constexpr int half_parts = TQ_PAIR_BLOCKS * SIMD_SIZE * TQ_DOWN_ROWS;
  const int in_vec_size = p.hidden * p.streams;
  const int row_w = in_vec_size / 2;
  const int row_g = in_vec_size / 64;
  const int blocks = in_vec_size / block_size;
  const int out_row = tid.y * R;
  const int last_row = min(R - 1, p.rows - 1 - out_row);
  const int pos0 = int(tid.x) * 2;
  const int npos = min(2, p.positions - pos0);
  const int pos1 = pos0 + (npos > 1 ? 1 : 0);

  const int k = int(simd_gid) * block_size;
  thread float xa[values_per_thread];
  thread float xb[values_per_thread];
  float sa = load_vector<bfloat16_t, float, values_per_thread, 4>(
      x + size_t(pos0) * in_vec_size + k + simd_lid * values_per_thread, xa);
  float sb = load_vector<bfloat16_t, float, values_per_thread, 4>(
      x + size_t(pos1) * in_vec_size + k + simd_lid * values_per_thread, xb);
  for (int row = 0; row < R; row++) {
    const int src = out_row + min(row, last_row);
    const device uint8_t* wl =
        (const device uint8_t*)w + src * row_w + k / 2 + simd_lid * 8;
    const int group = src * row_g + k / 64 + simd_lid / 4;
    float s = scales[group];
    float b = biases[group];
    parts[(simd_gid * SIMD_SIZE + simd_lid) * R + row] =
        qdot<float, values_per_thread, 4>(wl, xa, s, b, sa);
    parts[half_parts + (simd_gid * SIMD_SIZE + simd_lid) * R + row] =
        qdot<float, values_per_thread, 4>(wl, xb, s, b, sb);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(simd_gid) > last_row) {
    return;
  }
  for (int j = 0; j < npos; j++) {
    const int pos = pos0 + j;
    float acc = 0;
    for (int block = 0; block < blocks; block++) {
      acc += parts[j * half_parts + (block * SIMD_SIZE + simd_lid) * R + simd_gid];
    }
    acc = simd_sum(acc);
    if (simd_lid == 0) {
      const bfloat16_t streams = static_cast<bfloat16_t>(float(p.streams));
      bfloat16_t v = static_cast<bfloat16_t>(acc);
      bfloat16_t d = v / streams;
      bfloat16_t g = Sigmoid()(d);
      const int at = out_row + int(simd_gid);
      if (at < p.lowrank) {
        low[pos * p.lowrank + at] = d * g;
      } else {
        inject[pos * (p.rows - p.lowrank) + at - p.lowrank] = g * bfloat16_t(2.0f);
      }
    }
  }
}

// `tachyon_mix_up2` for the positions `4 * tid.x ..` of `positions`.
[[kernel]] void tachyon_v_mix_up(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* low [[buffer(3)]],
    const device bfloat16_t* normed [[buffer(4)]],
    device bfloat16_t* mixed [[buffer(5)]],
    constant TqVMix& p [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int values_per_thread = 8;
  constexpr int R = 4 * TQ_UP_COLS;
  const int col0 = (tid.y * 2 + simd_gid) * TQ_UP_COLS;
  if (col0 >= p.hidden) {
    return;
  }
  const int row_w = p.lowrank / 2;
  const int row_g = p.lowrank / 64;

  for (int j = 0; j < 4; j++) {
    const int pos = int(tid.x) * 4 + j;
    if (pos >= p.positions) {
      break;
    }
    const device bfloat16_t* lowp = low + pos * p.lowrank;
    const device bfloat16_t* normp = normed + pos * p.streams * p.hidden;
    thread float x_thread[values_per_thread];
    float sum = load_vector<bfloat16_t, float, values_per_thread, 4>(
        lowp + simd_lid * values_per_thread, x_thread);
    thread float result[R];
    for (int r = 0; r < R; r++) {
      const int src = (r % 4) * p.hidden + min(col0 + r / 4, p.hidden - 1);
      const device uint8_t* wl =
          (const device uint8_t*)w + src * row_w + simd_lid * 4;
      const int group = src * row_g + simd_lid / 8;
      float s = scales[group];
      float b = biases[group];
      float acc = 0;
      acc += qdot<float, values_per_thread, 4>(wl, x_thread, s, b, sum);
      result[r] = simd_sum(acc);
    }

    const int lane = min(int(simd_lid), R - 1);
    const int col = min(col0 + lane / 4, p.hidden - 1);
    bfloat16_t u = static_cast<bfloat16_t>(result[lane]);
    bfloat16_t g = Sigmoid()(u);
    bfloat16_t prod = g * normp[(lane % 4) * p.hidden + col];
    bfloat16_t part = prod + bfloat16_t(0.0f);
    const float mine = part;
    const float next1 = simd_shuffle_down(mine, ushort(1));
    const float next2 = simd_shuffle_down(mine, ushort(2));
    const float next3 = simd_shuffle_down(mine, ushort(3));
    if (int(simd_lid) < R && simd_lid % 4 == 0 && col0 + int(simd_lid) / 4 < p.hidden) {
      bfloat16_t total = part;
      total = static_cast<bfloat16_t>(next1) + total;
      total = static_cast<bfloat16_t>(next2) + total;
      total = static_cast<bfloat16_t>(next3) + total;
      mixed[pos * p.hidden + col] = total * bfloat16_t(0.25f);
    }
  }
}

struct TqVMoe {
  int hidden;
  int inner;
  int experts;
  int top_k;
  int tokens;
  int cap;
};

// `tachyon_moe_route2` for the rows `TQ_KC * tid.y ..`: the f32 router logits
// `[tokens, experts]`.
[[kernel]] void tachyon_v_moe_route(
    const device bfloat16_t* gate [[buffer(0)]],
    const device bfloat16_t* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant TqVMoe& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int TM = TQ_ROUTE_ROWS;
  constexpr int TN = 4;
  constexpr int blockN = SIMD_SIZE * TN;
  constexpr int K = TQ_KC;
  const int c0 = int(tid.y) * K;
  const int nrows = min(K, p.tokens - c0);
  thread float result[K][TM];
  for (int r = 0; r < K; r++) {
    for (int tm = 0; tm < TM; tm++) {
      result[r][tm] = 0;
    }
  }
  thread float inter[TN];
  thread float coeff[K][TN];
  const int out_row = int(tid.x) * TM;
  const device bfloat16_t* mat = gate + out_row * p.hidden;
  int bn = int(simd_lid) * TN;
  const int n_iter = p.hidden / blockN;
  for (int i = 0; i < n_iter; ++i) {
    for (int r = 0; r < K; r++) {
      const device bfloat16_t* xr = x + size_t(c0 + min(r, nrows - 1)) * p.hidden;
      for (int tn = 0; tn < TN; tn++) {
        coeff[r][tn] = static_cast<float>(xr[bn + tn]);
      }
    }
    int mat_offset = 0;
    for (int tm = 0; tm < TM; tm++) {
      for (int tn = 0; tn < TN; tn++) {
        inter[tn] = static_cast<float>(mat[mat_offset + bn + tn]);
      }
      for (int r = 0; r < K; r++) {
        for (int tn = 0; tn < TN; tn++) {
          result[r][tm] += inter[tn] * coeff[r][tn];
        }
      }
      mat_offset += p.hidden;
    }
    bn += blockN;
  }
  for (int r = 0; r < K; r++) {
    for (int tm = 0; tm < TM; tm++) {
      for (ushort sn = (SIMD_SIZE / 2); sn >= 1; sn >>= 1) {
        result[r][tm] += simd_shuffle_down(result[r][tm], sn);
      }
    }
  }
  if (simd_lid == 0) {
    for (int r = 0; r < K; r++) {
      if (r < nrows) {
        for (int tm = 0; tm < TM; tm++) {
          logits[size_t(c0 + r) * p.experts + out_row + tm] = result[r][tm];
        }
      }
    }
  }
}

// The picks of every token grouped by expert. Members are rows of the
// activation table `[tokens * (top_k + 1), inner]`: `token * (top_k + 1) +
// slot`, slot `top_k` being the shared expert. `offsets[e]..offsets[e + 1]`
// are the members of expert `e < experts`; the shared expert (`e == experts`)
// has every token.
[[kernel]] void tachyon_v_moe_group(
    const device uint32_t* idx [[buffer(0)]],
    device uint32_t* offsets [[buffer(1)]],
    device uint32_t* members [[buffer(2)]],
    device uint32_t* active [[buffer(3)]],
    constant TqVMoe& p [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint count[TQ_EXPERTS];
  threadgroup uint start[TQ_EXPERTS + 2];
  threadgroup uint sums_c[32];
  threadgroup uint sums_f[32];
  const uint rows = uint(p.tokens * p.top_k);
  for (uint e = lid; e < uint(TQ_EXPERTS); e += threads) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = lid; r < rows; r += threads) {
    atomic_fetch_add_explicit(&count[idx[r]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    // Exclusive scans of the counts (member offsets) and of the non-empty
    // flags (the active list), one expert per thread.
    const uint c = lid < uint(TQ_EXPERTS) ? atomic_load_explicit(&count[lid], memory_order_relaxed) : 0u;
    const uint fl = c != 0 ? 1u : 0u;
    const uint pc = simd_prefix_exclusive_sum(c);
    const uint pf = simd_prefix_exclusive_sum(fl);
    if (simd_lid == 31) {
      sums_c[simd_gid] = pc + c;
      sums_f[simd_gid] = pf + fl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_c = 0;
    uint base_f = 0;
    for (uint g = 0; g < simd_gid; g++) {
      base_c += sums_c[g];
      base_f += sums_f[g];
    }
    if (lid < uint(TQ_EXPERTS)) {
      start[lid] = base_c + pc;
      if (fl != 0) {
        active[1 + base_f + pf] = lid;
      }
      atomic_store_explicit(&count[lid], 0u, memory_order_relaxed);
      if (lid == uint(TQ_EXPERTS - 1)) {
        const uint total = base_c + pc + c;
        start[TQ_EXPERTS] = total;
        start[TQ_EXPERTS + 1] = total + uint(p.tokens);
        active[0] = base_f + pf + fl;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e <= uint(TQ_EXPERTS + 1); e += threads) {
    offsets[e] = start[e];
  }
  const uint slots = uint(p.top_k + 1);
  for (uint r = lid; r < rows; r += threads) {
    const uint e = idx[r];
    const uint at = atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
    members[start[e] + at] = (r / uint(p.top_k)) * slots + r % uint(p.top_k);
  }
  for (uint t = lid; t < uint(p.tokens); t += threads) {
    members[start[TQ_EXPERTS] + t] = t * slots + uint(p.top_k);
  }
}

template <typename T, int KM>
struct TqPtrs {
  const device T* p[KM];
};

// `tq_fast` for KM input vectors at once: each (vector, row) accumulates as
// in `tq_fast`; the weights are read once per block.
template <typename T, int R, int KM>
METAL_FUNC void tq_fast_many(
    thread TqRows<T, R>& rows,
    thread TqPtrs<T, KM>& xs,
    int in_vec_size,
    uint simd_lid,
    thread float* result) {
  constexpr int bits = 4;
  constexpr int group_size = 64;
  constexpr int packs_per_thread = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  thread float x_thread[KM][values_per_thread];
  float sum[KM];

  for (int row = 0; row < R; row++) {
    rows.w[row] += simd_lid * packs_per_thread * bytes_per_pack;
    rows.s[row] += simd_lid / scale_step_per_thread;
    rows.b[row] += simd_lid / scale_step_per_thread;
  }
  for (int m = 0; m < KM; m++) {
    xs.p[m] += simd_lid * values_per_thread;
  }

  for (int k = 0; k < in_vec_size; k += block_size) {
    for (int m = 0; m < KM; m++) {
      sum[m] = load_vector<T, float, values_per_thread, bits>(xs.p[m], x_thread[m]);
    }
    for (int row = 0; row < R; row++) {
      float s = rows.s[row][0];
      float b = rows.b[row][0];
      for (int m = 0; m < KM; m++) {
        result[m * R + row] +=
            qdot<float, values_per_thread, bits>(rows.w[row], x_thread[m], s, b, sum[m]);
      }
      rows.w[row] += block_size * bytes_per_pack / pack_factor;
      rows.s[row] += block_size / group_size;
      rows.b[row] += block_size / group_size;
    }
    for (int m = 0; m < KM; m++) {
      xs.p[m] += block_size;
    }
  }
}

MLX_MTL_CONST int TQ_MEMBERS = TQ_MEMB;

// Expert `tid.y` of `experts` (the shared expert is `experts`, the shared
// gate is `experts + 1`): gate and up projections of every member, two gate
// and two up rows per simdgroup as `tachyon_moe_gate_up`.
[[kernel]] void tachyon_v_moe_gate_up(
    const device uint32_t* gate_w [[buffer(0)]],
    const device bfloat16_t* gate_s [[buffer(1)]],
    const device bfloat16_t* gate_b [[buffer(2)]],
    const device uint32_t* up_w [[buffer(3)]],
    const device bfloat16_t* up_s [[buffer(4)]],
    const device bfloat16_t* up_b [[buffer(5)]],
    const device uint32_t* sgate_w [[buffer(6)]],
    const device bfloat16_t* sgate_s [[buffer(7)]],
    const device bfloat16_t* sgate_b [[buffer(8)]],
    const device uint32_t* sup_w [[buffer(9)]],
    const device bfloat16_t* sup_s [[buffer(10)]],
    const device bfloat16_t* sup_b [[buffer(11)]],
    const device uint32_t* mix_w [[buffer(12)]],
    const device bfloat16_t* mix_s [[buffer(13)]],
    const device bfloat16_t* mix_b [[buffer(14)]],
    const device uint32_t* offsets [[buffer(15)]],
    const device uint32_t* members [[buffer(16)]],
    const device uint32_t* active [[buffer(17)]],
    const device bfloat16_t* x [[buffer(18)]],
    device bfloat16_t* act [[buffer(19)]],
    device bfloat16_t* share [[buffer(20)]],
    constant TqVMoe& p [[buffer(21)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int R = TQ_GATE_UP_ROWS;
  constexpr int KM = TQ_MEMBERS;
  const int row_w = p.hidden / 2;
  const int row_g = p.hidden / 64;
  const int pairs = p.inner / R;
  const int slots = p.top_k + 1;
  // Grid rows `0 .. cap` are the active experts in ascending order, `cap` the
  // shared expert and `cap + 1` the shared gate.
  uint expert;
  if (int(tid.y) >= p.cap) {
    expert = uint(p.experts) + (tid.y - uint(p.cap));
  } else if (tid.y >= active[0]) {
    return;
  } else {
    expert = active[1 + tid.y];
  }
  if (int(expert) == p.experts + 1) {
    if (tid.x != 0 || simd_gid != 0) {
      return;
    }
    for (int t0 = 0; t0 < p.tokens; t0 += KM) {
      const int cnt = min(KM, p.tokens - t0);
      TqRows<bfloat16_t, 1> one;
      one.w[0] = (const device uint8_t*)mix_w;
      one.s[0] = mix_s;
      one.b[0] = mix_b;
      TqPtrs<bfloat16_t, KM> xs;
      for (int j = 0; j < KM; j++) {
        xs.p[j] = x + size_t(t0 + min(j, cnt - 1)) * p.hidden;
      }
      thread float mixed[KM] = {0};
      tq_fast_many<bfloat16_t, 1, KM>(one, xs, p.hidden, simd_lid, mixed);
      for (int j = 0; j < KM; j++) {
        const float total = simd_sum(mixed[j]);
        if (simd_lid == 0 && j < cnt) {
          share[t0 + j] = Sigmoid()(static_cast<bfloat16_t>(total));
        }
      }
    }
    return;
  }
  const uint first = offsets[expert];
  const uint last = offsets[expert + 1];
  if (first == last) {
    return;
  }
  const int pair = int(tid.x) * 2 + int(simd_gid);
  if (pair >= pairs) {
    return;
  }
  const bool routed = int(expert) < p.experts;
  const size_t rows_before = size_t(expert) * size_t(p.inner);
  const device uint8_t* gw = routed
      ? (const device uint8_t*)gate_w + rows_before * row_w
      : (const device uint8_t*)sgate_w;
  const device bfloat16_t* gs = routed ? gate_s + rows_before * row_g : sgate_s;
  const device bfloat16_t* gb = routed ? gate_b + rows_before * row_g : sgate_b;
  const device uint8_t* uw = routed
      ? (const device uint8_t*)up_w + rows_before * row_w
      : (const device uint8_t*)sup_w;
  const device bfloat16_t* us = routed ? up_s + rows_before * row_g : sup_s;
  const device bfloat16_t* ub = routed ? up_b + rows_before * row_g : sup_b;
  for (uint m0 = first; m0 < last; m0 += KM) {
    const int cnt = int(min(uint(KM), last - m0));
    TqRows<bfloat16_t, 2 * R> rows;
    for (int r = 0; r < R; r++) {
      const int row = R * pair + r;
      rows.w[r] = gw + row * row_w;
      rows.s[r] = gs + row * row_g;
      rows.b[r] = gb + row * row_g;
      rows.w[R + r] = uw + row * row_w;
      rows.s[R + r] = us + row * row_g;
      rows.b[R + r] = ub + row * row_g;
    }
    TqPtrs<bfloat16_t, KM> xs;
    uint mem[KM];
    for (int j = 0; j < KM; j++) {
      mem[j] = members[m0 + uint(min(j, cnt - 1))];
      xs.p[j] = x + size_t(mem[j] / uint(slots)) * p.hidden;
    }
    thread float result[KM * 2 * R] = {0};
    tq_fast_many<bfloat16_t, 2 * R, KM>(rows, xs, p.hidden, simd_lid, result);
    for (int j = 0; j < KM; j++) {
      for (int r = 0; r < 2 * R; r++) {
        result[j * 2 * R + r] = simd_sum(result[j * 2 * R + r]);
      }
    }
    if (int(simd_lid) < R) {
      for (int j = 0; j < KM; j++) {
        if (j < cnt) {
          const bfloat16_t gv = static_cast<bfloat16_t>(result[j * 2 * R + simd_lid]);
          const bfloat16_t uv = static_cast<bfloat16_t>(result[j * 2 * R + R + simd_lid]);
          const bfloat16_t silu = gv * Sigmoid()(gv);
          act[size_t(mem[j]) * p.inner + R * pair + int(simd_lid)] = silu * uv;
        }
      }
    }
  }
}

// Down projection of every member of expert `tid.y`, `TQ_MOE_COLS` output
// columns per simdgroup as `tachyon_moe_down`: `[tokens * (top_k + 1), hidden]`.
[[kernel]] void tachyon_v_moe_down(
    const device uint32_t* down_w [[buffer(0)]],
    const device bfloat16_t* down_s [[buffer(1)]],
    const device bfloat16_t* down_b [[buffer(2)]],
    const device uint32_t* sdown_w [[buffer(3)]],
    const device bfloat16_t* sdown_s [[buffer(4)]],
    const device bfloat16_t* sdown_b [[buffer(5)]],
    const device uint32_t* offsets [[buffer(6)]],
    const device uint32_t* members [[buffer(7)]],
    const device uint32_t* active [[buffer(8)]],
    const device bfloat16_t* act [[buffer(9)]],
    device bfloat16_t* down [[buffer(10)]],
    constant TqVMoe& p [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int C = TQ_MOE_COLS;
  constexpr int KM = TQ_MEMBERS;
  uint expert;
  if (int(tid.y) >= p.cap) {
    expert = uint(p.experts);
  } else if (tid.y >= active[0]) {
    return;
  } else {
    expert = active[1 + tid.y];
  }
  const uint first = offsets[expert];
  const uint last = offsets[expert + 1];
  if (first == last) {
    return;
  }
  const int row_w = p.inner / 2;
  const int row_g = p.inner / 64;
  const int col0 = (int(tid.x) * 2 + int(simd_gid)) * C;
  if (col0 >= p.hidden) {
    return;
  }
  const bool routed = int(expert) < p.experts;
  const size_t rows_before = size_t(expert) * size_t(p.hidden);
  const device uint8_t* w = routed
      ? (const device uint8_t*)down_w + rows_before * row_w
      : (const device uint8_t*)sdown_w;
  const device bfloat16_t* s = routed ? down_s + rows_before * row_g : sdown_s;
  const device bfloat16_t* b = routed ? down_b + rows_before * row_g : sdown_b;
  for (uint m0 = first; m0 < last; m0 += KM) {
    const int cnt = int(min(uint(KM), last - m0));
    TqRows<bfloat16_t, C> rows;
    for (int c = 0; c < C; c++) {
      const int row = col0 + c;
      rows.w[c] = w + row * row_w;
      rows.s[c] = s + row * row_g;
      rows.b[c] = b + row * row_g;
    }
    TqPtrs<bfloat16_t, KM> xs;
    uint mem[KM];
    for (int j = 0; j < KM; j++) {
      mem[j] = members[m0 + uint(min(j, cnt - 1))];
      xs.p[j] = act + size_t(mem[j]) * p.inner;
    }
    thread float result[KM * C] = {0};
    tq_fast_many<bfloat16_t, C, KM>(rows, xs, p.inner, simd_lid, result);
    for (int j = 0; j < KM; j++) {
      for (int c = 0; c < C; c++) {
        result[j * C + c] = simd_sum(result[j * C + c]);
      }
    }
    if (int(simd_lid) < C) {
      for (int j = 0; j < KM; j++) {
        if (j < cnt) {
          down[size_t(mem[j]) * p.hidden + col0 + int(simd_lid)] =
              static_cast<bfloat16_t>(result[j * C + simd_lid]);
        }
      }
    }
  }
}

// The tail of `tachyon_moe_down` for every token: the routed rows in top-k
// order weighted by the f32 scores, rounded to bf16, plus the gated shared
// expert.
[[kernel]] void tachyon_v_moe_combine(
    const device bfloat16_t* down [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device bfloat16_t* share [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant TqVMoe& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x);
  const int t = int(gid.y);
  if (col >= p.hidden || t >= p.tokens) {
    return;
  }
  const int slots = p.top_k + 1;
  float total = 0;
  for (int k = 0; k < p.top_k; k++) {
    const size_t row = size_t(t * slots + k);
    const float prod = static_cast<float>(down[row * p.hidden + col]) * weight[t * p.top_k + k];
    const float term = prod + 0.0f;
    if (k == 0) {
      total = term;
    } else {
      total = term + total;
    }
  }
  const bfloat16_t routed_sum = static_cast<bfloat16_t>(total);
  const bfloat16_t shared =
      static_cast<bfloat16_t>(static_cast<float>(down[size_t(t * slots + p.top_k) * p.hidden + col]));
  const bfloat16_t gated = share[t] * shared;
  out[size_t(t) * p.hidden + col] = routed_sum + gated;
}
