struct TqMix {
  int hidden;
  int streams;
  int lowrank;
  int rows;
  float eps;
};

template <typename T, int R>
struct TqRows {
  const device uint8_t* w[R];
  const device T* s[R];
  const device T* b[R];
};

template <typename T, int R>
METAL_FUNC void tq_fast(
    thread TqRows<T, R>& rows,
    const device T* x,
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

  thread float x_thread[values_per_thread];

  for (int row = 0; row < R; row++) {
    rows.w[row] += simd_lid * packs_per_thread * bytes_per_pack;
    rows.s[row] += simd_lid / scale_step_per_thread;
    rows.b[row] += simd_lid / scale_step_per_thread;
  }
  x += simd_lid * values_per_thread;

  for (int k = 0; k < in_vec_size; k += block_size) {
    float sum = load_vector<T, float, values_per_thread, bits>(x, x_thread);

    for (int row = 0; row < R; row++) {
      float s = rows.s[row][0];
      float b = rows.b[row][0];
      result[row] +=
          qdot<float, values_per_thread, bits>(rows.w[row], x_thread, s, b, sum);
      rows.w[row] += block_size * bytes_per_pack / pack_factor;
      rows.s[row] += block_size / group_size;
      rows.b[row] += block_size / group_size;
    }

    x += block_size;
  }
}

METAL_FUNC float tq_rms_inv(
    thread float* thread_x,
    uint axis_size,
    float eps,
    uint simd_lane_id,
    uint simd_group_id,
    threadgroup float* local_inv_mean,
    threadgroup float* local_sums) {
  float acc = 0;
  for (int i = 0; i < 4; i++) {
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  return local_inv_mean[0];
}

[[kernel]] void tachyon_hyper_norm(
    const device bfloat16_t* hyper [[buffer(0)]],
    const device bfloat16_t* weight [[buffer(1)]],
    device bfloat16_t* normed [[buffer(2)]],
    constant TqMix& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[SIMD_SIZE];

  const uint axis_size = uint(p.hidden);
  const uint at = gid * axis_size + lid * 4;
  const uint w_at = (gid % uint(p.streams)) * axis_size + lid * 4;
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    thread_x[i] = hyper[at + i];
  }
  const float inv = tq_rms_inv(
      thread_x,
      axis_size,
      p.eps,
      simd_lane_id,
      simd_group_id,
      local_inv_mean,
      local_sums);
  for (int i = 0; i < 4; i++) {
    normed[at + i] =
        static_cast<bfloat16_t>(thread_x[i] * inv) * weight[w_at + i];
  }
}

[[kernel]] void tachyon_inject_norm(
    const device bfloat16_t* hyper [[buffer(0)]],
    const device bfloat16_t* x [[buffer(1)]],
    const device bfloat16_t* inject [[buffer(2)]],
    const device bfloat16_t* weight [[buffer(3)]],
    device bfloat16_t* hyper_out [[buffer(4)]],
    device bfloat16_t* normed [[buffer(5)]],
    constant TqMix& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[SIMD_SIZE];

  const uint axis_size = uint(p.hidden);
  const uint at = gid * axis_size + lid * 4;
  const uint w_at = (gid % uint(p.streams)) * axis_size + lid * 4;
  const uint x_at = (gid / uint(p.streams)) * axis_size + lid * 4;
  const bfloat16_t scale = inject[gid];
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    bfloat16_t prod = x[x_at + i] * scale;
    bfloat16_t h = hyper[at + i] + prod;
    hyper_out[at + i] = h;
    thread_x[i] = h;
  }
  const float inv = tq_rms_inv(
      thread_x,
      axis_size,
      p.eps,
      simd_lane_id,
      simd_group_id,
      local_inv_mean,
      local_sums);
  for (int i = 0; i < 4; i++) {
    normed[at + i] =
        static_cast<bfloat16_t>(thread_x[i] * inv) * weight[w_at + i];
  }
}

MLX_MTL_CONST int TQ_WIDE_BLOCKS = 32;
MLX_MTL_CONST int TQ_DOWN_ROWS = 4;

[[kernel]] void tachyon_mix_down(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* x [[buffer(3)]],
    device bfloat16_t* low [[buffer(4)]],
    device bfloat16_t* inject [[buffer(5)]],
    constant TqMix& p [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float parts[TQ_WIDE_BLOCKS * SIMD_SIZE * TQ_DOWN_ROWS];

  constexpr int values_per_thread = 16;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int R = TQ_DOWN_ROWS;
  const int in_vec_size = p.hidden * p.streams;
  const int row_w = in_vec_size / 2;
  const int row_g = in_vec_size / 64;
  const int blocks = in_vec_size / block_size;
  const int out_row = tid.y * R;
  const int last_row = min(R - 1, p.rows - 1 - out_row);

  const int k = int(simd_gid) * block_size;
  thread float x_thread[values_per_thread];
  float sum = load_vector<bfloat16_t, float, values_per_thread, 4>(
      x + k + simd_lid * values_per_thread, x_thread);
  for (int row = 0; row < R; row++) {
    const int src = out_row + min(row, last_row);
    const device uint8_t* wl =
        (const device uint8_t*)w + src * row_w + k / 2 + simd_lid * 8;
    const int group = src * row_g + k / 64 + simd_lid / 4;
    float s = scales[group];
    float b = biases[group];
    parts[(simd_gid * SIMD_SIZE + simd_lid) * R + row] =
        qdot<float, values_per_thread, 4>(wl, x_thread, s, b, sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(simd_gid) > last_row) {
    return;
  }
  float acc = 0;
  for (int block = 0; block < blocks; block++) {
    acc += parts[(block * SIMD_SIZE + simd_lid) * R + simd_gid];
  }
  acc = simd_sum(acc);
  if (simd_lid == 0) {
    const bfloat16_t streams = static_cast<bfloat16_t>(float(p.streams));
    bfloat16_t v = static_cast<bfloat16_t>(acc);
    bfloat16_t d = v / streams;
    bfloat16_t g = Sigmoid()(d);
    const int at = out_row + int(simd_gid);
    if (at < p.lowrank) {
      low[at] = d * g;
    } else {
      inject[at - p.lowrank] = g * bfloat16_t(2.0f);
    }
  }
}

MLX_MTL_CONST int TQ_UP_COLS = 2;

[[kernel]] void tachyon_mix_up(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* low [[buffer(3)]],
    const device bfloat16_t* normed [[buffer(4)]],
    device bfloat16_t* mixed [[buffer(5)]],
    constant TqMix& p [[buffer(6)]],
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

  thread float x_thread[values_per_thread];
  float sum = load_vector<bfloat16_t, float, values_per_thread, 4>(
      low + simd_lid * values_per_thread, x_thread);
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
  bfloat16_t prod = g * normed[(lane % 4) * p.hidden + col];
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
    mixed[col] = total * bfloat16_t(0.25f);
  }
}

struct TqGdn {
  int hidden;
  int conv_dim;
  int value_dim;
  int heads;
  int qk_dim;
  int conv_taps;
  int head_dim;
  int key_heads;
  int silu_gate;
  float eps;
  float qk_eps;
  float q_scale;
  float k_scale;
};

METAL_FUNC bfloat16_t tq_softplus(bfloat16_t x) {
  bfloat16_t hi = Maximum()(x, bfloat16_t(0.0f));
  bfloat16_t lo = Minimum()(x, bfloat16_t(0.0f));
  bfloat16_t e = Exp()(lo - hi);
  float ef = e;
  float xp1 = ef + 1.0f;
  float denom = xp1 - 1.0f;
  bfloat16_t t = static_cast<bfloat16_t>(ef * (Log()(xp1) / denom));
  if (denom == 0.0f) {
    t = e;
  }
  return hi + t;
}

[[kernel]] void tachyon_gdn_out_norm(
    const device bfloat16_t* y [[buffer(0)]],
    const device bfloat16_t* z [[buffer(1)]],
    const device bfloat16_t* weight [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant TqGdn& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[SIMD_SIZE];

  const uint axis_size = uint(p.head_dim);
  const uint at = gid * axis_size + lid * 4;
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    thread_x[i] = y[at + i];
  }
  const float inv = tq_rms_inv(
      thread_x,
      axis_size,
      p.eps,
      simd_lane_id,
      simd_group_id,
      local_inv_mean,
      local_sums);
  for (int i = 0; i < 4; i++) {
    const bfloat16_t normed =
        weight[lid * 4 + i] * static_cast<bfloat16_t>(thread_x[i] * inv);
    const float gate = z[at + i];
    const float sig = Sigmoid()(gate);
    const float act = p.silu_gate != 0 ? gate * sig : sig;
    out[at + i] = static_cast<bfloat16_t>(static_cast<float>(normed) * act);
  }
}

struct TqMoe {
  int hidden;
  int inner;
  int experts;
  int top_k;
};

MLX_MTL_CONST int TQ_ROUTE_ROWS = 2;
MLX_MTL_CONST int TQ_EXPERTS = 256;
MLX_MTL_CONST int TQ_TOP_K = 8;
MLX_MTL_CONST int TQ_TOPK_PARTS = 4;
MLX_MTL_CONST int TQ_MOE_COLS = 4;
MLX_MTL_CONST int TQ_GATE_UP_ROWS = 2;

[[kernel]] void tachyon_moe_route(
    const device bfloat16_t* gate [[buffer(0)]],
    const device bfloat16_t* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant TqMoe& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int TM = TQ_ROUTE_ROWS;
  constexpr int TN = 4;
  constexpr int blockN = SIMD_SIZE * TN;
  thread float result[TM] = {0};
  thread float inter[TN];
  thread float v_coeff[TN];
  const int out_row = int(tid.x) * TM;
  const device bfloat16_t* mat = gate + out_row * p.hidden;
  int bn = int(simd_lid) * TN;
  const int n_iter = p.hidden / blockN;
  for (int i = 0; i < n_iter; ++i) {
    for (int tn = 0; tn < TN; tn++) {
      v_coeff[tn] = static_cast<float>(x[bn + tn]);
    }
    int mat_offset = 0;
    for (int tm = 0; tm < TM; tm++) {
      for (int tn = 0; tn < TN; tn++) {
        inter[tn] = static_cast<float>(mat[mat_offset + bn + tn]);
      }
      for (int tn = 0; tn < TN; tn++) {
        result[tm] += inter[tn] * v_coeff[tn];
      }
      mat_offset += p.hidden;
    }
    bn += blockN;
  }
  for (int tm = 0; tm < TM; tm++) {
    for (ushort sn = (SIMD_SIZE / 2); sn >= 1; sn >>= 1) {
      result[tm] += simd_shuffle_down(result[tm], sn);
    }
  }
  if (simd_lid == 0) {
    for (int tm = 0; tm < TM; tm++) {
      logits[out_row + tm] = result[tm];
    }
  }
}

METAL_FUNC uint tq_sort_key(float v) {
  if (isnan(v)) {
    return 0xffffffffu;
  }
  const uint u = as_type<uint>(v + 0.0f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

METAL_FUNC void tq_topk(
    const device float* logits,
    device uint32_t* idx,
    device float* weight,
    threadgroup uint* keys,
    threadgroup float* scores,
    uint simd_gid,
    uint simd_lid) {
  constexpr int parts = TQ_TOPK_PARTS;
  constexpr int span = TQ_EXPERTS / parts;
  constexpr int N_READS = 4;
  const int own = int(simd_gid) * (SIMD_SIZE / parts) + int(simd_lid) / parts;
  const int part = int(simd_lid) % parts;
  if (part == 0) {
    keys[own] = tq_sort_key(logits[own] * -1.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint key = keys[own];
  uint before = 0;
  for (int j = part * span; j < (part + 1) * span; j++) {
    before += uint(keys[j] - uint(j < own) < key);
  }
  const uint next1 = simd_shuffle_down(before, ushort(1));
  const uint next2 = simd_shuffle_down(before, ushort(2));
  const uint next3 = simd_shuffle_down(before, ushort(3));
  const uint rank = before + next1 + next2 + next3;
  if (part == 0 && rank < uint(TQ_TOP_K)) {
    idx[rank] = uint(own);
    scores[rank] = logits[own];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid != 0) {
    return;
  }
  float ld[N_READS];
  for (int i = 0; i < N_READS; i++) {
    const int at = int(simd_lid) * N_READS + i;
    ld[i] = at < TQ_TOP_K ? scores[min(at, TQ_TOP_K - 1)] : Limits<float>::min;
  }
  float maxval = Limits<float>::finite_min;
  for (int i = 0; i < N_READS; i++) {
    maxval = (maxval < ld[i]) ? ld[i] : maxval;
  }
  maxval = simd_max(maxval);
  float normalizer = 0;
  for (int i = 0; i < N_READS; i++) {
    float exp_x = fast::exp(ld[i] - maxval);
    ld[i] = exp_x;
    normalizer += exp_x;
  }
  normalizer = simd_sum(normalizer);
  normalizer = 1 / normalizer;
  for (int i = 0; i < N_READS; i++) {
    const int at = int(simd_lid) * N_READS + i;
    if (at < TQ_TOP_K) {
      weight[at] = ld[i] * normalizer;
    }
  }
}

[[kernel]] void tachyon_moe_topk(
    const device float* logits [[buffer(0)]],
    device uint32_t* idx [[buffer(1)]],
    device float* weight [[buffer(2)]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup uint keys[TQ_EXPERTS];
  threadgroup float scores[TQ_TOP_K];
  tq_topk(logits, idx, weight, keys, scores, simd_gid, simd_lid);
}

[[kernel]] void tachyon_moe_gate_up(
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
    const device uint32_t* idx [[buffer(15)]],
    const device bfloat16_t* x [[buffer(16)]],
    device bfloat16_t* act [[buffer(17)]],
    device bfloat16_t* share [[buffer(18)]],
    constant TqMoe& p [[buffer(19)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int R = TQ_GATE_UP_ROWS;
  const int row_w = p.hidden / 2;
  const int row_g = p.hidden / 64;
  const int pairs = p.inner / R;
  const int g = int(tid.y) * 2 + int(simd_gid);
  const int slot = g / pairs;
  const int pair = g % pairs;
  if (slot > p.top_k) {
    if (pair != 0) {
      return;
    }
    TqRows<bfloat16_t, 1> one;
    one.w[0] = (const device uint8_t*)mix_w;
    one.s[0] = mix_s;
    one.b[0] = mix_b;
    thread float mixed[1] = {0};
    tq_fast<bfloat16_t, 1>(one, x, p.hidden, simd_lid, mixed);
    const float total = simd_sum(mixed[0]);
    if (simd_lid == 0) {
      share[0] = Sigmoid()(static_cast<bfloat16_t>(total));
    }
    return;
  }
  const bool routed = slot < p.top_k;
  const size_t expert = idx[min(slot, p.top_k - 1)];
  const size_t rows_before = expert * size_t(p.inner);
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
  thread float result[2 * R] = {0};
  tq_fast<bfloat16_t, 2 * R>(rows, x, p.hidden, simd_lid, result);
  for (int r = 0; r < 2 * R; r++) {
    result[r] = simd_sum(result[r]);
  }
  if (int(simd_lid) < R) {
    const bfloat16_t gv = static_cast<bfloat16_t>(result[simd_lid]);
    const bfloat16_t uv = static_cast<bfloat16_t>(result[R + simd_lid]);
    const bfloat16_t silu = gv * Sigmoid()(gv);
    act[slot * p.inner + R * pair + int(simd_lid)] = silu * uv;
  }
}

[[kernel]] void tachyon_moe_down(
    const device uint32_t* down_w [[buffer(0)]],
    const device bfloat16_t* down_s [[buffer(1)]],
    const device bfloat16_t* down_b [[buffer(2)]],
    const device uint32_t* sdown_w [[buffer(3)]],
    const device bfloat16_t* sdown_s [[buffer(4)]],
    const device bfloat16_t* sdown_b [[buffer(5)]],
    const device uint32_t* idx [[buffer(6)]],
    const device float* weight [[buffer(7)]],
    const device bfloat16_t* act [[buffer(8)]],
    const device bfloat16_t* share [[buffer(9)]],
    device bfloat16_t* out [[buffer(10)]],
    constant TqMoe& p [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int C = TQ_MOE_COLS;
  threadgroup float vals[(TQ_TOP_K + 1) * C];
  const int slot = int(simd_gid);
  const int col0 = int(tid.y) * C;
  const int row_w = p.inner / 2;
  const int row_g = p.inner / 64;
  const bool routed = slot < p.top_k;
  const size_t expert = idx[min(slot, p.top_k - 1)];
  const size_t rows_before = expert * size_t(p.hidden);
  const device uint8_t* w = routed
      ? (const device uint8_t*)down_w + rows_before * row_w
      : (const device uint8_t*)sdown_w;
  const device bfloat16_t* s = routed ? down_s + rows_before * row_g : sdown_s;
  const device bfloat16_t* b = routed ? down_b + rows_before * row_g : sdown_b;
  TqRows<bfloat16_t, C> rows;
  for (int c = 0; c < C; c++) {
    const int row = col0 + c;
    rows.w[c] = w + row * row_w;
    rows.s[c] = s + row * row_g;
    rows.b[c] = b + row * row_g;
  }
  thread float result[C] = {0};
  tq_fast<bfloat16_t, C>(rows, act + slot * p.inner, p.inner, simd_lid, result);
  for (int c = 0; c < C; c++) {
    result[c] = simd_sum(result[c]);
  }
  if (int(simd_lid) < C) {
    vals[slot * C + int(simd_lid)] =
        static_cast<float>(static_cast<bfloat16_t>(result[simd_lid]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid != 0 || int(simd_lid) >= C) {
    return;
  }
  const int c = int(simd_lid);
  float total = 0;
  for (int k = 0; k < TQ_TOP_K; k++) {
    const float prod = vals[k * C + c] * weight[k];
    const float term = prod + 0.0f;
    if (k == 0) {
      total = term;
    } else {
      total = term + total;
    }
  }
  const bfloat16_t routed_sum = static_cast<bfloat16_t>(total);
  const bfloat16_t shared = static_cast<bfloat16_t>(vals[TQ_TOP_K * C + c]);
  const bfloat16_t gated = share[0] * shared;
  out[col0 + c] = routed_sum + gated;
}

template <int K>
METAL_FUNC void tq_rows4(
    const device uint8_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    int in_vec_size,
    int local,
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
          x + r * in_vec_size, x_thread[r]);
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

[[kernel]] void tachyon_gdn_proj(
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
    constant TqGdn& p [[buffer(17)]],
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

  const device uint8_t* w = (const device uint8_t*)w_qkv;
  const device bfloat16_t* s = s_qkv;
  const device bfloat16_t* b = b_qkv;
  device bfloat16_t* out = qkv;
  int local = out_row;
  if (out_row >= a_at) {
    w = (const device uint8_t*)w_a;
    s = s_a;
    b = b_a;
    out = a_raw;
    local = out_row - a_at;
  } else if (out_row >= b_at) {
    w = (const device uint8_t*)w_b;
    s = s_b;
    b = b_b;
    out = b_raw;
    local = out_row - b_at;
  } else if (out_row >= z_at) {
    w = (const device uint8_t*)w_z;
    s = s_z;
    b = b_z;
    out = z;
    local = out_row - z_at;
  }

  thread float result[4] = {0};
  tq_rows4<1>(w, s, b, x, p.hidden, local, simd_lid, result);

  for (int row = 0; row < 4; row++) {
    result[row] = simd_sum(result[row]);
  }
  if (simd_lid < 4) {
    out[local + int(simd_lid)] = static_cast<bfloat16_t>(result[simd_lid]);
  }
}

[[kernel]] void tachyon_gdn_pre(
    const device bfloat16_t* qkv [[buffer(0)]],
    const device bfloat16_t* b_raw [[buffer(1)]],
    const device bfloat16_t* a_raw [[buffer(2)]],
    const device bfloat16_t* conv_state [[buffer(3)]],
    const device bfloat16_t* conv_w [[buffer(4)]],
    const device bfloat16_t* dt_bias [[buffer(5)]],
    const device float* exp_a [[buffer(6)]],
    device bfloat16_t* q [[buffer(7)]],
    device bfloat16_t* k [[buffer(8)]],
    device bfloat16_t* v [[buffer(9)]],
    device bfloat16_t* conv_next [[buffer(10)]],
    device bfloat16_t* beta [[buffer(11)]],
    device float* g [[buffer(12)]],
    constant TqGdn& p [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int conv_heads = p.conv_dim / p.head_dim;
  if (int(gid) >= conv_heads) {
    const int at = (int(gid) - conv_heads) * SIMD_SIZE + int(simd_lid);
    if (at >= p.heads) {
      return;
    }
    beta[at] = Sigmoid()(b_raw[at]);
    const bfloat16_t xa = a_raw[at] + dt_bias[at];
    const bfloat16_t sp = tq_softplus(xa);
    const float scaled = static_cast<float>(sp) * exp_a[at];
    g[at] = Exp()(scaled * -1.0f);
    return;
  }

  const uint axis_size = uint(p.head_dim);
  const int base = int(gid) * p.head_dim + int(simd_lid) * 4;
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    const int at = base + i;
    const device bfloat16_t* taps = conv_w + at * p.conv_taps;
    bfloat16_t in[8];
    for (int t = 0; t < p.conv_taps - 1; ++t) {
      in[t] = conv_state[t * p.conv_dim + at];
    }
    in[p.conv_taps - 1] = qkv[at];
    float acc = 0.0;
    for (int t = 0; t < p.conv_taps; ++t) {
      acc += static_cast<float>(in[t]) * taps[t];
    }
    for (int t = 1; t < p.conv_taps; ++t) {
      conv_next[(t - 1) * p.conv_dim + at] = in[t];
    }
    const bfloat16_t conv = static_cast<bfloat16_t>(acc);
    const bfloat16_t act = conv * Sigmoid()(conv);
    thread_x[i] = act;
    if (at >= p.qk_dim) {
      v[at - p.qk_dim] = act;
    }
  }
  if (base >= p.qk_dim) {
    return;
  }

  float acc = 0;
  for (int i = 0; i < 4; i++) {
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / axis_size + p.qk_eps);
  const bool is_q = int(gid) < p.key_heads;
  const bfloat16_t scale =
      static_cast<bfloat16_t>(is_q ? p.q_scale : p.k_scale);
  device bfloat16_t* out =
      is_q ? q + base : k + (base - p.key_heads * p.head_dim);
  for (int i = 0; i < 4; i++) {
    out[i] = static_cast<bfloat16_t>(thread_x[i] * inv) * scale;
  }
}

MLX_MTL_CONST int TQ_NGRAM_HEADS = 16;

struct TqNgram {
  int64_t multiplier;
  int64_t history[TQ_NGRAM_HEADS];
  int64_t size[TQ_NGRAM_HEADS];
  int offset[TQ_NGRAM_HEADS];
  int eos_index[TQ_NGRAM_HEADS];
  int eos;
  int heads;
};

[[kernel]] void tachyon_ngram_index(
    const device uint32_t* token [[buffer(0)]],
    device int* index [[buffer(1)]],
    constant TqNgram& p [[buffer(2)]],
    uint head [[thread_position_in_grid]]) {
  if (int(head) >= p.heads) {
    return;
  }
  const uint32_t tok = token[0];
  const int64_t newest =
      static_cast<int64_t>(static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.multiplier));
  const int64_t hash = newest ^ p.history[head];
  const int normal = p.offset[head] + static_cast<int>(hash % p.size[head]);
  index[head] = tok == static_cast<uint32_t>(p.eos) ? p.eos_index[head] : normal;
}

struct TqWsum {
  int top_k;
  int d;
  int positions;
};

[[kernel]] void tachyon_moe_wsum(
    const device bfloat16_t* down [[buffer(0)]],
    const device uint32_t* inverse [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    const device bfloat16_t* share [[buffer(3)]],
    const device bfloat16_t* shared [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    constant TqWsum& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x);
  const int t = int(gid.y);
  if (col >= p.d || t >= p.positions) {
    return;
  }
  const int base = t * p.top_k;
  float total = 0;
  for (int k = 0; k < p.top_k; k++) {
    const size_t row = inverse[base + k];
    const float prod = static_cast<float>(down[row * p.d + col]) * weight[base + k];
    const float term = prod + 0.0f;
    if (k == 0) {
      total = term;
    } else {
      total = term + total;
    }
  }
  const size_t at = size_t(t) * p.d + col;
  const bfloat16_t routed_sum = static_cast<bfloat16_t>(total);
  const bfloat16_t gated = share[t] * shared[at];
  out[at] = routed_sum + gated;
}

struct TqMixRows {
  int hidden;
  int streams;
  int lowrank;
  int width;
  int positions;
};

[[kernel]] void tachyon_mix_mid(
    const device bfloat16_t* down [[buffer(0)]],
    device bfloat16_t* low [[buffer(1)]],
    device bfloat16_t* inject [[buffer(2)]],
    constant TqMixRows& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x);
  const int t = int(gid.y);
  if (col >= p.width || t >= p.positions) {
    return;
  }
  const bfloat16_t streams = static_cast<bfloat16_t>(float(p.streams));
  const bfloat16_t v = down[size_t(t) * p.width + col];
  const bfloat16_t d = v / streams;
  const bfloat16_t g = Sigmoid()(d);
  if (col < p.lowrank) {
    low[size_t(t) * p.lowrank + col] = d * g;
  } else {
    inject[size_t(t) * p.streams + col - p.lowrank] = g * bfloat16_t(2.0f);
  }
}

[[kernel]] void tachyon_mix_post(
    const device bfloat16_t* up [[buffer(0)]],
    const device bfloat16_t* normed [[buffer(1)]],
    device bfloat16_t* mixed [[buffer(2)]],
    constant TqMixRows& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x);
  const int t = int(gid.y);
  if (col >= p.hidden || t >= p.positions) {
    return;
  }
  const size_t base = size_t(t) * p.streams * p.hidden + col;
  bfloat16_t total = 0;
  for (int k = 0; k < p.streams; k++) {
    const size_t at = base + size_t(k) * p.hidden;
    const bfloat16_t g = Sigmoid()(up[at]);
    const bfloat16_t prod = g * normed[at];
    const bfloat16_t part = prod + bfloat16_t(0.0f);
    if (k == 0) {
      total = part;
    } else {
      total = part + total;
    }
  }
  const bfloat16_t scale = static_cast<bfloat16_t>(1.0f / float(p.streams));
  mixed[size_t(t) * p.hidden + col] = total * scale;
}

[[kernel]] void tachyon_gdn_pre_rows(
    const device bfloat16_t* qkv [[buffer(0)]],
    const device bfloat16_t* b_raw [[buffer(1)]],
    const device bfloat16_t* a_raw [[buffer(2)]],
    const device bfloat16_t* conv_state [[buffer(3)]],
    const device bfloat16_t* conv_w [[buffer(4)]],
    const device bfloat16_t* dt_bias [[buffer(5)]],
    const device float* exp_a [[buffer(6)]],
    device bfloat16_t* q [[buffer(7)]],
    device bfloat16_t* k [[buffer(8)]],
    device bfloat16_t* v [[buffer(9)]],
    device bfloat16_t* conv_next [[buffer(10)]],
    device bfloat16_t* beta [[buffer(11)]],
    device float* g [[buffer(12)]],
    constant TqGdn& p [[buffer(13)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int gid = int(tg.x);
  const int pos = int(tg.y);
  const int batch = int(tg.z);
  const int positions = int(tgs.y);
  const int conv_heads = p.conv_dim / p.head_dim;
  if (gid >= conv_heads) {
    const int head = (gid - conv_heads) * SIMD_SIZE + int(simd_lid);
    if (head >= p.heads) {
      return;
    }
    const int at = (batch * positions + pos) * p.heads + head;
    beta[at] = Sigmoid()(b_raw[at]);
    const bfloat16_t xa = a_raw[at] + dt_bias[head];
    const bfloat16_t sp = tq_softplus(xa);
    const float scaled = static_cast<float>(sp) * exp_a[head];
    g[at] = Exp()(scaled * -1.0f);
    return;
  }

  const uint axis_size = uint(p.head_dim);
  const int base = gid * p.head_dim + int(simd_lid) * 4;
  const int state_rows = p.conv_taps - 1;
  const int state_base = batch * state_rows * p.conv_dim;
  const size_t qkv_base = size_t(batch) * positions * p.conv_dim;
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    const int at = base + i;
    const device bfloat16_t* taps = conv_w + at * p.conv_taps;
    bfloat16_t in[8];
    for (int t = 0; t < p.conv_taps; ++t) {
      const int row = pos + t;
      in[t] = row < state_rows
          ? conv_state[state_base + row * p.conv_dim + at]
          : qkv[qkv_base + size_t(row - state_rows) * p.conv_dim + at];
    }
    float acc = 0.0;
    for (int t = 0; t < p.conv_taps; ++t) {
      acc += static_cast<float>(in[t]) * taps[t];
    }
    if (pos == positions - 1) {
      for (int t = 1; t < p.conv_taps; ++t) {
        conv_next[(batch * state_rows + t - 1) * p.conv_dim + at] = in[t];
      }
    }
    const bfloat16_t conv = static_cast<bfloat16_t>(acc);
    const bfloat16_t act = conv * Sigmoid()(conv);
    thread_x[i] = act;
    if (at >= p.qk_dim) {
      v[(size_t(batch) * positions + pos) * p.value_dim + at - p.qk_dim] = act;
    }
  }
  if (base >= p.qk_dim) {
    return;
  }

  float acc = 0;
  for (int i = 0; i < 4; i++) {
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / axis_size + p.qk_eps);
  const bool is_q = gid < p.key_heads;
  const bfloat16_t scale =
      static_cast<bfloat16_t>(is_q ? p.q_scale : p.k_scale);
  const size_t row =
      (size_t(batch) * positions + pos) * p.key_heads * p.head_dim;
  device bfloat16_t* out =
      is_q ? q + row + base : k + row + (base - p.key_heads * p.head_dim);
  for (int i = 0; i < 4; i++) {
    out[i] = static_cast<bfloat16_t>(thread_x[i] * inv) * scale;
  }
}

[[kernel]] void tachyon_moe_topk_rows(
    const device float* logits [[buffer(0)]],
    device uint32_t* idx [[buffer(1)]],
    device float* weight [[buffer(2)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup uint keys[TQ_EXPERTS];
  threadgroup float scores[TQ_TOP_K];
  const size_t pos = tid.x;
  tq_topk(
      logits + pos * TQ_EXPERTS,
      idx + pos * TQ_TOP_K,
      weight + pos * TQ_TOP_K,
      keys,
      scores,
      simd_gid,
      simd_lid);
}

[[kernel]] void tachyon_moe_group(
    const device uint32_t* idx [[buffer(0)]],
    device uint32_t* offsets [[buffer(1)]],
    device uint32_t* members [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint count[TQ_EXPERTS];
  threadgroup uint start[TQ_EXPERTS + 1];
  for (uint e = lid; e < uint(TQ_EXPERTS); e += threads) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = lid; r < uint(rows); r += threads) {
    atomic_fetch_add_explicit(&count[idx[r]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    uint total = 0;
    for (int e = 0; e < TQ_EXPERTS; e++) {
      start[e] = total;
      total += atomic_load_explicit(&count[e], memory_order_relaxed);
      atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    }
    start[TQ_EXPERTS] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e <= uint(TQ_EXPERTS); e += threads) {
    offsets[e] = start[e];
  }
  for (uint r = lid; r < uint(rows); r += threads) {
    const uint e = idx[r];
    const uint at = atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
    members[start[e] + at] = r;
  }
}

[[kernel]] void tachyon_moe_gate_up_grouped(
    const device uint32_t* gate_w [[buffer(0)]],
    const device bfloat16_t* gate_s [[buffer(1)]],
    const device bfloat16_t* gate_b [[buffer(2)]],
    const device uint32_t* up_w [[buffer(3)]],
    const device bfloat16_t* up_s [[buffer(4)]],
    const device bfloat16_t* up_b [[buffer(5)]],
    const device uint32_t* offsets [[buffer(6)]],
    const device uint32_t* members [[buffer(7)]],
    const device bfloat16_t* x [[buffer(8)]],
    device bfloat16_t* act [[buffer(9)]],
    constant TqMoe& p [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint expert = tid.y;
  const uint first = offsets[expert];
  const uint last = offsets[expert + 1];
  if (first == last) {
    return;
  }
  const int row_w = p.hidden / 2;
  const int row_g = p.hidden / 64;
  const int pair = int(tid.x) * 2 + int(simd_gid);
  const size_t rows_before = size_t(expert) * size_t(p.inner);
  const device uint8_t* gw = (const device uint8_t*)gate_w + rows_before * row_w;
  const device bfloat16_t* gs = gate_s + rows_before * row_g;
  const device bfloat16_t* gb = gate_b + rows_before * row_g;
  const device uint8_t* uw = (const device uint8_t*)up_w + rows_before * row_w;
  const device bfloat16_t* us = up_s + rows_before * row_g;
  const device bfloat16_t* ub = up_b + rows_before * row_g;
  for (uint m = first; m < last; m++) {
    const uint r = members[m];
    TqRows<bfloat16_t, 4> rows;
    for (int i = 0; i < 2; i++) {
      const int row = 2 * pair + i;
      rows.w[i] = gw + row * row_w;
      rows.s[i] = gs + row * row_g;
      rows.b[i] = gb + row * row_g;
      rows.w[2 + i] = uw + row * row_w;
      rows.s[2 + i] = us + row * row_g;
      rows.b[2 + i] = ub + row * row_g;
    }
    thread float result[4] = {0};
    const size_t token = r / uint(p.top_k);
    tq_fast<bfloat16_t, 4>(rows, x + token * p.hidden, p.hidden, simd_lid, result);
    for (int i = 0; i < 4; i++) {
      result[i] = simd_sum(result[i]);
    }
    if (simd_lid < 2) {
      const bfloat16_t gv = static_cast<bfloat16_t>(result[simd_lid]);
      const bfloat16_t uv = static_cast<bfloat16_t>(result[2 + simd_lid]);
      const bfloat16_t silu = gv * Sigmoid()(gv);
      act[size_t(r) * p.inner + 2 * pair + int(simd_lid)] = silu * uv;
    }
  }
}

[[kernel]] void tachyon_moe_down_grouped(
    const device uint32_t* down_w [[buffer(0)]],
    const device bfloat16_t* down_s [[buffer(1)]],
    const device bfloat16_t* down_b [[buffer(2)]],
    const device uint32_t* offsets [[buffer(3)]],
    const device uint32_t* members [[buffer(4)]],
    const device bfloat16_t* act [[buffer(5)]],
    device bfloat16_t* down [[buffer(6)]],
    constant TqMoe& p [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int C = TQ_MOE_COLS;
  const uint expert = tid.y;
  const uint first = offsets[expert];
  const uint last = offsets[expert + 1];
  if (first == last) {
    return;
  }
  const int row_w = p.inner / 2;
  const int row_g = p.inner / 64;
  const int col0 = (int(tid.x) * 2 + int(simd_gid)) * C;
  const size_t rows_before = size_t(expert) * size_t(p.hidden);
  const device uint8_t* w = (const device uint8_t*)down_w + rows_before * row_w;
  const device bfloat16_t* s = down_s + rows_before * row_g;
  const device bfloat16_t* b = down_b + rows_before * row_g;
  for (uint m = first; m < last; m++) {
    const uint r = members[m];
    TqRows<bfloat16_t, C> rows;
    for (int c = 0; c < C; c++) {
      const int row = col0 + c;
      rows.w[c] = w + row * row_w;
      rows.s[c] = s + row * row_g;
      rows.b[c] = b + row * row_g;
    }
    thread float result[C] = {0};
    tq_fast<bfloat16_t, C>(rows, act + size_t(r) * p.inner, p.inner, simd_lid, result);
    for (int c = 0; c < C; c++) {
      result[c] = simd_sum(result[c]);
    }
    if (int(simd_lid) < C) {
      down[size_t(r) * p.hidden + col0 + int(simd_lid)] =
          static_cast<bfloat16_t>(result[simd_lid]);
    }
  }
}

[[kernel]] void tachyon_moe_combine(
    const device bfloat16_t* down [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device bfloat16_t* share [[buffer(2)]],
    const device bfloat16_t* shared [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant TqWsum& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int col = int(gid.x);
  const int t = int(gid.y);
  if (col >= p.d || t >= p.positions) {
    return;
  }
  const int base = t * p.top_k;
  float total = 0;
  for (int k = 0; k < p.top_k; k++) {
    const size_t row = size_t(base + k);
    const float prod = static_cast<float>(down[row * p.d + col]) * weight[base + k];
    const float term = prod + 0.0f;
    if (k == 0) {
      total = term;
    } else {
      total = term + total;
    }
  }
  const size_t at = size_t(t) * p.d + col;
  const bfloat16_t routed_sum = static_cast<bfloat16_t>(total);
  const bfloat16_t gated = share[t] * shared[at];
  out[at] = routed_sum + gated;
}

struct TqQmv {
  int in_size;
  int out_size;
};

template <int K>
METAL_FUNC void tq_qmv_rows(
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    device bfloat16_t* y,
    constant TqQmv& p,
    uint3 tid,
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
  const int out_row = tid.y * (2 * RPS) + simd_gid * RPS;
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
          x + r * in_vec_size, x_thread[r]);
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
      if (simd_lid == 0 && row <= last_row) {
        y[r * out_vec_size + out_row + row] = static_cast<bfloat16_t>(v);
      }
    }
  }
}

[[kernel]] void tachyon_qmv_rows2(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* x [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]],
    constant TqQmv& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  tq_qmv_rows<2>(w, scales, biases, x, y, p, tid, simd_gid, simd_lid);
}

template <typename T, int R>
METAL_FUNC void tq_fast_pair(
    thread TqRows<T, R>& rows,
    const device T* x0,
    const device T* x1,
    int in_vec_size,
    uint simd_lid,
    thread float* result0,
    thread float* result1) {
  constexpr int bits = 4;
  constexpr int group_size = 64;
  constexpr int packs_per_thread = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  thread float xa[values_per_thread];
  thread float xb[values_per_thread];

  for (int row = 0; row < R; row++) {
    rows.w[row] += simd_lid * packs_per_thread * bytes_per_pack;
    rows.s[row] += simd_lid / scale_step_per_thread;
    rows.b[row] += simd_lid / scale_step_per_thread;
  }
  x0 += simd_lid * values_per_thread;
  x1 += simd_lid * values_per_thread;

  for (int k = 0; k < in_vec_size; k += block_size) {
    float sa = load_vector<T, float, values_per_thread, bits>(x0, xa);
    float sb = load_vector<T, float, values_per_thread, bits>(x1, xb);

    for (int row = 0; row < R; row++) {
      float s = rows.s[row][0];
      float b = rows.b[row][0];
      result0[row] +=
          qdot<float, values_per_thread, bits>(rows.w[row], xa, s, b, sa);
      result1[row] +=
          qdot<float, values_per_thread, bits>(rows.w[row], xb, s, b, sb);
      rows.w[row] += block_size * bytes_per_pack / pack_factor;
      rows.s[row] += block_size / group_size;
      rows.b[row] += block_size / group_size;
    }

    x0 += block_size;
    x1 += block_size;
  }
}

[[kernel]] void tachyon_gdn_proj2(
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
    constant TqGdn& p [[buffer(17)]],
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

  thread float result[8] = {0};
  tq_rows4<2>(w, s, b, x, p.hidden, local, simd_lid, result);

  for (int i = 0; i < 8; i++) {
    result[i] = simd_sum(result[i]);
  }
  if (simd_lid < 4) {
    out[local + int(simd_lid)] = static_cast<bfloat16_t>(result[simd_lid]);
    out[stride + local + int(simd_lid)] = static_cast<bfloat16_t>(result[4 + simd_lid]);
  }
}

MLX_MTL_CONST int TQ_PAIR_BLOCKS = 16;

[[kernel]] void tachyon_mix_down2(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* x [[buffer(3)]],
    device bfloat16_t* low [[buffer(4)]],
    device bfloat16_t* inject [[buffer(5)]],
    constant TqMix& p [[buffer(6)]],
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

  const int k = int(simd_gid) * block_size;
  thread float xa[values_per_thread];
  thread float xb[values_per_thread];
  float sa = load_vector<bfloat16_t, float, values_per_thread, 4>(
      x + k + simd_lid * values_per_thread, xa);
  float sb = load_vector<bfloat16_t, float, values_per_thread, 4>(
      x + in_vec_size + k + simd_lid * values_per_thread, xb);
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
  for (int pos = 0; pos < 2; pos++) {
    float acc = 0;
    for (int block = 0; block < blocks; block++) {
      acc += parts[pos * half_parts + (block * SIMD_SIZE + simd_lid) * R + simd_gid];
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

[[kernel]] void tachyon_mix_up2(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device bfloat16_t* low [[buffer(3)]],
    const device bfloat16_t* normed [[buffer(4)]],
    device bfloat16_t* mixed [[buffer(5)]],
    constant TqMix& p [[buffer(6)]],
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

  for (int pos = 0; pos < 2; pos++) {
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

[[kernel]] void tachyon_moe_route2(
    const device bfloat16_t* gate [[buffer(0)]],
    const device bfloat16_t* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant TqMoe& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int TM = TQ_ROUTE_ROWS;
  constexpr int TN = 4;
  constexpr int blockN = SIMD_SIZE * TN;
  thread float result0[TM] = {0};
  thread float result1[TM] = {0};
  thread float inter[TN];
  thread float c0[TN];
  thread float c1[TN];
  const int out_row = int(tid.x) * TM;
  const device bfloat16_t* mat = gate + out_row * p.hidden;
  const device bfloat16_t* x1 = x + p.hidden;
  int bn = int(simd_lid) * TN;
  const int n_iter = p.hidden / blockN;
  for (int i = 0; i < n_iter; ++i) {
    for (int tn = 0; tn < TN; tn++) {
      c0[tn] = static_cast<float>(x[bn + tn]);
      c1[tn] = static_cast<float>(x1[bn + tn]);
    }
    int mat_offset = 0;
    for (int tm = 0; tm < TM; tm++) {
      for (int tn = 0; tn < TN; tn++) {
        inter[tn] = static_cast<float>(mat[mat_offset + bn + tn]);
      }
      for (int tn = 0; tn < TN; tn++) {
        result0[tm] += inter[tn] * c0[tn];
      }
      for (int tn = 0; tn < TN; tn++) {
        result1[tm] += inter[tn] * c1[tn];
      }
      mat_offset += p.hidden;
    }
    bn += blockN;
  }
  for (int tm = 0; tm < TM; tm++) {
    for (ushort sn = (SIMD_SIZE / 2); sn >= 1; sn >>= 1) {
      result0[tm] += simd_shuffle_down(result0[tm], sn);
    }
    for (ushort sn = (SIMD_SIZE / 2); sn >= 1; sn >>= 1) {
      result1[tm] += simd_shuffle_down(result1[tm], sn);
    }
  }
  if (simd_lid == 0) {
    for (int tm = 0; tm < TM; tm++) {
      logits[out_row + tm] = result0[tm];
      logits[p.experts + out_row + tm] = result1[tm];
    }
  }
}

[[kernel]] void tachyon_moe_gate_up2(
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
    const device uint32_t* idx [[buffer(15)]],
    const device bfloat16_t* x [[buffer(16)]],
    device bfloat16_t* act [[buffer(17)]],
    device bfloat16_t* share [[buffer(18)]],
    constant TqMoe& p [[buffer(19)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int k = p.top_k;
  const int row_w = p.hidden / 2;
  const int row_g = p.hidden / 64;
  const int pairs = p.inner / 2;
  const int g = int(tid.y) * 2 + int(simd_gid);
  const int slot = g / pairs;
  const int pair = g % pairs;
  const device bfloat16_t* x1 = x + p.hidden;
  if (slot > 2 * k) {
    if (pair != 0) {
      return;
    }
    TqRows<bfloat16_t, 1> one;
    one.w[0] = (const device uint8_t*)mix_w;
    one.s[0] = mix_s;
    one.b[0] = mix_b;
    thread float m0[1] = {0};
    thread float m1[1] = {0};
    tq_fast_pair<bfloat16_t, 1>(one, x, x1, p.hidden, simd_lid, m0, m1);
    const float t0 = simd_sum(m0[0]);
    const float t1 = simd_sum(m1[0]);
    if (simd_lid == 0) {
      share[0] = Sigmoid()(static_cast<bfloat16_t>(t0));
      share[1] = Sigmoid()(static_cast<bfloat16_t>(t1));
    }
    return;
  }
  const bool routed = slot < 2 * k;
  int own0 = -1;
  int own1 = -1;
  size_t expert = 0;
  if (!routed) {
    own0 = k;
    own1 = k;
  } else if (slot < k) {
    expert = idx[slot];
    own0 = slot;
    for (int j = 0; j < k; j++) {
      if (idx[k + j] == expert) {
        own1 = j;
      }
    }
  } else {
    own1 = slot - k;
    expert = idx[slot];
    for (int i = 0; i < k; i++) {
      if (idx[i] == expert) {
        return;
      }
    }
  }
  const size_t rows_before = expert * size_t(p.inner);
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
  TqRows<bfloat16_t, 4> rows;
  for (int r = 0; r < 2; r++) {
    const int row = 2 * pair + r;
    rows.w[r] = gw + row * row_w;
    rows.s[r] = gs + row * row_g;
    rows.b[r] = gb + row * row_g;
    rows.w[2 + r] = uw + row * row_w;
    rows.s[2 + r] = us + row * row_g;
    rows.b[2 + r] = ub + row * row_g;
  }
  thread float r0[4] = {0};
  thread float r1[4] = {0};
  if (own0 >= 0 && own1 >= 0) {
    tq_fast_pair<bfloat16_t, 4>(rows, x, x1, p.hidden, simd_lid, r0, r1);
  } else if (own0 >= 0) {
    tq_fast<bfloat16_t, 4>(rows, x, p.hidden, simd_lid, r0);
  } else {
    tq_fast<bfloat16_t, 4>(rows, x1, p.hidden, simd_lid, r1);
  }
  for (int r = 0; r < 4; r++) {
    r0[r] = simd_sum(r0[r]);
    r1[r] = simd_sum(r1[r]);
  }
  if (simd_lid < 2) {
    const int col = 2 * pair + int(simd_lid);
    if (own0 >= 0) {
      const bfloat16_t gv = static_cast<bfloat16_t>(r0[simd_lid]);
      const bfloat16_t uv = static_cast<bfloat16_t>(r0[2 + simd_lid]);
      const bfloat16_t silu = gv * Sigmoid()(gv);
      act[own0 * p.inner + col] = silu * uv;
    }
    if (own1 >= 0) {
      const bfloat16_t gv = static_cast<bfloat16_t>(r1[simd_lid]);
      const bfloat16_t uv = static_cast<bfloat16_t>(r1[2 + simd_lid]);
      const bfloat16_t silu = gv * Sigmoid()(gv);
      act[(k + 1 + own1) * p.inner + col] = silu * uv;
    }
  }
}

[[kernel]] void tachyon_moe_down2(
    const device uint32_t* down_w [[buffer(0)]],
    const device bfloat16_t* down_s [[buffer(1)]],
    const device bfloat16_t* down_b [[buffer(2)]],
    const device uint32_t* sdown_w [[buffer(3)]],
    const device bfloat16_t* sdown_s [[buffer(4)]],
    const device bfloat16_t* sdown_b [[buffer(5)]],
    const device uint32_t* idx_both [[buffer(6)]],
    const device float* weight_both [[buffer(7)]],
    const device bfloat16_t* act_both [[buffer(8)]],
    const device bfloat16_t* share_both [[buffer(9)]],
    device bfloat16_t* out_both [[buffer(10)]],
    constant TqMoe& p [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int C = TQ_MOE_COLS;
  threadgroup float vals[(TQ_TOP_K + 1) * C];
  const int pos = int(tid.z);
  const device uint32_t* idx = idx_both + pos * p.top_k;
  const device float* weight = weight_both + pos * p.top_k;
  const device bfloat16_t* act = act_both + pos * (p.top_k + 1) * p.inner;
  device bfloat16_t* out = out_both + pos * p.hidden;
  const int slot = int(simd_gid);
  const int col0 = int(tid.y) * C;
  const int row_w = p.inner / 2;
  const int row_g = p.inner / 64;
  const bool routed = slot < p.top_k;
  const size_t expert = idx[min(slot, p.top_k - 1)];
  const size_t rows_before = expert * size_t(p.hidden);
  const device uint8_t* w = routed
      ? (const device uint8_t*)down_w + rows_before * row_w
      : (const device uint8_t*)sdown_w;
  const device bfloat16_t* s = routed ? down_s + rows_before * row_g : sdown_s;
  const device bfloat16_t* b = routed ? down_b + rows_before * row_g : sdown_b;
  TqRows<bfloat16_t, C> rows;
  for (int c = 0; c < C; c++) {
    const int row = col0 + c;
    rows.w[c] = w + row * row_w;
    rows.s[c] = s + row * row_g;
    rows.b[c] = b + row * row_g;
  }
  thread float result[C] = {0};
  tq_fast<bfloat16_t, C>(rows, act + slot * p.inner, p.inner, simd_lid, result);
  for (int c = 0; c < C; c++) {
    result[c] = simd_sum(result[c]);
  }
  if (int(simd_lid) < C) {
    vals[slot * C + int(simd_lid)] =
        static_cast<float>(static_cast<bfloat16_t>(result[simd_lid]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid != 0 || int(simd_lid) >= C) {
    return;
  }
  const int c = int(simd_lid);
  float total = 0;
  for (int k = 0; k < TQ_TOP_K; k++) {
    const float prod = vals[k * C + c] * weight[k];
    const float term = prod + 0.0f;
    if (k == 0) {
      total = term;
    } else {
      total = term + total;
    }
  }
  const bfloat16_t routed_sum = static_cast<bfloat16_t>(total);
  const bfloat16_t shared = static_cast<bfloat16_t>(vals[TQ_TOP_K * C + c]);
  const bfloat16_t gated = share_both[pos] * shared;
  out[col0 + c] = routed_sum + gated;
}

// One decode position of a GatedDeltaNet layer in one dispatch, from the
// projections to the gated out-norm: `tachyon_gdn_pre` (conv, SiLU, q/k norm,
// gates), the packed recurrence (gdn_packed.metal) and `tachyon_gdn_out_norm`.
// One threadgroup is one value head. The phases hand their operands over in
// threadgroup memory instead of device memory, and each keeps the statements,
// lane layout and reduction tree of the kernel it replaces, so the outputs
// carry the bits of the three-dispatch chain. The two value heads that share
// a key head both compute its q/k; the first of them writes its conv state.
MLX_MTL_CONST int TQ_GDN_HEAD = 128;
MLX_MTL_CONST int TQ_GDN_DECODE_SG = 16;

struct TqGdnShared {
  bfloat16_t q[TQ_GDN_HEAD];
  bfloat16_t k[TQ_GDN_HEAD];
  bfloat16_t v[TQ_GDN_HEAD];
  bfloat16_t y[TQ_GDN_HEAD];
  float g;
  bfloat16_t beta;
};

METAL_FUNC void tq_gdn_conv4(
    const device bfloat16_t* qkv,
    const device bfloat16_t* conv_state,
    const device bfloat16_t* conv_w,
    device bfloat16_t* conv_next,
    constant TqGdn& p,
    int base,
    bool store_next,
    thread float* thread_x) {
  for (int i = 0; i < 4; i++) {
    const int at = base + i;
    const device bfloat16_t* taps = conv_w + at * p.conv_taps;
    bfloat16_t in[8];
    for (int t = 0; t < p.conv_taps - 1; ++t) {
      in[t] = conv_state[t * p.conv_dim + at];
    }
    in[p.conv_taps - 1] = qkv[at];
    float acc = 0.0;
    for (int t = 0; t < p.conv_taps; ++t) {
      acc += static_cast<float>(in[t]) * taps[t];
    }
    if (store_next) {
      for (int t = 1; t < p.conv_taps; ++t) {
        conv_next[(t - 1) * p.conv_dim + at] = in[t];
      }
    }
    const bfloat16_t conv = static_cast<bfloat16_t>(acc);
    const bfloat16_t act = conv * Sigmoid()(conv);
    thread_x[i] = act;
  }
}

[[kernel]] void tachyon_gdn_decode(
    const device bfloat16_t* qkv [[buffer(0)]],
    const device bfloat16_t* z [[buffer(1)]],
    const device bfloat16_t* b_raw [[buffer(2)]],
    const device bfloat16_t* a_raw [[buffer(3)]],
    const device bfloat16_t* conv_state [[buffer(4)]],
    const device bfloat16_t* conv_w [[buffer(5)]],
    const device bfloat16_t* dt_bias [[buffer(6)]],
    const device float* exp_a [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device bfloat16_t* norm_w [[buffer(9)]],
    device bfloat16_t* out [[buffer(10)]],
    device bfloat16_t* conv_next [[buffer(11)]],
    device float* state_out [[buffer(12)]],
    constant TqGdn& p [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int lanes_per_row = 4;
  constexpr int rows_per_simdgroup = SIMD_SIZE / lanes_per_row;
  constexpr int values_per_lane = TQ_GDN_HEAD / lanes_per_row;
  constexpr int partials_per_lane = values_per_lane / 4;
  constexpr int passes = TQ_GDN_HEAD / (rows_per_simdgroup * TQ_GDN_DECODE_SG);
  threadgroup TqGdnShared sh;

  const int hv = int(gid);
  const int group = p.heads / p.key_heads;
  const int hk = hv / group;
  const int lane_in_row = int(simd_lid) & (lanes_per_row - 1);
  const int row_in_simdgroup = int(simd_lid) / lanes_per_row;
  const size_t head_state = size_t(hv) * TQ_GDN_HEAD * TQ_GDN_HEAD;

  // The state does not depend on the prologue: issue its loads first.
  float state[passes][values_per_lane];
  for (int ps = 0; ps < passes; ++ps) {
    const int dv_idx =
        (int(simd_gid) + ps * TQ_GDN_DECODE_SG) * rows_per_simdgroup + row_in_simdgroup;
    const device float* i_state = state_in + head_state +
        size_t(dv_idx) * TQ_GDN_HEAD + lane_in_row * values_per_lane;
    for (int i = 0; i < values_per_lane; ++i) {
      state[ps][i] = static_cast<float>(i_state[i]);
    }
  }

  // The out-norm operands, for simdgroup 0's lanes.
  const int lid = int(simd_lid);
  const int at = hv * p.head_dim + lid * 4;
  bfloat16_t z_in[4];
  bfloat16_t w_in[4];
  for (int i = 0; i < 4; i++) {
    z_in[i] = z[at + i];
    w_in[i] = norm_w[lid * 4 + i];
  }

  // Prologue, `tachyon_gdn_pre`: simdgroup 0 the key head's q, 1 its k, 2
  // the value head's v, and one lane of 3 the gates.
  if (simd_gid < 3) {
    const bool is_v = simd_gid == 2;
    const int conv_head = is_v ? 2 * p.key_heads + hv
                               : int(simd_gid) * p.key_heads + hk;
    const int base = conv_head * p.head_dim + int(simd_lid) * 4;
    float thread_x[4];
    tq_gdn_conv4(
        qkv,
        conv_state,
        conv_w,
        conv_next,
        p,
        base,
        is_v || hv % group == 0,
        thread_x);
    if (is_v) {
      for (int i = 0; i < 4; i++) {
        sh.v[int(simd_lid) * 4 + i] = static_cast<bfloat16_t>(thread_x[i]);
      }
    } else {
      const uint axis_size = uint(p.head_dim);
      float acc = 0;
      for (int i = 0; i < 4; i++) {
        acc += thread_x[i] * thread_x[i];
      }
      acc = simd_sum(acc);
      const float inv = metal::precise::rsqrt(acc / axis_size + p.qk_eps);
      const bool is_q = simd_gid == 0;
      const bfloat16_t scale =
          static_cast<bfloat16_t>(is_q ? p.q_scale : p.k_scale);
      threadgroup bfloat16_t* qk = is_q ? sh.q : sh.k;
      for (int i = 0; i < 4; i++) {
        qk[int(simd_lid) * 4 + i] = static_cast<bfloat16_t>(thread_x[i] * inv) * scale;
      }
    }
  } else if (simd_gid == 3 && simd_lid == 0) {
    const int at = hv;
    sh.beta = Sigmoid()(b_raw[at]);
    const bfloat16_t xa = a_raw[at] + dt_bias[at];
    const bfloat16_t sp = tq_softplus(xa);
    const float scaled = static_cast<float>(sp) * exp_a[at];
    sh.g = Exp()(scaled * -1.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Recurrence, gdn_packed.metal: 4 lanes per value row, 8 rows a simdgroup.
  const threadgroup bfloat16_t* q_ = sh.q + lane_in_row * values_per_lane;
  const threadgroup bfloat16_t* k_ = sh.k + lane_in_row * values_per_lane;
  const float gt = sh.g;
  const float bt = static_cast<float>(sh.beta);
  for (int ps = 0; ps < passes; ++ps) {
    const int dv_idx =
        (int(simd_gid) + ps * TQ_GDN_DECODE_SG) * rows_per_simdgroup + row_in_simdgroup;
    thread float* st = state[ps];
    float part[partials_per_lane];
    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        int e = pb * 4 + i;
        st[e] = st[e] * gt;
        acc = fma(st[e], static_cast<float>(k_[e]), acc);
      }
      part[pb] = acc;
    }
    float kv_mem =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);

    auto delta = (static_cast<float>(sh.v[dv_idx]) - kv_mem) * bt;

    for (int pb = 0; pb < partials_per_lane; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        int e = pb * 4 + i;
        st[e] = fma(static_cast<float>(k_[e]), delta, st[e]);
        acc = fma(st[e], static_cast<float>(q_[e]), acc);
      }
      part[pb] = acc;
    }
    float y_row =
        ((part[0] + part[1]) + (part[2] + part[3])) +
        ((part[4] + part[5]) + (part[6] + part[7]));
    y_row += simd_shuffle_xor(y_row, 1);
    y_row += simd_shuffle_xor(y_row, 2);
    if (lane_in_row == 0) {
      sh.y[dv_idx] = static_cast<bfloat16_t>(y_row);
    }
    device float* o_state = state_out + head_state +
        size_t(dv_idx) * TQ_GDN_HEAD + lane_in_row * values_per_lane;
    for (int i = 0; i < values_per_lane; ++i) {
      o_state[i] = static_cast<float>(st[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Out-norm, `tachyon_gdn_out_norm` with `tq_rms_inv` on one simdgroup.
  if (simd_gid != 0) {
    return;
  }
  const uint axis_size = uint(p.head_dim);
  float thread_x[4];
  for (int i = 0; i < 4; i++) {
    thread_x[i] = sh.y[lid * 4 + i];
  }
  float acc = 0;
  for (int i = 0; i < 4; i++) {
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  acc = simd_sum(simd_lid == 0 ? acc : 0.0f);
  const float inv = metal::precise::rsqrt(acc / axis_size + p.eps);
  for (int i = 0; i < 4; i++) {
    const bfloat16_t normed =
        w_in[i] * static_cast<bfloat16_t>(thread_x[i] * inv);
    const float gate = z_in[i];
    const float sig = Sigmoid()(gate);
    const float act = p.silu_gate != 0 ? gate * sig : sig;
    out[at + i] = static_cast<bfloat16_t>(static_cast<float>(normed) * act);
  }
}
