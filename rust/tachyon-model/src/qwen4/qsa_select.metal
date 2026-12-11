// QSA decode block selection: one threadgroup per batch row turns the block
// scores of a one-position query into the indexer's `Selection` (`tok`,
// `valid`), replacing the `argpartition` chain of `Indexer::select`.
//
// The order contract is the reference's: `argpartition(-scores, k - 1)[:k]`
// on the GPU is MLX's stable merge sort, so the picks come by score
// descending, equal scores by block ascending, NaN after every number (and
// equal to each other), -0 equal to +0. Every score becomes a 32-bit key with
// that order (NaN lowest, 0 marks padding), and the picks are the first k of
// the candidates sorted by (key descending, block ascending), a total order,
// so any sorting network gives exactly the stable sort's prefix.
//
// The candidates are the keys at or above a bound `lo` with
// k <= count(key >= lo) <= QSA_CAP. The first bound is the k-th largest of
// the 1024 per-thread maxima (one simdgroup bit-searches it): those are k
// keys, so at least k keys reach it, and with the blocks striped over the
// threads few more do (about 1.4 k for independent scores). Above QSA_CAP the
// bound is bisected; when only exact ties at the k-th key remain above
// QSA_CAP, the ties enter in block order up to k picks.

#include <metal_stdlib>
using namespace metal;

struct QsaSelectParams {
  uint n;      // block scores per row
  uint k;      // blocks to pick, 1 <= k <= min(n, QSA_CAP)
  uint r;      // tokens per block
  uint kv_len; // visible keys; the own block is kv_len / r
};

constant constexpr uint QSA_THREADS = 1024;
// The most candidates the final sort holds (one per thread).
constant constexpr uint QSA_CAP = QSA_THREADS;
// Key of -inf: a pick with a key at or below it is masked (`best > -inf`).
constant constexpr uint QSA_KEY_NEG_INF = 0x007fffffu;
// Sort padding: after every real pick.
constant constexpr uint QSA_NO_BLOCK = 0xffffffffu;

METAL_FUNC uint qsa_key(float v) {
  if (isnan(v)) {
    return 1u;
  }
  // `+ 0.0f` turns -0 into +0 (the library is compiled without fast math).
  const uint u = as_type<uint>(v + 0.0f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

// Shared memory of one row's selection.
struct QsaShared {
  threadgroup uint* red; // [2 * 32 + 2] reductions, then two broadcasts
  threadgroup uint* key; // [2 * QSA_THREADS] sort exchange, candidates
  threadgroup uint* blk; // [2 * QSA_THREADS]
};

// Sum over the threadgroup of 32 simdgroups. Calls alternate `parity` so one
// barrier per call is enough.
METAL_FUNC uint qsa_sum(
    uint v,
    threadgroup uint* red,
    thread uint& parity,
    uint simd_gid,
    uint simd_lid) {
  threadgroup uint* buf = red + parity * 32;
  parity ^= 1;
  const uint s = simd_sum(v);
  if (simd_lid == 0) {
    buf[simd_gid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(buf[simd_lid]);
}

// Exclusive prefix sum over the threads in thread order, and the total.
METAL_FUNC uint qsa_scan(
    uint v,
    threadgroup uint* red,
    thread uint& parity,
    thread uint& total,
    uint simd_gid,
    uint simd_lid) {
  threadgroup uint* buf = red + parity * 32;
  parity ^= 1;
  const uint pre = simd_prefix_exclusive_sum(v);
  if (simd_lid == 31) {
    buf[simd_gid] = pre + v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint s = buf[simd_lid];
  total = simd_sum(s);
  return simd_shuffle(simd_prefix_exclusive_sum(s), ushort(simd_gid)) + pre;
}

// Whether pick (ka, ia) comes before (kb, ib).
METAL_FUNC bool qsa_before(uint ka, uint ia, uint kb, uint ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// Bitonic sort of one element per thread: afterwards thread i holds the
// i-th element of its `size` block, in `qsa_before` order (`WITH_BLK`) or by
// key descending. Strides below 32 exchange by shuffles; the others through
// `sh`, alternating halves (`flip`) so each needs one barrier.
template <bool WITH_BLK>
METAL_FUNC void qsa_bitonic(
    thread uint& key,
    thread uint& blk,
    uint size,
    QsaShared sh,
    thread uint& flip,
    uint lid) {
  for (uint span = 2; span <= size; span <<= 1) {
    for (uint stride = span >> 1; stride > 0; stride >>= 1) {
      uint ok;
      uint ob = 0;
      if (stride >= 32) {
        threadgroup uint* kk = sh.key + flip * QSA_THREADS;
        threadgroup uint* bb = sh.blk + flip * QSA_THREADS;
        flip ^= 1;
        kk[lid] = key;
        if (WITH_BLK) {
          bb[lid] = blk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ok = kk[lid ^ stride];
        if (WITH_BLK) {
          ob = bb[lid ^ stride];
        }
      } else {
        ok = simd_shuffle_xor(key, ushort(stride));
        if (WITH_BLK) {
          ob = simd_shuffle_xor(blk, ushort(stride));
        }
      }
      // The lower slot of an ascending pair keeps the earlier element.
      const bool first = ((lid & stride) == 0) == ((lid & span) == 0);
      const bool take = WITH_BLK
          ? (first ? qsa_before(ok, ob, key, blk) : qsa_before(key, blk, ok, ob))
          : (first ? ok > key : key > ok);
      if (take) {
        key = ok;
        blk = ob;
      }
    }
  }
}

// Key of block j * QSA_THREADS + lid, 0 past the row. With `STREAM` the keys
// are read again from `scores` instead of registers.
#define QSA_KEY_AT(j)                                           \
  (STREAM ? ((uint(j) * QSA_THREADS + lid) < n                  \
                 ? qsa_key(scores[uint(j) * QSA_THREADS + lid]) \
                 : 0u)                                          \
          : keys[(j) % (STREAM ? 1 : KPT)])

// The selection of batch row `row`: thread t holds blocks
// t, t + QSA_THREADS, ..., t + (KPT - 1) * QSA_THREADS.
template <int KPT, bool STREAM>
METAL_FUNC void qsa_select_row(
    const device float* scores,
    device int* tok,
    device int* valid,
    constant QsaSelectParams& p,
    QsaShared sh,
    uint row,
    uint lid,
    uint simd_gid,
    uint simd_lid) {
  const uint n = p.n;
  const uint k = p.k;
  scores += size_t(row) * n;

  uint keys[STREAM ? 1 : KPT];
  uint tmax = 0;
  _Pragma("clang loop unroll(full)") for (int j = 0; j < KPT; j++) {
    const uint at = uint(j) * QSA_THREADS + lid;
    const uint key = at < n ? qsa_key(scores[at]) : 0u;
    if (!STREAM) {
      keys[j % (STREAM ? 1 : KPT)] = key;
    }
    tmax = max(tmax, key);
  }

  uint parity = 0;
  uint flip = 0;
  // Invariant: count(key >= lo) = c_lo >= k > count(key >= hi).
  uint lo;
  uint c_lo;
  if (KPT == 1) {
    // Every real key is a candidate (n <= QSA_CAP).
    lo = 1;
    c_lo = n;
  } else {
    // One simdgroup finds the k-th largest thread maximum (32 per lane,
    // conflict-free reads) while the others wait.
    sh.key[lid] = tmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
      uint v[32];
      uint top = 0;
      _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; i++) {
        v[i] = sh.key[uint(i) * 32 + simd_lid];
        top = max(top, v[i]);
      }
      uint t = 0;
      for (int bit = 31; bit >= 0; bit--) {
        const uint cand = t | (1u << uint(bit));
        uint c = 0;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; i++) {
          c += uint(v[i] >= cand);
        }
        if (simd_sum(c) >= k) {
          t = cand;
        }
      }
      top = simd_max(top);
      if (simd_lid == 0) {
        sh.red[64] = t;
        sh.red[65] = top;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lo = sh.red[64];
    uint hi = sh.red[65] + 1; // at most +inf's key + 1
    uint c = 0;
    _Pragma("clang loop unroll(full)") for (int j = 0; j < KPT; j++) {
      c += uint(QSA_KEY_AT(j) >= lo);
    }
    c_lo = qsa_sum(c, sh.red, parity, simd_gid, simd_lid);
    while (c_lo > QSA_CAP && hi - lo > 1) {
      const uint mid = lo + (hi - lo) / 2;
      c = 0;
      _Pragma("clang loop unroll(full)") for (int j = 0; j < KPT; j++) {
        c += uint(QSA_KEY_AT(j) >= mid);
      }
      c = qsa_sum(c, sh.red, parity, simd_gid, simd_lid);
      if (c >= k) {
        lo = mid;
        c_lo = c;
      } else {
        hi = mid;
      }
    }
  }

  // Compact the candidates into the first half of the exchange buffers.
  // Past QSA_CAP, lo is the k-th key itself (hi = lo + 1): the keys above
  // it, then the first ones equal to it in block order (tile j, then thread).
  threadgroup uint* ck = sh.key;
  threadgroup uint* cb = sh.blk;
  const bool ties = c_lo > QSA_CAP;
  const uint from = ties ? lo + 1 : lo;
  uint c = 0;
  _Pragma("clang loop unroll(full)") for (int j = 0; j < KPT; j++) {
    c += uint(QSA_KEY_AT(j) >= from);
  }
  uint above;
  uint at = qsa_scan(c, sh.red, parity, above, simd_gid, simd_lid);
  _Pragma("clang loop unroll(full)") for (int j = 0; j < KPT; j++) {
    const uint key = QSA_KEY_AT(j);
    if (key >= from) {
      ck[at] = key;
      cb[at] = uint(j) * QSA_THREADS + lid;
      at++;
    }
  }
  uint m = above;
  if (ties) {
    const uint need = k - above;
    uint run = 0;
    _Pragma("clang loop unroll(full)") for (int j = 0; j < KPT; j++) {
      if (run < need) {
        const uint eq = uint(QSA_KEY_AT(j) == lo);
        uint total;
        const uint rank =
            run + qsa_scan(eq, sh.red, parity, total, simd_gid, simd_lid);
        if (eq != 0 && rank < need) {
          ck[above + rank] = lo;
          cb[above + rank] = uint(j) * QSA_THREADS + lid;
        }
        run += total;
      }
    }
    m = k;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint key = lid < m ? ck[lid] : 0u;
  uint blk = lid < m ? cb[lid] : QSA_NO_BLOCK;
  uint size = 1;
  while (size < m) {
    size <<= 1;
  }
  // The candidates sit in the half `flip` = 0 names: start on the other, so
  // no thread overwrites a candidate another has yet to read.
  flip = 1;
  qsa_bitonic<true>(key, blk, size, sh, flip, lid);

  // Thread i < k holds pick i: `tok = block * r + j` clamped to the last
  // key, `valid = picked && tok <= last` before the clamp. Thread 0 also
  // writes the own block.
  const uint r = p.r;
  const uint picks = (k + 1) * r;
  const int last = int(p.kv_len) - 1;
  tok += size_t(row) * picks;
  valid += size_t(row) * picks;
  if (lid < k) {
    const bool picked = key > QSA_KEY_NEG_INF;
    for (uint j = 0; j < r; j++) {
      const int t = int(blk) * int(r) + int(j);
      tok[lid * r + j] = min(t, last);
      valid[lid * r + j] = (picked && t <= last) ? 1 : 0;
    }
  }
  if (lid == 0) {
    const int own = int(p.kv_len / r);
    for (uint j = 0; j < r; j++) {
      const int t = own * int(r) + int(j);
      tok[k * r + j] = min(t, last);
      valid[k * r + j] = t <= last ? 1 : 0;
    }
  }
}

#define QSA_SHARED_DECL                      \
  threadgroup uint qsa_red[2 * 32 + 2];      \
  threadgroup uint qsa_keys[2 * QSA_THREADS]; \
  threadgroup uint qsa_blks[2 * QSA_THREADS]; \
  const QsaShared sh{qsa_red, qsa_keys, qsa_blks};

template <int KPT, bool STREAM>
[[kernel, max_total_threads_per_threadgroup(QSA_THREADS)]] void
tachyon_qsa_decode_select(
    const device float* scores [[buffer(0)]],
    device int* tok [[buffer(1)]],
    device int* valid [[buffer(2)]],
    constant QsaSelectParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  QSA_SHARED_DECL
  qsa_select_row<KPT, STREAM>(
      scores, tok, valid, p, sh, tgid.y, lid, simd_gid, simd_lid);
}

#define QSA_INSTANTIATE(KPT, STREAM)                                  \
  template [[host_name("tachyon_qsa_decode_select_" #KPT)]] [[kernel]] \
  decltype(tachyon_qsa_decode_select<KPT, STREAM>)                    \
      tachyon_qsa_decode_select<KPT, STREAM>;

QSA_INSTANTIATE(1, false)
QSA_INSTANTIATE(2, false)
QSA_INSTANTIATE(4, false)
QSA_INSTANTIATE(8, false)
QSA_INSTANTIATE(16, false)
QSA_INSTANTIATE(32, false)
QSA_INSTANTIATE(64, true)
