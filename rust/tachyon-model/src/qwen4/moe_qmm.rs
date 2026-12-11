//! The sorted expert gather with short row tiles.
//!
//! With `sorted_indices=True`, at least 16 routed rows and at least 4 rows per
//! expert on average, MLX 0.32 runs `affine_gather_qmm_rhs`: a binary search
//! gives each expert's first row (`gather_mm_offsets`), and `schedule_row_tile`
//! cuts every expert's rows into 16-row MMA tiles. A 192-position prefill
//! chunk routes about 6 rows to each of 256 experts, so most of that MMA work
//! is padding. An output row of the steel `BlockMMA` depends only on its own
//! input row and the fixed 8x8 fragment order over K, never on the other rows
//! of its tile, so a tile whose expert has at most 8 rows left runs the same
//! code with `BM = 8` and gives MLX's bits. Every other tile, the grid and the
//! schedule are MLX's own. A check on first use compares the kernel with MLX
//! on the model's shapes and turns this path off if the linked MLX rounds
//! differently (its NAX kernels on newer GPUs, for example).
//! `TACHYON_MOE_SHORT_TILE=0` turns it off as well.

use std::cell::OnceCell;

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_QMM, MathMode, MetalOutput, MlxArray};

use super::weights::QuantLinear;

type R<T> = Result<T, Error>;

const LIBRARY: &str = "tachyon_qwen4_moe_qmm";

const KERNELS: &str = r#"
struct TqGather {
  int M;
  int N;
  int K;
  int E;
};

template <const int BM, const int BK>
METAL_FUNC void tq_gather_tile(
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
  constexpr int BN = 32;
  constexpr int WM = 1;
  constexpr int WN = 2;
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

#define TQ_GATHER(name, SCHED, SHORT, BK)                                    \
  [[kernel]] void name(                                                      \
      const device bfloat16_t* x [[buffer(0)]],                              \
      const device uint32_t* w [[buffer(1)]],                                \
      const device bfloat16_t* scales [[buffer(2)]],                         \
      const device bfloat16_t* biases [[buffer(3)]],                         \
      const device int32_t* offsets [[buffer(4)]],                           \
      device bfloat16_t* y [[buffer(5)]],                                    \
      constant TqGather& p [[buffer(6)]],                                    \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    threadgroup bfloat16_t Xs[16 * (BK + 8)];                                \
    threadgroup bfloat16_t Ws[32 * (BK + 8)];                                \
    int y_row;                                                               \
    int group;                                                               \
    short tgp_bm;                                                            \
    if (!schedule_row_tile<SCHED>(                                           \
            offsets, p.E, p.M, tid.y, simd_lid, y_row, group, tgp_bm)) {     \
      return;                                                                \
    }                                                                        \
    if (SCHED == 8 || (SHORT && tgp_bm <= 8)) {                              \
      tq_gather_tile<8, BK>(x, w, scales, biases, y, Xs, Ws, p.N, p.K,       \
          y_row, group, tgp_bm, tid, simd_gid, simd_lid);                    \
    } else {                                                                 \
      tq_gather_tile<16, BK>(x, w, scales, biases, y, Xs, Ws, p.N, p.K,      \
          y_row, group, tgp_bm, tid, simd_gid, simd_lid);                    \
    }                                                                        \
  }

TQ_GATHER(tq_gather_mixed, 16, true, 32)
TQ_GATHER(tq_gather_8, 8, true, 32)
TQ_GATHER(tq_gather_16, 16, false, 32)

[[kernel]] void tq_gather_offsets(
    const device uint32_t* indices [[buffer(0)]],
    device int32_t* offsets [[buffer(1)]],
    constant TqGather& p [[buffer(2)]],
    uint g [[thread_position_in_grid]]) {
  if (int(g) >= p.E) {
    return;
  }
  int lo = 0;
  int hi = p.M;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (indices[mid] < g) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  offsets[g] = lo;
}
"#;

/// How the expert rows are cut into MMA tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tiles {
    /// MLX's 16-row schedule; a tile with at most 8 rows runs `BM = 8`.
    Mixed,
    /// 8-row tiles everywhere (slower from 384 positions on: an expert
    /// with 9..16 rows dequantizes its weights twice).
    #[cfg(test)]
    Eight,
    /// MLX's own kernel: 16-row tiles everywhere.
    #[cfg(test)]
    Sixteen,
}

impl Tiles {
    fn sched(self) -> usize {
        match self {
            #[cfg(test)]
            Tiles::Eight => 8,
            _ => 16,
        }
    }
}

/// Borrowed expert weights `[experts, N, K]` of a [`QuantLinear`] or of the
/// fused gate/up matrix.
pub(crate) struct Quant<'a> {
    pub weight: &'a MlxArray,
    pub scales: &'a MlxArray,
    pub biases: Option<&'a MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: &'a str,
}

impl<'a> From<&'a QuantLinear> for Quant<'a> {
    fn from(l: &'a QuantLinear) -> Self {
        Self {
            weight: &l.weight,
            scales: &l.scales,
            biases: l.biases.as_ref(),
            group_size: l.group_size,
            bits: l.bits,
            mode: &l.mode,
        }
    }
}

/// Each expert's first row in a sorted gather, shared by its gate, up and
/// down products.
pub(crate) struct SortedGather {
    /// `[experts]` int32: the first row routed to each expert.
    pub(super) offsets: MlxArray,
    /// The indices' shape, the gather's batch shape.
    pub(super) shape: Vec<usize>,
    pub(super) rows: usize,
    pub(super) experts: usize,
    /// The tile list of `moe_sorted` (one per gather, shared by its products).
    pub(super) tiles: std::cell::RefCell<Option<(&'static str, MlxArray)>>,
}

pub(super) struct MoeQmm {
    mixed: FusedKernel,
    #[cfg(test)]
    eight: FusedKernel,
    #[cfg(test)]
    sixteen: FusedKernel,
    offsets: FusedKernel,
    /// The first-use check found MLX's bits.
    pub(super) exact: bool,
}

/// Whether MLX 0.32's `GatherQMM::eval_gpu` takes `gather_qmm_rhs` for a
/// `sorted_indices=True` gather of `rows` rows (`B`, with `M = 1`) over
/// `experts` experts: `M == 1 && B >= 16 && right_sorted && B / E >= 4`.
pub(crate) fn mlx_runs_rhs(rows: usize, experts: usize) -> bool {
    experts > 0 && rows >= 16 && rows / experts >= 4
}

pub(super) fn params(m: usize, n: usize, k: usize, e: usize) -> Vec<u8> {
    [m, n, k, e]
        .iter()
        .flat_map(|&v| (v as i32).to_le_bytes())
        .collect()
}

impl MoeQmm {
    fn new() -> R<Self> {
        let source = format!("{METAL_QMM}\n{KERNELS}");
        let kernel = |name: &str| tachyon_mlx::fused_kernel(LIBRARY, &source, name, MathMode::Safe);
        let mut q = Self {
            mixed: kernel("tq_gather_mixed")?,
            #[cfg(test)]
            eight: kernel("tq_gather_8")?,
            #[cfg(test)]
            sixteen: kernel("tq_gather_16")?,
            offsets: kernel("tq_gather_offsets")?,
            exact: true,
        };
        q.exact = q.matches_mlx()?;
        if !q.exact {
            eprintln!(
                "tachyon: short-tile MoE gather differs from MLX here; using MLX's gather_qmm"
            );
        }
        Ok(q)
    }

    /// Both model shapes (gate/up `512 x 2048`, down `2048 x 512`) over 8
    /// experts: full, short and 9..15-row tiles and an empty expert, once at
    /// exactly 4 rows per expert, the lowest count MLX sends to
    /// `gather_qmm_rhs` (if a newer MLX raised that bound, its `gather_qmv`
    /// bits differ here and the check fails).
    fn matches_mlx(&self) -> R<bool> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for counts in [[0usize, 1, 7, 8, 9, 1, 4, 2], [0, 1, 7, 8, 9, 16, 17, 23]] {
            for (n, k) in [(512usize, 2048usize), (2048, 512)] {
                let case = Case::new(&mut seed, counts.len(), n, k, &counts)?;
                let want = mlx_gather(&case.w, &case.x, &case.idx, true)?;
                let rows = self.prepare_rows(&case.idx, counts.len())?;
                let Some(got) = self.run(&(&case.w).into(), &rows, &case.x, Tiles::Mixed)? else {
                    return Ok(false);
                };
                if !bits_equal(&got, &want)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn prepare_rows(&self, idx: &MlxArray, experts: usize) -> R<SortedGather> {
        let shape = idx.shape();
        let rows: usize = shape.iter().product();
        let idx = idx.contiguous()?;
        let offsets = self
            .offsets
            .launch(
                &[&idx],
                &[MetalOutput {
                    shape: vec![experts],
                    dtype: DType::I32,
                }],
                &params(rows, 0, 0, experts),
                [experts as u32, 1, 1],
                [experts.min(256) as u32, 1, 1],
            )?
            .remove(0);
        Ok(SortedGather {
            offsets,
            shape,
            rows,
            experts,
            tiles: Default::default(),
        })
    }

    fn run(&self, l: &Quant, g: &SortedGather, x: &MlxArray, tiles: Tiles) -> R<Option<MlxArray>> {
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
        if n % 32 != 0
            || k % 64 != 0
            || s_shape != [e, n, k / 64]
            || biases.shape() != s_shape
            || l.scales.dtype() != "bfloat16"
            || biases.dtype() != "bfloat16"
        {
            return Ok(None);
        }
        // `x` is `[..indices shape, 1, K]`: one row per routed row, MLX's
        // `M == 1` with nothing left to broadcast.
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
        let sched = tiles.sched();
        let tiles_y = m.min(m.div_ceil(sched) + e - 1);
        let kernel = match tiles {
            Tiles::Mixed => &self.mixed,
            #[cfg(test)]
            Tiles::Eight => &self.eight,
            #[cfg(test)]
            Tiles::Sixteen => &self.sixteen,
        };
        let x = x.contiguous()?;
        let mut out_shape = shape.clone();
        out_shape[rank - 1] = n;
        #[cfg(test)]
        LAUNCHES.with(|c| c.set(c.get() + 1));
        let mut out = kernel.launch(
            &[&x, l.weight, l.scales, biases, &g.offsets],
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::BF16,
            }],
            &params(m, n, k, e),
            [(n / 32 * 64) as u32, tiles_y as u32, 1],
            [64, 1, 1],
        )?;
        Ok(Some(out.remove(0)))
    }
}

/// Synthetic weights and sorted routing (the check and the tests).
pub(super) struct Case {
    pub(super) w: QuantLinear,
    pub(super) x: MlxArray,
    pub(super) idx: MlxArray,
}

pub(super) fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 32
}

pub(super) fn uniform_bf16(seed: &mut u64, shape: &[usize], lo: f32, hi: f32) -> R<MlxArray> {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n)
        .map(|_| lo + (hi - lo) * (next(seed) as f32 / u32::MAX as f32))
        .collect();
    MlxArray::from_f32(shape, &vals)?.astype(DType::BF16)
}

/// Random 4-bit affine expert weights `[e, n, k]` (packed, group 64).
pub(super) fn random_experts(seed: &mut u64, e: usize, n: usize, k: usize) -> R<QuantLinear> {
    let words = e * n * k / 8;
    let mut bytes = Vec::with_capacity(words * 4);
    for _ in 0..words {
        bytes.extend_from_slice(&(next(seed) as u32).to_le_bytes());
    }
    let weight = MlxArray::from_bytes(&[e, n, k / 8], DType::U32, &bytes)?;
    let scales = uniform_bf16(seed, &[e, n, k / 64], 0.002, 0.02)?;
    let biases = uniform_bf16(seed, &[e, n, k / 64], -0.1, 0.1)?;
    Ok(QuantLinear {
        weight,
        scales,
        biases: Some(biases),
        group_size: 64,
        bits: 4,
        mode: "affine".into(),
    })
}

impl Case {
    /// Expert `i` gets `counts[i]` rows, in expert order: `idx` is `[rows]`
    /// and `x` is `[rows, 1, k]`.
    pub(super) fn new(seed: &mut u64, e: usize, n: usize, k: usize, counts: &[usize]) -> R<Self> {
        let ids: Vec<u32> = counts
            .iter()
            .enumerate()
            .flat_map(|(i, &c)| std::iter::repeat_n(i as u32, c))
            .collect();
        Self::from_ids(seed, e, n, k, &ids, &[ids.len()])
    }

    /// Sorted expert ids `ids` shaped `shape`; `x` is `[..shape, 1, k]`.
    pub(super) fn from_ids(
        seed: &mut u64,
        e: usize,
        n: usize,
        k: usize,
        ids: &[u32],
        shape: &[usize],
    ) -> R<Self> {
        let w = random_experts(seed, e, n, k)?;
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx = MlxArray::from_bytes(shape, DType::U32, &bytes)?;
        let mut x_shape = shape.to_vec();
        x_shape.extend([1, k]);
        let x = uniform_bf16(seed, &x_shape, -2.0, 2.0)?;
        Ok(Self { w, x, idx })
    }
}

pub(super) fn mlx_gather(w: &QuantLinear, x: &MlxArray, idx: &MlxArray, sorted: bool) -> R<MlxArray> {
    tachyon_mlx::gather_qmm(
        x,
        &w.weight,
        &w.scales,
        w.biases.as_ref(),
        Some(idx),
        true,
        w.group_size,
        w.bits,
        &w.mode,
        sorted,
    )
}

pub(super) fn bits_equal(a: &MlxArray, b: &MlxArray) -> R<bool> {
    if a.shape() != b.shape() {
        return Ok(false);
    }
    let (a, b) = (
        a.astype(DType::F32)?.to_vec_f32()?,
        b.astype(DType::F32)?.to_vec_f32()?,
    );
    Ok(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()))
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::fused::enabled()
        && *ON.get_or_init(|| std::env::var("TACHYON_MOE_SHORT_TILE").map_or(true, |v| v != "0"))
}

thread_local! {
    /// `None` when the kernels did not build: MLX's gather runs everything.
    static SHARED: OnceCell<Option<MoeQmm>> = const { OnceCell::new() };
}

#[cfg(test)]
thread_local! {
    /// Short-tile launches on this thread.
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn with_shared<T>(f: impl FnOnce(Option<&MoeQmm>) -> R<T>) -> R<T> {
    SHARED.with(|cell| {
        let q = cell.get_or_init(|| match MoeQmm::new() {
            Ok(q) => Some(q),
            Err(err) => {
                eprintln!(
                    "tachyon: short-tile MoE gather unavailable ({err}); using MLX's gather_qmm"
                );
                None
            }
        });
        f(q.as_ref())
    })
}

/// Compile the kernels and run the first-use check now, not on a request.
pub(crate) fn warm() {
    if enabled() {
        let _ = with_shared(|_| Ok(()));
    }
}

/// The expert offsets for a sorted gather by `idx` over `experts` experts,
/// when MLX would run `gather_qmm_rhs` for it and the short-tile kernel
/// reproduces it; `None` leaves every product to MLX.
pub(crate) fn prepare(idx: &MlxArray, experts: usize) -> R<Option<SortedGather>> {
    if !enabled() || !matches!(idx.dtype().as_str(), "uint32" | "int32") {
        return Ok(None);
    }
    let rows: usize = idx.shape().iter().product();
    if !mlx_runs_rhs(rows, experts) || rows > i32::MAX as usize {
        return Ok(None);
    }
    super::moe_sorted::dump_routes(idx, experts);
    with_shared(|q| match q {
        Some(q) if q.exact => q.prepare_rows(idx, experts).map(Some),
        _ => Ok(None),
    })
}

/// The production short-tile kernel, bypassing `TACHYON_MOE_SORTED` (probes).
#[cfg(test)]
pub(super) fn forward_default(l: &Quant, x: &MlxArray, g: &SortedGather) -> R<Option<MlxArray>> {
    with_shared(|q| match q {
        Some(q) if q.exact => q.run(l, g, x, Tiles::Mixed),
        _ => Ok(None),
    })
}

/// `gather_qmm(x, l, rhs_indices=idx, transpose=True, sorted_indices=True)`
/// for the indices `g` was prepared from, with MLX's bits; `None` when the
/// shapes or quantization are not the ones the kernel covers.
pub(crate) fn forward(l: &Quant, x: &MlxArray, g: &SortedGather) -> R<Option<MlxArray>> {
    with_shared(|q| match q {
        Some(q) if q.exact => {
            if let Some(v) = super::moe_sorted::active() {
                match super::moe_sorted::forward(v, q, l, g, x) {
                    Ok(Some(y)) => return Ok(Some(y)),
                    Ok(None) => {}
                    Err(err) => {
                        eprintln!("tachyon: TACHYON_MOE_SORTED kernel failed ({err}); using the short-tile gather");
                        super::moe_sorted::set_variant(None);
                    }
                }
            }
            q.run(l, g, x, Tiles::Mixed)
        }
        _ => Ok(None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernels<T>(f: impl FnOnce(&MoeQmm) -> T) -> T {
        with_shared(|q| Ok(f(q.expect("kernels build")))).unwrap()
    }

    fn diff(a: &MlxArray, b: &MlxArray) -> (usize, f32) {
        assert_eq!(a.shape(), b.shape());
        let (a, b) = (
            a.astype(DType::F32).unwrap().to_vec_f32().unwrap(),
            b.astype(DType::F32).unwrap().to_vec_f32().unwrap(),
        );
        let (mut bad, mut max) = (0usize, 0f32);
        for (x, y) in a.iter().zip(&b) {
            if x.to_bits() != y.to_bits() {
                bad += 1;
                max = max.max((x - y).abs());
            }
        }
        (bad, max)
    }

    /// Every tiling against MLX's sorted gather, bit for bit.
    fn check_all(q: &MoeQmm, w: &QuantLinear, x: &MlxArray, idx: &MlxArray, e: usize, label: &str) {
        let want = mlx_gather(w, x, idx, true).unwrap();
        let g = q.prepare_rows(idx, e).unwrap();
        for tiles in [Tiles::Mixed, Tiles::Eight, Tiles::Sixteen] {
            let got = q
                .run(&w.into(), &g, x, tiles)
                .unwrap()
                .expect("covered shape");
            let (bad, max) = diff(&got, &want);
            assert_eq!(
                bad, 0,
                "{label} {tiles:?}: {bad} mismatches, max_abs {max:e}"
            );
        }
    }

    /// Top-8 of `e` experts for each of `s` positions, sorted like
    /// `sort_routed_rows`; `skew` routes most picks to a few hot experts.
    fn routed_ids(seed: &mut u64, s: usize, e: usize, top_k: usize, skew: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(s * top_k);
        for _ in 0..s {
            let mut picked: Vec<u32> = Vec::with_capacity(top_k);
            while picked.len() < top_k {
                let r = next(seed) as usize;
                let id = if skew && r % 4 != 0 {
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

    #[test]
    fn short_tile_gather_matches_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        kernels(|q| assert!(q.exact, "first-use check failed"));
    }

    #[test]
    fn dispatch_rule_matches_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        assert!(mlx_runs_rhs(1024, 256));
        assert!(mlx_runs_rhs(1536, 256));
        assert!(mlx_runs_rhs(8192, 256));
        assert!(!mlx_runs_rhs(1023, 256));
        assert!(!mlx_runs_rhs(768, 256));
        assert!(!mlx_runs_rhs(15, 2));
        assert!(mlx_runs_rhs(16, 4));
    }

    /// Experts with 0, 1, 7, 8, 9, 15, 16, 17, 24, 25, 33 rows, at both model
    /// shapes; every tiling is MLX's bits.
    #[test]
    fn edge_row_counts_match_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let counts = [0usize, 1, 7, 8, 9, 15, 16, 17, 24, 25, 33, 0, 2, 4];
        let mut seed = 0x1234_5678_9abc_def1u64;
        kernels(|q| {
            for (n, k) in [(512usize, 2048usize), (2048, 512)] {
                let case = Case::new(&mut seed, counts.len(), n, k, &counts).unwrap();
                let label = format!("edges N={n} K={k}");
                check_all(q, &case.w, &case.x, &case.idx, counts.len(), &label);
            }
        });
    }

    /// 256 experts at the real shapes: uniform top-8 routing at 128, 192, 384
    /// and 1024 positions, and skewed routing at 192.
    #[test]
    fn routed_distributions_match_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let (e, top_k) = (256usize, 8usize);
        let mut seed = 0x0bad_cafe_f00d_0001u64;
        kernels(|q| {
            for (n, k) in [(512usize, 2048usize), (2048, 512)] {
                let w = random_experts(&mut seed, e, n, k).unwrap();
                for (s, skew) in [
                    (128, false),
                    (192, false),
                    (384, false),
                    (1024, false),
                    (192, true),
                ] {
                    let ids = routed_ids(&mut seed, s, e, top_k, skew);
                    let shape = [1, s, top_k];
                    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let idx = MlxArray::from_bytes(&shape, DType::U32, &bytes).unwrap();
                    let x = uniform_bf16(&mut seed, &[1, s, top_k, 1, k], -2.0, 2.0).unwrap();
                    check_all(
                        q,
                        &w,
                        &x,
                        &idx,
                        e,
                        &format!("N={n} K={k} s={s} skew={skew}"),
                    );
                    let g = prepare(&idx, e).unwrap().expect("rhs path");
                    let got = forward(&(&w).into(), &x, &g).unwrap().expect("covered");
                    assert_eq!(diff(&got, &mlx_gather(&w, &x, &idx, true).unwrap()).0, 0);
                }
            }
        });
    }

    /// Which kernel MLX runs: below `4 * experts` rows the sorted gather has
    /// the per-row `gather_qmv` bits (equal to the unsorted gather), from
    /// there on it has the MMA bits (equal to the 16-row replica, not to qmv).
    #[test]
    fn mlx_sorted_gather_switches_to_mma_at_4_rows_per_expert() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let (e, top_k, n, k) = (256usize, 8usize, 512usize, 2048usize);
        let mut seed = 0x7777_1111_2222_3333u64;
        kernels(|q| {
            let w = random_experts(&mut seed, e, n, k).unwrap();
            for s in [96usize, 127, 128, 192, 1024] {
                let ids = routed_ids(&mut seed, s, e, top_k, false);
                let shape = [1, s, top_k];
                let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                let idx = MlxArray::from_bytes(&shape, DType::U32, &bytes).unwrap();
                let x = uniform_bf16(&mut seed, &[1, s, top_k, 1, k], -2.0, 2.0).unwrap();
                let sorted = mlx_gather(&w, &x, &idx, true).unwrap();
                let unsorted = mlx_gather(&w, &x, &idx, false).unwrap();
                let g = q.prepare_rows(&idx, e).unwrap();
                let replica = q
                    .run(&(&w).into(), &g, &x, Tiles::Sixteen)
                    .unwrap()
                    .unwrap();
                let (vs_qmv, _) = diff(&sorted, &unsorted);
                let (vs_mma, _) = diff(&sorted, &replica);
                let rows = s * top_k;
                eprintln!(
                    "rows={rows} rhs={} sorted_vs_qmv={vs_qmv} sorted_vs_rhs16={vs_mma} of {}",
                    mlx_runs_rhs(rows, e),
                    rows * n
                );
                if mlx_runs_rhs(rows, e) {
                    assert_eq!(vs_mma, 0, "rows={rows}: MLX is not gather_qmm_rhs");
                    assert!(vs_qmv > 0, "rows={rows}: MMA and qmv bits coincide");
                } else {
                    assert_eq!(vs_qmv, 0, "rows={rows}: MLX is not gather_qmv");
                }
            }
        });
    }

    /// `SwitchGlu::forward_rows` on the sorted path, with separate and fused
    /// gate/up, against the same chain of MLX sorted gathers.
    #[test]
    fn switch_glu_sorted_rows_match_mlx_chain() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use super::super::layers::{SwitchGlu, SwitchLinear};
        use super::super::moe::{RouterPolicy, sort_routed_rows};
        use super::super::ops::reshape;
        if std::env::var("TACHYON_SORTED_QMM").is_ok_and(|v| v == "0") {
            return;
        }
        let (e, d, h, top_k, s) = (16usize, 2048usize, 512usize, 8usize, 24usize);
        let mut seed = 0x0123_4567_89ab_cdefu64;
        let mut lin = |n, k| SwitchLinear {
            w: random_experts(&mut seed, e, n, k).unwrap(),
            hidden: h,
        };
        let glu = SwitchGlu::new(lin(h, d), lin(h, d), lin(d, h));
        let mut seed = 0xfeed_beef_0000_0001u64;
        let x = uniform_bf16(&mut seed, &[1, s, d], -2.0, 2.0).unwrap();
        let mut ids = Vec::with_capacity(s * top_k);
        for _ in 0..s {
            let mut picked: Vec<u32> = Vec::new();
            while picked.len() < top_k {
                let id = (next(&mut seed) as usize % e) as u32;
                if !picked.contains(&id) {
                    picked.push(id);
                }
            }
            ids.extend(picked);
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx = MlxArray::from_bytes(&[1, s, top_k], DType::U32, &bytes).unwrap();

        let sorted = sort_routed_rows(&idx, 1, s, top_k).unwrap();
        let source = sorted.order.floor_divide_scalar(top_k as f32).unwrap();
        let rows = reshape(&x, &[s, 1, d]).unwrap().take(&source, 0).unwrap();
        let x_in = reshape(&rows, &[1, s, top_k, 1, d]).unwrap();
        let gate = mlx_gather(&glu.gate.w, &x_in, &sorted.indices, true).unwrap();
        let up = mlx_gather(&glu.up.w, &x_in, &sorted.indices, true).unwrap();
        let act = gate.silu().unwrap().multiply(&up).unwrap();
        let want = mlx_gather(&glu.down.w, &act, &sorted.indices, true).unwrap();

        kernels(|q| assert!(q.exact));
        for fuse_gate_up in [false, true] {
            let policy = RouterPolicy {
                fuse_gate_up,
                sort_rows: true,
                ..RouterPolicy::parity()
            };
            let before = LAUNCHES.with(|c| c.get());
            let (got, _) = glu.forward_rows(&x, &idx, 1, s, top_k, &policy).unwrap();
            tachyon_mlx::eval(std::slice::from_ref(&got)).unwrap();
            let launched = LAUNCHES.with(|c| c.get()) - before;
            let expect = if fuse_gate_up { 2 } else { 3 };
            assert_eq!(launched, expect, "fuse={fuse_gate_up}: short-tile launches");
            let (bad, max) = diff(&got, &want);
            assert_eq!(
                bad, 0,
                "fuse={fuse_gate_up}: {bad} mismatches, max_abs {max:e}"
            );
        }
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// MLX vs the short-tile kernels on one real-shape layer (256 experts),
    /// median of 12 timed reps of 4 products each. GPU-heavy, so ignored:
    /// `cargo test --release -p tachyon-model moe_qmm::tests::timing_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing probe"]
    fn timing_probe() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use std::time::Instant;
        let (e, top_k) = (256usize, 8usize);
        let reps = 15;
        let per = 8;
        let mut seed = 0x5eed_0000_0000_0042u64;
        kernels(|q| {
            for (name, n, k) in [("gate/up", 512usize, 2048usize), ("down", 2048, 512)] {
                let w = random_experts(&mut seed, e, n, k).unwrap();
                for s in [192usize, 384, 768, 1024] {
                    let ids = routed_ids(&mut seed, s, e, top_k, false);
                    let shape = [1, s, top_k];
                    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let idx = MlxArray::from_bytes(&shape, DType::U32, &bytes).unwrap();
                    let x = uniform_bf16(&mut seed, &[1, s, top_k, 1, k], -2.0, 2.0).unwrap();
                    tachyon_mlx::eval(&[idx.try_clone().unwrap(), x.try_clone().unwrap()]).unwrap();
                    let rows = s * top_k;
                    let flops = 2.0 * rows as f64 * n as f64 * k as f64;
                    let mut line = format!("{name} N={n} K={k} s={s} rows={rows}:");
                    let variants: [(&str, Option<Tiles>); 4] = [
                        ("mlx", None),
                        ("rep16", Some(Tiles::Sixteen)),
                        ("mixed", Some(Tiles::Mixed)),
                        ("bm8", Some(Tiles::Eight)),
                    ];
                    // Variants interleave within a rep (rotating order) so a
                    // neighbour's GPU load hits them alike.
                    let mut times = vec![Vec::new(); variants.len()];
                    for rep in 0..reps + 3 {
                        for j in 0..variants.len() {
                            let v = (rep + j) % variants.len();
                            let tiles = variants[v].1;
                            let t = Instant::now();
                            let mut outs = Vec::new();
                            for _ in 0..per {
                                outs.push(match tiles {
                                    None => mlx_gather(&w, &x, &idx, true).unwrap(),
                                    Some(tiles) => {
                                        let g = q.prepare_rows(&idx, e).unwrap();
                                        q.run(&(&w).into(), &g, &x, tiles).unwrap().unwrap()
                                    }
                                });
                            }
                            tachyon_mlx::eval(&outs).unwrap();
                            if rep >= 3 {
                                times[v].push(t.elapsed().as_secs_f64() / per as f64);
                            }
                        }
                    }
                    for ((label, _), t) in variants.iter().zip(times) {
                        let min = t.iter().cloned().fold(f64::INFINITY, f64::min) * 1e3;
                        let ms = median(t) * 1e3;
                        line.push_str(&format!(
                            " {label}={ms:.3}ms(min {min:.3})/{:.2}TF",
                            flops / (ms * 1e-3) / 1e12
                        ));
                    }
                    eprintln!("{line}");
                }
            }
        });
    }
}
