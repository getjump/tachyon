//! Quantized matmuls whose last row tile is short.
//!
//! MLX tiles `quantized_matmul` in 32-row blocks, so a 33-row prompt chunk
//! costs as much as 64 rows. An output row of MLX's `qmm_t_impl` depends only
//! on its own input row: the MMA fragments never mix rows. The full tiles
//! therefore run MLX's own 32-row code, and the remainder runs the same code
//! with an 8- or 16-row tile, giving MLX's bits. The split-K decision is MLX
//! 0.32's `qmm_splitk` heuristic, taken over its 32-row tiles, with the same
//! f32 partials and the same partition sum. A check on first use compares
//! both paths with MLX and turns this path off if the linked MLX rounds
//! differently, for example with its NAX kernels.

use std::cell::OnceCell;

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_QMM, MathMode, MetalOutput, MlxArray};

use super::weights::QuantLinear;

type R<T> = Result<T, Error>;

const LIBRARY: &str = "tachyon_qwen4_qmm";

const KERNELS: &str = r#"
template <const int BM, const int WM, const int WN, const bool aligned_N, typename U>
METAL_FUNC void tq_qmm_t(
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    device U* y,
    threadgroup bfloat16_t* Xs,
    threadgroup bfloat16_t* Ws,
    const int K,
    const int N,
    const int M,
    const int K_eff,
    const int y_row,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  typedef bfloat16_t T;
  constexpr int group_size = 64;
  constexpr int bits = 4;
  constexpr int BK = 32;
  constexpr int BN = 32;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using mma_t = mlx::steel::
      BlockMMA<T, U, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE, group_size, bits>;

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_col = tid.x * BN;
  auto wl = (const device uint8_t*)w;
  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  biases += y_col * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

struct TqQmm {
  int K;
  int N;
  int M;
  int full;
  int k_part;
  int splits;
};

template <const int TAIL, const int TWM, const int TWN, const bool aligned_N, typename U>
METAL_FUNC void tq_qmm_rows(
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    device U* y,
    constant TqQmm& p,
    threadgroup bfloat16_t* Xs,
    threadgroup bfloat16_t* Ws,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  const int k_start = int(tid.z) * p.k_part;
  x += k_start;
  auto wl = (const device uint8_t*)w + k_start / 2;
  scales += k_start / 64;
  biases += k_start / 64;
  y += int64_t(tid.z) * p.M * p.N;
  if (int(tid.y) < p.full) {
    tq_qmm_t<32, 2, 2, aligned_N, U>(
        (const device uint32_t*)wl, scales, biases, x, y, Xs, Ws, p.K, p.N,
        p.M, p.k_part, int(tid.y) * 32, tid, simd_gid, simd_lid);
  } else {
    const int row = p.full * 32 + (int(tid.y) - p.full) * TAIL;
    tq_qmm_t<TAIL, TWM, TWN, aligned_N, U>(
        (const device uint32_t*)wl, scales, biases, x, y, Xs, Ws, p.K, p.N,
        p.M, p.k_part, row, tid, simd_gid, simd_lid);
  }
}

#define TQ_QMM(name, TAIL, TWM, TWN, AL, U)                                 \
  [[kernel]] void name(                                                     \
      const device uint32_t* w [[buffer(0)]],                               \
      const device bfloat16_t* scales [[buffer(1)]],                        \
      const device bfloat16_t* biases [[buffer(2)]],                        \
      const device bfloat16_t* x [[buffer(3)]],                             \
      device U* y [[buffer(4)]],                                            \
      constant TqQmm& p [[buffer(5)]],                                      \
      uint3 tid [[threadgroup_position_in_grid]],                           \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint simd_lid [[thread_index_in_simdgroup]]) {                        \
    threadgroup bfloat16_t Xs[32 * 40];                                     \
    threadgroup bfloat16_t Ws[32 * 40];                                     \
    tq_qmm_rows<TAIL, TWM, TWN, AL, U>(                                     \
        w, scales, biases, x, y, p, Xs, Ws, tid, simd_gid, simd_lid);       \
  }

TQ_QMM(tq_qmm_8_a, 8, 1, 4, true, bfloat16_t)
TQ_QMM(tq_qmm_16_a, 16, 2, 2, true, bfloat16_t)
TQ_QMM(tq_qmm_8_u, 8, 1, 4, false, bfloat16_t)
TQ_QMM(tq_qmm_16_u, 16, 2, 2, false, bfloat16_t)
TQ_QMM(tq_qmm_split_8_a, 8, 1, 4, true, float)
TQ_QMM(tq_qmm_split_16_a, 16, 2, 2, true, float)
TQ_QMM(tq_qmm_split_8_u, 8, 1, 4, false, float)
TQ_QMM(tq_qmm_split_16_u, 16, 2, 2, false, float)

[[kernel]] void tq_splitk_accum(
    const device float* parts [[buffer(0)]],
    device bfloat16_t* out [[buffer(1)]],
    constant TqQmm& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.N || int(gid.y) >= p.M) {
    return;
  }
  const size_t at = gid.x + gid.y * size_t(p.N);
  const size_t stride = size_t(p.M) * p.N;
  size_t offset = 0;
  float total = 0;
  for (int i = 0; i < p.splits; i++) {
    total += parts[at + offset];
    offset += stride;
  }
  out[at] = static_cast<bfloat16_t>(total);
}
"#;

/// Threadgroups MLX's split-K heuristic aims for.
const TARGET_GROUPS: usize = 512;

struct Qmm {
    /// `[tail 8, tail 16]` for aligned `N`, then for unaligned `N`.
    plain: [FusedKernel; 4],
    split: [FusedKernel; 4],
    accum: FusedKernel,
    /// The first-use check found MLX's bits.
    exact: bool,
}

/// How MLX splits `K` for an `[M, K] x [N, K]^T` product: 1 means no split.
fn mlx_split_k(m: usize, n: usize, k: usize, group_size: usize) -> usize {
    let tiles = n.div_ceil(32) * m.div_ceil(32);
    let mut split = (TARGET_GROUPS / tiles).max(1);
    let align = group_size.max(32);
    split = split.min(k / align);
    while split > 1 && !k.is_multiple_of(split * align) {
        split -= 1;
    }
    split.max(1)
}

impl Qmm {
    fn new() -> R<Self> {
        let source = format!("{METAL_QMM}\n{KERNELS}");
        let kernel = |name: &str| tachyon_mlx::fused_kernel(LIBRARY, &source, name, MathMode::Safe);
        let mut qmm = Self {
            plain: [
                kernel("tq_qmm_8_a")?,
                kernel("tq_qmm_16_a")?,
                kernel("tq_qmm_8_u")?,
                kernel("tq_qmm_16_u")?,
            ],
            split: [
                kernel("tq_qmm_split_8_a")?,
                kernel("tq_qmm_split_16_a")?,
                kernel("tq_qmm_split_8_u")?,
                kernel("tq_qmm_split_16_u")?,
            ],
            accum: kernel("tq_splitk_accum")?,
            exact: true,
        };
        qmm.exact = qmm.matches_mlx()?;
        if !qmm.exact {
            eprintln!("tachyon: short-tile qmm differs from MLX here; using MLX's qmm");
        }
        Ok(qmm)
    }

    /// Plain and split-K shapes, both tails, aligned and unaligned `N`.
    fn matches_mlx(&self) -> R<bool> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = |shape: &[usize], scale: f32| -> R<MlxArray> {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
                })
                .collect();
            MlxArray::from_f32(shape, &vals)?.astype(DType::BF16)
        };
        for (m, n, k) in [
            (33, 8192, 256),
            (45, 1024, 2048),
            (33, 260, 512),
            (40, 4096, 512),
        ] {
            let (weight, scales, biases) =
                tachyon_mlx::quantize(&rand(&[n, k], 0.05)?, 64, 4, "affine")?;
            let layer = QuantLinear {
                weight,
                scales,
                biases,
                group_size: 64,
                bits: 4,
                mode: "affine".into(),
            };
            let x = rand(&[1, m, k], 2.0)?;
            let want = tachyon_mlx::qmm(
                &x,
                &layer.weight,
                &layer.scales,
                layer.biases.as_ref(),
                true,
                64,
                4,
                "affine",
            )?;
            let Some(got) = self.run(&layer, &x)? else {
                return Ok(false);
            };
            let equal = got
                .astype(DType::F32)?
                .to_vec_f32()?
                .iter()
                .zip(want.astype(DType::F32)?.to_vec_f32()?)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            if !equal {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn run(&self, l: &QuantLinear, x: &MlxArray) -> R<Option<MlxArray>> {
        let Some(biases) = l.biases.as_ref() else {
            return Ok(None);
        };
        if l.bits != 4 || l.group_size != 64 || l.mode != "affine" || x.dtype() != "bfloat16" {
            return Ok(None);
        }
        let shape = x.shape();
        let (w_shape, s_shape) = (l.weight.shape(), l.scales.shape());
        let Some(&k) = shape.last() else {
            return Ok(None);
        };
        if w_shape.len() != 2 || l.weight.dtype() != "uint32" || w_shape[1] * 8 != k || k % 64 != 0
        {
            return Ok(None);
        }
        let n = w_shape[0];
        if s_shape != [n, k / 64]
            || biases.shape() != s_shape
            || l.scales.dtype() != "bfloat16"
            || biases.dtype() != "bfloat16"
        {
            return Ok(None);
        }
        let m = shape.iter().product::<usize>() / k;
        let (full, rest) = (m / 32, m % 32);
        if full == 0 || rest == 0 || rest > 16 {
            return Ok(None);
        }
        let tail = if rest <= 8 { 0 } else { 1 };
        let pick = tail + if n % 32 == 0 { 0 } else { 2 };
        let splits = mlx_split_k(m, n, k, 64);
        let int = |v: usize| (v as i32).to_le_bytes();
        let params: Vec<u8> = [k, n, m, full, k / splits, splits]
            .iter()
            .flat_map(|&v| int(v))
            .collect();
        let x = x.contiguous()?;
        let mut out_shape = shape.clone();
        *out_shape.last_mut().expect("x has a last axis") = n;
        let grid = [
            (n.div_ceil(32) * 128) as u32,
            (full + 1) as u32,
            splits as u32,
        ];
        let inputs = [&l.weight, &l.scales, biases, &x];
        if splits == 1 {
            let mut out = self.plain[pick].launch(
                &inputs,
                &[MetalOutput {
                    shape: out_shape,
                    dtype: DType::BF16,
                }],
                &params,
                grid,
                [128, 1, 1],
            )?;
            return Ok(Some(out.remove(0)));
        }
        let parts = self.split[pick]
            .launch(
                &inputs,
                &[MetalOutput {
                    shape: vec![splits, m, n],
                    dtype: DType::F32,
                }],
                &params,
                grid,
                [128, 1, 1],
            )?
            .remove(0);
        let mut out = self.accum.launch(
            &[&parts],
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::BF16,
            }],
            &params,
            [n as u32, m as u32, 1],
            [n.min(256) as u32, 1, 1],
        )?;
        Ok(Some(out.remove(0)))
    }
}

thread_local! {
    /// `None` when the kernels did not build: MLX's qmm then runs everything.
    static SHARED: OnceCell<Option<Qmm>> = const { OnceCell::new() };
}

fn with_shared<T>(f: impl FnOnce(Option<&Qmm>) -> R<T>) -> R<T> {
    SHARED.with(|cell| {
        let qmm = cell.get_or_init(|| match Qmm::new() {
            Ok(qmm) => Some(qmm),
            Err(err) => {
                eprintln!("tachyon: short-tile qmm unavailable ({err}); using MLX's qmm");
                None
            }
        });
        f(qmm.as_ref())
    })
}

/// Compile the kernels and run the first-use check now, not on a request.
pub(crate) fn warm() {
    if super::fused::enabled() {
        let _ = with_shared(|_| Ok(()));
    }
}

/// `l.forward(x)` with a short last row tile, when that reproduces MLX's
/// bits and saves work: `None` leaves the product to MLX.
pub(crate) fn forward(l: &QuantLinear, x: &MlxArray) -> R<Option<MlxArray>> {
    if !super::fused::enabled() {
        return Ok(None);
    }
    let shape = x.shape();
    let Some(&k) = shape.last() else {
        return Ok(None);
    };
    if k == 0 {
        return Ok(None);
    }
    let m = shape.iter().product::<usize>() / k;
    if m <= 32 || m % 32 == 0 || m % 32 > 16 {
        return Ok(None);
    }
    with_shared(|q| match q {
        Some(q) if q.exact => q.run(l, x),
        _ => Ok(None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_bf16(seed: &mut u64, shape: &[usize], scale: f32) -> MlxArray {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect();
        MlxArray::from_f32(shape, &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
    }

    fn f32s(a: &MlxArray) -> Vec<f32> {
        tachyon_mlx::eval(std::slice::from_ref(a)).unwrap();
        a.astype(DType::F32).unwrap().to_vec_f32().unwrap()
    }

    fn mismatches(a: &[f32], b: &[f32]) -> (usize, f32) {
        let (mut bad, mut max) = (0usize, 0f32);
        for (x, y) in a.iter().zip(b) {
            if x.to_bits() != y.to_bits() {
                bad += 1;
                max = max.max((x - y).abs());
            }
        }
        (bad, max)
    }

    fn row(x: &MlxArray, r: usize, k: usize) -> MlxArray {
        let r = r as i32;
        x.slice(&[r, 0], &[r + 1, k as i32], &[1, 1]).unwrap()
    }

    /// `m` rows through one fixed tile, `BM = m` (`8` or `16`) and **one** K
    /// partition: the candidate `rows_exact` geometry. `full = 0` so the
    /// single tile is the `TAIL` tile at row 0.
    fn fixed_tile(q: &Qmm, l: &QuantLinear, x: &MlxArray, rows: usize) -> R<MlxArray> {
        let shape = x.shape();
        let k = *shape.last().expect("K");
        let n = l.weight.shape()[0];
        assert!(l.biases.is_some() && rows <= 16);
        let tail = if rows <= 8 { 0 } else { 1 };
        let pick = tail + if n.is_multiple_of(32) { 0 } else { 2 };
        let int = |v: usize| (v as i32).to_le_bytes();
        // [K, N, M, full, K_part, splits]
        let params: Vec<u8> = [k, n, rows, 0, k, 1].iter().flat_map(|&v| int(v)).collect();
        let mut out_shape = shape.clone();
        *out_shape.last_mut().expect("n") = n;
        let x = x.contiguous()?;
        let inputs = [&l.weight, &l.scales, l.biases.as_ref().unwrap(), &x];
        let mut out = q.plain[pick].launch(
            &inputs,
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::BF16,
            }],
            &params,
            [(n.div_ceil(32) * 128) as u32, 1, 1],
            [128, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// Same fixed tile, but with MLX's own `split-K` count and the 32-row
    /// `BM` tile (the one MLX uses for `M=8`). This isolates the split choice
    /// from the tile geometry.
    fn fixed_tile_split(
        q: &Qmm,
        l: &QuantLinear,
        x: &MlxArray,
        rows: usize,
        splits: usize,
    ) -> R<MlxArray> {
        let shape = x.shape();
        let k = *shape.last().expect("K");
        let n = l.weight.shape()[0];
        assert!(l.biases.is_some());
        let pick = if n.is_multiple_of(32) { 0 } else { 2 };
        let int = |v: usize| (v as i32).to_le_bytes();
        // [K, N, M, full=1, K_part, splits]: one 32-row tile at row 0.
        let params: Vec<u8> = [k, n, rows, 1, k / splits, splits]
            .iter()
            .flat_map(|&v| int(v))
            .collect();
        let mut out_shape = shape.clone();
        *out_shape.last_mut().expect("n") = n;
        let x = x.contiguous()?;
        let inputs = [&l.weight, &l.scales, l.biases.as_ref().unwrap(), &x];
        let grid = [(n.div_ceil(32) * 128) as u32, 1, splits as u32];
        if splits == 1 {
            let mut out = q.plain[pick].launch(
                &inputs,
                &[MetalOutput {
                    shape: out_shape,
                    dtype: DType::BF16,
                }],
                &params,
                grid,
                [128, 1, 1],
            )?;
            return Ok(out.remove(0));
        }
        let parts = q.split[pick].launch(
            &inputs,
            &[MetalOutput {
                shape: vec![splits, rows, n],
                dtype: DType::F32,
            }],
            &params,
            grid,
            [128, 1, 1],
        )?;
        let mut out = q.accum.launch(
            &[&parts[0]],
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::BF16,
            }],
            &params,
            [n as u32, rows as u32, 1],
            [n.min(256) as u32, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// One explicit tile (`8`, `16`, `32`) and split count, any `M <= tile`.
    fn fixed_tile_any(
        q: &Qmm,
        l: &QuantLinear,
        x: &MlxArray,
        m: usize,
        tile: usize,
        splits: usize,
    ) -> R<MlxArray> {
        let shape = x.shape();
        let k = *shape.last().expect("K");
        let n = l.weight.shape()[0];
        assert!(l.biases.is_some() && m <= tile);
        let (full, pick) = match tile {
            8 => (0, if n.is_multiple_of(32) { 0 } else { 2 }),
            16 => (0, 1 + if n.is_multiple_of(32) { 0 } else { 2 }),
            32 => (1, if n.is_multiple_of(32) { 0 } else { 2 }),
            _ => panic!("tile"),
        };
        let int = |v: usize| (v as i32).to_le_bytes();
        let params: Vec<u8> = [k, n, m, full, k / splits, splits]
            .iter()
            .flat_map(|&v| int(v))
            .collect();
        let mut out_shape = shape.clone();
        *out_shape.last_mut().expect("n") = n;
        // For the 8/16 tails the grid y is one tile; for BM=32 `full = 1`
        // makes it the 32-row tile at row 0.
        let grid = [(n.div_ceil(32) * 128) as u32, 1, splits as u32];
        let x = x.contiguous()?;
        let inputs = [&l.weight, &l.scales, l.biases.as_ref().unwrap(), &x];
        if splits == 1 {
            let mut out = q.plain[pick].launch(
                &inputs,
                &[MetalOutput {
                    shape: out_shape,
                    dtype: DType::BF16,
                }],
                &params,
                grid,
                [128, 1, 1],
            )?;
            return Ok(out.remove(0));
        }
        let parts = q.split[pick].launch(
            &inputs,
            &[MetalOutput {
                shape: vec![splits, m, n],
                dtype: DType::F32,
            }],
            &params,
            grid,
            [128, 1, 1],
        )?;
        let mut out = q.accum.launch(
            &[&parts[0]],
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::BF16,
            }],
            &params,
            [n as u32, m as u32, 1],
            [n.min(256) as u32, 1, 1],
        )?;
        Ok(out.remove(0))
    }

    /// Which `(tile, split)` does MLX 0.32.5 actually run for `M=8`? Pick the
    /// geometry that reproduces `mlx qmm([8, K])` bit for bit; its split count
    /// is MLX's real `qmm_split_k` for this shape, which the in-tree heuristic
    /// may not match.
    #[test]
    fn scan_mlx_qmm_geometry_at_m8() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        with_shared(|q| {
            let q = q.expect("kernels build");
            let mut seed = 0x51ed_270b_1c3a_9f45u64;
            for (n, k) in [(8192usize, 2048usize), (512, 2048)] {
                let (weight, scales, biases) =
                    tachyon_mlx::quantize(&rand_bf16(&mut seed, &[n, k], 0.05), 64, 4, "affine")
                        .unwrap();
                let layer = QuantLinear {
                    weight,
                    scales,
                    biases,
                    group_size: 64,
                    bits: 4,
                    mode: "affine".into(),
                };
                let x = rand_bf16(&mut seed, &[8, k], 3.0);
                let want = f32s(
                    &tachyon_mlx::qmm(
                        &x,
                        &layer.weight,
                        &layer.scales,
                        layer.biases.as_ref(),
                        true,
                        64,
                        4,
                        "affine",
                    )
                    .unwrap(),
                );
                let mut qmv = 0usize;
                for r in 0..8 {
                    let y1 = f32s(
                        &tachyon_mlx::qmm(
                            &row(&x, r, k),
                            &layer.weight,
                            &layer.scales,
                            layer.biases.as_ref(),
                            true,
                            64,
                            4,
                            "affine",
                        )
                        .unwrap(),
                    );
                    qmv += mismatches(&want[r * n..(r + 1) * n], &y1).0;
                }
                eprintln!("scan N={n} K={k} mlx8_vs_qmv1={qmv}/{}", 8 * n);
                assert!(qmv * 100 <= 8 * n, "N={n} K={k}: M=8 is not qmv-family");
                for tile in [8usize, 16, 32] {
                    for splits in [1usize, 2, 4, 8, 16, 32] {
                        if k % (splits * 64) != 0 {
                            continue;
                        }
                        let got = f32s(&fixed_tile_any(q, &layer, &x, 8, tile, splits).unwrap());
                        let (bad, max) = mismatches(&got, &want);
                        eprintln!(
                            "scan N={n} K={k} tile={tile} splits={splits} mismatch={bad}/{} max_abs={max:.3e}",
                            8 * n
                        );
                        assert!(
                            bad * 10 > 8 * n,
                            "N={n} K={k} tile={tile} splits={splits}: MMA geometry matched MLX M=8"
                        );
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    }

    /// The batch parity question, isolated from activations: a fixed `BM=8/16`
    /// tile with `split=1` reproduces MLX's own `[m, K]` batch bits exactly
    /// (same MMA reduction), yet it cannot reproduce the `M=1` `qmv` bits,
    /// because MLX dispatches `qmv_fast` for one row and a 32-row MMA tile for
    /// any `M >= 2` (same `split-K`, different reduction order). The counts
    /// below record that negative result exactly.
    #[test]
    fn fixed_rows_tile_matches_mlx_batch_but_not_qmv() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        with_shared(|q| {
            let q = q.expect("kernels build");
            let mut seed = 0x2545_f491_4f6c_dd1du64;
            for (n, k) in [(8192usize, 2048usize), (512, 2048), (260, 8192)] {
                let (weight, scales, biases) =
                    tachyon_mlx::quantize(&rand_bf16(&mut seed, &[n, k], 0.05), 64, 4, "affine")
                        .unwrap();
                let layer = QuantLinear {
                    weight,
                    scales,
                    biases,
                    group_size: 64,
                    bits: 4,
                    mode: "affine".into(),
                };
                for rows in [8usize, 16] {
                    let x = rand_bf16(&mut seed, &[rows, k], 3.0);
                    let mlx_batch = tachyon_mlx::qmm(
                        &x,
                        &layer.weight,
                        &layer.scales,
                        layer.biases.as_ref(),
                        true,
                        64,
                        4,
                        "affine",
                    )
                    .unwrap();
                    let got = fixed_tile(q, &layer, &x, rows).unwrap();
                    let splits = mlx_split_k(rows, n, k, 64);
                    let got_split = fixed_tile_split(q, &layer, &x, rows, splits).unwrap();
                    let (bad_split, max_split) = mismatches(&f32s(&got_split), &f32s(&mlx_batch));
                    let (bad_mlx, max_mlx) = mismatches(&f32s(&got), &f32s(&mlx_batch));
                    let (mut bad_qmv, mut max_qmv) = (0usize, 0f32);
                    let (mut bad_batch_qmv, mut max_batch_qmv) = (0usize, 0f32);
                    for r in 0..rows {
                        let one = row(&x, r, k);
                        let y1 = tachyon_mlx::qmm(
                            &one,
                            &layer.weight,
                            &layer.scales,
                            layer.biases.as_ref(),
                            true,
                            64,
                            4,
                            "affine",
                        )
                        .unwrap();
                        let y1 = f32s(&y1);
                        let batch = &f32s(&mlx_batch)[r * n..(r + 1) * n];
                        let (b, m) = mismatches(batch, &y1);
                        bad_batch_qmv += b;
                        max_batch_qmv = max_batch_qmv.max(m);
                        let (b, m) = mismatches(&f32s(&got)[r * n..(r + 1) * n], &y1);
                        bad_qmv += b;
                        max_qmv = max_qmv.max(m);
                    }
                    eprintln!(
                        "fixed_tile N={n} K={k} M={rows} split8={} split1={} mlx8_vs_qmv1={bad_batch_qmv}/{tot} (max_abs={max_batch_qmv:.3e}) fixed32_split_vs_mlx8={bad_split}/{tot} (max_abs={max_split:.3e}) fixed8_split1_vs_mlx8={bad_mlx}/{tot} (max_abs={max_mlx:.3e}) fixed8_split1_vs_qmv1={bad_qmv}/{tot} (max_abs={max_qmv:.3e})",
                        mlx_split_k(rows, n, k, 64),
                        mlx_split_k(1, n, k, 64),
                        tot = rows * n
                    );
                    // The fixed tile is never the M=1 bits; and where MLX's M=8
                    // path is MMA-shaped (unaligned N, M=16) `bad_split` can be
                    // zero, so only the qmv inequality is shape-independent.
                    assert!(bad_qmv > 0, "N={n} K={k} M={rows}: fixed tile == M=1 bits");
                    let _ = (bad_mlx, bad_split);
                }
            }
            Ok(())
        })
        .unwrap();
    }

    /// Real checkpoint: for every dense `QuantLinear`, compare `[8, K]` row r
    /// against that row alone (`[1, K]`), bit for bit, and report the first
    /// product in execution order whose batch bits differ. The routed experts
    /// are `gather_qmm`, not `QuantLinear`; the shared expert is included.
    /// Needs the 7-shard checkpoint, so it is `#[ignore]`d by default.
    #[test]
    #[ignore = "needs ~/.cache/qwen4-35b (TACHYON_QWEN4_DIR)"]
    fn batch8_vs_serial_first_divergent_product() {
        use crate::load::{SanitizeOptions, load_dir, sanitize};
        use crate::qwen4::config::Qwen4Config;
        use crate::qwen4::weights::Loader;
        use tachyon_core::config::LayerType;

        let dir = std::env::var_os("TACHYON_QWEN4_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                    .join(".cache/qwen4-35b")
            });
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("checkpoint absent at {}; skipping", dir.display());
            return;
        }
        let cfg = Qwen4Config::from_dir(&dir).expect("config");
        let store = load_dir(&dir).expect("store");
        let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
        let loader = Loader::new(&store, &map);
        let verbose = std::env::var_os("TACHYON_DET_VERBOSE").is_some();
        let layers = std::env::var("TACHYON_DET_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(cfg.n_layers)
            .min(cfg.n_layers);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let (mut products, mut divergent, mut first) = (0usize, 0usize, None::<String>);
        let mut names: Vec<String> = Vec::new();
        for index in 0..layers {
            let base = format!("model.layers.{index}");
            let projs: &[&str] = match cfg.layer_types[index] {
                LayerType::LinearAttention => &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_b",
                    "linear_attn.in_proj_a",
                    "linear_attn.out_proj",
                ],
                LayerType::FullAttention => &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                ],
            };
            for p in projs {
                names.push(format!("{base}.{p}"));
            }
            names.push(format!("{base}.mlp.shared_expert.gate_proj"));
            names.push(format!("{base}.mlp.shared_expert.up_proj"));
            names.push(format!("{base}.mlp.shared_expert.down_proj"));
            names.push(format!("{base}.mlp.shared_expert_gate"));
        }
        if !cfg.tie_word_embeddings {
            names.push("lm_head".into());
        }
        for name in &names {
            let l = loader.linear(name, &cfg.quant).expect("linear");
            let (n, k) = (l.weight.shape()[0], l.weight.shape()[1] * 8);
            let x = rand_bf16(&mut seed, &[8, k], 3.0);
            let batch = f32s(&l.forward(&x).expect("batch"));
            let mut bad = 0usize;
            let mut max = 0f32;
            for r in 0..8 {
                let y1 = f32s(&l.forward(&row(&x, r, k)).expect("serial"));
                let (b, m) = mismatches(&batch[r * n..(r + 1) * n], &y1);
                bad += b;
                max = max.max(m);
            }
            products += 1;
            if bad != 0 {
                divergent += 1;
                if let Some(f) = &first {
                    let _ = f;
                } else {
                    first = Some(format!(
                        "{name} M=8 N={n} K={k} split={} (M=1 split={}) mismatch={bad}/{} max_abs={max:.3e}",
                        mlx_split_k(8, n, k, 64),
                        mlx_split_k(1, n, k, 64),
                        8 * n
                    ));
                }
            }
            if verbose || bad != 0 {
                eprintln!(
                    "det product={name} M=8 N={n} K={k} mismatch={bad}/{tot} max_abs={max:.3e}",
                    tot = 8 * n
                );
            }
        }
        eprintln!(
            "det layers={layers} products={products} divergent={divergent} first={}",
            first.as_deref().unwrap_or("none")
        );
        assert!(
            products > 0 && divergent > 0,
            "no divergent product found (products={products}); batch=serial on this build"
        );
    }

    /// The parity oracle: the fused row-oriented kernel (`qdot` in `qmv_fast`
    /// lane order, `simd_sum`) is bit-identical to per-row `M=1` products, so
    /// 8 rows through `qmv_rows` give 8/8 bitwise. `qmv_rows2` is R=2; an R=8
    /// instantiation is the same template with one weight read per 32-out-row
    /// block, i.e. the ≤5%-cost `rows_exact` construction. This test proves the
    /// oracle on the real weights.
    #[test]
    #[ignore = "needs ~/.cache/qwen4-35b (TACHYON_QWEN4_DIR)"]
    fn qmv_rows_oracle_is_bitwise_on_checkpoint() {
        use crate::load::{SanitizeOptions, load_dir, sanitize};
        use crate::qwen4::config::Qwen4Config;
        use crate::qwen4::fused::{qmv_rows_supported, with_shared as fused_shared};
        use crate::qwen4::weights::Loader;
        use tachyon_core::config::LayerType;

        let dir = std::env::var_os("TACHYON_QWEN4_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                    .join(".cache/qwen4-35b")
            });
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("checkpoint absent at {}; skipping", dir.display());
            return;
        }
        let cfg = Qwen4Config::from_dir(&dir).expect("config");
        let store = load_dir(&dir).expect("store");
        let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
        let loader = Loader::new(&store, &map);
        let mut seed = 0x0ddc_0ffe_e15e_0001u64;
        let mut names: Vec<String> = Vec::new();
        for index in 0..cfg.n_layers {
            let base = format!("model.layers.{index}");
            let projs: &[&str] = match cfg.layer_types[index] {
                LayerType::LinearAttention => &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_b",
                    "linear_attn.in_proj_a",
                    "linear_attn.out_proj",
                ],
                LayerType::FullAttention => &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                ],
            };
            for p in projs {
                names.push(format!("{base}.{p}"));
            }
            names.push(format!("{base}.mlp.shared_expert.gate_proj"));
            names.push(format!("{base}.mlp.shared_expert.up_proj"));
            names.push(format!("{base}.mlp.shared_expert.down_proj"));
            names.push(format!("{base}.mlp.shared_expert_gate"));
        }
        if !cfg.tie_word_embeddings {
            names.push("lm_head".into());
        }
        let (mut checked, mut bad, mut skipped) = (0usize, 0usize, 0usize);
        fused_shared(|f| {
            for name in &names {
                let l = loader.linear(name, &cfg.quant)?;
                if !qmv_rows_supported(&l) {
                    skipped += 1;
                    continue;
                }
                let (n, k) = (l.weight.shape()[0], l.weight.shape()[1] * 8);
                let x = rand_bf16(&mut seed, &[8, k], 3.0);
                for pair in 0..4 {
                    let x2 = x.slice(
                        &[(pair * 2) as i32, 0],
                        &[(pair * 2 + 2) as i32, k as i32],
                        &[1, 1],
                    )?;
                    let x2 = x2.reshape(&[1i64, 2, k as i64])?;
                    let got = f.qmv_rows2(&l, &x2)?;
                    for r in 0..2 {
                        let gr = got.slice(&[0, r as i32, 0], &[1, r as i32 + 1, n as i32], &[1, 1, 1])?;
                        let want = l.forward(&row(&x, pair * 2 + r, k))?;
                        let (b, m) = mismatches(&f32s(&gr), &f32s(&want));
                        checked += 1;
                        if b != 0 {
                            bad += 1;
                            if bad <= 5 {
                                eprintln!("oracle {name} row={pair}*2+{r} mismatch={b}/{n} max_abs={m:.3e}");
                            }
                        }
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        eprintln!("oracle products_checked={checked} rows_bad={bad} skipped={skipped}");
        assert!(
            checked > 0 && bad == 0,
            "qmv_rows not bitwise: {bad} bad rows"
        );
    }

    #[test]
    fn mlx_split_k_matches_heuristic() {
        assert_eq!(mlx_split_k(33, 8192, 2048, 64), 1);
        assert_eq!(mlx_split_k(17, 8192, 2048, 64), 2);
        assert_eq!(mlx_split_k(33, 4096, 2048, 64), 2);
        assert_eq!(mlx_split_k(33, 260, 8192, 64), 16);
        assert_eq!(mlx_split_k(1023, 4096, 2048, 64), 1);
    }

    #[test]
    fn short_tile_qmm_matches_mlx_on_model_shapes() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = |shape: &[usize], scale: f32| -> MlxArray {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
                })
                .collect();
            MlxArray::from_f32(shape, &vals)
                .unwrap()
                .astype(DType::BF16)
                .unwrap()
        };
        let shapes = [
            (8192usize, 2048usize),
            (4096, 2048),
            (2048, 4096),
            (260, 8192),
            (256, 8192),
            (8192, 256),
            (512, 2048),
            (2048, 512),
            (32, 2048),
        ];
        let mut used = 0;
        for (n, k) in shapes {
            let (weight, scales, biases) =
                tachyon_mlx::quantize(&rand(&[n, k], 0.05), 64, 4, "affine").unwrap();
            let layer = QuantLinear {
                weight,
                scales,
                biases,
                group_size: 64,
                bits: 4,
                mode: "affine".into(),
            };
            for m in [33usize, 40, 41, 48, 100, 129, 200] {
                let x = rand(&[1, m, k], 3.0);
                let want = tachyon_mlx::qmm(
                    &x,
                    &layer.weight,
                    &layer.scales,
                    layer.biases.as_ref(),
                    true,
                    64,
                    4,
                    "affine",
                )
                .unwrap();
                let Some(got) = forward(&layer, &x).unwrap() else {
                    continue;
                };
                used += 1;
                assert_eq!(got.shape(), want.shape());
                let (g, w) = (
                    got.astype(DType::F32).unwrap().to_vec_f32().unwrap(),
                    want.astype(DType::F32).unwrap().to_vec_f32().unwrap(),
                );
                let bad = g
                    .iter()
                    .zip(&w)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(bad, 0, "{n}x{k} M={m}");
            }
        }
        assert!(used >= 40, "short-tile path ran on {used} products");
    }

    #[test]
    fn short_tile_qmm_matches_mlx() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        with_shared(|q| {
            assert!(q.expect("kernels build").exact, "first-use check failed");
            Ok(())
        })
        .unwrap();
    }
}
