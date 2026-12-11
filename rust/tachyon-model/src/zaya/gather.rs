//! Routed-expert matvec for a few rows: each expert's weights are read once
//! for all the rows routed to it.
//!
//! MLX's `gather_qmm` with one row per batch item runs `qmv_fast` per row, so
//! 24 rows over 9 experts read 24 expert matrices; the sorted path
//! (`affine_gather_qmm_rhs`) only starts at 4+ rows per expert and pads short
//! runs to 16-row MMA tiles (24 rows over 9 experts at 8 bits: 29.6 ms per 40
//! gate_up gathers sorted, 44.8 unsorted, ~11 at one read per expert).
//!
//! Here a threadgroup owns 8 output rows of one expert. It finds the rows
//! routed to that expert (one simdgroup scan; at most 32 rows), returns at
//! once if there are none, and otherwise runs MLX 0.32's `qmv_fast_impl` loop
//! for every such row over the same weight block before moving to the next:
//! the block stays in L1, and each output element is the same chain of
//! `qdot` partials and the same `simd_sum` as MLX's, so the bits match
//! (checked against MLX on first use; a mismatch turns the path off).
//! `TACHYON_ZAYA_GATHER=0` turns it off as well.

use std::cell::{Cell, OnceCell};

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_QMM, MathMode, MetalOutput, MlxArray};

type R<T> = Result<T, Error>;

const LIBRARY: &str = "tachyon_zaya_gather";

/// Most rows one launch takes (one simdgroup scans them).
pub const MAX_ROWS: usize = 32;

const SOURCE: &str = r#"
struct ZgParams {
  int S;
  int N;
  int K;
};

template <int bits>
METAL_FUNC void zaya_gather_qmv_impl(
    const device bfloat16_t* x,
    const device uint32_t* idx,
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device bfloat16_t* y,
    const constant ZgParams& p,
    threadgroup int* rows_tg,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  typedef bfloat16_t T;
  typedef float U;
  constexpr int group_size = 64;
  constexpr int packs_per_thread = bits <= 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  constexpr int RB = 4;

  // The rows routed to this threadgroup's expert, in row order.
  const uint e = tid.y;
  threadgroup int* rows = rows_tg + simd_gid * 32;
  const bool hit = int(simd_lid) < p.S && idx[simd_lid] == e;
  const int pos = simd_prefix_exclusive_sum(int(hit));
  const int count = simd_sum(int(hit));
  if (count == 0) {
    return;
  }
  if (hit) {
    rows[pos] = int(simd_lid);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const int in_vec_size = p.K;
  const int out_vec_size = p.N;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.x * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const device uint8_t* ws = (const device uint8_t*)w +
      size_t(e) * out_vec_size * in_vec_size_w +
      out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  const size_t g0 = size_t(e) * out_vec_size * in_vec_size_g +
      out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  const device T* sc = scales + g0;
  const device T* bi = biases + g0;

  for (int r0 = 0; r0 < count; r0 += RB) {
    U result[RB][results_per_simdgroup];
    for (int r = 0; r < RB; r++) {
      for (int row = 0; row < results_per_simdgroup; row++) {
        result[r][row] = 0;
      }
    }
    const device T* xr[RB];
    for (int r = 0; r < RB; r++) {
      const int src = rows[min(r0 + r, count - 1)];
      xr[r] = x + size_t(src) * in_vec_size + simd_lid * values_per_thread;
    }
    const device uint8_t* wb = ws;
    const device T* sb = sc;
    const device T* bb = bi;
    for (int k = 0; k < in_vec_size; k += block_size) {
      for (int r = 0; r < RB; r++) {
        if (r0 + r < count) {
          thread U x_thread[values_per_thread];
          U sum = load_vector<T, U, values_per_thread, bits>(xr[r] + k, x_thread);
          for (int row = 0; row < results_per_simdgroup; row++) {
            auto wl = wb + row * in_vec_size_w;
            U s = sb[row * in_vec_size_g];
            U b = bb[row * in_vec_size_g];
            result[r][row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
          }
        }
      }
      wb += block_size * bytes_per_pack / pack_factor;
      sb += block_size / group_size;
      bb += block_size / group_size;
    }
    for (int r = 0; r < RB; r++) {
      if (r0 + r < count) {
        device T* yr = y + size_t(rows[r0 + r]) * out_vec_size + out_row;
        for (int row = 0; row < results_per_simdgroup; row++) {
          U v = simd_sum(result[r][row]);
          if (simd_lid == 0) {
            yr[row] = static_cast<T>(v);
          }
        }
      }
    }
  }
}

#define ZAYA_GATHER(bits)                                              \
  [[kernel]] void zaya_gather_qmv_b##bits(                             \
      const device bfloat16_t* x [[buffer(0)]],                        \
      const device uint32_t* idx [[buffer(1)]],                        \
      const device uint32_t* w [[buffer(2)]],                          \
      const device bfloat16_t* scales [[buffer(3)]],                   \
      const device bfloat16_t* biases [[buffer(4)]],                   \
      device bfloat16_t* y [[buffer(5)]],                              \
      const constant ZgParams& p [[buffer(6)]],                        \
      uint3 tid [[threadgroup_position_in_grid]],                      \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                \
      uint simd_lid [[thread_index_in_simdgroup]]) {                   \
    threadgroup int rows[64];                                          \
    zaya_gather_qmv_impl<bits>(x, idx, w, scales, biases, y, p, rows,  \
                               tid, simd_gid, simd_lid);               \
  }

ZAYA_GATHER(4)
ZAYA_GATHER(8)
"#;

struct Kernels {
    b4: FusedKernel,
    b8: FusedKernel,
}

thread_local! {
    /// `None`: off (env or a failed check against MLX).
    static KERNELS: OnceCell<Option<Kernels>> = const { OnceCell::new() };
    /// Runtime switch for A/B measurements ([`set_enabled`]).
    static ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Turn the kernel off or back on for this thread (benchmarks). Graphs
/// already traced by `mx::compile` keep the path they were traced with.
pub fn set_enabled(on: bool) {
    ENABLED.with(|e| e.set(on));
}

fn compile() -> R<Kernels> {
    let source = format!("{METAL_QMM}\n{SOURCE}");
    let kernel = |name: &str| tachyon_mlx::fused_kernel(LIBRARY, &source, name, MathMode::Safe);
    Ok(Kernels {
        b4: kernel("zaya_gather_qmv_b4")?,
        b8: kernel("zaya_gather_qmv_b8")?,
    })
}

/// Whether [`gather_qmv`] takes `s` rows of a `bits`/`group` expert stack
/// `[E, N, K]`.
pub fn supports(s: usize, n: usize, k: usize, bits: i32, group: i32) -> bool {
    (1..=MAX_ROWS).contains(&s)
        && matches!(bits, 4 | 8)
        && group == 64
        && n.is_multiple_of(8)
        && k.is_multiple_of(512)
}

/// `y[i] = x[i] @ W[idx[i]]^T` for `x` `[s, K]` bf16, `idx` `[s]` uint32 and an
/// affine-quantized expert stack `w` `[E, N, K * bits / 32]` (group 64).
/// `None` when the path is off or does not take this shape.
pub fn gather_qmv(
    x: &MlxArray,
    idx: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    bits: i32,
    group: i32,
) -> R<Option<MlxArray>> {
    let (s, k) = (x.shape()[0], x.shape()[1]);
    let (e, n) = (w.shape()[0], w.shape()[1]);
    if !supports(s, n, k, bits, group) || x.dtype() != "bfloat16" || !available() {
        return Ok(None);
    }
    KERNELS.with(|cell| {
        let kernels = cell.get().and_then(Option::as_ref).expect("available");
        launch(kernels, x, idx, w, scales, biases, bits, s, n, k, e).map(Some)
    })
}

/// Whether the kernel is on: compiled, not disabled by the environment and
/// equal to MLX on the self-check (decided once per thread).
pub fn available() -> bool {
    if !ENABLED.with(Cell::get) {
        return false;
    }
    KERNELS.with(|cell| {
        cell.get_or_init(|| {
            if std::env::var("TACHYON_ZAYA_GATHER").is_ok_and(|v| v == "0") {
                return None;
            }
            let kernels = compile().ok()?;
            match self_check(&kernels) {
                Ok(true) => Some(kernels),
                _ => {
                    eprintln!("zaya gather: kernel differs from MLX, using gather_qmm");
                    None
                }
            }
        })
        .is_some()
    })
}

#[allow(clippy::too_many_arguments)]
fn launch(
    kernels: &Kernels,
    x: &MlxArray,
    idx: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    bits: i32,
    s: usize,
    n: usize,
    k: usize,
    e: usize,
) -> R<MlxArray> {
    let kernel = if bits == 4 { &kernels.b4 } else { &kernels.b8 };
    let x = x.contiguous()?;
    let idx = idx.reshape(&[s as i64])?.astype(DType::U32)?.contiguous()?;
    let params: Vec<u8> = [s, n, k]
        .iter()
        .flat_map(|&v| (v as i32).to_le_bytes())
        .collect();
    let mut out = kernel.launch(
        &[&x, &idx, w, scales, biases],
        &[MetalOutput {
            shape: vec![s, n],
            dtype: DType::BF16,
        }],
        &params,
        [(n / 8 * 64) as u32, e as u32, 1],
        [64, 1, 1],
    )?;
    Ok(out.remove(0))
}

/// MLX's per-row gather for the same inputs.
pub fn mlx_reference(
    x: &MlxArray,
    idx: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    bits: i32,
    group: i32,
) -> R<MlxArray> {
    let (s, k) = (x.shape()[0], x.shape()[1]);
    let x4 = x.reshape(&[s as i64, 1, 1, k as i64])?;
    let i2 = idx.reshape(&[s as i64, 1])?;
    let y = tachyon_mlx::gather_qmm(
        &x4,
        w,
        scales,
        Some(biases),
        Some(&i2),
        true,
        group,
        bits,
        "affine",
        false,
    )?;
    let n = *y.shape().last().unwrap();
    y.reshape(&[s as i64, n as i64])
}

/// Bits of the kernel against MLX on small synthetic stacks, both widths,
/// row counts across the `RB` blocks and the scan, every expert pattern.
fn self_check(kernels: &Kernels) -> R<bool> {
    for &bits in &[8, 4] {
        let (e, n, k) = (4usize, 64usize, 1024usize);
        let w = synthetic(&[e, n, k], 7)?;
        let (wq, sc, bi) = tachyon_mlx::quantize(&w, 64, bits, "affine")?;
        let bi = bi.ok_or_else(|| Error::Mlx("affine quantize without biases".into()))?;
        for &s in &[1usize, 3, 5, 9, 32] {
            let x = synthetic(&[s, k], s)?;
            let ids: Vec<f32> = (0..s).map(|i| ((i * 7 + s) % e.min(3)) as f32).collect();
            let idx = MlxArray::from_f32(&[s], &ids)?.astype(DType::U32)?;
            let ours = launch(kernels, &x, &idx, &wq, &sc, &bi, bits, s, n, k, e)?;
            let theirs = mlx_reference(&x, &idx, &wq, &sc, &bi, bits, 64)?;
            if !bits_equal(&ours, &theirs)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn synthetic(shape: &[usize], seed: usize) -> R<MlxArray> {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) % 10007;
            (h as f32 / 10007.0 - 0.5) * 0.2
        })
        .collect();
    MlxArray::from_f32(shape, &vals)?.astype(DType::BF16)
}

/// Whether two bf16 arrays hold the same bits.
pub fn bits_equal(a: &MlxArray, b: &MlxArray) -> R<bool> {
    let a = a.astype(DType::F32)?.to_vec_f32()?;
    let b = b.astype(DType::F32)?.to_vec_f32()?;
    Ok(a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row counts, experts and patterns the self-check does not cover,
    /// at the model's own shapes.
    #[test]
    fn matches_mlx_gather_bits_at_model_shapes() {
        if std::env::var("TACHYON_ZAYA_GATHER").is_ok_and(|v| v == "0") {
            return;
        }
        let kernels = compile().unwrap();
        let (e, k) = (16usize, 2048usize);
        for &(n, bits) in &[(4096usize, 8), (2048, 8), (4096, 4)] {
            let w = synthetic(&[e, n, k], n + bits as usize).unwrap();
            let (wq, sc, bi) = tachyon_mlx::quantize(&w, 64, bits, "affine").unwrap();
            let bi = bi.unwrap();
            for &s in &[1usize, 2, 8, 16, 24, 32] {
                for pattern in 0..3 {
                    let ids: Vec<f32> = (0..s)
                        .map(|i| match pattern {
                            0 => 5.0,                       // one expert for all rows
                            1 => ((i * 5 + 3) % 16) as f32, // spread
                            _ => [0.0, 15.0, 7.0][i % 3],   // edge experts, runs of 1
                        })
                        .collect();
                    let idx = MlxArray::from_f32(&[s], &ids)
                        .unwrap()
                        .astype(DType::U32)
                        .unwrap();
                    let x = synthetic(&[s, k], s * 31 + pattern).unwrap();
                    let ours = launch(&kernels, &x, &idx, &wq, &sc, &bi, bits, s, n, k, e).unwrap();
                    let theirs = mlx_reference(&x, &idx, &wq, &sc, &bi, bits, 64).unwrap();
                    assert!(
                        bits_equal(&ours, &theirs).unwrap(),
                        "bits differ: n {n} bits {bits} s {s} pattern {pattern}"
                    );
                }
            }
        }
    }
}

/// MLX's `"causal"` SDPA mode is aligned bottom-right (query `i` of `q` sees
/// keys up to `kL - qL + i`), so it equals the explicit mask after a cache.
#[cfg(test)]
mod causal_alignment {
    use super::synthetic;

    #[test]
    fn causal_mode_matches_offset_mask() {
        let (h, ql, kl, d) = (2usize, 4usize, 10usize, 64usize);
        let q = synthetic(&[1, h, ql, d], 1).unwrap();
        let k = synthetic(&[1, h, kl, d], 2).unwrap();
        let v = synthetic(&[1, h, kl, d], 3).unwrap();
        let offset = kl - ql;
        let mask = crate::zaya::model::causal_mask_for_tests(offset, ql).unwrap();
        let a = q
            .scaled_dot_product_attention(&k, &v, 0.125, Some(&mask), "")
            .unwrap();
        let b = q
            .scaled_dot_product_attention(&k, &v, 0.125, None, "causal")
            .unwrap();
        let a = a
            .astype(tachyon_core::DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let b = b
            .astype(tachyon_core::DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-2,
            "causal mode is not bottom-right aligned: max diff {worst}"
        );
    }
}
