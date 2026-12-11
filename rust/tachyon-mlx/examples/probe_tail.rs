use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use tachyon_core::DType;
use tachyon_mlx::{MathMode, MetalOutput, MlxArray};

const KERNEL: &str = r#"
template <const int BM, const int WM, const int WN, const bool aligned_N>
METAL_FUNC void tq_qmm_t(
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    device bfloat16_t* y,
    threadgroup bfloat16_t* Xs,
    threadgroup bfloat16_t* Ws,
    const int K,
    const int N,
    const int M,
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
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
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
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K; k += BK) {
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
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K; k += BK) {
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

struct TqQ {
  int K;
  int N;
  int M;
  int full;
};

template <const int TAIL_BM, const int TAIL_WM, const int TAIL_WN, const bool aligned_N>
METAL_FUNC void tq_qmm_mixed(
    const device uint32_t* w,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    const device bfloat16_t* x,
    device bfloat16_t* y,
    constant TqQ& p,
    threadgroup bfloat16_t* Xs,
    threadgroup bfloat16_t* Ws,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  if (int(tid.y) < p.full) {
    tq_qmm_t<32, 2, 2, aligned_N>(
        w, scales, biases, x, y, Xs, Ws, p.K, p.N, p.M, int(tid.y) * 32,
        tid, simd_gid, simd_lid);
  } else {
    const int row = p.full * 32 + (int(tid.y) - p.full) * TAIL_BM;
    tq_qmm_t<TAIL_BM, TAIL_WM, TAIL_WN, aligned_N>(
        w, scales, biases, x, y, Xs, Ws, p.K, p.N, p.M, row,
        tid, simd_gid, simd_lid);
  }
}

#define TQ_ENTRY(name, BMV, WMV, WNV, AL)                                   \
  [[kernel]] void name(                                                     \
      const device uint32_t* w [[buffer(0)]],                               \
      const device bfloat16_t* scales [[buffer(1)]],                        \
      const device bfloat16_t* biases [[buffer(2)]],                        \
      const device bfloat16_t* x [[buffer(3)]],                             \
      device bfloat16_t* y [[buffer(4)]],                                   \
      constant TqQ& p [[buffer(5)]],                                        \
      uint3 tid [[threadgroup_position_in_grid]],                           \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint simd_lid [[thread_index_in_simdgroup]]) {                        \
    threadgroup bfloat16_t Xs[32 * 40];                                     \
    threadgroup bfloat16_t Ws[32 * 40];                                     \
    tq_qmm_mixed<BMV, WMV, WNV, AL>(                                        \
        w, scales, biases, x, y, p, Xs, Ws, tid, simd_gid, simd_lid);       \
  }

TQ_ENTRY(tq_qmm_32_a, 32, 2, 2, true)
TQ_ENTRY(tq_qmm_16_a, 16, 2, 2, true)
TQ_ENTRY(tq_qmm_8_a, 8, 1, 4, true)
TQ_ENTRY(tq_qmm_32_u, 32, 2, 2, false)
TQ_ENTRY(tq_qmm_16_u, 16, 2, 2, false)
TQ_ENTRY(tq_qmm_8_u, 8, 1, 4, false)
"#;

fn flatten(include: &Path, rel: &str, seen: &mut HashSet<String>, out: &mut String) {
    if !seen.insert(rel.to_owned()) {
        return;
    }
    let path = include.join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#pragma once") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#include \"") {
            flatten(include, rest.trim_end_matches('"'), seen, out);
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
}

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
}

fn bf16(shape: &[usize], rng: &mut Rng, lo: f32, hi: f32) -> MlxArray {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n).map(|_| lo + (hi - lo) * rng.unit()).collect();
    MlxArray::from_f32(shape, &vals)
        .unwrap()
        .astype(DType::BF16)
        .unwrap()
}

fn time(mut f: impl FnMut() -> Vec<MlxArray>) -> f64 {
    let mut v = Vec::new();
    for i in 0..15 {
        let t = Instant::now();
        let y = f();
        tachyon_mlx::eval(&y).unwrap();
        if i >= 3 {
            v.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn bits(a: &MlxArray) -> Vec<u32> {
    a.astype(DType::F32)
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn main() {
    let include = std::env::var("MLX_INCLUDE")
        .unwrap_or_else(|_| concat!(env!("TACHYON_MLX_ROOT"), "/include").into());
    let include = Path::new(&include);
    let mut seen = HashSet::new();
    let mut source = String::new();
    for rel in [
        "mlx/backend/metal/kernels/utils.h",
        "mlx/backend/metal/kernels/steel/gemm/gemm.h",
        "mlx/backend/metal/kernels/quantized_utils.h",
        "mlx/backend/metal/kernels/quantized.h",
    ] {
        flatten(include, rel, &mut seen, &mut source);
    }
    source.push_str(KERNEL);
    let kernel = |name: &str| {
        tachyon_mlx::fused_kernel("tq_probe_tail", &source, name, MathMode::Safe)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"))
    };
    let reps = 20usize;
    let mut rng = Rng(7);
    for (n, k) in [
        (8192usize, 2048usize),
        (4096, 2048),
        (2048, 4096),
        (8192, 256),
        (260, 8192),
        (512, 2048),
    ] {
        let w = bf16(&[n, k], &mut rng, -0.05, 0.05);
        let (wq, scales, biases) = tachyon_mlx::quantize(&w, 64, 4, "affine").unwrap();
        let biases = biases.unwrap();
        tachyon_mlx::eval(&[
            wq.try_clone().unwrap(),
            scales.try_clone().unwrap(),
            biases.try_clone().unwrap(),
        ])
        .unwrap();
        let aligned = n % 32 == 0;
        let suffix = if aligned { "a" } else { "u" };
        for m in [17usize, 33, 40, 63, 100, 1023] {
            let x = bf16(&[1, m, k], &mut rng, -2.0, 2.0);
            tachyon_mlx::eval(&[x.try_clone().unwrap()]).unwrap();
            let mlx = || {
                tachyon_mlx::qmm(&x, &wq, &scales, Some(&biases), true, 64, 4, "affine").unwrap()
            };
            let want = bits(&mlx());
            let mut line = format!("{n:>5}x{k:<5} M={m:>4}:");
            let t_mlx = time(|| (0..reps).map(|_| mlx()).collect()) / reps as f64;
            line += &format!(" mlx {:>7.3}", t_mlx);
            let floor_m = m - m % 32;
            if floor_m > 0 && floor_m != m {
                let xf = x
                    .slice(&[0, 0, 0], &[1, floor_m as i32, k as i32], &[1, 1, 1])
                    .unwrap();
                let xf = xf.astype(DType::BF16).unwrap();
                tachyon_mlx::eval(&[xf.try_clone().unwrap()]).unwrap();
                let t = time(|| {
                    (0..reps)
                        .map(|_| {
                            tachyon_mlx::qmm(
                                &xf,
                                &wq,
                                &scales,
                                Some(&biases),
                                true,
                                64,
                                4,
                                "affine",
                            )
                            .unwrap()
                        })
                        .collect()
                }) / reps as f64;
                line += &format!(" mlx(M={floor_m}) {t:>7.3}");
            }
            for tail in [32usize, 16, 8] {
                let kern = kernel(&format!("tq_qmm_{tail}_{suffix}"));
                let full = m / 32;
                let rest = m - full * 32;
                let tiles = full + rest.div_ceil(tail);
                let params: Vec<u8> = [k as i32, n as i32, m as i32, full as i32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let run = || {
                    kern.launch(
                        &[&wq, &scales, &biases, &x],
                        &[MetalOutput {
                            shape: vec![1, m, n],
                            dtype: DType::BF16,
                        }],
                        &params,
                        [(n.div_ceil(32) * 128) as u32, tiles as u32, 1],
                        [128, 1, 1],
                    )
                    .unwrap()
                    .remove(0)
                };
                let got = bits(&run());
                let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
                let t = time(|| (0..reps).map(|_| run()).collect()) / reps as f64;
                let mark = if same == want.len() { "=" } else { "!" };
                line += &format!(" | tail{tail} {mark}{} {t:>7.3}", want.len() - same);
            }
            println!("{line}");
        }
    }
}
