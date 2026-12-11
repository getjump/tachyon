use std::time::Instant;

use tachyon_core::DType;
use tachyon_mlx::{METAL_QMM, MathMode, MetalOutput, MlxArray};

const KERNEL: &str = r#"
template <const int BM, const int BN, const int BK, const int WM, const int WN, const bool aligned_N>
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
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  typedef bfloat16_t T;
  constexpr int group_size = 64;
  constexpr int bits = 4;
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
  const int y_row = tid.y * BM;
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
};

#define TQ_TILE(name, BM, BN, BK, WM, WN, AL)                               \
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
    threadgroup bfloat16_t Xs[BM * (BK + 8)];                               \
    threadgroup bfloat16_t Ws[BN * (BK + 8)];                               \
    tq_qmm_t<BM, BN, BK, WM, WN, AL>(                                       \
        w, scales, biases, x, y, Xs, Ws, p.K, p.N, p.M, tid, simd_gid,      \
        simd_lid);                                                          \
  }
"#;

const VARIANTS: &[(usize, usize, usize, usize, usize)] = &[
    (32, 32, 32, 2, 2),
    (32, 32, 64, 2, 2),
    (64, 32, 32, 2, 2),
    (32, 64, 32, 2, 2),
    (64, 64, 32, 2, 2),
    (64, 32, 64, 2, 2),
    (64, 64, 64, 2, 2),
    (64, 64, 32, 2, 4),
    (128, 32, 32, 4, 1),
];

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
    for i in 0..9 {
        let t = Instant::now();
        let y = f();
        tachyon_mlx::eval(&y).unwrap();
        if i >= 2 {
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
    let mut source = format!("{METAL_QMM}\n{KERNEL}\n");
    let mut names = Vec::new();
    for &(bm, bn, bk, wm, wn) in VARIANTS {
        for al in [true, false] {
            let name = format!(
                "tq_tile_{bm}_{bn}_{bk}_{wm}{wn}_{}",
                if al { "a" } else { "u" }
            );
            source += &format!("TQ_TILE({name}, {bm}, {bn}, {bk}, {wm}, {wn}, {al})\n");
            names.push(name);
        }
    }
    let kernels: Vec<_> = names
        .iter()
        .map(|n| {
            tachyon_mlx::fused_kernel("tq_probe_tile", &source, n, MathMode::Safe)
                .unwrap_or_else(|e| panic!("{n}: {e:?}"))
        })
        .collect();
    let reps = 10usize;
    let mut rng = Rng(11);
    for (n, k) in [
        (8192usize, 2048usize),
        (4096, 2048),
        (2048, 4096),
        (8192, 256),
        (260, 8192),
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
        for m in [128usize, 512, 1023] {
            let x = bf16(&[1, m, k], &mut rng, -2.0, 2.0);
            tachyon_mlx::eval(&[x.try_clone().unwrap()]).unwrap();
            let mlx = || {
                tachyon_mlx::qmm(&x, &wq, &scales, Some(&biases), true, 64, 4, "affine").unwrap()
            };
            let want = bits(&mlx());
            let t_mlx = time(|| (0..reps).map(|_| mlx()).collect()) / reps as f64;
            let flops = 2.0 * (m * n * k) as f64;
            let mut line = format!(
                "{n:>5}x{k:<5} M={m:>4}: mlx {t_mlx:>6.3} ms {:>4.1} TF",
                flops / t_mlx / 1e9
            );
            for (i, &(bm, bn, bk, wm, wn)) in VARIANTS.iter().enumerate() {
                let aligned = n % bn == 0;
                let kern = &kernels[2 * i + if aligned { 0 } else { 1 }];
                let params: Vec<u8> = [k as i32, n as i32, m as i32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let threads = (wm * wn * 32) as u32;
                let run = || {
                    kern.launch(
                        &[&wq, &scales, &biases, &x],
                        &[MetalOutput {
                            shape: vec![1, m, n],
                            dtype: DType::BF16,
                        }],
                        &params,
                        [n.div_ceil(bn) as u32 * threads, m.div_ceil(bm) as u32, 1],
                        [threads, 1, 1],
                    )
                    .unwrap()
                    .remove(0)
                };
                let got = bits(&run());
                let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                let t = time(|| (0..reps).map(|_| run()).collect()) / reps as f64;
                line += &format!(
                    " | {bm}x{bn}x{bk}/{wm}{wn} {}{t:>6.3}",
                    if bad == 0 { "=" } else { "!" }
                );
            }
            println!("{line}");
        }
    }
}
