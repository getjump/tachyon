use std::time::Instant;

use tachyon_core::DType;
use tachyon_mlx::{MathMode, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg};

const IMPL: &str = r#"
template <typename T, int group_size, int bits, int RPS>
METAL_FUNC void t_qmv_mod(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    int in_vec_size,
    int out_vec_size,
    int row_mod,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = RPS;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;
  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int src_row = row_mod > 0 ? out_row % row_mod : out_row;

  ws += src_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += src_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += src_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += simd_lid * values_per_thread;
  y += out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);
    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device T* sl = scales + row * in_vec_size_g;
      const device T* bl = biases + row * in_vec_size_g;
      U s = sl[0];
      U b = bl[0];
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

template <int RPS>
METAL_FUNC void t_stream(
    const device uint32_t* w,
    device float* y,
    int in_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  const int words = in_vec_size / 8;
  const int out_row = tid.y * (2 * RPS) + simd_gid * RPS;
  const device uint32_t* p = w + out_row * words + simd_lid;
  uint acc[RPS] = {0};
  for (int k = 0; k < words; k += 32) {
    for (int row = 0; row < RPS; row++) {
      acc[row] ^= p[row * words + k];
    }
  }
  for (int row = 0; row < RPS; row++) {
    uint v = simd_xor(acc[row]);
    if (simd_lid == 0) {
      y[out_row + row] = float(v & 0xffff);
    }
  }
}
"#;

fn body(rps: usize) -> String {
    format!(
        r#"
  t_qmv_mod<bfloat16_t, 64, 4, {rps}>(
      w, scales, biases, x, y, K, N, MOD,
      threadgroup_position_in_grid,
      simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup);
"#
    )
}

fn stream_body(rps: usize) -> String {
    format!(
        r#"
  t_stream<{rps}>(
      w, y, K,
      threadgroup_position_in_grid,
      simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup);
"#
    )
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let dir = std::env::var("MLX_KERNELS_DIR").unwrap_or_else(|_| {
        concat!(
            env!("TACHYON_MLX_ROOT"),
            "/include/mlx/backend/metal/kernels"
        )
        .into()
    });
    let quantized = std::fs::read_to_string(format!("{dir}/quantized.h")).expect("quantized.h");
    let lines: Vec<&str> = quantized.lines().collect();
    let helpers = [&lines[9..121], &lines[220..335]].concat().join("\n");
    let header = format!("{helpers}\n{IMPL}\n");
    let options = MetalKernelOptions {
        header: header.clone(),
        math_mode: MathMode::Safe,
        ..MetalKernelOptions::default()
    };
    let mut rng = Rng(42);
    let k = 2048usize;
    let n = 131072usize;
    let words: Vec<u8> = (0..n * k / 8)
        .flat_map(|_| rng.next().to_le_bytes())
        .collect();
    let w = MlxArray::from_bytes(&[n, k / 8], DType::U32, &words).unwrap();
    let scales = bf16(&[n, k / 64], &mut rng, 0.002, 0.03);
    let biases = bf16(&[n, k / 64], &mut rng, -0.2, 0.0);
    let x = bf16(&[1, 1, k], &mut rng, -3.0, 3.0);
    tachyon_mlx::eval(&[
        w.try_clone().unwrap(),
        scales.try_clone().unwrap(),
        biases.try_clone().unwrap(),
        x.try_clone().unwrap(),
    ])
    .unwrap();
    let mb = (n * k / 2 + 2 * n * k / 64 * 2) as f64 / 1e6;
    println!("rows {n}, K {k}: {mb:.1} MB of weights, scales and biases");
    for rps in [4usize, 1, 2, 4, 8] {
        let kernel = tachyon_mlx::metal_kernel(
            &format!("t_qmv_mod_{rps}"),
            &["w", "scales", "biases", "x"],
            &["y"],
            &body(rps),
            &options,
        )
        .expect("kernel");
        for modulo in [0usize, 32, 0, 4096] {
            let mut times = Vec::new();
            for _ in 0..15 {
                let got = kernel
                    .apply(
                        &[&w, &scales, &biases, &x],
                        &[MetalOutput {
                            shape: vec![1, 1, n],
                            dtype: DType::BF16,
                        }],
                        [32, (n / rps) as i32, 1],
                        [32, 2, 1],
                        &[
                            ("K", TemplateArg::Int(k as i32)),
                            ("N", TemplateArg::Int(n as i32)),
                            ("MOD", TemplateArg::Int(modulo as i32)),
                        ],
                        None,
                        false,
                    )
                    .unwrap();
                let t = Instant::now();
                tachyon_mlx::eval(&got).unwrap();
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let us = median(times);
            println!(
                "qmv rows/simdgroup {rps:>2} mod {modulo:>5}: {us:>8.1} us, {:>6.1} GB/s equivalent",
                mb / us * 1e3
            );
        }
    }
    for rps in [4usize, 16] {
        let kernel = tachyon_mlx::metal_kernel(
            &format!("t_stream_{rps}"),
            &["w"],
            &["y"],
            &stream_body(rps),
            &options,
        )
        .expect("kernel");
        let mut times = Vec::new();
        for _ in 0..15 {
            let got = kernel
                .apply(
                    &[&w],
                    &[MetalOutput {
                        shape: vec![1, 1, n],
                        dtype: DType::F32,
                    }],
                    [32, (n / rps) as i32, 1],
                    [32, 2, 1],
                    &[("K", TemplateArg::Int(k as i32))],
                    None,
                    false,
                )
                .unwrap();
            let t = Instant::now();
            tachyon_mlx::eval(&got).unwrap();
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let us = median(times);
        let wmb = (n * k / 2) as f64 / 1e6;
        println!(
            "stream rows/simdgroup {rps:>2}: {us:>8.1} us, {:>6.1} GB/s",
            wmb / us * 1e3
        );
    }
}
