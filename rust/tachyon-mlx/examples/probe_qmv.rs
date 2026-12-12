use tachyon_core::DType;
use tachyon_mlx::{MathMode, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg};

const IMPL: &str = r#"
template <typename T, int group_size, int bits>
METAL_FUNC void t_qmv_fast(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    int in_vec_size,
    int out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int packs_per_thread = bits <= 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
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

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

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
"#;

const BODY: &str = r#"
  t_qmv_fast<bfloat16_t, 64, 4>(
      w, scales, biases, x, y, K, N,
      threadgroup_position_in_grid,
      simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup);
"#;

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
    let mut rng = Rng(42);
    for mode in [MathMode::Safe, MathMode::Fast] {
        let options = MetalKernelOptions {
            header: header.clone(),
            math_mode: mode,
            ..MetalKernelOptions::default()
        };
        let kernel = tachyon_mlx::metal_kernel(
            "t_qmv_probe",
            &["w", "scales", "biases", "x"],
            &["y"],
            BODY,
            &options,
        )
        .expect("kernel");
        for (k, n) in [
            (2048usize, 8192usize),
            (4096, 2048),
            (8192, 256),
            (512, 2048),
        ] {
            let words: Vec<u8> = (0..n * k / 8)
                .flat_map(|_| rng.next().to_le_bytes())
                .collect();
            let w = MlxArray::from_bytes(&[n, k / 8], DType::U32, &words).unwrap();
            let scales = bf16(&[n, k / 64], &mut rng, 0.002, 0.03);
            let biases = bf16(&[n, k / 64], &mut rng, -0.2, 0.0);
            let mut mismatches = 0usize;
            let mut total = 0usize;
            let mut max_abs = 0f32;
            for _ in 0..20 {
                let x = bf16(&[1, 1, k], &mut rng, -3.0, 3.0);
                let want = tachyon_mlx::qmm(&x, &w, &scales, Some(&biases), true, 64, 4, "affine")
                    .unwrap();
                let got = kernel
                    .apply(
                        &[&w, &scales, &biases, &x],
                        &[MetalOutput {
                            shape: vec![1, 1, n],
                            dtype: DType::BF16,
                        }],
                        [32, (n / 4) as i32, 1],
                        [32, 2, 1],
                        &[
                            ("K", TemplateArg::Int(k as i32)),
                            ("N", TemplateArg::Int(n as i32)),
                        ],
                        None,
                        false,
                    )
                    .unwrap();
                let a = want.astype(DType::F32).unwrap().to_vec_f32().unwrap();
                let b = got[0].astype(DType::F32).unwrap().to_vec_f32().unwrap();
                for (p, q) in a.iter().zip(&b) {
                    total += 1;
                    if p.to_bits() != q.to_bits() {
                        mismatches += 1;
                        max_abs = max_abs.max((p - q).abs());
                    }
                }
            }
            println!("{mode:?} K={k} N={n}: {mismatches}/{total} mismatches, max abs {max_abs:e}");
        }
    }
}
