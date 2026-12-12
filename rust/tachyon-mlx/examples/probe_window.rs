use std::time::Instant;

use tachyon_core::DType;
use tachyon_mlx::{MathMode, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg};

const IMPL: &str = r#"
template <typename T, int group_size, int bits>
METAL_FUNC void t_side(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    const device int* off,
    device T* y,
    int in_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int packs_per_thread = 2;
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
  const int src_row = off[0] + out_row;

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
"#;

const SIDE: &str = r#"
  t_side<bfloat16_t, 64, 4>(
      w, scales, biases, x, off, y, K,
      threadgroup_position_in_grid,
      simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup);
"#;

const LAT: &str = r#"
  uint lid = thread_index_in_simdgroup;
  float a = v[lid];
  for (int r = 0; r < R; r++) {
    a = a * 0.999f + 0.001f;
  }
  out[lid] = a;
"#;

const LAT_DEP: &str = r#"
  uint lid = thread_index_in_simdgroup;
  float a = v[lid] + static_cast<float>(dep[0]) * 0.0f;
  for (int r = 0; r < R; r++) {
    a = a * 0.999f + 0.001f;
  }
  out[lid] = a;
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
    let options = MetalKernelOptions {
        header: format!("{helpers}\n{IMPL}\n"),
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
    let start = MlxArray::from_f32(&[32], &[0.5; 32]).unwrap();
    let links = 240usize;
    let offs: Vec<MlxArray> = (0..links)
        .map(|i| {
            let row = ((i * 8192) % (n - 16384)) as i32;
            let bytes: Vec<u8> = (0..8).flat_map(|_| row.to_le_bytes()).collect();
            MlxArray::from_bytes(&[8], DType::I32, &bytes).unwrap()
        })
        .collect();
    let mut warm = vec![
        w.try_clone().unwrap(),
        scales.try_clone().unwrap(),
        biases.try_clone().unwrap(),
        x.try_clone().unwrap(),
        start.try_clone().unwrap(),
    ];
    warm.extend(offs.iter().map(|o| o.try_clone().unwrap()));
    tachyon_mlx::eval(&warm).unwrap();

    let side = tachyon_mlx::metal_kernel(
        "t_side",
        &["w", "scales", "biases", "x", "off"],
        &["y"],
        SIDE,
        &options,
    )
    .expect("side");
    let lat = tachyon_mlx::metal_kernel("t_lat", &["v"], &["out"], LAT, &options).expect("lat");
    let lat_dep =
        tachyon_mlx::metal_kernel("t_lat_dep", &["v", "dep"], &["out"], LAT_DEP, &options)
            .expect("lat dep");
    let float32 = |n: usize| MetalOutput {
        shape: vec![n],
        dtype: DType::F32,
    };

    let run = |spin: i32, rows: usize, joined: bool| -> f64 {
        let mut times = Vec::new();
        for _ in 0..7 {
            let mut v = start.try_clone().unwrap();
            let mut pending: Option<MlxArray> = None;
            let mut tail = Vec::new();
            for off in &offs {
                let args = [("R", TemplateArg::Int(spin))];
                let next = match pending.take() {
                    Some(dep) if joined => lat_dep
                        .apply(
                            &[&v, &dep],
                            &[float32(32)],
                            [32, 1, 1],
                            [32, 1, 1],
                            &args,
                            None,
                            false,
                        )
                        .unwrap(),
                    other => {
                        tail.extend(other);
                        lat.apply(
                            &[&v],
                            &[float32(32)],
                            [32, 1, 1],
                            [32, 1, 1],
                            &args,
                            None,
                            false,
                        )
                        .unwrap()
                    }
                };
                if rows > 0 {
                    let y = side
                        .apply(
                            &[&w, &scales, &biases, &x, off],
                            &[MetalOutput {
                                shape: vec![rows],
                                dtype: DType::BF16,
                            }],
                            [32, (rows / 4) as i32, 1],
                            [32, 2, 1],
                            &[("K", TemplateArg::Int(k as i32))],
                            None,
                            false,
                        )
                        .unwrap();
                    pending = y.into_iter().next();
                }
                v = next.into_iter().next().unwrap();
            }
            let mut outs = vec![v];
            outs.extend(pending);
            outs.extend(tail);
            let refs: Vec<&MlxArray> = outs.iter().collect();
            tachyon_mlx::async_eval(&refs).unwrap();
            let t = Instant::now();
            tachyon_mlx::eval(&outs).unwrap();
            times.push(t.elapsed().as_secs_f64() * 1e6 / links as f64);
        }
        median(times)
    };

    let _ = run(1000, 2048, true);
    for spin in [250, 1000, 2000, 4000] {
        let base = run(spin, 0, false);
        println!("spin {spin:>5}: chain alone {base:>7.2} us per link");
        for rows in [512usize, 1024, 2048, 4096, 8192] {
            let mb = (rows * k / 2 + 2 * rows * k / 64 * 2) as f64 / 1e6;
            let joined = run(spin, rows, true);
            let loose = run(spin, rows, false);
            println!(
                "  side {rows:>5} rows ({mb:>5.2} MB): in window {joined:>7.2} us, after chain {loose:>7.2} us per link"
            );
        }
    }
    let _ = lat_dep;
}
