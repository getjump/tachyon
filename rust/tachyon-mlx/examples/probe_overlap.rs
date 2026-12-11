use std::time::Instant;

use tachyon_core::DType;
use tachyon_mlx::{FusedKernel, METAL_PREAMBLE, MathMode, MetalOutput, MlxArray};

const SRC: &str = r#"
struct SpinParams { int iters; };

[[kernel]] void probe_spin(
    const device float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    const constant SpinParams& p [[buffer(2)]],
    uint3 tid [[thread_position_in_grid]]) {
  float acc = in[tid.x];
  for (int i = 0; i < p.iters; i++) {
    acc = acc * 1.0000001f + 1e-7f;
  }
  out[tid.x] = acc;
}

[[kernel]] void probe_stream(
    const device float* in [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    const constant SpinParams& p [[buffer(3)]],
    uint3 tid [[thread_position_in_grid]]) {
  const device uint32_t* row = w + tid.x * p.iters;
  uint acc = 0;
  for (int i = 0; i < p.iters; i++) {
    acc += row[i];
  }
  out[tid.x] = in[tid.x] + float(acc & 1);
}
"#;

fn run(name: &str, reps: usize, mut build: impl FnMut() -> Vec<MlxArray>) {
    let mut best = f64::MAX;
    let mut all = Vec::new();
    for _ in 0..reps {
        let outs = build();
        let refs: Vec<&MlxArray> = outs.iter().collect();
        tachyon_mlx::async_eval(&refs).unwrap();
        let t = Instant::now();
        tachyon_mlx::eval(&outs).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        best = best.min(ms);
        all.push(ms);
    }
    all.sort_by(f64::total_cmp);
    println!(
        "{name:<58} min {best:>8.3} ms  med {:>8.3} ms",
        all[all.len() / 2]
    );
}

fn spin(k: &FusedKernel, x: &MlxArray, threads: usize, iters: i32) -> MlxArray {
    k.launch(
        &[x],
        &[MetalOutput {
            shape: vec![threads],
            dtype: DType::F32,
        }],
        &iters.to_le_bytes(),
        [threads as u32, 1, 1],
        [32, 1, 1],
    )
    .unwrap()
    .remove(0)
}

fn stream(k: &FusedKernel, x: &MlxArray, w: &MlxArray, threads: usize, words: i32) -> MlxArray {
    k.launch(
        &[x, w],
        &[MetalOutput {
            shape: vec![threads],
            dtype: DType::F32,
        }],
        &words.to_le_bytes(),
        [threads as u32, 1, 1],
        [32, 1, 1],
    )
    .unwrap()
    .remove(0)
}

struct Lcg(u64);

impl Lcg {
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

struct Lin {
    w: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
}

fn lin(rng: &mut Lcg, n: usize, k: usize) -> Lin {
    let words: Vec<u8> = (0..n * k / 8)
        .flat_map(|_| rng.next().to_le_bytes())
        .collect();
    let w = MlxArray::from_bytes(&[n, k / 8], DType::U32, &words).unwrap();
    let groups = n * k / 64;
    let sv: Vec<f32> = (0..groups).map(|_| 0.0005 + 0.001 * rng.unit()).collect();
    let bv: Vec<f32> = (0..groups).map(|_| -0.0075 - 0.001 * rng.unit()).collect();
    let scales = MlxArray::from_f32(&[n, k / 64], &sv)
        .unwrap()
        .astype(DType::BF16)
        .unwrap();
    let biases = MlxArray::from_f32(&[n, k / 64], &bv)
        .unwrap()
        .astype(DType::BF16)
        .unwrap();
    tachyon_mlx::eval(&[
        w.try_clone().unwrap(),
        scales.try_clone().unwrap(),
        biases.try_clone().unwrap(),
    ])
    .unwrap();
    Lin { w, scales, biases }
}

fn qmm(l: &Lin, x: &MlxArray) -> MlxArray {
    tachyon_mlx::qmm(x, &l.w, &l.scales, Some(&l.biases), true, 64, 4, "affine").unwrap()
}

fn qmm_probe() {
    let mut rng = Lcg(7);
    for (dim, n) in [
        (256usize, 40usize),
        (512, 40),
        (1024, 40),
        (2048, 40),
        (4096, 40),
        (8192, 16),
    ] {
        let layers: Vec<Lin> = (0..n).map(|_| lin(&mut rng, dim, dim)).collect();
        let vals: Vec<f32> = (0..dim).map(|_| rng.unit() - 0.5).collect();
        let x = MlxArray::from_f32(&[1, 1, dim], &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap();
        x.eval().unwrap();
        let mb = (dim * dim / 2 + dim * dim / 16) as f64 / 1e6;
        run(
            &format!("qmm {dim}x{dim} ({mb:.2} MB) x{n} independent"),
            12,
            || layers.iter().map(|l| qmm(l, &x)).collect(),
        );
        run(
            &format!("qmm {dim}x{dim} ({mb:.2} MB) x{n} chained"),
            12,
            || {
                let mut cur = qmm(&layers[0], &x);
                for l in &layers[1..] {
                    cur = qmm(l, &cur);
                }
                vec![cur]
            },
        );
    }
    for (rows, mid, k, n) in [
        (260usize, 256usize, 8192usize, 40usize),
        (512, 512, 2048, 40),
        (4096, 4096, 2048, 40),
    ] {
        let a: Vec<Lin> = (0..n).map(|_| lin(&mut rng, rows, k)).collect();
        let b: Vec<Lin> = (0..n).map(|_| lin(&mut rng, k, mid)).collect();
        let vals: Vec<f32> = (0..k).map(|_| rng.unit() - 0.5).collect();
        let x = MlxArray::from_f32(&[1, 1, k], &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap();
        x.eval().unwrap();
        let cut = |y: MlxArray| -> MlxArray {
            if rows == mid {
                y
            } else {
                y.slice(&[0, 0, 0], &[1, 1, mid as i32], &[1, 1, 1])
                    .unwrap()
            }
        };
        run(
            &format!("qmm pair {k}->{rows}->{k} x{n} independent"),
            12,
            || {
                a.iter()
                    .zip(&b)
                    .map(|(a, b)| qmm(b, &cut(qmm(a, &x))))
                    .collect()
            },
        );
        run(
            &format!("qmm pair {k}->{rows}->{k} x{n} chained"),
            12,
            || {
                let mut cur = x.try_clone().unwrap();
                for (a, b) in a.iter().zip(&b) {
                    cur = qmm(b, &cut(qmm(a, &cur)));
                }
                vec![cur]
            },
        );
        run(
            &format!("qmm first-only {k}->{rows} x{n} independent"),
            12,
            || a.iter().map(|a| qmm(a, &x)).collect(),
        );
        run(
            &format!("qmm second-only {mid}->{k} x{n} independent"),
            12,
            || {
                let low = x
                    .slice(&[0, 0, 0], &[1, 1, mid as i32], &[1, 1, 1])
                    .unwrap();
                b.iter().map(|b| qmm(b, &low)).collect()
            },
        );
    }
}

fn main() {
    if std::env::var_os("PROBE_QMM").is_some() {
        qmm_probe();
        return;
    }
    let source = format!("{METAL_PREAMBLE}\n{SRC}");
    let k = tachyon_mlx::fused_kernel("probe_overlap", &source, "probe_spin", MathMode::Safe)
        .expect("spin");
    let ks = tachyon_mlx::fused_kernel("probe_overlap", &source, "probe_stream", MathMode::Safe)
        .expect("stream");
    let n = 200usize;
    for (threads, iters) in [
        (32usize, 0i32),
        (32, 2000),
        (32, 20000),
        (2048, 2000),
        (65536, 200),
    ] {
        let x = MlxArray::zeros(&[threads], DType::F32).unwrap();
        x.eval().unwrap();
        run(
            &format!("spin t={threads} it={iters} x{n} independent"),
            12,
            || (0..n).map(|_| spin(&k, &x, threads, iters)).collect(),
        );
        run(
            &format!("spin t={threads} it={iters} x{n} chained"),
            12,
            || {
                let mut cur = spin(&k, &x, threads, iters);
                for _ in 1..n {
                    cur = spin(&k, &cur, threads, iters);
                }
                vec![cur]
            },
        );
    }
    let n = 40usize;
    for (threads, words) in [(64usize, 4096i32), (2048, 128), (2048, 2048), (16384, 256)] {
        let bytes = threads * words as usize * 4;
        let mats: Vec<MlxArray> = (0..n)
            .map(|i| {
                let data: Vec<u8> = (0..bytes)
                    .map(|j| ((i * 31 + j * 7) & 0xff) as u8)
                    .collect();
                let w = MlxArray::from_bytes(&[bytes / 4], DType::U32, &data).unwrap();
                w.eval().unwrap();
                w
            })
            .collect();
        let x = MlxArray::zeros(&[threads], DType::F32).unwrap();
        x.eval().unwrap();
        let mb = bytes as f64 / 1e6;
        run(
            &format!("stream t={threads} {mb:.2} MB x{n} independent"),
            12,
            || {
                mats.iter()
                    .map(|w| stream(&ks, &x, w, threads, words))
                    .collect()
            },
        );
        run(
            &format!("stream t={threads} {mb:.2} MB x{n} chained"),
            12,
            || {
                let mut cur = stream(&ks, &x, &mats[0], threads, words);
                for w in &mats[1..] {
                    cur = stream(&ks, &cur, w, threads, words);
                }
                vec![cur]
            },
        );
    }
}
