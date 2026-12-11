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
    acc = acc * 0.999f + 1e-3f;
  }
  out[tid.x] = acc;
}
"#;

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
    for a in [&w, &scales, &biases] {
        a.eval().unwrap();
    }
    Lin { w, scales, biases }
}

fn qmm(l: &Lin, x: &MlxArray) -> MlxArray {
    tachyon_mlx::qmm(x, &l.w, &l.scales, Some(&l.biases), true, 64, 4, "affine").unwrap()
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

struct Bench {
    spin: FusedKernel,
    seed: MlxArray,
    heat_ms: f64,
}

impl Bench {
    /// A busy GPU for `heat_ms`, then `width` bf16 values that depend on it.
    fn hot_input(&self, width: usize) -> MlxArray {
        let threads = 65536usize;
        let mut cur = self.seed.try_clone().unwrap();
        let links = (self.heat_ms / 2.0).ceil() as usize;
        for _ in 0..links {
            cur = spin(&self.spin, &cur, threads, 20000);
        }
        cur.slice(&[0], &[width as i32], &[1])
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
            .reshape(&[1, 1, width as i64])
            .unwrap()
    }

    fn time(outs: Vec<MlxArray>) -> f64 {
        let refs: Vec<&MlxArray> = outs.iter().collect();
        tachyon_mlx::async_eval(&refs).unwrap();
        let t = Instant::now();
        tachyon_mlx::eval(&outs).unwrap();
        t.elapsed().as_secs_f64() * 1e6
    }

    /// Microseconds the chain adds after the heat-up, per link.
    fn run(
        &self,
        name: &str,
        width: usize,
        links: usize,
        chain: impl Fn(MlxArray) -> Vec<MlxArray>,
    ) {
        let reps = 9;
        let mut base = Vec::new();
        let mut full = Vec::new();
        for _ in 0..reps {
            base.push(Self::time(vec![self.hot_input(width)]));
            full.push(Self::time(chain(self.hot_input(width))));
        }
        base.sort_by(f64::total_cmp);
        full.sort_by(f64::total_cmp);
        let b = base[reps / 2];
        let f = full[reps / 2];
        println!(
            "{name:<52} heat {:>7.0} us  chain {:>8.1} us  per link {:>7.2} us",
            b,
            f - b,
            (f - b) / links as f64
        );
    }
}

fn main() {
    let source = format!("{METAL_PREAMBLE}\n{SRC}");
    let spin_k = tachyon_mlx::fused_kernel("probe_latency", &source, "probe_spin", MathMode::Safe)
        .expect("spin");
    let seed = MlxArray::zeros(&[65536], DType::F32).unwrap();
    seed.eval().unwrap();
    let heat_ms: f64 = std::env::var("HEAT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16.0);
    let bench = Bench {
        spin: spin_k,
        seed,
        heat_ms,
    };
    let mut rng = Lcg(7);

    let k = &bench.spin;
    bench.run("noop spin t=32 x200", 32, 200, |x| {
        let mut cur = x.astype(DType::F32).unwrap().reshape(&[32]).unwrap();
        for _ in 0..200 {
            cur = spin(k, &cur, 32, 0);
        }
        vec![cur]
    });
    bench.run("spin t=32 it=2000 x100", 32, 100, |x| {
        let mut cur = x.astype(DType::F32).unwrap().reshape(&[32]).unwrap();
        for _ in 0..100 {
            cur = spin(k, &cur, 32, 2000);
        }
        vec![cur]
    });
    bench.run("mlx add x200 (2048)", 2048, 200, |x| {
        let mut cur = x.try_clone().unwrap();
        for _ in 0..200 {
            cur = cur.add(&x).unwrap();
        }
        vec![cur]
    });
    bench.run("mlx sigmoid x200 (2048)", 2048, 200, |x| {
        let mut cur = x;
        for _ in 0..200 {
            cur = cur.sigmoid().unwrap();
        }
        vec![cur]
    });
    bench.run("mlx add x200 (8192)", 8192, 200, |x| {
        let mut cur = x.try_clone().unwrap();
        for _ in 0..200 {
            cur = cur.add(&x).unwrap();
        }
        vec![cur]
    });
    for (dim, n) in [
        (256usize, 40usize),
        (512, 40),
        (1024, 40),
        (2048, 40),
        (4096, 40),
    ] {
        let layers: Vec<Lin> = (0..n).map(|_| lin(&mut rng, dim, dim)).collect();
        let mb = (dim * dim / 2 + dim * dim / 16) as f64 / 1e6;
        bench.run(&format!("qmm {dim}x{dim} ({mb:.2} MB) x{n}"), dim, n, |x| {
            let mut cur = x;
            for l in &layers {
                cur = qmm(l, &cur);
            }
            vec![cur]
        });
    }
    for (rows, mid, k, n) in [
        (260usize, 256usize, 8192usize, 40usize),
        (512, 512, 2048, 40),
        (4096, 4096, 2048, 40),
        (8192, 8192, 2048, 20),
    ] {
        let a: Vec<Lin> = (0..n).map(|_| lin(&mut rng, rows, k)).collect();
        let b: Vec<Lin> = (0..n).map(|_| lin(&mut rng, k, mid)).collect();
        let cut = |y: MlxArray| -> MlxArray {
            if rows == mid {
                y
            } else {
                y.slice(&[0, 0, 0], &[1, 1, mid as i32], &[1, 1, 1])
                    .unwrap()
            }
        };
        bench.run(&format!("qmm pair {k}->{rows}->{k} x{n}"), k, n, |x| {
            let mut cur = x;
            for (a, b) in a.iter().zip(&b) {
                cur = qmm(b, &cut(qmm(a, &cur)));
            }
            vec![cur]
        });
    }
}
