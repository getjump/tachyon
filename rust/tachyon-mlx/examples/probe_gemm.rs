use std::time::Instant;

use tachyon_core::DType;
use tachyon_mlx::MlxArray;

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

fn time(mut f: impl FnMut() -> MlxArray) -> f64 {
    let mut v = Vec::new();
    for i in 0..9 {
        let t = Instant::now();
        let y = f();
        tachyon_mlx::eval(&[y]).unwrap();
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
    let mut rng = Rng(7);
    for (n, k) in [(8192usize, 2048usize), (2048, 4096)] {
        let w = bf16(&[n, k], &mut rng, -0.05, 0.05);
        let (wq, scales, biases) = tachyon_mlx::quantize(&w, 64, 4, "affine").unwrap();
        let biases = biases.unwrap();
        let wd = wq
            .dequantize(&scales, Some(&biases), 64, 4, "affine")
            .unwrap();
        let wdt = wd.transpose(&[1, 0]).unwrap();
        tachyon_mlx::eval(&[
            wq.try_clone().unwrap(),
            scales.try_clone().unwrap(),
            biases.try_clone().unwrap(),
            wd.try_clone().unwrap(),
        ])
        .unwrap();
        for m in [1usize, 8, 16, 32, 33, 64, 128, 256, 512, 1024, 2048] {
            let x = bf16(&[1, m, k], &mut rng, -2.0, 2.0);
            tachyon_mlx::eval(&[x.try_clone().unwrap()]).unwrap();
            let q = || {
                tachyon_mlx::qmm(&x, &wq, &scales, Some(&biases), true, 64, 4, "affine").unwrap()
            };
            let want = q();
            let got = x.matmul(&wdt).unwrap();
            let fresh = || {
                let wd = wq
                    .dequantize(&scales, Some(&biases), 64, 4, "affine")
                    .unwrap();
                x.matmul(&wd.transpose(&[1, 0]).unwrap()).unwrap()
            };
            let (a, b) = (bits(&want), bits(&got));
            let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
            let tq = time(q);
            let tg = time(|| x.matmul(&wdt).unwrap());
            let tf = time(fresh);
            println!(
                "{n}x{k} M={m:>4}: equal {same:>8}/{:<8} qmm {tq:>7.3} ms, gemm (resident bf16) {tg:>7.3} ms, dequant+gemm {tf:>7.3} ms",
                a.len()
            );
        }
    }
}
