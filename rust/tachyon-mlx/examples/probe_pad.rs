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
    for i in 0..15 {
        let t = Instant::now();
        let y = f();
        tachyon_mlx::eval(&[y]).unwrap();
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
    let mut rng = Rng(9);
    for (n, k) in [
        (8192usize, 2048usize),
        (4096, 2048),
        (2048, 4096),
        (264, 8192),
        (8192, 256),
        (512, 2048),
        (2048, 512),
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
        for m in [
            12usize, 17, 20, 24, 33, 40, 47, 63, 100, 129, 200, 511, 1023,
        ] {
            let padded_m = m.div_ceil(32) * 32;
            let x = bf16(&[1, m, k], &mut rng, -2.0, 2.0);
            let zeros = MlxArray::zeros(&[1, padded_m - m, k], DType::BF16).unwrap();
            tachyon_mlx::eval(&[x.try_clone().unwrap(), zeros.try_clone().unwrap()]).unwrap();
            let q = |x: &MlxArray| {
                tachyon_mlx::qmm(x, &wq, &scales, Some(&biases), true, 64, 4, "affine").unwrap()
            };
            let pad = || {
                let xp = tachyon_mlx::concatenate(&[&x, &zeros], 1).unwrap();
                q(&xp)
                    .slice(&[0, 0, 0], &[1, m as i32, n as i32], &[1, 1, 1])
                    .unwrap()
            };
            let (a, b) = (bits(&q(&x)), bits(&pad()));
            let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
            let tq = time(|| q(&x));
            let tp = time(pad);
            println!(
                "{n:>5}x{k:<5} M={m:>4} -> {padded_m:>4}: equal {same:>7}/{:<7} plain {tq:>6.3} ms, padded {tp:>6.3} ms ({:+.0}%)",
                a.len(),
                (tp / tq - 1.0) * 100.0
            );
        }
    }
}
