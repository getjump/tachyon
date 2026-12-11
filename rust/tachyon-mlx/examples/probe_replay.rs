fn main() {
    let n: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let r = tachyon_mlx::probe_replay(n);
    let per = |ms: f64| ms * 1e3 / n as f64;
    println!("n={n}");
    println!(
        "A graph:     build {:.3} us/op  encode {:.3} us/op  wait {:.3} ms",
        per(r[0]),
        per(r[1]),
        r[2]
    );
    println!(
        "B eval_gpu:  encode {:.3} us/op  wait {:.3} ms  bit-exact={}",
        per(r[3]),
        r[4],
        r[5]
    );
    println!(
        "C raw+alloc: encode {:.3} us/op  wait {:.3} ms",
        per(r[6]),
        r[7]
    );
    println!(
        "D raw:       encode {:.3} us/op  wait {:.3} ms",
        per(r[8]),
        r[9]
    );
}
