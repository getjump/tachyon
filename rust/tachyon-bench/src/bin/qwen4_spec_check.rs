//! `Model::verify` against plain decode steps, bit for bit.
//!
//! Decodes the golden prompt greedily one token at a time, keeping every
//! step's logits, then replays the same tokens two at a time through
//! `verify`, taking the partial cache (a rejected draft) every third pair.
//! Prints the number of logits that differ in any bit and the time of both
//! passes, split into graph building, encoding and the wait for the GPU.

use std::path::PathBuf;
use std::time::Instant;

use tachyon_model::qwen4::{Cache, Model};

fn checkpoint() -> PathBuf {
    std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| dirs_home().join(".cache/qwen4-35b"))
}

fn dirs_home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME"))
}

fn golden_prompt() -> Vec<u32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden/prompt_ids.json");
    let text = std::fs::read_to_string(path).expect("prompt_ids.json");
    text.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|v| v.trim().parse::<u32>().expect("id"))
        .collect()
}

fn bits(a: &tachyon_mlx::MlxArray) -> Vec<u32> {
    a.astype(tachyon_core::DType::F32)
        .expect("f32")
        .to_vec_f32()
        .expect("read")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn row(a: &tachyon_mlx::MlxArray, r: usize) -> tachyon_mlx::MlxArray {
    let v = a.shape()[2] as i32;
    a.slice(&[0, r as i32, 0], &[1, r as i32 + 1, v], &[1, 1, 1])
        .expect("row")
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[derive(Default)]
struct Split {
    build: Vec<f64>,
    encode: Vec<f64>,
    wait: Vec<f64>,
}

impl Split {
    fn push(&mut self, t: [Instant; 4]) {
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        self.build.push(ms(t[0], t[1]));
        self.encode.push(ms(t[1], t[2]));
        self.wait.push(ms(t[2], t[3]));
    }

    fn line(self, name: &str) -> String {
        format!(
            "{name}_build_ms={:.2} {name}_encode_ms={:.2} {name}_wait_ms={:.2}",
            median(self.build),
            median(self.encode),
            median(self.wait)
        )
    }
}

fn prefill(model: &Model, prompt: &[u32]) -> (Cache, u32) {
    let mut cache = model.new_cache();
    let split = prompt.len() - 1;
    model
        .forward_cached(&mut cache, &prompt[..split])
        .expect("prefill");
    let logits = model
        .forward_cached(&mut cache, &prompt[split..])
        .expect("last prompt token");
    (
        cache,
        logits.argmax().expect("argmax").item_i32().expect("id") as u32,
    )
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let steps: usize = std::env::var("TACHYON_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let model = Model::load_dir(checkpoint()).expect("load");
    let prompt = golden_prompt();

    let (mut cache, first) = prefill(&model, &prompt);
    let mut tokens = vec![first];
    let mut want = Vec::with_capacity(steps);
    let mut plain_split = Split::default();
    let t = Instant::now();
    for _ in 0..steps {
        let t0 = Instant::now();
        let logits = model
            .forward_cached(&mut cache, &[*tokens.last().unwrap()])
            .expect("step");
        let idx = logits.argmax().expect("argmax");
        let t1 = Instant::now();
        tachyon_mlx::async_eval(&[&idx]).expect("eval");
        let t2 = Instant::now();
        let next = idx.item_i32().expect("id") as u32;
        plain_split.push([t0, t1, t2, Instant::now()]);
        want.push(bits(&logits));
        tokens.push(next);
    }
    let plain_ms = t.elapsed().as_secs_f64() * 1e3;

    let (mut cache, again) = prefill(&model, &prompt);
    assert_eq!(again, first);
    let mut at = 0usize;
    let mut pairs = 0usize;
    let mut rejected = 0usize;
    let mut bad = 0usize;
    let mut verify_ms = 0.0;
    let mut verify_split = Split::default();
    while at + 1 < steps {
        let t0 = Instant::now();
        let mut v = model
            .verify(&mut cache, &[tokens[at], tokens[at + 1]])
            .expect("verify");
        let t1 = Instant::now();
        tachyon_mlx::async_eval(&[&v.logits, &v.hidden]).expect("eval");
        let t2 = Instant::now();
        tachyon_model::qwen4::argmax_rows(&v.logits).expect("argmax");
        let t3 = Instant::now();
        verify_split.push([t0, t1, t2, t3]);
        verify_ms += (t3 - t0).as_secs_f64() * 1e3;
        let r0 = bits(&row(&v.logits, 0));
        let r1 = bits(&row(&v.logits, 1));
        let d0 = r0.iter().zip(&want[at]).filter(|(a, b)| a != b).count();
        let d1 = r1.iter().zip(&want[at + 1]).filter(|(a, b)| a != b).count();
        if d0 + d1 > 0 {
            eprintln!("pair at {at}: row0 {d0} row1 {d1} differ");
        }
        bad += d0 + d1;
        pairs += 1;
        if pairs.is_multiple_of(3) {
            cache.rollback(v.partial.remove(0));
            rejected += 1;
            at += 1;
        } else {
            at += 2;
        }
    }
    println!(
        "SPEC_CHECK pairs={pairs} rejected={rejected} differing_logits={bad} plain_ms_per_step={:.2} verify_ms_per_pair={:.2}",
        plain_ms / steps as f64,
        verify_ms / pairs as f64
    );
    println!("SPLIT {}", plain_split.line("plain"));
    println!("SPLIT {}", verify_split.line("pair"));
    if std::env::var_os("TACHYON_ABL_SWEEP").is_some() {
        let (base, _) = prefill(&model, &prompt);
        let n = steps.min(48) & !1;
        for round in 0..2 {
            let (t, w) = sweep_plain(&model, &base, &tokens[..n]);
            println!("ABL round={round} mode=plain total_ms={t:.2} wait_ms={w:.2}");
            for mask in [0u32, 128, 64] {
                let (t, w) = sweep_pair(&model, &base, &tokens[..n], mask);
                println!("ABL round={round} mode=pair mask={mask} total_ms={t:.2} wait_ms={w:.2}");
            }
        }
    }
}

fn ms(a: Instant, b: Instant) -> f64 {
    (b - a).as_secs_f64() * 1e3
}

fn sweep_plain(model: &Model, base: &Cache, tokens: &[u32]) -> (f64, f64) {
    let mut cache = base.try_clone().expect("clone");
    let (mut total, mut wait) = (Vec::new(), Vec::new());
    for (i, &tok) in tokens.iter().enumerate() {
        let t0 = Instant::now();
        let logits = model.forward_cached(&mut cache, &[tok]).expect("step");
        let idx = logits.argmax().expect("argmax");
        tachyon_mlx::async_eval(&[&idx]).expect("eval");
        let t1 = Instant::now();
        idx.item_i32().expect("id");
        let t2 = Instant::now();
        if i >= 2 {
            total.push(ms(t0, t2));
            wait.push(ms(t1, t2));
        }
    }
    (median(total), median(wait))
}

fn sweep_pair(model: &Model, base: &Cache, tokens: &[u32], mask: u32) -> (f64, f64) {
    use std::sync::atomic::Ordering;
    tachyon_model::qwen4::spec::PAIR_ABLATION.store(mask, Ordering::Relaxed);
    let mut cache = base.try_clone().expect("clone");
    let (mut total, mut wait) = (Vec::new(), Vec::new());
    for (i, pair) in tokens.chunks(2).enumerate() {
        let t0 = Instant::now();
        let v = model.verify(&mut cache, pair).expect("verify");
        tachyon_mlx::async_eval(&[&v.logits, &v.hidden]).expect("eval");
        let t1 = Instant::now();
        tachyon_model::qwen4::argmax_rows(&v.logits).expect("argmax");
        let t2 = Instant::now();
        if i >= 2 {
            total.push(ms(t0, t2));
            wait.push(ms(t1, t2));
        }
    }
    tachyon_model::qwen4::spec::PAIR_ABLATION.store(0, Ordering::Relaxed);
    (median(total), median(wait))
}
