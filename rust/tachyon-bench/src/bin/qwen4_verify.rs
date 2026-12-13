//! Speculative decoding probes on the canonical prompt.
//!
//! 1. Exactness: one forward over K tokens against K single-token steps from
//!    the same cache, row by row and bit for bit.
//! 2. Cost of that forward for K = 1..8 from the same cache (median wall).
//!    `Model::verify` over K = 1..16 rows against the same K single-token
//!    steps (bit for bit) and its cost m(K) = time(K) / time(1).
//! 3. Self-drafts without training: how often the head applied after layer L,
//!    or a forward that skips layers, picks the full model's next token on the
//!    prompt plus the 128 golden tokens.
//!
//!     cargo run --release -p tachyon-bench --bin qwen4_verify

use std::path::Path;
use std::time::Instant;

use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::Model;

fn golden(name: &str) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("golden")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("golden")).expect("ids")
}

fn rows_argmax(values: &[f32], vocab: usize) -> Vec<u32> {
    values
        .chunks(vocab)
        .map(|row| {
            let mut best = 0;
            for (i, v) in row.iter().enumerate() {
                if *v > row[best] {
                    best = i;
                }
            }
            best as u32
        })
        .collect()
}

fn host(a: &MlxArray) -> Vec<f32> {
    a.to_vec_f32().expect("logits to host")
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = tachyon_model::default_checkpoint_dir();
    let prompt = golden("prompt_ids.json");
    let reference = golden("tokens128.json");
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let vocab = model.cfg.vocab;
    let k_max = 16usize;

    let split = prompt.len() - 1;
    let mut cache = model.new_cache();
    model
        .forward_cached(&mut cache, &prompt[..split])
        .expect("chunk");
    let last = host(
        &model
            .forward_cached(&mut cache, &prompt[split..])
            .expect("last"),
    );
    let mut tokens = vec![rows_argmax(&last, vocab)[0]];
    let snapshot = cache.try_clone().expect("snapshot");

    let mut steps = Vec::with_capacity(k_max);
    let mut c = snapshot.try_clone().expect("clone");
    for i in 0..k_max {
        let row = host(&model.forward_cached(&mut c, &[tokens[i]]).expect("step"));
        tokens.push(rows_argmax(&row, vocab)[0]);
        steps.push(row);
    }
    println!(
        "INFO greedy tokens match golden: {}",
        tokens[..=k_max] == reference[..=k_max]
    );

    for k in [2usize, 3, 4, 5, 7, 8, 9, 12, 16] {
        let mut c = snapshot.try_clone().expect("clone");
        let out = model.verify(&mut c, &tokens[..k]).expect("verify");
        let rows = host(&out.logits);
        let mut line = format!("VERIFY_EXACT k={k}");
        let mut total = 0usize;
        for (i, row) in rows.chunks(vocab).enumerate() {
            let step = &steps[i];
            let differ = row
                .iter()
                .zip(step)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            total += differ;
            if differ != 0 {
                line += &format!(" | row{i}: differ={differ}");
            }
        }
        println!("{line} total_differ={total}");
    }

    for k in [2usize, 3, 4, 8] {
        let mut c = snapshot.try_clone().expect("clone");
        let rows = host(&model.forward_cached(&mut c, &tokens[..k]).expect("rows"));
        let mut line = format!("EXACT k={k}");
        for (i, row) in rows.chunks(vocab).enumerate() {
            let step = &steps[i];
            let differ = row
                .iter()
                .zip(step)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let max_abs = row
                .iter()
                .zip(step)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let same_top = rows_argmax(row, vocab)[0] == tokens[i + 1];
            line += &format!(" | row{i}: differ={differ} max_abs={max_abs:.3e} top={same_top}");
        }
        println!("{line}");
    }

    let reps = 9;
    let mut base = 0.0;
    for k in [1usize, 2, 3, 4, 6, 8] {
        let mut times = Vec::with_capacity(reps);
        for rep in 0..reps + 2 {
            let mut c = snapshot.try_clone().expect("clone");
            let t = Instant::now();
            let out = model.forward_cached(&mut c, &tokens[..k]).expect("forward");
            tachyon_mlx::eval(std::slice::from_ref(&out)).expect("eval");
            if rep >= 2 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let ms = median(times);
        if k == 1 {
            base = ms;
        }
        println!(
            "COST k={k} ms={ms:.2} per_token={:.2} vs_one_step={:.2}",
            ms / k as f64,
            ms / base
        );
    }

    let mut base = 0.0;
    for k in 1..=16usize {
        let mut times = Vec::with_capacity(reps);
        for rep in 0..reps + 2 {
            let mut c = snapshot.try_clone().expect("clone");
            let t = Instant::now();
            let out = model.verify(&mut c, &tokens[..k]).expect("verify");
            tachyon_mlx::eval(&[
                out.logits.try_clone().unwrap(),
                out.hidden.try_clone().unwrap(),
            ])
            .expect("eval");
            if rep >= 2 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let low = times.iter().cloned().fold(f64::MAX, f64::min);
        let ms = median(times);
        if k == 1 {
            base = ms;
        }
        println!(
            "VERIFY_COST k={k:2} ms={ms:.2} min={low:.2} per_token={:.2} m={:.2}",
            ms / k as f64,
            ms / base
        );
    }

    let seq: Vec<u32> = prompt.iter().chain(reference.iter()).copied().collect();
    let (full, states) = model.forward_with_hidden(&seq).expect("hidden");
    let truth = rows_argmax(&host(&full), vocab);
    let from = prompt.len() - 1;
    let agree = |picks: &[u32]| {
        let hits = (from..seq.len()).filter(|&p| picks[p] == truth[p]).count();
        hits as f64 / (seq.len() - from) as f64
    };
    let golden_hits = (from..seq.len() - 1)
        .filter(|&p| truth[p] == seq[p + 1])
        .count();
    println!(
        "INFO op-path argmax follows the golden text at {golden_hits}/{} positions",
        seq.len() - 1 - from
    );
    let layers = states.len();
    for exit in [8usize, 16, 20, 24, 28, 32, 36, 38, 39] {
        let logits = model
            .head_logits(&states[exit - 1], seq.len())
            .expect("head");
        let picks = rows_argmax(&host(&logits), vocab);
        println!(
            "DRAFT exit_after={exit:2} cost~{:.2} agree={:.3}",
            exit as f64 / layers as f64,
            agree(&picks)
        );
    }
    let variants: [(&str, Box<dyn Fn(usize) -> bool>); 4] = [
        ("skip odd 20..39", Box::new(|i| !(i >= 20 && i % 2 == 1))),
        ("skip odd 10..39", Box::new(|i| !(i >= 10 && i % 2 == 1))),
        (
            "skip every 4th 8..39",
            Box::new(|i| !(i >= 8 && i % 4 == 1)),
        ),
        ("skip 30..37", Box::new(|i| !(30..38).contains(&i))),
    ];
    for (name, keep) in variants {
        let kept = (0..layers).filter(|&i| keep(i)).count();
        let logits = model.forward_keeping(&seq, &keep).expect("skip");
        let picks = rows_argmax(&host(&logits), vocab);
        println!(
            "DRAFT {name:<22} cost~{:.2} agree={:.3}",
            kept as f64 / layers as f64,
            agree(&picks)
        );
    }
}
