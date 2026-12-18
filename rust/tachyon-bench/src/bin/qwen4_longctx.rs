//! Long-context decode attribution: one process, one prefill to each context
//! length, then interleaved decode arms from the same cache state.
//!
//!   TACHYON_IDS=<json ids file> TACHYON_LENS=1024,2560,8192,18432,32768,42000
//!   TACHYON_TOKENS=48 TACHYON_REPS=3 TACHYON_ARMS=base,dup_scores,...
//!
//! Arms `samp`, `samp_pp` (presence 1.5) and `samp_hist` (counts kept, penalty
//! 0) draw top-k 20 / top-p .95 / t .6 on the device; `host` and `host_pp`
//! do the same on the host with the serving sampler, unpipelined.
//!
//! Arms ("dup_*") repeat one component serially inside the real decode step
//! (bits unchanged, hash must equal `base`); `dense` is attention over the
//! whole cache (not exact, timing reference only). Each arm of each rep runs
//! from a `Cache::mark` and rolls back, so every arm sees the same state.

use std::sync::atomic::Ordering;
use std::time::Instant;

use tachyon_model::qwen4::{Cache, Model, qsa};

fn env_usize(n: &str, d: usize) -> usize {
    std::env::var(n)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn env_f32(n: &str, d: f32) -> f32 {
    std::env::var(n)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn arm_bits(name: &str) -> u32 {
    name.split('+')
        .map(|p| match p {
            "base" => 0,
            "dup_scores" => qsa::PROBE_DUP_SCORES,
            "dup_select" => qsa::PROBE_DUP_SELECT,
            "dup_gather" => qsa::PROBE_DUP_GATHER,
            "dup_sdpa" => qsa::PROBE_DUP_SDPA,
            "dup_proj" => qsa::PROBE_DUP_PROJ,
            "dense" => qsa::PROBE_DENSE,
            "dup_qprep" => qsa::PROBE_DUP_QPREP,
            "samp" | "samp_pp" | "samp_hist" | "host" | "host_pp" | "abl" => 0,
            "noscorefuse" => qsa::PROBE_NO_FUSED_SCORES,
            "check" => qsa::PROBE_CHECK_SCORES,
            other => panic!("unknown arm {other}"),
        })
        .fold(0, |a, b| a | b)
}

fn fnv(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

thread_local! {
    static SAMPLER: std::cell::RefCell<Option<tachyon_engine::sample::DeviceSampler>> =
        const { std::cell::RefCell::new(None) };
}

fn argmax_tok(logits: &tachyon_mlx::MlxArray) -> tachyon_mlx::MlxArray {
    SAMPLER.with(|s| match s.borrow_mut().as_mut() {
        Some(sm) => sm.draw(logits).expect("draw"),
        None => logits.argmax().expect("argmax"),
    })
}

/// `n` unpipelined steps drawn on the host with the serving sampler, as the
/// logits path does: full-vocabulary logits to the host, penalties, top-k and
/// top-p there, one sync per token.
fn decode_run_host(
    model: &Model,
    cache: &mut Cache,
    first: u32,
    n: usize,
    pp: f32,
) -> (Vec<u32>, f64) {
    use tachyon_serve::sampler::{Sampler, SamplerConfig};
    let mut sampler = Sampler::new(
        SamplerConfig {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            presence_penalty: pp,
            seed: Some(7),
            ..SamplerConfig::default()
        },
        &[],
    );
    let mut out = Vec::with_capacity(n);
    let mut tok = first;
    let t0 = Instant::now();
    for _ in 0..n {
        let logits = model.forward_cached(cache, &[tok]).expect("step");
        let mut row = logits.to_vec_f32().expect("host logits");
        let at = row.len() - 248_000.min(row.len());
        let row = &mut row[at..];
        tok = sampler
            .sample(row, &mut |t| (t as usize) < 248_000, None)
            .expect("sample")
            .token;
        sampler.observe(tok);
        out.push(tok);
    }
    (out, t0.elapsed().as_secs_f64() * 1e3 / n as f64)
}

/// `n` pipelined greedy steps from `first` (the token after the context);
/// returns the tokens and ms per token.
fn decode_run(model: &Model, cache: &mut Cache, first: u32, n: usize) -> (Vec<u32>, f64) {
    let logits = model.forward_cached(cache, &[first]).expect("step");
    let mut idx = argmax_tok(&logits);
    tachyon_mlx::async_eval(&[&idx]).unwrap();
    let mut out = Vec::with_capacity(n);
    let t0 = Instant::now();
    for i in 0..n {
        let next = if i + 1 < n {
            let l = model.step_device(cache, &idx).expect("device step");
            let o = argmax_tok(&l);
            tachyon_mlx::async_eval(&[&o]).unwrap();
            Some(o)
        } else {
            None
        };
        let tok = idx.item_i32().expect("item") as u32;
        cache.resolve_lazy(tok);
        out.push(tok);
        if let Some(o) = next {
            idx = o;
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
    (out, ms)
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let guard = tachyon_bench::guard::start();
    let dir = tachyon_model::default_checkpoint_dir();
    let ids_path = std::env::var("TACHYON_IDS").expect("TACHYON_IDS");
    let ids: Vec<u32> = {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(ids_path).unwrap()).unwrap();
        // either a flat array or the route_samples list of {ids}
        match &v {
            serde_json::Value::Array(a) if a.first().is_some_and(|x| x.is_object()) => a
                .iter()
                .flat_map(|s| {
                    s["ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| t.as_u64().unwrap() as u32)
                })
                .collect(),
            _ => serde_json::from_value(v).unwrap(),
        }
    };
    let lens: Vec<usize> = std::env::var("TACHYON_LENS")
        .unwrap_or_else(|_| "1024,8192,18432".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let n = env_usize("TACHYON_TOKENS", 48);
    let reps = env_usize("TACHYON_REPS", 3);
    let arms: Vec<String> = std::env::var("TACHYON_ARMS")
        .unwrap_or_else(|_| "base".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    qsa::PROBE_REPEAT.store(env_usize("TACHYON_DUP", 1) as u32, Ordering::Relaxed);
    let chunk = env_usize("TACHYON_PREFILL_CHUNK", 1024);
    let max_len = *lens.iter().max().unwrap();
    assert!(ids.len() >= max_len, "ids {} < {max_len}", ids.len());

    tachyon_mlx::memory_set_cache_limit(env_usize("TACHYON_CACHE_LIMIT_MB", 1024) << 20);
    tachyon_mlx::wired_limit_from_env();
    let t = Instant::now();
    let mut model = Model::load_dir(&dir).expect("load");
    eprintln!(
        "load_ms={:.0} qsa_active={}",
        t.elapsed().as_secs_f64() * 1e3,
        model.qsa_active()
    );
    let mut cache = model.new_cache();
    cache.reserve(max_len + n + 64);
    let mut done = 0usize;
    println!("METRIC arms={}", arms.join(","));
    for &len in &lens {
        let t = Instant::now();
        let mut last = None;
        while done < len {
            let end = (done + chunk).min(len);
            let logits = model
                .forward_cached_last(&mut cache, &ids[done..end])
                .expect("prefill");
            let arrays = cache.arrays();
            let mut all: Vec<&tachyon_mlx::MlxArray> = arrays.iter().collect();
            all.push(&logits);
            tachyon_mlx::async_eval(&all).expect("eval");
            logits.eval().expect("eval logits");
            last = Some(logits);
            done = end;
        }
        let first = argmax_tok(&last.expect("logits")).item_i32().unwrap() as u32;
        eprintln!(
            "ctx={len} prefill_s={:.1} first={first}",
            t.elapsed().as_secs_f64()
        );
        qsa::PROBE.store(0, Ordering::Relaxed);
        let mut results: Vec<(Vec<f64>, Vec<u64>)> =
            arms.iter().map(|_| (vec![], vec![])).collect();
        // warmup: one base run, discarded
        {
            let mark = cache.mark().unwrap();
            let _ = decode_run(&model, &mut cache, first, 8);
            cache.rollback(mark);
        }
        for _rep in 0..reps {
            for (ai, arm) in arms.iter().enumerate() {
                qsa::PROBE.store(arm_bits(arm), Ordering::Relaxed);
                if arm.contains("abl") {
                    model
                        .set_ablation_from_file(
                            std::env::var("TACHYON_ABL_FILE").expect("TACHYON_ABL_FILE"),
                        )
                        .expect("ablation");
                } else {
                    model.set_ablation(None).expect("clear ablation");
                }
                SAMPLER.with(|s| {
                    *s.borrow_mut() = arm.contains("samp").then(|| {
                        tachyon_engine::sample::DeviceSampler::new(
                            tachyon_engine::sample::SampleParams {
                                temperature: env_f32("TACHYON_TEMP", 0.6),
                                top_k: 20,
                                top_p: 0.95,
                                min_p: 0.0,
                                seed: Some(7),
                                vocab: 248_000,
                                presence_penalty: if arm.contains("pp") { 1.5 } else { 0.0 },
                                frequency_penalty: 0.0,
                                history: arm.contains("hist"),
                            },
                        )
                        .unwrap()
                    })
                });
                let mark = cache.mark().unwrap();
                let (toks, ms) = match arm.as_str() {
                    "host" => decode_run_host(&model, &mut cache, first, n, 0.0),
                    "host_pp" => decode_run_host(&model, &mut cache, first, n, 1.5),
                    _ => decode_run(&model, &mut cache, first, n),
                };
                cache.rollback(mark);
                qsa::PROBE.store(0, Ordering::Relaxed);
                SAMPLER.with(|s| *s.borrow_mut() = None);
                model.set_ablation(None).expect("clear ablation");
                results[ai].0.push(ms);
                results[ai].1.push(fnv(&toks));
            }
        }
        println!(
            "CHECK ctx={len} scores_checked={} mismatched={}",
            qsa::CHECKED.load(Ordering::Relaxed),
            qsa::MISMATCH.load(Ordering::Relaxed)
        );
        let mut rows = Vec::new();
        for (ai, arm) in arms.iter().enumerate() {
            let mut v = results[ai].0.clone();
            v.sort_by(f64::total_cmp);
            let med = v[v.len() / 2];
            let hashes = &results[ai].1;
            let stable = hashes.windows(2).all(|w| w[0] == w[1]);
            println!(
                "RESULT ctx={len} arm={arm} ms_per_tok_med={med:.4} min={:.4} max={:.4} reps={} hash={} stable={}",
                v[0],
                v[v.len() - 1],
                v.len(),
                hashes[0],
                u8::from(stable)
            );
            rows.push(serde_json::json!({
                "arm": arm, "ms_per_tok_med": med, "min": v[0], "max": v[v.len() - 1],
                "reps": v.len(), "hash": hashes[0], "stable": stable,
            }));
        }
        guard.note(&format!("ctx_{len}"), serde_json::Value::Array(rows));
    }
}
