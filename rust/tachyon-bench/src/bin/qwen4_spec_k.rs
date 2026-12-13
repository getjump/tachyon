//! Multi-draft MTP speculation against plain greedy decoding.
//!
//! Three parts, each on the backend this process runs (fused Metal by
//! default, the op path with `TACHYON_FUSED=0`, CUDA/CPU MLX elsewhere):
//!
//! 1. `probe`: K-row verification against one-row decode steps. Decodes the
//!    first prompt greedily one token at a time keeping every step's logits,
//!    then replays the same tokens K at a time through `verify_rows` (op path)
//!    or `verify` (fused), rolling back to a varying prefix after each block,
//!    and counts rows whose logits differ in any bit, their max |diff| and
//!    greedy disagreements. Rows after a rollback test the restored state.
//! 2. `cost`: m(K), a K-row verification's wall time over one plain step's,
//!    and one draft-head step's, as a `TACHYON_SPEC_COST` line.
//! 3. `spec`: for every prompt and every γ, `ModelGraph` greedy decoding with
//!    [`tachyon_engine::mtp_rounds::MtpRounds`] (or the pipelined pair path
//!    at γ = 1 on Metal), against plain `ModelGraph` greedy decoding:
//!    token_match, tok/s, acceptance per draft position.
//!
//! Env: `TACHYON_QWEN4_DIR`, `TACHYON_MTP` (head dir), `TACHYON_TOKENS`
//! (128), `TACHYON_SPEC_GAMMAS` (`1,2,3,4`), `TACHYON_SPEC_PROBE_K`
//! (`2,3,4,5`), `TACHYON_SPEC_PARTS` (`probe,cost,spec`),
//! `TACHYON_SPEC_PROMPTS` (number of built-in prompts, 4).

use std::path::PathBuf;
use std::time::Instant;

use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;
use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::{Cache, Model, Mtp, argmax_rows};
use tachyon_model::tokenizer::Tokenizer;

const PROMPTS: &[&str] = &[
    "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, \
     then explain its edge cases.",
    "Explain how a B-tree differs from a binary search tree and why databases use B-trees. \
     Give a short worked example of an insertion that splits a node.",
    "Summarize the causes of the French Revolution in five bullet points, then write one \
     paragraph on its long-term consequences for Europe.",
    "Translate into English and explain the grammar: 'Если бы я знал заранее, я бы \
     пришёл раньше.'",
    "List the first twenty prime numbers, then write a Python generator that yields primes \
     forever using an incremental sieve.",
];

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME"))
}

fn env_path(name: &str, default: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(default))
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_list(name: &str, default: &str) -> Vec<usize> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect()
}

fn parts() -> Vec<String> {
    std::env::var("TACHYON_SPEC_PARTS")
        .unwrap_or_else(|_| "probe,cost,spec".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn row(a: &MlxArray, r: usize) -> MlxArray {
    let v = a.shape()[2] as i32;
    a.slice(&[0, r as i32, 0], &[1, r as i32 + 1, v], &[1, 1, 1])
        .expect("row")
}

fn values(a: &MlxArray) -> Vec<f32> {
    a.astype(tachyon_core::DType::F32)
        .expect("f32")
        .to_vec_f32()
        .expect("read")
}

/// The plain prefill's grid: chunks of `chunk`, the last token alone.
fn prefill(model: &Model, prompt: &[u32], chunk: usize) -> (Cache, u32) {
    let mut cache = model.new_cache();
    let head = prompt.len() - 1;
    let mut at = 0;
    while at < head {
        let end = (at + chunk).min(head);
        model
            .forward_cached_last(&mut cache, &prompt[at..end])
            .expect("prefill");
        at = end;
    }
    let logits = model
        .forward_cached_last(&mut cache, &prompt[head..])
        .expect("last prompt token");
    (cache, argmax_rows(&logits).expect("argmax")[0])
}

/// Part 1: K-row verification and rollback against one-row steps.
fn probe(model: &Model, prompt: &[u32], steps: usize, ks: &[usize], chunk: usize) {
    let (mut cache, first) = prefill(model, prompt, chunk);
    let mut tokens = vec![first];
    let mut want = Vec::with_capacity(steps);
    for _ in 0..steps {
        let logits = model
            .forward_cached(&mut cache, &[*tokens.last().unwrap()])
            .expect("step");
        let v = values(&logits);
        tokens.push(argmax_rows(&logits).expect("argmax")[0]);
        want.push(v);
    }
    let rows_path = !model.verify_supported();
    if rows_path && std::env::var_os("TACHYON_SPEC_TRACE").is_some() {
        let (cache, _) = prefill(model, prompt, chunk);
        let k = ks.iter().copied().max().unwrap_or(2);
        let div = model
            .rows_divergence(&cache, &tokens[..k])
            .expect("divergence");
        for (layer, rows) in div.iter().enumerate() {
            let cells: Vec<String> = rows.iter().map(|v| format!("{v:.2e}")).collect();
            println!("trace layer={layer} rows=[{}]", cells.join(","));
        }
    }
    drop(cache);
    for &k in ks {
        let (mut cache, again) = prefill(model, prompt, chunk);
        assert_eq!(again, first);
        let (mut at, mut block, mut compared, mut exact, mut greedy_bad) = (0, 0usize, 0, 0, 0);
        let mut max_abs = 0f32;
        let mut first_bad: Option<usize> = None;
        while at + k <= steps {
            let ids = &tokens[at..at + k];
            let keep = 1 + block % k;
            let logits = if rows_path {
                let v = model.verify_rows(&mut cache, ids).expect("verify_rows");
                model.rollback(&mut cache, &v, keep).expect("rollback");
                v.logits
            } else {
                let mut v = model.verify(&mut cache, ids).expect("verify");
                if keep < k {
                    cache.rollback(v.partial.remove(keep - 1));
                }
                v.logits
            };
            let got_tokens = argmax_rows(&logits).expect("argmax");
            for r in 0..k {
                let got = values(&row(&logits, r));
                let reference = &want[at + r];
                let diff = got
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                compared += 1;
                if got
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    exact += 1;
                } else if first_bad.is_none() {
                    first_bad = Some(at + r);
                }
                max_abs = max_abs.max(diff);
                if got_tokens[r] != tokens[at + r + 1] {
                    greedy_bad += 1;
                }
            }
            at += keep;
            block += 1;
        }
        println!(
            "probe path={} K={k} rows={compared} bit_exact={exact} max_abs={max_abs:.3e} \
             greedy_mismatch={greedy_bad} first_inexact_step={}",
            if rows_path { "rows" } else { "fused" },
            first_bad.map_or("-".to_string(), |v| v.to_string()),
        );
    }
}

/// Part 2: m(K) and the draft step, relative to one plain step.
///
/// The verified ids are the real greedy continuation (consecutive tokens share
/// experts, so the expert union is the real one), every (K, path) is timed on
/// the same cache state in an interleaved loop, and the plain step that
/// advances the state is the baseline.
fn cost(model: &Model, mtp: Option<&Mtp>, prompt: &[u32], ks: &[usize], chunk: usize) {
    use tachyon_model::qwen4::VerifyPath;
    let reps = env_usize("TACHYON_SPEC_COST_REPS", 12);
    let ks = &env_list(
        "TACHYON_SPEC_COST_KS",
        &ks.iter()
            .map(|k| k.to_string())
            .collect::<Vec<_>>()
            .join(","),
    )[..];
    let kmax = ks.iter().copied().max().unwrap_or(2);
    let (mut cache, first) = prefill(model, prompt, chunk);
    let mut seq = vec![first];
    {
        let mut c = cache.try_clone().expect("clone");
        for _ in 0..reps + kmax + 4 {
            let logits = model
                .forward_cached(&mut c, &[*seq.last().unwrap()])
                .expect("step");
            seq.push(argmax_rows(&logits).expect("argmax")[0]);
        }
    }
    let serial = std::env::var("TACHYON_SPEC_COST_SERIAL").map_or(true, |v| v != "0");
    let mut arms: Vec<(usize, VerifyPath)> = Vec::new();
    for &k in ks {
        if k == 2 {
            arms.push((k, VerifyPath::Pair));
        }
        if k >= 2 && (k >= 3 || std::env::var_os("TACHYON_SPEC_COST_ROWS2").is_some()) {
            arms.push((k, VerifyPath::Rows));
        }
        if serial && k >= 2 {
            arms.push((k, VerifyPath::Serial));
        }
    }
    // Timing-only ablation arms on the rows path (wrong results): masks of
    // `spec::ROWS_ABLATION`, from TACHYON_SPEC_COST_ABL (comma list).
    let abl: Vec<u32> = env_list("TACHYON_SPEC_COST_ABL", "")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let mut masks: Vec<u32> = vec![0; arms.len()];
    for &m in &abl {
        for &k in ks {
            if k >= 2 && (k >= 3 || std::env::var_os("TACHYON_SPEC_COST_ROWS2").is_some()) {
                arms.push((k, VerifyPath::Rows));
                masks.push(m);
            }
        }
    }
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    // Probe only: CPU time of the process over each timed call (host graph
    // building and command encoding; waiting on the GPU costs none).
    let cpu_ms = || {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
        let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
        tv(ru.ru_utime) + tv(ru.ru_stime)
    };
    let mut cpus: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    let mut phases: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); arms.len()];
    let mut plain_cpu = Vec::new();
    let mut plain = Vec::new();
    for r in 0..reps + 3 {
        let before = cache.try_clone().expect("clone");
        let mut order: Vec<usize> = (0..arms.len()).collect();
        order.rotate_left(r % arms.len().max(1));
        for &ai in &order {
            let (k, path) = arms[ai];
            let ids = &seq[r..r + k];
            tachyon_model::qwen4::spec::ROWS_ABLATION
                .store(masks[ai], std::sync::atomic::Ordering::Relaxed);
            let c0 = cpu_ms();
            let t = Instant::now();
            let logits = model
                .verify_via(path, &mut cache, ids)
                .expect("verify")
                .logits;
            let built = t.elapsed().as_secs_f64() * 1e3;
            if r == 3 && std::env::var_os("TACHYON_PROBE_CENSUS").is_some() {
                println!(
                    "census K={k} abl={} {}",
                    masks[ai],
                    tachyon_mlx::graph_census(&[&logits])
                );
            }
            tachyon_mlx::async_eval(&[&logits]).expect("async_eval");
            let encoded = t.elapsed().as_secs_f64() * 1e3;
            let _ = argmax_rows(&logits).expect("argmax");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if r >= 3 {
                cpus[ai].push(cpu_ms() - c0);
                phases[ai].0.push(built);
                phases[ai].1.push(encoded - built);
            }
            tachyon_model::qwen4::spec::ROWS_ABLATION
                .store(0, std::sync::atomic::Ordering::Relaxed);
            if r >= 3 {
                times[ai].push(ms);
            }
            cache = before.try_clone().expect("clone");
        }
        let c0 = cpu_ms();
        let t = Instant::now();
        let logits = model.forward_cached(&mut cache, &[seq[r]]).expect("step");
        if r == 3 && std::env::var_os("TACHYON_PROBE_CENSUS").is_some() {
            println!("census plain {}", tachyon_mlx::graph_census(&[&logits]));
        }
        assert_eq!(argmax_rows(&logits).expect("argmax")[0], seq[r + 1]);
        if r >= 3 {
            plain.push(t.elapsed().as_secs_f64() * 1e3);
            plain_cpu.push(cpu_ms() - c0);
        }
    }
    let plain_ms = median(plain);
    println!(
        "cost plain_ms={plain_ms:.2} plain_cpu_ms={:.2}",
        median(plain_cpu.clone())
    );
    let mut line = Vec::new();
    for (ai, &(k, path)) in arms.iter().enumerate() {
        let ms = median(times[ai].clone());
        let min = times[ai].iter().cloned().fold(f64::MAX, f64::min);
        println!(
            "cost K={k} path={path:?} abl={} verify_ms={ms:.2} min_ms={min:.2} m={:.3} cpu_ms={:.2} build_ms={:.2} encode_ms={:.2}",
            masks[ai],
            ms / plain_ms,
            median(cpus[ai].clone()),
            median(phases[ai].0.clone()),
            median(phases[ai].1.clone())
        );
        if masks[ai] == 0 && matches!(path, VerifyPath::Pair | VerifyPath::Rows) {
            line.push(format!("{:.3}", ms / plain_ms));
        }
    }
    if !ks.is_empty() {
        let _ = (); // `cache` stays positioned for the draft timing below
    }
    let token = seq[reps + 3];
    let mut draft = 0.0;
    if let Some(mtp) = mtp {
        let mut mcache = mtp.new_cache();
        let (_, hidden) = model
            .forward_cached_hidden(&mut cache, &[token])
            .expect("hidden");
        let mut times = Vec::new();
        for i in 0..reps + 2 {
            let t = Instant::now();
            let (logits, _) = mtp
                .forward(model, &mut mcache, &hidden, &[token])
                .expect("mtp");
            let _ = argmax_rows(&logits).expect("argmax");
            if i >= 2 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let ms = median(times);
        draft = ms / plain_ms;
        println!("cost draft_ms={ms:.2} d={draft:.3}");
    }
    println!(
        "cost plain_ms={plain_ms:.2} TACHYON_SPEC_COST='{};{draft:.3}'",
        line.iter()
            .zip(ks)
            .filter(|(_, k)| **k >= 2)
            .map(|(v, _)| v.as_str())
            .collect::<Vec<_>>()
            .join(",")
    );
}

/// Greedy tokens from a `ModelGraph`: the prefill's token and `n - 1` steps.
fn generate(graph: &mut ModelGraph, prompt: &[u32], n: usize) -> (Vec<u32>, f64) {
    let first = graph.prefill_token(prompt).expect("prefill");
    let mut out = vec![first];
    let t = Instant::now();
    while out.len() < n {
        let next = if out.len() + 1 == n {
            graph.decode_token_last(*out.last().unwrap())
        } else {
            graph.decode_token(*out.last().unwrap())
        }
        .expect("step");
        out.push(next);
    }
    let secs = t.elapsed().as_secs_f64();
    (out, (n - 1) as f64 / secs)
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = env_path("TACHYON_QWEN4_DIR", ".cache/qwen4-35b");
    let mtp_dir = env_path("TACHYON_MTP", ".cache/qwen4-35b-mtp/q4");
    let steps = env_usize("TACHYON_TOKENS", 128);
    let gammas = env_list("TACHYON_SPEC_GAMMAS", "1,2,3,4");
    let ks = env_list("TACHYON_SPEC_PROBE_K", "2,3,4,5");
    let chunk = env_usize("TACHYON_PREFILL_CHUNK", 256);
    let parts = parts();
    let n_prompts = env_usize("TACHYON_SPEC_PROMPTS", 4).min(PROMPTS.len());
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    let prompts: Vec<Vec<u32>> = PROMPTS[..n_prompts]
        .iter()
        .map(|p| tokenizer.encode_chat_prompt(p))
        .collect();

    let t = Instant::now();
    let model = Model::load_dir(&dir).expect("load");
    let mtp = Mtp::load(&mtp_dir, &model.cfg).ok();
    println!(
        "loaded in {:.1}s fused={} mtp={} backend={:?} verify_exact={}",
        t.elapsed().as_secs_f64(),
        model.verify_supported(),
        mtp.is_some(),
        tachyon_engine::mtp_rounds::detect_backend(),
        tachyon_model::qwen4::rows::verify_exact(),
    );

    if parts.iter().any(|p| p == "probe") {
        probe(&model, &prompts[0], steps, &ks, chunk);
    }
    if parts.iter().any(|p| p == "cost") {
        cost(&model, mtp.as_ref(), &prompts[0], &ks, chunk);
    }
    if !parts.iter().any(|p| p == "spec") {
        return;
    }
    let Some(mut mtp) = mtp else {
        println!("spec skipped: no MTP head at {}", mtp_dir.display());
        return;
    };
    let mut graph = ModelGraph::new(model);
    for (i, prompt) in prompts.iter().enumerate() {
        let mut plain_runs = Vec::new();
        let mut plain = Vec::new();
        for _ in 0..env_usize("TACHYON_SPEC_PLAIN_REPS", 1).max(1) {
            let (tokens, tps) = generate(&mut graph, prompt, steps);
            assert!(
                plain.is_empty() || plain == tokens,
                "plain greedy is not deterministic"
            );
            plain = tokens;
            plain_runs.push(tps);
        }
        let plain_tps = median(plain_runs.clone());
        let text: String = tokenizer
            .decode(&plain)
            .chars()
            .take(100)
            .map(|c| if c == '\n' { '|' } else { c })
            .collect();
        println!("spec prompt={i} text={text:?}");
        println!(
            "spec prompt={i} prompt_tokens={} plain tok_s={plain_tps:.2} runs={:?}",
            prompt.len(),
            plain_runs
                .iter()
                .map(|v| (v * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );
        for &gamma in &gammas {
            graph.set_mtp(mtp, gamma);
            let (got, tps) = generate(&mut graph, prompt, steps);
            let matched = got.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            let (proposed, accepted) = graph.draft_stats().unwrap_or((0, 0));
            let mut extra = String::new();
            if let Some((stats, timing, depth)) = graph.rounds_report() {
                let per_pos: Vec<String> = (0..gamma)
                    .map(|j| {
                        stats
                            .conditional(j)
                            .map_or("-".into(), |p| format!("{p:.3}"))
                    })
                    .collect();
                let rounds = stats.rounds().max(1) as f64;
                extra = format!(
                    " rounds={} tok_per_round={:.3} accept_pos=[{}] depth_end={depth} \
                     draft_ms={:.2} verify_ms={:.2} commit_ms={:.2}",
                    stats.rounds(),
                    stats.tokens_per_round().unwrap_or(0.0),
                    per_pos.join(","),
                    timing.draft.as_secs_f64() * 1e3 / rounds,
                    timing.verify.as_secs_f64() * 1e3 / rounds,
                    timing.commit.as_secs_f64() * 1e3 / rounds,
                );
            }
            println!(
                "spec prompt={i} gamma={gamma} token_match={} matched={matched}/{steps} \
                 tok_s={tps:.2} speedup={:.3} drafted={proposed} accepted={accepted} \
                 acceptance={:.4}{extra}",
                (matched == steps) as u8,
                tps / plain_tps,
                if proposed > 0 {
                    accepted as f64 / proposed as f64
                } else {
                    0.0
                },
            );
            mtp = graph.take_mtp().expect("mtp back");
        }
    }
}
