//! Muse Glimmer with and without speculative decoding, on the real model, in
//! one process. Needs the GGUF (about 17 GB) and the drafter resident; run it
//! under the bench guard.
//!
//! ```text
//! TACHYON_GLIMMER_GGUF=<model.gguf> TACHYON_GLIMMER_DRAFT_DIR=<drafter dir> \
//!   TACHYON_GLIMMER_PROMPTS=<code.txt>,<reasoning.txt> \
//!   cargo run --release -p tachyon-bench --bin glimmer_dflash
//! ```
//!
//! Each prompt is a text file (the chat template is applied by the caller's
//! file). Arms run interleaved, `TACHYON_BENCH_REPS` times (default 5): plain
//! decoding, DFlash batched (`TACHYON_VERIFY_EXACT=0`), DFlash exact and
//! the copy lookup alone. Per arm: median tokens per
//! second over the decode phase, tokens per round, the first position where
//! the output leaves plain decoding's, and the plain top-2 logit margin
//! there. Footprint (MLX active, cache and peak, process peak RSS) is printed
//! per run; the run aborts when it passes `TACHYON_BENCH_PLAN_MB` (default
//! 24000) by 10 %. `TACHYON_BENCH_TOKENS` (default 256) tokens are generated per run.

use std::path::PathBuf;
use std::time::Instant;

use tachyon_core::Error;
use tachyon_engine::dflash_rounds::{CopyConfig, PolicyConfig, dflash_width};
use tachyon_engine::glimmer::GlimmerGraph;
use tachyon_engine::glimmer_dflash::{GlimmerModel, GlimmerRounds, Verifier};
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::muse_glimmer::model::Model;
use tachyon_model::qwen4::{Dflash, DflashLoad};
use tachyon_model::tokenizer::Tokenizer;

type R<T> = Result<T, Error>;

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Plain,
    Dflash(Verifier),
    Copy(Verifier),
    DflashCopy(Verifier),
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Plain => "plain",
            Arm::Dflash(Verifier::Exact) => "dflash exact",
            Arm::Dflash(Verifier::Batched) => "dflash batched",
            Arm::Copy(Verifier::Exact) => "copy exact",
            Arm::Copy(Verifier::Batched) => "copy batched",
            Arm::DflashCopy(Verifier::Exact) => "dflash+copy exact",
            Arm::DflashCopy(Verifier::Batched) => "dflash+copy batched",
        }
    }
}

struct Run {
    tokens: Vec<u32>,
    tok_s: f64,
    per_round: f64,
    accepted: f64,
    counters: String,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is not set"))
}

fn rounds_for(arm: Arm, draft: Option<Dflash>) -> Option<GlimmerRounds> {
    let block = draft.as_ref().map_or(16, |d| d.cfg.block);
    let width = dflash_width(block);
    let mut cfg = PolicyConfig::fixed(width);
    cfg.giveup = Some(Default::default());
    match arm {
        Arm::Plain => None,
        Arm::Dflash(mode) => Some(GlimmerRounds::with_policy(draft, cfg, mode)),
        Arm::Copy(mode) => {
            cfg.copy = Some(CopyConfig::order(4));
            cfg.giveup = None;
            Some(GlimmerRounds::with_policy(None, cfg, mode))
        }
        Arm::DflashCopy(mode) => {
            cfg.copy = Some(CopyConfig::order(4));
            Some(GlimmerRounds::with_policy(draft, cfg, mode))
        }
    }
}

fn run(
    graph: &mut GlimmerGraph,
    draft: &mut Option<Dflash>,
    arm: Arm,
    prompt: &[u32],
    n: usize,
) -> R<Run> {
    if let Some(d) = graph.take_rounds().and_then(GlimmerRounds::into_draft) {
        *draft = Some(d);
    }
    let needs_draft = matches!(arm, Arm::Dflash(_) | Arm::DflashCopy(_));
    let d = if needs_draft { draft.take() } else { None };
    graph.set_rounds(rounds_for(arm, d));
    graph.reset();
    let mut next = graph.prefill_token(prompt)?;
    let mut tokens = vec![next];
    let t = Instant::now();
    while tokens.len() < n {
        next = graph.decode_token(next)?;
        tokens.push(next);
    }
    let secs = t.elapsed().as_secs_f64();
    let (per_round, accepted, counters) = match graph.rounds() {
        Some(r) => {
            let s = r.stats();
            let rounds = s.rounds().max(1) as f64;
            (
                s.emitted() as f64 / rounds,
                (s.emitted() - s.rounds().min(s.emitted())) as f64 / rounds,
                format!("{:?}", r.counters()),
            )
        }
        None => (1.0, 0.0, String::new()),
    };
    Ok(Run {
        tok_s: (tokens.len() - 1) as f64 / secs,
        tokens,
        per_round,
        accepted,
        counters,
    })
}

/// Top-2 logit gap of plain decoding after `prompt + out[..at]`.
fn margin(model: &Model, prompt: &[u32], out: &[u32], at: usize) -> R<f32> {
    let mut cache = model.new_cache();
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(&out[..at]);
    let (h, _) = GlimmerModel::forward(model, &ids, &mut cache, &[])?;
    let n = h.shape()[1] as i32;
    let d = h.shape()[2] as i32;
    let row = h.slice(&[0, n - 1, 0], &[1, n, d], &[1, 1, 1])?;
    let logits = model.head(&row)?.to_vec_f32()?;
    let (mut a, mut b) = (f32::MIN, f32::MIN);
    for v in logits {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    Ok(a - b)
}

fn rss_gb() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_maxrss as f64 / 1e9
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> R<()> {
    let gguf = env_path("TACHYON_GLIMMER_GGUF");
    let draft_dir = env_path("TACHYON_GLIMMER_DRAFT_DIR");
    let prompts: Vec<PathBuf> = std::env::var("TACHYON_GLIMMER_PROMPTS")
        .expect("TACHYON_GLIMMER_PROMPTS is not set")
        .split(',')
        .map(PathBuf::from)
        .collect();
    let (reps, n) = (
        env_usize("TACHYON_BENCH_REPS", 5),
        env_usize("TACHYON_BENCH_TOKENS", 256),
    );
    let tokenizer = Tokenizer::from_file(gguf.with_file_name("tokenizer.json"))?;
    let model = Model::load(&gguf)?;
    let bos = model.config().bos;
    let dflash = Dflash::load_with(&draft_dir, model.config(), &DflashLoad::from_env())?;
    let mut graph = GlimmerGraph::with_model(model)?;
    let mut draft = Some(dflash);
    let arms = [
        Arm::Plain,
        Arm::Dflash(Verifier::Batched),
        Arm::Dflash(Verifier::Exact),
        Arm::Copy(Verifier::Exact),
        Arm::Copy(Verifier::Batched),
        Arm::DflashCopy(Verifier::Batched),
    ];
    let plan_mb = env_usize("TACHYON_BENCH_PLAN_MB", 24000);
    let mem = tachyon_mlx::memory();
    println!(
        "loaded: active {:.2} GB, peak {:.2} GB",
        mem.active as f64 / 1e9,
        mem.peak as f64 / 1e9
    );
    for path in &prompts {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io(e.to_string()))?;
        let mut prompt = vec![bos];
        prompt.extend(tokenizer.encode(&text));
        println!(
            "prompt {} ({} tokens)",
            path.file_name().unwrap().to_string_lossy(),
            prompt.len()
        );
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let arms: Vec<Arm> = arms
            .iter()
            .copied()
            .filter(|a| !matches!(a, Arm::DflashCopy(_)) || name.contains("edit"))
            .collect();
        let mut speeds = vec![Vec::new(); arms.len()];
        let mut last: Vec<Option<Run>> = arms.iter().map(|_| None).collect();
        let mut hashes = vec![Vec::new(); arms.len()];
        for rep in 0..reps {
            for (i, &arm) in arms.iter().enumerate() {
                let r = run(&mut graph, &mut draft, arm, &prompt, n)?;
                let mem = tachyon_mlx::memory();
                let rss = rss_gb();
                println!(
                    "  rep {rep} {:<20} {:7.2} tok/s  mlx active {:.2} cache {:.2} peak {:.2} GB, rss peak {:.2} GB",
                    arm.name(),
                    r.tok_s,
                    mem.active as f64 / 1e9,
                    mem.cache as f64 / 1e9,
                    mem.peak as f64 / 1e9,
                    rss
                );
                let limit = plan_mb as f64 * 1.048576 * 1.1 / 1000.0;
                if mem.peak as f64 / 1e9 > limit || rss > limit {
                    eprintln!("abort: footprint passed the plan of {plan_mb} MB by more than 10 %");
                    std::process::exit(3);
                }
                speeds[i].push(r.tok_s);
                hashes[i].push(r.tokens.clone());
                last[i] = Some(r);
            }
        }
        let plain = last[0].as_ref().unwrap().tokens.clone();
        for (i, &arm) in arms.iter().enumerate() {
            let r = last[i].as_ref().unwrap();
            let mut s = speeds[i].clone();
            let (lo, hi) = (
                s.iter().cloned().fold(f64::MAX, f64::min),
                s.iter().cloned().fold(0.0, f64::max),
            );
            let first = hashes[i]
                .iter()
                .filter_map(|t| plain.iter().zip(t).position(|(a, b)| a != b))
                .min();
            let stable = hashes[i].windows(2).all(|w| w[0] == w[1]);
            let div = match first {
                None => "identical to plain in every repetition".to_string(),
                Some(j) => format!(
                    "first divergence from plain at token {j}, plain top-2 logit margin there {:.4}",
                    margin(graph.model(), &prompt, &plain, j)?
                ),
            };
            println!(
                "{:<20} median {:7.2} tok/s (min {:.2}, max {:.2}), {:.2} accepted drafts and {:.2} tokens per drafted round, {div}, repeatable {stable}",
                arm.name(),
                median(&mut s),
                lo,
                hi,
                r.accepted,
                r.per_round
            );
            if !r.counters.is_empty() {
                println!("    {}", r.counters);
            }
        }
    }
    let mem = tachyon_mlx::memory();
    println!("peak footprint {:.2} GB", mem.peak as f64 / 1e9);
    Ok(())
}
