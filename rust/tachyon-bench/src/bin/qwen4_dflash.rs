//! DFlash 2 speculative decoding against plain greedy decoding, on the real
//! Qwen4-35B-A3B target. Needs the 32 GB model and the 0.8 GB draft resident;
//! take the model lock before running it.
//!
//! ```text
//! qwen4_dflash [--cost] [--spec] [--diverge] [--tokens N] [--prompts N] [--help]
//! ```
//!
//! * default (both parts): `cost` then `spec`.
//! * `--cost`: m(K) for K = 1..16 on every verification path (the fused
//!   `Model::verify`, the op-path `Model::verify_rows`), one plain step on
//!   each, and the draft's per-round cost; prints the speedup model
//!   `E[tokens] / (m(8) + d)` and the acceptance length each m(8) needs.
//! * `--diverge`: where the DFlash rounds' target computation departs from
//!   plain greedy decoding: per prompt, the one-position decode steps' logits
//!   (the reference) against the same positions teacher-forced through each
//!   arm (prefill without the cache reserve, DFlash prefill, K-row
//!   verification with and without capture, with a rollback), compared bit
//!   for bit.
//! * `--cost-long`: m(K), d and the MLX / swap traffic per verification round
//!   at the context of the first prompt of each file set (long contexts).
//! * `--spec`: per prompt, plain greedy on the fused path (the speed
//!   baseline and the reference of the fused rounds), plain greedy on the op
//!   path (the reference of the op-path rounds), and for every width in
//!   `TACHYON_BENCH_WIDTHS` (4,8) DFlash rounds on the fused path
//!   (`Model::verify`, exact by construction) and on the op path
//!   (`Model::verify_rows`). Prints acceptance length, per-position
//!   acceptance, draft and verify ms per round, tok/s, speedups, and whether
//!   each run's token hash equals its path's plain run (the op path needs
//!   `TACHYON_ROWS_PAD=8` to be exact). `TACHYON_BENCH_PATHS=fused|op|both`.
//!
//! * `--arm NAME:KEY=VAL,KEY=VAL` (repeatable): another DFlash variant per
//!   prompt, run in the same process right after the plain runs (arm `base`
//!   is the process environment; `--no-base` drops it). Keys are the round
//!   policy switches (`TACHYON_DFLASH_WIDTH`, `_ADAPTIVE`, `_COST`,
//!   `_CONF_CUM`, `_GIVEUP`, ...). The summary has one line per arm and set.
//! * `TACHYON_PROMPTS_FILE=prompts.json`: more prompts, in
//!   sets (`--prompts 0` skips the built-in ones); `TACHYON_PROMPTS_FILTER=a,b`
//!   keeps the file prompts whose name contains one of the substrings.
//! * `TACHYON_BENCH_SAMPLE=t,top_p,top_k[,presence,frequency]` (e.g.
//!   `0.6,0.95,20`): every run samples instead (seed `TACHYON_BENCH_SEED`, 1,
//!   mixed with the prompt name): plain runs on the device sampler, DFlash
//!   runs with speculative sampling (`spec_sample`); the draft's walk is the
//!   arm's `TACHYON_DFLASH_SAMPLE_DRAFT` (`walk` | `point`) and
//!   `TACHYON_DFLASH_DRAFT_T`, the acceptance rule its `TACHYON_DFLASH_VERIFY`
//!   (`block` | `token`). Hashes no longer match (lossless in
//!   distribution, not in bits) except with top_k 1, which is greedy.
//!
//! Env: `TACHYON_QWEN4_DIR` (`~/.cache/qwen4-35b`), `TACHYON_DFLASH_DIR`
//! (`~/.cache/qwen4-35b-dflash2`), `TACHYON_TOKENS` (192), `TACHYON_ROWS_PAD`
//! (0; 8 only for the op path: it pads the fused path's
//! single-row products, so fused verification stops matching a decode step), `TACHYON_DFLASH_WIDTH` (the
//! draft's block, 8),
//! `TACHYON_PREFILL_CHUNK` (256), `TACHYON_SPEC_PLAIN_REPS` (1),
//! `TACHYON_COST_REPS` (10), `TACHYON_COST_MAX_K` (16),
//! `TACHYON_BENCH_WIDTHS` (4,8; at most the draft's block), `TACHYON_BENCH_PATHS`
//! (both), `TACHYON_BENCH_FORCE_MEMORY=1` (skip the free-memory refusal),
//! `TACHYON_CACHE_LIMIT_MB` (MLX allocator cache cap; unset, the cache grows to ~15 GB).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use tachyon_engine::decode::ModelGraph;
use tachyon_engine::dflash_rounds::{
    DflashRounds, DraftSampling, PolicyConfig, PolicyCounters, dflash_width_from,
};
use tachyon_engine::sample::SampleParams;
use tachyon_engine::spec_sample::Verify;
use tachyon_engine::worker::DecodeGraph;
use tachyon_mlx::MlxArray;
use tachyon_model::chat_template::{ChatTemplate, Message};
use tachyon_model::qwen4::{Cache, Dflash, DflashLoad, Model, argmax_rows, capture_aux};
use tachyon_model::tokenizer::Tokenizer;

const GIB: f64 = (1u64 << 30) as f64;

/// The canonical 34-token prompt (`golden/prompt_ids.json`).
const CANONICAL: [u32; 34] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
    7734, 264, 2716, 12654, 709, 421, 16915, 287, 264, 10278, 1103, 13, 248046, 198, 248045, 74455,
    198, 248068,
];

/// The host copy of `logits`, `[rows * vocab]`.
fn host(logits: &MlxArray) -> Vec<f32> {
    logits
        .to_vec_f32()
        .unwrap_or_else(|e| fail(format!("logits to host: {e}")))
}

/// Rows of `a` and `b` (`vocab` wide) that differ in any bit, with the max
/// abs difference and whether the argmax differs.
fn compare_rows(a: &[f32], b: &[f32], vocab: usize) -> Vec<(usize, f32, bool)> {
    let top = |r: &[f32]| {
        r.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map_or(0, |(i, _)| i)
    };
    a.chunks(vocab)
        .zip(b.chunks(vocab))
        .enumerate()
        .filter(|(_, (x, y))| x.iter().zip(*y).any(|(p, q)| p.to_bits() != q.to_bits()))
        .map(|(i, (x, y))| {
            let d = x
                .iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f32::max);
            (i, d, top(x) != top(y))
        })
        .collect()
}

struct DivArm {
    name: String,
    rows: usize,
    diff: Vec<(usize, f32, bool)>,
}

impl DivArm {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            rows: 0,
            diff: Vec::new(),
        }
    }

    /// `got` is the logits of reference rows `at..`.
    fn add(&mut self, at: usize, reference: &[Vec<f32>], got: &[f32], vocab: usize) {
        let n = got.len() / vocab;
        let flat: Vec<f32> = reference[at..at + n].iter().flatten().copied().collect();
        self.rows += n;
        self.diff.extend(
            compare_rows(&flat, got, vocab)
                .into_iter()
                .map(|(i, d, t)| (at + i, d, t)),
        );
    }

    fn print(&self, prompt: &str) {
        match self.diff.first() {
            None => println!(
                "diverge prompt={prompt} arm={} rows={} bit_equal=1",
                self.name, self.rows
            ),
            Some(&(i, d, t)) => println!(
                "diverge prompt={prompt} arm={} rows={} bit_equal=0 differing_rows={} first_row={i} \
                 max_abs={d:.4e} argmax_differs={}",
                self.name,
                self.rows,
                self.diff.len(),
                t as u8
            ),
        }
    }
}

/// The engine's prefill for a short prompt: the cache reserved for the
/// prompt plus decode headroom when `reserve`, chunks, the last token alone.
fn engine_prefill(model: &Model, prompt: &[u32], chunk: usize, reserve: bool) -> (Cache, u32) {
    let mut cache = model.new_cache();
    if reserve {
        cache.reserve(prompt.len() + tachyon_model::qwen4::cache::KV_DECODE_HEADROOM);
    }
    let head = prompt.len() - 1;
    let mut at = 0;
    while at < head {
        let end = (at + chunk).min(head);
        model
            .forward_cached_last(&mut cache, &prompt[at..end])
            .unwrap_or_else(|e| fail(format!("prefill: {e}")));
        at = end;
    }
    let logits = model
        .forward_cached_last(&mut cache, &prompt[head..])
        .unwrap_or_else(|e| fail(format!("prefill: {e}")));
    let first = argmax_rows(&logits).unwrap_or_else(|e| fail(e))[0];
    (cache, first)
}

fn step_arm(
    model: &Model,
    mut cache: Cache,
    arm: &mut DivArm,
    tokens: &[u32],
    reference: &[Vec<f32>],
    vocab: usize,
) {
    for (i, t) in tokens.iter().take(reference.len()).enumerate() {
        let l = model
            .forward_cached(&mut cache, &[*t])
            .unwrap_or_else(|e| fail(format!("step: {e}")));
        arm.add(i, reference, &host(&l), vocab);
    }
}

fn diverge_part(
    model: &Model,
    mut draft: Dflash,
    prompts: &[Prompt],
    steps: usize,
    chunk: usize,
) -> Dflash {
    println!("== diverge ==");
    let vocab = model.cfg.vocab;
    let capture = draft.cfg.capture_layers();
    for Prompt {
        name, ids: prompt, ..
    } in prompts
    {
        let (mut cache, first) = engine_prefill(model, prompt, chunk, true);
        let mut tokens = vec![first];
        let mut reference: Vec<Vec<f32>> = Vec::new();
        for _ in 1..steps {
            let logits = model
                .forward_cached(&mut cache, &[*tokens.last().unwrap()])
                .unwrap_or_else(|e| fail(format!("step: {e}")));
            reference.push(host(&logits));
            tokens.push(argmax_rows(&logits).unwrap_or_else(|e| fail(e))[0]);
        }
        let n = reference.len();
        println!(
            "diverge prompt={name} reference_hash={:016x}",
            hash(&tokens)
        );
        let mut arms = Vec::new();

        let (c, f) = engine_prefill(model, prompt, chunk, true);
        let mut arm = DivArm::new("repeat_run");
        if f != first {
            fail("prefill is not deterministic");
        }
        step_arm(model, c, &mut arm, &tokens, &reference, vocab);
        arms.push(arm);

        let (c, f) = engine_prefill(model, prompt, chunk, false);
        let mut arm = DivArm::new(format!(
            "no_reserve_prefill first_same={}",
            (f == first) as u8
        ));
        step_arm(model, c, &mut arm, &tokens, &reference, vocab);
        arms.push(arm);

        let (mut c, _) = engine_prefill(model, prompt, chunk, true);
        let mut arm = DivArm::new("device_step");
        let l = model
            .forward_cached(&mut c, &[tokens[0]])
            .unwrap_or_else(|e| fail(format!("step: {e}")));
        arm.add(0, &reference, &host(&l), vocab);
        let mut idx = l.argmax().unwrap_or_else(|e| fail(e));
        for i in 1..n {
            let l = model
                .step_device(&mut c, &idx)
                .unwrap_or_else(|e| fail(format!("device step: {e}")));
            idx = l.argmax().unwrap_or_else(|e| fail(e));
            arm.add(i, &reference, &host(&l), vocab);
            c.resolve_lazy(tokens[i]);
        }
        arms.push(arm);

        let mut rounds = DflashRounds::new(draft);
        let mut c = model.new_cache();
        let f = rounds
            .prefill(model, &mut c, prompt, chunk)
            .unwrap_or_else(|e| fail(format!("dflash prefill: {e}")));
        draft = rounds.into_draft();
        let mut arm = DivArm::new(format!("dflash_prefill first_same={}", (f == first) as u8));
        step_arm(model, c, &mut arm, &tokens, &reference, vocab);
        arms.push(arm);

        for (k, cap, keep, wrong) in [
            (4usize, false, 4usize, false),
            (8, false, 8, false),
            (8, true, 8, false),
            (8, true, 3, false),
            (4, true, 2, false),
            (8, true, 3, true),
            (8, true, 1, true),
            (4, true, 2, true),
            (4, true, 1, true),
        ] {
            let (mut c, _) = engine_prefill(model, prompt, chunk, true);
            let mut arm = DivArm::new(format!(
                "verify_k{k}{}_keep{keep}{}",
                if cap { "_capture" } else { "" },
                if wrong { "_wrong_tail" } else { "" }
            ));
            let mut j = 0;
            while j + k <= n {
                let mut ids = tokens[j..j + k].to_vec();
                if wrong {
                    for id in &mut ids[keep..] {
                        *id ^= 0x5a5;
                    }
                }
                let ids = &ids[..];
                let v = if cap {
                    capture_aux(&capture, || model.verify(&mut c, ids))
                        .unwrap_or_else(|e| fail(format!("verify: {e}")))
                        .0
                } else {
                    model
                        .verify(&mut c, ids)
                        .unwrap_or_else(|e| fail(format!("verify: {e}")))
                };
                let l = host(&v.logits);
                arm.add(j, &reference, &l[..keep * vocab], vocab);
                if keep < k {
                    c.rollback(v.partial[keep - 1].try_clone().unwrap_or_else(|e| fail(e)));
                }
                j += keep;
            }
            arms.push(arm);
        }
        for arm in &arms {
            arm.print(name);
        }
        for width in widths() {
            let mut rounds = DflashRounds::new(draft);
            rounds.set_width(width);
            let mut c = model.new_cache();
            let f = rounds
                .prefill(model, &mut c, prompt, chunk)
                .unwrap_or_else(|e| fail(format!("dflash prefill: {e}")));
            let mut out = vec![f];
            while out.len() < steps {
                let em = rounds
                    .round(model, &mut c, *out.last().unwrap())
                    .unwrap_or_else(|e| fail(format!("round: {e}")));
                out.extend(em);
            }
            out.truncate(steps);
            draft = rounds.into_draft();
            match out.iter().zip(&tokens).position(|(a, b)| a != b) {
                None => {
                    println!("diverge prompt={name} arm=rounds_w{width} tokens={steps} equal=1")
                }
                Some(i) => {
                    let r = &reference[i - 1];
                    println!(
                        "diverge prompt={name} arm=rounds_w{width} equal=0 first_mismatch={i} \
                         ref_token={} got_token={} ref_logit={} got_logit={}",
                        tokens[i], out[i], r[tokens[i] as usize], r[out[i] as usize]
                    );
                }
            }
        }
    }
    draft
}

const CHAT: &[(&str, &str)] = &[
    (
        "code",
        "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, \
         then explain its edge cases.",
    ),
    (
        "prose",
        "Summarize the causes of the French Revolution in five bullet points, then write one \
         paragraph on its long-term consequences for Europe.",
    ),
    (
        "agent-json",
        "You can call tools by replying with a single JSON object {\"tool\": <name>, \
         \"arguments\": {...}}. Tools: search_files(query: string, path: string), \
         read_file(path: string, start_line: int, end_line: int), run_tests(target: string). \
         The user asked: find where the retry backoff is configured in this repository and show \
         the first 40 lines of that file. Reply with only the JSON for your first tool call, \
         then the JSON for the follow-up read_file call.",
    ),
];

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("qwen4_dflash: {msg}");
    std::process::exit(2);
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| fail("HOME is not set")))
}

fn env_path(name: &str, default: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(default))
}

fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(v) => v
            .trim()
            .parse()
            .unwrap_or_else(|_| fail(format!("{name}={v:?} is not a number"))),
        Err(_) => default,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn hash(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
        (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn sh(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `(total RAM, immediately usable RAM)` in bytes on macOS: free, inactive,
/// speculative and purgeable pages. `None` elsewhere or when the tools fail.
fn memory_state() -> Option<(f64, f64)> {
    let total: f64 = sh("sysctl", &["-n", "hw.memsize"])?.trim().parse().ok()?;
    let vm = sh("vm_stat", &[])?;
    let page: f64 = vm
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |key: &str| -> f64 {
        vm.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split(':').nth(1))
            .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
            .unwrap_or(0.0)
    };
    let usable = (pages("Pages free")
        + pages("Pages inactive")
        + pages("Pages speculative")
        + pages("Pages purgeable"))
        * page;
    Some((total, usable))
}

fn preflight(model_dir: &Path, draft_dir: &Path) {
    for (what, dir, file) in [
        ("target model", model_dir, "model.safetensors.index.json"),
        ("target tokenizer", model_dir, "tokenizer.json"),
        ("draft config", draft_dir, "config.json"),
        ("draft weights", draft_dir, "model.safetensors"),
    ] {
        if !dir.join(file).is_file() {
            fail(format!(
                "{what}: {} not found (set TACHYON_QWEN4_DIR / TACHYON_DFLASH_DIR)",
                dir.join(file).display()
            ));
        }
    }
    // Target 32 GB + draft 0.8 GB + KV, caches and the K-row tapes.
    let need = 34.0 * GIB;
    match memory_state() {
        Some((total, usable)) => {
            println!(
                "memory: {:.1} GiB RAM, {:.1} GiB free+inactive+purgeable, need ~{:.0} GiB",
                total / GIB,
                usable / GIB,
                need / GIB
            );
            if total < 40.0 * GIB {
                fail(format!(
                    "{:.0} GiB of RAM cannot hold the 32 GB target and the draft",
                    total / GIB
                ));
            }
            if usable < need && std::env::var_os("TACHYON_BENCH_FORCE_MEMORY").is_none() {
                fail(format!(
                    "only {:.1} GiB is free (free + inactive + purgeable); close other model \
                     processes or set TACHYON_BENCH_FORCE_MEMORY=1",
                    usable / GIB
                ));
            }
        }
        None => println!("memory: could not read vm_stat/sysctl, no free-memory check"),
    }
}

fn mlx_mem(label: &str) {
    let m = tachyon_mlx::memory();
    println!(
        "mlx memory {label}: active {:.2} GiB cache {:.2} GiB peak {:.2} GiB",
        m.active as f64 / GIB,
        m.cache as f64 / GIB,
        m.peak as f64 / GIB
    );
}

/// The plain prefill's grid; returns the cache and the first greedy token.
fn prefill(model: &Model, prompt: &[u32], chunk: usize) -> (Cache, u32) {
    let mut cache = model.new_cache();
    let head = prompt.len() - 1;
    let mut at = 0;
    while at < head {
        let end = (at + chunk).min(head);
        model
            .forward_cached_last(&mut cache, &prompt[at..end])
            .unwrap_or_else(|e| fail(format!("prefill: {e}")));
        at = end;
    }
    let logits = model
        .forward_cached_last(&mut cache, &prompt[head..])
        .unwrap_or_else(|e| fail(format!("prefill: {e}")));
    let first = argmax_rows(&logits).unwrap_or_else(|e| fail(e))[0];
    (cache, first)
}

struct Cost {
    /// `m[k]` for k = 0..: verify ms over a plain step's, `[0]` unused.
    m: Vec<f64>,
    plain_ms: f64,
}

/// m(K) on one path: K-row verification wall time over one plain step's.
fn cost_path(model: &Model, prompt: &[u32], chunk: usize, max_k: usize, rows: bool) -> Cost {
    let reps = env_usize("TACHYON_COST_REPS", 10).max(3);
    let (mut cache, first) = prefill(model, prompt, chunk);
    let mut token = first;
    let mut plain = Vec::new();
    for i in 0..reps + 3 {
        let t = Instant::now();
        let logits = model
            .forward_cached(&mut cache, &[token])
            .unwrap_or_else(|e| fail(format!("step: {e}")));
        token = argmax_rows(&logits).unwrap_or_else(|e| fail(e))[0];
        if i >= 3 {
            plain.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let plain_ms = median(plain);
    let mut m = vec![0.0];
    for k in 1..=max_k {
        let mut times = Vec::new();
        for i in 0..reps + 2 {
            let before = cache
                .try_clone()
                .unwrap_or_else(|e| fail(format!("cache clone: {e}")));
            let ids: Vec<u32> = (0..k)
                .map(|j| if j == 0 { token } else { token ^ j as u32 })
                .collect();
            let t = Instant::now();
            let logits = if rows {
                model.verify_rows(&mut cache, &ids).map(|v| v.logits)
            } else {
                model.verify(&mut cache, &ids).map(|v| v.logits)
            }
            .unwrap_or_else(|e| fail(format!("verify K={k}: {e}")));
            let _ = argmax_rows(&logits).unwrap_or_else(|e| fail(e));
            if i >= 2 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            cache = before;
        }
        m.push(median(times) / plain_ms);
    }
    Cost { m, plain_ms }
}

fn print_cost(name: &str, c: &Cost) {
    println!("cost path={name} plain_ms={:.2}", c.plain_ms);
    for (k, m) in c.m.iter().enumerate().skip(1) {
        println!(
            "cost path={name} K={k} verify_ms={:.2} m={m:.3}",
            m * c.plain_ms
        );
    }
}

/// The draft's cost per round, ms: context update for `rows` new positions
/// plus one proposal, on the context of `prompt`, on the model's current path.
fn draft_ms(model: &Model, draft: &Dflash, prompt: &[u32], chunk: usize) -> f64 {
    let capture = draft.cfg.capture_layers();
    let mut cache = model.new_cache();
    let mut dcache = draft.new_cache();
    let head = prompt.len() - 1;
    let mut at = 0;
    while at <= head {
        let end = if at < head {
            (at + chunk).min(head)
        } else {
            head + 1
        };
        let (_, aux) = capture_aux(&capture, || {
            model.forward_cached_last(&mut cache, &prompt[at..end])
        })
        .unwrap_or_else(|e| fail(format!("capture: {e}")));
        draft
            .append_context(&mut dcache, &aux)
            .unwrap_or_else(|e| fail(format!("draft context: {e}")));
        at = end;
    }
    let reps = env_usize("TACHYON_COST_REPS", 10).max(3);
    let mut times = Vec::new();
    for i in 0..reps + 2 {
        let t = Instant::now();
        let p = draft
            .propose(model, &dcache, CANONICAL[0])
            .unwrap_or_else(|e| fail(format!("propose: {e}")));
        if i >= 2 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        assert_eq!(p.tokens.len(), draft.cfg.block - 1);
    }
    median(times)
}

/// `(draft ms, plain ms, "m2,...,m8;d" of the op path)`.
fn cost_part(model: &mut Model, draft: &Dflash, chunk: usize) -> Option<(f64, f64, String)> {
    let max_k = env_usize("TACHYON_COST_MAX_K", 16).clamp(2, 64);
    println!("== cost ==");
    let mut fused = None;
    if model.verify_supported() && tachyon_model::qwen4::rows::rows_pad() == 0 {
        let c = cost_path(model, &CANONICAL, chunk, max_k, false);
        print_cost("fused", &c);
        let d_ms = draft_ms(model, draft, &CANONICAL, chunk);
        fused = Some((c, d_ms));
    } else {
        println!(
            "cost path=fused unavailable (the fused kernels are off, or TACHYON_ROWS_PAD > 0)"
        );
    }
    model.set_fused(false);
    let c = cost_path(model, &CANONICAL, chunk, max_k, true);
    print_cost("op", &c);
    let d_op_ms = draft_ms(model, draft, &CANONICAL, chunk);
    let mut paths = vec![("op", &c, d_op_ms)];
    if let Some((fc, d_ms)) = &fused {
        paths.insert(0, ("fused", fc, *d_ms));
    }
    println!("cost speedup model: speedup = E / (m(8) + d), vs plain step of the same path");
    for (name, c, d_ms) in &paths {
        let d = d_ms / c.plain_ms;
        println!(
            "cost draft path={name} draft_ms={d_ms:.2} d={d:.3} (context update + one proposal, in plain steps)"
        );
        if let Some(&m8) = c.m.get(8) {
            println!(
                "cost path={name} m8={m8:.3} d={d:.3}: break-even E={:.2}, 1.5x needs E={:.2}, 2x needs E={:.2}",
                m8 + d,
                1.5 * (m8 + d),
                2.0 * (m8 + d)
            );
        }
    }
    let (c, d_ms) = match &fused {
        Some((fc, d)) => (fc, *d),
        None => (&c, d_op_ms),
    };
    let on_fused = fused.is_some();
    let line = format!(
        "{};{:.3}",
        (2..=max_k.min(8))
            .map(|k| format!("{:.3}", c.m[k]))
            .collect::<Vec<_>>()
            .join(","),
        d_ms / c.plain_ms
    );
    println!(
        "cost line TACHYON_DFLASH_COST='{line}' ({} path, plain step {:.2} ms)",
        if on_fused { "fused" } else { "op" },
        c.plain_ms
    );
    Some((d_ms, c.plain_ms, line))
}

/// `(pages swapped out, pages swapped in)` from `vm_stat`.
fn swap_pages() -> (u64, u64) {
    let vm = sh("vm_stat", &[]).unwrap_or_default();
    let get = |key: &str| -> u64 {
        vm.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split(':').nth(1))
            .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
            .unwrap_or(0)
    };
    (get("Swapouts"), get("Swapins"))
}

/// m(K), the draft's d and the memory traffic per verification round at the
/// context of each long prompt (first of every set but the built-in one, or
/// `TACHYON_COST_LONG_PER_SET` of them). The rounds roll back through a
/// [`Cache::mark`] as `Block::keep` does, so no KV buffer is copied; the
/// MLX active/peak and swap deltas around each K show a hidden copy.
fn cost_long(model: &Model, draft: &Dflash, prompts: &[Prompt], chunk: usize) {
    let max_k = env_usize("TACHYON_COST_MAX_K", 8).clamp(2, 16);
    let reps = env_usize("TACHYON_COST_REPS", 10).max(3);
    let per_set = env_usize("TACHYON_COST_LONG_PER_SET", 1);
    println!("== cost_long ==");
    let mut seen: Vec<(&str, usize)> = Vec::new();
    for p in prompts.iter().filter(|p| p.set != "builtin") {
        match seen.iter_mut().find(|(s, _)| *s == p.set) {
            Some((_, n)) if *n >= per_set => continue,
            Some((_, n)) => *n += 1,
            None => seen.push((&p.set, 1)),
        }
        let mut cache = model.new_cache();
        cache.reserve(p.ids.len() + tachyon_model::qwen4::cache::KV_DECODE_HEADROOM);
        let head = p.ids.len() - 1;
        let t = Instant::now();
        let mut at = 0;
        while at < head {
            let end = (at + chunk).min(head);
            model
                .forward_cached_last(&mut cache, &p.ids[at..end])
                .unwrap_or_else(|e| fail(format!("prefill: {e}")));
            at = end;
        }
        let logits = model
            .forward_cached_last(&mut cache, &p.ids[head..])
            .unwrap_or_else(|e| fail(format!("prefill: {e}")));
        let mut token = argmax_rows(&logits).unwrap_or_else(|e| fail(e))[0];
        println!(
            "cost_long prompt={} set={} tokens={} prefill_s={:.1}",
            p.name,
            p.set,
            p.ids.len(),
            t.elapsed().as_secs_f64()
        );
        let mut plain = Vec::new();
        for i in 0..reps + 3 {
            let t = Instant::now();
            let logits = model
                .forward_cached(&mut cache, &[token])
                .unwrap_or_else(|e| fail(format!("step: {e}")));
            token = argmax_rows(&logits).unwrap_or_else(|e| fail(e))[0];
            if i >= 3 {
                plain.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let plain_ms = median(plain);
        println!(
            "cost_long prompt={} set={} plain_ms={plain_ms:.2}",
            p.name, p.set
        );
        let mut line = Vec::new();
        for k in 2..=max_k {
            let ids: Vec<u32> = (0..k)
                .map(|j| if j == 0 { token } else { token ^ j as u32 })
                .collect();
            let mut times = Vec::new();
            {
                let mark = cache
                    .mark()
                    .unwrap_or_else(|e| fail(format!("cache mark: {e}")));
                let logits = model
                    .verify(&mut cache, &ids)
                    .map(|v| v.logits)
                    .unwrap_or_else(|e| fail(format!("verify K={k}: {e}")));
                let _ = argmax_rows(&logits).unwrap_or_else(|e| fail(e));
                cache.rollback(mark);
            }
            let (so0, si0) = swap_pages();
            tachyon_mlx::memory_reset_peak();
            let m0 = tachyon_mlx::memory();
            for i in 0..reps + 2 {
                let mark = cache
                    .mark()
                    .unwrap_or_else(|e| fail(format!("cache mark: {e}")));
                let t = Instant::now();
                let logits = model
                    .verify(&mut cache, &ids)
                    .map(|v| v.logits)
                    .unwrap_or_else(|e| fail(format!("verify K={k}: {e}")));
                let _ = argmax_rows(&logits).unwrap_or_else(|e| fail(e));
                if i >= 2 {
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
                cache.rollback(mark);
            }
            let m1 = tachyon_mlx::memory();
            let (so1, si1) = swap_pages();
            let ms = median(times);
            line.push(ms / plain_ms);
            println!(
                "cost_long prompt={} set={} K={k} verify_ms={ms:.2} m={:.3} active_delta_mib={:.1} \
                 peak_over_active_mib={:.1} cache_mib={:.1} swapouts={} swapins={}",
                p.name,
                p.set,
                ms / plain_ms,
                (m1.active as f64 - m0.active as f64) / (1 << 20) as f64,
                (m1.peak as f64 - m0.active as f64) / (1 << 20) as f64,
                m1.cache as f64 / (1 << 20) as f64,
                so1 - so0,
                si1 - si0
            );
        }
        let d_ms = draft_ms(model, draft, &p.ids, chunk);
        println!(
            "cost_long prompt={} set={} draft_ms={d_ms:.2} d={:.3} line TACHYON_DFLASH_COST='{};{:.3}'",
            p.name,
            p.set,
            d_ms / plain_ms,
            line.iter()
                .take(7)
                .map(|m| format!("{m:.3}"))
                .collect::<Vec<_>>()
                .join(","),
            d_ms / plain_ms
        );
    }
}

/// `TACHYON_BENCH_SAMPLE` for `prompt` (see the module docs).
fn sample_params(vocab: usize, prompt: &str) -> Option<SampleParams> {
    let text = std::env::var("TACHYON_BENCH_SAMPLE").ok()?;
    let v: Vec<f32> = text
        .split(',')
        .map(|x| {
            x.trim()
                .parse::<f32>()
                .unwrap_or_else(|_| fail(format!("TACHYON_BENCH_SAMPLE: {text}")))
        })
        .collect();
    if v.len() < 3 {
        fail("TACHYON_BENCH_SAMPLE needs t,top_p,top_k");
    }
    let seed = env_usize("TACHYON_BENCH_SEED", 1) as u64
        ^ hash(&prompt.bytes().map(u32::from).collect::<Vec<_>>());
    Some(SampleParams {
        temperature: v[0],
        top_p: v[1],
        top_k: v[2] as usize,
        min_p: 0.0,
        seed: Some(seed),
        vocab,
        presence_penalty: v.get(3).copied().unwrap_or(0.0),
        frequency_penalty: v.get(4).copied().unwrap_or(0.0),
        history: false,
    })
}

/// Greedy tokens from a `ModelGraph`: the prefill's token and `n - 1` steps;
/// the steps' tok/s. With `sample`, drawn tokens instead.
fn generate(
    graph: &mut ModelGraph,
    prompt: &[u32],
    n: usize,
    sample: Option<&SampleParams>,
) -> (Vec<u32>, f64) {
    // A prefix snapshot made on the other path would carry its bits.
    graph.clear_prefix();
    let first = match sample {
        Some(p) => graph.prefill_token_sampled(prompt, p),
        None => graph.prefill_token(prompt),
    }
    .unwrap_or_else(|e| fail(format!("prefill: {e}")));
    let mut out = vec![first];
    let t = Instant::now();
    while out.len() < n {
        let last = *out.last().unwrap();
        let next = if out.len() + 1 == n {
            graph.decode_token_last(last)
        } else {
            graph.decode_token(last)
        }
        .unwrap_or_else(|e| fail(format!("decode: {e}")));
        out.push(next);
    }
    (out, (n - 1) as f64 / t.elapsed().as_secs_f64())
}

fn flat(text: &str) -> String {
    text.chars()
        .take(90)
        .map(|c| if c == '\n' { '|' } else { c })
        .collect()
}

/// One prompt: its name, the set it belongs to and its token ids.
struct Prompt {
    name: String,
    set: String,
    ids: Vec<u32>,
}

/// A variant of the DFlash run: environment overrides for the round policy
/// and the draft's load, over the process environment.
struct Arm {
    name: String,
    env: Vec<(String, String)>,
}

impl Arm {
    fn get(&self, key: &str) -> Option<String> {
        self.env
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
            .or_else(|| std::env::var(key).ok())
    }

    fn load(&self) -> DflashLoad {
        DflashLoad::default()
    }
}

/// `name:KEY=VALUE,KEY=VALUE` (`name` alone is the process environment).
fn parse_arm(text: &str) -> Arm {
    let (name, rest) = text.split_once(':').unwrap_or((text, ""));
    let env = rest
        .split(',')
        .filter(|kv| !kv.trim().is_empty())
        .map(|kv| {
            let (k, v) = kv
                .split_once('=')
                .unwrap_or_else(|| fail(format!("--arm {text}: {kv:?} is not KEY=VALUE")));
            (k.trim().to_string(), v.trim().to_string())
        })
        .collect();
    Arm {
        name: name.trim().to_string(),
        env,
    }
}

fn widths() -> Vec<usize> {
    let list = std::env::var("TACHYON_BENCH_WIDTHS").unwrap_or_else(|_| "4,8".into());
    let w: Vec<usize> = list
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    if w.is_empty() {
        fail("TACHYON_BENCH_WIDTHS has no number");
    }
    w
}

struct Row {
    arm: usize,
    set: String,
    name: String,
    path: &'static str,
    e: f64,
    rounds: u64,
    emitted: u64,
    reached: Vec<f64>,
    accepted: Vec<f64>,
    speed: f64,
    speed_same: f64,
    speed_fused: Option<f64>,
    exact: bool,
    matched: usize,
    draft_ms: f64,
    verify_ms: f64,
    plain_op_ms: f64,
    counters: PolicyCounters,
}

#[allow(clippy::too_many_arguments)]
fn spec_part(
    graph: &mut ModelGraph,
    mut drafts: Vec<(DflashLoad, Dflash)>,
    arms: &[Arm],
    tokenizer: &Tokenizer,
    prompts: &[Prompt],
    steps: usize,
    cost: Option<(f64, f64)>,
    fused_ok: bool,
) {
    println!("== spec ==");
    let vocab = tokenizer.token_table().len();
    let reps = env_usize("TACHYON_SPEC_PLAIN_REPS", 1).max(1);
    let which = std::env::var("TACHYON_BENCH_PATHS").unwrap_or_else(|_| "both".into());
    let want_fused = fused_ok && which != "op";
    let want_op = which != "fused";
    let mut rows: Vec<Row> = Vec::new();
    let arm_draft: Vec<usize> = arms
        .iter()
        .map(|a| {
            let want = a.load();
            drafts
                .iter()
                .position(|(l, _)| *l == want)
                .unwrap_or_else(|| fail("arm draft not loaded"))
        })
        .collect();
    for Prompt {
        name,
        set,
        ids: prompt,
    } in prompts
    {
        let sample = sample_params(vocab, name);
        let sample = sample.as_ref();
        graph.set_sampled_rounds(sample.is_some());
        // Plain, fused: the engine's default decode speed.
        let mut fused_tps = None;
        let mut fused_tokens = Vec::new();
        if want_fused {
            graph.model_mut().set_fused(true);
            graph.set_lookahead(true);
            let mut runs = Vec::new();
            for _ in 0..reps {
                let (tokens, tps) = generate(graph, prompt, steps, sample);
                if !fused_tokens.is_empty() && fused_tokens != tokens {
                    fail("plain greedy on the fused path is not deterministic");
                }
                fused_tokens = tokens;
                runs.push(tps);
            }
            fused_tps = Some(median(runs));
        }
        // Plain, op path: the reference the op-path verification must equal.
        let mut plain = Vec::new();
        let mut plain_tps = 0.0;
        if want_op {
            graph.model_mut().set_fused(false);
            graph.set_lookahead(false);
            let mut runs = Vec::new();
            for _ in 0..reps {
                let (tokens, tps) = generate(graph, prompt, steps, sample);
                if !plain.is_empty() && plain != tokens {
                    fail("plain greedy on the op path is not deterministic");
                }
                plain = tokens;
                runs.push(tps);
            }
            plain_tps = median(runs);
        }
        let shown = if want_op { &plain } else { &fused_tokens };
        println!(
            "spec prompt={name} set={set} prompt_tokens={} text={:?}",
            prompt.len(),
            flat(&tokenizer.decode(shown))
        );
        println!(
            "spec prompt={name} plain_op tok_s={plain_tps:.2} hash={:016x} plain_fused tok_s={} hash={} fused_op_match={}",
            hash(&plain),
            fused_tps.map_or("-".into(), |v| format!("{v:.2}")),
            if want_fused {
                format!("{:016x}", hash(&fused_tokens))
            } else {
                "-".into()
            },
            if want_fused && want_op {
                fused_tokens
                    .iter()
                    .zip(&plain)
                    .take_while(|(a, b)| a == b)
                    .count()
                    .to_string()
            } else {
                "-".into()
            },
        );
        let mut paths: Vec<(&'static str, bool)> = Vec::new();
        if want_fused {
            paths.push(("fused", true));
        }
        if want_op {
            paths.push(("op", false));
        }
        for &(path, on_fused) in &paths {
            let (reference, base_tps) = if on_fused {
                (&fused_tokens, fused_tps.unwrap_or(0.0))
            } else {
                (&plain, plain_tps)
            };
            for (ai, arm) in arms.iter().enumerate() {
                let (load, draft) = drafts.remove(arm_draft[ai]);
                let cfg = PolicyConfig::from_lookup(
                    &|k| arm.get(k),
                    dflash_width_from(&|k| arm.get(k), draft.cfg.block),
                );
                graph.model_mut().set_fused(on_fused);
                let mut rounds = DflashRounds::with_policy(draft, cfg);
                rounds.set_draft_sampling(DraftSampling::from_lookup(&|k| arm.get(k)));
                rounds.set_verify(Verify::from_lookup(&|k| arm.get(k)));
                graph.set_dflash(rounds);
                graph.reset_draft_stats();
                tachyon_mlx::memory_reset_peak();
                let (got, tps) = generate(graph, prompt, steps, sample);
                let mem = tachyon_mlx::memory();
                let matched = got
                    .iter()
                    .zip(reference)
                    .take_while(|(a, b)| a == b)
                    .count();
                let report = graph.rounds_report();
                let counters = graph.policy_counters().unwrap_or_default();
                let draft = graph
                    .take_dflash()
                    .unwrap_or_else(|| fail("draft not returned"));
                drafts.insert(arm_draft[ai], (load, draft));
                let gamma = drafts[arm_draft[ai]].1.cfg.block - 1;
                let (
                    e,
                    accept,
                    reached,
                    accepted,
                    draft_ms,
                    verify_ms,
                    commit_ms,
                    nrounds,
                    emitted,
                ) = match &report {
                    Some((stats, timing, _)) => {
                        let n = stats.rounds().max(1) as f64;
                        let accept: Vec<String> = (0..gamma)
                            .map(|j| {
                                stats
                                    .conditional(j)
                                    .map_or("-".into(), |p| format!("{p:.3}"))
                            })
                            .collect();
                        let reached: Vec<f64> = (0..gamma).map(|j| stats.reached(j)).collect();
                        let accepted: Vec<f64> = (0..gamma)
                            .map(|j| stats.conditional(j).unwrap_or(0.0) * stats.reached(j))
                            .collect();
                        (
                            stats.tokens_per_round().unwrap_or(0.0),
                            accept.join(","),
                            reached,
                            accepted,
                            timing.draft.as_secs_f64() * 1e3 / n,
                            timing.verify.as_secs_f64() * 1e3 / n,
                            timing.commit.as_secs_f64() * 1e3 / n,
                            stats.rounds(),
                            stats.emitted(),
                        )
                    }
                    None => (0.0, "-".into(), vec![], vec![], 0.0, 0.0, 0.0, 0, 0),
                };
                let exact = got == *reference;
                println!(
                    "spec prompt={name} arm={} dflash_{path} tokens_per_round={e:.3} rounds={nrounds} \
                     accept_pos=[{accept}] draft_ms={draft_ms:.2} verify_ms={verify_ms:.2} \
                     commit_ms={commit_ms:.2} tok_s={tps:.2} hash={:016x} hash_equal={} matched={matched}/{steps} \
                     speedup_vs_same_path_plain={:.3} speedup_vs_fused={}",
                    arm.name,
                    hash(&got),
                    exact as u8,
                    tps / base_tps,
                    fused_tps.map_or("-".into(), |f| format!("{:.3}", tps / f)),
                );
                println!(
                    "spec prompt={name} arm={} path={path} mlx active_gib={:.2} peak_gib={:.2} cache_gib={:.2}",
                    arm.name,
                    mem.active as f64 / GIB,
                    mem.peak as f64 / GIB,
                    mem.cache as f64 / GIB,
                );
                println!(
                    "spec prompt={name} arm={} path={path} policy plain_steps={} drafted_rounds={} copy_rounds={} \
                     copy_proposed={} copy_accepted={} cut_rounds={} holds={} widths={:?}",
                    arm.name,
                    counters.plain_steps,
                    counters.drafted_rounds,
                    counters.copy_rounds,
                    counters.copy_proposed,
                    counters.copy_accepted,
                    counters.cut_rounds,
                    counters.holds,
                    counters.widths,
                );
                rows.push(Row {
                    arm: ai,
                    set: set.clone(),
                    name: name.clone(),
                    path,
                    e,
                    rounds: nrounds,
                    emitted,
                    reached,
                    accepted,
                    speed: tps,
                    speed_same: tps / base_tps,
                    speed_fused: fused_tps.map(|f| tps / f),
                    exact,
                    matched,
                    draft_ms,
                    verify_ms,
                    plain_op_ms: 1e3 / base_tps,
                    counters,
                });
            }
        }
    }
    println!("== summary ==");
    let mut sets: Vec<String> = Vec::new();
    for r in &rows {
        if !sets.contains(&r.set) {
            sets.push(r.set.clone());
        }
    }
    println!(
        "{:<14} {:<10} {:<5} {:>3} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7} {:>6} {:>6}  accept by position",
        "arm",
        "set",
        "path",
        "n",
        "E mean",
        "E pool",
        "tok/s",
        "x plain",
        "x fused",
        "d ms",
        "d steps",
        "exact",
        "plain"
    );
    for (ai, arm) in arms.iter().enumerate() {
        for path in ["fused", "op"] {
            for set in sets
                .iter()
                .map(String::as_str)
                .chain(std::iter::once("all"))
            {
                let sel: Vec<&Row> = rows
                    .iter()
                    .filter(|r| r.arm == ai && r.path == path && (set == "all" || r.set == set))
                    .collect();
                if sel.is_empty() {
                    continue;
                }
                let n = sel.len() as f64;
                let mean = |f: &dyn Fn(&Row) -> f64| sel.iter().map(|r| f(r)).sum::<f64>() / n;
                let rounds: u64 = sel.iter().map(|r| r.rounds).sum();
                let emitted: u64 = sel.iter().map(|r| r.emitted).sum();
                let positions = sel.iter().map(|r| r.reached.len()).max().unwrap_or(0);
                let accept: Vec<String> = (0..positions)
                    .map(|j| {
                        let reached: f64 = sel
                            .iter()
                            .map(|r| r.reached.get(j).copied().unwrap_or(0.0))
                            .sum();
                        let accepted: f64 = sel
                            .iter()
                            .map(|r| r.accepted.get(j).copied().unwrap_or(0.0))
                            .sum();
                        if reached > 0.0 {
                            format!("{:.2}", accepted / reached)
                        } else {
                            "-".into()
                        }
                    })
                    .collect();
                let fused: Vec<f64> = sel.iter().filter_map(|r| r.speed_fused).collect();
                let d_steps = mean(&|r| {
                    if r.plain_op_ms > 0.0 {
                        r.draft_ms / r.plain_op_ms
                    } else {
                        0.0
                    }
                });
                println!(
                    "{:<14} {:<10} {:<5} {:>3} {:>7.2} {:>7.2} {:>8.2} {:>8.3} {:>8} {:>7.2} {:>7.3} {:>3}/{:<2} {:>6.0}  {}",
                    arm.name,
                    set,
                    path,
                    sel.len(),
                    mean(&|r| r.e),
                    if rounds > 0 {
                        emitted as f64 / rounds as f64
                    } else {
                        0.0
                    },
                    mean(&|r| r.speed),
                    mean(&|r| r.speed_same),
                    if fused.is_empty() {
                        "-".to_string()
                    } else {
                        format!("{:.3}", fused.iter().sum::<f64>() / fused.len() as f64)
                    },
                    mean(&|r| r.draft_ms),
                    d_steps,
                    sel.iter().filter(|r| r.exact).count(),
                    sel.len(),
                    mean(&|r| r.counters.plain_steps as f64),
                    accept.join(" "),
                );
            }
        }
    }
    for r in rows.iter().filter(|r| !r.exact) {
        println!(
            "not exact: arm={} path={} prompt={} matched {}/{steps}, verify_ms={:.2}",
            arms[r.arm].name, r.path, r.name, r.matched, r.verify_ms
        );
    }
    let mean_e = {
        let base: Vec<&Row> = rows.iter().filter(|r| r.arm == 0).collect();
        base.iter().map(|r| r.e).sum::<f64>() / base.len().max(1) as f64
    };
    println!(
        "arm {} mean E (tokens per round) = {mean_e:.3}",
        arms[0].name
    );
    if let Some((d_ms, plain_ms)) = cost {
        let d = d_ms / plain_ms;
        println!("draft d={d:.3} of a fused step (from --cost); speedup = E / (m(K) + d)");
    }
    println!("verdict: exactness = every fused row 'yes' (op rows need TACHYON_ROWS_PAD=8)");
}

fn usage() {
    println!(
        "usage: qwen4_dflash [--cost] [--spec] [--diverge] [--tokens N] [--prompts N] [--arm NAME:KEY=VAL,...]...\n\
         see the header of rust/tachyon-bench/src/bin/qwen4_dflash.rs for the environment"
    );
}

/// The prompts of `TACHYON_PROMPTS_FILE`: `{"sets": {"<set>": [{"id", "text"}]}}`,
/// each text through the chat template (thinking open, as the built-in ones);
/// an item with `messages` (OpenAI shape) is rendered as a whole conversation.
fn file_prompts(path: &Path, tokenizer: &Tokenizer) -> Vec<Prompt> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    let json: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    let sets = json["sets"]
        .as_object()
        .unwrap_or_else(|| fail(format!("{}: no \"sets\" object", path.display())));
    let mut out = Vec::new();
    for (set, items) in sets {
        for item in items.as_array().into_iter().flatten() {
            let id = item["id"].as_str().unwrap_or("?");
            let ids = match item["messages"].as_array() {
                Some(messages) => {
                    let messages: Vec<Message> = messages
                        .iter()
                        .map(|m| {
                            Message::from_json(m)
                                .unwrap_or_else(|e| fail(format!("{set}/{id}: {e}")))
                        })
                        .collect();
                    let text = ChatTemplate::qwen()
                        .render(&messages, &[])
                        .unwrap_or_else(|e| fail(format!("{set}/{id}: {e}")));
                    tokenizer.encode(&text)
                }
                None => tokenizer.encode_chat_prompt(
                    item["text"]
                        .as_str()
                        .unwrap_or_else(|| fail(format!("{set}/{id}: no text or messages"))),
                ),
            };
            out.push(Prompt {
                name: id.to_string(),
                set: set.clone(),
                ids,
            });
        }
    }
    out
}

fn main() {
    let mut run_cost = false;
    let mut run_spec = false;
    let mut run_diverge = false;
    let mut run_cost_long = false;
    let mut steps = env_usize("TACHYON_TOKENS", 192);
    let mut n_prompts = 1 + CHAT.len();
    let mut arms = vec![Arm {
        name: "base".into(),
        env: Vec::new(),
    }];
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--cost" => run_cost = true,
            "--spec" => run_spec = true,
            "--diverge" => run_diverge = true,
            "--cost-long" => run_cost_long = true,
            "--tokens" => {
                steps = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| fail("--tokens needs a number"))
            }
            "--prompts" => {
                n_prompts = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| fail("--prompts needs a number"))
            }
            "--arm" => {
                let text = args
                    .next()
                    .unwrap_or_else(|| fail("--arm needs NAME:KEY=VAL,..."));
                arms.push(parse_arm(&text));
            }
            "--no-base" => arms.retain(|a| a.name != "base" || !a.env.is_empty()),
            "--help" | "-h" => return usage(),
            other => {
                usage();
                fail(format!("unknown argument {other}"));
            }
        }
    }
    if !run_cost && !run_spec && !run_diverge && !run_cost_long {
        run_cost = true;
        run_spec = true;
    }
    if steps < 8 {
        fail("--tokens must be at least 8");
    }
    if arms.is_empty() {
        fail("--no-base needs at least one --arm");
    }
    let model_dir = env_path("TACHYON_QWEN4_DIR", ".cache/qwen4-35b");
    let draft_dir = env_path("TACHYON_DFLASH_DIR", ".cache/qwen4-35b-dflash2");
    let chunk = env_usize("TACHYON_PREFILL_CHUNK", 256).max(1);
    preflight(&model_dir, &draft_dir);
    println!(
        "rows_pad={} verify_exact={} width={} arms={:?}",
        tachyon_model::qwen4::rows::rows_pad(),
        tachyon_model::qwen4::rows::verify_exact(),
        env_usize("TACHYON_DFLASH_WIDTH", 8),
        arms.iter().map(|a| a.name.as_str()).collect::<Vec<_>>()
    );

    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .unwrap_or_else(|e| fail(format!("tokenizer: {e}")));
    let mut builtin: Vec<Prompt> = vec![Prompt {
        name: "canonical".into(),
        set: "builtin".into(),
        ids: CANONICAL.to_vec(),
    }];
    for (name, text) in CHAT {
        builtin.push(Prompt {
            name: name.to_string(),
            set: "builtin".into(),
            ids: tokenizer.encode_chat_prompt(text),
        });
    }
    builtin.truncate(n_prompts);
    let mut prompts = builtin;
    if let Some(path) = std::env::var_os("TACHYON_PROMPTS_FILE") {
        let mut more = file_prompts(Path::new(&path), &tokenizer);
        if let Ok(keep) = std::env::var("TACHYON_PROMPTS_FILTER") {
            let keep: Vec<&str> = keep
                .split(',')
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .collect();
            more.retain(|p| keep.iter().any(|k| p.name.contains(k)));
        }
        prompts.extend(more);
    }
    if prompts.is_empty() {
        fail("no prompts (--prompts 0 needs TACHYON_PROMPTS_FILE)");
    }

    let t = Instant::now();
    let mut model =
        Model::load_dir(&model_dir).unwrap_or_else(|e| fail(format!("load target: {e}")));
    println!(
        "target loaded in {:.1}s fused={}",
        t.elapsed().as_secs_f64(),
        model.verify_supported()
    );
    if let Some(mb) = std::env::var("TACHYON_CACHE_LIMIT_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        tachyon_mlx::memory_set_cache_limit(mb << 20);
    }
    mlx_mem("after target");
    let mut drafts: Vec<(DflashLoad, Dflash)> = Vec::new();
    for arm in &arms {
        let load = arm.load();
        if drafts.iter().any(|(l, _)| *l == load) {
            continue;
        }
        let t = Instant::now();
        let draft = Dflash::load_with(&draft_dir, &model.cfg, &load)
            .unwrap_or_else(|e| fail(format!("load draft: {e}")));
        println!(
            "draft {load:?} loaded in {:.1}s: block {} layers {} causal {} window {:?} capture layers {:?}",
            t.elapsed().as_secs_f64(),
            draft.cfg.block,
            draft.cfg.layers,
            draft.cfg.causal,
            draft.cfg.window,
            draft.cfg.capture_layers()
        );
        drafts.push((load, draft));
    }
    mlx_mem("after draft");

    if run_diverge {
        let (load, draft) = drafts.remove(0);
        let draft = diverge_part(&model, draft, &prompts, steps, chunk);
        drafts.insert(0, (load, draft));
    }
    if run_cost_long {
        cost_long(&model, &drafts[0].1, &prompts, chunk);
    }
    let fused_available = model.verify_supported() && tachyon_model::qwen4::rows::rows_pad() == 0;
    let cost = if run_cost {
        cost_part(&mut model, &drafts[0].1, chunk).map(|(d_ms, plain_ms, line)| {
            for arm in &mut arms {
                if arm.get("TACHYON_DFLASH_COST").is_none() {
                    arm.env.push(("TACHYON_DFLASH_COST".into(), line.clone()));
                }
            }
            (d_ms, plain_ms)
        })
    } else {
        None
    };
    if run_spec {
        let mut graph = ModelGraph::new(model);
        spec_part(
            &mut graph,
            drafts,
            &arms,
            &tokenizer,
            &prompts,
            steps,
            cost,
            fused_available,
        );
        mlx_mem("end");
    }
}
