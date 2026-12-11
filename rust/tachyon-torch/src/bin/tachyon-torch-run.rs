//! Load + TTFT + decode benchmark of the torch backend on a real checkpoint.
//!
//! ```text
//! TACHYON_TORCH_DEVICE=cuda TACHYON_PROMPT_LEN=512 TACHYON_TOKENS=64 \
//!   cargo run --release -p tachyon-torch --bin tachyon-torch-run
//! ```
//!
//! Env: `TACHYON_QWEN4_DIR` (default `~/.cache/qwen4-35b`),
//! `TACHYON_TORCH_DEVICE` (cpu | cuda[:N] | mps; default cuda when present),
//! `TACHYON_PROMPT_LEN` (default 128; a comma list such as `128,1024` runs
//! each length on the one loaded model), `TACHYON_TOKENS` (decode steps,
//! default 32), `TACHYON_PROMPT_IDS` (comma-separated ids instead of the
//! synthetic prompt), `TACHYON_TORCH_GDN_CHUNK` (chunked GatedDeltaNet prefill,
//! default 64, 0 = recurrent), `TACHYON_NO_LOCK=1` (skip the machine-wide
//! model lock, for boxes where nothing else loads the model),
//! `TACHYON_LOGITS_OUT` (a path: instead of benchmarking, prefill the first
//! prompt, decode the ids in `TACHYON_FORCE_TOKENS` (comma-separated) and write
//! every step's f32 logits there, to compare two builds step by step on the
//! same inputs), `TACHYON_SPEC_DRAFTS` (comma list of n >= 1: after the plain
//! decode, run the same prompt through verify passes of n drafts each, and
//! report their speed and whether the stream equals the plain one) with
//! `TACHYON_SPEC_DRAFT` (comma list) choosing the drafts: `wrong` (never
//! accepted: the cost of a pass), `oracle` (the plain stream: the best case),
//! `ngram` (prompt lookup; default) or `mtp` (the MTP head named by
//! `TACHYON_TORCH_MTP` drafts); `TACHYON_SPEC_REPS` repeats plain and every
//! spec arm interleaved in the one process. `TACHYON_PROMPT_IDS` takes
//! `;`-separated id lists. Prints one JSON
//! object per prompt on stdout; progress goes to stderr. Exit code 2: the
//! model lock is held.

use std::path::PathBuf;
use std::time::Instant;

use tachyon_torch::{Device, ModelLock, TorchGraph, TorchQwen4};

/// The golden chat-prompt prefix; the synthetic prompt starts with it.
const PREFIX: [u32; 8] = [248045, 8678, 198, 24342, 286, 4879, 369, 716];

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Deterministic ids in the ordinary-text range (below the special tokens).
fn synthetic_prompt(len: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = PREFIX.iter().copied().take(len).collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    while ids.len() < len {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ids.push(1000 + ((x >> 33) % 150_000) as u32);
    }
    ids
}

/// Prompt lookup: the tokens that followed the latest earlier occurrence of the
/// history's last 3, 2 or 1 tokens, padded with the last token.
fn ngram_drafts(history: &[u32], k: usize) -> Vec<u32> {
    for n in [3usize, 2, 1] {
        if history.len() <= n {
            continue;
        }
        let tail = &history[history.len() - n..];
        let end = history.len() - 1;
        if let Some(at) = (0..end.saturating_sub(n - 1))
            .rev()
            .find(|&i| &history[i..i + n] == tail)
        {
            let mut out: Vec<u32> = history[at + n..].iter().copied().take(k).collect();
            let pad = *history.last().unwrap();
            out.resize(k, pad);
            return out;
        }
    }
    vec![*history.last().unwrap(); k]
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i]
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tachyon-torch-run: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/qwen4-35b")
        });
    let device = Device::from_env()?;
    let prompts: Vec<Vec<u32>> = match std::env::var("TACHYON_PROMPT_IDS") {
        Ok(lists) => lists
            .split(';')
            .map(|list| list.split(',').map(|t| t.trim().parse::<u32>()).collect())
            .collect::<Result<_, _>>()?,
        Err(_) => std::env::var("TACHYON_PROMPT_LEN")
            .unwrap_or_else(|_| "128".into())
            .split(',')
            .map(|t| Ok(synthetic_prompt(t.trim().parse::<usize>()?.max(1))))
            .collect::<Result<_, std::num::ParseIntError>>()?,
    };
    let tokens = env_usize("TACHYON_TOKENS", 32);

    let _lock = if std::env::var("TACHYON_NO_LOCK").is_ok_and(|v| v == "1") {
        None
    } else {
        match ModelLock::try_acquire()? {
            Some(lock) => Some(lock),
            None => {
                eprintln!(
                    "tachyon-torch-run: the model lock is held by another process; not loading"
                );
                std::process::exit(2);
            }
        }
    };

    eprintln!(
        "loading {} on {device} (torch {})",
        dir.display(),
        tachyon_torch::torch_version().unwrap_or_default()
    );
    let t0 = Instant::now();
    let model = TorchQwen4::load(&dir, device)?;
    let load_s = t0.elapsed().as_secs_f64();
    let summary = model.summary();
    eprintln!("loaded in {load_s:.1} s: {summary}");
    let mut graph = TorchGraph::new(model)?;

    if let Ok(path) = std::env::var("TACHYON_LOGITS_OUT") {
        use std::io::Write;
        let forced: Vec<u32> = std::env::var("TACHYON_FORCE_TOKENS")
            .unwrap_or_default()
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| t.trim().parse::<u32>())
            .collect::<Result<_, _>>()?;
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut write = |logits: &[f32]| -> std::io::Result<()> {
            for v in logits {
                out.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };
        write(&graph.prefill(&prompts[0])?)?;
        for &token in &forced {
            write(&graph.decode(token)?)?;
        }
        return Ok(());
    }

    let kinds: Vec<String> = std::env::var("TACHYON_SPEC_DRAFT")
        .unwrap_or_else(|_| "ngram".into())
        .split(',')
        .map(|t| t.trim().to_string())
        .collect();
    let spec_ks: Vec<usize> = std::env::var("TACHYON_SPEC_DRAFTS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|t| t.trim().parse::<usize>().ok())
        .filter(|&k| k > 0)
        .collect();
    let reps = env_usize("TACHYON_SPEC_REPS", 1).max(1);

    for prompt in &prompts {
        let (ttft_ms, mut generated, mut step_ms) = plain_run(&mut graph, prompt, tokens)?;
        let mut plain_reps = vec![steady_tok_s(&step_ms)];
        let mut spec_runs: Vec<SpecArm> = spec_ks
            .iter()
            .flat_map(|&k| kinds.iter().map(move |kind| (k, kind.clone(), Vec::new())))
            .collect();
        // Interleaved in one process: plain, then every spec arm, repeated.
        for rep in 0..reps {
            if rep > 0 {
                let (_, g, sm) = plain_run(&mut graph, prompt, tokens)?;
                plain_reps.push(steady_tok_s(&sm));
                if g != generated {
                    eprintln!("plain stream changed between repetitions");
                }
                generated = g;
                step_ms = sm;
            }
            for (k, kind, runs) in spec_runs.iter_mut() {
                runs.push(spec_run(&mut graph, prompt, tokens, *k, kind, &generated)?);
            }
        }
        let decode_s: f64 = step_ms.iter().sum::<f64>() / 1e3;
        let decode_tok_s = if decode_s > 0.0 {
            tokens as f64 / decode_s
        } else {
            0.0
        };
        let steady_tok_s = steady_tok_s(&step_ms);
        let mut sorted = step_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let spec: Vec<serde_json::Value> = spec_runs
            .into_iter()
            .map(|(k, kind, runs)| {
                let mut tok_s: Vec<f64> =
                    runs.iter().map(|r| r["tok_s"].as_f64().unwrap()).collect();
                tok_s.sort_by(f64::total_cmp);
                serde_json::json!({
                    "drafts": k,
                    "draft": kind,
                    "tok_s_median": percentile(&tok_s, 0.5),
                    "tok_s_min": tok_s.first().copied().unwrap_or(0.0),
                    "tok_s_max": tok_s.last().copied().unwrap_or(0.0),
                    "runs": runs,
                })
            })
            .collect();
        let mut plain_sorted = plain_reps.clone();
        plain_sorted.sort_by(f64::total_cmp);

        let report = serde_json::json!({
            "backend": "torch",
            "device": graph.model().device_name(),
            "torch": tachyon_torch::torch_version(),
            "checkpoint": dir.display().to_string(),
            "load_s": load_s,
            "device_mb": graph.model().device_bytes() / (1 << 20),
            "prompt_len": prompt.len(),
            "ttft_ms": ttft_ms,
            "prefill_tok_s": prompt.len() as f64 / (ttft_ms / 1e3),
            "decode_tokens": tokens,
            "decode_tok_s": decode_tok_s,
            "decode_steady_tok_s": steady_tok_s,
            "decode_steady_tok_s_reps": plain_reps,
            "decode_steady_tok_s_median": percentile(&plain_sorted, 0.5),
            "decode_p50_ms": percentile(&sorted, 0.5),
            "decode_p90_ms": percentile(&sorted, 0.9),
            "generated": generated,
            "spec": spec,
            "summary": summary,
        });
        println!("{report}");
    }
    Ok(())
}

/// Drafts per pass, draft kind, and the report of each repetition.
type SpecArm = (usize, String, Vec<serde_json::Value>);

/// Steady state: without the first two steps (allocator and kernel warmup).
fn steady_tok_s(step_ms: &[f64]) -> f64 {
    let steady: Vec<f64> = step_ms.iter().skip(2).copied().collect();
    if steady.is_empty() {
        step_ms.len() as f64 * 1e3 / step_ms.iter().sum::<f64>().max(1e-9)
    } else {
        1e3 * steady.len() as f64 / steady.iter().sum::<f64>()
    }
}

/// Time to first token in ms, the generated stream, every decode step in ms.
type PlainRun = (f64, Vec<u32>, Vec<f64>);

/// Prefill, then `tokens` single-token decode steps.
fn plain_run(
    graph: &mut TorchGraph,
    prompt: &[u32],
    tokens: usize,
) -> Result<PlainRun, Box<dyn std::error::Error>> {
    let t1 = Instant::now();
    let first = graph.prefill_token(prompt)?;
    let ttft_ms = t1.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "prefill {} tokens: {ttft_ms:.1} ms, first token {first}",
        prompt.len()
    );
    let mut generated = vec![first];
    let mut step_ms = Vec::with_capacity(tokens);
    for _ in 0..tokens {
        let ts = Instant::now();
        let next = graph.decode_token(*generated.last().unwrap())?;
        step_ms.push(ts.elapsed().as_secs_f64() * 1e3);
        generated.push(next);
    }
    Ok((ttft_ms, generated, step_ms))
}

/// One speculative decode of `tokens` tokens with `k` drafts per pass from
/// `kind`, compared with the plain stream.
fn spec_run(
    graph: &mut TorchGraph,
    prompt: &[u32],
    tokens: usize,
    k: usize,
    kind: &str,
    generated: &[u32],
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let t_pre = Instant::now();
    let (first, mut head_drafts) = if kind == "mtp" || graph.has_mtp() {
        graph.prefill_spec(prompt, k as u32)?
    } else {
        (graph.prefill_token(prompt)?, Vec::new())
    };
    let ttft_ms = t_pre.elapsed().as_secs_f64() * 1e3;
    let mut out = vec![first];
    let mut history: Vec<u32> = prompt.to_vec();
    history.push(first);
    let mut rounds_ms = Vec::new();
    let mut accepted = 0usize;
    let t = Instant::now();
    while out.len() < tokens + 1 {
        let cur = *out.last().unwrap();
        let drafts = match kind {
            "wrong" => vec![1u32; k],
            "mtp" => head_drafts.clone(),
            "oracle" => {
                let at = out.len();
                let mut d: Vec<u32> = generated.iter().copied().skip(at).take(k).collect();
                d.resize(k, cur);
                d
            }
            _ => ngram_drafts(&history, k),
        };
        let ts = Instant::now();
        let (committed, next) = graph.verify_round(cur, &drafts)?;
        head_drafts = next;
        rounds_ms.push(ts.elapsed().as_secs_f64() * 1e3);
        accepted += committed.len() - 1;
        history.extend(&committed);
        out.extend(committed);
    }
    let secs = t.elapsed().as_secs_f64();
    out.truncate(tokens + 1);
    let same = out
        .iter()
        .zip(generated)
        .take_while(|(a, b)| a == b)
        .count();
    let steady: Vec<f64> = rounds_ms.iter().skip(2).copied().collect();
    let mut sorted = rounds_ms.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(serde_json::json!({
        "tok_s": (out.len() - 1) as f64 / secs,
        "ttft_ms": ttft_ms,
        "rounds": rounds_ms.len(),
        "round_ms_p50": percentile(&sorted, 0.5),
        "round_ms_steady": steady.iter().sum::<f64>() / steady.len().max(1) as f64,
        "accepted_per_round": accepted as f64 / rounds_ms.len().max(1) as f64,
        "same_prefix_as_plain": same,
        "tokens": out.len(),
    }))
}
