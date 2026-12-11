//! Load + TTFT + decode benchmark of the portable backend on a real checkpoint.
//!
//! ```text
//! TACHYON_PROMPT_LEN=128,512 TACHYON_TOKENS=16 \
//!   cargo run --release -p tachyon-portable --bin tachyon-portable-run -- cpu
//! ```
//!
//! The argument is the kernel set (default `cpu`). Env: `TACHYON_QWEN4_DIR`
//! (checkpoint, default `~/.cache/qwen4-35b`), `TACHYON_PROMPT_LEN` (default
//! 128; a comma list runs each length on the one loaded model),
//! `TACHYON_TOKENS` (decode steps, default 16), `TACHYON_PROMPT_IDS`
//! (comma-separated ids instead of the synthetic prompt). Prints one JSON
//! object per prompt on stdout; progress goes to stderr.

use std::time::Instant;

use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

/// The golden chat-prompt prefix; the synthetic prompt starts with it.
const PREFIX: [u32; 8] = [248045, 8678, 198, 24342, 286, 4879, 369, 716];

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn synthetic_prompt(len: usize, vocab: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = PREFIX
        .iter()
        .copied()
        .filter(|&t| (t as usize) < vocab)
        .take(len)
        .collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let span = vocab.saturating_sub(1000).clamp(1, 150_000) as u64;
    while ids.len() < len {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ids.push((1000 + (x >> 33) % span).min(vocab as u64 - 1) as u32);
    }
    ids
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tachyon-portable-run: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let kernels = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let dir = tachyon_model::default_checkpoint_dir();
    let tokens = env_usize("TACHYON_TOKENS", 16);
    eprintln!("loading {} with kernels {kernels}", dir.display());
    let t0 = Instant::now();
    let mut graph = PortableGraph::load(&dir, &kernels)?;
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!("loaded in {load_s:.2} s: {}", graph.summary());
    let vocab = graph.config().vocab;
    let prompts: Vec<Vec<u32>> = match std::env::var("TACHYON_PROMPT_IDS") {
        Ok(list) => vec![
            list.split(',')
                .map(|t| t.trim().parse::<u32>())
                .collect::<Result<_, _>>()?,
        ],
        Err(_) => std::env::var("TACHYON_PROMPT_LEN")
            .unwrap_or_else(|_| "128".into())
            .split(',')
            .map(|t| Ok(synthetic_prompt(t.trim().parse::<usize>()?.max(1), vocab)))
            .collect::<Result<_, std::num::ParseIntError>>()?,
    };
    for prompt in &prompts {
        graph.reset();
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
        let mut sorted = step_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let p50 = percentile(&sorted, 0.5);
        println!(
            "{{\"backend\":\"portable\",\"kernels\":\"{}\",\"device\":\"{}\",\"load_s\":{load_s:.3},\"prompt\":{},\"ttft_ms\":{ttft_ms:.1},\"prefill_tok_s\":{:.2},\"decode_tokens\":{tokens},\"decode_ms_p50\":{p50:.1},\"decode_ms_p90\":{:.1},\"decode_tok_s_p50\":{:.2},\"tokens\":{:?}}}",
            graph.kernels().name(),
            graph.kernels().device(),
            prompt.len(),
            prompt.len() as f64 / (ttft_ms / 1e3),
            percentile(&sorted, 0.9),
            if p50 > 0.0 { 1e3 / p50 } else { 0.0 },
            generated
        );
    }
    Ok(())
}
