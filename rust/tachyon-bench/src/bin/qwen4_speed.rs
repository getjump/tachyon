//! Canonical Qwen4 speed probe.
//!
//! One model load; fixed 34-token chat prompt; fixed greedy workload; median
//! over `TACHYON_REPS` measured runs. Prints `METRIC` lines for the harness.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tachyon_bench::RunTimer;
use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;

fn checkpoint() -> PathBuf {
    tachyon_model::default_checkpoint_dir()
}

fn prompt_ids() -> Vec<u32> {
    // `TACHYON_PROMPT_IDS=<file.json>`: a JSON array of token ids (long-context A/B).
    if let Some(path) = std::env::var_os("TACHYON_PROMPT_IDS") {
        let text = std::fs::read_to_string(&path).expect("read TACHYON_PROMPT_IDS");
        return serde_json::from_str(&text).expect("TACHYON_PROMPT_IDS json");
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("golden/prompt_ids.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        // The prompt is stable; keep the fallback so the harness is standalone.
        "[248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,7734,264,2716,12654,709,421,16915,287,264,10278,1103,13,248046,198,248045,74455,198,248068]".into()
    });
    serde_json::from_str(&text).expect("prompt ids")
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let guard = tachyon_bench::guard::start();
    let dir = checkpoint();
    if !dir.join("model.safetensors.index.json").is_file() {
        eprintln!("qwen4 speed: checkpoint absent at {}", dir.display());
        std::process::exit(2);
    }
    let tokens: usize = std::env::var("TACHYON_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let reps: usize = std::env::var("TACHYON_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3)
        .max(1);
    let prompt = prompt_ids();

    let load = Instant::now();
    let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");
    eprintln!("load_ms={:.1}", load.elapsed().as_secs_f64() * 1e3);

    // Cold first request: includes the first GDN kernel JIT compile.
    let cold_ttft = prefill_once(&mut graph, &prompt);
    println!("METRIC cold_ttft_ms={:.4}", cold_ttft);

    // Warmup: one short run, not measured.
    let _ = generate(&mut graph, &prompt, 8);

    let mut decode_tps = Vec::with_capacity(reps);
    let mut prefill_ms = Vec::with_capacity(reps);
    let mut prefill_tps = Vec::with_capacity(reps);
    let mut ttft_ms = Vec::with_capacity(reps);
    let mut itl_p50 = Vec::with_capacity(reps);
    let mut hashes = Vec::with_capacity(reps);
    graph.model().reset_moe_cache_stats();
    for rep in 0..reps {
        let run = generate(&mut graph, &prompt, tokens);
        if let Some(s) = &run.decode_cache {
            println!(
                "METRIC rep{rep} decode_tok_s={:.3} decode_hit_rate={:.4} sync={} spec={} certain={} spec_misses={} spec_wasted={} union={} mb_read={:.1}",
                run.decode_tps,
                s.hit_rate(),
                s.sync_steps,
                s.spec_steps,
                s.certain_steps,
                s.spec_misses,
                s.spec_wasted,
                s.union_steps,
                s.bytes_read as f64 / 1e6
            );
        }
        decode_tps.push(run.decode_tps);
        prefill_ms.push(run.prefill_ms);
        prefill_tps.push(run.prefill_tps);
        ttft_ms.push(run.ttft_ms);
        itl_p50.push(run.itl_p50_ms);
        hashes.push(run.hash);
    }

    let stable = hashes.windows(2).all(|w| w[0] == w[1]);
    let decode_tok_s = median(decode_tps.clone());
    let prefill_tok_s = median(prefill_tps);
    let prefill_med = median(prefill_ms);
    let ttft_med = median(ttft_ms);
    let itl_med = median(itl_p50);
    println!("METRIC decode_tok_s={decode_tok_s:.4}");
    println!("METRIC prefill_tok_s={prefill_tok_s:.4}");
    println!("METRIC prompt_tokens={}", prompt.len());
    println!("METRIC decode_ms_per_tok={:.4}", 1e3 / decode_tok_s);
    println!("METRIC prefill_ms={prefill_med:.4}");
    println!("METRIC ttft_ms={ttft_med:.4}");
    println!("METRIC itl_p50_ms={itl_med:.4}");
    guard.note(
        "metrics",
        serde_json::json!({
            "decode_tok_s": decode_tok_s,
            "prefill_tok_s": prefill_tok_s,
            "prompt_tokens": prompt.len(),
            "prefill_ms": prefill_med,
            "ttft_ms": ttft_med,
            "itl_p50_ms": itl_med,
            "token_hash": hashes[0],
            "deterministic": stable,
        }),
    );
    println!("METRIC token_hash={}", hashes[0]);
    println!("METRIC deterministic={}", u8::from(stable));
    if let Some(s) = graph.model().moe_cache_stats() {
        println!("METRIC moe_hit_rate={:.4}", s.hit_rate());
        println!("METRIC moe_misses={}", s.misses);
        println!(
            "METRIC moe_mb_read_per_tok={:.2}",
            s.bytes_read as f64 / 1e6 / (reps * tokens) as f64
        );
        println!(
            "METRIC moe_steps union={} sync={} spec={} certain={} spec_misses={} spec_wasted={} transient={} arena_copies={}",
            s.union_steps,
            s.sync_steps,
            s.spec_steps,
            s.certain_steps,
            s.spec_misses,
            s.spec_wasted,
            s.transient,
            s.arena_copies
        );
        println!("METRIC moe_used_gb={:.3}", s.used_bytes as f64 / 1e9);
    }
    if let Some((proposed, accepted)) = graph.draft_stats() {
        println!(
            "METRIC draft_accept={:.4} drafts={proposed}",
            accepted as f64 / proposed.max(1) as f64
        );
    }
}

struct Run {
    decode_tps: f64,
    prefill_ms: f64,
    prefill_tps: f64,
    ttft_ms: f64,
    itl_p50_ms: f64,
    hash: u64,
    /// Expert-cache counters over the decode steps only.
    decode_cache: Option<tachyon_model::qwen4::CacheStats>,
}

fn prefill_once(graph: &mut ModelGraph, prompt: &[u32]) -> f64 {
    let t = Instant::now();
    let _ = graph.prefill_token(prompt).expect("cold prefill");
    t.elapsed().as_secs_f64() * 1e3
}

fn generate(graph: &mut ModelGraph, prompt: &[u32], n: usize) -> Run {
    let mut timer = RunTimer::start();
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(n);
    out.push(graph.prefill_token(prompt).expect("prefill"));
    let prefill = t0.elapsed();
    timer.mark();
    let cache_start = graph.model().moe_cache_stats();
    let t_decode = Instant::now();
    for i in 1..n {
        let token = *out.last().unwrap();
        let next = if i + 1 == n {
            graph.decode_token_last(token)
        } else {
            graph.decode_token(token)
        };
        out.push(next.expect("decode"));
        timer.mark();
    }
    let decode = t_decode.elapsed();
    let decode_cache = cache_start
        .zip(graph.model().moe_cache_stats())
        .map(|(a, b)| b.since(&a));
    let ttft = timer.ttft();
    let result = timer.finish("qwen4", out.clone(), 0.0);
    Run {
        decode_tps: if decode.as_secs_f64() > 0.0 {
            (n.saturating_sub(1)) as f64 / decode.as_secs_f64()
        } else {
            0.0
        },
        prefill_ms: prefill.as_secs_f64() * 1e3,
        prefill_tps: prompt.len() as f64 / prefill.as_secs_f64().max(1e-9),
        ttft_ms: ttft.as_secs_f64() * 1e3,
        itl_p50_ms: result.itl_ms_p50,
        hash: result.token_hash,
        decode_cache,
    }
}
