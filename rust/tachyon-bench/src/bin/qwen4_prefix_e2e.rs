//! Prefix reuse through the engine `ModelGraph` (not the raw model): the first
//! prefill of a prompt stores the cache after its first `len - 1` tokens; the
//! second prefill of the same prompt clones that cache and prefills one token.
//! Both passes return the last-row logits; their argmax must match.
//!
//! `TACHYON_PREFIX=0` disables the snapshot (both passes are full prefills).
//! `TACHYON_PREFIX_E2E_TOKENS` (default 1024) repeats the golden 34-token
//! prompt to that length. The first pass is the one-time prefix build; the hit
//! median is the reusable TTFT.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;

fn checkpoint() -> PathBuf {
    std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/qwen4-35b")
        })
}

fn prompt_ids() -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("golden/prompt_ids.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        "[248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,7734,264,2716,12654,709,421,16915,287,264,10278,1103,13,248046,198,248045,74455,198,248068]".into()
    });
    serde_json::from_str(&text).expect("prompt ids")
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = checkpoint();
    if !dir.join("model.safetensors.index.json").is_file() {
        eprintln!("qwen4 prefix_e2e: checkpoint absent at {}", dir.display());
        std::process::exit(2);
    }
    let tokens = env_usize("TACHYON_PREFIX_E2E_TOKENS", 1024).max(2);
    let reps = env_usize("TACHYON_PREFIX_E2E_REPS", 3).max(1);
    let base = prompt_ids();
    let prompt: Vec<u32> = base.iter().copied().cycle().take(tokens).collect();

    let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");

    // First pass: full prefill; it also stores the prefix snapshot.
    let t = Instant::now();
    let full_logits = graph.prefill(&prompt).expect("full prefill");
    let full_ms = t.elapsed().as_secs_f64() * 1e3;
    let full_token = argmax(&full_logits);

    // Hit passes: clone the stored prefix and prefill one token.
    let mut hit = Vec::with_capacity(reps);
    let mut hit_token = 0u32;
    for _ in 0..reps {
        let t = Instant::now();
        let logits = graph.prefill(&prompt).expect("prefix prefill");
        hit.push(t.elapsed().as_secs_f64() * 1e3);
        hit_token = argmax(&logits);
    }
    let hit_ms = median(hit);
    let speedup = full_ms / hit_ms.max(1e-9);

    println!(
        "INFO prefix_e2e=graph enabled={} tokens={tokens}",
        std::env::var("TACHYON_PREFIX").map_or(true, |v| v != "0")
    );
    println!("METRIC prefix_e2e_full_ms={full_ms:.3}");
    println!("METRIC prefix_e2e_hit_ms={hit_ms:.3}");
    println!("METRIC prefix_e2e_speedup={speedup:.3}");
    println!("METRIC prefix_e2e_match={}", full_token == hit_token);
    println!("METRIC prefix_e2e_tokens={tokens}");
    println!("METRIC prefix_e2e_full_token={full_token}");
    println!("METRIC prefix_e2e_hit_token={hit_token}");

    if std::env::var("TACHYON_PREFIX_E2E_SHARED").is_ok_and(|v| v != "0") {
        // Prompt A is stored above; prompt B shares its first len-1 tokens and
        // differs only in the last. The capped snapshot must hit B.
        let mut b = prompt.clone();
        let last = b.len() - 1;
        b[last] = b[last].wrapping_add(1);
        let t = Instant::now();
        let b_hit_logits = graph.prefill(&b).expect("shared prefix prefill");
        let shared_hit_ms = t.elapsed().as_secs_f64() * 1e3;
        let b_hit_token = argmax(&b_hit_logits);

        graph.set_prefix_enabled(false);
        let t = Instant::now();
        let b_full_logits = graph.prefill(&b).expect("shared full prefill");
        let shared_full_ms = t.elapsed().as_secs_f64() * 1e3;
        let b_full_token = argmax(&b_full_logits);

        println!("METRIC prefix_e2e_shared_hit_ms={shared_hit_ms:.3}");
        println!("METRIC prefix_e2e_shared_full_ms={shared_full_ms:.3}");
        println!(
            "METRIC prefix_e2e_shared_speedup={:.3}",
            shared_full_ms / shared_hit_ms.max(1e-9)
        );
        println!(
            "METRIC prefix_e2e_shared_match={}",
            b_hit_token == b_full_token
        );
        println!("METRIC prefix_e2e_shared_hit_token={b_hit_token}");
        println!("METRIC prefix_e2e_shared_full_token={b_full_token}");
    }
}
