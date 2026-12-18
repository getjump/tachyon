//! Paged KV cache evidence for issue #43: memory of 8 sessions on one
//! 20k-token system prompt, and turn-two first-token time through the prefix
//! snapshot path.
//!
//! `TACHYON_PAGED_MODE=memory` (default) prefills the system prompt once,
//! clones it for each session, appends a distinct tail and reports the MLX
//! active-memory growth and a hash of every session's logits.
//! `TACHYON_PAGED_MODE=turn2` prefills turn one, decodes three tokens, then
//! times turn two (turn one plus new tokens) and reports the reused prefix
//! length and a token hash.
//!
//! Env: `TACHYON_QWEN4_DIR`, `TACHYON_PAGED_SYSTEM` (20000),
//! `TACHYON_PAGED_SESSIONS` (8), `TACHYON_PAGED_TAIL` (64),
//! `TACHYON_PAGED_TURN2` (376), `TACHYON_PAGED_CHUNK` (256).

use std::path::PathBuf;
use std::time::Instant;

use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::qwen4::{Cache, Model};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn ids(seed: u64, len: usize) -> Vec<u32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 248_000) as u32
        })
        .collect()
}

fn fnv(h: &mut u64, token: u32) {
    *h = (*h ^ u64::from(token)).wrapping_mul(0x0100_0000_01b3);
}

fn prefill(
    model: &Model,
    cache: &mut Cache,
    tokens: &[u32],
    chunk: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let head = tokens.len() - 1;
    let mut at = 0;
    while at < head {
        let end = (at + chunk).min(head);
        let logits = model.forward_cached_last(cache, &tokens[at..end])?;
        tachyon_mlx::eval(&[logits])?;
        at = end;
    }
    let logits = model.forward_cached_last(cache, &tokens[head..])?;
    tachyon_mlx::eval(&[logits])?;
    Ok(())
}

fn memory(dir: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let system_len = env_usize("TACHYON_PAGED_SYSTEM", 20_000);
    let sessions = env_usize("TACHYON_PAGED_SESSIONS", 8);
    let tail = env_usize("TACHYON_PAGED_TAIL", 64);
    let chunk = env_usize("TACHYON_PAGED_CHUNK", 256);
    let model = Model::load_dir(dir)?;
    // Allocate the model's one-time working buffers before the baseline
    // active-memory reading, so the delta is the KV state alone.
    {
        let mut warm = model.new_cache();
        let logits = model.forward_cached_last(&mut warm, &ids(0xfeed, 8))?;
        tachyon_mlx::eval(&[logits])?;
    }
    let system = ids(0x5eed_0001, system_len);
    tachyon_mlx::memory_clear_cache();
    let start = tachyon_mlx::memory().active;
    let mut base = model.new_cache();
    base.reserve(system_len + tail);
    prefill(&model, &mut base, &system, chunk)?;
    tachyon_mlx::memory_clear_cache();
    let after_base = tachyon_mlx::memory().active;
    let mut held = Vec::with_capacity(sessions);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in 0..sessions {
        let mut cache = base.try_clone()?;
        let tail_ids = ids(0xa1 + s as u64, tail);
        let logits = model.forward_cached_last(&mut cache, &tail_ids)?;
        for value in logits.to_vec_f32()? {
            fnv(&mut h, value.to_bits());
        }
        fnv(&mut h, cache.len as u32);
        held.push(cache);
    }
    drop(base);
    tachyon_mlx::memory_clear_cache();
    let end = tachyon_mlx::memory().active;
    let total_len: usize = held.iter().map(|c| c.len).sum();
    let active_mb = |bytes: usize| bytes as f64 / 1e6;
    println!("METRIC paged_memory_mode=memory");
    println!("METRIC paged_memory_system={system_len}");
    println!("METRIC paged_memory_sessions={sessions}");
    println!("METRIC paged_memory_tail={tail}");
    println!("METRIC paged_memory_len={total_len}");
    println!(
        "METRIC paged_memory_base_mb={:.1}",
        active_mb(after_base - start)
    );
    println!("METRIC paged_memory_total_mb={:.1}", active_mb(end - start));
    println!("METRIC paged_memory_hash={h}");
    Ok(())
}

fn turn2(dir: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let system_len = env_usize("TACHYON_PAGED_SYSTEM", 20_000);
    let tail = env_usize("TACHYON_PAGED_TAIL", 64);
    let extra = env_usize("TACHYON_PAGED_TURN2", 376);
    let mut graph = ModelGraph::load(dir)?;
    let mut turn1 = ids(0x5eed_0001, system_len);
    turn1.extend_from_slice(&ids(0xa1, tail));
    let mut turn2_ids = turn1.clone();
    turn2_ids.extend_from_slice(&ids(0xa2, extra));
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let t = Instant::now();
    let mut token = graph.prefill_token(&turn1)?;
    let turn1_ms = t.elapsed().as_secs_f64() * 1e3;
    fnv(&mut h, token);
    for step in 0..3 {
        token = if step == 2 {
            graph.decode_token_last(token)?
        } else {
            graph.decode_token(token)?
        };
        fnv(&mut h, token);
    }
    let t = Instant::now();
    let mut token = graph.prefill_token(&turn2_ids)?;
    let turn2_ms = t.elapsed().as_secs_f64() * 1e3;
    let hit = graph.prefix_hit();
    fnv(&mut h, token);
    token = graph.decode_token(token)?;
    fnv(&mut h, token);
    println!("METRIC paged_memory_mode=turn2");
    println!("METRIC paged_turn2_system={system_len}");
    println!("METRIC paged_turn2_tail={tail}");
    println!("METRIC paged_turn2_extra={extra}");
    println!("METRIC paged_turn2_hit={hit}");
    println!("METRIC paged_turn2_turn1_ms={turn1_ms:.3}");
    println!("METRIC paged_turn2_ttft_ms={turn2_ms:.3}");
    println!("METRIC paged_turn2_hash={h}");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = tachyon_model::default_checkpoint_dir();
    if !dir.join("model.safetensors.index.json").is_file() {
        eprintln!("qwen4 paged: checkpoint absent at {}", dir.display());
        std::process::exit(2);
    }
    match std::env::var("TACHYON_PAGED_MODE").as_deref() {
        Ok("turn2") => turn2(&dir),
        _ => memory(&dir),
    }
}
