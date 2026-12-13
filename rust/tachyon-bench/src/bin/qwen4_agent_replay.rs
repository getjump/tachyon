//! Agent chat replay: the request sequence a real omp session sends, measured
//! in one process.
//!
//! The shape comes from a real omp session: a 21 298-token
//! main turn, then a 15 130-token compaction, a 475-token title, the same
//! 15 130-token compaction again, a 915-token title, and a 21 674-token second
//! turn that shares 21 298 of the first turn's tokens. With one prefix slot the
//! intervening requests evict the main-turn snapshot and the second turn
//! re-prefills everything (measured 249.5 s TTFT). The lengths here are scaled
//! down so a run fits in a minute; the shape is the same.
//!
//! `METRIC turn2_ttft_ms` is the primary: it is the second turn of the main
//! session, after the cache was offered to unrelated requests.

use std::path::PathBuf;
use std::time::Instant;

use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;

fn checkpoint() -> PathBuf {
    tachyon_model::default_checkpoint_dir()
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Deterministic ids below the 248 320 vocab: a filler "system prompt" plus a
/// per-request tail, so two requests share exactly the prefix they should.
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

struct Request {
    name: &'static str,
    tokens: Vec<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = checkpoint();
    if !dir.join("model.safetensors.index.json").is_file() {
        eprintln!("qwen4 agent replay: checkpoint absent at {}", dir.display());
        std::process::exit(2);
    }
    let share = env_usize("TACHYON_REPLAY_PREFIX", 8192);
    let tail = env_usize("TACHYON_REPLAY_TAIL", 512);
    let decode = env_usize("TACHYON_REPLAY_DECODE", 3);

    let system = ids(0x5eed_0001, share);
    let make = |seed: u64, extra: usize| -> Vec<u32> {
        let mut v = system.clone();
        v.extend_from_slice(&ids(seed, extra));
        v
    };
    let turn1 = make(0xa1, tail);
    let mut turn2_ids = turn1.clone();
    turn2_ids.extend_from_slice(&ids(0xa2, 376));
    // A second session on the same system prompt: its prefill must not evict
    // the first session's tail snapshots.
    let turnb1 = make(0xd1, tail);
    let mut turnb2_ids = turnb1.clone();
    turnb2_ids.extend_from_slice(&ids(0xd2, 376));

    let requests = vec![
        Request {
            name: "turn1",
            tokens: turn1,
        },
        Request {
            name: "compaction",
            tokens: make(0xb1, 512),
        },
        Request {
            name: "title",
            tokens: make(0xc1, 256),
        },
        Request {
            name: "turnb1",
            tokens: turnb1,
        },
        Request {
            name: "turnb2",
            tokens: turnb2_ids,
        },
        Request {
            name: "turn2",
            tokens: turn2_ids,
        },
    ];

    let load = Instant::now();
    let mut graph = ModelGraph::load(&dir)?;
    eprintln!("load_ms={:.1}", load.elapsed().as_secs_f64() * 1e3);

    let mut generated: Vec<Vec<u32>> = Vec::new();
    for request in &requests {
        let t = Instant::now();
        let mut token = graph.prefill_token(&request.tokens)?;
        let ttft = t.elapsed().as_secs_f64() * 1e3;
        let mut ids = vec![token];
        for step in 0..decode {
            token = if step + 1 == decode {
                graph.decode_token_last(token)?
            } else {
                graph.decode_token(token)?
            };
            ids.push(token);
        }
        generated.push(ids);
        println!("METRIC {}_ttft_ms={:.3}", request.name, ttft);
    }
    println!(
        "METRIC prefix_slots={}",
        env_usize("TACHYON_PREFIX_SLOTS", 4)
    );

    // Control: the same last turn with every snapshot disabled. The hit path
    // must emit the same tokens, or the cache is not a cache.
    let turn2 = &requests[requests.len() - 1].tokens;
    graph.set_prefix_enabled(false);
    let t = Instant::now();
    let mut token = graph.prefill_token(turn2)?;
    let cold_ttft = t.elapsed().as_secs_f64() * 1e3;
    let mut cold = vec![token];
    for step in 0..decode {
        token = if step + 1 == decode {
            graph.decode_token_last(token)?
        } else {
            graph.decode_token(token)?
        };
        cold.push(token);
    }
    let hit = &generated[generated.len() - 1];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for t in generated.iter().flatten().chain(cold.iter()) {
        h = (h ^ u64::from(*t)).wrapping_mul(0x0100_0000_01b3);
    }
    println!("METRIC replay_token_hash={h}");
    println!("METRIC turn2_cold_ttft_ms={:.3}", cold_ttft);
    println!("METRIC turn2_match={}", u8::from(hit == &cold));
    Ok(())
}
