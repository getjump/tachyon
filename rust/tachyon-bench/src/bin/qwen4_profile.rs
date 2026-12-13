//! Decode-step profile of the Qwen4 graph; see `tachyon_model::qwen4::profile`.

use std::path::{Path, PathBuf};

use tachyon_model::qwen4::{Model, profile};

fn checkpoint() -> PathBuf {
    tachyon_model::default_checkpoint_dir()
}

fn prompt_ids() -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("golden/prompt_ids.json");
    let text = std::fs::read_to_string(&path).expect("golden prompt ids");
    serde_json::from_str(&text).expect("prompt ids")
}

fn print(row: &profile::Row) {
    println!(
        "{:<40} build {:>7.3}  encode {:>7.3}  wait {:>7.3}  total {:>7.3} ms",
        row.name, row.build_ms, row.encode_ms, row.wait_ms, row.total_ms
    );
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let dir = checkpoint();
    let cache_mb = std::env::var("TACHYON_CACHE_LIMIT_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024);
    tachyon_mlx::memory_set_cache_limit(cache_mb << 20);
    if let Some(prev) = tachyon_mlx::wired_limit_from_env() {
        eprintln!("wired limit set (previous {prev})");
    }
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let prompt = prompt_ids();
    if let Ok(list) = std::env::var("TACHYON_PROFILE_OFFSETS") {
        let offsets: Vec<usize> = list
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let env = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let chunk = env("TACHYON_PREFILL_CHUNK", 192);
        let build = env("TACHYON_PROFILE_BUILD", 1024);
        let reps = env("TACHYON_REPS", 3);
        let need = offsets.iter().max().copied().unwrap_or(0) + chunk.max(reps + 4);
        let mut state = 0x5eed_0001u64;
        let ids: Vec<u32> = (0..need)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) % 150_000) as u32 + 1000
            })
            .collect();
        for row in profile::offset_stages(&model, &ids, &offsets, chunk, build, reps)
            .expect("offset stages")
        {
            println!("{:<44} {:>9.3} ms", row.name, row.total_ms);
        }
        return;
    }
    let steps: usize = std::env::var("TACHYON_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let (row, tokens) = profile::full_step(&model, &prompt, steps).expect("full step");
    print(&row);
    println!("tokens[..8]={:?}", &tokens[..8.min(tokens.len())]);
    if std::env::var_os("TACHYON_PROFILE_LOOKAHEAD").is_some() {
        for round in 0..3 {
            for (name, lookahead, device) in [
                ("host tokens, read every step", false, false),
                ("host tokens, one step ahead", true, false),
                ("device tokens, one step ahead", true, true),
            ] {
                let step = profile::forced_step_ms(&model, &prompt, &tokens, lookahead, device)
                    .expect("forced step");
                println!("round {round} {name}: {step:.3} ms per step");
            }
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_MOE_PREFILL").is_some() {
        for s in [33, 1024] {
            for row in profile::moe_prefill_parts(&model, s, 3).expect("moe parts") {
                print(&row);
            }
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_GDN_PREFILL").is_some() {
        let ms = [1, 2, 4, 6, 8, 16, 32, 33, 48, 64, 128];
        for row in profile::qmm_rows(&model, &ms, 5).expect("qmm rows") {
            print(&row);
        }
        for s in [33, 1024] {
            for row in profile::gdn_prefill_parts(&model, s, 3).expect("gdn parts") {
                print(&row);
            }
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_PARTS").is_some() {
        let mut ids = prompt.clone();
        ids.extend_from_slice(&tokens);
        for s in [33usize, 1024] {
            for row in profile::prefill_parts(&model, &ids, s, 3).expect("prefill parts") {
                print(&row);
            }
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_PREFILL").is_some() {
        let mut ids = prompt.clone();
        ids.extend_from_slice(&tokens);
        let lengths = [34, 128, 512, 1024, 2040];
        for row in profile::prefill_lengths(&model, &ids, &lengths, 3).expect("prefill lengths") {
            print(&row);
            println!(
                "  -> {:.1} tok/s",
                row.name.split(' ').nth(1).unwrap().parse::<f64>().unwrap() / row.total_ms * 1e3
            );
        }
        let long: Vec<u32> = ids.iter().copied().cycle().take(1024).collect();
        for chunk in [&prompt[..prompt.len() - 1], &long[..]] {
            for row in profile::prefill_ablation(&model, chunk, 3).expect("prefill ablation") {
                print(&row);
            }
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_CHUNK").is_some() {
        let sizes = [1, 2, 4, 8, 16, 32];
        for row in profile::chunk_cost(&model, &prompt, &tokens, &sizes).expect("chunk cost") {
            print(&row);
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_ABLATE").is_some() {
        for row in profile::ablation(&model, &prompt, 15).expect("ablation") {
            print(&row);
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_FUSED").is_some() {
        for row in profile::fused_components(&model, 15).expect("fused components") {
            print(&row);
        }
        return;
    }
    if std::env::var_os("TACHYON_PROFILE_FULL_ONLY").is_none() {
        for row in profile::components(&model, 15).expect("components") {
            print(&row);
        }
    }
}
