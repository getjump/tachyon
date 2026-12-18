//! Evidence for issue #44: bf16 (`TACHYON_KV_BITS=16`) vs int8 (`=8`)
//! attention KV on one loaded Qwen4 checkpoint.
//!
//! `TACHYON_KVBENCH_MODE`:
//! - `speed` (default): interleaved bf16/int8 decode and first-token time on
//!   one prompt, plus the live cache size.
//! - `kld`: prefill one random-token prompt in chunks on both caches in
//!   lockstep (dequantized views, not decode kernels), comparing logits at
//!   every chunk boundary; reports cumulative and near-context window KLD.
//! - `capacity`: fills both caches to a token length without loading the
//!   weights and reports attention-KV bytes and the 2 GiB token capacity.
//! - `kernel`: attention-only A/B of dense decode (single-pass and two-pass
//!   lengths) and QSA sparse gather over 10 full-attention layers, no model
//!   weights loaded. This measures attention kernels only, not full decode.
//!
//! Env: `TACHYON_QWEN4_DIR`, `TACHYON_PROMPT_IDS` (speed), `TACHYON_TOKENS`
//! (speed decode steps, 128), `TACHYON_REPS` (5), `TACHYON_KVBENCH_PROMPT`
//! (8192), `TACHYON_KVBENCH_CONTEXTS` (16384,32768,65536),
//! `TACHYON_KVBENCH_CHUNK` (1024), `TACHYON_KVBENCH_WINDOW` (4096),
//! `TACHYON_KVBENCH_CAPACITY` (65536), `TACHYON_KVBENCH_LEN` (8192).

use std::path::PathBuf;
use std::time::Instant;

use tachyon_core::DType;
use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;
use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::{Cache, Model, Qwen4Config};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_usize_list(name: &str, default: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(v) => v.split(',').filter_map(|s| s.trim().parse().ok()).collect(),
        Err(_) => default.to_vec(),
    }
}

fn checkpoint() -> PathBuf {
    std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(tachyon_model::default_checkpoint_dir)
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

fn prompt_ids() -> Vec<u32> {
    if let Some(path) = std::env::var_os("TACHYON_PROMPT_IDS") {
        let text = std::fs::read_to_string(&path).expect("read TACHYON_PROMPT_IDS");
        return serde_json::from_str(&text).expect("TACHYON_PROMPT_IDS json");
    }
    ids(42, env_usize("TACHYON_KVBENCH_PROMPT", 8192))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n.is_multiple_of(2) {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    } else {
        v[n / 2]
    }
}

fn spread(v: &[f64]) -> (f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    (s[0], s[s.len() - 1])
}

fn fnv_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

struct SpeedRun {
    tokens: Vec<u32>,
    ttft_ms: f64,
    decode_tps: f64,
    cached_len: usize,
    cache_bytes: usize,
}

fn generate(graph: &mut ModelGraph, prompt: &[u32], n: usize) -> SpeedRun {
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(n);
    out.push(graph.prefill_token(prompt).expect("prefill"));
    let ttft = t0.elapsed();
    let t_decode = Instant::now();
    for i in 1..n {
        let token = *out.last().unwrap();
        let next = if i + 1 == n {
            graph.decode_token_last(token)
        } else {
            graph.decode_token(token)
        };
        out.push(next.expect("decode"));
    }
    let decode = t_decode.elapsed();
    let (cached_len, cache_bytes) = graph.cache_bytes();
    let decode_tps = if decode.as_secs_f64() > 0.0 {
        (n.saturating_sub(1)) as f64 / decode.as_secs_f64()
    } else {
        0.0
    };
    SpeedRun {
        tokens: out,
        ttft_ms: ttft.as_secs_f64() * 1e3,
        decode_tps,
        cached_len,
        cache_bytes,
    }
}

fn run_speed(dir: &PathBuf, guard: &tachyon_bench::guard::Guard) {
    let prompt = prompt_ids();
    let tokens = env_usize("TACHYON_TOKENS", 128).max(2);
    let reps = env_usize("TACHYON_REPS", 5).max(1);
    let load = Instant::now();
    let mut graph = ModelGraph::load(dir).expect("load Qwen4 checkpoint");
    eprintln!("load_ms={:.1}", load.elapsed().as_secs_f64() * 1e3);
    graph.set_prefix_enabled(false);
    // Warmup: one short run per arm (kernels and expert cache).
    for bits in [16u8, 8] {
        graph.model_mut().set_kv_bits(bits);
        let _ = generate(&mut graph, &prompt, 8);
    }
    let mut bf16 = Vec::new();
    let mut int8 = Vec::new();
    let mut agreement = Vec::new();
    for rep in 0..reps {
        let order: [u8; 2] = if rep % 2 == 0 { [16, 8] } else { [8, 16] };
        let mut last = [None, None];
        for bits in order {
            graph.model_mut().set_kv_bits(bits);
            let run = generate(&mut graph, &prompt, tokens);
            println!(
                "METRIC rep{rep} arm={} decode_tok_s={:.3} ttft_ms={:.3} cached={} cache_bytes={} hash={}",
                if bits == 8 { "int8" } else { "bf16" },
                run.decode_tps,
                run.ttft_ms,
                run.cached_len,
                run.cache_bytes,
                fnv_tokens(&run.tokens)
            );
            let slot = if bits == 8 { 1 } else { 0 };
            last[slot] = Some(run);
        }
        let a = last[0].take().unwrap();
        let b = last[1].take().unwrap();
        let same = a
            .tokens
            .iter()
            .zip(&b.tokens)
            .filter(|(x, y)| x == y)
            .count();
        agreement.push(same as f64 / a.tokens.len() as f64);
        bf16.push(a);
        int8.push(b);
    }
    let bf_tps: Vec<f64> = bf16.iter().map(|r| r.decode_tps).collect();
    let i8_tps: Vec<f64> = int8.iter().map(|r| r.decode_tps).collect();
    let bf_ttft: Vec<f64> = bf16.iter().map(|r| r.ttft_ms).collect();
    let i8_ttft: Vec<f64> = int8.iter().map(|r| r.ttft_ms).collect();
    let (bf_tps_med, i8_tps_med) = (median(bf_tps.clone()), median(i8_tps.clone()));
    let loss = (bf_tps_med - i8_tps_med) / bf_tps_med;
    let (bf_tps_min, bf_tps_max) = spread(&bf_tps);
    let (i8_tps_min, i8_tps_max) = spread(&i8_tps);
    let (bf_ttft_med, i8_ttft_med) = (median(bf_ttft.clone()), median(i8_ttft.clone()));
    let (bf_ttft_min, bf_ttft_max) = spread(&bf_ttft);
    let (i8_ttft_min, i8_ttft_max) = spread(&i8_ttft);
    let bf_hash = fnv_tokens(&bf16[0].tokens);
    let i8_hash = fnv_tokens(&int8[0].tokens);
    let bf_stable = bf16.iter().all(|r| fnv_tokens(&r.tokens) == bf_hash);
    let i8_stable = int8.iter().all(|r| fnv_tokens(&r.tokens) == i8_hash);
    let agree_med = median(agreement.clone());
    println!("METRIC prompt_tokens={}", prompt.len());
    println!("METRIC reps={reps}");
    println!("METRIC bf16_decode_tok_s_median={bf_tps_med:.3}");
    println!("METRIC bf16_decode_tok_s_spread={bf_tps_min:.3}..{bf_tps_max:.3}");
    println!("METRIC int8_decode_tok_s_median={i8_tps_med:.3}");
    println!("METRIC int8_decode_tok_s_spread={i8_tps_min:.3}..{i8_tps_max:.3}");
    println!("METRIC decode_speed_loss={loss:.5}");
    println!("METRIC bf16_ttft_ms_median={bf_ttft_med:.3}");
    println!("METRIC bf16_ttft_ms_spread={bf_ttft_min:.3}..{bf_ttft_max:.3}");
    println!("METRIC int8_ttft_ms_median={i8_ttft_med:.3}");
    println!("METRIC int8_ttft_ms_spread={i8_ttft_min:.3}..{i8_ttft_max:.3}");
    println!("METRIC greedy_agreement={agree_med:.5}");
    println!("METRIC bf16_token_hash={bf_hash}");
    println!("METRIC int8_token_hash={i8_hash}");
    println!("METRIC bf16_deterministic={}", u8::from(bf_stable));
    println!("METRIC int8_deterministic={}", u8::from(i8_stable));
    println!(
        "METRIC bf16_cache_bytes={} int8_cache_bytes={}",
        bf16[0].cache_bytes, int8[0].cache_bytes
    );
    guard.note(
        "speed",
        serde_json::json!({
            "prompt_tokens": prompt.len(),
            "decode_tokens": tokens,
            "reps": reps,
            "bf16_decode_tok_s_median": bf_tps_med,
            "bf16_decode_tok_s_spread": [bf_tps_min, bf_tps_max],
            "int8_decode_tok_s_median": i8_tps_med,
            "int8_decode_tok_s_spread": [i8_tps_min, i8_tps_max],
            "decode_speed_loss": loss,
            "bf16_ttft_ms_median": bf_ttft_med,
            "bf16_ttft_ms_spread": [bf_ttft_min, bf_ttft_max],
            "int8_ttft_ms_median": i8_ttft_med,
            "int8_ttft_ms_spread": [i8_ttft_min, i8_ttft_max],
            "greedy_agreement": agree_med,
            "bf16_token_hash": bf_hash,
            "int8_token_hash": i8_hash,
            "bf16_deterministic": bf_stable,
            "int8_deterministic": i8_stable,
            "bf16_cache_bytes": bf16[0].cache_bytes,
            "int8_cache_bytes": int8[0].cache_bytes,
        }),
    );
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| ((x as f64) - max).exp()).sum();
    let lse = max + sum.ln();
    logits.iter().map(|&x| x as f64 - lse).collect()
}

/// Returns `(KL(p||q) nats, greedy agreement)` for one position.
fn kl_one(p_logits: &[f32], q_logits: &[f32]) -> (f64, bool) {
    let lp = log_softmax(p_logits);
    let lq = log_softmax(q_logits);
    let kl: f64 = lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum();
    let pa = p_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    let qa = q_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    (kl.max(0.0), pa == qa)
}

fn logits_f32(a: &MlxArray) -> Vec<f32> {
    a.astype(DType::F32)
        .expect("astype f32")
        .to_vec_f32()
        .expect("to_vec_f32")
}

fn run_kld(dir: &PathBuf, guard: &tachyon_bench::guard::Guard) {
    let contexts = env_usize_list("TACHYON_KVBENCH_CONTEXTS", &[16384, 32768, 65536]);
    let max_ctx = contexts.iter().copied().max().unwrap_or(16384);
    let chunk = env_usize("TACHYON_KVBENCH_CHUNK", 1024).max(2);
    let prompt = ids(44, max_ctx);
    let load = Instant::now();
    let model = Model::load_dir(dir).expect("load Qwen4 checkpoint");
    eprintln!("load_ms={:.1}", load.elapsed().as_secs_f64() * 1e3);
    let mut bf = Cache::new_span_bits(&model.cfg, model.span(), false);
    let mut i8 = Cache::new_span_bits(&model.cfg, model.span(), true);
    bf.reserve(prompt.len() + 128);
    i8.reserve(prompt.len() + 128);
    let mut samples: Vec<(usize, f64, bool)> = Vec::new();
    let t0 = Instant::now();
    for (c, part) in prompt.chunks(chunk).enumerate() {
        let pos = (c + 1) * part.len();
        let bf_logits = model
            .forward_cached_last(&mut bf, part)
            .expect("bf16 prefill");
        let i8_logits = model
            .forward_cached_last(&mut i8, part)
            .expect("int8 prefill");
        let (kl, agree) = kl_one(&logits_f32(&bf_logits), &logits_f32(&i8_logits));
        samples.push((pos, kl, agree));
        println!(
            "METRIC sample pos={pos} kld_nats={kl:.6} greedy_agree={}",
            u8::from(agree)
        );
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let bf_kv = bf.attention_kv_bytes();
    let i8_kv = i8.attention_kv_bytes();
    println!(
        "METRIC kld_wall_s={elapsed:.1} bf16_attn_kv_bytes={bf_kv} int8_attn_kv_bytes={i8_kv} attn_capacity_ratio={:.4}",
        bf_kv as f64 / i8_kv as f64
    );
    let window = env_usize("TACHYON_KVBENCH_WINDOW", 4096).max(1);
    let stats = |sel: Vec<&(usize, f64, bool)>| -> Option<(usize, f64, f64, f64, f64, f64)> {
        let kls: Vec<f64> = sel.iter().map(|(_, k, _)| *k).collect();
        if kls.is_empty() {
            return None;
        }
        let agrees = sel.iter().filter(|(_, _, a)| *a).count();
        let mean = kls.iter().sum::<f64>() / kls.len() as f64;
        let med = median(kls.clone());
        let max = kls.iter().copied().fold(0.0f64, f64::max);
        let agree = agrees as f64 / sel.len() as f64;
        Some((
            kls.len(),
            mean,
            med,
            max,
            mean / std::f64::consts::LN_2,
            agree,
        ))
    };
    let as_json = |s: Option<(usize, f64, f64, f64, f64, f64)>| -> Option<serde_json::Value> {
        s.map(|(n, mean, med, max, bits, agree)| {
            serde_json::json!({
                "samples": n,
                "kld_nats_mean": mean,
                "kld_nats_median": med,
                "kld_nats_max": max,
                "kld_bits_mean": bits,
                "greedy_agreement": agree,
            })
        })
    };
    let mut per_ctx = serde_json::Map::new();
    for &ctx in &contexts {
        let cumulative = stats(samples.iter().filter(|(p, _, _)| *p <= ctx).collect());
        let near = stats(
            samples
                .iter()
                .filter(|(p, _, _)| *p <= ctx && *p > ctx.saturating_sub(window))
                .collect(),
        );
        let at = samples.iter().find(|(p, _, _)| *p == ctx);
        if let Some((n, mean, med, max, bits, agree)) = cumulative {
            println!(
                "METRIC context={ctx} label=cumulative samples={n} kld_nats_mean={mean:.6} kld_nats_median={med:.6} kld_nats_max={max:.6} kld_bits_mean={bits:.6} greedy_agreement={agree:.5}"
            );
        }
        if let Some((n, mean, med, max, bits, agree)) = near {
            println!(
                "METRIC context={ctx} label=window window_tokens={window} samples={n} kld_nats_mean={mean:.6} kld_nats_median={med:.6} kld_nats_max={max:.6} kld_bits_mean={bits:.6} greedy_agreement={agree:.5}"
            );
        }
        if let Some((_, k, agree)) = at {
            println!(
                "METRIC context={ctx} label=sample_at_context kld_nats={k:.6} greedy_agree={}",
                u8::from(*agree)
            );
        }
        per_ctx.insert(
            ctx.to_string(),
            serde_json::json!({
                "cumulative": as_json(cumulative),
                "window_tokens": window,
                "window": as_json(near),
                "sample_at_context": at.map(|(_, k, agree)| serde_json::json!({"kld_nats": k, "greedy_agree": agree})),
            }),
        );
    }
    guard.note(
        "kld",
        serde_json::json!({
            "prompt_tokens": prompt.len(),
            "chunk": chunk,
            "window_tokens": window,
            "wall_s": elapsed,
            "limits": "prefill logits over dequantized views; random synthetic ids; not decode kernels",
            "contexts": per_ctx,
            "bf16_attn_kv_bytes": bf_kv,
            "int8_attn_kv_bytes": i8_kv,
            "attn_capacity_ratio": bf_kv as f64 / i8_kv as f64,
        }),
    );
}

fn run_capacity(dir: &PathBuf, guard: &tachyon_bench::guard::Guard) {
    let len = env_usize("TACHYON_KVBENCH_CAPACITY", 65536);
    let chunk = 4096usize;
    let cfg = Qwen4Config::from_dir(dir).expect("config");
    let mut sizes = Vec::new();
    for bits in [16u8, 8] {
        let mut cache = Cache::new_span_bits(&cfg, 0..cfg.n_layers, bits == 8);
        let (h, d) = (cfg.n_kv_heads, cfg.head_dim);
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(chunk);
            let k = MlxArray::full(&[1, h, n, d], 0.5, DType::BF16).unwrap();
            let v = MlxArray::full(&[1, h, n, d], -0.5, DType::BF16).unwrap();
            for layer in cache.layers.iter_mut() {
                if let Some(kv) = &mut layer.kv {
                    kv.append_paged(&k, &v).unwrap();
                }
            }
            done += n;
        }
        let kv_bytes = cache.attention_kv_bytes();
        let total_bytes = cache.bytes();
        println!(
            "METRIC arm={} tokens={len} attn_kv_bytes={kv_bytes} cache_bytes={total_bytes}",
            if bits == 8 { "int8" } else { "bf16" }
        );
        sizes.push((kv_bytes, total_bytes));
    }
    let ratio = sizes[0].0 as f64 / sizes[1].0 as f64;
    let total_ratio = sizes[0].1 as f64 / sizes[1].1 as f64;
    let bf_per_tok = sizes[0].0 as f64 / len as f64;
    let i8_per_tok = sizes[1].0 as f64 / len as f64;
    let budget = 2.0 * 1024.0 * 1024.0 * 1024.0;
    println!("METRIC tokens={len}");
    println!("METRIC attn_capacity_ratio={ratio:.4}");
    println!("METRIC total_cache_capacity_ratio={total_ratio:.4}");
    println!("METRIC bf16_attn_bytes_per_token={bf_per_tok:.2}");
    println!("METRIC int8_attn_bytes_per_token={i8_per_tok:.2}");
    println!(
        "METRIC bf16_tokens_at_2gib={} int8_tokens_at_2gib={}",
        (budget / bf_per_tok) as u64,
        (budget / i8_per_tok) as u64
    );
    guard.note(
        "capacity",
        serde_json::json!({
            "tokens": len,
            "attn_capacity_ratio": ratio,
            "total_cache_capacity_ratio": total_ratio,
            "bf16_attn_bytes_per_token": bf_per_tok,
            "int8_attn_bytes_per_token": i8_per_tok,
            "bf16_tokens_at_2gib": (budget / bf_per_tok) as u64,
            "int8_tokens_at_2gib": (budget / i8_per_tok) as u64,
            "bf16_attn_kv_bytes": sizes[0].0,
            "int8_attn_kv_bytes": sizes[1].0,
            "bf16_cache_bytes": sizes[0].1,
            "int8_cache_bytes": sizes[1].1,
        }),
    );
}

fn rand_bf16(seed: u64, shape: &[usize]) -> MlxArray {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        vals.push(((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5);
    }
    MlxArray::from_f32(shape, &vals)
        .unwrap()
        .astype(DType::BF16)
        .unwrap()
}

/// Attention-only A/B for the shipped decode shape, no model weights loaded:
/// dense decode at a single-pass length and at the two-pass length, plus QSA
/// sparse gather at the two-pass length. Each case has 10 full-attention
/// layers and alternating bf16/int8 runs.
fn run_kernel(dir: &PathBuf, guard: &tachyon_bench::guard::Guard) {
    use tachyon_model::qwen4::cache::KvCache;
    use tachyon_model::qwen4::qsa::Selection;
    let cfg = Qwen4Config::from_dir(dir).expect("config");
    let full_layers = cfg
        .layer_types
        .iter()
        .filter(|t| matches!(t, tachyon_core::config::LayerType::FullAttention))
        .count()
        .max(1);
    let long = env_usize("TACHYON_KVBENCH_LEN", 8192).max(256);
    let single = 512.min(long);
    let reps = env_usize("TACHYON_REPS", 5).max(1);
    let (hq, hkv, d) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let scale = (d as f32).powf(-0.5);
    let mut cases = Vec::new();
    if single < long {
        cases.push((false, single));
    }
    cases.push((false, long));
    cases.push((true, long));
    let mut reported = Vec::new();
    for (case_idx, &(sparse, len)) in cases.iter().enumerate() {
        let name = if sparse { "sparse" } else { "dense" };
        let q = rand_bf16(900 + case_idx as u64, &[1, hq, 1, d]);
        let picks = if sparse {
            cfg.indexer_budget.min(len)
        } else {
            0
        };
        let sel = if sparse {
            let mut order: Vec<usize> = (0..len).collect();
            let mut x = 0x1234_5678u64 ^ case_idx as u64;
            for i in (1..len).rev() {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = ((x >> 33) as usize) % (i + 1);
                order.swap(i, j);
            }
            let mut picked: Vec<usize> = order[..picks].to_vec();
            picked.sort_unstable();
            let mut tok = Vec::with_capacity(picks * 4);
            for i in picked {
                tok.extend_from_slice(&(i as i32).to_le_bytes());
            }
            Some(Selection {
                tok: MlxArray::from_bytes(&[1, 1, picks], DType::I32, &tok).unwrap(),
                valid: MlxArray::full_bool(&[1, 1, picks], true).unwrap(),
            })
        } else {
            None
        };
        let k = rand_bf16(1000 + case_idx as u64, &[1, hkv, len, d]);
        let v = rand_bf16(2000 + case_idx as u64, &[1, hkv, len, d]);
        let mut arms: Vec<(u8, Vec<KvCache>)> = Vec::new();
        for bits in [16u8, 8] {
            let mut caches = Vec::with_capacity(full_layers);
            for _ in 0..full_layers {
                let mut kv = KvCache::new(bits == 8);
                kv.append_paged(&k, &v).unwrap();
                caches.push(kv);
            }
            arms.push((bits, caches));
        }
        let step = |caches: &mut [KvCache]| -> f64 {
            let t = Instant::now();
            let mut outs = Vec::with_capacity(caches.len());
            for kv in caches.iter_mut() {
                let out = match &sel {
                    Some(sel) => kv.sparse_decode_attention(&q, sel, scale).unwrap(),
                    None => kv.dense_decode_attention(&q, scale).unwrap(),
                };
                outs.push(out);
            }
            tachyon_mlx::eval(&outs).unwrap();
            t.elapsed().as_secs_f64() * 1e3
        };
        for (_, caches) in arms.iter_mut() {
            for _ in 0..3 {
                let _ = step(caches);
            }
        }
        let mut ms = [Vec::new(), Vec::new()];
        for rep in 0..reps {
            let order: [usize; 2] = if rep % 2 == 0 { [0, 1] } else { [1, 0] };
            for i in order {
                let t = step(&mut arms[i].1);
                println!(
                    "METRIC case={name} len={len} rep{rep} arm={} step_ms={t:.4}",
                    if arms[i].0 == 8 { "int8" } else { "bf16" }
                );
                ms[i].push(t);
            }
        }
        let bf = median(ms[0].clone());
        let i8 = median(ms[1].clone());
        let (bf_min, bf_max) = spread(&ms[0]);
        let (i8_min, i8_max) = spread(&ms[1]);
        println!(
            "METRIC case={name} len={len} full_attention_layers={full_layers} picks={picks} reps={reps}"
        );
        println!(
            "METRIC case={name} bf16_step_ms_median={bf:.4} bf16_spread={bf_min:.4}..{bf_max:.4}"
        );
        println!(
            "METRIC case={name} int8_step_ms_median={i8:.4} int8_spread={i8_min:.4}..{i8_max:.4}"
        );
        println!("METRIC case={name} int8_vs_bf16_step_ratio={:.5}", i8 / bf);
        reported.push(serde_json::json!({
            "case": name,
            "context_tokens": len,
            "picks": picks,
            "full_attention_layers": full_layers,
            "reps": reps,
            "bf16_step_ms_median": bf,
            "bf16_spread": [bf_min, bf_max],
            "int8_step_ms_median": i8,
            "int8_spread": [i8_min, i8_max],
            "int8_vs_bf16_step_ratio": i8 / bf,
        }));
    }
    guard.note("kernel", serde_json::json!({ "cases": reported }));
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let dir = checkpoint();
    if !dir.join("model.safetensors.index.json").is_file() && !dir.join("config.json").is_file() {
        eprintln!("qwen4_kv_bits: checkpoint absent at {}", dir.display());
        std::process::exit(2);
    }
    let mode = std::env::var("TACHYON_KVBENCH_MODE").unwrap_or_else(|_| "speed".into());
    // Capacity mode does not touch weights and needs no model guard; the
    // model modes take the benchmark guard.
    let guard = match mode.as_str() {
        "capacity" => tachyon_bench::guard::Guard::start_with_plan(2048),
        "kernel" => tachyon_bench::guard::Guard::start_with_plan(0),
        _ => tachyon_bench::guard::start(),
    };
    match mode.as_str() {
        "capacity" => run_capacity(&dir, &guard),
        "speed" => run_speed(&dir, &guard),
        "kld" => run_kld(&dir, &guard),
        "kernel" => run_kernel(&dir, &guard),
        other => {
            eprintln!("unknown TACHYON_KVBENCH_MODE={other}");
            std::process::exit(2);
        }
    }
}
