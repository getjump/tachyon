//! Exact batched decode of B independent sessions against serial decode.
//!
//! For B built-in prompts: prefill each, decode N tokens serially with the
//! one-position step (reference tokens and a hash of every step's logits
//! bits), then decode the same sessions together with `Model::decode_batch`
//! and compare tokens and logits bit for bit. Then times both arms
//! interleaved (aggregate tok/s, serial vs batch, `TACHYON_BATCH_REPS` each).
//!
//! Env: `TACHYON_QWEN4_DIR`, `TACHYON_BATCH` (B, 2), `TACHYON_TOKENS` (128),
//! `TACHYON_BATCH_REPS` (3), `TACHYON_PREFILL_CHUNK` (256).

use std::path::PathBuf;
use std::time::Instant;

use tachyon_model::qwen4::{Cache, Model, argmax_rows};
use tachyon_model::tokenizer::Tokenizer;

const PROMPTS: &[&str] = &[
    "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, \
     then explain its edge cases.",
    "Explain how a B-tree differs from a binary search tree and why databases use B-trees. \
     Give a short worked example of an insertion that splits a node.",
    "Summarize the causes of the French Revolution in five bullet points, then write one \
     paragraph on its long-term consequences for Europe.",
    "Translate into English and explain the grammar: 'Если бы я знал заранее, я бы \
     пришёл раньше.'",
    "List the first twenty prime numbers, then write a Python generator that yields primes \
     forever using an incremental sieve.",
    "Describe the difference between TCP and UDP and when each is the right choice.",
    "Write a haiku sequence about autumn rain, then explain the kigo you used.",
    "How does a transformer attention head compute its output? Be concise.",
];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn prefill(model: &Model, prompt: &[u32], chunk: usize) -> (Cache, u32) {
    let mut cache = model.new_cache();
    let head = prompt.len() - 1;
    let mut at = 0;
    while at < head {
        let end = (at + chunk).min(head);
        model
            .forward_cached_last(&mut cache, &prompt[at..end])
            .expect("prefill");
        at = end;
    }
    let logits = model
        .forward_cached_last(&mut cache, &prompt[head..])
        .expect("last");
    (cache, argmax_rows(&logits).expect("argmax")[0])
}

/// FNV-1a over the bits of row `r` of `[1, S, vocab]` logits.
fn row_hash(logits: &tachyon_mlx::MlxArray, r: usize) -> u64 {
    let v = logits.shape()[2] as i32;
    let row = logits
        .slice(&[0, r as i32, 0], &[1, r as i32 + 1, v], &[1, 1, 1])
        .expect("row")
        .astype(tachyon_core::DType::F32)
        .expect("f32")
        .to_vec_f32()
        .expect("read");
    let mut h = 0xcbf29ce484222325u64;
    for x in row {
        h = (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let home = PathBuf::from(std::env::var_os("HOME").expect("HOME"));
    let dir = std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/qwen4-35b"));
    let b = env_usize("TACHYON_BATCH", 2).clamp(2, PROMPTS.len());
    let n = env_usize("TACHYON_TOKENS", 128);
    let reps = env_usize("TACHYON_BATCH_REPS", 3);
    let chunk = env_usize("TACHYON_PREFILL_CHUNK", 256);
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    let prompts: Vec<Vec<u32>> = PROMPTS[..b]
        .iter()
        .map(|p| tokenizer.encode_chat_prompt(p))
        .collect();
    let model = Model::load_dir(&dir).expect("load");
    println!(
        "loaded fused={} batch_supported={} B={b} N={n} prompt_tokens={:?}",
        model.verify_supported(),
        model.batch_supported(),
        prompts.iter().map(Vec::len).collect::<Vec<_>>()
    );

    // Reference: serial decode, tokens and logits hashes per step.
    let mut base: Vec<(Cache, u32)> = prompts.iter().map(|p| prefill(&model, p, chunk)).collect();
    let mut want_tokens: Vec<Vec<u32>> = Vec::new();
    let mut want_hash: Vec<Vec<u64>> = Vec::new();
    for (cache, first) in base.iter() {
        let mut c = cache.try_clone().expect("clone");
        let mut toks = vec![*first];
        let mut hashes = Vec::new();
        while toks.len() < n {
            let logits = model
                .forward_cached(&mut c, &[*toks.last().unwrap()])
                .expect("step");
            hashes.push(row_hash(&logits, 0));
            toks.push(argmax_rows(&logits).expect("argmax")[0]);
        }
        want_tokens.push(toks);
        want_hash.push(hashes);
    }

    // Exactness: batched decode of the same sessions.
    let mut caches: Vec<Cache> = base
        .iter()
        .map(|(c, _)| c.try_clone().expect("clone"))
        .collect();
    let mut toks: Vec<Vec<u32>> = base.iter().map(|(_, f)| vec![*f]).collect();
    let mut hash_bad = 0usize;
    let mut first_bad: Option<(usize, usize)> = None;
    for step in 0..n - 1 {
        let ids: Vec<u32> = toks.iter().map(|t| *t.last().unwrap()).collect();
        let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
        let logits = model.decode_batch(&mut refs, &ids).expect("decode_batch");
        let next = argmax_rows(&logits).expect("argmax");
        for s in 0..b {
            if row_hash(&logits, s) != want_hash[s][step] {
                hash_bad += 1;
                first_bad.get_or_insert((s, step));
            }
            toks[s].push(next[s]);
        }
    }
    let token_equal = (0..b).filter(|&s| toks[s] == want_tokens[s]).count();
    println!(
        "exact sessions={b} token_equal={token_equal}/{b} logits_hash_mismatch={hash_bad}/{} first_bad={first_bad:?}",
        b * (n - 1)
    );

    // Timing: serial vs batch, interleaved.
    let mut serial = Vec::new();
    let mut batch = Vec::new();
    for rep in 0..reps + 1 {
        let mut c: Vec<Cache> = base
            .iter()
            .map(|(c, _)| c.try_clone().expect("clone"))
            .collect();
        let mut t: Vec<u32> = base.iter().map(|(_, f)| *f).collect();
        let start = Instant::now();
        for _ in 0..n - 1 {
            for s in 0..b {
                let logits = model.forward_cached(&mut c[s], &[t[s]]).expect("step");
                t[s] = argmax_rows(&logits).expect("argmax")[0];
            }
        }
        let ser = (b * (n - 1)) as f64 / start.elapsed().as_secs_f64();
        let mut c: Vec<Cache> = base
            .iter()
            .map(|(c, _)| c.try_clone().expect("clone"))
            .collect();
        let mut t: Vec<u32> = base.iter().map(|(_, f)| *f).collect();
        let start = Instant::now();
        for _ in 0..n - 1 {
            let mut refs: Vec<&mut Cache> = c.iter_mut().collect();
            let logits = model.decode_batch(&mut refs, &t).expect("decode_batch");
            t = argmax_rows(&logits).expect("argmax");
        }
        let bat = (b * (n - 1)) as f64 / start.elapsed().as_secs_f64();
        println!("timing rep={rep} serial_tok_s={ser:.2} batch_tok_s={bat:.2}");
        if rep > 0 {
            serial.push(ser);
            batch.push(bat);
        }
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (s, bt) = (med(serial), med(batch));
    println!(
        "timing B={b} serial_tok_s={s:.2} batch_tok_s={bt:.2} speedup={:.3}",
        bt / s
    );
    base.clear();
}
