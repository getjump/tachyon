//! QSA parity on the real model: Tachyon's greedy tokens on a long prompt
//! (past the indexer's key budget) against mlx_lm's, recorded by
//! `bench/qsa/qsa_parity_mlx.py`.
//!
//! Both load the 32 GB checkpoint: run them one after the other, alone. From
//! the repo root:
//!
//!     .venv/bin/python -I bench/qsa/qsa_parity_mlx.py --tokens 4096 --gen 64 \
//!         --out runs/qsa_parity_4096.json
//!     cd rust && cargo run --release -p tachyon-bench --bin qwen4_qsa_parity -- \
//!         ../runs/qsa_parity_4096.json
//!
//! The steps are mlx_lm's `generate_step`: `prompt[:-1]` in
//! `prefill_step_size` chunks, the last prompt token as a one-token step, then
//! one-token decode steps, each token the argmax of the previous logits.
//! Exit status 0 only when every token matches. `TACHYON_QSA=0` together
//! with `TACHYON_DENSE_LONG=1` runs the dense fallback for contrast.

use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;
use tachyon_model::qwen4::Model;

fn ids(v: &Value, key: &str) -> Vec<u32> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} missing"))
        .iter()
        .map(|t| t.as_u64().expect("token id") as u32)
        .collect()
}

fn top5(row: &[f32]) -> Vec<(u32, f32)> {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    idx.into_iter()
        .take(5)
        .map(|i| (i as u32, row[i]))
        .collect()
}

/// `x` rounded to bfloat16 (nearest, ties to even), as mlx_lm's bf16
/// `logits - logsumexp(logits)` is.
fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

fn main() {
    tachyon_core::mlx_env::init_buffer_caps();
    let _guard = tachyon_bench::guard::start();
    let path = tachyon_bench::guard::args()
        .next()
        .expect("usage: qwen4_qsa_parity <qsa_parity.json> [--force] [--result-json PATH]");
    let spec: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read parity json"))
            .expect("parity json");
    let prompt = ids(&spec, "prompt_ids");
    let want = ids(&spec, "tokens");
    let step = spec["prefill_step_size"].as_u64().unwrap_or(2048) as usize;
    assert!(
        prompt.len() >= 2 && !want.is_empty(),
        "empty prompt or tokens"
    );

    let dir = std::env::var_os("TACHYON_QWEN4_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/qwen4-35b")))
        .expect("TACHYON_QWEN4_DIR or HOME");
    let t_load = Instant::now();
    let model = Model::load_dir(&dir).expect("load checkpoint");
    eprintln!(
        "qwen4_qsa_parity: model={} load={:.1}s prompt={} gen={} chunk={} budget={} qsa={}",
        dir.display(),
        t_load.elapsed().as_secs_f64(),
        prompt.len(),
        want.len(),
        step,
        model.cfg.indexer_budget,
        model.qsa_active()
    );

    let mut cache = model.new_cache();
    let head = prompt.len() - 1;
    let t0 = Instant::now();
    let mut at = 0;
    while at < head {
        let end = (at + step).min(head);
        let logits = model
            .forward_cached_last(&mut cache, &prompt[at..end])
            .expect("prefill chunk");
        // mlx_lm evaluates the cache after every chunk; the values do not
        // depend on it, the peak memory does.
        let t = Instant::now();
        logits.eval().expect("prefill eval");
        eprintln!(
            "prefill {at}..{end}: {:.0} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        at = end;
    }
    let mut logits = model
        .forward_cached(&mut cache, &prompt[head..])
        .expect("last prompt token");
    let mut got = Vec::with_capacity(want.len());
    let mut first_token_s = 0.0;
    let mut diverged = None;
    let mut max_lp_diff = 0.0f64;
    let mut lp_mismatch = 0usize;
    let t_decode = Instant::now();
    for i in 0..want.len() {
        let token = logits.argmax().expect("argmax").item_i32().expect("token") as u32;
        if i == 0 {
            first_token_s = t0.elapsed().as_secs_f64();
        }
        got.push(token);
        if let Some(py) = spec["steps"][i].as_object() {
            // Bit-exact logits give mlx_lm's log-probabilities up to the f32
            // log-softmax: near-equal greedy tokens alone do not tell dense
            // attention from the indexer past the budget.
            let row = logits
                .astype(tachyon_core::DType::F32)
                .expect("f32")
                .to_vec_f32()
                .expect("logits");
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = bf16(max + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln());
            let ids = py
                .get("top_ids")
                .and_then(Value::as_array)
                .into_iter()
                .flatten();
            let lps = py
                .get("top_logprobs")
                .and_then(Value::as_array)
                .into_iter()
                .flatten();
            for (id, lp) in ids.zip(lps) {
                let (Some(id), Some(lp)) = (id.as_u64(), lp.as_f64()) else {
                    continue;
                };
                let ours = f64::from(bf16(row[id as usize] - lse));
                max_lp_diff = max_lp_diff.max((ours - lp).abs());
                lp_mismatch += usize::from(ours != lp);
            }
        }
        if token != want[i] && diverged.is_none() {
            let row = logits.to_vec_f32().expect("logits");
            eprintln!(
                "diverged at generated token {i}: tachyon {token}, mlx_lm {}",
                want[i]
            );
            eprintln!("  tachyon top5 logits: {:?}", top5(&row));
            let py = &spec["steps"][i];
            eprintln!(
                "  mlx_lm top5 logprobs: {:?}",
                py["top_ids"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .zip(py["top_logprobs"].as_array().into_iter().flatten())
                    .map(|(a, b)| (a.as_u64().unwrap_or(0), b.as_f64().unwrap_or(0.0)))
                    .collect::<Vec<_>>()
            );
            diverged = Some(i);
        }
        if i + 1 < want.len() {
            // Feed mlx_lm's token so a near-tie does not hide later agreement.
            logits = model
                .forward_cached(&mut cache, &[want[i]])
                .expect("decode step");
        }
    }
    let decode_s = t_decode.elapsed().as_secs_f64();
    let matched = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    println!(
        "{{\"prompt_tokens\":{},\"generated\":{},\"matched\":{},\"first_divergence\":{},\
         \"first_token_s\":{:.3},\"decode_tok_s\":{:.2},\"max_logprob_diff\":{:.6},\"logprob_mismatch\":{},\"qsa\":{}}}",
        prompt.len(),
        want.len(),
        matched,
        diverged.map_or("null".to_string(), |i| i.to_string()),
        first_token_s,
        (want.len() as f64 - 1.0).max(1.0) / decode_s,
        max_lp_diff,
        lp_mismatch,
        model.qsa_active()
    );
    if diverged.is_some() {
        std::process::exit(1);
    }
}
