//! Checkpoint parity against the torch reference (`golden/capture.py`).
//!
//! Opt-in: `TACHYON_RUN_ZAYA=1` (the bf16 checkpoint is 19 GB; never run two
//! model processes at once). `TACHYON_ZAYA_DIR` overrides the checkpoint
//! directory, `TACHYON_ZAYA_BITS` the load precision (default here: bf16).

use std::path::PathBuf;

use serde_json::Value;

use super::model::{Model, ZayaLoad};

fn enabled() -> bool {
    std::env::var("TACHYON_RUN_ZAYA").is_ok_and(|v| v == "1")
}

fn model_dir() -> PathBuf {
    super::default_dir()
}

fn golden(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/zaya/golden")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn load() -> Model {
    let mut opts = ZayaLoad::default();
    if std::env::var("TACHYON_ZAYA_BITS").is_ok() {
        opts = ZayaLoad::from_env().unwrap();
    }
    let t = std::time::Instant::now();
    let m = Model::load(&model_dir(), &opts).unwrap();
    eprintln!(
        "zaya load {:?} in {:.1}s",
        opts.bits,
        t.elapsed().as_secs_f64()
    );
    m
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

fn logsumexp(row: &[f32]) -> f64 {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    m + row.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
}

/// Tolerances by load precision: (argmax margin in reference logits,
/// minimum expert agreement, minimum teacher-forced greedy agreement).
/// bf16 is exact up to rounding; quantized loads may flip near-ties.
fn tolerances(bits: Option<u8>) -> (f32, f64, f64) {
    match bits {
        None | Some(16) => (0.0, 0.98, 1.0),
        Some(8) => (0.5, 0.95, 0.9),
        _ => (1.5, 0.85, 0.75),
    }
}

/// Prefill logits at the last 8 prompt positions against the top-64 of the
/// reference, the expert choices of every layer, then the reference's 64
/// greedy tokens teacher-forced (our argmax at each step against theirs, so
/// one near-tie flip does not derail the rest).
#[test]
fn prefill_and_greedy_match_torch() {
    if !enabled() {
        eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
        return;
    }
    let model = load();
    let (margin, min_experts, min_greedy) = tolerances(model.opts.bits);
    let prompt = ids(&golden("prompt.json")["ids"]);
    let mut cache = model.new_cache();
    let (h, trace) = model.hidden(&mut cache, &prompt).unwrap();
    let logits = model
        .head(&h)
        .unwrap()
        .astype(tachyon_core::DType::F32)
        .unwrap();
    let vocab = model.cfg.vocab_size;
    let all = logits.to_vec_f32().unwrap();

    let mut worst = 0f32;
    let mut worst_lse = 0f64;
    for row in golden("prefill_top.json").as_array().unwrap() {
        let pos = row["pos"].as_u64().unwrap() as usize;
        let ours = &all[pos * vocab..(pos + 1) * vocab];
        let top = ids(&row["ids"]);
        let vals: Vec<f32> = row["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let am = argmax(ours);
        let diff = top
            .iter()
            .zip(&vals)
            .map(|(&t, &v)| (ours[t as usize] - v).abs())
            .fold(0f32, f32::max);
        let lse = (logsumexp(ours) - row["logsumexp"].as_f64().unwrap()).abs();
        eprintln!(
            "pos {pos}: argmax ours {am} ref {} | max|dlogit| top64 {diff:.4} | dlse {lse:.4}",
            top[0]
        );
        // Our pick must be one of theirs within `margin` of their top-1.
        let ok = top
            .iter()
            .zip(&vals)
            .any(|(&t, &v)| t == am as u32 && vals[0] - v <= margin);
        assert!(
            ok,
            "argmax {am} at {pos} is not within {margin} of the reference top-1 {}",
            top[0]
        );
        worst = worst.max(diff);
        worst_lse = worst_lse.max(lse);
    }
    eprintln!("worst top-64 logit diff {worst:.4}, worst logsumexp diff {worst_lse:.4}");

    let ref_experts = golden("experts.json");
    let mut same = 0usize;
    let mut total = 0usize;
    for (layer, idx) in trace.experts.iter().enumerate() {
        let ours = idx
            .astype(tachyon_core::DType::I32)
            .unwrap()
            .to_vec_i32()
            .unwrap();
        let theirs = ids(&ref_experts[layer]);
        for (a, b) in ours.iter().zip(&theirs) {
            same += (*a as u32 == *b) as usize;
            total += 1;
        }
    }
    let agree = same as f64 / total as f64;
    eprintln!("expert agreement {same}/{total} = {agree:.4}");
    assert!(agree > min_experts, "expert agreement {agree}");

    // Teacher-forced greedy: feed the reference tokens, compare our argmax
    // for the next one.
    let want = ids(&golden("greedy.json")["tokens"]);
    let mut got = vec![argmax(&all[(prompt.len() - 1) * vocab..prompt.len() * vocab]) as u32];
    for &fed in &want[..want.len() - 1] {
        let row = model
            .forward_last(&mut cache, &[fed])
            .unwrap()
            .astype(tachyon_core::DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        got.push(argmax(&row) as u32);
    }
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    let first = got.iter().zip(&want).position(|(a, b)| a != b);
    eprintln!(
        "greedy (teacher-forced): {same}/{} match, first miss {first:?}",
        want.len()
    );
    let rate = same as f64 / want.len() as f64;
    assert!(
        rate >= min_greedy,
        "greedy agreement {rate}: ours {got:?} ref {want:?}"
    );
}

/// The Rust renderer against `apply_chat_template` of the shipped Jinja
/// template (`golden/template_cases.json`, regenerated by
/// `golden/template_cases.py MODEL_DIR OUT_JSON`).
#[test]
fn template_matches_reference_jinja() {
    use crate::chat_template::{ChatTemplate, Message, TemplateFamily, ToolSpec};
    let cases = golden("template_cases.json");
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let messages: Vec<Message> = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| Message::from_json(m).unwrap())
            .collect();
        let tools: Vec<ToolSpec> = case["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| ToolSpec::from_json(t).unwrap())
            .collect();
        let mut t = ChatTemplate::qwen();
        t.family = TemplateFamily::Zaya;
        t.add_generation_prompt = true;
        t.enable_thinking = case["kwargs"]
            .get("enable_thinking")
            .and_then(Value::as_bool);
        let got = t.render(&messages, &tools).unwrap();
        assert_eq!(got, case["text"].as_str().unwrap(), "case {name}");
    }
}
