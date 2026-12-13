//! The ZAYA torch port against the released checkpoint, with the same golden
//! files the MLX port is held to (`tachyon-model/src/zaya/golden`, captured
//! from transformers in bf16 on the CPU).
//!
//! Opt-in: `TACHYON_RUN_ZAYA=1` (the bf16 checkpoint is 18 GB; run it on a
//! GPU machine, one model process at a time). `TACHYON_ZAYA_DIR` overrides
//! the checkpoint directory (default `~/.cache/zaya1.5-8b-diffusion`),
//! `TACHYON_TORCH_DEVICE` picks the device and `TACHYON_TORCH_GRAPH=1` runs
//! the decode steps through the captured graph.
//!
//! A GPU reduces in another order than the reference's CPU, so logits that
//! the reference holds within a bf16 step of each other can swap: the argmax
//! must be the reference's top-1 or lie within `NEAR_TIE` of it, the router
//! must agree on `MIN_EXPERTS` of the choices and the teacher-forced greedy
//! tokens on `MIN_GREEDY` of the steps (the MLX port is held to 0.98 and 1.0
//! on a Mac; `TACHYON_ZAYA_MIN_GREEDY` tightens or loosens the last bound).

use std::path::PathBuf;

use serde_json::Value;
use tachyon_torch::zaya::TorchZayaGraph;
use tachyon_torch::{Device, linked};

const NEAR_TIE: f32 = 0.25;
const MIN_EXPERTS: f64 = 0.98;
const MIN_GREEDY: f64 = 0.95;

fn enabled() -> bool {
    linked() && std::env::var("TACHYON_RUN_ZAYA").is_ok_and(|v| v == "1")
}

fn model_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("TACHYON_ZAYA_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/zaya1.5-8b-diffusion")
}

fn golden(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tachyon-model/src/zaya/golden")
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

fn load() -> TorchZayaGraph {
    let device = Device::from_env().expect("TACHYON_TORCH_DEVICE");
    let t = std::time::Instant::now();
    let graph = TorchZayaGraph::load(model_dir(), device).expect("load the checkpoint");
    eprintln!(
        "zaya load on {device} in {:.1}s: {}",
        t.elapsed().as_secs_f64(),
        graph.model().summary()
    );
    graph
}

fn min_greedy() -> f64 {
    std::env::var("TACHYON_ZAYA_MIN_GREEDY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(MIN_GREEDY)
}

/// Prefill logits at the last 8 prompt positions against the reference's
/// top-64, the router's choice in every layer, then the reference's 64 greedy
/// tokens teacher-forced.
#[test]
#[ignore = "loads the 18 GB ZAYA checkpoint with libtorch; set TACHYON_RUN_ZAYA=1"]
fn prefill_and_greedy_match_the_reference() {
    assert!(enabled(), "set TACHYON_RUN_ZAYA=1 (needs libtorch)");
    let mut graph = load();
    let vocab = graph.model().config().vocab_size;
    let prompt = ids(&golden("prompt.json")["ids"]);
    let tail = golden("prefill_top.json");
    let tail = tail.as_array().unwrap();

    let _ = graph.reset();
    graph.set_trace(true);
    let (rows, first) = graph.extend_rows(&prompt, tail.len()).unwrap();
    graph.set_trace(false);
    let experts = graph.trace();
    assert_eq!(rows.len(), tail.len() * vocab);

    let first_pos = prompt.len() - tail.len();
    let (mut worst, mut worst_lse) = (0f32, 0f64);
    for (i, row) in tail.iter().enumerate() {
        let pos = row["pos"].as_u64().unwrap() as usize;
        assert_eq!(
            pos,
            first_pos + i,
            "prefill_top.json covers the last positions"
        );
        let ours = &rows[i * vocab..(i + 1) * vocab];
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
        let ok = top
            .iter()
            .zip(&vals)
            .any(|(&t, &v)| t == am as u32 && vals[0] - v <= NEAR_TIE);
        assert!(
            ok,
            "argmax {am} at {pos} is not within {NEAR_TIE} of the reference top-1 {}",
            top[0]
        );
        worst = worst.max(diff);
        worst_lse = worst_lse.max(lse);
    }
    assert_eq!(
        first,
        argmax(&rows[(tail.len() - 1) * vocab..]) as u32,
        "the returned token is the last row's argmax"
    );
    eprintln!("worst top-64 logit diff {worst:.4}, worst logsumexp diff {worst_lse:.4}");

    let ref_experts = golden("experts.json");
    let (mut same, mut total) = (0usize, 0usize);
    for (layer, theirs) in ref_experts.as_array().unwrap().iter().enumerate() {
        let theirs = ids(theirs);
        let ours = &experts[layer * prompt.len()..(layer + 1) * prompt.len()];
        for (a, b) in ours.iter().zip(&theirs) {
            same += (*a as u32 == *b) as usize;
            total += 1;
        }
    }
    let agree = same as f64 / total as f64;
    eprintln!("expert agreement {same}/{total} = {agree:.4}");
    assert!(agree >= MIN_EXPERTS, "expert agreement {agree}");

    let want = ids(&golden("greedy.json")["tokens"]);
    let mut got = vec![first];
    let mut gap = vec![f32::NAN; want.len()];
    gap[0] = rows[(tail.len() - 1) * vocab + first as usize]
        - rows[(tail.len() - 1) * vocab + want[0] as usize];
    for (i, &fed) in want[..want.len() - 1].iter().enumerate() {
        let row = graph.decode(fed).unwrap();
        let am = argmax(&row);
        got.push(am as u32);
        gap[i + 1] = row[am] - row[want[i + 1] as usize];
    }
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    let misses: Vec<usize> = (0..want.len()).filter(|&i| got[i] != want[i]).collect();
    eprintln!(
        "greedy (teacher-forced): {same}/{} match, misses at {misses:?}",
        want.len()
    );
    for &i in &misses {
        eprintln!(
            "  step {i}: ours {} the reference's {} by {:.4} of our own logits",
            got[i], want[i], gap[i]
        );
        assert!(
            gap[i] <= NEAR_TIE,
            "step {i}: our pick leads the reference's token by {} logits",
            gap[i]
        );
    }
    let rate = same as f64 / want.len() as f64;
    assert!(
        rate >= min_greedy(),
        "greedy agreement {rate}: ours {got:?} ref {want:?}"
    );
}

/// The same prompt decoded on its own tokens, no teacher: how far the
/// free-running greedy text follows the reference (reported; one bf16
/// near-tie flip legitimately ends it) and that a second run gives the same
/// text.
#[test]
#[ignore = "loads the 18 GB ZAYA checkpoint with libtorch; set TACHYON_RUN_ZAYA=1"]
fn free_running_greedy_is_repeatable() {
    assert!(enabled(), "set TACHYON_RUN_ZAYA=1 (needs libtorch)");
    let mut graph = load();
    let prompt = ids(&golden("prompt.json")["ids"]);
    let want = ids(&golden("greedy.json")["tokens"]);
    let run = |graph: &mut TorchZayaGraph| {
        let mut next = graph.prefill_token(&prompt).unwrap();
        let mut got = vec![next];
        for _ in 1..want.len() {
            next = graph.decode_token(next).unwrap();
            got.push(next);
        }
        got
    };
    let first = run(&mut graph);
    let second = run(&mut graph);
    let prefix = first.iter().zip(&want).take_while(|(a, b)| a == b).count();
    eprintln!(
        "free-running greedy: first {prefix} of {} tokens match the reference",
        want.len()
    );
    assert_eq!(first, second, "two runs of one prompt differ");
}
