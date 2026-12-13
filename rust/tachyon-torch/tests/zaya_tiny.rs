//! The ZAYA torch port against transformers on the tiny random checkpoint in
//! `fixtures/tiny-zaya` (made by `fixtures/gen_tiny_zaya.py`, bf16 on CPU):
//! prefill logits at every position, the router's choice in every layer, a
//! prefill split in two, then teacher-forced decode.
//!
//! On the CPU the port runs the reference's ops in the reference's dtypes, so
//! the logits agree to a few bf16 steps (the matmuls use one fused qkv matrix
//! and a different SDPA kernel). On a GPU the reduction orders differ as
//! well; the same bounds hold there, and the greedy token must agree except
//! where the reference's top two are closer than `NEAR_TIE`.
//!
//! `TACHYON_TORCH_DEVICE` picks the device; `TACHYON_TORCH_GRAPH=1` (CUDA or
//! ROCm) runs the decode steps through the captured graph.

use std::path::PathBuf;

use tachyon_torch::zaya::{TorchZayaGraph, ZayaOptions};
use tachyon_torch::{Device, linked};

const MAX_ABS: f32 = 0.25;
const MAX_MEAN: f32 = 0.05;
const NEAR_TIE: f32 = 0.2;

struct Golden {
    prompt: Vec<u32>,
    experts: Vec<Vec<i32>>,
    prefill: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    steps: Vec<Vec<f32>>,
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/tiny-zaya")
}

fn golden() -> Golden {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture().join("golden.json")).unwrap())
            .unwrap();
    let ints = |v: &serde_json::Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect()
    };
    let rows = |v: &serde_json::Value| -> Vec<Vec<f32>> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect()
    };
    Golden {
        prompt: ints(&v["prompt"]).into_iter().map(|x| x as u32).collect(),
        experts: v["experts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| ints(l).into_iter().map(|x| x as i32).collect())
            .collect(),
        prefill: rows(&v["prefill_logits"]),
        tokens: ints(&v["decode_tokens"])
            .into_iter()
            .map(|x| x as u32)
            .collect(),
        steps: rows(&v["decode_logits"]),
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// (max |a - b|, mean |a - b|) over one row.
fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut max = 0f32;
    let mut sum = 0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        max = max.max(d);
        sum += d;
    }
    (max, sum / a.len() as f32)
}

/// The reference's top-1 margin over its second best.
fn margin(row: &[f32]) -> f32 {
    let top = argmax(row);
    row.iter()
        .enumerate()
        .filter(|(i, _)| *i != top)
        .map(|(_, v)| row[top] - v)
        .fold(f32::INFINITY, f32::min)
}

fn load() -> Option<TorchZayaGraph> {
    load_with(ZayaOptions::from_env())
}

fn load_with(options: ZayaOptions) -> Option<TorchZayaGraph> {
    if !linked() {
        eprintln!("zaya tiny: SKIP, built without libtorch");
        return None;
    }
    let device = Device::from_env().expect("TACHYON_TORCH_DEVICE");
    Some(
        TorchZayaGraph::load_with(fixture(), device, options)
            .expect("load the tiny ZAYA checkpoint"),
    )
}

fn check_rows(label: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    let mut worst = 0f32;
    let mut mean = 0f32;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (max, avg) = diff(g, w);
        eprintln!("{label} row {i}: max {max:.4} mean {avg:.5}");
        worst = worst.max(max);
        mean = mean.max(avg);
        let (a, b) = (argmax(g), argmax(w));
        assert!(
            a == b || margin(w) < NEAR_TIE,
            "{label} row {i}: argmax {a} vs reference {b} (margin {})",
            margin(w)
        );
    }
    assert!(
        worst <= MAX_ABS,
        "{label}: max |dlogit| {worst} > {MAX_ABS}"
    );
    assert!(
        mean <= MAX_MEAN,
        "{label}: mean |dlogit| {mean} > {MAX_MEAN}"
    );
}

fn split(flat: &[f32], vocab: usize) -> Vec<Vec<f32>> {
    flat.chunks(vocab).map(<[f32]>::to_vec).collect()
}

#[test]
fn prefill_and_experts_match_transformers() {
    let Some(mut graph) = load() else { return };
    let g = golden();
    let vocab = g.prefill[0].len();
    let _ = graph.reset();
    graph.set_trace(true);
    let (flat, token) = graph.extend_rows(&g.prompt, g.prompt.len()).unwrap();
    graph.set_trace(false);
    check_rows("prefill", &split(&flat, vocab), &g.prefill);
    assert_eq!(token as usize, argmax(&g.prefill[g.prompt.len() - 1]));

    let trace = graph.trace();
    let rows = g.prompt.len();
    assert_eq!(trace.len(), g.experts.len() * rows);
    let mut same = 0;
    for (layer, want) in g.experts.iter().enumerate() {
        for (row, w) in want.iter().enumerate() {
            same += (trace[layer * rows + row] == *w) as usize;
        }
    }
    let total = g.experts.len() * rows;
    eprintln!("expert agreement {same}/{total}");
    assert!(
        same as f64 >= 0.95 * total as f64,
        "expert agreement {same}/{total}"
    );
}

#[test]
fn split_prefill_equals_whole() {
    let Some(mut graph) = load() else { return };
    let g = golden();
    let vocab = g.prefill[0].len();
    let _ = graph.reset();
    let cut = 9;
    let _ = graph.extend_rows(&g.prompt[..cut], 0).unwrap();
    let tail = g.prompt.len() - cut;
    let (flat, _) = graph.extend_rows(&g.prompt[cut..], tail).unwrap();
    check_rows("split prefill", &split(&flat, vocab), &g.prefill[cut..]);
    assert_eq!(graph.len(), g.prompt.len());
}

#[test]
fn teacher_forced_decode_matches_transformers() {
    let Some(mut graph) = load() else { return };
    let g = golden();
    graph.prefill_token(&g.prompt).unwrap();
    let mut got = Vec::new();
    for &t in &g.tokens {
        got.push(graph.decode(t).unwrap());
    }
    check_rows("decode", &got, &g.steps);
    assert_eq!(graph.len(), g.prompt.len() + g.tokens.len());
}

#[test]
fn decode_token_is_the_argmax_of_decode() {
    let Some(mut graph) = load() else { return };
    let g = golden();
    graph.prefill_token(&g.prompt).unwrap();
    let mut greedy = Vec::new();
    for &t in &g.tokens[..4] {
        greedy.push(graph.decode_token(t).unwrap());
    }
    graph.prefill_token(&g.prompt).unwrap();
    for (i, &t) in g.tokens[..4].iter().enumerate() {
        let row = graph.decode(t).unwrap();
        let a = argmax(&row) as u32;
        assert!(
            a == greedy[i] || margin(&row) < NEAR_TIE,
            "step {i}: decode_token {} vs argmax of the logits {a}",
            greedy[i]
        );
    }
}

#[test]
fn reset_forgets_the_sequence() {
    let Some(mut graph) = load() else { return };
    let g = golden();
    let a = graph.prefill(&g.prompt).unwrap();
    let _ = graph.decode(g.tokens[0]).unwrap();
    let b = graph.prefill(&g.prompt).unwrap();
    assert_eq!(graph.len(), g.prompt.len());
    let (max, _) = diff(&a, &b);
    assert!(max < 1e-6, "same prompt after a reset differs by {max}");
}

/// The graph's step (device-side expert gather, KV write at a device
/// position, attention over the whole capacity under a mask) run without a
/// capture must give the eager decode's rows, on any device. Its attention is
/// not the eager SDPA, so a router decision that sits on a bf16 tie can go the
/// other way; where the two agree on every layer's expert the logits must
/// agree closely, and such rows must be most of them.
#[test]
fn graph_body_decode_matches_eager_decode() {
    let options = ZayaOptions {
        graph_body: true,
        ..ZayaOptions::from_env()
    };
    let (Some(mut eager), Some(mut body)) = (load_with(ZayaOptions::default()), load_with(options))
    else {
        return;
    };
    assert!(body.model().summary().contains("graph_body=1"));
    let g = golden();
    eager.prefill_token(&g.prompt).unwrap();
    body.prefill_token(&g.prompt).unwrap();
    eager.set_trace(true);
    body.set_trace(true);
    let mut same_route = 0;
    for (step, &t) in g.tokens.iter().enumerate() {
        let a = eager.decode(t).unwrap();
        let b = body.decode(t).unwrap();
        let routed_alike = eager.trace() == body.trace();
        let (max, mean) = diff(&a, &b);
        eprintln!("step {step}: routes alike {routed_alike}, max {max:.4} mean {mean:.5}");
        if !routed_alike {
            eprintln!("  eager {:?}\n  body  {:?}", eager.trace(), body.trace());
        }
        if routed_alike {
            same_route += 1;
            assert!(
                max <= MAX_ABS && mean <= MAX_MEAN,
                "step {step}: {max} {mean}"
            );
            let (rmax, _) = diff(&b, &g.steps[step]);
            assert!(rmax <= MAX_ABS, "step {step}: {rmax} from the reference");
        }
    }
    assert!(
        same_route * 10 >= g.tokens.len() * 7,
        "only {same_route} of {} steps routed alike",
        g.tokens.len()
    );
}

/// The graph switch is for CUDA and ROCm only: asking for it elsewhere is an
/// error, turning it off is always fine, and the fused norm can be flipped
/// between sequences without changing what the model computes beyond bf16.
#[test]
fn runtime_switches() {
    let Some(mut g) = load_with(ZayaOptions::default()) else {
        return;
    };
    let gold = golden();
    if !matches!(Device::from_env(), Ok(Device::Cuda(_))) {
        assert!(g.set_graph(true).is_err());
    }
    g.set_graph(false).unwrap();
    let plain = g.prefill(&gold.prompt).unwrap();
    g.set_fused_norm(true);
    let fused = g.prefill(&gold.prompt).unwrap();
    g.set_fused_norm(false);
    let again = g.prefill(&gold.prompt).unwrap();
    assert_eq!(plain, again, "switching back restores the reference's norm");
    let (max, _) = diff(&plain, &fused);
    assert!(max <= MAX_ABS, "fused norm moved the logits by {max}");
}
