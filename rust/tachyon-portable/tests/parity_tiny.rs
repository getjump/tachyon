//! The portable backend against the tiny synthetic checkpoint (4 layers, the
//! full architecture) in `tachyon-torch/fixtures/tiny`: prefill logits, then
//! teacher-forced decode along the reference's greedy tokens.
//!
//! `truth_f32_logits.f32` holds the same quantized weights run with f32
//! activations, which is what the `cpu` set computes, so its bound is tight:
//! only the summation order differs. `reference_logits.f32` is mlx_lm with
//! bf16 activations; it fixes the greedy tokens and reaches 0.129 from the f32
//! truth, so a set with bf16 or f16 activations gets 1.5 times that.

use std::path::PathBuf;

use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

const MAX_ABS_VS_TRUTH: f32 = 1e-4;
const MAX_ABS_VS_TRUTH_HALF: f32 = 0.19;

fn bound(kernels: &str) -> f32 {
    match kernels {
        "cpu" => MAX_ABS_VS_TRUTH,
        _ => MAX_ABS_VS_TRUTH_HALF,
    }
}

struct Reference {
    prompt: Vec<u32>,
    greedy: Vec<u32>,
    truth: Vec<Vec<f32>>,
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tachyon-torch/fixtures/tiny")
}

fn reference() -> Reference {
    let dir = fixture();
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let ids = |k: &str| -> Vec<u32> {
        meta[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let vocab = meta["vocab"].as_u64().unwrap() as usize;
    let bytes = std::fs::read(dir.join("truth_f32_logits.f32")).unwrap();
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Reference {
        prompt: ids("prompt"),
        greedy: ids("greedy"),
        truth: floats.chunks(vocab).map(<[f32]>::to_vec).collect(),
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn steps(graph: &mut PortableGraph, r: &Reference) -> Vec<Vec<f32>> {
    let mut out = vec![graph.prefill(&r.prompt).unwrap()];
    for &t in &r.greedy {
        out.push(graph.decode(t).unwrap());
    }
    out
}

#[test]
fn every_kernel_set_matches_f32_truth() {
    let r = reference();
    assert_eq!(r.truth.len(), r.greedy.len() + 1);
    for name in tachyon_portable::available() {
        let mut graph = PortableGraph::load(fixture(), name).expect("load tiny checkpoint");
        eprintln!("{}", graph.summary());
        let mut worst = 0f32;
        for (i, got) in steps(&mut graph, &r).iter().enumerate() {
            let d = max_abs(got, &r.truth[i]);
            worst = worst.max(d);
            let want = if i < r.greedy.len() {
                r.greedy[i]
            } else {
                argmax(&r.truth[i])
            };
            eprintln!(
                "{name} step {i}: max|got - f32| {d:.2e} argmax {} vs {want}",
                argmax(got)
            );
            assert_eq!(argmax(got), want, "{name} step {i}: greedy token differs");
        }
        eprintln!("{name}: worst max|got - f32| {worst:.2e}");
        assert!(worst <= bound(name), "{name}: {worst} from the f32 truth");
    }
}

#[test]
fn chunked_prefill_matches_one_shot() {
    let r = reference();
    let mut a = PortableGraph::load(fixture(), "cpu").unwrap();
    let one = a.prefill(&r.prompt).unwrap();
    let mut b = PortableGraph::load(fixture(), "cpu").unwrap();
    for chunk in [1, 4] {
        b.reset();
        b.set_prefill_chunk(chunk);
        let got = b.prefill(&r.prompt).unwrap();
        assert!(
            max_abs(&one, &got) <= 1e-4,
            "chunk {chunk}: {}",
            max_abs(&one, &got)
        );
    }
}

#[test]
fn resumed_prefill_matches_fresh() {
    let r = reference();
    let mut warm = PortableGraph::load(fixture(), "cpu").unwrap();
    let first = warm.prefill(&r.prompt).unwrap();
    let mut history = r.prompt.clone();
    for &t in &r.greedy[..3] {
        warm.decode(t).unwrap();
        history.push(t);
    }
    assert_eq!(
        warm.prefill(&r.prompt[..r.prompt.len() - 1]).unwrap().len(),
        first.len()
    );
    assert_eq!(warm.cached_tokens(), r.prompt.len() - 1);

    let mut turn = r.prompt.clone();
    turn.extend_from_slice(&r.greedy[..3]);
    turn.extend_from_slice(&[5, 6, 7]);
    let mut resumed = PortableGraph::load(fixture(), "cpu").unwrap();
    resumed.prefill(&r.prompt).unwrap();
    for &t in &r.greedy[..3] {
        resumed.decode(t).unwrap();
    }
    let got = resumed.prefill(&turn).unwrap();
    assert_eq!(resumed.cached_tokens(), turn.len());
    let mut fresh = PortableGraph::load(fixture(), "cpu").unwrap();
    let want = fresh.prefill(&turn).unwrap();
    assert!(max_abs(&got, &want) <= 1e-4, "{}", max_abs(&got, &want));
    assert_eq!(resumed.prefill(&turn).unwrap(), got);
}

#[test]
fn rejects_unknown_kernels_and_tokens() {
    assert!(PortableGraph::load(fixture(), "warp-drive").is_err());
    let mut g = PortableGraph::load(fixture(), "cpu").unwrap();
    assert!(g.decode(1).is_err());
    assert!(g.prefill(&[]).is_err());
    assert!(g.prefill(&[1, 100_000]).is_err());
    assert!(g.prefill(&[1, 2]).is_ok());
}
