//! Portable mesh stages on the tiny synthetic checkpoint (4 layers): one
//! stage holding every layer answers exactly what the portable graph does,
//! two stages with a bf16 boundary stay close to it and pick the same
//! tokens, and a snapshot resumes a sequence exactly.
#![cfg(feature = "mesh")]

use std::path::PathBuf;

use tachyon_engine::worker::DecodeGraph;
use tachyon_mesh::stage::Stage;
use tachyon_mesh::wire::{StepIn, StepOut, Tensor, Want, WireDType};
use tachyon_portable::PortableGraph;
use tachyon_portable::stage::PortableStage;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tachyon-torch/fixtures/tiny")
}

fn prompt() -> Vec<u32> {
    vec![3, 17, 42, 9, 100, 7, 55]
}

fn step(
    st: &mut PortableStage,
    offset: usize,
    ids: &[u32],
    act: Vec<Tensor>,
    want: Want,
) -> StepOut {
    st.step(StepIn {
        offset: offset as u64,
        ids: ids.to_vec(),
        want,
        act,
        reserve: 0,
        snapshot: 0,
    })
    .unwrap()
}

/// Logits of the prompt and of `n` greedy steps through `stages`.
fn run(stages: &mut [PortableStage], n: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    let mut ids = prompt();
    let mut pos = 0;
    for _ in 0..=n {
        let mut act = Vec::new();
        let last = stages.len() - 1;
        for (i, st) in stages.iter_mut().enumerate() {
            let want = if i == last {
                Want::Logits
            } else {
                Want::Nothing
            };
            match step(st, pos, &ids, std::mem::take(&mut act), want) {
                StepOut::Act(a) => act = a,
                StepOut::Logits(l) => out.push(l),
                other => panic!("unexpected {}", other.name()),
            }
        }
        pos += ids.len();
        ids = vec![tachyon_model::sampling::argmax(out.last().unwrap())];
    }
    out
}

fn whole(kernels: &str, n: usize) -> Vec<Vec<f32>> {
    let mut g = PortableGraph::load(fixture(), kernels).unwrap();
    let mut out = vec![g.prefill(&prompt()).unwrap()];
    for _ in 0..n {
        let t = tachyon_model::sampling::argmax(out.last().unwrap());
        out.push(g.decode(t).unwrap());
    }
    out
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn one_stage_is_the_portable_graph() {
    for kernels in tachyon_portable::available() {
        let mut one = [PortableStage::load(&fixture(), 0..4, kernels).unwrap()];
        assert_eq!(run(&mut one, 6), whole(kernels, 6), "{kernels}");
    }
}

#[test]
fn two_stages_pick_the_same_tokens() {
    let mut two = [
        PortableStage::load(&fixture(), 0..2, "cpu").unwrap(),
        PortableStage::load(&fixture(), 2..4, "cpu").unwrap(),
    ];
    let split = run(&mut two, 6);
    let want = whole("cpu", 6);
    for (i, (a, b)) in split.iter().zip(&want).enumerate() {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = max_abs(a, b);
        assert!(
            err <= 0.02 * scale,
            "step {i}: {err} against logits up to {scale}"
        );
        assert_eq!(
            tachyon_model::sampling::argmax(a),
            tachyon_model::sampling::argmax(b),
            "step {i}"
        );
    }
}

#[test]
fn a_deferred_residual_and_a_snapshot_round_trip() {
    let mut a = PortableStage::load(&fixture(), 0..2, "cpu").unwrap();
    let mut b = PortableStage::load(&fixture(), 2..4, "cpu").unwrap();
    let ids = prompt();
    let StepOut::Act(act) = step(&mut a, 0, &ids, vec![], Want::Nothing) else {
        panic!()
    };
    let s = ids.len();
    let zeros = |n: usize| Tensor {
        dtype: WireDType::F32,
        shape: vec![1, s, n],
        bytes: vec![0; s * n * 4],
    };
    let (width, hc) = (act[0].shape[2], 4);
    let pending = vec![act[0].clone(), zeros(width / hc), zeros(hc)];
    let StepOut::Logits(plain) = step(&mut b, 0, &ids, act.clone(), Want::Logits) else {
        panic!()
    };
    b.snapshot(9).unwrap();
    b.reset().unwrap();
    let StepOut::Logits(deferred) = step(&mut b, 0, &ids, pending, Want::Logits) else {
        panic!()
    };
    assert_eq!(plain, deferred);

    b.snapshot(9).unwrap();
    let t = tachyon_model::sampling::argmax(&plain);
    let StepOut::Act(next) = step(&mut a, s, &[t], vec![], Want::Nothing) else {
        panic!()
    };
    let first = step(&mut b, s, &[t], next.clone(), Want::Logits);
    b.restore(9).unwrap();
    assert_eq!(b.position(), s);
    assert_eq!(step(&mut b, s, &[t], next, Want::Logits), first);
    assert!(b.restore(1).is_err());
}
