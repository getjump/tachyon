//! The portable backend against the tiny synthetic checkpoint (4 layers, the
//! full architecture) in `tachyon-torch/fixtures/tiny`: prefill logits, then
//! teacher-forced decode along the reference's greedy tokens.
//!
//! `truth_f32_logits.f32` holds the same quantized weights run with f32
//! activations, which is what the `cpu` set computes, so its bound is tight:
//! only the summation order differs. `reference_logits.f32` is mlx_lm with
//! bf16 activations; it fixes the greedy tokens and reaches 0.129 from the f32
//! truth, so a set with bf16 or f16 activations gets 1.5 times that.
//! `neon-i8` carries activations as two int8 levels per value (about 15
//! bits) and stays within 5.5e-4 of the truth; its bound is 2e-3.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use tachyon_core::Error;
use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::device::ExpertBank;
use tachyon_portable::kernels::{Kernels, Linear};
use tachyon_portable::{Device, PortableGraph, reference};

const MAX_ABS_VS_TRUTH: f32 = 1e-4;
const MAX_ABS_VS_TRUTH_HALF: f32 = 0.19;
const MAX_ABS_VS_TRUTH_I8: f32 = 2e-3;

fn bound(kernels: &str) -> f32 {
    match kernels {
        "cpu" => MAX_ABS_VS_TRUTH,
        "neon-i8" => MAX_ABS_VS_TRUTH_I8,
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

/// A device with only the methods the trait requires and opaque buffers, so
/// every other operation runs its default body through the host. A new
/// device starts here; it must agree with `cpu` bit for bit.
struct Minimal;

struct Opaque(Vec<f32>);

fn host_linear(w: &Linear, x: &[f32], rows: usize) -> Result<Vec<f32>, Error> {
    let mut y = vec![0f32; rows * w.rows];
    reference::linear(w, x, rows, &mut y);
    Ok(y)
}

impl Device for Minimal {
    type Buf = Opaque;
    type Weight = Linear;
    type Experts = ExpertBank;

    fn name(&self) -> &str {
        "minimal"
    }

    fn device(&self) -> String {
        "host, through the trait defaults".into()
    }

    fn upload(&self, data: &[f32]) -> Result<Opaque, Error> {
        Ok(Opaque(data.to_vec()))
    }

    fn download(&self, buf: &Opaque) -> Result<Vec<f32>, Error> {
        Ok(buf.0.clone())
    }

    fn len(&self, buf: &Opaque) -> usize {
        buf.0.len()
    }

    fn weight(&mut self, w: Linear) -> Result<Linear, Error> {
        Ok(w)
    }

    fn experts(&mut self, bank: ExpertBank) -> Result<ExpertBank, Error> {
        Ok(bank)
    }

    fn linear(&self, w: &Linear, x: &Opaque, rows: usize) -> Result<Opaque, Error> {
        host_linear(w, &x.0, rows).map(Opaque)
    }

    fn moe(&self, e: &ExpertBank, x: &Opaque, rows: usize) -> Result<Opaque, Error> {
        reference::moe(e, &x.0, rows, |jobs| {
            reference::linears(jobs);
            Ok(())
        })
        .map(Opaque)
    }
}

#[test]
fn device_defaults_match_host_exactly() {
    let r = reference();
    let mut host = PortableGraph::load(fixture(), "cpu").unwrap();
    let mut minimal = PortableGraph::with_device(fixture(), Minimal).unwrap();
    assert_eq!(minimal.backend(), "minimal");
    for chunk in [256, 3] {
        host.reset();
        minimal.reset();
        host.set_prefill_chunk(chunk);
        minimal.set_prefill_chunk(chunk);
        let (want, got) = (steps(&mut host, &r), steps(&mut minimal, &r));
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            let same = w.iter().zip(g).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "chunk {chunk} step {i}: {:.2e}", max_abs(w, g));
        }
        assert_eq!(minimal.state_bytes(), host.state_bytes());
    }
}

/// The reference kernels, recording the ids `prepare` sees.
struct Recorder(Arc<Mutex<Vec<usize>>>);

impl Kernels for Recorder {
    fn name(&self) -> &str {
        "recorder"
    }

    fn prepare(&mut self, w: &Linear) -> Result<(), Error> {
        self.0.lock().unwrap().push(w.id);
        Ok(())
    }
}

#[test]
fn kernel_sets_see_dense_ids_once_each() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    PortableGraph::with_kernels(fixture(), Box::new(Recorder(seen.clone()))).unwrap();
    let mut ids = seen.lock().unwrap().clone();
    ids.sort_unstable();
    assert!(!ids.is_empty());
    assert_eq!(ids, (0..ids.len()).collect::<Vec<_>>());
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
