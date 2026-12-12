//! Torch backend vs mlx_lm on the tiny synthetic checkpoint in `fixtures/tiny`
//! (made by `fixtures/gen_tiny.py`): prefill logits, then teacher-forced decode
//! along the reference's greedy tokens.
//!
//! Two references: `reference_logits.f32` is mlx_lm with bf16 activations on
//! Metal (what tachyon's MLX path matches), `truth_f32_logits.f32` the same
//! quantized weights with f32 activations on the CPU. Both bf16
//! implementations approximate the f32 truth with their own rounding order
//! (MLX: fused GDN and a quantized matmul that applies scale and bias per
//! group; here: int4 tinygemm with the zero point `bias + 8 * scale` rounded
//! to bf16), so the torch-vs-MLX distance is the sum of two noise terms and
//! says little on its own. The criterion is therefore:
//!
//! * the same greedy token as mlx_lm on every step;
//! * torch is no further from the f32 truth than MLX bf16 is, within a
//!   factor: worst max|torch - truth| <= TRUTH_FACTOR * worst max|mlx - truth|.
//!   Measured on this fixture (torch 2.15.0, M-series Mac): MLX
//!   bf16 reaches 0.129 (step 7); torch CPU 0.058, torch MPS 0.090, while the
//!   torch-vs-MLX distance peaks at 0.152 (step 7, MLX's own outlier);
//! * a loose absolute sanity bound against mlx_lm (MAX_ABS_VS_MLX) that a
//!   wrong formula (sign, missing norm, swapped nibble) exceeds by far.
use std::path::PathBuf;

use tachyon_torch::{Device, TorchGraph};

const TRUTH_FACTOR: f32 = 1.5;
const MAX_ABS_VS_MLX: f32 = 0.25;

struct Reference {
    prompt: Vec<u32>,
    greedy: Vec<u32>,
    rows: Vec<Vec<f32>>,
    truth: Vec<Vec<f32>>,
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/tiny")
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
    let rows = |file: &str| -> Vec<Vec<f32>> {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        let floats: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        floats.chunks(vocab).map(<[f32]>::to_vec).collect()
    };
    Reference {
        prompt: ids("prompt"),
        greedy: ids("greedy"),
        rows: rows("reference_logits.f32"),
        truth: rows("truth_f32_logits.f32"),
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

fn run(device: Device, gdn_chunk: Option<u32>) {
    let reference = reference();
    assert_eq!(reference.rows.len(), reference.greedy.len() + 1);
    assert_eq!(reference.truth.len(), reference.rows.len());
    let mut graph = TorchGraph::load(fixture(), device).expect("load tiny checkpoint");
    if let Some(chunk) = gdn_chunk {
        graph.set_gdn_chunk(chunk);
    }
    let device = format!("{device} gdn_chunk={gdn_chunk:?}");
    eprintln!("{}", graph.model().summary());
    let logits = graph.prefill(&reference.prompt).unwrap();
    let mut steps = vec![logits];
    for &token in &reference.greedy {
        steps.push(graph.decode(token).unwrap());
    }
    let (mut vs_mlx, mut vs_truth, mut mlx_vs_truth) = (0.0f32, 0.0f32, 0.0f32);
    for (i, got) in steps.iter().enumerate() {
        let (mlx, truth) = (&reference.rows[i], &reference.truth[i]);
        let (a, b, c) = (max_abs(got, mlx), max_abs(got, truth), max_abs(mlx, truth));
        vs_mlx = vs_mlx.max(a);
        vs_truth = vs_truth.max(b);
        mlx_vs_truth = mlx_vs_truth.max(c);
        eprintln!(
            "{device} step {i}: |torch-mlx| {a:.4} |torch-f32| {b:.4} |mlx-f32| {c:.4} argmax {} vs {}",
            argmax(got),
            argmax(mlx)
        );
        assert_eq!(
            argmax(got),
            argmax(mlx),
            "{device} step {i}: greedy token differs"
        );
    }
    eprintln!(
        "{device}: worst |torch-mlx| {vs_mlx:.4} |torch-f32| {vs_truth:.4} |mlx-f32| {mlx_vs_truth:.4}"
    );
    assert!(
        vs_truth <= TRUTH_FACTOR * mlx_vs_truth,
        "{device}: torch is {vs_truth} from the f32 truth, MLX bf16 {mlx_vs_truth}"
    );
    assert!(vs_mlx <= MAX_ABS_VS_MLX, "{device}: {vs_mlx} from mlx_lm");

    // Greedy generation through the engine's token path agrees too.
    let mut graph2 = graph;
    let first = graph2.prefill_token(&reference.prompt).unwrap();
    let mut tokens = vec![first];
    for _ in 1..reference.greedy.len() {
        let next = graph2.decode_token(*tokens.last().unwrap()).unwrap();
        tokens.push(next);
    }
    assert_eq!(
        tokens, reference.greedy,
        "{device}: greedy continuation differs"
    );
}

#[test]
fn tiny_cpu_matches_mlx_lm() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    run(Device::Cpu, None);
}

/// The 13-token prompt as 4 chunks of 4 (the last one padded) and through the
/// token-by-token recurrence: both meet the same criterion as the default
/// (one padded chunk of 64).
#[test]
fn tiny_cpu_gdn_chunk4_and_recurrent() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    run(Device::Cpu, Some(4));
    run(Device::Cpu, Some(0));
}

/// Chunked and recurrent prefill compute the same recurrence: their logits
/// differ only by f32 summation order and the bf16 rounding after it.
#[test]
fn gdn_chunked_prefill_matches_recurrent() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    let mut devices = vec![Device::Cpu];
    if tachyon_torch::mps_available() {
        devices.push(Device::Mps);
    }
    if tachyon_torch::cuda_available() {
        devices.push(Device::Cuda(0));
    }
    let reference = reference();
    // A longer prompt than the fixture's, so several chunks carry state.
    let prompt: Vec<u32> = (0..70u32).map(|i| (i * 37 + 11) % 512).collect();
    for device in devices {
        let mut graph = TorchGraph::load(fixture(), device).unwrap();
        let mut rows = Vec::new();
        for chunk in [0u32, 4, 16, 64] {
            graph.set_gdn_chunk(chunk);
            let mut steps = vec![graph.prefill(&prompt).unwrap()];
            for &t in &reference.greedy[..3] {
                steps.push(graph.decode(t).unwrap());
            }
            rows.push((chunk, steps));
        }
        let (_, base) = &rows[0];
        for (chunk, steps) in &rows[1..] {
            let worst = steps
                .iter()
                .zip(base)
                .map(|(a, b)| max_abs(a, b))
                .fold(0.0f32, f32::max);
            eprintln!("{device}: chunk {chunk} vs recurrent: max|dlogit| {worst:.5}");
            for (i, (a, b)) in steps.iter().zip(base).enumerate() {
                assert_eq!(argmax(a), argmax(b), "{device} chunk {chunk} step {i}");
            }
            assert!(worst <= 0.05, "{device} chunk {chunk}: {worst}");
        }
    }
}

#[test]
fn tiny_mps_matches_mlx_lm() {
    if !tachyon_torch::mps_available() {
        eprintln!("SKIP: no MPS");
        return;
    }
    run(Device::Mps, None);
    run(Device::Mps, Some(4));
}

#[test]
fn tiny_cuda_matches_mlx_lm() {
    if !tachyon_torch::cuda_available() {
        eprintln!("SKIP: no CUDA");
        return;
    }
    run(Device::Cuda(0), None);
    run(Device::Cuda(0), Some(4));
}

#[test]
fn int4_pack_matches_dequantize() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    let mut devices = vec![Device::Cpu];
    if tachyon_torch::mps_available() {
        devices.push(Device::Mps);
    }
    if tachyon_torch::cuda_available() {
        devices.push(Device::Cuda(0));
    }
    for device in devices {
        let report = tachyon_torch::selftest_int4(device).unwrap();
        eprintln!("{device}: {report}");
    }
}

/// The fused decode kernels against ATen (CUDA or ROCm builds that compiled
/// them; skipped elsewhere).
#[test]
fn fused_kernels_match_aten() {
    if !tachyon_torch::linked() || !tachyon_torch::cuda_available() {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    match tachyon_torch::selftest_tk(Device::Cuda(0)) {
        Ok(report) => eprintln!("fused kernels: {report}"),
        Err(e) if e.to_string().contains("no fused kernels") => eprintln!("SKIP: {e}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn errors_are_reported_not_thrown() {
    if !tachyon_torch::linked() {
        assert!(TorchGraph::load(fixture(), Device::Cpu).is_err());
        return;
    }
    let mut graph = TorchGraph::load(fixture(), Device::Cpu).unwrap();
    assert!(graph.decode(1).is_err(), "decode before prefill");
    assert!(graph.prefill(&[]).is_err(), "empty prompt");
    assert!(
        graph.prefill(&[100_000]).is_err(),
        "token outside the vocabulary"
    );
    // The failed prefill left no inconsistent state behind: a fresh one works.
    assert!(graph.prefill(&[1, 2, 3]).is_ok());
    assert!("cuda:x".parse::<Device>().is_err());
}

/// The same greedy continuation through the engine's `DecodeGraph` trait.
#[cfg(feature = "engine")]
#[test]
fn decode_graph_trait_drives_the_backend() {
    use tachyon_engine::worker::DecodeGraph;

    fn greedy<G: DecodeGraph>(g: &mut G, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut out = vec![g.prefill_token(prompt).unwrap()];
        while out.len() < n {
            let next = g.decode_token(*out.last().unwrap()).unwrap();
            out.push(next);
        }
        out
    }

    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    let reference = reference();
    let mut graph = TorchGraph::load(fixture(), Device::Cpu).unwrap();
    let got = greedy(&mut graph, &reference.prompt, reference.greedy.len());
    assert_eq!(got, reference.greedy);
}

/// Greedy tokens from the prompt, one decode step each.
fn plain_stream(graph: &mut TorchGraph, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut out = vec![graph.prefill_token(prompt).unwrap()];
    while out.len() < n {
        let next = graph.decode_token(*out.last().unwrap()).unwrap();
        out.push(next);
    }
    out
}

type Drafter = dyn Fn(usize, &[u32], usize) -> Vec<u32>;

/// The same stream through verify passes of `drafts_per_round + 1` rows;
/// `draft(i, plain)` proposes the drafts that follow the i-th token. Returns
/// the stream and how many drafts were accepted.
fn verify_stream(
    graph: &mut TorchGraph,
    prompt: &[u32],
    n: usize,
    drafts_per_round: usize,
    plain: &[u32],
    draft: &Drafter,
) -> (Vec<u32>, usize) {
    let mut out = vec![graph.prefill_token(prompt).unwrap()];
    let mut accepted = 0;
    while out.len() < n {
        let cur = *out.last().unwrap();
        let drafts = draft(out.len() - 1, plain, drafts_per_round);
        let committed = graph.verify(cur, &drafts).unwrap();
        assert!(!committed.is_empty() && committed.len() <= drafts.len() + 1);
        accepted += committed.len() - 1;
        out.extend(committed);
    }
    out.truncate(n);
    (out, accepted)
}

/// How far a speculative stream's token may sit below plain decode's choice at
/// the first place they differ. A pass over several rows runs other kernels
/// than the one-row step, so a near tie of the random tiny model can flip on
/// some platforms; a state bug picks tokens that are nowhere near the top.
const TIE: f32 = 0.5;

/// True when `got` equals `plain[..got.len()]`; otherwise checks that the first
/// difference is a near tie of plain decode's own logits (teacher-forced).
fn same_stream(
    graph: &mut TorchGraph,
    prompt: &[u32],
    plain: &[u32],
    got: &[u32],
    what: &str,
) -> bool {
    let Some(i) = (0..got.len()).find(|&i| got[i] != plain[i]) else {
        return true;
    };
    let mut logits = graph.prefill(prompt).unwrap();
    for &t in &plain[..i] {
        logits = graph.decode(t).unwrap();
    }
    let top = logits[plain[i] as usize];
    let alt = logits[got[i] as usize];
    assert!(
        top - alt <= TIE,
        "{what}: diverged from plain at {i}: logit {alt} vs plain's {top}"
    );
    eprintln!("{what}: near tie at {i} ({alt} vs {top})");
    false
}

fn verify_matches_plain(device: Device) {
    const N: usize = 40;
    let reference = reference();
    let mut graph = TorchGraph::load(fixture(), device).expect("load tiny checkpoint");
    let plain = plain_stream(&mut graph, &reference.prompt, N + 8);

    // Wrong drafts: every pass commits exactly the one token plain decode gives.
    let wrong = |_: usize, _: &[u32], k: usize| vec![1u32; k];
    let (got, accepted) = verify_stream(&mut graph, &reference.prompt, N, 2, &plain, &wrong);
    same_stream(
        &mut graph,
        &reference.prompt,
        &plain,
        &got,
        &format!("{device}: wrong drafts"),
    );
    assert_eq!(accepted, 0, "{device}: wrong drafts were accepted");

    // Right drafts: the stream is the same and passes commit several tokens.
    let right = |i: usize, plain: &[u32], k: usize| plain[i + 1..i + 1 + k].to_vec();
    for k in [1usize, 2, 3, 5] {
        let (got, accepted) = verify_stream(&mut graph, &reference.prompt, N, k, &plain, &right);
        let what = format!("{device}: {k} right drafts");
        if same_stream(&mut graph, &reference.prompt, &plain, &got, &what) {
            assert!(
                accepted >= (N - 1) / (k + 1) * k - k,
                "{device}: only {accepted} accepted"
            );
        }
    }

    // The first draft right and the second wrong: accepts exactly one per pass.
    let half = |i: usize, plain: &[u32], _: usize| vec![plain[i + 1], 1u32];
    let (got, accepted) = verify_stream(&mut graph, &reference.prompt, N, 2, &plain, &half);
    same_stream(
        &mut graph,
        &reference.prompt,
        &plain,
        &got,
        &format!("{device}: half-right drafts"),
    );
    assert!(
        accepted > 0 && accepted <= N,
        "{device}: accepted {accepted}"
    );
}

#[test]
fn tiny_cpu_verify_matches_plain_decode() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    verify_matches_plain(Device::Cpu);
}

#[test]
fn tiny_cuda_verify_matches_plain_decode() {
    if !tachyon_torch::cuda_available() {
        eprintln!("SKIP: no CUDA");
        return;
    }
    verify_matches_plain(Device::Cuda(0));
}

fn mtp_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/tiny-mtp")
}

/// With a head the verify pass drafts the next pass's tokens itself: the
/// stream stays the plain greedy one whatever the head proposes, and every
/// pass returns as many drafts as it was given.
fn mtp_rounds_match_plain(device: Device) {
    const N: usize = 40;
    const GAMMA: usize = 2;
    let reference = reference();
    let mut plain_graph = TorchGraph::load(fixture(), device).expect("load tiny checkpoint");
    let plain = plain_stream(&mut plain_graph, &reference.prompt, N);
    drop(plain_graph);

    let mtp = mtp_fixture();
    let mut graph =
        TorchGraph::load_with(fixture(), device, Some(&mtp)).expect("load tiny checkpoint + head");
    assert!(graph.has_mtp());
    let (first, mut drafts) = graph.prefill_spec(&reference.prompt, GAMMA as u32).unwrap();
    assert_eq!(first, plain[0]);
    assert_eq!(drafts.len(), GAMMA);
    let mut out = vec![first];
    let mut accepted = 0;
    while out.len() < N {
        let cur = *out.last().unwrap();
        let (committed, next) = graph.verify_round(cur, &drafts).unwrap();
        assert_eq!(next.len(), GAMMA);
        accepted += committed.len() - 1;
        out.extend(committed);
        drafts = next;
    }
    out.truncate(N);
    same_stream(
        &mut graph,
        &reference.prompt,
        &plain,
        &out,
        &format!("{device}: head drafts (accepted {accepted})"),
    );
    eprintln!("{device}: {accepted} drafts accepted in {N} tokens");
}

#[test]
fn tiny_cpu_mtp_rounds_match_plain_decode() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    mtp_rounds_match_plain(Device::Cpu);
}

#[test]
fn tiny_cuda_mtp_rounds_match_plain_decode() {
    if !tachyon_torch::cuda_available() {
        eprintln!("SKIP: no CUDA");
        return;
    }
    mtp_rounds_match_plain(Device::Cuda(0));
}

/// The engine's token path with speculation on: `decode_token` hands out the
/// plain greedy stream while passes decide several tokens at once.
#[cfg(feature = "engine")]
fn spec_trait_stream(device: Device) {
    use tachyon_engine::worker::DecodeGraph;

    const N: usize = 40;
    let reference = reference();
    let mut plain_graph = TorchGraph::load(fixture(), device).unwrap();
    let plain = plain_stream(&mut plain_graph, &reference.prompt, N);
    drop(plain_graph);

    let mtp = mtp_fixture();
    let mut graph = TorchGraph::load_with(fixture(), device, Some(&mtp)).unwrap();
    graph.set_spec_drafts(3).unwrap();
    // Two requests in a row: the second must not see the first's drafts.
    for _ in 0..2 {
        let mut out = vec![DecodeGraph::prefill_token(&mut graph, &reference.prompt).unwrap()];
        while out.len() < N {
            let next = DecodeGraph::decode_token(&mut graph, *out.last().unwrap()).unwrap();
            out.push(next);
        }
        same_stream(
            &mut graph,
            &reference.prompt,
            &plain,
            &out,
            &format!("{device}: speculative decode_token"),
        );
    }
    // Sampled decoding (logits) is untouched by the setting.
    let first = graph.prefill(&reference.prompt).unwrap();
    assert_eq!(argmax(&first), plain[0]);
    let second = graph.decode(plain[0]).unwrap();
    assert_eq!(argmax(&second), plain[1]);
    // A wrong token between passes is refused rather than followed.
    let _ = DecodeGraph::prefill_token(&mut graph, &reference.prompt).unwrap();
    assert!(DecodeGraph::decode_token(&mut graph, plain[0] ^ 1).is_err());
}

#[cfg(feature = "engine")]
#[test]
fn tiny_cpu_spec_decode_token_matches_plain() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    spec_trait_stream(Device::Cpu);
}

#[cfg(feature = "engine")]
#[test]
fn tiny_cuda_spec_decode_token_matches_plain() {
    if !tachyon_torch::cuda_available() {
        eprintln!("SKIP: no CUDA");
        return;
    }
    spec_trait_stream(Device::Cuda(0));
}
