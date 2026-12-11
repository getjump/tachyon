//! The torch MTP head against tachyon's MLX one on the tiny checkpoint: the
//! drafts after prompts of every length must agree. The head weights are
//! random, so its drafts are noise: a wrong formula (stream order, norm group,
//! position) agrees with the reference only by chance (1 in 512 per token),
//! while rounding differences between the backends flip a few near ties.
//! Needs the `mlx` feature (macOS).
#![cfg(feature = "mlx")]

use std::path::PathBuf;

use tachyon_model::qwen4::{Model, Mtp, argmax_rows};
use tachyon_torch::{Device, TorchGraph};

const GAMMA: usize = 2;
const PROMPT: [u32; 13] = [11, 300, 42, 7, 99, 7, 7, 250, 3, 480, 64, 17, 200];

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(name)
}

/// MLX: the head fed every position one at a time, then GAMMA chained drafts.
fn mlx_drafts(model: &Model, mtp: &Mtp, tokens: &[u32]) -> (u32, Vec<u32>) {
    let mut cache = model.new_cache();
    let mut hidden = Vec::new();
    let mut first = 0;
    for (j, &t) in tokens.iter().enumerate() {
        let (logits, h) = model.forward_cached_hidden(&mut cache, &[t]).unwrap();
        if j + 1 == tokens.len() {
            first = argmax_rows(&logits).unwrap()[0];
        }
        hidden.push(h);
    }
    let mut ids = tokens[1..].to_vec();
    ids.push(first);
    let mut head = mtp.new_cache();
    let mut last = None;
    for (h, &id) in hidden.iter().zip(&ids) {
        last = Some(mtp.forward(model, &mut head, h, &[id]).unwrap());
    }
    let (mut logits, mut stream) = last.unwrap();
    let mut drafts = Vec::new();
    for j in 0..GAMMA {
        let d = argmax_rows(&logits).unwrap()[0];
        drafts.push(d);
        if j + 1 < GAMMA {
            (logits, stream) = mtp.forward(model, &mut head, &stream, &[d]).unwrap();
        }
    }
    (first, drafts)
}

#[test]
fn torch_head_drafts_match_mlx() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    let model = Model::load_dir(fixture("tiny-full")).expect("mlx tiny model");
    let mtp = Mtp::load(fixture("tiny-full-mtp"), &model.cfg).expect("mlx tiny head");
    let mtp_dir = fixture("tiny-full-mtp");
    let mut graph =
        TorchGraph::load_with(fixture("tiny-full"), Device::Cpu, Some(&mtp_dir)).unwrap();
    let (mut same, mut comparable) = (0, 0);
    for len in 2..=PROMPT.len() {
        let prompt = &PROMPT[..len];
        let (first, want) = mlx_drafts(&model, &mtp, prompt);
        let (got_first, got) = graph.prefill_spec(prompt, GAMMA as u32).unwrap();
        eprintln!("len {len}: first {first}/{got_first} drafts mlx {want:?} torch {got:?}");
        // The two backends round differently and the tiny model is chaotic: a
        // prompt whose own next token differs says nothing about the head.
        if first != got_first {
            continue;
        }
        comparable += 1;
        same += usize::from(want == got);
    }
    assert!(
        comparable >= 4,
        "only {comparable} prompts agree on the first token"
    );
    assert!(
        same * 2 >= comparable,
        "{same} of {comparable} draft pairs match the MLX head"
    );
}
