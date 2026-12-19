//! Rounds over a fake target (a next-token function over the last tokens,
//! embedded as rows of a fixed table) and a tiny random-weight draft.

use std::cell::Cell;
use std::path::PathBuf;

use tachyon_model::qwen4::dflash_plan::{TargetDims, expected_tensors};
use tachyon_model::qwen4::{Dflash, DflashConfig, DflashLoad};

use super::*;
use crate::dflash_rounds::CopyConfig;

const V: usize = 64;
const D: usize = 32;

fn lcg(seed: u64) -> impl FnMut() -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn bf16(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

/// A drafter directory for the fake target: 2 layers, block 4, window 8.
fn tiny_draft_dir(tag: &str) -> PathBuf {
    draft_dir_for(tag, dims(), 2, 16, "[1, 3]")
}

fn draft_dir_for(tag: &str, dims: TargetDims, heads: usize, head_dim: usize, ids: &str) -> PathBuf {
    let (d, v) = (dims.hidden, dims.vocab);
    let dir = std::env::temp_dir().join(format!(
        "tachyon-glimmer-dflash-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let tl = dims.layers;
    let config = format!(
        r#"{{"hidden_size": {d}, "vocab_size": {v}, "num_hidden_layers": 2,
        "intermediate_size": 64, "rms_norm_eps": 1e-5, "num_attention_heads": {heads},
        "num_key_value_heads": 1, "head_dim": {head_dim},
        "rope_parameters": {{"rope_theta": 500000.0}}, "is_causal": false,
        "sliding_window": 8, "use_sliding_window": true,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "num_target_layers": {tl},
        "dflash_config": {{"block_size": 4, "mask_token_id": 3,
        "target_layer_ids": {ids}, "conv_kernel_size": 2, "conv_group_size": 16,
        "selector_rank": 4, "selector_top_k": 3}}}}"#
    );
    std::fs::write(dir.join("config.json"), config).unwrap();
    let cfg = DflashConfig::from_dir(&dir, dims).unwrap();
    let mut rng = lcg(7);
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape) in expected_tensors(&cfg, v) {
        let n: usize = shape.iter().product();
        let start = data.len();
        let norm = name.ends_with("norm.weight");
        for _ in 0..n {
            data.extend_from_slice(&bf16(if norm { 1.0 } else { rng() * 0.2 }));
        }
        header.insert(
            name,
            serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let head = serde_json::to_vec(&header).unwrap();
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&head);
    file.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    dir
}

fn dims() -> TargetDims {
    TargetDims {
        hidden: D,
        vocab: V,
        layers: 6,
    }
}

fn draft(tag: &str) -> Dflash {
    let dir = tiny_draft_dir(tag);
    let opts = DflashLoad {
        bits: None,
        mask_row: None,
    };
    let d = Dflash::load_with(&dir, dims(), &opts).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    d
}

struct FakeCache {
    toks: Vec<u32>,
}

impl GlimmerCache for FakeCache {
    fn positions(&self) -> usize {
        self.toks.len()
    }

    fn truncate(&mut self, len: usize) -> R<()> {
        self.toks.truncate(len);
        Ok(())
    }
}

/// Next token = a function of the last 3 tokens (so a wrong rollback changes
/// the output). With `flaky`, a multi-row forward gets rows at positions
/// divisible by 5 wrong, as a batched kernel rounding differently would.
struct FakeModel {
    table: Vec<f32>,
    flaky: bool,
    rows_per_forward: Cell<usize>,
    cyclic: bool,
}

impl FakeModel {
    fn new(flaky: bool, cyclic: bool) -> Self {
        let mut rng = lcg(11);
        Self {
            table: (0..V * D).map(|_| rng() * 3.0).collect(),
            flaky,
            rows_per_forward: Cell::new(0),
            cyclic,
        }
    }

    fn next(&self, hist: &[u32]) -> u32 {
        let t = |k: usize| hist.get(hist.len().wrapping_sub(k)).copied().unwrap_or(0) as usize;
        if self.cyclic {
            return ((t(1) * 7 + 3) % 17 + 20) as u32;
        }
        ((t(1) * 5 + t(2) * 3 + t(3) + 1) % V) as u32
    }

    fn rows(&self, toks: &[u32]) -> MlxArray {
        let mut v = Vec::with_capacity(toks.len() * D);
        for &t in toks {
            v.extend_from_slice(&self.table[t as usize * D..(t as usize + 1) * D]);
        }
        MlxArray::from_f32(&[1, toks.len(), D], &v).unwrap()
    }
}

impl GlimmerModel for FakeModel {
    type Cache = FakeCache;

    fn new_cache(&self) -> FakeCache {
        FakeCache { toks: Vec::new() }
    }

    fn forward(
        &self,
        ids: &[u32],
        cache: &mut FakeCache,
        capture: &[usize],
    ) -> R<(MlxArray, Option<MlxArray>)> {
        self.rows_per_forward.set(ids.len());
        let base = cache.toks.len();
        cache.toks.extend_from_slice(ids);
        let outs: Vec<u32> = (0..ids.len())
            .map(|i| {
                let t = self.next(&cache.toks[..base + i + 1]);
                if self.flaky && ids.len() > 1 && (base + i).is_multiple_of(5) {
                    (t + 1) % V as u32
                } else {
                    t
                }
            })
            .collect();
        let aux = (!capture.is_empty()).then(|| {
            let parts: Vec<MlxArray> = capture.iter().map(|_| self.rows(ids)).collect();
            concat_rows(&parts, 2).unwrap()
        });
        Ok((self.rows(&outs), aux))
    }

    fn head(&self, h: &MlxArray) -> R<MlxArray> {
        let t = MlxArray::from_f32(&[D, V], &{
            let mut m = vec![0.0; D * V];
            for v in 0..V {
                for d in 0..D {
                    m[d * V + v] = self.table[v * D + d];
                }
            }
            m
        })?;
        h.matmul(&t)
    }

    fn vocab(&self) -> usize {
        V
    }

    fn embed(&self, ids: &[u32]) -> R<MlxArray> {
        Ok(self.rows(ids))
    }

    fn draft_head(&self, h: &MlxArray) -> R<MlxArray> {
        self.head(h)
    }
}

fn plain(model: &FakeModel, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut cache = model.new_cache();
    let (h, _) = model.forward(prompt, &mut cache, &[]).unwrap();
    let mut next = argmax_rows(&model.head(&h).unwrap())
        .unwrap()
        .pop()
        .unwrap();
    let mut out = vec![next];
    while out.len() < n {
        let (h, _) = model.forward(&[next], &mut cache, &[]).unwrap();
        next = argmax_rows(&model.head(&h).unwrap()).unwrap()[0];
        out.push(next);
    }
    out
}

fn speculate(model: &FakeModel, rounds: &mut GlimmerRounds, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut cache = model.new_cache();
    let first = rounds.prefill(model, &mut cache, prompt, 5, None).unwrap();
    let mut out = vec![first];
    while out.len() < n {
        let next = *out.last().unwrap();
        let emitted = rounds.round(model, &mut cache, next).unwrap();
        out.extend(emitted);
        assert_eq!(
            cache.positions(),
            prompt.len() + out.len() - 1,
            "cache holds next and all emitted but the last"
        );
    }
    out.truncate(n);
    out
}

fn policy(width: usize, copy: bool, giveup: bool) -> PolicyConfig {
    let mut cfg = PolicyConfig::fixed(width);
    if copy {
        cfg.copy = Some(CopyConfig::order(2));
    }
    if giveup {
        cfg.giveup = Some(crate::dflash_rounds::GiveUp::default());
    }
    cfg
}

const PROMPT: [u32; 9] = [5, 9, 9, 2, 40, 41, 2, 40, 41];

#[test]
fn exact_rounds_equal_plain_decoding_with_a_draft() {
    for cyclic in [false, true] {
        let model = FakeModel::new(true, cyclic);
        let want = plain(&FakeModel::new(true, cyclic), &PROMPT, 120);
        let mut rounds =
            GlimmerRounds::with_policy(Some(draft("a")), policy(4, false, true), Verifier::Exact);
        assert_eq!(
            speculate(&model, &mut rounds, &PROMPT, 120),
            want,
            "cyclic {cyclic}"
        );
    }
}

#[test]
fn exact_rounds_equal_plain_decoding_with_copy_and_draft() {
    let model = FakeModel::new(true, true);
    let want = plain(&model, &PROMPT, 150);
    let mut rounds =
        GlimmerRounds::with_policy(Some(draft("b")), policy(4, true, true), Verifier::Exact);
    assert_eq!(speculate(&model, &mut rounds, &PROMPT, 150), want);
    assert!(rounds.counters().copy_rounds > 0, "{:?}", rounds.counters());
}

#[test]
fn copy_without_a_draft_accepts_repeated_text_and_matches_plain() {
    for cyclic in [false, true] {
        let model = FakeModel::new(true, cyclic);
        let want = plain(&model, &PROMPT, 150);
        let mut rounds = GlimmerRounds::with_policy(None, policy(8, true, false), Verifier::Exact);
        assert!(!rounds.has_draft());
        assert_eq!(
            speculate(&model, &mut rounds, &PROMPT, 150),
            want,
            "cyclic {cyclic}"
        );
        if cyclic {
            let c = rounds.counters();
            assert!(c.copy_accepted > 0, "{c:?}");
        }
    }
}

#[test]
fn batched_rounds_keep_the_cache_consistent_and_may_differ() {
    let model = FakeModel::new(true, false);
    let mut rounds =
        GlimmerRounds::with_policy(Some(draft("c")), policy(4, false, false), Verifier::Batched);
    let out = speculate(&model, &mut rounds, &PROMPT, 100);
    assert_eq!(out.len(), 100);
    let exact = plain(&model, &PROMPT, 100);
    assert_ne!(
        out, exact,
        "the fake's batched rows are wrong at some positions"
    );
}

#[test]
fn exact_mode_runs_one_row_forwards_and_stops_after_a_mismatch() {
    let model = FakeModel::new(false, false);
    let mut cache = model.new_cache();
    let _ = model.forward(&PROMPT, &mut cache, &[]).unwrap();
    let before = cache.positions();
    let mut last = None;
    let mut target = GlimmerTarget {
        model: &model,
        cache: &mut cache,
        capture: &[],
        mode: Verifier::Exact,
        last: &mut last,
    };
    let right = model.next(&[PROMPT.as_slice(), &[7]].concat());
    let (greedy, _) = target.verify(&[7, (right + 1) % V as u32, 1, 2]).unwrap();
    assert_eq!(greedy[0], right);
    assert_eq!(&greedy[2..], &[NOT_RUN, NOT_RUN]);
    assert_eq!(model.rows_per_forward.get(), 1);
    target.keep(1).unwrap();
    assert_eq!(cache.positions(), before + 1);
}

#[test]
fn verifier_reads_the_switch() {
    let get = |v: &'static str| move |k: &str| (k == "TACHYON_VERIFY_EXACT").then(|| v.to_string());
    assert_eq!(Verifier::from_lookup(&get("0")), Verifier::Batched);
    assert_eq!(Verifier::from_lookup(&get("1")), Verifier::Exact);
    assert_eq!(Verifier::from_lookup(&|_| None), Verifier::Exact);
}

#[test]
fn settle_rolls_back_the_last_round() {
    let model = FakeModel::new(false, true);
    let mut rounds = GlimmerRounds::with_policy(None, policy(8, true, false), Verifier::Exact);
    let mut cache = model.new_cache();
    let first = rounds
        .prefill(&model, &mut cache, &PROMPT, 4, None)
        .unwrap();
    let mut next = first;
    for _ in 0..6 {
        let e = rounds.round(&model, &mut cache, next).unwrap();
        next = *e.last().unwrap();
    }
    let len = cache.positions();
    rounds.settle(&mut cache, 1).unwrap();
    assert!(cache.positions() <= len);
}

mod tiny_model {
    use tachyon_model::muse_glimmer::cache::Cache;
    use tachyon_model::muse_glimmer::fixture::{tiny_config, write_tiny_gguf};
    use tachyon_model::muse_glimmer::model::Model;

    use super::*;

    fn load() -> (Model, PathBuf) {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tachyon-glimmer-tiny-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_tiny_gguf(&dir, 3).unwrap();
        (Model::load(&path).unwrap(), dir)
    }

    fn plain(model: &Model, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut cache: Cache = GlimmerModel::new_cache(model);
        let (h, _) = GlimmerModel::forward(model, prompt, &mut cache, &[]).unwrap();
        let rows = h.shape()[1] as i32;
        let d = h.shape()[2] as i32;
        let row = h
            .slice(&[0, rows - 1, 0], &[1, rows, d], &[1, 1, 1])
            .unwrap();
        let mut next = argmax_rows(&model.head(&row).unwrap()).unwrap()[0];
        let mut out = vec![next];
        while out.len() < n {
            let (h, _) = GlimmerModel::forward(model, &[next], &mut cache, &[]).unwrap();
            next = argmax_rows(&model.head(&h).unwrap()).unwrap()[0];
            out.push(next);
        }
        out
    }

    fn speculate(model: &Model, rounds: &mut GlimmerRounds, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut cache = GlimmerModel::new_cache(model);
        let mut out = vec![rounds.prefill(model, &mut cache, prompt, 7, None).unwrap()];
        while out.len() < n {
            let next = *out.last().unwrap();
            out.extend(rounds.round(model, &mut cache, next).unwrap());
        }
        out.truncate(n);
        out
    }

    /// 1300 tokens run the sliding layers' ring (1048 slots) past a wrap, so
    /// verifications near and after it roll back over overwritten slots.
    #[test]
    fn rounds_on_the_real_graph_equal_plain_decoding_after_the_ring_wraps() {
        let (model, dir) = load();
        let cfg = tiny_config();
        let dims = TargetDims {
            hidden: cfg.hidden,
            vocab: cfg.vocab,
            layers: cfg.layers,
        };
        let prompt: Vec<u32> = (0..23).map(|i| (i * 5 + 4) % 29 + 3).collect();
        let n = 1300;
        let want = plain(&model, &prompt, n);
        let ddir = draft_dir_for("tiny", dims, 2, 128, "[0, 2]");
        let opts = DflashLoad {
            bits: None,
            mask_row: None,
        };
        let draft = Dflash::load_with(&ddir, dims, &opts).unwrap();
        std::fs::remove_dir_all(&ddir).ok();
        let mut with_draft =
            GlimmerRounds::with_policy(Some(draft), policy(4, true, false), Verifier::Exact);
        assert_eq!(
            speculate(&model, &mut with_draft, &prompt, n),
            want,
            "dflash + copy"
        );
        let mut copy_only =
            GlimmerRounds::with_policy(None, policy(8, true, false), Verifier::Exact);
        assert_eq!(
            speculate(&model, &mut copy_only, &prompt, n),
            want,
            "copy only"
        );
        eprintln!("{:?} / {:?}", with_draft.counters(), copy_only.counters());
        std::fs::remove_dir_all(dir).ok();
    }

    fn mem(label: &str) {
        let m = tachyon_mlx::memory();
        eprintln!(
            "{label}: active {:.1} MB, cache {:.1} MB, peak {:.1} MB",
            m.active as f64 / 1e6,
            m.cache as f64 / 1e6,
            m.peak as f64 / 1e6
        );
    }

    /// Memory after a long prefill, plain and drafted, then 40 decoded tokens.
    #[test]
    fn memory_after_a_long_prefill() {
        use crate::glimmer::GlimmerGraph;
        use crate::worker::DecodeGraph;
        let (model, dir) = load();
        let cfg = tiny_config();
        let dims = TargetDims {
            hidden: cfg.hidden,
            vocab: cfg.vocab,
            layers: cfg.layers,
        };
        let ddir = draft_dir_for("mem", dims, 2, 128, "[0, 2]");
        let opts = DflashLoad {
            bits: None,
            mask_row: None,
        };
        let mut graph = GlimmerGraph::with_model(model).unwrap();
        let prompt: Vec<u32> = (0..3000).map(|i| (i * 7 + 3) % 29 + 3).collect();
        tachyon_mlx::memory_reset_peak();
        mem("start");
        for drafted in [false, true] {
            let rounds = drafted.then(|| {
                let draft = Dflash::load_with(&ddir, dims, &opts).unwrap();
                GlimmerRounds::with_policy(Some(draft), policy(4, false, false), Verifier::Batched)
            });
            graph.set_rounds(rounds);
            graph.reset();
            let mut next = graph.prefill_token(&prompt).unwrap();
            mem(&format!("drafted {drafted}: after prefill"));
            for _ in 0..40 {
                next = graph.decode_token(next).unwrap();
            }
            mem(&format!("drafted {drafted}: after 40 tokens"));
        }
        std::fs::remove_dir_all(&ddir).ok();
        std::fs::remove_dir_all(dir).ok();
    }
}
