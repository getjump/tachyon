//! The parts of the DFlash 2 draft that need no tensor library: its
//! `config.json`, the tensor names and shapes it must hold, the block
//! attention mask, and the selector's path choice over the transition scores.
//! `dflash` (MLX) and the libtorch backend both read this file.

use std::path::Path;

use serde::Deserialize;
use tachyon_core::Error;

use super::config::Qwen4Config;

type R<T> = Result<T, Error>;

#[derive(Deserialize)]
struct RawConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RawRope>,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    use_sliding_window: Option<bool>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    use_gemma_norm: Option<bool>,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    rope_is_neox_style: Option<bool>,
    #[serde(default)]
    has_embed_tokens: Option<bool>,
    dflash_config: RawDflash,
}

#[derive(Deserialize)]
struct RawRope {
    #[serde(default)]
    rope_theta: Option<f64>,
}

#[derive(Deserialize)]
struct RawDflash {
    block_size: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default)]
    selector_top_k: Option<usize>,
    #[serde(default)]
    output_multiplier: Option<f64>,
    #[serde(default)]
    final_logit_softcapping: Option<f64>,
    #[serde(default)]
    attention_sink_bias: Option<bool>,
    #[serde(default)]
    attention_value_scale: Option<f64>,
    #[serde(default)]
    projector_type: Option<String>,
    #[serde(default)]
    target_hidden_reduction: Option<String>,
    #[serde(default)]
    num_target_layers: Option<usize>,
}

/// The draft's shape, read from its `config.json` and checked against the
/// target.
#[derive(Clone, Debug)]
pub struct DflashConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    /// Rows a block drafts, the anchor included.
    pub block: usize,
    /// Target layer ids whose rows the context reads (each read at the next
    /// layer's mixer input).
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
    pub causal: bool,
    /// Sliding window of every layer; `None` attends to the whole context.
    pub window: Option<usize>,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub top_k: usize,
    pub output_multiplier: f32,
}

/// What the draft checks against its target.
#[derive(Clone, Copy, Debug)]
pub struct TargetDims {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
}

impl From<&Qwen4Config> for TargetDims {
    fn from(c: &Qwen4Config) -> Self {
        Self {
            hidden: c.hidden,
            vocab: c.vocab,
            layers: c.n_layers,
        }
    }
}

impl From<&crate::muse_glimmer::config::GlimmerConfig> for TargetDims {
    fn from(c: &crate::muse_glimmer::config::GlimmerConfig) -> Self {
        Self {
            hidden: c.hidden,
            vocab: c.vocab,
            layers: c.layers,
        }
    }
}

impl DflashConfig {
    pub fn from_dir(dir: &Path, target: impl Into<TargetDims>) -> R<Self> {
        let target = target.into();
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let raw: RawConfig = serde_json::from_str(&text)
            .map_err(|e| Error::InvalidConfig(format!("{}: {e}", path.display())))?;
        let d = &raw.dflash_config;
        let refuse = |what: &str| Err(Error::InvalidConfig(format!("DFlash draft: {what}")));
        if raw.hidden_size != target.hidden {
            return refuse(&format!(
                "hidden {} differs from the target's {}",
                raw.hidden_size, target.hidden
            ));
        }
        if raw.vocab_size != target.vocab {
            return refuse(&format!(
                "vocabulary {} differs from the target's {}",
                raw.vocab_size, target.vocab
            ));
        }
        if raw.has_embed_tokens == Some(true) {
            return refuse("a draft with its own token table is not supported");
        }
        if raw.use_gemma_norm == Some(true) || raw.attention_bias == Some(true) {
            return refuse("gemma norms and attention biases are not supported");
        }
        if raw.rope_is_neox_style == Some(false)
            || raw.partial_rotary_factor.is_some_and(|f| f != 1.0)
        {
            return refuse("only full neox RoPE is supported");
        }
        if raw.hidden_act.as_deref().is_some_and(|a| a != "silu") {
            return refuse("only the silu MLP is supported");
        }
        if d.final_logit_softcapping.is_some()
            || d.attention_sink_bias == Some(true)
            || d.attention_value_scale.is_some()
            || d.projector_type.is_some()
        {
            return refuse(
                "softcap, attention sinks, value scale and projectors are not supported",
            );
        }
        if d.target_hidden_reduction
            .as_deref()
            .is_some_and(|r| r != "next_layer_mix")
        {
            return refuse(&format!(
                "target_hidden_reduction {:?}: a Qwen4 target gives next_layer_mix",
                d.target_hidden_reduction
            ));
        }
        if d.num_target_layers.is_some_and(|n| n != target.layers) {
            return refuse("num_target_layers differs from the target");
        }
        if d.target_layer_ids.is_empty()
            || d.target_layer_ids.iter().any(|&id| id + 1 >= target.layers)
        {
            return refuse("every target layer id needs a next layer to read");
        }
        if d.mask_token_id as usize >= target.vocab {
            return refuse("mask token outside the vocabulary");
        }
        let (Some(rank), Some(top_k)) = (d.selector_rank, d.selector_top_k) else {
            return refuse("no candidate selector (selector_rank, selector_top_k)");
        };
        let taps = d.conv_kernel_size.unwrap_or(0);
        let group = d.conv_group_size.unwrap_or(16);
        if taps == 0 || !raw.hidden_size.is_multiple_of(group) {
            return refuse("the grouped convolution needs taps and a group dividing hidden");
        }
        if d.block_size < 2 {
            return refuse("a block needs the anchor and one proposal");
        }
        let Some(rope_theta) = raw
            .rope_theta
            .or_else(|| raw.rope_parameters.as_ref().and_then(|r| r.rope_theta))
        else {
            return refuse("no rope_theta (nor rope_parameters.rope_theta)");
        };
        let sliding = raw.use_sliding_window.unwrap_or(false)
            && raw
                .layer_types
                .as_ref()
                .is_none_or(|t| t.iter().all(|l| l == "sliding_attention"));
        Ok(Self {
            hidden: raw.hidden_size,
            intermediate: raw.intermediate_size,
            layers: raw.num_hidden_layers,
            heads: raw.num_attention_heads,
            kv_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            eps: raw.rms_norm_eps,
            rope_theta: rope_theta as f32,
            block: d.block_size,
            target_layers: d.target_layer_ids.clone(),
            mask_token: d.mask_token_id,
            causal: raw.is_causal.unwrap_or(false),
            window: if sliding { raw.sliding_window } else { None },
            conv_taps: taps,
            conv_group: group,
            selector_rank: rank,
            top_k,
            output_multiplier: d.output_multiplier.unwrap_or(1.0) as f32,
        })
    }

    /// The target layers whose mixer input the context reads: each id + 1.
    pub fn capture_layers(&self) -> Vec<usize> {
        self.target_layers.iter().map(|&id| id + 1).collect()
    }
}

/// Which keys each block row sees, row-major `[block][held + block]`: the
/// context positions `start .. len` then the block `len .. len + block`.
/// Context is causal by position, the block causal when `cfg.causal` (else
/// every block row sees the whole block), all of it inside the sliding
/// window (`q - k < window`).
pub fn block_mask(cfg: &DflashConfig, len: usize, start: usize) -> Vec<bool> {
    let s = cfg.block;
    let held = len - start;
    let total = held + s;
    let mut m = Vec::with_capacity(s * total);
    for i in 0..s {
        let q = len + i;
        for j in 0..total {
            let k = if j < held {
                start + j
            } else {
                len + (j - held)
            };
            let visible = if j < held || cfg.causal { k <= q } else { true };
            let in_window = cfg.window.is_none_or(|w| q < k + w);
            m.push(visible && in_window);
        }
    }
    m
}

/// Every tensor the draft reads, with its shape (`config.json` decides the
/// numbers; `vocab` is the target's). The checkpoint must hold exactly these.
pub fn expected_tensors(cfg: &DflashConfig, vocab: usize) -> Vec<(String, Vec<usize>)> {
    let (d, i) = (cfg.hidden, cfg.intermediate);
    let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
    let groups = cfg.hidden / cfg.conv_group;
    let mut out = vec![
        (
            "fc.weight".to_string(),
            vec![d, cfg.target_layers.len() * d],
        ),
        ("hidden_norm.weight".into(), vec![d]),
        ("norm.weight".into(), vec![d]),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![cfg.selector_rank, d],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![vocab, cfg.selector_rank],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![vocab, cfg.selector_rank],
        ),
    ];
    for l in 0..cfg.layers {
        let n = |s: &str| format!("layers.{l}.{s}");
        out.extend([
            (n("input_layernorm.weight"), vec![d]),
            (n("post_attention_layernorm.weight"), vec![d]),
            (n("self_attn.q_proj.weight"), vec![q, d]),
            (n("self_attn.k_proj.weight"), vec![kv, d]),
            (n("self_attn.v_proj.weight"), vec![kv, d]),
            (n("self_attn.o_proj.weight"), vec![d, q]),
            (n("self_attn.q_norm.weight"), vec![cfg.head_dim]),
            (n("self_attn.k_norm.weight"), vec![cfg.head_dim]),
            (n("mlp.gate_proj.weight"), vec![i, d]),
            (n("mlp.up_proj.weight"), vec![i, d]),
            (n("mlp.down_proj.weight"), vec![d, i]),
        ]);
        for conv in ["attention_conv", "mlp_conv"] {
            out.push((n(&format!("{conv}.base_kernel")), vec![2, cfg.conv_taps, d]));
            out.push((
                n(&format!("{conv}.kernel_projection.weight")),
                vec![2 * cfg.conv_taps * groups, d],
            ));
        }
    }
    out
}

/// Per slot, the softmax probability of the picked candidate among the slot's
/// top-k candidates, given the previous slot's pick: `scores` is
/// `[slots][k (previous pick)][k]` as in [`walk_path`]. The confidence cuts
/// of the DFlash round policy read it.
pub fn pick_confidence(scores: &[f32], picks: &[usize], slots: usize, k: usize) -> Vec<f32> {
    let mut prev = 0usize;
    (0..slots)
        .map(|e| {
            let base = e * k * k + prev * k;
            let row = &scores[base..base + k];
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - top).exp()).sum();
            prev = picks[e];
            (row[prev] - top).exp() / sum
        })
        .collect()
}

fn argmax_f32(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Candidate index per slot of the greedy walk over `scores`
/// `[slots][k (previous pick)][k]` (slot 0's rows are all the anchor's):
/// the greedy path selection SGLang documents for DFlash candidates.
pub fn walk_path(scores: &[f32], slots: usize, k: usize) -> Vec<usize> {
    let mut picks = Vec::with_capacity(slots);
    let mut prev = 0usize;
    for e in 0..slots {
        let base = e * k * k + prev * k;
        prev = argmax_f32(&scores[base..base + k]);
        picks.push(prev);
    }
    picks
}

/// Candidate index per slot of the path with the largest summed score
/// (slot 0 scored from the anchor row), ties to the lower index.
pub fn dp_path(scores: &[f32], slots: usize, k: usize) -> Vec<usize> {
    let mut best: Vec<f32> = scores[..k].to_vec();
    let mut from = vec![vec![0usize; k]; slots];
    for e in 1..slots {
        let mut next = vec![f32::NEG_INFINITY; k];
        for c in 0..k {
            for p in 0..k {
                let v = best[p] + scores[e * k * k + p * k + c];
                if v > next[c] {
                    next[c] = v;
                    from[e][c] = p;
                }
            }
        }
        best = next;
    }
    let mut at = argmax_f32(&best);
    let mut picks = vec![0usize; slots];
    for e in (0..slots).rev() {
        picks[e] = at;
        at = from[e][at];
    }
    picks
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn mask_is_causal_in_block_and_windowed() {
        let cfg = DflashConfig {
            hidden: 32,
            intermediate: 64,
            layers: 0,
            heads: 2,
            kv_heads: 1,
            head_dim: 16,
            eps: 1e-6,
            rope_theta: 1e4,
            block: 3,
            target_layers: vec![1],
            mask_token: 0,
            causal: true,
            window: Some(4),
            conv_taps: 2,
            conv_group: 16,
            selector_rank: 4,
            top_k: 2,
            output_multiplier: 1.0,
        };
        let rows = |len: usize, start: usize, cfg: &DflashConfig| -> Vec<String> {
            let m = block_mask(cfg, len, start);
            let total = len - start + cfg.block;
            m.chunks(total)
                .map(|r| r.iter().map(|&b| if b { '1' } else { '0' }).collect())
                .collect()
        };
        // Context positions 1..4, block 5..7; window 4 (q - k < 4).
        assert_eq!(rows(5, 1, &cfg), vec!["0111100", "0011110", "0001111"]);
        let mut open = cfg.clone();
        open.causal = false;
        open.window = None;
        assert_eq!(rows(2, 0, &open), vec!["11111", "11111", "11111"]);
    }
    pub(crate) fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    pub(crate) const DIR: &str = ".cache/qwen4-35b-dflash2";
    pub(crate) const DIMS: TargetDims = TargetDims {
        hidden: 2048,
        vocab: 248320,
        layers: 40,
    };

    pub(crate) fn draft_dir() -> Option<std::path::PathBuf> {
        let dir = std::path::PathBuf::from(std::env::var_os("HOME")?).join(DIR);
        dir.join("model.safetensors").is_file().then_some(dir)
    }

    #[test]
    fn pick_confidence_is_the_softmax_of_the_row_after_the_previous_pick() {
        let (slots, k) = (2, 3);
        let mut scores = vec![0.0f32; slots * k * k];
        scores[..k].copy_from_slice(&[2.0, 0.0, 0.0]);
        scores[k * k + 2 * k..k * k + 3 * k].copy_from_slice(&[0.0, 5.0, 5.0]);
        let conf = pick_confidence(&scores, &[0, 1], slots, k);
        let z = 2.0f32.exp() + 2.0;
        assert!((conf[0] - 2.0f32.exp() / z).abs() < 1e-6);
        assert!((conf[1] - 1.0 / 3.0).abs() < 1e-6);
        let conf = pick_confidence(&scores, &[2, 1], slots, k);
        let z = 1.0 + 2.0 * 5.0f32.exp();
        assert!((conf[1] - 5.0f32.exp() / z).abs() < 1e-6);
    }

    #[test]
    fn selector_paths_match_brute_force() {
        for seed in 0..40u64 {
            let (slots, k) = (4usize, 3usize);
            let mut r = rng(seed + 1);
            // Integer-valued scores: no float ties between different paths.
            let scores: Vec<f32> = (0..slots * k * k).map(|_| (r() * 8.0).round()).collect();
            let at = |e: usize, p: usize, c: usize| scores[e * k * k + p * k + c];
            let total = |path: &[usize]| -> f32 {
                let mut t = at(0, 0, path[0]);
                for e in 1..slots {
                    t += at(e, path[e - 1], path[e]);
                }
                t
            };
            let mut best = f32::NEG_INFINITY;
            let mut path = vec![0usize; slots];
            for code in 0..k.pow(slots as u32) {
                let p: Vec<usize> = (0..slots).map(|e| code / k.pow(e as u32) % k).collect();
                best = best.max(total(&p));
                path = p;
            }
            let _ = path;
            let dp = dp_path(&scores, slots, k);
            assert_eq!(total(&dp), best, "seed {seed}: dp {dp:?}");
            // The walk is greedy: each pick is the best successor of the last.
            let walk = walk_path(&scores, slots, k);
            let mut prev = 0;
            for (e, &pick) in walk.iter().enumerate() {
                let row: Vec<f32> = (0..k).map(|c| at(e, prev, c)).collect();
                assert!(row.iter().all(|&v| v <= row[pick]));
                assert_eq!(pick, row.iter().position(|&v| v == row[pick]).unwrap());
                prev = pick;
            }
            assert!(total(&walk) <= best);
        }
    }

    #[test]
    fn config_and_tensor_header_match_checkpoint() {
        let Some(dir) = draft_dir() else {
            eprintln!("skipped: no draft in ~/{DIR}");
            return;
        };
        let cfg = DflashConfig::from_dir(&dir, DIMS).unwrap();
        assert_eq!(cfg.block, 8);
        assert_eq!(cfg.target_layers, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.capture_layers(), vec![20, 24, 28, 32, 36]);
        assert!(cfg.causal);
        assert_eq!(cfg.window, Some(2048));
        assert_eq!(
            (cfg.conv_taps, cfg.conv_group, cfg.top_k, cfg.selector_rank),
            (2, 16, 16, 256)
        );
        assert_eq!(cfg.mask_token, 248077);
        let mut f = std::fs::File::open(dir.join("model.safetensors")).unwrap();
        let mut len = [0u8; 8];
        std::io::Read::read_exact(&mut f, &mut len).unwrap();
        let mut head = vec![0u8; u64::from_le_bytes(len) as usize];
        std::io::Read::read_exact(&mut f, &mut head).unwrap();
        let header: serde_json::Value = serde_json::from_slice(&head).unwrap();
        let mut seen = 0;
        for (name, shape) in expected_tensors(&cfg, DIMS.vocab) {
            let t = &header[&name];
            assert_eq!(t["dtype"], "BF16", "{name}");
            let got: Vec<usize> = t["shape"]
                .as_array()
                .unwrap_or_else(|| panic!("{name} not in the checkpoint"))
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(got, shape, "{name}");
            seen += 1;
        }
        assert_eq!(seen, 81);
        assert_eq!(header.as_object().unwrap().len() - 1, 81, "extra tensors");
    }

    const GLIMMER_DRAFT_CONFIG: &str = r#"{
      "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
      "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
      "vocab_size": 202048, "hidden_act": "silu", "attention_bias": false,
      "tie_word_embeddings": false, "is_causal": false, "num_target_layers": 52,
      "dflash_config": {"block_size": 16, "mask_token_id": 201818,
        "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2,
        "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
      "sliding_window": 2048, "use_sliding_window": true,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
        "sliding_attention", "sliding_attention"]
    }"#;

    pub(crate) const GLIMMER_DIMS: TargetDims = TargetDims {
        hidden: 6656,
        vocab: 202048,
        layers: 52,
    };

    fn glimmer_config() -> DflashConfig {
        let dir =
            std::env::temp_dir().join(format!("tachyon-glimmer-draft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), GLIMMER_DRAFT_CONFIG).unwrap();
        let cfg = DflashConfig::from_dir(&dir, GLIMMER_DIMS);
        std::fs::remove_dir_all(&dir).ok();
        cfg.unwrap()
    }

    #[test]
    fn glimmer_draft_config_is_read() {
        let cfg = glimmer_config();
        assert_eq!(
            (cfg.hidden, cfg.layers, cfg.heads, cfg.kv_heads),
            (6656, 5, 32, 8)
        );
        assert_eq!((cfg.block, cfg.mask_token, cfg.top_k), (16, 201818, 16));
        assert_eq!(cfg.rope_theta, 500000.0);
        assert_eq!(cfg.window, Some(2048));
        assert!(!cfg.causal);
        assert_eq!(cfg.output_multiplier, 1.0);
        assert_eq!(cfg.capture_layers(), vec![2, 14, 26, 38, 50]);
        let names = expected_tensors(&cfg, GLIMMER_DIMS.vocab);
        assert_eq!(names.len(), 81);
        let fc = names.iter().find(|(n, _)| n == "fc.weight").unwrap();
        assert_eq!(fc.1, vec![6656, 33280]);
    }

    #[test]
    fn glimmer_draft_refuses_a_smaller_target() {
        let dir =
            std::env::temp_dir().join(format!("tachyon-glimmer-small-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), GLIMMER_DRAFT_CONFIG).unwrap();
        let small = TargetDims {
            layers: 50,
            ..GLIMMER_DIMS
        };
        let err = DflashConfig::from_dir(&dir, small);
        std::fs::remove_dir_all(&dir).ok();
        assert!(err.is_err());
    }

    /// With `TACHYON_GLIMMER_DRAFT_DIR` naming a drafter directory whose
    /// `model.safetensors` (or `.part`) header is readable: every tensor of
    /// the expected list is there with its shape, and nothing else.
    #[test]
    fn glimmer_draft_header_matches_expected_tensors() {
        let Some(dir) = std::env::var_os("TACHYON_GLIMMER_DRAFT_DIR").map(std::path::PathBuf::from)
        else {
            eprintln!("skipped: TACHYON_GLIMMER_DRAFT_DIR is not set");
            return;
        };
        let file = ["model.safetensors", "model.safetensors.part"]
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.is_file())
            .expect("no safetensors file");
        let cfg = DflashConfig::from_dir(&dir, GLIMMER_DIMS).unwrap();
        let mut f = std::fs::File::open(file).unwrap();
        let mut len = [0u8; 8];
        std::io::Read::read_exact(&mut f, &mut len).unwrap();
        let mut head = vec![0u8; u64::from_le_bytes(len) as usize];
        std::io::Read::read_exact(&mut f, &mut head).unwrap();
        let header: serde_json::Value = serde_json::from_slice(&head).unwrap();
        for (name, shape) in expected_tensors(&cfg, GLIMMER_DIMS.vocab) {
            let t = &header[&name];
            assert_eq!(t["dtype"], "BF16", "{name}");
            let got: Vec<usize> = t["shape"]
                .as_array()
                .unwrap_or_else(|| panic!("{name} not in the checkpoint"))
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(got, shape, "{name}");
        }
        let extra = header
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| *k != "__metadata__")
            .count();
        assert_eq!(extra, 81, "extra tensors");
    }
}
