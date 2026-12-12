//! Qwen4 text config: the core [`ModelConfig`] plus the PLE / n-gram / indexer
//! fields the core config does not carry.
//!
//! The n-gram hash tables are sized from `ngram_vocab_size_base` and the
//! splitmix64 multiplier seed exactly as the Python reference builds them; they
//! are reconstructed here, not read from the checkpoint.

use std::path::Path;

use serde_json::Value;
use tachyon_core::config::{LayerType, LinearAttnConfig, ModelConfig};
use tachyon_core::{Error, QuantSpec};

/// splitmix64 and n-gram hash constants, as in the reference.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

/// Gated norm activation for `RMSNormGated`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputGate {
    Sigmoid,
    Silu,
}

/// Per-head n-gram hash table geometry and multipliers.
#[derive(Clone, Debug)]
pub struct NgramConfig {
    /// `ngram_size`: the hash of the (s+1)-gram is used at step `s`.
    pub size: usize,
    pub heads_per_ngram: usize,
    /// `(size - 1) * heads_per_ngram`.
    pub heads: usize,
    pub head_dim: usize,
    /// Rows of each head's table, in head order.
    pub vocab_sizes: Vec<usize>,
    /// Row offset of each head inside the merged table.
    pub offsets: Vec<usize>,
    /// One odd multiplier per n-gram position.
    pub multipliers: Vec<i64>,
    pub eos: u32,
}

impl NgramConfig {
    /// `total` rows of the merged table.
    pub fn rows(&self) -> usize {
        self.vocab_sizes.iter().sum()
    }

    fn build(
        vocab_size: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        vocab_base: usize,
        seed: u64,
        ple_index: usize,
        eos: u32,
    ) -> Self {
        let heads = ngram_size.saturating_sub(1) * heads_per_ngram;
        let head_dim_base = 0; // filled by the caller from ple_embed_dim
        let _ = head_dim_base;
        let mut vocab_sizes = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        let mut total = 0usize;
        for h in 0..heads {
            let g = ple_index * heads + h;
            let size = nth_prime_after(vocab_base.saturating_sub(1), g + 1);
            vocab_sizes.push(size);
            offsets.push(total);
            total += size;
        }
        let multipliers =
            ngram_multipliers(vocab_size, ngram_size, seed + PRIME_1 * ple_index as u64);
        Self {
            size: ngram_size,
            heads_per_ngram,
            heads,
            head_dim: 0,
            vocab_sizes,
            offsets,
            multipliers,
            eos,
        }
    }
}

/// One PLE site.
#[derive(Clone, Debug)]
pub struct PleConfig {
    /// 0-based layer index.
    pub layer: usize,
    pub conv_kernel: usize,
    /// State length of the dilated short conv: `(k-1) * ngram_size`.
    pub state_len: usize,
    pub ngram: NgramConfig,
}

/// Text config, flattened from `text_config`, plus the extras.
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_hidden: usize,
    pub shared_hidden: usize,
    pub hc: usize,
    pub lowrank: usize,
    pub ple_dim: usize,
    pub layer_types: Vec<LayerType>,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub linear: LinearAttnConfig,
    pub output_gate: OutputGate,
    pub tie_word_embeddings: bool,
    pub quant: QuantSpec,
    pub ple: Vec<PleConfig>,
    /// Key budget of the indexer: past it the reference reads picked keys only.
    pub indexer_budget: usize,
    /// `QSAIndexer`: query heads, head width, the key heads (one) and the
    /// number of tokens pooled into one block key.
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_compress_ratio: usize,
    pub eos: u32,
}

impl Qwen4Config {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, Error> {
        let text = std::fs::read_to_string(dir.as_ref().join("config.json"))
            .map_err(|e| Error::Io(format!("config.json: {e}")))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, Error> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| Error::InvalidConfig(format!("json: {e}")))?;
        let base = ModelConfig::from_value(&root)?;
        let text_cfg = root.get("text_config").unwrap_or(&root);

        let quant = base
            .quantization
            .clone()
            .ok_or_else(|| Error::InvalidConfig("no quantization spec".into()))?;
        let ngram_size = usize_field(text_cfg, "ngram_size", 0)?;
        if ngram_size < 2 {
            return Err(Error::InvalidConfig(format!(
                "ngram_size {ngram_size} must be at least 2"
            )));
        }
        let heads_per_ngram = usize_field(text_cfg, "heads_per_ngram", 8)?;
        let vocab_base = usize_field(text_cfg, "ngram_vocab_size_base", 10_000_000)?;
        let seed = usize_field(text_cfg, "seed", 1234)? as u64;
        let conv_kernel = usize_field(text_cfg, "ple_conv_kernel_size", 4)?;
        let indexer_budget = usize_field(text_cfg, "indexer_budget", 2048)?;
        let indexer_n_heads = usize_field(text_cfg, "indexer_n_heads", 4)?;
        let indexer_head_dim = usize_field(text_cfg, "indexer_head_dim", 128)?;
        let indexer_kv_heads = usize_field(text_cfg, "indexer_kv_heads", 1)?;
        let indexer_compress_ratio = usize_field(text_cfg, "indexer_compress_ratio", 4)?;
        if indexer_compress_ratio == 0 || indexer_budget < indexer_compress_ratio {
            return Err(Error::InvalidConfig(format!(
                "indexer budget {indexer_budget} and compress ratio {indexer_compress_ratio}"
            )));
        }
        let eos = eos_id(text_cfg)?;

        let output_gate = match base.output_gate_type.as_deref() {
            Some("silu") => OutputGate::Silu,
            _ => OutputGate::Sigmoid,
        };

        let mut ple = Vec::with_capacity(base.ple_layer_ids.len());
        for (ple_index, &id) in base.ple_layer_ids.iter().enumerate() {
            let layer = id.checked_sub(1).ok_or_else(|| {
                Error::InvalidConfig(format!("ple_layer_ids holds {id}; ids are 1-based"))
            })?;
            if layer >= base.num_hidden_layers {
                return Err(Error::InvalidConfig(format!(
                    "ple layer {id} out of range ({} layers)",
                    base.num_hidden_layers
                )));
            }
            let mut ngram = NgramConfig::build(
                base.vocab_size,
                ngram_size,
                heads_per_ngram,
                vocab_base,
                seed,
                ple_index,
                eos,
            );
            if ngram.heads == 0 || base.ple_embed_dim % ngram.heads != 0 {
                return Err(Error::InvalidConfig(format!(
                    "ple_embed_dim {} does not split into {} n-gram heads",
                    base.ple_embed_dim, ngram.heads
                )));
            }
            ngram.head_dim = base.ple_embed_dim / ngram.heads;
            ple.push(PleConfig {
                layer,
                conv_kernel,
                state_len: (conv_kernel - 1) * ngram_size,
                ngram,
            });
        }

        Ok(Self {
            hidden: base.hidden_size,
            n_layers: base.num_hidden_layers,
            n_heads: base.num_attention_heads,
            n_kv_heads: base.num_key_value_heads,
            head_dim: base.head_dim,
            vocab: base.vocab_size,
            eps: base.rms_norm_eps as f32,
            n_experts: base.num_experts,
            top_k: base.num_experts_per_tok,
            moe_hidden: base.moe_intermediate_size,
            shared_hidden: base.shared_expert_intermediate_size,
            hc: base.hc_count,
            lowrank: base.hc_lowrank,
            ple_dim: base.ple_embed_dim,
            layer_types: base.layer_types,
            rope_theta: base.rope_theta as f32,
            rope_dim: base.rope_dim,
            linear: base.linear_attn,
            output_gate,
            tie_word_embeddings: base.tie_word_embeddings,
            quant,
            ple,
            indexer_budget,
            indexer_n_heads,
            indexer_head_dim,
            indexer_kv_heads,
            indexer_compress_ratio,
            eos,
        })
    }

    /// The PLE site on `layer`, if any.
    pub fn ple_at(&self, layer: usize) -> Option<&PleConfig> {
        self.ple.iter().find(|p| p.layer == layer)
    }
}

fn usize_field(value: &Value, key: &str, default: usize) -> Result<usize, Error> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .map(|v| v as usize)
            .ok_or_else(|| Error::InvalidConfig(format!("{key} is not an unsigned integer"))),
    }
}

/// `eos_token_id` may be one id or a list; the first is the one the reference uses.
fn eos_id(text: &Value) -> Result<u32, Error> {
    match text.get("eos_token_id") {
        Some(Value::Number(n)) => n
            .as_u64()
            .map(|v| v as u32)
            .ok_or_else(|| Error::InvalidConfig("eos_token_id is not an id".into())),
        Some(Value::Array(a)) => a
            .first()
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .ok_or_else(|| Error::InvalidConfig("eos_token_id list is empty".into())),
        _ => Err(Error::InvalidConfig("no eos_token_id".into())),
    }
}

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(MIX_1);
    let v = (v ^ (v >> 27)).wrapping_mul(MIX_2);
    v ^ (v >> 31)
}

/// Odd multipliers small enough that `token * multiplier` fits in int64.
fn ngram_multipliers(vocab_size: usize, ngram_size: usize, seed: u64) -> Vec<i64> {
    let half = (((1u64 << 63) - 1) / (vocab_size.max(1) as u64) / 2).max(1);
    (0..ngram_size)
        .map(|i| {
            let s = splitmix64(seed.wrapping_add(GAMMA.wrapping_mul(i as u64 + 1)));
            (2 * (s % half) + 1) as i64
        })
        .collect()
}

fn is_prime(v: usize) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: usize, count: usize) -> usize {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_prime_sizes_and_multipliers() {
        // Row counts of the 16 head tables in the local Qwen4-35B checkpoint.
        let mut n = NgramConfig::build(248_320, 3, 8, 10_000_000, 1234, 0, 248_044);
        n.head_dim = 128;
        assert_eq!(
            n.vocab_sizes,
            vec![
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ]
        );
        assert_eq!(n.offsets[0], 0);
        assert_eq!(n.offsets[1], 10_000_019);
        assert_eq!(n.rows(), n.vocab_sizes.iter().sum::<usize>());
        assert_eq!(n.multipliers.len(), 3);
        assert!(n.multipliers.iter().all(|m| m % 2 == 1));
    }
}
