//! Qwen4 text config: the core [`ModelConfig`] plus the PLE / n-gram / indexer
//! fields the core config does not carry.
//!
//! The n-gram hash tables are sized from `ngram_vocab_size_base` and the
//! splitmix64 multiplier seed exactly as the Python reference builds them; they
//! are reconstructed here, not read from the checkpoint.

use std::path::Path;

use serde_json::Value;
use tachyon_core::config::{LayerType, LinearAttnConfig, ModelConfig};
use tachyon_core::{Error, QuantSpec, architecture};
use tachyon_formats::{GgufFile, GgufValue};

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
        let root = tachyon_core::config::read_checkpoint(dir.as_ref())?;
        architecture::require(&root, &[architecture::Architecture::Qwen4])
            .map_err(Error::InvalidConfig)?;
        Self::from_value(&root)
    }

    pub fn from_json_str(text: &str) -> Result<Self, Error> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| Error::InvalidConfig(format!("json: {e}")))?;
        Self::from_value(&root)
    }

    fn from_value(root: &Value) -> Result<Self, Error> {
        let base = ModelConfig::from_value(root)?;
        let text_cfg = root.get("text_config").unwrap_or(root);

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

    /// Parse a Qwen4 config directly from GGUF file metadata and tensor layout.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, Error> {
        let arch = gguf
            .get_metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| Error::InvalidConfig("gguf: missing general.architecture".into()))?;
        if arch != "qwen4exp" {
            return Err(Error::InvalidConfig(format!(
                "gguf: unsupported architecture {arch:?}, expected \"qwen4exp\""
            )));
        }

        let int_u64 = |v: &GgufValue<'_>| -> Option<u64> {
            v.as_u64()
                .or_else(|| v.as_i64().and_then(|x| u64::try_from(x).ok()))
        };
        let u64_meta = |key: &str| -> Result<usize, Error> {
            gguf.get_metadata(key)
                .and_then(int_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| Error::InvalidConfig(format!("gguf: missing or invalid {key}")))
        };
        let f64_meta = |key: &str| -> Result<f64, Error> {
            gguf.get_metadata(key)
                .and_then(GgufValue::as_f64)
                .ok_or_else(|| Error::InvalidConfig(format!("gguf: missing or invalid {key}")))
        };

        let block_count = u64_meta("qwen4exp.block_count")?;
        let nextn_layers = gguf
            .get_metadata("qwen4exp.nextn_predict_layers")
            .and_then(GgufValue::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let n_layers = block_count
            .checked_sub(nextn_layers)
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                Error::InvalidConfig(format!(
                    "gguf: invalid block_count={block_count} / nextn_predict_layers={nextn_layers}"
                ))
            })?;

        let hidden = u64_meta("qwen4exp.embedding_length")?;
        let n_heads = u64_meta("qwen4exp.attention.head_count")?;
        let n_kv_heads = u64_meta("qwen4exp.attention.head_count_kv")?;
        let head_dim = u64_meta("qwen4exp.attention.key_length")?;
        let vocab = gguf
            .get_metadata("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .map(|a| a.len())
            .ok_or_else(|| Error::InvalidConfig("gguf: missing tokenizer.ggml.tokens".into()))?;
        let eps = f64_meta("qwen4exp.attention.layer_norm_rms_epsilon")? as f32;
        let n_experts = u64_meta("qwen4exp.expert_count")?;
        let top_k = u64_meta("qwen4exp.expert_used_count")?;
        let moe_hidden = u64_meta("qwen4exp.expert_feed_forward_length")?;
        let shared_hidden = u64_meta("qwen4exp.expert_shared_feed_forward_length")?;
        let hc = u64_meta("qwen4exp.hyper_connection.count")?;
        let lowrank = u64_meta("qwen4exp.hyper_connection.low_rank")?;
        let ple_head_dim_raw = u64_meta("qwen4exp.embedding_length_per_layer_input")?;

        let recurrent = gguf
            .get_metadata("qwen4exp.attention.recurrent_layers")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| {
                Error::InvalidConfig("gguf: missing qwen4exp.attention.recurrent_layers".into())
            })?;
        if recurrent.len() < n_layers {
            return Err(Error::InvalidConfig(format!(
                "gguf: recurrent_layers len {} < n_layers {n_layers}",
                recurrent.len()
            )));
        }
        let mut layer_types = Vec::with_capacity(n_layers);
        for v in recurrent.iter().take(n_layers) {
            let is_rec = v
                .as_bool()
                .ok_or_else(|| Error::InvalidConfig("gguf: non-bool in recurrent_layers".into()))?;
            layer_types.push(if is_rec {
                LayerType::LinearAttention
            } else {
                LayerType::FullAttention
            });
        }

        let rope_theta = f64_meta("qwen4exp.rope.freq_base")? as f32;
        let rope_dim = u64_meta("qwen4exp.rope.dimension_count")?;

        let ssm_group_count = u64_meta("qwen4exp.ssm.group_count")?;
        let ssm_time_step_rank = u64_meta("qwen4exp.ssm.time_step_rank")?;
        let ssm_state_size = u64_meta("qwen4exp.ssm.state_size")?;
        let ssm_inner_size = u64_meta("qwen4exp.ssm.inner_size")?;
        let ssm_conv_kernel = u64_meta("qwen4exp.ssm.conv_kernel")?;
        if ssm_time_step_rank == 0 || !ssm_inner_size.is_multiple_of(ssm_time_step_rank) {
            return Err(Error::InvalidConfig(format!(
                "gguf: ssm.inner_size {ssm_inner_size} not divisible by time_step_rank {ssm_time_step_rank}"
            )));
        }
        let linear = LinearAttnConfig {
            num_key_heads: ssm_group_count,
            num_value_heads: ssm_time_step_rank,
            key_head_dim: ssm_state_size,
            value_head_dim: ssm_inner_size / ssm_time_step_rank,
            conv_kernel_dim: ssm_conv_kernel,
        };

        let output_gate = match gguf
            .get_metadata("qwen4exp.output_gate_type")
            .and_then(GgufValue::as_str)
        {
            Some("silu") => OutputGate::Silu,
            _ => OutputGate::Sigmoid,
        };
        let tie_word_embeddings = gguf.tensor("output.weight").is_none();

        let indexer_budget = u64_meta("qwen4exp.attention.indexer.top_k")?;
        let indexer_n_heads = u64_meta("qwen4exp.attention.indexer.head_count")?;
        let indexer_head_dim = u64_meta("qwen4exp.attention.indexer.key_length")?;
        let indexer_kv_heads = 1;
        let indexer_compress_ratio = gguf
            .get_metadata("qwen4exp.attention.compress_ratios")
            .and_then(GgufValue::as_array)
            .and_then(|arr| arr.iter().filter_map(int_u64).find(|&v| v > 0))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(4);
        if indexer_compress_ratio == 0 || indexer_budget < indexer_compress_ratio {
            return Err(Error::InvalidConfig(format!(
                "gguf: invalid indexer budget {indexer_budget} / compress ratio {indexer_compress_ratio}"
            )));
        }

        let eos_u64 = gguf
            .get_metadata("qwen4exp.ple.eos_token_id")
            .or_else(|| gguf.get_metadata("tokenizer.ggml.padding_token_id"))
            .or_else(|| gguf.get_metadata("tokenizer.ggml.eos_token_id"))
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| Error::InvalidConfig("gguf: missing eos token id".into()))?;
        let eos = u32::try_from(eos_u64)
            .map_err(|_| Error::InvalidConfig("gguf: eos token id out of range".into()))?;

        let ple_layers = gguf
            .get_metadata("qwen4exp.ple.layers")
            .and_then(GgufValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(int_u64)
                    .map(|v| v as usize)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let mut ple_dim = ple_head_dim_raw;
        let mut ple = Vec::with_capacity(ple_layers.len());
        if !ple_layers.is_empty() {
            let ngram_size = u64_meta("qwen4exp.ple.ngram_size")?;
            let heads_per_ngram = u64_meta("qwen4exp.ple.heads_per_ngram")?;
            let conv_kernel = u64_meta("qwen4exp.ple.conv_kernel")?;
            if ngram_size < 2 || conv_kernel == 0 {
                return Err(Error::InvalidConfig(format!(
                    "gguf: invalid ple ngram_size={ngram_size} conv_kernel={conv_kernel}"
                )));
            }
            let heads = (ngram_size - 1) * heads_per_ngram;
            if heads == 0 || ple_head_dim_raw == 0 {
                return Err(Error::InvalidConfig(format!(
                    "gguf: invalid ple heads={heads} head_dim={ple_head_dim_raw}"
                )));
            }
            let ple_head_dim = ple_head_dim_raw;
            ple_dim = heads * ple_head_dim;

            let mults: Vec<i64> = gguf
                .get_metadata("qwen4exp.ple.layer_multipliers")
                .and_then(GgufValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_i64().or_else(|| v.as_u64().map(|u| u as i64)))
                        .collect()
                })
                .unwrap_or_default();
            let head_offsets: Vec<usize> = gguf
                .get_metadata("qwen4exp.ple.head_offsets")
                .and_then(GgufValue::as_array)
                .map(|a| a.iter().filter_map(int_u64).map(|v| v as usize).collect())
                .unwrap_or_default();
            let head_vocab_sizes: Vec<usize> = gguf
                .get_metadata("qwen4exp.ple.head_vocab_sizes")
                .and_then(GgufValue::as_array)
                .map(|a| a.iter().filter_map(int_u64).map(|v| v as usize).collect())
                .unwrap_or_default();

            for (ple_index, &layer) in ple_layers.iter().enumerate() {
                if layer >= n_layers {
                    return Err(Error::InvalidConfig(format!(
                        "gguf: ple layer {layer} out of range ({n_layers} layers)"
                    )));
                }
                let ngram = if mults.len() >= (ple_index + 1) * ngram_size
                    && head_offsets.len() >= (ple_index + 1) * heads
                    && head_vocab_sizes.len() >= (ple_index + 1) * heads
                {
                    NgramConfig {
                        size: ngram_size,
                        heads_per_ngram,
                        heads,
                        head_dim: ple_head_dim,
                        vocab_sizes: head_vocab_sizes[ple_index * heads..(ple_index + 1) * heads]
                            .to_vec(),
                        offsets: head_offsets[ple_index * heads..(ple_index + 1) * heads].to_vec(),
                        multipliers: mults[ple_index * ngram_size..(ple_index + 1) * ngram_size]
                            .to_vec(),
                        eos,
                    }
                } else {
                    let mut n = NgramConfig::build(
                        vocab,
                        ngram_size,
                        heads_per_ngram,
                        10_000_000,
                        1234,
                        ple_index,
                        eos,
                    );
                    n.head_dim = ple_head_dim;
                    n
                };
                ple.push(PleConfig {
                    layer,
                    conv_kernel,
                    state_len: (conv_kernel - 1) * ngram_size,
                    ngram,
                });
            }
        }

        Ok(Self {
            hidden,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab,
            eps,
            n_experts,
            top_k,
            moe_hidden,
            shared_hidden,
            hc,
            lowrank,
            ple_dim,
            layer_types,
            rope_theta,
            rope_dim,
            linear,
            output_gate,
            tie_word_embeddings,
            quant: QuantSpec {
                group_size: 32,
                bits: 4,
                mode: "gguf".into(),
            },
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
