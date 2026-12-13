//! Qwen4 model config. Pure: no IO beyond reading `config.json`.

use serde::Deserialize;

use crate::{Error, QuantSpec};

/// Attention layer family. Qwen4 alternates three linear-attention layers with
/// one full-attention layer (`full_attention_interval: 4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

/// Linear-attention (GDN) geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearAttnConfig {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_dim: usize,
}

/// Text-model config, flattened out of `text_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_embed_dim: usize,
    pub ple_layer_ids: Vec<usize>,
    pub layer_types: Vec<LayerType>,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    /// `head_dim * partial_rotary_factor`.
    pub rope_dim: usize,
    pub linear_attn: LinearAttnConfig,
    pub output_gate_type: Option<String>,
    pub tie_word_embeddings: bool,
    pub mtp_num_hidden_layers: usize,
    pub quantization: Option<QuantSpec>,
}

/// Read the root config, before interpreting fields specific to any model family.
pub fn read_checkpoint(dir: &std::path::Path) -> Result<serde_json::Value, Error> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| Error::InvalidConfig(format!("{}: {e}", path.display())))
}

impl ModelConfig {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{path:?}: {e}")))?;
        Self::from_json_str(&text)
    }

    /// Read `<dir>/config.json`.
    pub fn from_dir(dir: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        Self::from_file(dir.as_ref().join("config.json"))
    }

    pub fn from_json_str(text: &str) -> Result<Self, Error> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::InvalidConfig(format!("json: {e}")))?;
        Self::from_value(&value)
    }

    /// Accept both a vision wrapper (`{text_config: {...}}`) and a bare text config.
    pub fn from_value(root: &serde_json::Value) -> Result<Self, Error> {
        let text = match root.get("text_config") {
            Some(v) if v.is_object() => v,
            Some(_) => return Err(Error::InvalidConfig("text_config is not an object".into())),
            None => root,
        };

        let raw: RawText = serde_json::from_value(text.clone())
            .map_err(|e| Error::InvalidConfig(format!("text config: {e}")))?;

        if raw.layer_types.len() != raw.num_hidden_layers {
            return Err(Error::InvalidConfig(format!(
                "layer_types has {} entries for {} layers",
                raw.layer_types.len(),
                raw.num_hidden_layers
            )));
        }
        if raw.num_hidden_layers == 0 {
            return Err(Error::InvalidConfig("num_hidden_layers = 0".into()));
        }
        for &id in &raw.ple_layer_ids {
            if id >= raw.num_hidden_layers {
                return Err(Error::InvalidConfig(format!(
                    "ple_layer_id {id} out of range ({} layers)",
                    raw.num_hidden_layers
                )));
            }
        }
        if raw.num_experts > 0 && raw.num_experts_per_tok > raw.num_experts {
            return Err(Error::InvalidConfig(format!(
                "top-{} routing with only {} experts",
                raw.num_experts_per_tok, raw.num_experts
            )));
        }
        if raw.num_attention_heads == 0 || raw.num_key_value_heads == 0 {
            return Err(Error::InvalidConfig("zero attention heads".into()));
        }
        if raw.linear_num_key_heads == 0
            || raw.linear_num_value_heads == 0
            || raw.linear_key_head_dim == 0
            || raw.linear_value_head_dim == 0
            || raw.linear_conv_kernel_dim == 0
        {
            return Err(Error::InvalidConfig(format!(
                "linear attention geometry: {} key heads x {}, {} value heads x {}, conv kernel {}",
                raw.linear_num_key_heads,
                raw.linear_key_head_dim,
                raw.linear_num_value_heads,
                raw.linear_value_head_dim,
                raw.linear_conv_kernel_dim
            )));
        }
        if raw.hc_count == 0 {
            return Err(Error::InvalidConfig("hc_count = 0".into()));
        }
        if raw.ple_conv_kernel_size == Some(0) {
            return Err(Error::InvalidConfig("ple_conv_kernel_size = 0".into()));
        }

        let head_dim = if raw.head_dim > 0 {
            raw.head_dim
        } else {
            raw.hidden_size / raw.num_attention_heads
        };
        if head_dim == 0 {
            return Err(Error::InvalidConfig("head_dim = 0".into()));
        }

        let partial = raw
            .rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .or(raw.partial_rotary_factor)
            .unwrap_or(1.0);
        let rope_theta = raw
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(10_000_000.0);
        let rope_dim = ((head_dim as f64) * partial).round() as usize;
        if rope_dim == 0 || rope_dim > head_dim {
            return Err(Error::InvalidConfig(format!(
                "rope_dim {rope_dim} out of range for head_dim {head_dim}"
            )));
        }

        let quantization = match root
            .get("quantization_config")
            .or_else(|| root.get("quantization"))
            .or_else(|| text.get("quantization_config"))
            .or_else(|| text.get("quantization"))
        {
            Some(v) => Some(parse_quant(v)?),
            None => None,
        };

        Ok(Self {
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            num_experts: raw.num_experts,
            num_experts_per_tok: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            shared_expert_intermediate_size: raw.shared_expert_intermediate_size,
            hc_count: raw.hc_count,
            hc_lowrank: raw.hc_lowrank,
            ple_embed_dim: raw.ple_embed_dim,
            ple_layer_ids: raw.ple_layer_ids,
            layer_types: raw.layer_types,
            max_position_embeddings: raw.max_position_embeddings,
            rope_theta,
            rope_dim,
            linear_attn: LinearAttnConfig {
                num_key_heads: raw.linear_num_key_heads,
                num_value_heads: raw.linear_num_value_heads,
                key_head_dim: raw.linear_key_head_dim,
                value_head_dim: raw.linear_value_head_dim,
                conv_kernel_dim: raw.linear_conv_kernel_dim,
            },
            output_gate_type: raw.output_gate_type,
            tie_word_embeddings: raw.tie_word_embeddings,
            mtp_num_hidden_layers: raw.mtp_num_hidden_layers,
            quantization,
        })
    }

    pub fn layer_type(&self, layer: usize) -> Option<LayerType> {
        self.layer_types.get(layer).copied()
    }

    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_type(layer) == Some(LayerType::FullAttention)
    }

    pub fn is_linear_attention(&self, layer: usize) -> bool {
        self.layer_type(layer) == Some(LayerType::LinearAttention)
    }

    pub fn has_ple(&self, layer: usize) -> bool {
        self.ple_layer_ids.contains(&layer)
    }

    /// Number of full-attention layers (KV-bearing).
    pub fn full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| **t == LayerType::FullAttention)
            .count()
    }
}

fn parse_quant(value: &serde_json::Value) -> Result<QuantSpec, Error> {
    let raw: RawQuant =
        serde_json::from_value(value.clone()).map_err(|e| Error::InvalidQuant(format!("{e}")))?;
    if raw.bits == 0 || raw.bits > 8 {
        return Err(Error::InvalidQuant(format!("bits = {}", raw.bits)));
    }
    if raw.group_size == 0 {
        return Err(Error::InvalidQuant("group_size = 0".into()));
    }
    if raw.mode.is_empty() {
        return Err(Error::InvalidQuant("empty mode".into()));
    }
    Ok(QuantSpec {
        group_size: raw.group_size,
        bits: raw.bits,
        mode: raw.mode,
    })
}

#[derive(Debug, Deserialize)]
struct RawQuant {
    group_size: usize,
    bits: u8,
    mode: String,
}

#[derive(Debug, Deserialize)]
struct RawRope {
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RawText {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    ple_embed_dim: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    layer_types: Vec<LayerType>,
    max_position_embeddings: usize,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RawRope>,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    /// Qwen4 PLE sites. Checked here so a zero kernel fails at parse instead
    /// of underflowing the state length the family parser derives from it.
    #[serde(default)]
    ple_conv_kernel_size: Option<usize>,
    #[serde(default)]
    output_gate_type: Option<String>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    mtp_num_hidden_layers: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn text() -> Value {
        json!({
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "num_experts": 0,
            "num_experts_per_tok": 0,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_count": 2,
            "hc_lowrank": 8,
            "ple_embed_dim": 16,
            "ple_layer_ids": [1],
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ],
            "max_position_embeddings": 4096,
            "rope_parameters": {"rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "ple_conv_kernel_size": 4,
            "tie_word_embeddings": true
        })
    }

    fn parse(value: &Value) -> Result<ModelConfig, Error> {
        ModelConfig::from_json_str(&value.to_string())
    }

    #[test]
    fn accepts_valid_geometry() {
        let cfg = parse(&text()).expect("valid config");
        assert_eq!(cfg.hc_count, 2);
        assert_eq!(cfg.linear_attn.conv_kernel_dim, 4);
    }

    #[test]
    fn rejects_degenerate_geometry_at_parse() {
        for (key, value) in [
            ("hc_count", 0),
            ("ple_conv_kernel_size", 0),
            ("linear_num_key_heads", 0),
            ("linear_num_value_heads", 0),
            ("linear_key_head_dim", 0),
            ("linear_value_head_dim", 0),
            ("linear_conv_kernel_dim", 0),
        ] {
            let mut cfg = text();
            cfg[key] = json!(value);
            let err = parse(&cfg).expect_err(key);
            assert!(matches!(err, Error::InvalidConfig(_)), "{key}: {err:?}");
        }
    }
}
