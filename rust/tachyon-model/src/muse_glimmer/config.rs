//! Text geometry of a Muse Glimmer checkpoint.

use serde_json::Value;
use tachyon_core::Error;
use tachyon_formats::{GgufFile, GgufValue};

/// Read from GGUF metadata or from `config.json`; both give the same values.
#[derive(Clone, Debug, PartialEq)]
pub struct GlimmerConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    /// Epsilon of the norms after the attention and MLP sublayers.
    pub post_norm_eps: f32,
    /// RoPE base of the sliding layers; full-attention layers have no RoPE.
    pub rope_theta: f32,
    pub sliding_window: usize,
    /// One entry per layer: `true` for full attention, `false` for sliding.
    pub full_attention: Vec<bool>,
    /// Logits are `cap * tanh(head(h) * logit_scale / cap)`.
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub max_positions: usize,
    pub bos: u32,
    pub eos: Vec<u32>,
}

/// The architecture name a Muse Glimmer GGUF declares in `general.architecture`.
pub const GGUF_ARCH: &str = "muse-glimmer";

/// The GGUF has no key for it (llama.cpp hardcodes the same value).
pub const POST_NORM_EPS: f32 = 1e-8;

/// The end-of-turn token the chat template closes a turn with (`<|eot|>`).
/// `config.json` lists only `<|end_of_text|>` as EOS; `generation_config.json`
/// and the GGUF add this one.
pub const EOT_ID: u32 = 200008;

impl GlimmerConfig {
    /// Geometry from the metadata of a GGUF. `vocab` is the row count of the
    /// token embedding.
    pub fn from_gguf(file: &GgufFile<'_>) -> Result<Self, Error> {
        let arch = file
            .get_metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| bad("general.architecture is missing"))?;
        if arch != GGUF_ARCH {
            return Err(bad(&format!(
                "general.architecture is {arch:?}, expected {GGUF_ARCH:?}"
            )));
        }
        let get = |key: &str| {
            file.get_metadata(&format!("{GGUF_ARCH}.{key}"))
                .ok_or_else(|| bad(&format!("metadata key {GGUF_ARCH}.{key} is missing")))
        };
        let uint = |key: &str| -> Result<usize, Error> {
            let value = get(key)?
                .as_u64()
                .ok_or_else(|| bad(&format!("{GGUF_ARCH}.{key} is not an unsigned integer")))?;
            usize::try_from(value).map_err(|_| bad(&format!("{GGUF_ARCH}.{key} is too large")))
        };
        let float = |key: &str| -> Result<f32, Error> {
            get(key)?
                .as_f64()
                .map(|v| v as f32)
                .ok_or_else(|| bad(&format!("{GGUF_ARCH}.{key} is not a float")))
        };
        let token = |key: &str| -> Result<Option<u32>, Error> {
            match file.get_metadata(key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .map(Some)
                    .ok_or_else(|| bad(&format!("{key} is not a token id"))),
            }
        };

        let layers = uint("block_count")?;
        let pattern = get("attention.sliding_window_pattern")?
            .as_array()
            .ok_or_else(|| bad("attention.sliding_window_pattern is not an array"))?;
        let full_attention = pattern
            .iter()
            .map(|v| v.as_bool().map(|sliding| !sliding))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("attention.sliding_window_pattern holds a non-boolean"))?;

        let head_dim = uint("attention.key_length")?;
        if uint("attention.value_length")? != head_dim {
            return Err(bad("key_length and value_length differ"));
        }
        let vocab = file
            .tensor("token_embd.weight")
            .and_then(|t| t.dims().get(1).copied())
            .ok_or_else(|| bad("token_embd.weight is missing or not a matrix"))?
            as usize;

        let bos = token("tokenizer.ggml.bos_token_id")?
            .ok_or_else(|| bad("tokenizer.ggml.bos_token_id is missing"))?;
        let mut eos = Vec::new();
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Some(id) = token(key)?
                && !eos.contains(&id)
            {
                eos.push(id);
            }
        }

        let config = GlimmerConfig {
            vocab,
            hidden: uint("embedding_length")?,
            intermediate: uint("feed_forward_length")?,
            layers,
            heads: uint("attention.head_count")?,
            kv_heads: uint("attention.head_count_kv")?,
            head_dim,
            rms_eps: float("attention.layer_norm_rms_epsilon")?,
            post_norm_eps: POST_NORM_EPS,
            rope_theta: float("rope.freq_base")?,
            sliding_window: uint("attention.sliding_window")?,
            full_attention,
            logit_scale: float("logit_scale")?,
            logit_softcap: float("final_logit_softcapping")?,
            max_positions: uint("context_length")?,
            bos,
            eos,
        };
        config.validate()?;
        Ok(config)
    }

    /// Geometry from the text part of the checkpoint's `config.json`. The EOS
    /// list is `eos_token_id` alone, as the file has it.
    pub fn from_json_str(text: &str) -> Result<Self, Error> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| bad(&format!("config.json: {e}")))?;
        let archs = root.get("architectures").and_then(Value::as_array);
        if !archs.is_some_and(|a| a.iter().any(|n| n == "MuseGlimmerForConditionalGeneration")) {
            return Err(bad(
                "config.json is not a MuseGlimmerForConditionalGeneration",
            ));
        }
        let t = root
            .get("text_config")
            .ok_or_else(|| bad("config.json has no text_config"))?;
        let uint = |key: &str| -> Result<usize, Error> {
            t.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| bad(&format!("text_config.{key} is missing or not an integer")))
        };
        let float = |key: &str| -> Result<f32, Error> {
            t.get(key)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| bad(&format!("text_config.{key} is missing or not a number")))
        };
        let id = |key: &str| -> Result<u32, Error> {
            u32::try_from(uint(key)?).map_err(|_| bad(&format!("text_config.{key} is too large")))
        };

        let types = t
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("text_config.layer_types is missing"))?;
        let full_attention = types
            .iter()
            .map(|v| match v.as_str() {
                Some("full_attention") => Ok(true),
                Some("sliding_attention") => Ok(false),
                other => Err(bad(&format!("unknown layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let theta = t
            .get("rope_parameters")
            .and_then(|p| p.get("rope_theta"))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| bad("text_config.rope_parameters.rope_theta is missing"))?;
        if let Some(per_layer) = t.get("layer_rope_theta").and_then(Value::as_array) {
            let consistent = per_layer.len() == full_attention.len()
                && per_layer.iter().zip(&full_attention).all(|(v, &full)| {
                    let v = v.as_f64().unwrap_or(-1.0);
                    if full {
                        v == 0.0
                    } else {
                        v == f64::from(theta)
                    }
                });
            if !consistent {
                return Err(bad(
                    "layer_rope_theta does not match layer_types: sliding layers must use \
                     rope_theta and full layers none",
                ));
            }
        }

        let config = GlimmerConfig {
            vocab: uint("vocab_size")?,
            hidden: uint("hidden_size")?,
            intermediate: uint("intermediate_size")?,
            layers: uint("num_hidden_layers")?,
            heads: uint("num_attention_heads")?,
            kv_heads: uint("num_key_value_heads")?,
            head_dim: uint("head_dim")?,
            rms_eps: float("rms_norm_eps")?,
            post_norm_eps: float("post_norm_eps")?,
            rope_theta: theta,
            sliding_window: uint("sliding_window")?,
            full_attention,
            logit_scale: float("output_multiplier")?,
            logit_softcap: float("final_logit_softcapping")?,
            max_positions: uint("max_position_embeddings")?,
            bos: id("bos_token_id")?,
            eos: vec![id("eos_token_id")?],
        };
        config.validate()?;
        Ok(config)
    }

    /// Rejects geometry the graph does not implement.
    pub fn validate(&self) -> Result<(), Error> {
        let positive = [
            self.vocab,
            self.hidden,
            self.intermediate,
            self.layers,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.sliding_window,
        ];
        if positive.contains(&0) {
            return Err(bad("a dimension is zero"));
        }
        if self.full_attention.len() != self.layers {
            return Err(bad(&format!(
                "layer pattern has {} entries for {} layers",
                self.full_attention.len(),
                self.layers
            )));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(bad("head count is not a multiple of the KV head count"));
        }
        if self.eos.is_empty() {
            return Err(bad("no EOS token"));
        }
        if let Some(id) = std::iter::once(&self.bos)
            .chain(&self.eos)
            .find(|&&id| id as usize >= self.vocab)
        {
            return Err(bad(&format!(
                "special token {id} is outside the vocabulary of {}",
                self.vocab
            )));
        }
        Ok(())
    }
}

fn bad(msg: &str) -> Error {
    Error::InvalidConfig(format!("muse-glimmer: {msg}"))
}
