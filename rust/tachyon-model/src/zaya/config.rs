//! `config.json` of a `ZayaForCausalLM` checkpoint (ZAYA1 / ZAYA1.5).

use std::path::Path;

use serde_json::Value;
use tachyon_core::Error;

/// The single-forward self-speculative block (`config.json`
/// `single_forward`); present on ZAYA1.5-8B-Diffusion.
#[derive(Clone, Debug, PartialEq)]
pub struct SingleForward {
    pub block_size: usize,
    pub mask_token_id: u32,
    pub markov_rank: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ZayaConfig {
    pub vocab_size: usize,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Rotated dims per head: `head_dim * partial_rotary_factor`.
    pub rope_dim: usize,
    pub n_experts: usize,
    pub moe_intermediate: usize,
    pub router_hidden: usize,
    pub cca_time0: usize,
    pub cca_time1: usize,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub bos_token_id: u32,
    /// `generation_config.json` `eos_token_id` when present, else the
    /// config's.
    pub eos_token_ids: Vec<u32>,
    pub single_forward: Option<SingleForward>,
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, Error> {
    v.get(key)
        .ok_or_else(|| Error::InvalidConfig(format!("zaya config: missing {key}")))
}

fn usize_of(v: &Value, key: &str) -> Result<usize, Error> {
    field(v, key)?
        .as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| Error::InvalidConfig(format!("zaya config: {key} is not an integer")))
}

fn f32_of(v: &Value, key: &str) -> Result<f32, Error> {
    field(v, key)?
        .as_f64()
        .map(|n| n as f32)
        .ok_or_else(|| Error::InvalidConfig(format!("zaya config: {key} is not a number")))
}

fn ids_of(v: &Value) -> Vec<u32> {
    match v {
        Value::Number(n) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
        Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect(),
        _ => Vec::new(),
    }
}

impl ZayaConfig {
    /// Whether `config.json` in `dir` names a ZAYA model.
    pub fn is_zaya_dir(dir: &Path) -> bool {
        let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&text) else {
            return false;
        };
        v.get("model_type").and_then(Value::as_str) == Some("zaya")
    }

    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let mut cfg = Self::from_json_str(&text)?;
        let gen_path = dir.join("generation_config.json");
        if let Ok(gen_text) = std::fs::read_to_string(&gen_path)
            && let Ok(generation) = serde_json::from_str::<Value>(&gen_text)
            && let Some(eos) = generation.get("eos_token_id")
        {
            let ids = ids_of(eos);
            if !ids.is_empty() {
                cfg.eos_token_ids = ids;
            }
        }
        Ok(cfg)
    }

    pub fn from_json_str(text: &str) -> Result<Self, Error> {
        let v: Value = serde_json::from_str(text)
            .map_err(|e| Error::InvalidConfig(format!("zaya config: {e}")))?;
        if v.get("model_type").and_then(Value::as_str) != Some("zaya") {
            return Err(Error::InvalidConfig(
                "zaya config: model_type is not zaya".into(),
            ));
        }
        let head_dim = usize_of(&v, "head_dim")?;
        // Every layer of the released checkpoints is "hybrid" (full
        // attention); a sliding-window layer would need its own mask.
        if let Some(types) = v.get("layer_types").and_then(Value::as_array)
            && types.iter().any(|t| t.as_str() != Some("hybrid"))
        {
            return Err(Error::InvalidConfig(
                "zaya config: only \"hybrid\" layers are supported".into(),
            ));
        }
        let rope = v
            .get("rope_parameters")
            .and_then(|r| r.get("hybrid"))
            .cloned()
            .unwrap_or(Value::Null);
        let rope_theta = rope
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| v.get("rope_theta").and_then(Value::as_f64))
            .unwrap_or(5_000_000.0) as f32;
        let partial = rope
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .or_else(|| v.get("partial_rotary_factor").and_then(Value::as_f64))
            .unwrap_or(0.5);
        if usize_of(&v, "num_experts_per_tok")? != 1 {
            return Err(Error::InvalidConfig(
                "zaya config: top-1 routing only".into(),
            ));
        }
        let cca_time0 = usize_of(&v, "cca_time0")?;
        let cca_time1 = usize_of(&v, "cca_time1")?;
        if (cca_time0, cca_time1) != (2, 2) {
            return Err(Error::InvalidConfig(format!(
                "zaya config: CCA kernel sizes ({cca_time0}, {cca_time1}) are not (2, 2)"
            )));
        }
        let single_forward = match v.get("single_forward") {
            Some(sf) if sf.is_object() => Some(SingleForward {
                block_size: usize_of(sf, "block_size")?,
                mask_token_id: usize_of(sf, "mask_token_id")? as u32,
                markov_rank: usize_of(sf, "markov_rank")?,
            }),
            _ => None,
        };
        Ok(Self {
            vocab_size: usize_of(&v, "vocab_size")?,
            hidden: usize_of(&v, "hidden_size")?,
            n_layers: usize_of(&v, "num_hidden_layers")?,
            n_heads: usize_of(&v, "num_attention_heads")?,
            n_kv_heads: usize_of(&v, "num_key_value_heads")?,
            head_dim,
            rms_eps: f32_of(&v, "rms_norm_eps")?,
            rope_theta,
            rope_dim: (head_dim as f64 * partial) as usize,
            n_experts: usize_of(&v, "num_experts")?,
            moe_intermediate: usize_of(&v, "moe_intermediate_size")?,
            router_hidden: usize_of(&v, "router_hidden_size")?,
            cca_time0,
            cca_time1,
            tie_word_embeddings: v
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            max_position_embeddings: usize_of(&v, "max_position_embeddings")?,
            bos_token_id: usize_of(&v, "bos_token_id")? as u32,
            eos_token_ids: ids_of(field(&v, "eos_token_id")?),
            single_forward,
        })
    }

    /// q and k channels that go through the CCA convolutions.
    pub fn conv_channels(&self) -> usize {
        (self.n_heads + self.n_kv_heads) * self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{
      "architectures": ["ZayaForCausalLM"], "bos_token_id": 2, "cca_time0": 2,
      "cca_time1": 2, "eos_token_id": 106, "head_dim": 128, "hidden_size": 2048,
      "layer_types": ["hybrid", "hybrid"], "max_position_embeddings": 131072,
      "model_type": "zaya", "moe_intermediate_size": 2048, "num_attention_heads": 8,
      "num_experts": 16, "num_experts_per_tok": 1, "num_hidden_layers": 2,
      "num_key_value_heads": 2, "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-05,
      "rope_parameters": {"hybrid": {"partial_rotary_factor": 0.5, "rope_theta": 5000000,
        "rope_type": "default"}, "rope_type": "default"},
      "router_hidden_size": 256, "tie_word_embeddings": true, "vocab_size": 262272,
      "single_forward": {"block_size": 16, "draft_head_type": "dspark_markov",
        "markov_rank": 256, "mask_token_id": 4}
    }"#;

    #[test]
    fn parses_released_config() {
        let cfg = ZayaConfig::from_json_str(CONFIG).unwrap();
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.rope_theta, 5_000_000.0);
        assert_eq!(cfg.conv_channels(), 1280);
        assert_eq!(cfg.eos_token_ids, vec![106]);
        assert_eq!(
            cfg.single_forward,
            Some(SingleForward {
                block_size: 16,
                mask_token_id: 4,
                markov_rank: 256
            })
        );
    }

    #[test]
    fn refuses_sliding_layers_and_top2() {
        let sliding = CONFIG.replace(r#"["hybrid", "hybrid"]"#, r#"["hybrid", "hybrid_sliding"]"#);
        assert!(ZayaConfig::from_json_str(&sliding).is_err());
        let top2 = CONFIG.replace(r#""num_experts_per_tok": 1"#, r#""num_experts_per_tok": 2"#);
        assert!(ZayaConfig::from_json_str(&top2).is_err());
    }
}
