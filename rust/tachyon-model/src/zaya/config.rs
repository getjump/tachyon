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

fn u32_of(v: &Value, key: &str) -> Result<u32, Error> {
    let n = field(v, key)?
        .as_u64()
        .ok_or_else(|| Error::InvalidConfig(format!("zaya config: {key} is not an integer")))?;
    u32::try_from(n)
        .map_err(|_| Error::InvalidConfig(format!("zaya config: {key} {n} exceeds u32")))
}

/// `eos_token_id` as a number or an array of numbers. Values above
/// `u32::MAX` are rejected rather than truncated.
fn ids_of(v: &Value) -> Result<Vec<u32>, Error> {
    let one = |x: &Value| {
        let n = x.as_u64().ok_or_else(|| {
            Error::InvalidConfig("zaya config: eos_token_id is not an integer".into())
        })?;
        u32::try_from(n)
            .map_err(|_| Error::InvalidConfig(format!("zaya config: eos_token_id {n} exceeds u32")))
    };
    match v {
        Value::Number(_) => Ok(vec![one(v)?]),
        Value::Array(a) => a.iter().map(one).collect(),
        _ => Err(Error::InvalidConfig(
            "zaya config: eos_token_id is not an integer or an array".into(),
        )),
    }
}

impl ZayaConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let mut cfg = Self::from_json_str(&text)?;
        let gen_path = dir.join("generation_config.json");
        match std::fs::read(&gen_path) {
            // Absent is normal: config.json's eos is the fallback.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!(
                "warning: {}: {e}; using config.json eos_token_id",
                gen_path.display()
            ),
            Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
                Ok(generation) => {
                    if let Some(eos) = generation.get("eos_token_id") {
                        match ids_of(eos) {
                            Ok(ids) if !ids.is_empty() => cfg.eos_token_ids = ids,
                            Ok(_) => {}
                            Err(e) => eprintln!(
                                "warning: {}: {e}; using config.json eos_token_id",
                                gen_path.display()
                            ),
                        }
                    }
                }
                // One warning, then the config's own eos, not a silent drop.
                Err(e) => eprintln!(
                    "warning: {}: {e}; using config.json eos_token_id",
                    gen_path.display()
                ),
            },
        }
        cfg.validate_token_ids()?;
        Ok(cfg)
    }

    pub fn from_json_str(text: &str) -> Result<Self, Error> {
        let v: Value = serde_json::from_str(text)
            .map_err(|e| Error::InvalidConfig(format!("zaya config: {e}")))?;
        tachyon_core::architecture::require(&v, &[tachyon_core::architecture::Architecture::Zaya])
            .map_err(Error::InvalidConfig)?;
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
                mask_token_id: u32_of(sf, "mask_token_id")?,
                markov_rank: usize_of(sf, "markov_rank")?,
            }),
            _ => None,
        };
        let cfg = Self {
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
            bos_token_id: u32_of(&v, "bos_token_id")?,
            eos_token_ids: ids_of(field(&v, "eos_token_id")?)?,
            single_forward,
        };
        cfg.validate_token_ids()?;
        Ok(cfg)
    }

    /// Every special id must address a row of the vocabulary; otherwise a
    /// sampled id indexes past the embedding and the error surfaces deep in
    /// the graph.
    fn validate_token_ids(&self) -> Result<(), Error> {
        if self.eos_token_ids.is_empty() {
            return Err(Error::InvalidConfig(
                "zaya config: eos_token_id is empty".into(),
            ));
        }
        let check = |id: u32, what: &str| {
            if id as usize >= self.vocab_size {
                return Err(Error::InvalidConfig(format!(
                    "zaya config: {what} {id} >= vocab_size {}",
                    self.vocab_size
                )));
            }
            Ok(())
        };
        check(self.bos_token_id, "bos_token_id")?;
        for &id in &self.eos_token_ids {
            check(id, "eos_token_id")?;
        }
        if let Some(sf) = &self.single_forward {
            check(sf.mask_token_id, "single_forward.mask_token_id")?;
        }
        Ok(())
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

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "tachyon-zaya-config-{tag}-{}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn malformed_generation_config_warns_and_keeps_config_eos() {
        let dir = temp_dir("bad-gen");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        std::fs::write(dir.join("generation_config.json"), "{ not json").unwrap();
        let cfg = ZayaConfig::from_dir(&dir).expect("malformed generation_config is not fatal");
        assert_eq!(cfg.eos_token_ids, vec![106]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn generation_config_overrides_eos() {
        let dir = temp_dir("gen");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [1, 106]}"#,
        )
        .unwrap();
        let cfg = ZayaConfig::from_dir(&dir).unwrap();
        assert_eq!(cfg.eos_token_ids, vec![1, 106]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_token_ids_beyond_u32_and_vocab() {
        let huge = CONFIG.replace(r#""eos_token_id": 106"#, r#""eos_token_id": 4294967296"#);
        assert!(ZayaConfig::from_json_str(&huge).is_err(), "u32 overflow");
        let out_of_vocab = CONFIG.replace(r#""eos_token_id": 106"#, r#""eos_token_id": 999999"#);
        assert!(
            ZayaConfig::from_json_str(&out_of_vocab).is_err(),
            "eos >= vocab_size"
        );
        let bad_gen = CONFIG.replace(r#""eos_token_id": 106"#, r#""eos_token_id": [1, "two"]"#);
        assert!(
            ZayaConfig::from_json_str(&bad_gen).is_err(),
            "not an integer"
        );
    }

    #[test]
    fn missing_eos_with_malformed_generation_config_is_an_error() {
        let dir = temp_dir("no-eos");
        std::fs::create_dir_all(&dir).unwrap();
        let no_eos = CONFIG.replace(r#""eos_token_id": 106, "#, "");
        std::fs::write(dir.join("config.json"), no_eos).unwrap();
        std::fs::write(dir.join("generation_config.json"), "{ not json").unwrap();
        assert!(ZayaConfig::from_dir(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
