//! Unit: Qwen4 config parsing (`tachyon_core::config::ModelConfig`).

use serde_json::{Value, json};
use tachyon_core::config::{LayerType, ModelConfig};
use tachyon_testkit::ScratchFile;

fn text_config() -> Value {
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
        "tie_word_embeddings": true
    })
}

fn parse(value: &Value) -> Result<ModelConfig, tachyon_core::Error> {
    ModelConfig::from_json_str(&value.to_string())
}

#[test]
fn parses_bare_text_config() {
    let cfg = parse(&text_config()).expect("valid config");
    assert_eq!(cfg.hidden_size, 128);
    assert_eq!(cfg.num_hidden_layers, 4);
    assert_eq!(cfg.head_dim, 32);
    assert_eq!(cfg.rope_dim, 8);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.full_attention_layers(), 1);
    assert_eq!(cfg.layer_type(0), Some(LayerType::LinearAttention));
    assert_eq!(cfg.layer_type(3), Some(LayerType::FullAttention));
    assert!(cfg.is_full_attention(3));
    assert!(!cfg.is_linear_attention(3));
    assert!(cfg.has_ple(1));
    assert!(!cfg.has_ple(0));
    assert_eq!(cfg.layer_type(4), None);
    assert!(cfg.tie_word_embeddings);
    assert!(cfg.quantization.is_none());
    assert_eq!(cfg.linear_attn.num_key_heads, 2);
    assert_eq!(cfg.linear_attn.value_head_dim, 16);
    assert_eq!(cfg.linear_attn.conv_kernel_dim, 4);
}

#[test]
fn parses_vision_wrapper_and_quantization() {
    let value = json!({
        "text_config": text_config(),
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
    });
    let cfg = parse(&value).expect("valid wrapper config");
    let quant = cfg.quantization.expect("quantization parsed");
    assert_eq!(quant.group_size, 64);
    assert_eq!(quant.bits, 4);
    assert_eq!(quant.mode, "affine");
    assert!((quant.bytes_per_param() - (0.5 + 2.0 / 64.0)).abs() < 1e-12);
}

#[test]
fn derives_head_dim_from_hidden_size_when_absent() {
    let mut value = text_config();
    value.as_object_mut().unwrap().remove("head_dim");
    let cfg = parse(&value).unwrap();
    assert_eq!(cfg.head_dim, 32);
}

#[test]
fn rejects_layer_type_count_mismatch() {
    let mut value = text_config();
    value["num_hidden_layers"] = json!(8);
    let err = parse(&value).unwrap_err().to_string();
    assert!(err.contains("layer_types"), "unexpected error: {err}");
}

#[test]
fn rejects_zero_layers_and_zero_heads() {
    let mut value = text_config();
    value["num_hidden_layers"] = json!(0);
    value["layer_types"] = json!([]);
    assert!(parse(&value).is_err());

    let mut value = text_config();
    value["num_attention_heads"] = json!(0);
    assert!(parse(&value).is_err());

    let mut value = text_config();
    value["hidden_size"] = json!(0);
    value["head_dim"] = json!(0);
    assert!(parse(&value).is_err());
}

#[test]
fn rejects_out_of_range_ple_layer() {
    let mut value = text_config();
    value["ple_layer_ids"] = json!([99]);
    let err = parse(&value).unwrap_err().to_string();
    assert!(err.contains("ple_layer_id"), "unexpected error: {err}");
}

#[test]
fn rejects_top_k_larger_than_expert_count() {
    let mut value = text_config();
    value["num_experts"] = json!(2);
    value["num_experts_per_tok"] = json!(3);
    let err = parse(&value).unwrap_err().to_string();
    assert!(
        err.contains("routing") || err.contains("experts"),
        "unexpected error: {err}"
    );
}

#[test]
fn rejects_bad_rope_factor() {
    for factor in [0.0, 2.0] {
        let mut value = text_config();
        value["rope_parameters"] = json!({"partial_rotary_factor": factor});
        assert!(parse(&value).is_err(), "factor {factor} should be rejected");
    }
}

#[test]
fn rejects_bad_quantization() {
    for quant in [
        json!({"group_size": 0, "bits": 4, "mode": "affine"}),
        json!({"group_size": 64, "bits": 0, "mode": "affine"}),
        json!({"group_size": 64, "bits": 9, "mode": "affine"}),
        json!({"group_size": 64, "bits": 4, "mode": ""}),
    ] {
        let value = json!({"text_config": text_config(), "quantization_config": quant});
        assert!(parse(&value).is_err());
    }
}

#[test]
fn rejects_non_object_text_config_and_malformed_json() {
    let value = json!({"text_config": 7});
    assert!(parse(&value).is_err());
    assert!(ModelConfig::from_json_str("{not json").is_err());
}

#[test]
fn reads_from_file_and_directory() {
    let scratch = ScratchFile::write("config.json", text_config().to_string().as_bytes()).unwrap();
    let cfg = ModelConfig::from_file(scratch.path()).expect("from_file");
    assert_eq!(cfg.num_hidden_layers, 4);

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), text_config().to_string()).unwrap();
    let cfg = ModelConfig::from_dir(dir.path()).expect("from_dir");
    assert_eq!(cfg.vocab_size, 128);
}
