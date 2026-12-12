//! Contract: seed-derived index tables are deterministic.
//!
//! Qwen4's PLE n-gram tables are built from `seed` at config parse time and are
//! the multipliers/offsets a `gather_qmm` lookup reads. They are pure integer
//! data, so determinism can be pinned without loading the checkpoint: the same
//! seed must produce identical tables on every parse, on every thread, and a
//! different seed must move them. No model weights, no MLX.
//!
//! Production code is unchanged: this exercises the public
//! `Qwen4Config::from_json_str` seam.

use serde_json::{Value, json};
use tachyon_model::qwen4::Qwen4Config;

fn text_config(seed: u64) -> Value {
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
        "ple_layer_ids": [1, 3],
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
        "tie_word_embeddings": true,
        "ngram_size": 2,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 64,
        "ple_conv_kernel_size": 4,
        "seed": seed,
        "eos_token_id": 151645
    })
}

fn config_json(seed: u64) -> String {
    json!({
        "text_config": text_config(seed),
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
    })
    .to_string()
}

fn config(seed: u64) -> Qwen4Config {
    Qwen4Config::from_json_str(&config_json(seed)).expect("valid qwen4 config")
}

/// The qmm-facing table data of every PLE site, in layer order.
#[allow(clippy::type_complexity)]
fn tables(cfg: &Qwen4Config) -> Vec<(usize, usize, Vec<usize>, Vec<usize>, Vec<i64>)> {
    cfg.ple
        .iter()
        .map(|ple| {
            let ngram = &ple.ngram;
            (
                ple.layer,
                ngram.head_dim,
                ngram.vocab_sizes.clone(),
                ngram.offsets.clone(),
                ngram.multipliers.clone(),
            )
        })
        .collect()
}

#[test]
fn same_seed_parses_to_identical_tables() {
    let first = config(1234);
    let second = config(1234);
    assert_eq!(first.ple.len(), 2);
    assert_eq!(tables(&first), tables(&second));
    assert_eq!(first.ple[0].ngram.size, 2);
    assert_eq!(first.ple[0].state_len, 6);
    assert_eq!(first.ple[0].ngram.heads, 2);
    // Every multiplier is odd so `token * multiplier` stays exact.
    for ple in &first.ple {
        assert!(ple.ngram.multipliers.iter().all(|m| m % 2 == 1));
    }
}

#[test]
fn tables_are_identical_across_threads() {
    let expected = tables(&config(1234));
    let json = config_json(1234);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let json = json.clone();
            std::thread::spawn(move || {
                let cfg = Qwen4Config::from_json_str(&json).expect("parse in thread");
                tables(&cfg)
            })
        })
        .collect();
    for handle in handles {
        assert_eq!(handle.join().expect("thread"), expected);
    }
}

#[test]
fn different_seed_moves_the_multipliers_only() {
    let low = config(1234);
    let high = config(1235);
    // Geometry (row counts, offsets) is seed-independent.
    let geometry = |cfg: &Qwen4Config| {
        cfg.ple
            .iter()
            .map(|p| {
                (
                    p.layer,
                    p.ngram.vocab_sizes.clone(),
                    p.ngram.offsets.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(geometry(&low), geometry(&high));
    let changed = low
        .ple
        .iter()
        .zip(&high.ple)
        .any(|(a, b)| a.ngram.multipliers != b.ngram.multipliers);
    assert!(changed, "seed must feed the multipliers");
}

#[test]
fn seed_mixing_is_per_ple_site() {
    let cfg = config(1234);
    assert_ne!(
        cfg.ple[0].ngram.multipliers, cfg.ple[1].ngram.multipliers,
        "each PLE site must get its own seed stream"
    );
}
