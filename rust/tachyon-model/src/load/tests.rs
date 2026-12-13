//! Loader tests. The checkpoint tests use the local Qwen4-35B-A3B artifact and
//! skip (pass) when it is absent; they read headers only, never weights.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use tachyon_core::DType;
use tachyon_core::config::{LayerType, ModelConfig};

use super::*;

/// Qwen4-35B-A3B 4-bit checkpoint dir (`TACHYON_QWEN4_DIR` overrides).
fn checkpoint_dir() -> Option<PathBuf> {
    let dir = crate::default_checkpoint_dir();
    (dir.join("model.safetensors.index.json").is_file()).then_some(dir)
}

fn need_checkpoint() -> Option<PathBuf> {
    let dir = checkpoint_dir();
    if dir.is_none() {
        eprintln!("loader test: checkpoint absent, skipped");
    }
    dir
}

fn temp_path(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tachyon-loader-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

fn write_safetensors(path: &Path, header: &str, payload: &[u8]) {
    let mut f = File::create(path).expect("create safetensors fixture");
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(payload).unwrap();
    f.flush().unwrap();
}

/// Synthetic store over one shard, for sanitize tests that need no real file.
fn synthetic_store(entries: &[(String, DType, Vec<usize>)]) -> Store {
    let mut tensors = BTreeMap::new();
    let mut raw = BTreeMap::new();
    let mut offset = 0u64;
    for (name, dtype, shape) in entries {
        let len = shape.iter().product::<usize>() as u64 * dtype.bytes() as u64;
        tensors.insert(
            name.clone(),
            TensorInfo {
                dtype: *dtype,
                shape: shape.clone(),
                offset,
                len,
            },
        );
        raw.insert(name.clone(), 0usize);
        offset += len;
    }
    let shard = Shard {
        path: PathBuf::from("synthetic.safetensors"),
        file_len: offset,
        header_len: 0,
        data_len: offset,
        tensors,
    };
    Store {
        dir: PathBuf::new(),
        shards: vec![shard],
        raw,
        index_total_bytes: Some(offset),
        index_total_parameters: None,
    }
}

fn entry(name: &str, dtype: DType, shape: &[usize]) -> (String, DType, Vec<usize>) {
    (name.to_string(), dtype, shape.to_vec())
}

#[test]
fn loader_config_matches_qwen4() {
    let Some(dir) = need_checkpoint() else {
        return;
    };
    let cfg = ModelConfig::from_dir(&dir).expect("parse config.json");

    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.num_experts, 256);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.moe_intermediate_size, 512);
    assert_eq!(cfg.shared_expert_intermediate_size, 512);
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_lowrank, 256);
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    assert_eq!(cfg.layer_types.len(), 40);
    assert_eq!(cfg.full_attention_layers(), 10);
    assert_eq!(cfg.layer_type(0), Some(LayerType::LinearAttention));
    assert_eq!(cfg.layer_type(3), Some(LayerType::FullAttention));
    assert_eq!(cfg.layer_type(39), Some(LayerType::FullAttention));
    assert_eq!(cfg.num_attention_heads, 16);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rope_dim, 64);
    assert_eq!(cfg.vocab_size, 248_320);
    assert_eq!(cfg.linear_attn.num_key_heads, 16);
    assert_eq!(cfg.linear_attn.num_value_heads, 32);
    assert!(cfg.has_ple(2));
    assert!(!cfg.has_ple(1));
    let quant = cfg.quantization.expect("quantization");
    assert_eq!(quant.group_size, 64);
    assert_eq!(quant.bits, 4);
    assert_eq!(quant.mode, "affine");
}

#[test]
fn loader_reads_index_and_seven_shards() {
    let Some(dir) = need_checkpoint() else {
        return;
    };
    let store = load_dir(&dir).expect("load index + shard headers");

    assert_eq!(store.shard_count(), 7);
    assert_eq!(store.tensor_count(), 2604);
    assert_eq!(store.shard_bytes(), 32_154_633_936);
    assert_eq!(store.tensor_bytes(), 32_154_633_936);
    assert_eq!(store.index_total_bytes, Some(32_154_633_936));
    assert_eq!(store.index_total_parameters, Some(55_964_571_376));

    let (shard, info) = store.locate("lm_head.weight").expect("lm_head.weight");
    assert!(shard.path.ends_with("model-00007-of-00007.safetensors"));
    assert_eq!(info.dtype, DType::U32);
    assert_eq!(info.shape, vec![248_320, 256]);
    assert_eq!(info.len, 254_279_680);
    assert_eq!(info.offset, shard.data_start() + 798_113_024);

    println!(
        "loader: {} shards, {} raw tensors, {} bytes ({:.2} GB)",
        store.shard_count(),
        store.tensor_count(),
        store.shard_bytes(),
        store.shard_bytes() as f64 / 1e9
    );
}

#[test]
fn loader_sanitize_excludes_vision_and_merges_ngram() {
    let Some(dir) = need_checkpoint() else {
        return;
    };
    let store = load_dir(&dir).expect("load headers");
    let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");

    assert!(
        map.tensors.keys().all(|k| !k.contains("vision_tower")),
        "vision tensors leaked into the weight map"
    );
    assert!(!map.tensors.keys().any(|k| k.contains("language_model")));
    assert_eq!(map.skipped_vision, 333);
    assert_eq!(map.skipped_vision_bytes, 893_142_496);
    assert_eq!(map.source_tensors, 2_271);
    assert_eq!(map.len(), 2_226);
    assert_eq!(map.merged, 3);
    assert_eq!(map.total_bytes, 31_261_491_440);

    let ngram = map
        .get("model.layers.1.ple.ple_embedding.ngram_embedding.weight")
        .expect("merged ngram weight");
    assert_eq!(ngram.dtype, DType::U32);
    assert_eq!(ngram.shape, vec![160_003_086, 16]);
    assert_eq!(ngram.segments.len(), 16);
    assert_eq!(ngram.nbytes(), 10_240_197_504);
    assert!(
        map.get("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight")
            .is_none()
    );

    println!(
        "loader: {} logical tensors, {} bytes ({:.2} GB), vision dropped {} tensors / {} bytes",
        map.len(),
        map.total_bytes,
        map.total_bytes as f64 / 1e9,
        map.skipped_vision,
        map.skipped_vision_bytes
    );
}

#[test]
fn loader_expert_split_is_contiguous() {
    let Some(dir) = need_checkpoint() else {
        return;
    };
    let store = load_dir(&dir).expect("load headers");
    let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
    let cfg = ModelConfig::from_dir(&dir).expect("config");

    for layer in 0..cfg.num_hidden_layers {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let name = format!("model.layers.{layer}.mlp.switch_mlp.{proj}.weight");
            let view = map.get(&name).unwrap_or_else(|| panic!("{name} missing"));
            assert_eq!(view.shape[0], cfg.num_experts, "{name}");
        }
    }

    let fused = map
        .get("model.layers.0.mlp.switch_mlp.gate_proj.weight")
        .expect("stacked gate_proj");
    let experts = fused.split_experts().expect("split experts");
    assert_eq!(experts.len(), cfg.num_experts);
    assert_eq!(
        experts.iter().map(|e| e.nbytes()).sum::<u64>(),
        fused.nbytes()
    );
    assert_eq!(experts[0].shape, vec![512, 256]);
    assert_eq!(experts[0].segments[0].offset, fused.segments[0].offset);
    assert_eq!(
        experts[1].segments[0].offset,
        fused.segments[0].offset + 512 * 256 * 4
    );
    assert_eq!(experts[0].segments[0].len, 512 * 256 * 4);
}

#[test]
fn loader_sanitize_synthetic_gate_up_and_norm_fold() {
    let store = synthetic_store(&[
        entry(
            "model.layers.0.mlp.switch_mlp.gate_up_proj.weight",
            DType::U32,
            &[4, 8, 4],
        ),
        entry("model.layers.0.input_layernorm.weight", DType::BF16, &[8]),
    ]);

    let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
    assert!(
        map.get("model.layers.0.mlp.switch_mlp.gate_up_proj.weight")
            .is_none()
    );
    let gate = map
        .get("model.layers.0.mlp.switch_mlp.gate_proj.weight")
        .expect("gate");
    let up = map
        .get("model.layers.0.mlp.switch_mlp.up_proj.weight")
        .expect("up");
    assert_eq!(gate.shape, vec![4, 4, 4]);
    assert_eq!(up.shape, vec![4, 4, 4]);
    assert_eq!(gate.segments.len(), 4);
    assert_eq!(up.segments.len(), 4);
    assert_eq!(gate.nbytes() + up.nbytes(), 4 * 8 * 4 * 4);
    for (i, (g, u)) in gate.segments.iter().zip(&up.segments).enumerate() {
        assert_eq!(u.offset, g.offset + g.len, "expert {i} halves");
    }
    assert_eq!(
        map.get("model.layers.0.input_layernorm.weight")
            .unwrap()
            .fold,
        Fold::None
    );

    let folded = sanitize(
        &store,
        &SanitizeOptions {
            fold_plus_one_norms: true,
            ..SanitizeOptions::default()
        },
    )
    .expect("sanitize with 1+w fold");
    assert_eq!(
        folded
            .get("model.layers.0.input_layernorm.weight")
            .unwrap()
            .fold,
        Fold::AddOne
    );
}

#[test]
fn loader_maps_language_model_prefix() {
    let store = synthetic_store(&[entry(
        "model.language_model.layers.0.input_layernorm.weight",
        DType::BF16,
        &[8],
    )]);
    let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
    assert_eq!(map.len(), 1);
    assert!(map.get("model.layers.0.input_layernorm.weight").is_some());
    assert!(
        map.get("model.language_model.layers.0.input_layernorm.weight")
            .is_none()
    );
}

#[test]
fn loader_merges_ngram_parts_in_index_order() {
    let store = synthetic_store(&[
        entry(
            "model.layers.1.ple.ple_embedding.ngram_embedding.1.weight",
            DType::F32,
            &[5, 4],
        ),
        entry(
            "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
            DType::F32,
            &[3, 4],
        ),
    ]);
    let map = sanitize(&store, &SanitizeOptions::default()).expect("sanitize");
    let merged = map
        .get("model.layers.1.ple.ple_embedding.ngram_embedding.weight")
        .expect("merged");
    assert_eq!(merged.shape, vec![8, 4]);
    assert_eq!(merged.segments.len(), 2);
    // Part 0 lives at offset 0 (3 rows) and part 1 at offset 48 (5 rows).
    assert_eq!(merged.segments[0].offset, 80);
    assert_eq!(merged.segments[1].offset, 0);
    assert_eq!(merged.nbytes(), 8 * 4 * 4);
}

#[test]
fn loader_rejects_malformed_offsets() {
    let short = temp_path("short");
    write_safetensors(
        &short,
        r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#,
        &[0u8; 8],
    );
    match load_file(&short) {
        Err(LoadError::Format { .. }) => {}
        other => panic!("expected shape/offset mismatch, got {other:?}"),
    }

    let past_end = temp_path("past-end");
    write_safetensors(
        &past_end,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,16]}}"#,
        &[0u8; 4],
    );
    match load_file(&past_end) {
        Err(LoadError::Format { .. }) => {}
        other => panic!("expected out-of-file offset, got {other:?}"),
    }

    let overlap = temp_path("overlap");
    write_safetensors(
        &overlap,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#,
        &[0u8; 8],
    );
    match load_file(&overlap) {
        Err(LoadError::Format { .. }) => {}
        other => panic!("expected overlapping ranges, got {other:?}"),
    }

    let _ = std::fs::remove_file(short);
    let _ = std::fs::remove_file(past_end);
    let _ = std::fs::remove_file(overlap);
}

#[test]
fn loader_rejects_pickle() {
    let pickle_magic = temp_path("pickle");
    let mut f = File::create(&pickle_magic).unwrap();
    f.write_all(&[0x80, 0x04, 0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        .unwrap();
    drop(f);
    match load_file(&pickle_magic) {
        Err(LoadError::Pickle { .. }) => {}
        other => panic!("expected pickle rejection, got {other:?}"),
    }

    let torch_bin = temp_path("torch").with_extension("bin");
    write_safetensors(
        &torch_bin,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    match load_file(&torch_bin) {
        Err(LoadError::Pickle { .. }) => {}
        other => panic!("expected .bin rejection, got {other:?}"),
    }

    let _ = std::fs::remove_file(pickle_magic);
    let _ = std::fs::remove_file(torch_bin);
}

#[test]
fn loader_loads_single_shard_file() {
    let path = temp_path("single");
    let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"U32","shape":[1],"data_offsets":[8,12]}}"#;
    let mut payload = Vec::new();
    payload.extend_from_slice(&1.0f32.to_le_bytes());
    payload.extend_from_slice(&2.0f32.to_le_bytes());
    payload.extend_from_slice(&7u32.to_le_bytes());
    write_safetensors(&path, header, &payload);

    let store = load_file(&path).expect("single file");
    assert_eq!(store.tensor_count(), 2);
    assert_eq!(store.shard_count(), 1);
    assert_eq!(store.shard_bytes(), 12);
    let (_, info) = store.locate("b").unwrap();
    assert_eq!(info.dtype, DType::U32);
    assert_eq!(&store.read_raw("b").unwrap(), &7u32.to_le_bytes());
    assert_eq!(&store.read_raw("a").unwrap(), &payload[..8]);

    let _ = std::fs::remove_file(path);
}

/// An indexed checkpoint of F32 tensors; `shard_of[i]` is the shard of
/// tensor `i`.
fn write_checkpoint(dir: &Path, tensors: &[(&str, Vec<f32>)], shard_of: &[usize]) {
    std::fs::create_dir_all(dir).unwrap();
    let shards = shard_of.iter().max().map_or(1, |m| m + 1);
    let mut weight_map = BTreeMap::new();
    for shard in 0..shards {
        let file = format!("model-{:05}-of-{shards:05}.safetensors", shard + 1);
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for ((name, values), _) in tensors.iter().zip(shard_of).filter(|(_, s)| **s == shard) {
            let start = payload.len();
            for v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [values.len()],
                    "data_offsets": [start, payload.len()],
                }),
            );
            weight_map.insert(name.to_string(), file.clone());
        }
        let header = serde_json::Value::Object(header).to_string();
        write_safetensors(&dir.join(&file), &header, &payload);
    }
    let index = serde_json::json!({ "weight_map": weight_map }).to_string();
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
}

/// `big` is 8 KiB (sampled), `mid` 6000 bytes (sampled), `small` 16 bytes (whole).
fn id_tensors() -> Vec<(&'static str, Vec<f32>)> {
    vec![
        ("big", (0..2048).map(|i| i as f32).collect()),
        ("mid", (0..1500).map(|i| -(i as f32)).collect()),
        ("small", vec![1.0, 2.0, 3.0, 4.0]),
    ]
}

#[test]
fn checkpoint_id_is_stable_for_one_directory() {
    let dir = temp_path("id-stable");
    write_checkpoint(&dir, &id_tensors(), &[0, 0, 0]);
    let one = checkpoint_id(&dir).expect("checkpoint id");
    assert_eq!(one.len(), 16);
    assert!(one.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(checkpoint_id(&dir).expect("checkpoint id"), one);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "reads sampled weight bytes of ~/.cache/qwen4-35b (TACHYON_QWEN4_DIR)"]
fn checkpoint_id_of_the_local_checkpoint() {
    let Some(dir) = need_checkpoint() else { return };
    let started = std::time::Instant::now();
    let id = checkpoint_id(&dir).expect("checkpoint id");
    eprintln!("checkpoint {id} in {:.2}s", started.elapsed().as_secs_f64());
    assert_eq!(id.len(), 16);
    assert_eq!(checkpoint_id(&dir).unwrap(), id);
}
