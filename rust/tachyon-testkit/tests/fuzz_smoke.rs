//! Fuzz smoke: the cargo-fuzz corpus plus deterministic mutations must never
//! panic the loader header, tokenizer, or config parsers.
//!
//! This is the hermetic alternative to a libFuzzer run; `fuzz/fuzz.sh` runs the
//! same harnesses under cargo-fuzz when nightly + cargo-fuzz are available.

use std::path::Path;

use tachyon_core::config::ModelConfig;
use tachyon_model::load;
use tachyon_model::tokenizer::Tokenizer;
use tachyon_testkit::fuzz::{check_config_json, check_loader_header, check_tokenizer_json, mutate};
use tachyon_testkit::manifest_dir;

fn corpus_dir(kind: &str) -> std::path::PathBuf {
    manifest_dir().join("fuzz").join("corpus").join(kind)
}

fn seeds(kind: &str) -> Vec<Vec<u8>> {
    let dir = corpus_dir(kind);
    let mut out = Vec::new();
    let entries =
        std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read corpus {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.unwrap().path();
        out.push(std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())));
    }
    assert!(!out.is_empty(), "corpus {kind} is empty");
    out
}

fn check(kind: &str, bytes: &[u8]) {
    match kind {
        "loader_header" => check_loader_header(bytes),
        "tokenizer" => check_tokenizer_json(bytes),
        "config" => check_config_json(bytes),
        other => panic!("unknown corpus {other}"),
    }
}

#[test]
fn corpus_seeds_never_panic() {
    for kind in ["loader_header", "tokenizer", "config"] {
        for seed in seeds(kind) {
            check(kind, &seed);
        }
    }
}

#[test]
fn valid_fixture_seeds_parse() {
    let fixture = tachyon_testkit::data_dir().join("tokenizer_fixture.json");
    assert!(Tokenizer::from_file(&fixture).is_ok());

    let valid = corpus_dir("config").join("valid_text.json");
    let text = std::fs::read_to_string(valid).unwrap();
    assert!(ModelConfig::from_json_str(&text).is_ok());

    let shard = corpus_dir("loader_header").join("valid_f32.safetensors");
    assert!(load::load_file(&shard).is_ok());
}

#[test]
fn deterministic_mutations_never_panic() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for kind in ["loader_header", "tokenizer", "config"] {
        for seed in seeds(kind) {
            let mut candidate = seed.clone();
            for _ in 0..12 {
                candidate = mutate(&mut state, &candidate);
                assert!(candidate.len() <= 8_192, "mutation grew past the cap");
                check(kind, &candidate);
            }
        }
    }
}

#[test]
fn mutation_moves_are_reproducible_and_bounded() {
    let input = b"hello world".to_vec();
    let mut a = 42u64;
    let mut b = 42u64;
    for _ in 0..64 {
        let left = mutate(&mut a, &input);
        let right = mutate(&mut b, &input);
        assert_eq!(left, right);
        assert!(left.len() <= 8_192);
    }
    assert_ne!(a, 42);
}

#[test]
fn corpus_directories_are_populated() {
    for kind in ["loader_header", "tokenizer", "config"] {
        let dir = corpus_dir(kind);
        assert!(
            Path::new(&dir).is_dir(),
            "missing corpus dir {}",
            dir.display()
        );
        assert!(std::fs::read_dir(&dir).unwrap().count() >= 3);
    }
}
