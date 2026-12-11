//! Differential: Rust tokenizer vs Python-generated golden JSON.
//!
//! Two layers:
//! 1. hermetic fixture (`data/tokenizer_fixture.json`) — always runs;
//! 2. the real Qwen4 tokenizer JSON — runs only when `TACHYON_TOKENIZER` (or
//!    the default cache path) exists. Only `tokenizer.json` is read; no model
//!    weights, no `Model::load_dir`.
//!
//! Goldens are produced by `scripts/generate_goldens.py` with the Python
//! `tokenizers`/`transformers` packages.

use std::path::PathBuf;

use serde_json::Value;
use tachyon_model::tokenizer::{Tokenizer, render_chat_prompt};
use tachyon_testkit::{data_dir, read_golden};

fn default_qwen_tokenizer() -> PathBuf {
    tachyon_model::default_checkpoint_dir().join("tokenizer.json")
}

fn ids_of(case: &Value) -> Vec<u32> {
    case["ids"]
        .as_array()
        .expect("golden ids")
        .iter()
        .map(|v| v.as_u64().expect("id is u64") as u32)
        .collect()
}

fn tokens_of(case: &Value) -> Vec<String> {
    case["tokens"]
        .as_array()
        .expect("golden tokens")
        .iter()
        .map(|v| v.as_str().expect("token is string").to_owned())
        .collect()
}

fn text_of(case: &Value) -> &str {
    case["text"].as_str().expect("golden text")
}

fn qwen_tokenizer_path() -> Option<PathBuf> {
    let path = std::env::var("TACHYON_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default_qwen_tokenizer());
    path.is_file().then_some(path)
}

#[test]
fn fixture_ids_tokens_and_decoded_text_match_python() {
    let fixture = data_dir().join("tokenizer_fixture.json");
    let wrapper = Tokenizer::from_file(&fixture).expect("wrapper loads fixture");
    let raw = tokenizers::Tokenizer::from_file(&fixture).expect("raw loads fixture");
    let golden = read_golden("tokenizer_fixture.golden.json");
    let cases = golden["cases"].as_array().expect("cases");

    assert!(!cases.is_empty());
    for case in cases {
        let text = text_of(case);
        let ids = ids_of(case);

        let enc = raw.encode(text, false).expect("raw encode");
        assert_eq!(enc.get_ids(), ids, "ids differ for {text:?}");
        assert_eq!(
            enc.get_tokens(),
            tokens_of(case),
            "tokens differ for {text:?}"
        );

        assert_eq!(wrapper.encode(text), ids, "wrapper ids differ for {text:?}");
        assert_eq!(
            wrapper.decode(&ids),
            case["decoded"].as_str().unwrap(),
            "decoded text differs for {text:?}"
        );
    }
}

#[test]
fn real_qwen_tokenizer_matches_python_golden() {
    let Some(path) = qwen_tokenizer_path() else {
        eprintln!(
            "skipping real Qwen tokenizer differential: {} not present",
            default_qwen_tokenizer().display()
        );
        return;
    };

    let golden = read_golden("qwen4_tokenizer.golden.json");
    let wrapper = Tokenizer::from_file(&path).expect("wrapper loads qwen tokenizer");
    let raw = tokenizers::Tokenizer::from_file(&path).expect("raw loads qwen tokenizer");

    let cases = golden["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let text = text_of(case);
        let ids = ids_of(case);
        assert_eq!(wrapper.encode(text), ids, "ids differ for {text:?}");
        assert_eq!(
            wrapper.decode(&ids),
            case["decoded"].as_str().unwrap(),
            "decoded text differs for {text:?}"
        );
        let enc = raw.encode(text, false).expect("raw encode");
        assert_eq!(
            enc.get_tokens(),
            tokens_of(case),
            "tokens differ for {text:?}"
        );
    }

    let chat_cases = golden["chat"].as_array().expect("chat cases");
    assert!(!chat_cases.is_empty());
    for case in chat_cases {
        let user = case["user"].as_str().unwrap();
        let ids = ids_of(case);
        let rendered = render_chat_prompt(user);
        assert_eq!(
            rendered,
            case["rendered"].as_str().unwrap(),
            "chat template rendering differs for {user:?}"
        );
        assert_eq!(
            wrapper.encode_chat_prompt(user),
            ids,
            "chat prompt ids differ for {user:?}"
        );
        assert_eq!(
            wrapper.decode(&ids),
            case["decoded"].as_str().unwrap(),
            "chat prompt decoded text differs for {user:?}"
        );
    }
}
