//! Unit: tokenizer and chat-prompt rendering on a hermetic fixture.
//!
//! The fixture is a hand-written `tokenizer.json` (WordLevel + added special
//! tokens). No checkpoint and no 32 GB model is involved.

use tachyon_model::tokenizer::{DEFAULT_REASONING_EFFORT, Tokenizer, render_chat_prompt};
use tachyon_testkit::{ScratchFile, data_dir};

fn fixture() -> Tokenizer {
    Tokenizer::from_file(data_dir().join("tokenizer_fixture.json")).expect("load fixture")
}

#[test]
fn chat_prompt_matches_the_template_exactly() {
    let rendered = render_chat_prompt("hello world");
    assert_eq!(
        rendered,
        format!(
            "<|im_start|>system\n\
             Reasoning effort is set to {DEFAULT_REASONING_EFFORT}.<|im_end|>\n\
             <|im_start|>user\n\
             hello world<|im_end|>\n\
             <|im_start|>assistant\n\
             <think>"
        )
    );
    assert!(rendered.ends_with("\n<think>"));
    assert!(rendered.starts_with("<|im_start|>system\n"));
}

#[test]
fn encode_uses_fixture_vocab_and_keeps_special_tokens() {
    let tok = fixture();
    assert_eq!(tok.encode("hello world"), vec![1, 2]);
    assert_eq!(tok.encode("the quick brown fox"), vec![3, 4, 5, 6]);
    assert_eq!(
        tok.encode("hello <|im_start|>world<|im_end|>"),
        vec![1, 7, 2, 8]
    );
    assert_eq!(tok.encode("  hello\tworld\n"), vec![1, 2]);
    assert_eq!(tok.encode(""), Vec::<u32>::new());
    // WhitespaceSplit: unknown words are one `<unk>` each.
    assert_eq!(tok.encode("héllo wörld"), vec![0, 0]);
}

#[test]
fn decode_roundtrips_plain_text() {
    let tok = fixture();
    assert_eq!(tok.decode(tok.encode("hello world")), "hello world");
    assert_eq!(
        tok.decode(tok.encode("the quick brown fox")),
        "the quick brown fox"
    );
}

#[test]
fn decode_keeps_special_tokens() {
    let tok = fixture();
    assert_eq!(
        tok.decode(vec![1, 7, 2, 8]),
        "hello <|im_start|> world <|im_end|>"
    );
}

#[test]
fn encode_chat_prompt_is_render_then_encode() {
    let tok = fixture();
    for user in ["hello world", "the quick brown fox", ""] {
        assert_eq!(
            tok.encode_chat_prompt(user),
            tok.encode(&render_chat_prompt(user))
        );
    }
}

#[test]
fn missing_tokenizer_file_is_an_io_error() {
    let err = Tokenizer::from_file("/nonexistent/tachyon-testkit/tokenizer.json")
        .err()
        .expect("missing file must not panic");
    let text = err.to_string();
    assert!(text.contains("tokenizer"), "unexpected error: {text}");
}

#[test]
fn malformed_tokenizer_json_is_an_error() {
    let scratch = ScratchFile::write("unit-bad-tokenizer.json", b"{not json").expect("scratch");
    assert!(Tokenizer::from_file(scratch.path()).is_err());
}
