//! Qwen4 tokenizer and the minimal chat template used by the engine.
//!
//! The tokenizer is HF `tokenizer.json`, loaded through `tokenizers` with no
//! added prefix space and no special-token post-processing. Special tokens
//! (`<|im_start|>`, `<|im_end|>`, and the `<think>`/`</think>` tags) are part of the added vocabulary,
//! so they are matched atomically whenever they appear in the rendered text.

use std::path::Path;

use tachyon_core::Error;
use tokenizers::Tokenizer as Inner;

/// Default reasoning effort baked into the chat template.
pub const DEFAULT_REASONING_EFFORT: &str = "high";

/// Refuse a `tokenizer.json` larger than this before handing it to
/// `tokenizers`, which would otherwise parse an arbitrarily large file whole.
const MAX_TOKENIZER_BYTES: u64 = 256 * 1024 * 1024;

/// Qwen4 tokenizer.
pub struct Tokenizer {
    inner: Inner,
}

impl Tokenizer {
    /// Load a HF `tokenizer.json`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        // `tokenizers` 0.21.4 can panic inside its decoder constructor on
        // malformed JSON (fuzz finding `tokenizer_decoder_panic.json`). A bad
        // file must be an error, never a process abort.
        let path = path.as_ref();
        let len = std::fs::metadata(path)
            .map_err(|e| Error::Io(format!("tokenizer {}: {e}", path.display())))?
            .len();
        if len > MAX_TOKENIZER_BYTES {
            return Err(Error::Io(format!(
                "tokenizer {}: {len} bytes exceeds the {MAX_TOKENIZER_BYTES}-byte cap",
                path.display()
            )));
        }
        let inner =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Inner::from_file(path)))
                .map_err(|_| Error::Io("tokenizer: constructor panicked on malformed JSON".into()))?
                .map_err(|e| Error::Io(format!("tokenizer: {e}")))?;
        Ok(Self { inner })
    }

    /// Whether bytes outside the vocabulary are tokens of their own
    /// (SentencePiece byte fallback). Such a tokenizer decodes an unfinished
    /// k-byte character to k U+FFFD; byte-level BPE decodes it to one.
    pub fn byte_fallback(&self) -> bool {
        match self.inner.get_model() {
            tokenizers::models::ModelWrapper::BPE(bpe) => bpe.byte_fallback,
            tokenizers::models::ModelWrapper::Unigram(unigram) => unigram.byte_fallback(),
            _ => false,
        }
    }

    /// Tokenize text without adding BOS/EOS. Special tokens in the text are
    /// kept as their single ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let encoding = self
            .inner
            .encode(text, false)
            .expect("tokenizer encode cannot fail without truncation/padding");
        encoding.get_ids().to_vec()
    }

    /// Decode ids, keeping special tokens so `decode(encode(x)) == x` for
    /// rendered chat prompts.
    pub fn decode(&self, ids: impl AsRef<[u32]>) -> String {
        self.inner
            .decode(ids.as_ref(), false)
            .expect("tokenizer decode cannot fail")
    }

    /// Id of an exact token string (special tokens included).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Raw bytes of every token id, and whether it is an added (special)
    /// token. Byte-level BPE pieces are mapped back through the GPT-2 byte
    /// alphabet, so multi-byte characters split across tokens keep their
    /// exact bytes. Ids without a token map to empty bytes.
    pub fn token_table(&self) -> Vec<(Vec<u8>, bool)> {
        let unicode_to_byte = byte_decoder();
        let added = self.inner.get_added_tokens_decoder();
        let size = self
            .vocab_size()
            .max(added.keys().map(|k| *k as usize + 1).max().unwrap_or(0));
        (0..size as u32)
            .map(|id| {
                if let Some(token) = added.get(&id) {
                    return (token.content.as_bytes().to_vec(), token.special);
                }
                match self.inner.id_to_token(id) {
                    Some(piece) => {
                        let mut bytes = Vec::with_capacity(piece.len());
                        for ch in piece.chars() {
                            match unicode_to_byte.get(&ch) {
                                Some(b) => bytes.push(*b),
                                None => {
                                    let mut buf = [0u8; 4];
                                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                }
                            }
                        }
                        (bytes, false)
                    }
                    None => (Vec::new(), false),
                }
            })
            .collect()
    }

    /// Render the single-user chat prompt and tokenize it.
    pub fn encode_chat_prompt(&self, user_content: &str) -> Vec<u32> {
        self.encode(&render_chat_prompt(user_content))
    }

    /// [`Self::encode_chat_prompt`] with reasoning off: the answer starts
    /// right after an empty think block.
    pub fn encode_chat_prompt_off(&self, user_content: &str) -> Vec<u32> {
        self.encode(&render_chat_prompt_off(user_content))
    }
}

/// Render the one-user prompt exactly as the Qwen4 Jinja template does with its
/// defaults (`enable_thinking` unset, `reasoning_effort` unset -> `high`).
///
/// Full Jinja semantics (tools, history, media, reasoning traces) are later.
pub fn render_chat_prompt(user_content: &str) -> String {
    format!(
        "<|im_start|>system\n\
         Reasoning effort is set to {DEFAULT_REASONING_EFFORT}.<|im_end|>\n\
         <|im_start|>user\n\
         {user_content}<|im_end|>\n\
         <|im_start|>assistant\n\
         <think>"
    )
}

/// The template with `reasoning_effort = off`: `<think></think>` is part of the
/// generation prompt, so the first generated token is the answer's.
pub fn render_chat_prompt_off(user_content: &str) -> String {
    format!(
        "<|im_start|>system\n\
         Reasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\n\
         {user_content}<|im_end|>\n\
         <|im_start|>assistant\n\
         <think></think>"
    )
}

/// Inverse of GPT-2's `bytes_to_unicode`: printable bytes map to themselves,
/// the rest to code points from U+0100 upwards.
fn byte_decoder() -> std::collections::HashMap<char, u8> {
    let mut printable: Vec<u8> = (b'!'..=b'~').collect();
    printable.extend(0xA1u8..=0xAC);
    printable.extend(0xAEu8..=0xFF);
    let mut map = std::collections::HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if printable.contains(&b) {
            map.insert(char::from(b), b);
        } else {
            map.insert(char::from_u32(256 + extra).unwrap(), b);
            extra += 1;
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER: &str = "Write a short Python function that reverses a linked list.";
    // Golden from Python:
    // tokenizer.apply_chat_template([{"role": "user", "content": USER}],
    //                               add_generation_prompt=True)
    const GOLDEN: [u32; 34] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 7734, 264, 2716, 12654, 709, 421, 16915, 287, 264, 10278, 1103, 13, 248046, 198,
        248045, 74455, 198, 248068,
    ];

    fn tokenizer() -> Option<Tokenizer> {
        let path = std::env::var_os("TACHYON_TOKENIZER")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| crate::default_checkpoint_dir().join("tokenizer.json"));
        if !path.exists() {
            eprintln!("qwen4 tokenizer absent, skipped");
            return None;
        }
        Some(Tokenizer::from_file(path).expect("load tokenizer.json"))
    }

    #[test]
    fn chat_prompt_ids_match_python_chat_template() {
        let Some(tok) = tokenizer() else { return };
        let ids = tok.encode_chat_prompt(USER);
        assert_eq!(ids.len(), 34, "token count: {ids:?}");
        assert_eq!(ids, GOLDEN, "ids differ from Python golden");
    }

    #[test]
    fn malformed_tokenizer_is_an_error_not_a_panic() {
        const BAD: &str =
            include_str!("../../tachyon-testkit/fuzz/findings/tokenizer_decoder_panic.json");
        let path =
            std::env::temp_dir().join(format!("tachyon-bad-tokenizer-{}.json", std::process::id()));
        std::fs::write(&path, BAD).unwrap();
        let got = Tokenizer::from_file(&path);
        let _ = std::fs::remove_file(&path);
        assert!(got.is_err(), "malformed tokenizer must return Error");
    }

    #[test]
    fn oversized_tokenizer_is_rejected_before_parsing() {
        let path = std::env::temp_dir().join(format!(
            "tachyon-huge-tokenizer-{}.json",
            std::process::id()
        ));
        // Sparse file: no 256 MiB is written, only the length changes.
        let f = std::fs::File::create(&path).unwrap();
        f.set_len(MAX_TOKENIZER_BYTES + 1).unwrap();
        let got = Tokenizer::from_file(&path);
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(got, Err(Error::Io(_))),
            "an oversized tokenizer.json must be refused"
        );
    }

    #[test]
    fn chat_prompt_text_roundtrips() {
        let Some(tok) = tokenizer() else { return };
        let rendered = render_chat_prompt(USER);
        assert_eq!(tok.decode(tok.encode(&rendered)), rendered);
        assert_eq!(tok.decode(GOLDEN), rendered);
    }
}
