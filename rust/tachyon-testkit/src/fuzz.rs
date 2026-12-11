//! Panic-freedom harnesses for parser inputs.
//!
//! Every function accepts arbitrary bytes and never asserts on the parse
//! result: malformed input is expected and must be reported as an `Err`, never
//! as a panic. A panic here is a fuzz finding, which is why the cargo-fuzz
//! targets and the in-crate smoke test share these exact functions.

use tachyon_core::config::ModelConfig;
use tachyon_model::load;
use tachyon_model::tokenizer::Tokenizer;

use crate::ScratchFile;

/// Parse arbitrary bytes as a safetensors shard header.
///
/// `load_file` parses the 8-byte length prefix and the JSON header; no tensor
/// data is read, so this stays cheap and never loads a checkpoint.
pub fn check_loader_header(bytes: &[u8]) {
    let scratch = ScratchFile::write("fuzz-shard.safetensors", bytes)
        .expect("scratch file in temp dir is writable");
    let _ = load::load_file(scratch.path());
}

/// Parse arbitrary bytes as a HF `tokenizer.json`, then exercise encode/decode.
pub fn check_tokenizer_json(bytes: &[u8]) {
    let scratch = ScratchFile::write("fuzz-tokenizer.json", bytes)
        .expect("scratch file in temp dir is writable");
    if let Ok(tokenizer) = Tokenizer::from_file(scratch.path()) {
        for text in [
            "",
            "hello world",
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n thinking",
            "héllo 世界",
        ] {
            let ids = tokenizer.encode(text);
            let _ = tokenizer.decode(&ids);
            let _ = tokenizer.encode_chat_prompt(text);
        }
    }
}

/// Parse arbitrary bytes as a Qwen4 `config.json` (bare or vision wrapper).
pub fn check_config_json(bytes: &[u8]) {
    if let Ok(text) = std::str::from_utf8(bytes) {
        let _ = ModelConfig::from_json_str(text);
    }
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Small deterministic xorshift64* mutation for the smoke test.
///
/// Inputs are capped at 8 KiB so a corrupted length field cannot make a
/// corpus run expensive.
pub fn mutate(seed: &mut u64, input: &[u8]) -> Vec<u8> {
    let mut out = input.to_vec();
    let roll = xorshift(seed) % 6;
    match roll {
        0 if !out.is_empty() => {
            let i = (xorshift(seed) as usize) % out.len();
            out[i] ^= 1 << (xorshift(seed) % 8);
        }
        1 if !out.is_empty() => {
            let i = (xorshift(seed) as usize) % out.len();
            out[i] = (xorshift(seed) & 0xFF) as u8;
        }
        2 if !out.is_empty() => {
            let i = (xorshift(seed) as usize) % out.len();
            let n = 1 + (xorshift(seed) as usize) % (out.len() - i).min(16);
            out.drain(i..i + n);
        }
        3 if out.len() < 8192 => {
            let i = (xorshift(seed) as usize) % (out.len() + 1);
            out.insert(i, (xorshift(seed) & 0xFF) as u8);
        }
        4 if out.len() < 8192 && !out.is_empty() => {
            let start = (xorshift(seed) as usize) % out.len();
            let n = 1 + (xorshift(seed) as usize) % (out.len() - start).min(32);
            let chunk = out[start..start + n].to_vec();
            let i = (xorshift(seed) as usize) % (out.len() + 1);
            out.splice(i..i, chunk);
        }
        _ => {
            if !out.is_empty() {
                let keep = (xorshift(seed) as usize) % (out.len() + 1);
                out.truncate(keep);
            }
        }
    }
    out
}
