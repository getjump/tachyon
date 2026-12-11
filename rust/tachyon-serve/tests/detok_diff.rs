//! Differential test of the engine's incremental detokenization and stop scan
//! against a verbatim copy of the previous per-token implementation
//! (`decode(&generated)` and a full-text scan on every token). Streamed deltas,
//! the finish reason and the cut point of stop strings must be identical.
//! Synthetic byte-level tokenizer (one token per byte: UTF-8 splits at every
//! byte), plus the real Qwen tokenizer.json when present (never the weights).

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use tachyon_core::Error;
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::tokenizer::Tokenizer;
use tachyon_serve::{
    CancelToken, ControlRequest, Delta, Engine, FinishReason, GenerateRequest, GraphEngine,
    Introspect, Message, Role, Thinking,
};

// The special tokens in vocabulary order; the tests name only the think tags.
#[allow(dead_code)]
const EOT: u32 = 256;
#[allow(dead_code)]
const IM_START: u32 = 257;
#[allow(dead_code)]
const IM_END: u32 = 258;
const THINK_OPEN: u32 = 259;
const THINK_CLOSE: u32 = 260;

fn byte_chars() -> Vec<char> {
    let mut bytes: Vec<u32> = (u32::from(b'!')..=u32::from(b'~'))
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut chars = bytes.clone();
    let mut n = 0;
    for b in 0..256 {
        if !bytes.contains(&b) {
            bytes.push(b);
            chars.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec!['\0'; 256];
    for (b, c) in bytes.iter().zip(chars) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

/// One token per byte (id = byte value) plus the Qwen chat specials.
fn tokenizer() -> Tokenizer {
    let chars = byte_chars();
    let vocab: serde_json::Map<String, Value> = chars
        .iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), json!(i)))
        .collect();
    let added = [
        ("<|endoftext|>", true),
        ("<|im_start|>", true),
        ("<|im_end|>", true),
        ("\x3cthink\x3e", false),
        ("\x3c/think\x3e", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let added: Vec<Value> = added
        .iter()
        .enumerate()
        .map(|(i, (content, special))| {
            json!({"id": 256 + i, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": special})
        })
        .collect();
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "vocab": vocab, "merges": []}
    });
    let dir = std::env::temp_dir().join(format!("tachyon-graph-engine-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path: PathBuf = dir.join(format!(
        "tokenizer-{}.json",
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, doc.to_string()).unwrap();
    Tokenizer::from_file(&path).expect("synthetic tokenizer")
}

const THINK_OPEN_TAG: &str = "\x3cthink\x3e";

/// Logits follow a shared script; after it, end of turn.
struct Scripted {
    script: Rc<RefCell<Vec<u32>>>,
    vocab: usize,
    end: u32,
    prompt: usize,
    seen: usize,
}

impl Scripted {
    fn logits(&self, pos: usize) -> Vec<f32> {
        let mut l = vec![-10.0; self.vocab];
        let t = self.script.borrow().get(pos).copied().unwrap_or(self.end);
        l[t as usize] = 10.0;
        l
    }
}

impl DecodeGraph for Scripted {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        self.prompt = tokens.len();
        self.seen = tokens.len();
        Ok(self.logits(0))
    }
    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
        self.seen += 1;
        Ok(self.logits(self.seen - self.prompt))
    }
}
impl Introspect for Scripted {}

type Out = (Vec<String>, FinishReason);

// ---- verbatim copy of the previous implementation's text handling ----

fn earliest_stop(text: &str, from: usize, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter_map(|needle| text[from..].find(needle).map(|pos| from + pos))
        .min()
}

fn safe_prefix(text: &str, emitted: usize, hold: usize) -> usize {
    let mut cut = text.len().saturating_sub(hold);
    if let Some((last, _)) = text.char_indices().next_back() {
        cut = cut.min(last);
    }
    if cut <= emitted {
        return emitted;
    }
    while cut > emitted && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

fn emit_text(out: &mut Vec<String>, first: &mut bool, thinking: bool, chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    if *first {
        *first = false;
        if thinking {
            out.push(format!("{THINK_OPEN_TAG}{chunk}"));
            return;
        }
    }
    out.push(chunk.to_string());
}

fn reference(
    tok: &Tokenizer,
    script: &[u32],
    stop: &[String],
    thinking_on: bool,
    max_tokens: usize,
) -> Out {
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|t| tok.token_id(t))
        .collect();
    let end = tok.token_id("<|im_end|>").unwrap();
    let stop_hold = stop
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    let mut out = Vec::new();
    let mut generated = Vec::new();
    let mut emitted = 0usize;
    let mut first = true;
    let mut finish = FinishReason::Length;
    for step in 0..max_tokens {
        let token = script.get(step).copied().unwrap_or(end);
        if eos.contains(&token) {
            finish = FinishReason::Stop;
            break;
        }
        generated.push(token);
        let mut text = tok.decode(&generated);
        let mut end_of_turn = false;
        if let Some(pos) = text.find("<|im_end|>") {
            text.truncate(pos);
            end_of_turn = true;
        }
        if end_of_turn {
            if emitted < text.len() {
                emit_text(&mut out, &mut first, thinking_on, &text[emitted..]);
            }
            return (out, FinishReason::Stop);
        }
        if let Some(pos) = earliest_stop(&text, emitted, stop) {
            if pos > emitted {
                emit_text(&mut out, &mut first, thinking_on, &text[emitted..pos]);
            }
            return (out, FinishReason::StopSequence);
        }
        let safe = safe_prefix(&text, emitted, stop_hold);
        if safe > emitted {
            emit_text(&mut out, &mut first, thinking_on, &text[emitted..safe]);
            emitted = safe;
        }
        if step + 1 == max_tokens {
            break;
        }
    }
    let text = tok.decode(&generated);
    if emitted < text.len() {
        emit_text(&mut out, &mut first, thinking_on, &text[emitted..]);
    }
    (out, finish)
}

// ---- harness ----

struct Rig {
    engine: GraphEngine<Scripted>,
    script: Rc<RefCell<Vec<u32>>>,
}

impl Rig {
    fn new(tok: Tokenizer, vocab: usize) -> Self {
        let script = Rc::new(RefCell::new(Vec::new()));
        let end = tok.token_id("<|im_end|>").unwrap();
        let graph = Scripted {
            script: script.clone(),
            vocab,
            end,
            prompt: 0,
            seen: 0,
        };
        let mut engine = GraphEngine::new(graph, tok);
        // The reference has no reasoning loop guard, and `mixed` is periodic.
        engine
            .control(ControlRequest {
                op: "toggle".into(),
                args: json!({"name": "loop_guard", "value": false}),
            })
            .unwrap();
        Self { engine, script }
    }

    fn run(&mut self, script: &[u32], stop: &[&str], thinking_on: bool, max_tokens: usize) -> Out {
        *self.script.borrow_mut() = script.to_vec();
        let req = GenerateRequest {
            model: "fake".into(),
            messages: vec![Message::new(Role::User, "hi")],
            max_tokens,
            stop: stop.iter().map(|s| s.to_string()).collect(),
            thinking: if thinking_on {
                None
            } else {
                Some(Thinking::disabled())
            },
            cancel: CancelToken::new(),
            ..GenerateRequest::default()
        };
        let mut deltas = Vec::new();
        let mut done = None;
        self.engine
            .run(req, &mut |d| {
                match d {
                    Delta::Text(t) => deltas.push(t),
                    Delta::Done { finish_reason, .. } => done = Some(finish_reason),
                    Delta::Logprobs(_) => {}
                }
                true
            })
            .expect("generation");
        (deltas, done.expect("done"))
    }
}

fn check(
    rig: &mut Rig,
    tok: &Tokenizer,
    script: &[u32],
    stop: &[&str],
    thinking: bool,
    max: usize,
    what: &str,
) {
    let stops: Vec<String> = stop.iter().map(|s| s.to_string()).collect();
    let want = reference(tok, script, &stops, thinking, max);
    let got = rig.run(script, stop, thinking, max);
    assert_eq!(
        got, want,
        "{what}: stop={stop:?} thinking={thinking} max={max}"
    );
}

fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn mixed(n_bytes: usize) -> String {
    let parts = [
        "plain ascii words ",
        "эмодзи 🙂🚀 and 日本語のテキスト ",
        "e\u{301} combining ",
        "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467} family ",
        "中文测试。",
        "END? ",
        "line\nbreak\n",
        "<|im_ ",
        "tab\there ",
        "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 ",
    ];
    let mut s = String::new();
    let mut i = 0;
    while s.len() < n_bytes {
        s.push_str(parts[(i * 7 + i / 3) % parts.len()]);
        i += 1;
    }
    s
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

#[test]
fn synthetic_long_sequences_match_reference() {
    let mut rig = Rig::new(tokenizer(), 263);
    let tok = tokenizer();
    let long = bytes(&mixed(20_000));
    for thinking in [false, true] {
        check(
            &mut rig,
            &tok,
            &long,
            &[],
            thinking,
            100_000,
            "long, no stops",
        );
        check(
            &mut rig,
            &tok,
            &long,
            &["END", "。", "🚀 and"],
            thinking,
            100_000,
            "long, stops",
        );
        check(
            &mut rig,
            &tok,
            &long,
            &["never-present-stop-string-of-some-length"],
            thinking,
            100_000,
            "long, absent stop",
        );
    }
    // Length cut at every phase of multi-byte characters.
    let s = bytes("a🙂日本語🚀z");
    for max in 1..=s.len() + 2 {
        check(&mut rig, &tok, &s, &[], false, max, "length cut");
        check(
            &mut rig,
            &tok,
            &s,
            &["本語"],
            false,
            max,
            "length cut + stop",
        );
    }
}

#[test]
fn stop_at_first_token_and_straddling_stops() {
    let mut rig = Rig::new(tokenizer(), 263);
    let tok = tokenizer();
    let t = bytes("abcdef");
    check(&mut rig, &tok, &t, &["a"], false, 50, "stop at first token");
    check(&mut rig, &tok, &t, &["ab"], false, 50, "stop at first two");
    check(
        &mut rig,
        &tok,
        &t,
        &["cd", "bcde"],
        false,
        50,
        "overlapping stops",
    );
    check(&mut rig, &tok, &t, &["f"], false, 50, "stop at last token");
    check(&mut rig, &tok, &t, &["abcdef"], false, 50, "whole text");
    check(
        &mut rig,
        &tok,
        &t,
        &["abcdefg"],
        false,
        50,
        "longer than text",
    );
    let u = bytes("x🙂y日z");
    check(&mut rig, &tok, &u, &["🙂y"], false, 50, "stop across emoji");
    check(
        &mut rig,
        &tok,
        &u,
        &["\u{65E5}"],
        false,
        50,
        "stop is a split CJK char",
    );
    check(
        &mut rig,
        &tok,
        &u,
        &["\u{FFFD}"],
        false,
        50,
        "stop is U+FFFD",
    );
}

#[test]
fn invalid_and_truncated_utf8_match_reference() {
    let mut rig = Rig::new(tokenizer(), 263);
    let tok = tokenizer();
    let cases: Vec<Vec<u32>> = vec![
        vec![0x80, b'a' as u32, 0xFF, 0xFE, b'b' as u32],
        vec![0xF0, 0x9F, b'a' as u32, 0x98, 0x80],
        vec![b'a' as u32, 0xE2, 0x82],
        vec![0xE2, 0x82, 0xAC, 0xE2, 0x82, 0xE2, 0x82, 0xAC],
        vec![0xC0, 0x80, 0xC1, 0xBF, 0xF5, 0x80, 0x80, 0x80, b'z' as u32],
        vec![0xED, 0xA0, 0x80, b'q' as u32],
        vec![
            0xEF,
            0xBF,
            0xBD,
            0xEF,
            0xBF,
            0xBD,
            0xEF,
            0xBF,
            0xBD,
            b'k' as u32,
        ],
        vec![0xF0, 0x9F, 0x98, THINK_OPEN, 0x80, THINK_CLOSE],
    ];
    for (i, c) in cases.iter().enumerate() {
        for max in 1..=c.len() + 1 {
            for stop in [&[][..], &["a"][..], &["\u{FFFD}b"][..], &["ab", "z"][..]] {
                check(
                    &mut rig,
                    &tok,
                    c,
                    stop,
                    false,
                    max,
                    &format!("invalid case {i}"),
                );
            }
        }
    }
}

#[test]
fn end_marker_spelled_out_in_bytes() {
    let mut rig = Rig::new(tokenizer(), 263);
    let tok = tokenizer();
    for text in [
        "ab<|im_end|>cd",
        "<|im_end|>",
        "<<|im_end|>",
        "日<|im_end|>本",
        "x<|im_en",
        "<|im_end|<|im_end|>",
    ] {
        for stop in [&[][..], &["m_e"][..], &["|>c"][..]] {
            check(&mut rig, &tok, &bytes(text), stop, false, 100, text);
            check(&mut rig, &tok, &bytes(text), stop, true, 100, text);
        }
    }
}

#[test]
fn randomized_sequences_match_reference() {
    let mut rig = Rig::new(tokenizer(), 263);
    let tok = tokenizer();
    let mut rng = Lcg(0x5eed);
    let pieces: [&[u8]; 14] = [
        b"a",
        b"b",
        b" ",
        "é".as_bytes(),
        "日".as_bytes(),
        "🙂".as_bytes(),
        b"\xE2\x82",
        b"\xF0\x9F",
        b"\x80",
        b"\xFF",
        b"END",
        b"<|im_end|>",
        b"<|im_",
        b"\n",
    ];
    let stops: [&[&str]; 8] = [
        &[],
        &["END"],
        &["a", "bb"],
        &["🙂"],
        &["\u{FFFD}"],
        &["日a"],
        &["b END"],
        &["\n\n", "<|im_"],
    ];
    for case in 0..600 {
        let mut s: Vec<u32> = Vec::new();
        let n = 1 + (rng.next() % 40) as usize;
        for _ in 0..n {
            s.extend(
                pieces[(rng.next() % 14) as usize]
                    .iter()
                    .map(|&b| u32::from(b)),
            );
        }
        let max = 1 + (rng.next() % (s.len() as u64 + 3)) as usize;
        let stop = stops[(rng.next() % 8) as usize];
        check(
            &mut rig,
            &tok,
            &s,
            stop,
            case % 3 == 0,
            max,
            &format!("random case {case}"),
        );
    }
}

fn real_tokenizer() -> Option<Tokenizer> {
    let path = tachyon_model::default_checkpoint_dir().join("tokenizer.json");
    Tokenizer::from_file(path).ok()
}

/// Real BPE: merged multi-byte tokens and tokens that split a character.
#[test]
fn real_tokenizer_sequences_match_reference() {
    let Some(tok) = real_tokenizer() else {
        eprintln!("qwen4 tokenizer.json absent, skipped");
        return;
    };
    let vocab = tok.vocab_size();
    let text = mixed(6_000);
    let ids = tok.encode(&text);
    let mut rig = Rig::new(real_tokenizer().unwrap(), vocab);
    let n = ids.len();
    for thinking in [false, true] {
        check(
            &mut rig,
            &tok,
            &ids,
            &[],
            thinking,
            100_000,
            "real, no stops",
        );
        check(
            &mut rig,
            &tok,
            &ids,
            &["END", "。", "🚀 and"],
            thinking,
            100_000,
            "real, stops",
        );
    }
    for max in [1, 2, 3, 7, 50, 333, n / 2] {
        check(
            &mut rig,
            &tok,
            &ids,
            &["不存在"],
            false,
            max,
            "real, length cut",
        );
    }
    // Emoji and CJK re-tokenized as raw bytes: tokens that split characters.
    let split: Vec<u32> = ["🙂🚀日本語", "e\u{301}🇷🇸👨\u{200D}👩"]
        .iter()
        .flat_map(|s| s.bytes().filter_map(|b| tok.token_id(&byte_token(b))))
        .collect();
    assert!(!split.is_empty());
    for max in 1..=split.len() + 1 {
        check(&mut rig, &tok, &split, &[], false, max, "real, byte tokens");
        check(
            &mut rig,
            &tok,
            &split,
            &["本"],
            false,
            max,
            "real, byte tokens + stop",
        );
    }
}

/// The GPT-2 byte-alphabet token string of one byte.
fn byte_token(b: u8) -> String {
    byte_chars()[b as usize].to_string()
}

/// Host cost of 30k generated tokens through the engine loop with a trivial
/// graph; run explicitly on both engine versions:
/// `cargo test --release -p tachyon-serve --test detok_diff bench -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_30k_token_decode_loop() {
    let tok = tokenizer();
    let mut rig = Rig::new(tokenizer(), 263);
    let ids = bytes(&mixed(30_000))[..30_000].to_vec();
    for stop in [&[][..], &["</answer>"][..]] {
        let t0 = std::time::Instant::now();
        let (deltas, finish) = rig.run(&ids, stop, true, 100_000);
        let dt = t0.elapsed();
        let want = reference(
            &tok,
            &ids,
            &stop.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            true,
            100_000,
        );
        assert_eq!((deltas, finish), want);
        eprintln!(
            "BENCH 30k tokens stops={}: engine {:.1} ms",
            stop.len(),
            dt.as_secs_f64() * 1e3
        );
    }
}
