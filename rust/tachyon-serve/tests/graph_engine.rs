//! [`GraphEngine`] over a fake [`DecodeGraph`] and a synthetic byte-level
//! tokenizer: sampling, structured output, logprobs, stops, thinking and the
//! control surface without a checkpoint.

mod common;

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
    Introspect, Message, Role, Sampling, Thinking, TokenLogprob, Usage,
};

const EOT: u32 = 256;
const IM_START: u32 = 257;
const IM_END: u32 = 258;
const THINK_OPEN: u32 = 259;
const THINK_CLOSE: u32 = 260;
const VOCAB: usize = 263;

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

type Step = Box<dyn FnMut(usize) -> Vec<f32>>;

/// Logits are a function of how many tokens were generated so far.
struct FakeGraph {
    prompt: usize,
    seen: usize,
    step: Step,
}

impl FakeGraph {
    fn new(step: impl FnMut(usize) -> Vec<f32> + 'static) -> Self {
        Self {
            prompt: 0,
            seen: 0,
            step: Box::new(step),
        }
    }

    /// Strongly prefers `script` token by token, then end of turn.
    fn scripted(script: Vec<u32>) -> Self {
        Self::new(move |pos| {
            let mut logits = vec![-10.0; VOCAB];
            logits[script.get(pos).copied().unwrap_or(IM_END) as usize] = 10.0;
            logits
        })
    }
}

impl DecodeGraph for FakeGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        self.prompt = tokens.len();
        self.seen = tokens.len();
        Ok((self.step)(0))
    }

    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
        self.seen += 1;
        Ok((self.step)(self.seen - self.prompt))
    }
}

impl Introspect for FakeGraph {}

fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn request(max_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        model: "fake".into(),
        messages: vec![Message::new(Role::User, "hi")],
        max_tokens,
        thinking: Some(Thinking::disabled()),
        cancel: CancelToken::new(),
        ..GenerateRequest::default()
    }
}

struct Run {
    text: String,
    logprobs: Vec<TokenLogprob>,
    finish: FinishReason,
    usage: Usage,
}

fn run<G: DecodeGraph + Introspect + 'static>(
    engine: &mut GraphEngine<G>,
    req: GenerateRequest,
) -> Run {
    let mut text = String::new();
    let mut logprobs = Vec::new();
    let mut done = None;
    engine
        .run(req, &mut |delta| {
            match delta {
                Delta::Text(t) => text.push_str(&t),
                Delta::Logprobs(l) => logprobs.extend(l),
                Delta::Done {
                    finish_reason,
                    usage,
                } => done = Some((finish_reason, usage)),
            }
            true
        })
        .expect("generation");
    let (finish, usage) = done.expect("done delta");
    Run {
        text,
        logprobs,
        finish,
        usage,
    }
}

fn engine(graph: FakeGraph) -> GraphEngine<FakeGraph> {
    GraphEngine::new(graph, tokenizer())
}

#[derive(Default)]
struct ForkGraph {
    seen: Vec<u32>,
    previews: Rc<RefCell<Vec<u32>>>,
    near_end: bool,
}

impl Introspect for ForkGraph {}

#[tokio::test]
async fn trajectory_search_is_acknowledged_and_changes_the_http_answer() {
    use tachyon_serve::{AppState, Backend, EngineBackend, Health};
    let backend = EngineBackend::spawn(
        || Ok(GraphEngine::new(ForkGraph::default(), tokenizer())),
        vec!["test".into()],
    );
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while backend.health() != Health::Ready {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let app = AppState::new(backend).router();
    let mut body = json!({
        "model":"test", "messages":[{"role":"user","content":"hi"}],
        "max_tokens":2, "reasoning_effort":"none"
    });
    let send = async |data: String| common::post(&app, "/v1/chat/completions", &data).await;
    let plain = send(body.to_string()).await;
    assert!(!plain.headers.contains_key("x-tachyon-trajectory-width"));
    assert_eq!(plain.json()["choices"][0]["message"]["content"], "AC");
    body["trajectory_width"] = 2.into();
    let searched = send(body.to_string()).await;
    assert_eq!(searched.status, 200);
    assert_eq!(searched.json()["choices"][0]["message"]["content"], "BZ");
    assert_eq!(searched.headers["x-tachyon-trajectory-width"], "2");
    body["stream"] = true.into();
    let streamed = send(body.to_string()).await;
    assert_eq!(streamed.headers["x-tachyon-trajectory-width"], "2");
    let text: String = common::sse_events(&streamed.body)
        .iter()
        .filter_map(|(_, data)| serde_json::from_str::<Value>(data).ok())
        .filter_map(|v| {
            v["choices"][0]["delta"]["content"]
                .as_str()
                .map(String::from)
        })
        .collect();
    assert_eq!(text, "BZ");
}

/// Prefill times out while its chunk is above 1, then answers token A.
struct TimeoutGraph {
    chunk: usize,
}

impl TimeoutGraph {
    fn new() -> Self {
        Self { chunk: 4 }
    }
}

impl Introspect for TimeoutGraph {}

impl DecodeGraph for TimeoutGraph {
    fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, Error> {
        if self.chunk > 1 {
            return Err(Error::CommandBufferTimeout(
                "kIOGPUCommandBufferCallbackErrorTimeout".into(),
            ));
        }
        let mut logits = vec![-10.0; VOCAB];
        logits[65] = 10.0;
        Ok(logits)
    }

    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
        let mut logits = vec![-10.0; VOCAB];
        logits[IM_END as usize] = 10.0;
        Ok(logits)
    }

    fn shrink_prefill_chunk(&mut self) -> bool {
        if self.chunk > 1 {
            self.chunk = self.chunk.div_ceil(2);
            true
        } else {
            false
        }
    }

    fn prefill_chunk(&self) -> usize {
        self.chunk
    }

    fn restore_prefill_chunk(&mut self) {
        self.chunk = 4;
    }
}

/// The injected-timeout path through the real serve wiring, on the
/// synthetic tokenizer (no checkpoint): the request survives, and both
/// counters reach `/metrics`.
#[tokio::test]
async fn a_prefill_timeout_retries_and_counts_in_metrics() {
    use tachyon_serve::{AppState, Backend, EngineBackend, Health};
    let backend = EngineBackend::spawn(
        || Ok(GraphEngine::new(TimeoutGraph::new(), tokenizer())),
        vec!["test".into()],
    );
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while backend.health() != Health::Ready {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let app = AppState::new(backend).router();
    let body = json!({
        "model":"test", "messages":[{"role":"user","content":"hi"}],
        "max_tokens":1, "reasoning_effort":"none"
    });
    let sent = common::post(&app, "/v1/chat/completions", &body.to_string()).await;
    assert_eq!(sent.status, 200, "{}", sent.body);
    assert_eq!(sent.json()["choices"][0]["message"]["content"], "A");
    let metrics = common::get(&app, "/metrics").await;
    assert_eq!(metrics.status, 200);
    assert!(
        metrics
            .body
            .contains("tachyon_gpu_command_buffer_timeouts_total 2\n"),
        "{}",
        metrics.body
    );
    assert!(
        metrics
            .body
            .contains("tachyon_gpu_timeout_retries_total 2\n"),
        "{}",
        metrics.body
    );
}

impl DecodeGraph for ForkGraph {
    fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
        self.seen.clear();
        let mut logits = vec![-100.0; VOCAB];
        logits[65] = 0.1;
        logits[66] = 0.0;
        if self.near_end {
            logits[IM_END as usize] = 0.05;
        }
        Ok(logits)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        self.seen.push(token);
        let mut logits = vec![-100.0; VOCAB];
        match self.seen.as_slice() {
            [65] => logits[67..=74].fill(0.0),
            [66] => logits[90] = 0.0,
            _ => logits[IM_END as usize] = 0.0,
        }
        Ok(logits)
    }

    fn preview_supported(&self) -> bool {
        true
    }

    fn preview(
        &mut self,
        first: u32,
        next: &mut dyn FnMut(&[f32]) -> Option<u32>,
    ) -> Result<(), Error> {
        let len = self.seen.len();
        let mut token = first;
        loop {
            self.previews.borrow_mut().push(token);
            let Some(t) = next(&self.decode(token)?) else {
                break;
            };
            token = t;
        }
        self.seen.truncate(len);
        Ok(())
    }
}

#[test]
fn requesting_more_logprobs_does_not_expand_the_search_past_the_width() {
    let graph = ForkGraph {
        near_end: true,
        ..ForkGraph::default()
    };
    let mut engine = GraphEngine::new(graph, tokenizer());
    let mut req = request(2);
    req.sampling.trajectory_width = Some(2);
    assert_eq!(run(&mut engine, req.clone()).text, "AC");
    req.logprobs = Some(4);
    assert_eq!(run(&mut engine, req).text, "AC");
}

#[test]
fn trajectory_search_commits_only_the_winning_branch_with_its_own_logprob() {
    let graph = ForkGraph::default();
    let previews = graph.previews.clone();
    let mut engine = GraphEngine::new(graph, tokenizer());
    assert_eq!(run(&mut engine, request(2)).text, "AC");
    let mut req = request(2);
    req.sampling.trajectory_width = Some(2);
    req.logprobs = Some(1);
    let answer = run(&mut engine, req.clone());
    assert_eq!(answer.text, "BZ");
    assert_eq!(answer.usage.output_tokens, 2);
    assert_eq!(answer.finish, FinishReason::Length);
    assert_eq!(answer.logprobs.len(), 2);
    assert_eq!(answer.logprobs[0].token, "B");
    assert!((answer.logprobs[0].logprob + 0.744397).abs() < 0.0001);
    assert_eq!(answer.logprobs[0].top.len(), 1);
    assert_eq!(answer.logprobs[0].top[0].token, "A");
    assert_eq!(*previews.borrow(), [65, 66]);
    req.max_tokens = 1;
    assert_eq!(run(&mut engine, req.clone()).text, "A");
    assert_eq!(*previews.borrow(), [65, 66]);
    req.max_tokens = 10;
    req.stop = vec!["Z".into()];
    let stopped = run(&mut engine, req);
    assert_eq!(stopped.text, "B");
    assert_eq!(*previews.borrow(), [65, 66, 65, 67, 66, 90]);
}

#[test]
fn greedy_fast_path_follows_the_graph() {
    let mut e = engine(FakeGraph::scripted(bytes("Hello world")));
    let out = run(&mut e, request(64));
    assert_eq!(out.text, "Hello world");
    assert_eq!(out.finish, FinishReason::Stop);
    assert_eq!(out.usage.output_tokens, 11);
    assert_eq!(out.usage.reasoning_tokens, 0);
    assert!(out.usage.input_tokens > 0);

    let mut e = engine(FakeGraph::scripted(bytes("Hello world")));
    let out = run(&mut e, request(3));
    assert_eq!(
        (out.text.as_str(), out.finish),
        ("Hel", FinishReason::Length)
    );
}

#[test]
fn stop_sequences_match_across_tokens() {
    let mut e = engine(FakeGraph::scripted(bytes("Hello world")));
    let mut req = request(64);
    req.stop = vec!["lo w".into()];
    let out = run(&mut e, req);
    assert_eq!(out.text, "Hel");
    assert_eq!(out.finish, FinishReason::StopSequence);
}

#[test]
fn thinking_is_tagged_and_counted() {
    let mut script = bytes("plan");
    script.push(THINK_CLOSE);
    script.extend(bytes("\n\nHi"));
    let mut e = engine(FakeGraph::scripted(script));
    let mut req = request(64);
    req.thinking = None;
    let out = run(&mut e, req);
    assert_eq!(out.text, "\x3cthink\x3eplan\x3c/think\x3e\n\nHi");
    assert_eq!(out.usage.reasoning_tokens, 5);
    assert_eq!(out.usage.output_tokens, 9);
}

#[test]
fn thinking_budget_forces_the_close_tag() {
    let mut e = engine(FakeGraph::scripted(bytes("abcdefgh")));
    let mut req = request(6);
    req.thinking = Some(Thinking {
        enabled: true,
        effort: None,
        budget_tokens: Some(2),
    });
    let out = run(&mut e, req);
    assert!(
        out.text.starts_with("\x3cthink\x3eab\x3c/think\x3e"),
        "{:?}",
        out.text
    );
    assert_eq!(out.usage.reasoning_tokens, 3);
}

#[test]
fn logprobs_describe_each_sampled_token() {
    let mut e = engine(FakeGraph::scripted(bytes("Hi")));
    let mut req = request(16);
    req.logprobs = Some(2);
    let out = run(&mut e, req);
    assert_eq!(out.text, "Hi");
    let tokens: Vec<&str> = out.logprobs.iter().map(|l| l.token.as_str()).collect();
    assert_eq!(tokens, ["H", "i"]);
    for l in &out.logprobs {
        assert!(l.logprob <= 0.0 && l.logprob > -1e-3, "{}", l.logprob);
        assert_eq!(l.top.len(), 2);
        assert_eq!(l.top[0].token, l.token);
        assert!(l.top[1].logprob < -19.0);
        assert_eq!(l.bytes, l.token.as_bytes());
    }
}

/// Pseudo-random logits: the automaton alone must make the output valid.
fn noisy(seed: u64) -> FakeGraph {
    FakeGraph::new(move |pos| {
        let mut x = seed ^ (pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (0..VOCAB)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 1000) as f32 / 100.0
            })
            .collect()
    })
}

#[test]
fn json_schema_holds_under_arbitrary_logits() {
    let schema = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "unit",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {"unit": {"enum": ["c", "f"]}, "n": {"type": "integer"}},
                "required": ["unit", "n"],
                "additionalProperties": false
            }
        }
    });
    for seed in [1u64, 2, 3, 4] {
        let mut e = engine(noisy(seed));
        let mut req = request(600);
        req.response_format = Some(schema.clone());
        let out = run(&mut e, req);
        assert_eq!(
            out.finish,
            FinishReason::Stop,
            "seed {seed}: {:?}",
            out.text
        );
        let v: Value = serde_json::from_str(&out.text)
            .unwrap_or_else(|err| panic!("seed {seed}: {err}: {:?}", out.text));
        assert!(matches!(v["unit"].as_str(), Some("c" | "f")), "{v}");
        assert!(v["n"].is_i64() || v["n"].is_u64(), "{v}");
        assert_eq!(v.as_object().unwrap().len(), 2);
    }
}

#[test]
fn json_object_mode_yields_an_object() {
    let mut e = engine(noisy(9));
    let mut req = request(600);
    req.response_format = Some(json!({"type": "json_object"}));
    let out = run(&mut e, req);
    let v: Value =
        serde_json::from_str(&out.text).unwrap_or_else(|e| panic!("{e}: {:?}", out.text));
    assert!(v.is_object());
}

#[test]
fn seeded_sampling_is_reproducible_and_bias_wins() {
    let sampled = |seed: u64| {
        let mut e = engine(noisy(5));
        let mut req = request(24);
        req.sampling = Sampling {
            temperature: Some(1.0),
            seed: Some(seed),
            ..Sampling::default()
        };
        run(&mut e, req).text
    };
    assert_eq!(sampled(7), sampled(7));
    assert_ne!(sampled(7), sampled(8));

    let mut e = engine(noisy(5));
    let mut req = request(5);
    req.sampling = Sampling {
        temperature: Some(1.0),
        seed: Some(1),
        logit_bias: vec![(u32::from(b'x'), 100.0)],
        ..Sampling::default()
    };
    assert_eq!(run(&mut e, req).text, "xxxxx");
}

fn control<G: DecodeGraph + Introspect + 'static>(
    e: &mut GraphEngine<G>,
    op: &str,
    args: Value,
) -> Result<Value, String> {
    e.control(ControlRequest {
        op: op.into(),
        args,
    })
    .map_err(|err| err.to_string())
}

#[test]
fn control_surface_reports_and_refuses_cleanly() {
    let mut e = engine(FakeGraph::scripted(bytes("ok")));
    let tokens = control(&mut e, "tokenize", json!({"text": "hi"})).unwrap();
    assert_eq!(tokens["count"], 2);
    assert_eq!(tokens["tokens"][0]["id"], 104);

    let set = control(&mut e, "set_sampling_defaults", json!({"temperature": 0.5})).unwrap();
    assert_eq!(set["temperature"], 0.5);
    assert!(control(&mut e, "set_sampling_defaults", json!({"warmth": 1})).is_err());
    control(&mut e, "set_sampling_defaults", json!({"reset": true})).unwrap();

    run(&mut e, request(8));
    let stats = control(&mut e, "runtime_stats", json!({})).unwrap();
    assert_eq!(stats["backend"], "graph");
    assert_eq!(stats["requests"], 1);
    assert_eq!(stats["vocab_size"], VOCAB);
    let traces = control(&mut e, "traces", json!({"limit": 4})).unwrap();
    assert_eq!(traces["traces"][0]["output_tokens"], 2);
    assert_eq!(traces["traces"][0]["path"], "greedy-fast");

    let bad = control(&mut e, "probe", json!({"token_ids": [1, 999_999]})).unwrap_err();
    assert!(bad.contains("outside the vocabulary"), "{bad}");
    let probe = control(&mut e, "probe", json!({"prompt": "hi"})).unwrap_err();
    assert!(probe.contains("no activation probes"), "{probe}");
    let err = control(&mut e, "no_such_op", json!({})).unwrap_err();
    assert!(err.contains("unknown control op"), "{err}");
    let _ = (EOT, IM_START, THINK_OPEN);
}

/// [`FakeGraph`] with a switchable sidecar; records every mode it is asked for.
struct AblatingGraph {
    inner: FakeGraph,
    on: bool,
    calls: Rc<RefCell<Vec<bool>>>,
}

impl DecodeGraph for AblatingGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        self.inner.prefill(tokens)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        self.inner.decode(token)
    }
}

impl Introspect for AblatingGraph {
    fn ablation_available(&self) -> bool {
        true
    }

    fn ablation_enabled(&self) -> bool {
        self.on
    }

    fn set_ablation(&mut self, on: bool) -> Result<(), String> {
        self.calls.borrow_mut().push(on);
        self.on = on;
        Ok(())
    }
}

#[test]
fn startup_sampling_defaults_replace_greedy_and_reject_typos() {
    let e = engine(FakeGraph::scripted(bytes("ok")))
        .with_sampling_defaults(&json!({"temperature": 0.6, "top_p": 0.95, "top_k": 20}))
        .unwrap();
    let mut e = e;
    let d = control(&mut e, "get_sampling_defaults", json!({})).unwrap();
    assert!(
        (d["temperature"].as_f64().unwrap() - 0.6).abs() < 1e-6,
        "{d}"
    );
    assert_eq!(d["top_k"], 20);
    let err = engine(FakeGraph::scripted(bytes("ok")))
        .with_sampling_defaults(&json!({"temprature": 0.6}))
        .err()
        .expect("typo rejected");
    assert!(err.contains("temprature"), "{err}");
}

#[test]
fn ablation_follows_the_model_id_and_the_toggle() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let graph = AblatingGraph {
        inner: FakeGraph::scripted(bytes("ok")),
        on: false,
        calls: calls.clone(),
    };
    let mut e = GraphEngine::new(graph, tokenizer()).with_ablation_default(false);

    let mut abliterated = request(8);
    abliterated.model = "fake-abliterated".into();
    run(&mut e, abliterated);
    assert!(e.graph().ablation_enabled());
    run(&mut e, request(8));
    assert!(!e.graph().ablation_enabled());

    let stats = control(&mut e, "runtime_stats", json!({})).unwrap();
    assert_eq!(stats["ablation"]["available"], true);
    assert_eq!(stats["ablation"]["default_for_base_id"], false);

    let on = control(&mut e, "toggle", json!({"name": "ablation", "value": true})).unwrap();
    assert_eq!(on["ablation"], true);
    run(&mut e, request(8));
    assert!(e.graph().ablation_enabled());
    let bad = control(
        &mut e,
        "toggle",
        json!({"name": "ablation", "value": "yes"}),
    )
    .unwrap_err();
    assert!(bad.contains("boolean"), "{bad}");
    assert_eq!(*calls.borrow(), vec![true, false, true, true]);

    // Without a sidecar the switch is refused and requests never touch it.
    let mut plain = engine(FakeGraph::scripted(bytes("ok")));
    let err = control(
        &mut plain,
        "toggle",
        json!({"name": "ablation", "value": true}),
    )
    .unwrap_err();
    assert!(err.contains("no abliteration sidecar"), "{err}");
    run(&mut plain, request(8));
}

/// Reasoning that cycles through one sentence `cycles` times, then the close
/// tag and an answer.
fn looping_reasoning(cycles: usize) -> Vec<u32> {
    let mut script = bytes(&"But I want to be helpful, so let me think. ".repeat(cycles));
    script.push(THINK_CLOSE);
    script.extend(bytes("\n\nanswer"));
    script
}

fn thinking_request(max_tokens: usize) -> GenerateRequest {
    let mut req = request(max_tokens);
    req.thinking = None;
    req
}

fn set_loop_guard<G: DecodeGraph + Introspect + 'static>(e: &mut GraphEngine<G>, on: bool) {
    let r = control(e, "toggle", json!({"name": "loop_guard", "value": on})).unwrap();
    assert_eq!(r["loop_guard"]["enabled"], on);
}

#[test]
fn loop_guard_closes_looping_reasoning_on_both_paths() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    for logprobs in [None, Some(1)] {
        let mut e = engine(FakeGraph::scripted(looping_reasoning(200)));
        set_loop_guard(&mut e, true);
        let mut req = thinking_request(min + 40);
        req.logprobs = logprobs;
        let out = run(&mut e, req);
        // An exact cycle from the first token: the guard fires at the minimum
        // length and the next token is the close tag.
        let close = out.text.find("\x3c/think\x3e").expect("closed");
        assert_eq!(close, "\x3cthink\x3e".len() + min, "{logprobs:?}");
        assert_eq!(out.usage.reasoning_tokens, min as u32 + 1);
        assert_eq!(out.usage.output_tokens, (min + 40) as u32);

        let stats = control(&mut e, "runtime_stats", json!({})).unwrap();
        assert_eq!(stats["loop_guard"]["closed"], 1);
        assert_eq!(stats["loop_guard"]["config"]["threshold"], 0.9);
        let traces = control(&mut e, "traces", json!({"limit": 1})).unwrap();
        assert_eq!(traces["traces"][0]["loop_closed_at"], min);
        let path = if logprobs.is_some() {
            "logits"
        } else {
            "greedy-fast"
        };
        assert_eq!(traces["traces"][0]["path"], path);
    }
}

#[test]
fn loop_guard_off_leaves_the_loop_alone() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    let mut e = engine(FakeGraph::scripted(looping_reasoning(200)));
    set_loop_guard(&mut e, false);
    let out = run(&mut e, thinking_request(min + 40));
    assert!(!out.text.contains("\x3c/think\x3e"));
    assert_eq!(out.usage.reasoning_tokens, (min + 40) as u32);
    let stats = control(&mut e, "runtime_stats", json!({})).unwrap();
    assert_eq!(stats["loop_guard"]["closed"], 0);
    let traces = control(&mut e, "traces", json!({"limit": 1})).unwrap();
    assert_eq!(traces["traces"][0]["loop_closed_at"], Value::Null);
    assert!(control(&mut e, "toggle", json!({"name": "loop_guard", "value": 1})).is_err());
}

#[test]
fn loop_guard_does_not_change_reasoning_that_does_not_loop() {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut script: Vec<u32> = (0..3000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            u32::from(b"abcdefghijklmnopqrstuvwxyz "[(x % 27) as usize])
        })
        .collect();
    script.push(THINK_CLOSE);
    script.extend(bytes("\n\nanswer"));
    let outputs: Vec<(String, u32)> = [true, false]
        .into_iter()
        .map(|on| {
            let mut e = engine(FakeGraph::scripted(script.clone()));
            set_loop_guard(&mut e, on);
            let out = run(&mut e, thinking_request(4000));
            assert_eq!(out.finish, FinishReason::Stop);
            (out.text, out.usage.reasoning_tokens)
        })
        .collect();
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[0].1, 3001);
    assert!(outputs[0].0.ends_with("\x3c/think\x3e\n\nanswer"));
}

fn escalating_guard() -> tachyon_serve::loop_guard::LoopGuardConfig {
    tachyon_serve::loop_guard::LoopGuardConfig {
        escalate: Some(tachyon_serve::loop_guard::Escalation {
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
        }),
        ..Default::default()
    }
}

fn sampled_thinking_request(max_tokens: usize) -> GenerateRequest {
    let mut req = thinking_request(max_tokens);
    req.sampling = Sampling {
        temperature: Some(0.6),
        top_k: Some(1),
        seed: Some(1),
        ..Sampling::default()
    };
    req
}

fn closed_and_escalated(
    e: &mut GraphEngine<impl DecodeGraph + Introspect + 'static>,
) -> (u64, u64) {
    let stats = control(e, "runtime_stats", json!({})).unwrap();
    (
        stats["loop_guard"]["closed"].as_u64().unwrap(),
        stats["loop_guard"]["escalated"].as_u64().unwrap(),
    )
}

#[test]
fn loop_escalation_on_the_host_path_breaks_the_loop_without_closing() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    let sentence = bytes(&"But I want to be helpful, so let me think. ".repeat(200));
    // The loop token is 1 above the unseen alternatives (ids 128..=255) until
    // the penalty lands; then the alternatives win, one by one.
    let graph = FakeGraph::new(move |pos| {
        let mut logits = vec![-10.0; VOCAB];
        for l in &mut logits[128..256] {
            *l = 9.0;
        }
        logits[sentence[pos] as usize] = 10.0;
        logits
    });
    let mut e = GraphEngine::new(graph, tokenizer()).with_loop_guard(escalating_guard());
    let out = run(&mut e, sampled_thinking_request(min + 60));
    assert!(!out.text.contains("\x3c/think\x3e"));
    assert_eq!(out.usage.reasoning_tokens, (min + 60) as u32);
    assert_eq!(closed_and_escalated(&mut e), (0, 1));
    let stats = control(&mut e, "runtime_stats", json!({})).unwrap();
    assert_eq!(
        stats["loop_guard"]["config"]["escalate"]["presence_penalty"],
        1.5
    );
    let traces = control(&mut e, "traces", json!({"limit": 1})).unwrap();
    assert_eq!(traces["traces"][0]["loop_escalated_at"], min);
    assert_eq!(traces["traces"][0]["loop_closed_at"], Value::Null);
    assert_eq!(traces["traces"][0]["path"], "logits");
}

#[test]
fn loop_escalation_that_does_not_help_closes_a_window_later() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    let window = tachyon_serve::loop_guard::WINDOW;
    let mut e =
        engine(FakeGraph::scripted(looping_reasoning(200))).with_loop_guard(escalating_guard());
    let out = run(&mut e, sampled_thinking_request(min + window + 40));
    let close = out.text.find("\x3c/think\x3e").expect("closed");
    assert_eq!(close, "\x3cthink\x3e".len() + min + window);
    assert_eq!(closed_and_escalated(&mut e), (1, 1));
    let traces = control(&mut e, "traces", json!({"limit": 1})).unwrap();
    assert_eq!(traces["traces"][0]["loop_escalated_at"], min);
    assert_eq!(traces["traces"][0]["loop_closed_at"], min + window);
}

#[test]
fn greedy_requests_keep_closing_at_once_with_an_escalation_configured() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    let mut e =
        engine(FakeGraph::scripted(looping_reasoning(200))).with_loop_guard(escalating_guard());
    let out = run(&mut e, thinking_request(min + 40));
    let close = out.text.find("\x3c/think\x3e").expect("closed");
    assert_eq!(close, "\x3cthink\x3e".len() + min);
    assert_eq!(closed_and_escalated(&mut e), (1, 0));
}

type Penalties = Rc<RefCell<Vec<(f32, f32)>>>;
type Initial = Rc<RefCell<Option<tachyon_engine::sample::SampleParams>>>;

/// A graph that draws on the device (scripted ids) and records the penalty
/// changes the engine asks for.
struct SampledGraph {
    script: Vec<u32>,
    pos: usize,
    accept: bool,
    penalties: Penalties,
    initial: Initial,
}

impl SampledGraph {
    fn next(&mut self) -> u32 {
        let t = self.script.get(self.pos).copied().unwrap_or(IM_END);
        self.pos += 1;
        t
    }
}

impl DecodeGraph for SampledGraph {
    fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, Error> {
        unreachable!("device path")
    }

    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
        unreachable!("device path")
    }

    fn device_sampling_supported(&self) -> bool {
        true
    }

    fn prefill_token_sampled(
        &mut self,
        _tokens: &[u32],
        params: &tachyon_engine::sample::SampleParams,
    ) -> Result<u32, Error> {
        self.pos = 0;
        *self.initial.borrow_mut() = Some(*params);
        Ok(self.next())
    }

    fn decode_token(&mut self, _token: u32) -> Result<u32, Error> {
        Ok(self.next())
    }

    fn set_sampling_penalties(&mut self, presence: f32, frequency: f32) -> Result<(), Error> {
        if !self.accept {
            return Err(Error::InvalidConfig("refused".into()));
        }
        self.penalties.borrow_mut().push((presence, frequency));
        Ok(())
    }
}

impl Introspect for SampledGraph {}

fn sampled_graph(accept: bool) -> (SampledGraph, Penalties, Initial) {
    let penalties = Penalties::default();
    let initial = Initial::default();
    let graph = SampledGraph {
        script: looping_reasoning(200),
        pos: 0,
        accept,
        penalties: penalties.clone(),
        initial: initial.clone(),
    };
    (graph, penalties, initial)
}

#[test]
fn loop_escalation_on_the_device_path_switches_the_device_sampler() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    let window = tachyon_serve::loop_guard::WINDOW;
    let (graph, penalties, initial) = sampled_graph(true);
    let mut e = GraphEngine::new(graph, tokenizer()).with_loop_guard(escalating_guard());
    let mut req = sampled_thinking_request(min + window + 40);
    req.sampling.presence_penalty = Some(0.5);
    let out = run(&mut e, req);
    let close = out.text.find("\x3c/think\x3e").expect("closed");
    assert_eq!(close, "\x3cthink\x3e".len() + min + window);
    // The request's own 0.5 is below the escalation's 1.5; the history is
    // kept from the first draw so the switch covers everything drawn so far.
    assert_eq!(*penalties.borrow(), vec![(1.5, 0.0)]);
    let p = initial.borrow().expect("params");
    assert_eq!((p.presence_penalty, p.history), (0.5, true));
    let traces = control(&mut e, "traces", json!({"limit": 1})).unwrap();
    assert_eq!(traces["traces"][0]["path"], "sampled-fast");
    assert_eq!(traces["traces"][0]["loop_escalated_at"], min);
}

#[test]
fn a_device_sampler_that_refuses_the_escalation_falls_back_to_closing() {
    let min = tachyon_serve::loop_guard::MIN_TOKENS as usize;
    let (graph, penalties, _) = sampled_graph(false);
    let mut e = GraphEngine::new(graph, tokenizer()).with_loop_guard(escalating_guard());
    let out = run(&mut e, sampled_thinking_request(min + 40));
    let close = out.text.find("\x3c/think\x3e").expect("closed");
    assert_eq!(close, "\x3cthink\x3e".len() + min);
    assert!(penalties.borrow().is_empty());
    assert_eq!(closed_and_escalated(&mut e), (1, 0));
}
