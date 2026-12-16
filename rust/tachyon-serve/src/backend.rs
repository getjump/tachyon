//! Canonical backend contract.
//!
//! Every wire protocol (OpenAI Chat, OpenAI Responses, Anthropic Messages) is
//! translated into a [`GenerateRequest`] here. The engine stays behind
//! [`Backend`]; nothing in this crate loads a model or touches MLX.

use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use futures_util::Stream;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// Conversation role understood by the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    #[default]
    User,
    Assistant,
    Tool,
}

impl Role {
    pub const fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// A flattened text message.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Assistant reasoning carried back in history (`reasoning_content`).
    pub reasoning: Option<String>,
    /// Calls an assistant turn made.
    pub tool_calls: Vec<ToolCall>,
    /// For `tool` turns: the call this result answers.
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            ..Self::default()
        }
    }
}

/// One function call, `arguments` as JSON text (the OpenAI wire form).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// One function tool offered to the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
    pub strict: bool,
}

/// Sampling controls. `None` fields fall back to the engine defaults, which
/// are greedy unless changed at runtime (MCP `set_sampling_defaults`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sampling {
    pub trajectory_width: Option<u8>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    /// `Some(0.0)` overrides a non-zero engine default; `None` keeps it.
    pub presence_penalty: Option<f32>,
    /// `Some(0.0)` overrides a non-zero engine default; `None` keeps it.
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    /// Additive logit bias per token id, each in `-100..=100`.
    pub logit_bias: Vec<(u32, f32)>,
}

/// Log-probability of one generated token and its strongest alternatives.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top: Vec<TopLogprob>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopLogprob {
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    StopSequence,
    Length,
    ContentFilter,
    ToolCalls,
}

impl FinishReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop | FinishReason::StopSequence => "stop",
            FinishReason::Length => "length",
            FinishReason::ContentFilter => "content_filter",
            FinishReason::ToolCalls => "tool_calls",
        }
    }

    /// Anthropic spelling of the same outcome.
    pub const fn anthropic_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "end_turn",
            FinishReason::StopSequence => "stop_sequence",
            FinishReason::Length => "max_tokens",
            FinishReason::ContentFilter => "refusal",
            FinishReason::ToolCalls => "tool_use",
        }
    }
}

/// Token accounting reported by the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Output tokens spent inside the reasoning block.
    pub reasoning_tokens: u32,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: u32,
}

impl Usage {
    pub const fn new(input_tokens: u32, output_tokens: u32) -> Self {
        Self {
            input_tokens,
            output_tokens,
            reasoning_tokens: 0,
            cached_tokens: 0,
        }
    }

    pub fn total(&self) -> u32 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

/// Thinking budget requested by a wire protocol, normalized once here.
///
/// `enabled` is false when the caller asked for no hidden reasoning (or left it
/// at the default); `effort` carries the OpenAI/Responses spelling; `budget`
/// carries the Anthropic/Qwen token budget. Adapters never pass raw wire names
/// into the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thinking {
    pub enabled: bool,
    pub effort: Option<ReasoningEffort>,
    pub budget_tokens: Option<u32>,
}

impl Thinking {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            effort: None,
            budget_tokens: None,
        }
    }

    /// Effort-based control. `none` disables thinking entirely.
    pub const fn with_effort(effort: ReasoningEffort) -> Self {
        Self {
            enabled: !matches!(effort, ReasoningEffort::None),
            effort: Some(effort),
            budget_tokens: None,
        }
    }

    /// Explicit token budget (Anthropic `thinking.type: enabled`).
    pub const fn with_budget(budget_tokens: u32) -> Self {
        Self {
            enabled: true,
            effort: None,
            budget_tokens: Some(budget_tokens),
        }
    }

    /// Adaptive thinking: the engine picks a budget.
    pub const fn adaptive() -> Self {
        Self {
            enabled: true,
            effort: None,
            budget_tokens: None,
        }
    }
}

/// OpenAI/Responses `reasoning_effort` spellings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ReasoningEffort {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// One event from the engine. Streams always end with [`Delta::Done`].
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Text(String),
    /// Log-probabilities of the next tokens, sent only when requested. They
    /// precede the [`Delta::Text`] that carries the same tokens' text.
    Logprobs(Vec<TokenLogprob>),
    Done {
        finish_reason: FinishReason,
        usage: Usage,
    },
}

/// Engine failure, mapped onto a wire error envelope by the adapters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendError {
    /// The model is not loaded or the engine is shutting down.
    Unavailable(String),
    /// Admission refused the request because the engine is saturated.
    Overloaded(String),
    /// The request cannot be served as asked (a prompt longer than the
    /// model's context, an unsupported combination): a client error, not an
    /// engine failure.
    InvalidRequest { message: String, code: String },
    /// Internal engine failure.
    Internal(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::Unavailable(m) => write!(f, "unavailable: {m}"),
            BackendError::Overloaded(m) => write!(f, "overloaded: {m}"),
            BackendError::InvalidRequest { message, code } => {
                write!(f, "invalid request ({code}): {message}")
            }
            BackendError::Internal(m) => write!(f, "internal: {m}"),
        }
    }
}

impl std::error::Error for BackendError {}

/// Boxed engine stream.
pub type BoxStream = Pin<Box<dyn Stream<Item = Result<Delta, BackendError>> + Send>>;

/// Cooperative cancellation flag shared with the engine.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    /// The shared flag, for code that polls it without this type.
    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }
}

/// Cancels the engine stream when the HTTP response body is dropped before the
/// terminal event arrives. This is what makes client disconnects free KV blocks.
pub struct CancelOnDrop {
    inner: BoxStream,
    token: CancelToken,
    armed: bool,
}

impl CancelOnDrop {
    pub fn new(inner: BoxStream, token: CancelToken) -> Self {
        Self {
            inner,
            token,
            armed: true,
        }
    }
}

impl Stream for CancelOnDrop {
    type Item = Result<Delta, BackendError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(Delta::Done {
                finish_reason,
                usage,
            }))) => {
                this.armed = false;
                Poll::Ready(Some(Ok(Delta::Done {
                    finish_reason,
                    usage,
                })))
            }
            Poll::Ready(Some(Err(e))) => {
                this.armed = false;
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                this.armed = false;
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
        }
    }
}

/// Fully normalized generation request.
///
/// Adapters lower `tool_choice` before this point: `none` sends no tools,
/// `required` and named choices force the call opening through `prefill`.
#[derive(Clone, Debug, Default)]
pub struct GenerateRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub stop: Vec<String>,
    /// Normalized reasoning control; `None` means the protocol did not ask.
    pub thinking: Option<Thinking>,
    /// Structured-output schema from `response_format` / `text.format`, as
    /// the wire sent it; engines compile it with [`crate::constraint`].
    pub response_format: Option<Value>,
    /// Function tools rendered into the prompt.
    pub tools: Vec<ToolSpec>,
    /// `Some(k)`: report each token's logprob and `k` alternatives.
    pub logprobs: Option<u8>,
    /// Raw completion prompt (legacy `/v1/completions`); skips the chat
    /// template and `messages`.
    pub prompt: Option<String>,
    /// Assistant text forced after the generation prompt. The engine does
    /// not emit it; the adapter that set it accounts for it.
    pub prefill: String,
    pub cancel: CancelToken,
    /// Tag of this generation in the engine's per-request log lines; the
    /// engine backend numbers it when empty.
    pub request_id: String,
    /// How the request uses the engine's prefix snapshot store, as the client
    /// declared it ([`crate::chat::prefix_use`]).
    pub prefix_use: tachyon_engine::worker::PrefixUse,
    /// The stop sequence that ended the stream, written by the backend when it
    /// finishes with [`FinishReason::StopSequence`]. Adapters that report the
    /// matched sequence (Anthropic `stop_sequence`) read it; the engine
    /// truncates the output at the match, so the text alone cannot name it.
    pub stop_matched: Arc<Mutex<Option<String>>>,
}

/// An introspection or control operation for the engine (MCP tools). `op`
/// names the operation, `args` its JSON arguments; the answer is JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlRequest {
    pub op: String,
    pub args: Value,
}

/// Boxed future for [`Backend::control`].
pub type ControlFuture =
    Pin<Box<dyn std::future::Future<Output = Result<Value, BackendError>> + Send>>;

/// Liveness of the engine behind the adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Health {
    Ready,
    ModelUnloaded,
    EngineDead,
}

/// Per-backend serving metrics exposed by `GET /metrics`.
///
/// Backends without instrumentation return [`Metrics::default`] (zeros).
/// [`MockBackend`] reports [`Metrics::demo`] with the number of live producers
/// as the queue depth; the real engine fills these from its worker counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Mean time to first token, milliseconds.
    pub ttft_ms: f64,
    /// Mean inter-token latency, milliseconds.
    pub itl_ms: f64,
    /// Requests waiting for admission.
    pub queue_depth: u64,
    /// KV cache occupancy in `0.0..=1.0`.
    pub kv_occupancy: f64,
    /// Prefix-cache hit rate in `0.0..=1.0`.
    pub prefix_hit_rate: f64,
    /// Bytes swapped out of the KV cache.
    pub swap_bytes: u64,
    /// Prefill retries taken after a GPU command-buffer timeout.
    pub gpu_timeout_retries: u64,
    /// GPU command-buffer timeouts seen in prefill, retried or not.
    pub gpu_timeouts: u64,
}

impl Metrics {
    /// Deterministic fake values for tests and mock backends.
    pub const fn demo() -> Self {
        Self {
            ttft_ms: 12.5,
            itl_ms: 4.25,
            queue_depth: 0,
            kv_occupancy: 0.375,
            prefix_hit_rate: 0.5,
            swap_bytes: 0,
            gpu_timeout_retries: 0,
            gpu_timeouts: 0,
        }
    }
}

/// The one trait the adapters depend on. Implement it with the real engine
/// worker; tests use [`MockBackend`].
pub trait Backend: Send + Sync + 'static {
    /// Model ids this backend can serve.
    fn models(&self) -> Vec<String>;

    /// Engine readiness, used by `GET /ready`.
    fn health(&self) -> Health;

    /// Why the engine is not ready (a reload in progress, the crash that kept
    /// it down), shown in `GET /ready`. `None` while it serves.
    fn health_detail(&self) -> Option<String> {
        None
    }

    /// Serving metrics for `GET /metrics`. Defaults to zeroes.
    fn metrics(&self) -> Metrics {
        Metrics::default()
    }

    /// Prompt token count for usage fields that must be reported before the
    /// first token (Anthropic `message_start`). Engines with a real tokenizer
    /// override this; the default is a whitespace estimate.
    fn count_tokens(&self, messages: &[Message]) -> u32 {
        messages
            .iter()
            .map(|m| word_count(&m.content))
            .sum::<u32>()
            .max(1)
    }

    /// Longest context the model can hold (prompt plus generated tokens), or
    /// `None` when the backend does not know. Adapters reject over-long
    /// requests with it before starting a stream; the engine enforces the
    /// same limit at prefill with the exact prompt length.
    fn context_len(&self) -> Option<usize> {
        None
    }

    /// Start a streamed generation. Must be called inside a tokio runtime.
    fn stream(&self, req: GenerateRequest) -> Result<BoxStream, BackendError>;

    /// Run an introspection/control operation on the engine thread.
    fn control(&self, req: ControlRequest) -> ControlFuture {
        let op = req.op;
        Box::pin(async move {
            Err(BackendError::Unavailable(format!(
                "this backend has no control surface ({op})"
            )))
        })
    }
}

/// Deterministic chunking that preserves the input exactly when concatenated.
pub fn chunk_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if ch.is_whitespace() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn word_count(text: &str) -> u32 {
    text.split_whitespace().count() as u32
}

/// Counters a test can assert on.
#[derive(Debug, Default)]
pub struct Stats {
    pub started: AtomicU64,
    pub completed: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    pub produced: AtomicU64,
}

impl Stats {
    pub fn started(&self) -> u64 {
        self.started.load(Ordering::SeqCst)
    }
    pub fn completed(&self) -> u64 {
        self.completed.load(Ordering::SeqCst)
    }
    pub fn cancelled(&self) -> u64 {
        self.cancelled.load(Ordering::SeqCst)
    }
    pub fn failed(&self) -> u64 {
        self.failed.load(Ordering::SeqCst)
    }
    pub fn produced(&self) -> u64 {
        self.produced.load(Ordering::SeqCst)
    }
}

/// Replacement chunks for the default echo script.
#[derive(Clone, Debug)]
pub struct Script {
    pub chunks: Vec<String>,
    pub finish_reason: FinishReason,
    pub usage: Option<Usage>,
    /// Emit an internal error after this many successful chunks.
    pub error_after: Option<usize>,
}

impl Script {
    pub fn new(chunks: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            chunks: chunks.into_iter().map(Into::into).collect(),
            finish_reason: FinishReason::Stop,
            usage: None,
            error_after: None,
        }
    }
}

/// Counts an admitted producer even if its task is dropped before its first poll.
struct MockWorker(Arc<AtomicU64>);

impl MockWorker {
    fn start(queue: &Arc<AtomicU64>) -> Self {
        queue.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(queue))
    }
}

impl Drop for MockWorker {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
struct MockInner {
    models: Vec<String>,
    health: Health,
    script: Option<Script>,
    capacity: usize,
    delay: Duration,
    stats: Arc<Stats>,
    /// Fixed snapshot for [`MockBackend::with_metrics`]; `None` tracks producers.
    metrics: Option<Metrics>,
    /// Context length served by [`Backend::context_len`].
    context_len: Option<usize>,
    queue: Arc<AtomicU64>,
    requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

/// In-memory backend: echoes the last user turn, chunked by whitespace.
///
/// The producer writes into a bounded channel, so a slow client applies real
/// backpressure to the backend instead of growing an unbounded buffer.
#[derive(Clone)]
pub struct MockBackend {
    inner: Arc<MockInner>,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockBackend {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(MockInner {
                models: vec!["tachyon-mock".to_string()],
                health: Health::Ready,
                script: None,
                capacity: 8,
                delay: Duration::ZERO,
                stats: Arc::new(Stats::default()),
                metrics: None,
                context_len: None,
                queue: Arc::new(AtomicU64::new(0)),
                requests: Arc::new(Mutex::new(Vec::new())),
            }),
        }
    }

    pub fn stats(&self) -> Arc<Stats> {
        self.inner.stats.clone()
    }

    pub fn with_models(mut self, models: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Arc::make_mut(&mut self.inner).models = models.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_health(mut self, health: Health) -> Self {
        Arc::make_mut(&mut self.inner).health = health;
        self
    }

    pub fn with_script(mut self, script: Script) -> Self {
        Arc::make_mut(&mut self.inner).script = Some(script);
        self
    }

    pub fn with_capacity(mut self, capacity: usize) -> Self {
        Arc::make_mut(&mut self.inner).capacity = capacity.max(1);
        self
    }

    pub fn with_delay(mut self, delay: Duration) -> Self {
        Arc::make_mut(&mut self.inner).delay = delay;
        self
    }

    /// Report this fixed snapshot instead of the live queue depth.
    pub fn with_metrics(mut self, metrics: Metrics) -> Self {
        Arc::make_mut(&mut self.inner).metrics = Some(metrics);
        self
    }

    /// Report `len` from [`Backend::context_len`], for adapter pre-checks.
    pub fn with_context_len(mut self, len: usize) -> Self {
        Arc::make_mut(&mut self.inner).context_len = Some(len);
        self
    }

    /// The normalized request the engine saw last, for adapter mapping tests.
    pub fn last_request(&self) -> Option<GenerateRequest> {
        self.inner
            .requests
            .lock()
            .expect("request log")
            .last()
            .cloned()
    }
}

impl Backend for MockBackend {
    fn models(&self) -> Vec<String> {
        self.inner.models.clone()
    }

    /// Echoes the operation so the MCP plumbing is testable without a model.
    fn control(&self, req: ControlRequest) -> ControlFuture {
        Box::pin(async move {
            Ok(serde_json::json!({"backend": "mock", "op": req.op, "args": req.args}))
        })
    }

    fn health(&self) -> Health {
        self.inner.health
    }

    fn metrics(&self) -> Metrics {
        self.inner.metrics.unwrap_or_else(|| Metrics {
            queue_depth: self.inner.queue.load(Ordering::SeqCst),
            ..Metrics::demo()
        })
    }

    fn context_len(&self) -> Option<usize> {
        self.inner.context_len
    }

    fn stream(&self, req: GenerateRequest) -> Result<BoxStream, BackendError> {
        if req.sampling.trajectory_width.is_some() {
            return Err(BackendError::Unavailable(
                "mock backend has no token search".into(),
            ));
        }
        self.inner
            .requests
            .lock()
            .expect("request log")
            .push(req.clone());
        match self.inner.health {
            Health::Ready => {}
            Health::ModelUnloaded => {
                return Err(BackendError::Unavailable("model_unloaded".to_string()));
            }
            Health::EngineDead => {
                return Err(BackendError::Unavailable("engine_dead".to_string()));
            }
        }

        let input_tokens = req
            .messages
            .iter()
            .map(|m| word_count(&m.content))
            .chain(req.prompt.as_deref().map(word_count))
            .sum::<u32>()
            .max(1);
        let script = self
            .inner
            .script
            .clone()
            .unwrap_or_else(|| echo_script(&req, input_tokens));

        let (tx, rx) = mpsc::channel(self.inner.capacity);
        let logprobs = req.logprobs;
        let stats = self.inner.stats.clone();
        let worker = MockWorker::start(&self.inner.queue);
        let delay = self.inner.delay;
        let cancel = req.cancel.clone();
        let total = script.chunks.len();

        tokio::spawn(async move {
            // Drop the guard before the sender, so the gauge hits zero with EOF.
            let _worker = worker;
            stats.started.fetch_add(1, Ordering::SeqCst);
            for (idx, chunk) in script.chunks.iter().enumerate() {
                if cancel.is_cancelled() {
                    stats.cancelled.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if let Some(k) = logprobs
                    && tx
                        .send(Ok(Delta::Logprobs(vec![mock_logprob(chunk, k)])))
                        .await
                        .is_err()
                {
                    stats.cancelled.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                match tx.send(Ok(Delta::Text(chunk.clone()))).await {
                    Ok(()) => {
                        stats.produced.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(_) => {
                        stats.cancelled.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                }
                if script.error_after == Some(idx + 1) {
                    let _ = tx
                        .send(Err(BackendError::Internal(
                            "mock stream failure".to_string(),
                        )))
                        .await;
                    stats.failed.fetch_add(1, Ordering::SeqCst);
                    return;
                }
            }

            let usage = script
                .usage
                .unwrap_or(Usage::new(input_tokens, total as u32));
            if tx
                .send(Ok(Delta::Done {
                    finish_reason: script.finish_reason,
                    usage,
                }))
                .await
                .is_err()
            {
                stats.cancelled.fetch_add(1, Ordering::SeqCst);
                return;
            }
            stats.completed.fetch_add(1, Ordering::SeqCst);
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}

/// One chunk as a token: logprob -0.25, alternatives `alt0`, `alt1`, ...
fn mock_logprob(chunk: &str, k: u8) -> TokenLogprob {
    let top = std::iter::once(TopLogprob {
        token: chunk.to_string(),
        bytes: chunk.as_bytes().to_vec(),
        logprob: -0.25,
    })
    .chain((0..k.saturating_sub(1)).map(|i| {
        let token = format!("alt{i}");
        TopLogprob {
            bytes: token.as_bytes().to_vec(),
            token,
            logprob: -2.0 - f32::from(i),
        }
    }))
    .take(k as usize)
    .collect();
    TokenLogprob {
        token: chunk.to_string(),
        bytes: chunk.as_bytes().to_vec(),
        logprob: -0.25,
        top,
    }
}

fn echo_script(req: &GenerateRequest, input_tokens: u32) -> Script {
    let mut text = match &req.prompt {
        Some(prompt) => prompt.clone(),
        None => req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .or_else(|| req.messages.last())
            .map(|m| m.content.clone())
            .unwrap_or_default(),
    };

    let mut stopped = false;
    // The earliest match wins; on a tie the longer sequence is the one the
    // engine's incremental match reports.
    if let Some((pos, stop)) = req
        .stop
        .iter()
        .filter_map(|stop| text.find(stop.as_str()).map(|pos| (pos, stop)))
        .min_by(|a, b| a.0.cmp(&b.0).then(b.1.len().cmp(&a.1.len())))
    {
        text.truncate(pos);
        stopped = true;
        *req.stop_matched.lock().expect("stop slot") = Some(stop.clone());
    }

    let mut chunks = chunk_text(&text);
    let mut finish_reason = if stopped {
        FinishReason::StopSequence
    } else {
        FinishReason::Stop
    };
    if chunks.len() > req.max_tokens {
        chunks.truncate(req.max_tokens);
        finish_reason = FinishReason::Length;
    }
    let output_tokens = chunks.len() as u32;

    Script {
        chunks,
        finish_reason,
        usage: Some(Usage::new(input_tokens, output_tokens)),
        error_after: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking_preserves_text() {
        for text in [
            "Hello world",
            "Hello  world\n",
            "",
            " leading",
            "trailing ",
            "multi\nline\ttext with spaces",
        ] {
            let chunks = chunk_text(text);
            assert_eq!(chunks.concat(), text);
        }
    }

    #[test]
    fn cancel_token_is_shared() {
        let token = CancelToken::new();
        let clone = token.clone();
        assert!(!clone.is_cancelled());
        token.cancel();
        assert!(clone.is_cancelled());
    }
}
