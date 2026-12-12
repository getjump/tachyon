//! Engine-backed [`Backend`]: a persistent inference-owner thread.
//!
//! `ModelGraph` (and therefore every MLX handle) is `!Send`, so it is built,
//! used and dropped on one dedicated thread. Callers only exchange plain data
//! over channels: generations stream [`Delta`]s back, control operations (the
//! MCP tools) return JSON through a oneshot.
//!
//! [`GraphEngine`] is generic over the graph: any [`DecodeGraph`] that also
//! implements [`Introspect`] serves with sampling, logprobs, structured
//! output, stop sequences and cancellation. `TACHYON_BACKEND=mlx` selects
//! [`ModelGraph`]; `torch` is reserved for `TorchGraph` from `tachyon-torch`.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

#[cfg(feature = "mlx")]
use tachyon_engine::decode::ModelGraph;
use tachyon_engine::sample::SampleParams;
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::chat_template::{
    ChatTemplate, Message as TemplateMessage, ReasoningEffort as TemplateEffort,
    Role as TemplateRole, TemplateFamily, ToolCall as TemplateCall, ToolSpec as TemplateTool,
};
use tachyon_model::probe::{CaptureSpec, Edit, EditKind};
use tachyon_model::tokenizer::Tokenizer;

use crate::backend::{
    Backend, BackendError, BoxStream, ControlFuture, ControlRequest, Delta, FinishReason,
    GenerateRequest, Health, Message, Metrics, ReasoningEffort, Role, Thinking, TokenLogprob,
    TopLogprob, Usage,
};
use crate::constraint::{JsonConstraint, ResponseFormat};
use crate::introspect::Introspect;
use crate::loop_guard::{LoopAction, LoopGuard, LoopGuardConfig};
use crate::output::THINK_OPEN;
use crate::sampler::{Sampled, Sampler, SamplerConfig};

/// Local wall-clock time, ISO 8601 with milliseconds and the UTC offset
/// (`2026-01-15T14:03:22.123+00:00`), to line backend logs up with client
/// session logs.
#[cfg(unix)]
fn local_timestamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return format!("{}.{:03}", now.as_secs(), now.subsec_millis());
    }
    let off = tm.tm_gmtoff / 60;
    let sign = if off < 0 { '-' } else { '+' };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}{sign}{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        now.subsec_millis(),
        off.abs() / 60,
        off.abs() % 60
    )
}

/// UTC wall-clock time where `localtime_r` is absent.
#[cfg(not(unix))]
fn local_timestamp() -> String {
    utc_timestamp(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default(),
    )
}

/// ISO 8601 UTC with milliseconds (`2026-01-15T14:03:22.123Z`) for a time
/// since the Unix epoch.
#[cfg_attr(unix, allow(dead_code))]
fn utc_timestamp(now: std::time::Duration) -> String {
    let secs = now.as_secs();
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60,
        now.subsec_millis()
    )
}

/// Deltas buffered between the inference thread and a slow consumer before
/// `blocking_send` stalls decoding; cancellation does not wait for the buffer.
const STREAM_CAPACITY: usize = 256;
const STATUS_LOADING: u8 = 0;
const STATUS_READY: u8 = 1;
const STATUS_DEAD: u8 = 2;
const TRACE_SLOTS: usize = 64;
const MAX_PROBE_TOKENS: usize = 1024;

/// One request handed to the inference-owner thread.
pub type EngineRequest = GenerateRequest;

/// A generation engine. The real implementation is [`GraphEngine`]; tests
/// supply deterministic doubles so no checkpoint is ever loaded.
pub trait Engine: 'static {
    /// Run one generation, calling `emit` for each delta.
    ///
    /// `emit` returns `false` when the consumer is gone (client disconnect or
    /// cancellation), and the engine must stop promptly in that case.
    fn run(
        &mut self,
        request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError>;

    /// Introspection / control (the MCP tools), between generations.
    fn control(&mut self, request: ControlRequest) -> Result<Value, BackendError> {
        Err(BackendError::Unavailable(format!(
            "engine has no control surface ({})",
            request.op
        )))
    }
}

// One message per request, moved through a channel once: boxing the request
// would add an allocation without saving anything.
#[allow(clippy::large_enum_variant)]
enum Command {
    Generate {
        request: EngineRequest,
        out: mpsc::Sender<Result<Delta, BackendError>>,
    },
    Control {
        request: ControlRequest,
        out: oneshot::Sender<Result<Value, BackendError>>,
    },
}

/// Generation requests allowed to wait behind the running one before new ones
/// are refused with `429` (`EngineBackend::with_queue_limit`).
pub const DEFAULT_QUEUE_LIMIT: usize = 64;

/// [`Backend`] that owns a dedicated inference thread.
///
/// Requests queue while the engine loads; `/ready` reports `model_unloaded`
/// until the loader returns. A load failure, or a panic while serving, marks
/// the backend dead: `/ready` reports `engine_dead` and every queued or later
/// request receives an error. At most `queue_limit` generations wait; past
/// that `stream` returns [`BackendError::Overloaded`].
pub struct EngineBackend {
    models: Vec<String>,
    status: Arc<AtomicU8>,
    commands: mpsc::UnboundedSender<Command>,
    next_request: AtomicU64,
    /// Generations sent to the engine thread and not yet started.
    pending: Arc<AtomicUsize>,
    queue_limit: usize,
}

/// Text of a panic payload, for the log and the error sent to the client.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

/// Answer every queued and later command with `err` until the backend is
/// dropped. Runs on the engine thread once it can no longer serve.
fn refuse_all(
    rx: &mut mpsc::UnboundedReceiver<Command>,
    pending: &AtomicUsize,
    err: &BackendError,
) {
    while let Some(command) = rx.blocking_recv() {
        match command {
            Command::Generate { out, .. } => {
                pending.fetch_sub(1, Ordering::SeqCst);
                let _ = out.blocking_send(Err(err.clone()));
            }
            Command::Control { out, .. } => {
                let _ = out.send(Err(err.clone()));
            }
        }
    }
}

impl EngineBackend {
    /// Spawn the inference thread. `make_engine` runs on that thread, so it may
    /// build an MLX graph.
    pub fn spawn<E, F>(make_engine: F, models: Vec<String>) -> Self
    where
        E: Engine,
        F: FnOnce() -> Result<E, BackendError> + Send + 'static,
    {
        let (commands, mut rx) = mpsc::unbounded_channel::<Command>();
        let status = Arc::new(AtomicU8::new(STATUS_LOADING));
        let thread_status = Arc::clone(&status);
        let pending = Arc::new(AtomicUsize::new(0));
        let thread_pending = Arc::clone(&pending);

        let spawned = std::thread::Builder::new()
            .name("tachyon-engine".to_string())
            .spawn(move || {
                let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make_engine))
                    .unwrap_or_else(|payload| {
                        Err(BackendError::Unavailable(format!(
                            "engine_dead: model load panicked: {}",
                            panic_message(payload.as_ref())
                        )))
                    });
                let mut engine = match loaded {
                    Ok(engine) => {
                        thread_status.store(STATUS_READY, Ordering::SeqCst);
                        engine
                    }
                    Err(err) => {
                        thread_status.store(STATUS_DEAD, Ordering::SeqCst);
                        refuse_all(&mut rx, &thread_pending, &err);
                        return;
                    }
                };

                // A panic leaves the graph and its caches in an unknown state,
                // so the engine is not reused: the request that hit it gets an
                // error, the backend turns dead and refuses the rest.
                let dead = |what: &str, payload: Box<dyn std::any::Any + Send>| {
                    let message = panic_message(payload.as_ref());
                    eprintln!("tachyon-engine: {what} panicked, engine is dead: {message}");
                    thread_status.store(STATUS_DEAD, Ordering::SeqCst);
                    BackendError::Unavailable(format!("engine_dead: {what} panicked: {message}"))
                };
                while let Some(command) = rx.blocking_recv() {
                    match command {
                        Command::Generate { request, out } => {
                            thread_pending.fetch_sub(1, Ordering::SeqCst);
                            // The client left while the request waited.
                            if request.cancel.is_cancelled() || out.is_closed() {
                                continue;
                            }
                            let cancel = request.cancel.clone();
                            let mut emit = |delta: Delta| -> bool {
                                if cancel.is_cancelled() {
                                    return false;
                                }
                                out.blocking_send(Ok(delta)).is_ok()
                            };
                            let ran =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    engine.run(request, &mut emit)
                                }));
                            match ran {
                                Ok(Ok(())) => {}
                                Ok(Err(err)) => {
                                    let _ = out.blocking_send(Err(err));
                                }
                                Err(payload) => {
                                    let err = dead("generation", payload);
                                    let _ = out.blocking_send(Err(err.clone()));
                                    drop(engine);
                                    refuse_all(&mut rx, &thread_pending, &err);
                                    return;
                                }
                            }
                        }
                        Command::Control { request, out } => {
                            let ran =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    engine.control(request)
                                }));
                            match ran {
                                Ok(result) => {
                                    let _ = out.send(result);
                                }
                                Err(payload) => {
                                    let err = dead("control operation", payload);
                                    let _ = out.send(Err(err.clone()));
                                    drop(engine);
                                    refuse_all(&mut rx, &thread_pending, &err);
                                    return;
                                }
                            }
                        }
                    }
                }
            });

        if spawned.is_err() {
            status.store(STATUS_DEAD, Ordering::SeqCst);
        }

        Self {
            models,
            status,
            commands,
            next_request: AtomicU64::new(1),
            pending,
            queue_limit: DEFAULT_QUEUE_LIMIT,
        }
    }

    /// Generations allowed to wait behind the running one; more are refused
    /// with [`BackendError::Overloaded`] (`429`). At least 1.
    pub fn with_queue_limit(mut self, limit: usize) -> Self {
        self.queue_limit = limit.max(1);
        self
    }

    /// Spawn a Qwen4 engine on the MLX graph. Nothing loads until the worker
    /// thread starts.
    #[cfg(feature = "mlx")]
    pub fn spawn_qwen4(
        model_dir: impl Into<PathBuf>,
        tokenizer_path: impl Into<PathBuf>,
        model_id: impl Into<String>,
        ablation: Option<PathBuf>,
        ablation_default: Option<bool>,
    ) -> Self {
        let model_dir = model_dir.into();
        let tokenizer_path = tokenizer_path.into();
        let model_id = model_id.into();
        // One process, two ids: the sidecar is switched per request.
        let mut models = vec![model_id.clone()];
        if ablation.is_some() {
            models.push(format!("{model_id}{ABLITERATED_SUFFIX}"));
        }
        Self::spawn(
            move || {
                Qwen4Engine::load(
                    &model_dir,
                    &tokenizer_path,
                    ablation.as_deref(),
                    ablation_default,
                )
            },
            models,
        )
    }

    /// Spawn an engine over any [`DecodeGraph`]: `make_graph` and the
    /// tokenizer load on the inference thread, so the graph need not be `Send`.
    pub fn spawn_graph<G, F>(
        make_graph: F,
        tokenizer_path: impl Into<PathBuf>,
        models: Vec<String>,
    ) -> Self
    where
        G: DecodeGraph + Introspect + 'static,
        F: FnOnce() -> Result<G, tachyon_core::Error> + Send + 'static,
    {
        let tokenizer_path = tokenizer_path.into();
        Self::spawn(
            move || GraphEngine::load_graph(&tokenizer_path, make_graph),
            models,
        )
    }

    /// Spawn a ZAYA engine (`tachyon_engine::zaya`); weights quantize at load
    /// per `TACHYON_ZAYA_BITS`.
    #[cfg(feature = "mlx")]
    pub fn spawn_zaya(
        model_dir: impl Into<PathBuf>,
        tokenizer_path: impl Into<PathBuf>,
        model_id: impl Into<String>,
    ) -> Self {
        let model_dir = model_dir.into();
        let tokenizer_path = tokenizer_path.into();
        Self::spawn(
            move || load_zaya(&model_dir, &tokenizer_path),
            vec![model_id.into()],
        )
    }

    /// Wait (blocking) for the loader to finish. Returns `false` on load
    /// failure or timeout. Intended for CLI startup, not the HTTP runtime.
    pub fn wait_ready(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            match self.status.load(Ordering::SeqCst) {
                STATUS_READY => return true,
                STATUS_DEAD => return false,
                _ if std::time::Instant::now() >= deadline => return false,
                _ => std::thread::sleep(std::time::Duration::from_millis(1)),
            }
        }
    }
}

impl Backend for EngineBackend {
    fn models(&self) -> Vec<String> {
        self.models.clone()
    }

    fn health(&self) -> Health {
        match self.status.load(Ordering::SeqCst) {
            STATUS_READY => Health::Ready,
            STATUS_DEAD => Health::EngineDead,
            _ => Health::ModelUnloaded,
        }
    }

    fn metrics(&self) -> Metrics {
        Metrics {
            queue_depth: self.pending.load(Ordering::SeqCst) as u64,
            ..Metrics::default()
        }
    }

    fn stream(&self, mut req: GenerateRequest) -> Result<BoxStream, BackendError> {
        if self.status.load(Ordering::SeqCst) == STATUS_DEAD {
            return Err(BackendError::Unavailable("engine_dead".to_string()));
        }
        let queued = self.pending.fetch_add(1, Ordering::SeqCst);
        if queued >= self.queue_limit {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(BackendError::Overloaded(format!(
                "{queued} requests are already waiting (queue limit {}); retry later",
                self.queue_limit
            )));
        }
        if req.request_id.is_empty() {
            req.request_id = format!("r{}", self.next_request.fetch_add(1, Ordering::Relaxed));
        }
        let (out, rx) = mpsc::channel(STREAM_CAPACITY);
        if self
            .commands
            .send(Command::Generate { request: req, out })
            .is_err()
        {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(BackendError::Unavailable(
                "engine worker stopped".to_string(),
            ));
        }
        Ok(Box::pin(ReceiverStream::new(rx)))
    }

    /// Control operations queue behind running generations on the engine
    /// thread, so they never race a forward pass.
    fn control(&self, request: ControlRequest) -> ControlFuture {
        let (out, rx) = oneshot::channel();
        let sent = self.commands.send(Command::Control { request, out });
        Box::pin(async move {
            sent.map_err(|_| BackendError::Unavailable("engine worker stopped".to_string()))?;
            rx.await
                .map_err(|_| BackendError::Unavailable("engine worker stopped".to_string()))?
        })
    }
}

/// Bytes and kind of every token id, built once from the tokenizer.
struct Vocab {
    bytes: Vec<Vec<u8>>,
    special: Vec<bool>,
}

impl Vocab {
    fn new(tokenizer: &Tokenizer) -> Self {
        let (bytes, special) = tokenizer.token_table().into_iter().unzip();
        Self { bytes, special }
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn text(&self, id: u32) -> String {
        self.bytes
            .get(id as usize)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }
}

/// One finished request, kept for the `traces` tool.
#[derive(Clone, Debug)]
struct Trace {
    at_unix_ms: u128,
    prompt_tokens: u32,
    cached_tokens: u32,
    output_tokens: u32,
    reasoning_tokens: u32,
    /// Reasoning tokens when the loop guard closed the reasoning.
    loop_closed_at: Option<u32>,
    /// Reasoning tokens when the loop guard escalated the sampler.
    loop_escalated_at: Option<u32>,
    ttft_ms: f64,
    decode_tok_s: f64,
    finish: &'static str,
    path: &'static str,
    sampling: String,
    constrained: bool,
    logprobs: bool,
    tools: usize,
    /// Prefix-cache outcome of the prefill: kind of the snapshot reused and why
    /// the longest reusable prefix was not ("none" when nothing was lost).
    hit_kind: &'static str,
    miss: &'static str,
    lost_tokens: u32,
}

#[derive(Default)]
struct Counters {
    requests: u64,
    cancelled: u64,
    prompt_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    loop_closed: u64,
    loop_escalated: u64,
}

/// Generation over any [`DecodeGraph`]: chat templating, sampling, logprobs,
/// structured output, stops, thinking budgets, and the control tools.
pub struct GraphEngine<G> {
    graph: G,
    tokenizer: Tokenizer,
    vocab: Vocab,
    eos: Vec<u32>,
    think_close: Option<u32>,
    /// The tokenizer decodes an unfinished character to several U+FFFD.
    byte_fallback: bool,
    /// The chat shape requests render to.
    family: TemplateFamily,
    defaults: SamplerConfig,
    /// Defaults for chat requests with reasoning off; `None` uses `defaults`.
    defaults_off: Option<SamplerConfig>,
    counters: Counters,
    traces: VecDeque<Trace>,
    loaded_at: Instant,
    /// Abliteration for requests that name the base model id; a request for
    /// `<id>-abliterated` always runs ablated. Switched by the `ablation`
    /// toggle. Meaningless when the graph has no sidecar.
    ablation_default: bool,
    /// Draw sampled tokens on the device (`TACHYON_DEVICE_SAMPLING=0` turns
    /// it off: every sampled request then takes the host logits path).
    device_sampling: bool,
    /// Reasoning loop guard (`TACHYON_LOOP_GUARD=0` turns it off; the
    /// `loop_guard` toggle switches it at runtime).
    loop_guard: LoopGuardConfig,
}

/// Model-id suffix that selects the abliterated mode of the same weights.
pub const ABLITERATED_SUFFIX: &str = "-abliterated";

/// The Qwen4 engine on MLX.
#[cfg(feature = "mlx")]
pub type Qwen4Engine = GraphEngine<ModelGraph>;

#[cfg(feature = "mlx")]
impl GraphEngine<ModelGraph> {
    /// Load the tokenizer and then the checkpoint. The checkpoint is ~32 GB;
    /// call this only on the inference-owner thread.
    pub fn load(
        model_dir: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        ablation: Option<&Path>,
        ablation_default: Option<bool>,
    ) -> Result<Self, BackendError> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(map_core)?;
        let mut graph = ModelGraph::load_with_ablation(model_dir, ablation).map_err(map_core)?;
        crate::introspect::remember_fused_default(&graph);
        // A loaded sidecar is on unless the caller asked for a clean default.
        let default =
            ablation_default.unwrap_or(graph.ablation_enabled()) && graph.ablation_available();
        graph.set_ablation_enabled(default).map_err(map_core)?;
        Self::new(graph, tokenizer)
            .with_ablation_default(default)
            .with_env_sampling_defaults()
    }
}

impl<G: DecodeGraph + Introspect + 'static> GraphEngine<G> {
    /// Load the tokenizer, then build the graph: any backend's loader. Call
    /// it on the inference-owner thread (see [`EngineBackend::spawn_graph`]).
    pub fn load_graph(
        tokenizer_path: impl AsRef<Path>,
        make_graph: impl FnOnce() -> Result<G, tachyon_core::Error>,
    ) -> Result<Self, BackendError> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(map_core)?;
        let graph = make_graph().map_err(map_core)?;
        Self::new(graph, tokenizer).with_env_sampling_defaults()
    }

    /// Clients that send no sampling (omp does not) otherwise decode greedily,
    /// and greedy reasoning loops: TACHYON_SAMPLING_DEFAULTS='{"temperature":1.0,...}'.
    fn with_env_sampling_defaults(self) -> Result<Self, BackendError> {
        let mut engine = self;
        if let Some(value) = env_json(SAMPLING_DEFAULTS_ENV)? {
            engine = engine
                .with_sampling_defaults(&value)
                .map_err(|e| BackendError::Internal(format!("{SAMPLING_DEFAULTS_ENV}: {e}")))?;
        }
        if let Some(value) = env_json(SAMPLING_DEFAULTS_OFF_ENV)? {
            engine = engine
                .with_sampling_defaults_off(&value)
                .map_err(|e| BackendError::Internal(format!("{SAMPLING_DEFAULTS_OFF_ENV}: {e}")))?;
        }
        Ok(engine)
    }
}

#[cfg(feature = "mlx")]
/// A ZAYA engine: ZAYA chat shape, the checkpoint's end-of-turn ids, and the
/// model card's sampling (temperature 0.6, top-p 0.95) unless
/// `TACHYON_SAMPLING_DEFAULTS` says otherwise.
pub fn load_zaya(
    model_dir: &Path,
    tokenizer_path: &Path,
) -> Result<GraphEngine<tachyon_engine::zaya::ZayaGraph>, BackendError> {
    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(map_core)?;
    let opts = tachyon_engine::zaya::load_options().map_err(map_core)?;
    let graph = tachyon_engine::zaya::ZayaGraph::load(model_dir, &opts).map_err(map_core)?;
    let eos = graph.eos_token_ids().to_vec();
    let mut engine = GraphEngine::new(graph, tokenizer).with_chat_family(TemplateFamily::Zaya, eos);
    let defaults = env_json(SAMPLING_DEFAULTS_ENV)?
        .unwrap_or_else(|| json!({"temperature": 0.6, "top_p": 0.95}));
    engine = engine
        .with_sampling_defaults(&defaults)
        .map_err(|e| BackendError::Internal(format!("{SAMPLING_DEFAULTS_ENV}: {e}")))?;
    if let Some(value) = env_json(SAMPLING_DEFAULTS_OFF_ENV)? {
        engine = engine
            .with_sampling_defaults_off(&value)
            .map_err(|e| BackendError::Internal(format!("{SAMPLING_DEFAULTS_OFF_ENV}: {e}")))?;
    }
    Ok(engine)
}

fn env_json(name: &str) -> Result<Option<Value>, BackendError> {
    match std::env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)
            .map(Some)
            .map_err(|e| BackendError::Internal(format!("{name}: {e}"))),
        _ => Ok(None),
    }
}

/// JSON object of sampling defaults applied at load, same keys as `set_sampling_defaults`.
pub const SAMPLING_DEFAULTS_ENV: &str = "TACHYON_SAMPLING_DEFAULTS";

/// Overrides of [`SAMPLING_DEFAULTS_ENV`] for chat requests with reasoning off
/// (Qwen4's card: thinking 1.0 / 0.95 / 20, non-thinking 0.7 / 0.80 / 20 with
/// presence 1.5).
pub const SAMPLING_DEFAULTS_OFF_ENV: &str = "TACHYON_SAMPLING_DEFAULTS_OFF";

impl<G: DecodeGraph + Introspect + 'static> GraphEngine<G> {
    pub fn new(graph: G, tokenizer: Tokenizer) -> Self {
        let vocab = Vocab::new(&tokenizer);
        let eos = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| tokenizer.token_id(t))
            .collect();
        let think_close = tokenizer.token_id("\x3c/think\x3e");
        let byte_fallback = tokenizer.byte_fallback();
        Self {
            graph,
            tokenizer,
            vocab,
            eos,
            think_close,
            byte_fallback,
            family: TemplateFamily::Qwen,
            defaults: SamplerConfig::default(),
            defaults_off: None,
            counters: Counters::default(),
            traces: VecDeque::new(),
            loaded_at: Instant::now(),
            ablation_default: false,
            device_sampling: std::env::var("TACHYON_DEVICE_SAMPLING").map_or(true, |v| v != "0"),
            loop_guard: LoopGuardConfig::from_env(),
        }
    }

    pub fn graph(&self) -> &G {
        &self.graph
    }

    /// Render chats in `family`'s shape and stop on `eos` (the model's own
    /// end-of-turn ids, replacing the Qwen defaults).
    pub fn with_chat_family(mut self, family: TemplateFamily, eos: Vec<u32>) -> Self {
        self.family = family;
        if !eos.is_empty() {
            self.eos = eos;
        }
        self
    }

    /// Abliteration for requests that name the base model id (the
    /// `-abliterated` id is always ablated); only used when the graph has a
    /// sidecar.
    pub fn with_ablation_default(mut self, on: bool) -> Self {
        self.ablation_default = on;
        self
    }

    /// The loop guard configuration, replacing the environment's.
    pub fn with_loop_guard(mut self, cfg: LoopGuardConfig) -> Self {
        self.loop_guard = cfg;
        self
    }

    /// Defaults for requests that leave sampling unset; unknown keys are an error.
    pub fn with_sampling_defaults(mut self, args: &Value) -> Result<Self, String> {
        apply_sampling(&mut self.defaults, args)?;
        Ok(self)
    }

    /// Defaults for chat requests with reasoning off: `args` over the current
    /// defaults.
    pub fn with_sampling_defaults_off(mut self, args: &Value) -> Result<Self, String> {
        let mut cfg = self.defaults.clone();
        apply_sampling(&mut cfg, args)?;
        self.defaults_off = Some(cfg);
        Ok(self)
    }

    fn defaults_for(&self, thinking: Option<Thinking>) -> &SamplerConfig {
        match (thinking, &self.defaults_off) {
            (Some(t), Some(off)) if !t.enabled => off,
            _ => &self.defaults,
        }
    }

    /// The prompt text: chat template (with tools) or a raw prompt, then the
    /// forced assistant prefill.
    fn render(&self, req: &GenerateRequest) -> Result<String, BackendError> {
        let mut text = match &req.prompt {
            Some(prompt) => prompt.clone(),
            None => {
                let messages: Vec<TemplateMessage> = req
                    .messages
                    .iter()
                    .map(template_message)
                    .collect::<Result<_, _>>()?;
                let tools: Vec<TemplateTool> = req
                    .tools
                    .iter()
                    .map(|t| TemplateTool {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters: t.parameters.clone(),
                    })
                    .collect();
                template_for(self.family, req.thinking)
                    .render(&messages, &tools)
                    .map_err(|e| BackendError::Internal(format!("chat template: {e}")))?
            }
        };
        text.push_str(&req.prefill);
        Ok(text)
    }

    fn token_logprob(&self, sampled: &Sampled) -> TokenLogprob {
        let entry = |id: u32| {
            self.vocab
                .bytes
                .get(id as usize)
                .cloned()
                .unwrap_or_default()
        };
        TokenLogprob {
            token: self.vocab.text(sampled.token),
            bytes: entry(sampled.token),
            logprob: sampled.logprob,
            top: sampled
                .top
                .iter()
                .map(|&(id, lp)| TopLogprob {
                    token: self.vocab.text(id),
                    bytes: entry(id),
                    logprob: lp,
                })
                .collect(),
        }
    }

    /// Sample from `logits`, honouring the JSON automaton when it is active.
    fn pick(
        &self,
        logits: &mut [f32],
        sampler: &mut Sampler,
        constraint: Option<&mut JsonConstraint>,
        top_logprobs: Option<usize>,
    ) -> Result<Sampled, BackendError> {
        let vocab = &self.vocab;
        let eos = &self.eos;
        let sampled = match constraint {
            Some(c) => {
                if c.is_closed() {
                    let token = *eos.first().ok_or_else(|| {
                        BackendError::Internal("tokenizer has no end-of-turn token".into())
                    })?;
                    return Ok(Sampled {
                        token,
                        logprob: 0.0,
                        top: Vec::new(),
                    });
                }
                let complete = c.is_complete();
                let checker: &JsonConstraint = c;
                let mut allow = |t: u32| -> bool {
                    let i = t as usize;
                    if i >= vocab.len() {
                        return false;
                    }
                    if eos.contains(&t) {
                        return complete;
                    }
                    !vocab.special[i] && checker.accepts(&vocab.bytes[i])
                };
                let sampled = sampler
                    .sample(logits, &mut allow, top_logprobs)
                    .ok_or_else(|| {
                        BackendError::Internal("no token satisfies response_format".into())
                    })?;
                if !eos.contains(&sampled.token) {
                    c.advance(&vocab.bytes[sampled.token as usize]);
                }
                sampled
            }
            None => {
                let mut allow = |t: u32| (t as usize) < vocab.len();
                sampler
                    .sample(logits, &mut allow, top_logprobs)
                    .ok_or_else(|| BackendError::Internal("logits are all NaN".into()))?
            }
        };
        sampler.observe(sampled.token);
        Ok(sampled)
    }

    fn generate(
        &mut self,
        req: GenerateRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        let started = Instant::now();
        if self.graph.ablation_available() {
            let on = req.model.ends_with(ABLITERATED_SUFFIX) || self.ablation_default;
            self.graph
                .set_ablation(on)
                .map_err(|e| BackendError::Internal(format!("ablation: {e}")))?;
        }
        let rendered = self.render(&req)?;
        if let Ok(path) = std::env::var("TACHYON_DUMP_PROMPT") {
            let _ = std::fs::write(path, &rendered);
        }
        let prompt = self.tokenizer.encode(&rendered);
        let input_tokens = prompt.len() as u32;
        if req.max_tokens == 0 {
            emit(Delta::Done {
                finish_reason: FinishReason::Stop,
                usage: Usage::new(input_tokens, 0),
            });
            return Ok(());
        }
        if prompt.is_empty() {
            return Err(BackendError::Internal("empty prompt".to_string()));
        }

        let cfg = SamplerConfig::resolve(&req.sampling, self.defaults_for(req.thinking));
        let mut constraint = match &req.response_format {
            Some(value) => ResponseFormat::from_wire(value)
                .and_then(|f| f.constraint())
                .map_err(|e| BackendError::Internal(format!("response_format: {e}")))?,
            None => None,
        };
        let thinking_on = req.prompt.is_none()
            && req.prefill.is_empty()
            && req.thinking.is_none_or(|t| t.enabled);
        let budget = req.thinking.and_then(|t| t.budget_tokens);
        let top_logprobs = req.logprobs.map(|k| k as usize);
        let plain =
            top_logprobs.is_none() && constraint.is_none() && !self.graph.interventions_active();
        let greedy_fast = plain && cfg.is_plain_greedy();
        let sampled_fast = plain
            && self.device_sampling
            && cfg.is_plain_sampled()
            && self.graph.device_sampling_supported();
        let fast = greedy_fast || sampled_fast;
        let escalates = thinking_on
            && self.loop_guard.enabled
            && self.think_close.is_some()
            && cfg.temperature > 0.0
            && self.loop_guard.escalate.is_some();
        let device_params = SampleParams {
            temperature: cfg.temperature,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            min_p: cfg.min_p,
            seed: cfg.seed,
            vocab: self.vocab.len(),
            presence_penalty: cfg.presence_penalty,
            frequency_penalty: cfg.frequency_penalty,
            history: escalates,
        };
        let request_penalties = (cfg.presence_penalty, cfg.frequency_penalty);
        let sampling_desc = format!(
            "t={} top_p={} top_k={} min_p={} seed={:?}",
            cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, cfg.seed
        );
        let mut sampler = Sampler::new(cfg, &prompt);
        let mut in_reasoning = thinking_on;
        let mut guard = (thinking_on && self.loop_guard.enabled && self.think_close.is_some())
            .then(|| LoopGuard::new(self.loop_guard));
        let mut loop_closed_at = None;
        let mut loop_escalated_at = None;

        let stop = &req.stop;
        let stop_hold = stop
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1);

        let mut pending: Option<Sampled> = None;
        let mut logits: Vec<f32> = Vec::new();
        self.graph.set_cancel(Some(req.cancel.flag()));
        // Chat prompts get split points for the chunk plan, so the next turn
        // continues exactly from this prompt's generation header; raw prompts
        // keep the plain grid. `render` appends the prefill.
        let splits = match &req.prompt {
            None => crate::chat::prompt_splits(
                &self.tokenizer,
                &rendered,
                rendered.len() - req.prefill.len(),
                &prompt,
            ),
            Some(_) => Vec::new(),
        };
        let _nice = tachyon_engine::nice::request_start();
        if let Some(deep) = tachyon_engine::nice::shed_due() {
            self.graph.shed_memory(deep);
        }
        self.graph.set_prefill_splits(prompt.len(), splits);
        self.graph.set_prefix_use(req.prefix_use);
        let prefilled = if sampled_fast {
            self.graph.prefill_token_sampled(&prompt, &device_params)
        } else if fast {
            self.graph.prefill_token(&prompt)
        } else {
            self.graph.prefill(&prompt).map(|l| {
                logits = l;
                0
            })
        };
        self.graph.set_cancel(None);
        let mut next = match prefilled {
            Ok(t) if fast => t,
            Ok(_) => {
                let active = constraint.as_mut().filter(|_| !in_reasoning);
                let s = self.pick(&mut logits, &mut sampler, active, top_logprobs)?;
                let t = s.token;
                pending = Some(s);
                t
            }
            Err(tachyon_core::Error::Cancelled) => {
                let total = started.elapsed();
                self.counters.requests += 1;
                self.counters.prompt_tokens += input_tokens as u64;
                self.counters.cached_tokens += self.graph.cached_tokens() as u64;
                self.counters.cancelled += 1;
                let (hit_kind, miss, lost_tokens) = self.prefix_fields(
                    input_tokens,
                    total.as_secs_f64() * 1e3,
                    0.0,
                    0,
                    "cancelled-in-prefill",
                    &format!("id={}", req.request_id),
                );
                self.push_trace(Trace {
                    at_unix_ms: unix_ms(),
                    prompt_tokens: input_tokens,
                    cached_tokens: self.graph.cached_tokens(),
                    output_tokens: 0,
                    reasoning_tokens: 0,
                    loop_closed_at: None,
                    loop_escalated_at: None,
                    ttft_ms: total.as_secs_f64() * 1e3,
                    decode_tok_s: 0.0,
                    finish: "cancelled",
                    path: path_name(greedy_fast, sampled_fast),
                    sampling: sampling_desc,
                    constrained: req.response_format.is_some(),
                    logprobs: top_logprobs.is_some(),
                    tools: req.tools.len(),
                    hit_kind,
                    miss,
                    lost_tokens,
                });
                return Ok(());
            }
            Err(e) => return Err(map_core(e)),
        };
        let ttft = started.elapsed();
        let cached = self.graph.cached_tokens();

        // `max_tokens` comes from the client: reserve a bounded amount up front.
        let mut generated = Vec::<u32>::with_capacity(req.max_tokens.min(4096));
        let mut text = String::new();
        let mut detok = IncrementalDecode::default();
        let mut emitted = 0usize;
        let mut first_chunk = true;
        let mut output_tokens = 0u32;
        let mut reasoning_tokens = 0u32;
        let mut finish_reason = FinishReason::Length;
        let mut cancelled = false;

        let mut graph_time = std::time::Duration::ZERO;
        let mut emit_time = std::time::Duration::ZERO;
        let mut emit_t = |delta: Delta| -> bool {
            let t0 = Instant::now();
            let kept = emit(delta);
            emit_time += t0.elapsed();
            kept
        };
        for step in 0..req.max_tokens {
            if req.cancel.is_cancelled() {
                cancelled = true;
                break;
            }
            let token = next;
            if self.eos.contains(&token) {
                finish_reason = FinishReason::Stop;
                break;
            }
            if let Some(s) = pending.take()
                && top_logprobs.is_some()
                && !emit_t(Delta::Logprobs(vec![self.token_logprob(&s)]))
            {
                cancelled = true;
                break;
            }
            generated.push(token);
            output_tokens += 1;
            let mut looping = false;
            let mut escalate = None;
            if in_reasoning {
                reasoning_tokens += 1;
                if Some(token) == self.think_close {
                    in_reasoning = false;
                } else if let Some(g) = guard.as_mut() {
                    match g.step(token) {
                        LoopAction::Continue => {}
                        LoopAction::Escalate(e) => escalate = Some(e),
                        LoopAction::Close => looping = true,
                    }
                }
            }
            // `text` stays equal to `decode(&generated)`; only the unsettled
            // tail is re-decoded. A match of the end marker cannot lie wholly
            // inside the settled prefix (earlier steps already searched it).
            let settled = detok.push(&mut text, &generated, |ids| self.tokenizer.decode(ids));

            let mut end_of_turn = false;
            if let Some(pos) = find_from(
                &text,
                settled.saturating_sub(IM_END_MARK.len() - 1),
                IM_END_MARK,
            ) {
                text.truncate(pos);
                end_of_turn = true;
            }
            if end_of_turn {
                if emitted < text.len()
                    && !emit_text(&mut emit_t, &mut first_chunk, thinking_on, &text[emitted..])
                {
                    cancelled = true;
                    break;
                }
                emitted = text.len();
                finish_reason = FinishReason::Stop;
                break;
            }
            if let Some(pos) = earliest_stop(&text, emitted, stop) {
                if pos > emitted
                    && !emit_text(
                        &mut emit_t,
                        &mut first_chunk,
                        thinking_on,
                        &text[emitted..pos],
                    )
                {
                    cancelled = true;
                    break;
                }
                text.truncate(pos);
                emitted = pos;
                finish_reason = FinishReason::StopSequence;
                break;
            }
            let safe = safe_prefix(&text, emitted, stop_hold, self.byte_fallback);
            if safe > emitted {
                if !emit_text(
                    &mut emit_t,
                    &mut first_chunk,
                    thinking_on,
                    &text[emitted..safe],
                ) {
                    cancelled = true;
                    break;
                }
                emitted = safe;
            }

            if step + 1 == req.max_tokens {
                finish_reason = FinishReason::Length;
                break;
            }
            if let (Some(e), Some(g)) = (escalate, &guard) {
                let presence = request_penalties.0.max(e.presence_penalty);
                let frequency = request_penalties.1.max(e.frequency_penalty);
                let applied = if sampled_fast {
                    self.graph
                        .set_sampling_penalties(presence, frequency)
                        .is_ok()
                } else if !fast && sampler.config().temperature > 0.0 {
                    sampler.set_penalties(presence, frequency);
                    true
                } else {
                    false
                };
                if applied {
                    eprintln!(
                        "{} tachyon: reasoning loop id={} after {reasoning_tokens} tokens (seen {:.0}% of the last {}), escalating to presence_penalty={presence} frequency_penalty={frequency}",
                        local_timestamp(),
                        req.request_id,
                        g.fraction() * 100.0,
                        g.window()
                    );
                    self.counters.loop_escalated += 1;
                    loop_escalated_at = Some(reasoning_tokens);
                } else {
                    looping = true;
                }
            }
            if looping && let Some(g) = &guard {
                eprintln!(
                    "{} tachyon: reasoning loop id={} after {reasoning_tokens} tokens (seen {:.0}% of the last {}), closing reasoning",
                    local_timestamp(),
                    req.request_id,
                    g.fraction() * 100.0,
                    g.window()
                );
                self.counters.loop_closed += 1;
                loop_closed_at = Some(reasoning_tokens);
            }
            let force_close =
                in_reasoning && (looping || budget.is_some_and(|b| reasoning_tokens >= b));
            let graph_t0 = Instant::now();
            next = if fast {
                let n = if step + 2 == req.max_tokens {
                    self.graph.decode_token_last(token).map_err(map_core)?
                } else {
                    self.graph.decode_token(token).map_err(map_core)?
                };
                match (force_close, self.think_close) {
                    (true, Some(close)) => close,
                    _ => n,
                }
            } else {
                logits = self.graph.decode(token).map_err(map_core)?;
                if let (true, Some(close)) = (force_close, self.think_close) {
                    sampler.observe(close);
                    close
                } else {
                    let active = constraint.as_mut().filter(|_| !in_reasoning);
                    let s = self.pick(&mut logits, &mut sampler, active, top_logprobs)?;
                    let t = s.token;
                    pending = Some(s);
                    t
                }
            };
            let step_t = graph_t0.elapsed();
            graph_time += step_t;
            if let Some(deep) = tachyon_engine::nice::shed_due() {
                self.graph.shed_memory(deep);
            }
            tachyon_engine::nice::decode_step(step_t);
        }

        self.counters.requests += 1;
        self.counters.prompt_tokens += input_tokens as u64;
        self.counters.output_tokens += output_tokens as u64;
        self.counters.cached_tokens += cached as u64;
        let total = started.elapsed();
        let decode_s = (total - ttft).as_secs_f64();
        let finish_name = if cancelled {
            "cancelled"
        } else {
            finish_reason.as_str()
        };
        let decode_ms_per_tok = if output_tokens > 1 {
            decode_s * 1e3 / (output_tokens - 1) as f64
        } else {
            0.0
        };
        let host_ms_per_tok = if output_tokens > 1 {
            (decode_s - graph_time.as_secs_f64()).max(0.0) * 1e3 / (output_tokens - 1) as f64
        } else {
            0.0
        };
        let split = format!(
            "id={} use={:?} decode_graph_ms_tok={:.1} decode_host_ms_tok={:.1} emit_ms={:.0}",
            req.request_id,
            req.prefix_use,
            decode_ms_per_tok - host_ms_per_tok,
            host_ms_per_tok,
            emit_time.as_secs_f64() * 1e3
        );
        let (hit_kind, miss, lost_tokens) = self.prefix_fields(
            input_tokens,
            ttft.as_secs_f64() * 1e3,
            decode_ms_per_tok,
            output_tokens,
            finish_name,
            &split,
        );
        self.push_trace(Trace {
            at_unix_ms: unix_ms(),
            prompt_tokens: input_tokens,
            cached_tokens: cached,
            output_tokens,
            reasoning_tokens,
            loop_closed_at,
            loop_escalated_at,
            ttft_ms: ttft.as_secs_f64() * 1e3,
            decode_tok_s: if decode_s > 0.0 {
                output_tokens.saturating_sub(1) as f64 / decode_s
            } else {
                0.0
            },
            finish: if cancelled {
                "cancelled"
            } else {
                finish_reason.as_str()
            },
            path: path_name(greedy_fast, sampled_fast),
            sampling: sampling_desc,
            constrained: req.response_format.is_some(),
            logprobs: top_logprobs.is_some(),
            tools: req.tools.len(),
            hit_kind,
            miss,
            lost_tokens,
        });
        if cancelled {
            self.counters.cancelled += 1;
            return Ok(());
        }

        if emitted < text.len() && !emit_text(emit, &mut first_chunk, thinking_on, &text[emitted..])
        {
            return Ok(());
        }
        let _ = emit(Delta::Done {
            finish_reason,
            usage: Usage {
                input_tokens,
                output_tokens,
                reasoning_tokens,
                cached_tokens: cached,
            },
        });
        Ok(())
    }

    /// The prefix-cache fields of a [`Trace`] and the per-request log line:
    /// `tachyon: prefix prompt=.. cached=.. hit_kind=.. miss=.. ..` (see
    /// `PrefixReport::log_line`, then `extra`), prefixed with [`local_timestamp`].
    /// One line per request, cancelled ones too.
    fn prefix_fields(
        &self,
        input_tokens: u32,
        ttft_ms: f64,
        decode_ms_per_tok: f64,
        output_tokens: u32,
        finish: &str,
        extra: &str,
    ) -> (&'static str, &'static str, u32) {
        let Some(report) = self.graph.prefix_report() else {
            return ("none", "disabled", 0);
        };
        if report.prompt_tokens as u32 != input_tokens {
            // The prefill ended before it judged the store: a stale report.
            return ("none", "other", 0);
        }
        let line = report.log_line(ttft_ms, decode_ms_per_tok, output_tokens, finish);
        eprintln!("{} {line} {extra}", local_timestamp());
        (
            report.hit_kind.as_str(),
            report.verdict.reason.as_str(),
            report.verdict.lost as u32,
        )
    }

    fn push_trace(&mut self, trace: Trace) {
        if self.traces.len() == TRACE_SLOTS {
            self.traces.pop_front();
        }
        self.traces.push_back(trace);
    }

    fn handle(&mut self, op: &str, args: &Value) -> Result<Value, String> {
        match op {
            "runtime_stats" => Ok(json!({
                "backend": self.graph.backend_name(),
                "uptime_s": self.loaded_at.elapsed().as_secs_f64(),
                "vocab_size": self.vocab.len(),
                "requests": self.counters.requests,
                "cancelled": self.counters.cancelled,
                "prompt_tokens": self.counters.prompt_tokens,
                "output_tokens": self.counters.output_tokens,
                "cached_prompt_tokens": self.counters.cached_tokens,
                "loop_guard": {
                    "config": self.loop_guard.json(),
                    "closed": self.counters.loop_closed,
                    "escalated": self.counters.loop_escalated,
                },
                "sampling_defaults": sampler_json(&self.defaults),
                "sampling_defaults_reasoning_off": self.defaults_off.as_ref().map(sampler_json),
                "ablation": {
                    "available": self.graph.ablation_available(),
                    "enabled_now": self.graph.ablation_enabled(),
                    "default_for_base_id": self.ablation_default,
                },
                "graph": self.graph.runtime(),
            })),
            "traces" => {
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(16) as usize;
                let traces: Vec<Value> = self
                    .traces
                    .iter()
                    .rev()
                    .take(limit.min(TRACE_SLOTS))
                    .map(|t| {
                        json!({
                            "at_unix_ms": t.at_unix_ms as u64,
                            "prompt_tokens": t.prompt_tokens,
                            "cached_tokens": t.cached_tokens,
                            "output_tokens": t.output_tokens,
                            "reasoning_tokens": t.reasoning_tokens,
                            "loop_closed_at": t.loop_closed_at,
                            "loop_escalated_at": t.loop_escalated_at,
                            "ttft_ms": round(t.ttft_ms),
                            "decode_tok_s": round(t.decode_tok_s),
                            "finish": t.finish,
                            "path": t.path,
                            "sampling": t.sampling,
                            "constrained": t.constrained,
                            "logprobs": t.logprobs,
                            "tools": t.tools,
                            "prefix_hit_kind": t.hit_kind,
                            "prefix_miss": t.miss,
                            "prefix_lost_tokens": t.lost_tokens,
                        })
                    })
                    .collect();
                Ok(json!({"traces": traces}))
            }
            "tokenize" => {
                let text = args
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or("tokenize needs 'text'")?;
                let ids = self.tokenizer.encode(text);
                let shown: Vec<Value> = ids
                    .iter()
                    .take(512)
                    .map(|&id| json!({"id": id, "piece": self.vocab.text(id)}))
                    .collect();
                Ok(json!({"count": ids.len(), "tokens": shown, "truncated": ids.len() > 512}))
            }
            "probe" => self.probe(args),
            "profile" => self.graph.profile(args),
            "get_sampling_defaults" => Ok(sampler_json(&self.defaults)),
            "set_sampling_defaults" => {
                let mut cfg = self.defaults.clone();
                apply_sampling(&mut cfg, args)?;
                self.defaults = cfg;
                Ok(sampler_json(&self.defaults))
            }
            "clear_prefix_cache" => self.graph.clear_prefix_cache(),
            "persist_prefix" => self
                .graph
                .persist_prefix(args.get("now").and_then(Value::as_bool).unwrap_or(false)),
            "toggle" => {
                let name = args
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("toggle needs 'name'")?;
                let value = args.get("value").unwrap_or(&Value::Null);
                if name == "loop_guard" {
                    let on = value.as_bool().ok_or("loop_guard takes a boolean")?;
                    self.loop_guard.enabled = on;
                    return Ok(json!({"loop_guard": self.loop_guard.json()}));
                }
                if name == "ablation" {
                    let on = value.as_bool().ok_or("ablation takes a boolean")?;
                    if !self.graph.ablation_available() {
                        return Err(
                            "no abliteration sidecar loaded (start serve with --ablation FILE)"
                                .into(),
                        );
                    }
                    self.graph.set_ablation(on)?;
                    self.ablation_default = on;
                    return Ok(json!({
                        "ablation": on,
                        "note": "applies to requests for the base model id and MCP generate;                                  the -abliterated id is always ablated",
                    }));
                }
                self.graph.toggle(name, value)
            }
            "list_interventions" => Ok(edits_json(&tachyon_model::probe::edits())),
            "add_intervention" => {
                let edit = parse_edit(args)?;
                let mut edits = tachyon_model::probe::edits();
                edits.push(edit);
                self.graph.set_interventions(edits)?;
                Ok(edits_json(&tachyon_model::probe::edits()))
            }
            "clear_interventions" => {
                self.graph.set_interventions(Vec::new())?;
                Ok(json!({"interventions": []}))
            }
            other => Err(format!("unknown control op '{other}'")),
        }
    }

    fn probe(&mut self, args: &Value) -> Result<Value, String> {
        let ids = if let Some(text) = args.get("prompt").and_then(Value::as_str) {
            if args.get("raw").and_then(Value::as_bool).unwrap_or(false) {
                self.tokenizer.encode(text)
            } else {
                let rendered = template_for(self.family, Some(Thinking::disabled()))
                    .render(&[TemplateMessage::new(TemplateRole::User, text)], &[])
                    .map_err(|e| e.to_string())?;
                self.tokenizer.encode(&rendered)
            }
        } else if let Some(ids) = args.get("token_ids").and_then(Value::as_array) {
            ids.iter()
                .map(|v| {
                    v.as_u64()
                        .map(|v| v as u32)
                        .ok_or("token_ids must be integers")
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            return Err("probe needs 'prompt' or 'token_ids'".into());
        };
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= self.vocab.len()) {
            return Err(format!(
                "token id {bad} is outside the vocabulary ({})",
                self.vocab.len()
            ));
        }
        if ids.is_empty() || ids.len() > MAX_PROBE_TOKENS {
            return Err(format!(
                "probe prompt must have 1..={MAX_PROBE_TOKENS} tokens, got {}",
                ids.len()
            ));
        }
        let points: Vec<String> = args
            .get("points")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let layers: Option<Vec<usize>> = args.get("layers").and_then(Value::as_array).map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|v| v as usize))
                .collect()
        });
        let values = args
            .get("values")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(64) as usize;
        let top_k = args
            .get("top_k")
            .and_then(Value::as_u64)
            .unwrap_or(10)
            .min(50) as usize;
        let spec = CaptureSpec {
            points,
            layers,
            values,
            streams: self.graph.streams(),
            top_experts: args
                .get("top_experts")
                .and_then(Value::as_u64)
                .unwrap_or(8)
                .min(32) as usize,
            router_positions: args
                .get("router_positions")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .min(16) as usize,
        };
        let out = self.graph.probe(&ids, spec)?;
        let max_records = args
            .get("max_records")
            .and_then(Value::as_u64)
            .unwrap_or(400)
            .min(2000) as usize;
        let total = out.records.len();
        let records: Vec<Value> = out
            .records
            .iter()
            .take(max_records)
            .map(|r| {
                let mut v = json!({
                    "point": r.point,
                    "layer": r.layer,
                    "shape": r.shape,
                    "all": stats_json(&r.all),
                    "last_position": stats_json(&r.last),
                });
                if !r.values.is_empty() {
                    v["values"] = json!(r.values);
                }
                if !r.stream_norms.is_empty() {
                    v["stream_norms"] = json!(r.stream_norms);
                }
                if !r.experts.is_empty() {
                    v["experts"] = json!(
                        r.experts
                            .iter()
                            .map(|row| row
                                .iter()
                                .map(|(e, w)| json!({"expert": e, "weight": round(*w as f64)}))
                                .collect::<Vec<_>>())
                            .collect::<Vec<_>>()
                    );
                }
                v
            })
            .collect();
        let mut logits = out.last_logits;
        let raw = logits.clone();
        let lse = {
            let max = raw
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            max + raw
                .iter()
                .filter(|v| v.is_finite())
                .map(|v| ((v - max) as f64).exp())
                .sum::<f64>()
                .ln() as f32
        };
        let mut top = Vec::new();
        for _ in 0..top_k {
            let Some((i, v)) = logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, v)| (i, *v))
            else {
                break;
            };
            top.push(json!({"id": i, "piece": self.vocab.text(i as u32), "logit": v, "logprob": v - lse}));
            logits[i] = f32::NEG_INFINITY;
        }
        let mut hot: Vec<(usize, u64)> = out
            .expert_hits
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(i, n)| (i, *n))
            .collect();
        hot.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let routed: u64 = out.expert_hits.iter().sum();
        Ok(json!({
            "prompt_tokens": ids.len(),
            "records": records,
            "records_total": total,
            "records_truncated": total > max_records,
            "final_logits": {"stats": stats_json(&tachyon_model::probe::Stats::of(&raw)), "top": top},
            "expert_hits": {
                "routed_slots": routed,
                "distinct_experts": hot.len(),
                "top": hot.iter().take(16).map(|(e, n)| json!({"expert": e, "hits": n, "share": round(*n as f64 / routed.max(1) as f64)})).collect::<Vec<_>>(),
            },
        }))
    }
}

impl<G: DecodeGraph + Introspect + 'static> Engine for GraphEngine<G> {
    fn run(
        &mut self,
        request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        self.generate(request, emit)
    }

    fn control(&mut self, request: ControlRequest) -> Result<Value, BackendError> {
        self.handle(&request.op, &request.args)
            .map_err(BackendError::Internal)
    }
}

fn round(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

fn stats_json(s: &tachyon_model::probe::Stats) -> Value {
    json!({
        "count": s.count,
        "min": s.min,
        "max": s.max,
        "mean": round(s.mean),
        "std": round(s.std),
        "l2": round(s.l2),
        "abs_max": s.abs_max,
        "nan": s.nan,
        "inf": s.inf,
    })
}

fn sampler_json(cfg: &SamplerConfig) -> Value {
    json!({
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "min_p": cfg.min_p,
        "presence_penalty": cfg.presence_penalty,
        "frequency_penalty": cfg.frequency_penalty,
        "repetition_penalty": cfg.repetition_penalty,
        "seed": cfg.seed,
        "logit_bias": cfg.logit_bias.iter().map(|(id, b)| json!([id, b])).collect::<Vec<_>>(),
    })
}

/// Update defaults from JSON; unknown keys are rejected so typos surface.
pub(crate) fn apply_sampling(cfg: &mut SamplerConfig, args: &Value) -> Result<(), String> {
    let map = args
        .as_object()
        .ok_or("sampling defaults must be an object")?;
    for (key, value) in map {
        let num = || value.as_f64().ok_or(format!("{key} must be a number"));
        match key.as_str() {
            "temperature" => cfg.temperature = num()?.clamp(0.0, 2.0) as f32,
            "top_p" => cfg.top_p = num()?.clamp(0.0, 1.0) as f32,
            "top_k" => cfg.top_k = num()?.max(0.0) as usize,
            "min_p" => cfg.min_p = num()?.clamp(0.0, 1.0) as f32,
            "presence_penalty" => cfg.presence_penalty = num()?.clamp(-2.0, 2.0) as f32,
            "frequency_penalty" => cfg.frequency_penalty = num()?.clamp(-2.0, 2.0) as f32,
            "repetition_penalty" => cfg.repetition_penalty = num()?.clamp(0.01, 10.0) as f32,
            "seed" => cfg.seed = value.as_u64(),
            "logit_bias" => {
                let obj = value.as_object().ok_or("logit_bias must be an object")?;
                let mut bias = Vec::new();
                for (k, v) in obj {
                    let id: u32 = k.parse().map_err(|_| format!("bad token id '{k}'"))?;
                    let b = v.as_f64().ok_or("logit_bias values must be numbers")?;
                    bias.push((id, b.clamp(-100.0, 100.0) as f32));
                }
                cfg.logit_bias = bias;
            }
            "reset" if value.as_bool() == Some(true) => *cfg = SamplerConfig::default(),
            other => return Err(format!("unknown sampling field '{other}'")),
        }
    }
    Ok(())
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if frac == 0 => sign,
        0 => {
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

fn parse_edit(args: &Value) -> Result<Edit, String> {
    let point = args
        .get("point")
        .and_then(Value::as_str)
        .unwrap_or("resid_post")
        .to_string();
    if !matches!(point.as_str(), "resid_post" | "resid_mid") {
        return Err("interventions apply at 'resid_post' or 'resid_mid'".into());
    }
    let layer = args
        .get("layer")
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let kind = match args.get("kind").and_then(Value::as_str).unwrap_or("add") {
        "add" | "steer" => EditKind::Add {
            vector: crate::vectors::load_vector(args, "vector")?,
            alpha: args.get("alpha").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        },
        "ablate" => EditKind::Ablate {
            direction: crate::vectors::load_vector(args, "vector")?,
        },
        other => return Err(format!("unknown intervention kind '{other}' (add, ablate)")),
    };
    Ok(Edit { point, layer, kind })
}

fn edits_json(edits: &[Edit]) -> Value {
    json!({
        "interventions": edits.iter().map(|e| {
            let (kind, len, alpha) = match &e.kind {
                EditKind::Add { vector, alpha } => ("add", vector.len(), Some(*alpha)),
                EditKind::Ablate { direction } => ("ablate", direction.len(), None),
            };
            json!({"point": e.point, "layer": e.layer, "kind": kind, "dims": len, "alpha": alpha})
        }).collect::<Vec<_>>()
    })
}

fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn path_name(greedy_fast: bool, sampled_fast: bool) -> &'static str {
    if greedy_fast {
        "greedy-fast"
    } else if sampled_fast {
        "sampled-fast"
    } else {
        "logits"
    }
}

fn map_core(err: impl std::fmt::Display) -> BackendError {
    BackendError::Internal(err.to_string())
}

fn template_message(m: &Message) -> Result<TemplateMessage, BackendError> {
    let mut out = TemplateMessage::new(template_role(m.role), m.content.clone());
    out.reasoning = m.reasoning.clone();
    for call in &m.tool_calls {
        let args: Value = serde_json::from_str(&call.arguments).map_err(|e| {
            BackendError::Internal(format!("tool call arguments are not JSON: {e}"))
        })?;
        let arguments = match args {
            Value::Object(map) => map.into_iter().collect(),
            _ => Default::default(),
        };
        out.tool_calls.push(TemplateCall {
            name: call.name.clone(),
            arguments,
        });
    }
    Ok(out)
}

fn template_role(role: Role) -> TemplateRole {
    match role {
        Role::System => TemplateRole::System,
        Role::Developer => TemplateRole::Developer,
        Role::User => TemplateRole::User,
        Role::Assistant => TemplateRole::Assistant,
        Role::Tool => TemplateRole::Tool,
    }
}

fn template_effort(effort: ReasoningEffort) -> TemplateEffort {
    match effort {
        ReasoningEffort::None => TemplateEffort::Off,
        ReasoningEffort::Minimal | ReasoningEffort::Low => TemplateEffort::Low,
        ReasoningEffort::Medium | ReasoningEffort::High => TemplateEffort::High,
        ReasoningEffort::XHigh | ReasoningEffort::Max => TemplateEffort::XHigh,
    }
}

fn template_for(family: TemplateFamily, thinking: Option<Thinking>) -> ChatTemplate {
    let mut template = ChatTemplate::qwen();
    template.family = family;
    match thinking {
        None => {}
        Some(thinking) if !thinking.enabled => {
            template.enable_thinking = Some(false);
            template.reasoning_effort = Some(TemplateEffort::Off);
        }
        Some(thinking) => {
            template.enable_thinking = Some(true);
            template.reasoning_effort = thinking.effort.map(template_effort);
        }
    }
    template
}

/// Emit one text chunk. The Qwen generation prompt already opened the think
/// tag, so the first chunk of a reasoning turn carries it for the output
/// parser and for clients that reconstruct reasoning from markup.
fn emit_text(
    emit: &mut dyn FnMut(Delta) -> bool,
    first: &mut bool,
    thinking: bool,
    chunk: &str,
) -> bool {
    if chunk.is_empty() {
        return true;
    }
    if *first {
        *first = false;
        if thinking {
            return emit(Delta::Text(format!("{THINK_OPEN}{chunk}")));
        }
    }
    emit(Delta::Text(chunk.to_string()))
}

const IM_END_MARK: &str = "<|im_end|>";

/// First `needle` in `text[from..]`, with `from` moved back to a char boundary.
fn find_from(text: &str, mut from: usize, needle: &str) -> Option<usize> {
    from = from.min(text.len());
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    text[from..].find(needle).map(|pos| from + pos)
}

/// Incremental `tokenizer.decode(generated)` for byte-level BPE.
///
/// The decoder concatenates token bytes and converts them lossily, so a cut
/// between tokens is transparent as long as the bytes before it do not end in
/// a truncated (still completable) UTF-8 sequence; such a tail decodes to a
/// trailing U+FFFD. `start` is the first token not yet settled and `settled`
/// the byte length of `text` produced by the tokens before it. Each push
/// re-decodes `generated[start..]` only; the window moves to the end whenever
/// the decoded tail does not end in U+FFFD, so it stays a few tokens long.
/// (A stream of genuine U+FFFD keeps the window open: cost degrades to the
/// old quadratic behaviour there, never to a wrong result.)
#[derive(Default)]
struct IncrementalDecode {
    start: usize,
    settled: usize,
}

impl IncrementalDecode {
    /// Make `text == decode(generated)`; returns the byte length of the prefix
    /// of `text` that is unchanged since the previous call.
    fn push(
        &mut self,
        text: &mut String,
        generated: &[u32],
        decode: impl FnOnce(&[u32]) -> String,
    ) -> usize {
        let unchanged = self.settled;
        let tail = decode(&generated[self.start..]);
        text.truncate(self.settled);
        text.push_str(&tail);
        if !tail.ends_with('\u{FFFD}') {
            self.start = generated.len();
            self.settled = text.len();
        }
        unchanged
    }
}

/// Earliest stop sequence starting at or after `from`.
fn earliest_stop(text: &str, from: usize, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter_map(|needle| text[from..].find(needle).map(|pos| from + pos))
        .min()
}

/// Emit point that leaves `hold` bytes (and the final character) unemitted, so
/// a stop sequence or a multi-token character can still complete.
///
/// With `byte_fallback` a trailing run of U+FFFD is held whole: SentencePiece
/// byte fallback (Gemma-style tokenizers) decodes an unfinished k-byte
/// character to k replacement characters, not one as byte-level BPE does.
fn safe_prefix(text: &str, emitted: usize, hold: usize, byte_fallback: bool) -> usize {
    let mut cut = text.len().saturating_sub(hold);
    if let Some((last, _)) = text.char_indices().next_back() {
        cut = cut.min(last);
    }
    if byte_fallback {
        cut = cut.min(text.trim_end_matches('\u{FFFD}').len());
    }
    if cut <= emitted {
        return emitted;
    }
    while cut > emitted && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{CancelToken, Sampling};

    #[test]
    fn utc_timestamp_is_iso_8601() {
        let at = |s: u64, ms: u32| utc_timestamp(std::time::Duration::new(s, ms * 1_000_000));
        assert_eq!(at(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(at(951_782_400, 0), "2000-02-29T00:00:00.000Z");
        assert_eq!(at(1_765_456_789, 42), "2025-12-11T12:39:49.042Z");
        assert_eq!(at(4_102_444_799, 0), "2099-12-31T23:59:59.000Z");
    }

    #[test]
    fn safe_prefix_holds_the_final_character() {
        assert_eq!(safe_prefix("abc", 0, 0, false), 2);
        assert_eq!(safe_prefix("abc", 2, 0, false), 2);
        assert_eq!(safe_prefix("a", 0, 0, false), 0);
        // Byte fallback: two pending bytes of a 3-byte character.
        assert_eq!(safe_prefix("Day\u{FFFD}\u{FFFD}", 0, 0, true), 3);
        // Byte-level BPE: a lone U+FFFD is an invalid byte, emitted as is.
        assert_eq!(safe_prefix("Day\u{FFFD}\u{FFFD}", 0, 0, false), 6);
        assert_eq!(safe_prefix("", 0, 0, false), 0);
    }

    #[test]
    fn safe_prefix_holds_stop_bytes() {
        // "END" is 3 bytes; hold 2 keeps the final character plus two more.
        assert_eq!(safe_prefix("helloEND", 0, 2, false), 6);
        assert_eq!(safe_prefix("hello", 0, 2, false), 3);
    }

    #[test]
    fn earliest_stop_finds_the_first_match() {
        let stop = vec!["END".to_string(), "STOP".to_string()];
        assert_eq!(earliest_stop("abcENDdefSTOP", 0, &stop), Some(3));
        assert_eq!(earliest_stop("abcEND", 3, &stop), Some(3));
        assert_eq!(earliest_stop("abc", 0, &stop), None);
    }

    #[test]
    fn sampling_defaults_apply_and_reject_typos() {
        let mut cfg = SamplerConfig::default();
        apply_sampling(
            &mut cfg,
            &json!({"temperature": 0.7, "top_k": 20, "seed": 3}),
        )
        .unwrap();
        assert_eq!((cfg.temperature, cfg.top_k, cfg.seed), (0.7, 20, Some(3)));
        assert!(apply_sampling(&mut cfg, &json!({"temprature": 1})).is_err());
    }

    #[test]
    fn reasoning_off_requests_get_their_own_defaults() {
        let Some(engine) = spy_engine(Spy::default()) else {
            return;
        };
        let engine = engine
            .with_sampling_defaults(&json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20}))
            .unwrap()
            .with_sampling_defaults_off(
                &json!({"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}),
            )
            .unwrap();
        let on = engine.defaults_for(None);
        assert_eq!(
            (on.temperature, on.top_p, on.top_k, on.presence_penalty),
            (1.0, 0.95, 20, 0.0)
        );
        let effort = engine.defaults_for(Some(Thinking::with_effort(ReasoningEffort::High)));
        assert_eq!(effort.temperature, 1.0);
        let off = engine.defaults_for(Some(Thinking::disabled()));
        assert_eq!(
            (off.temperature, off.top_p, off.top_k, off.presence_penalty),
            (0.7, 0.8, 20, 1.5)
        );
        let plain = spy_engine(Spy::default())
            .unwrap()
            .with_sampling_defaults(&json!({"temperature": 1.0}))
            .unwrap();
        assert_eq!(
            plain.defaults_for(Some(Thinking::disabled())).temperature,
            1.0
        );
    }

    /// Scripted graph: records which prefill entry point the engine took and
    /// answers every token with id 0.
    #[derive(Default)]
    struct Spy {
        log: Vec<&'static str>,
        sampled: Option<SampleParams>,
        supported: bool,
        cancel_prefill: bool,
        flag: Option<Arc<std::sync::atomic::AtomicBool>>,
        /// Length of the last prompt, for the scripted prefix report.
        prompt_len: usize,
    }

    impl DecodeGraph for Spy {
        fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, tachyon_core::Error> {
            self.log.push("prefill");
            Ok(vec![1.0, 0.0])
        }
        fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, tachyon_core::Error> {
            self.log.push("prefill_token");
            self.prompt_len = tokens.len();
            if self.cancel_prefill {
                return Err(tachyon_core::Error::Cancelled);
            }
            Ok(0)
        }
        fn decode(&mut self, _token: u32) -> Result<Vec<f32>, tachyon_core::Error> {
            Ok(vec![1.0, 0.0])
        }
        fn decode_token(&mut self, _token: u32) -> Result<u32, tachyon_core::Error> {
            self.log.push("decode_token");
            Ok(0)
        }
        fn set_cancel(&mut self, flag: Option<Arc<std::sync::atomic::AtomicBool>>) {
            self.flag = flag;
        }
        fn device_sampling_supported(&self) -> bool {
            self.supported
        }
        fn prefill_token_sampled(
            &mut self,
            _tokens: &[u32],
            params: &SampleParams,
        ) -> Result<u32, tachyon_core::Error> {
            self.log.push("prefill_token_sampled");
            self.sampled = Some(*params);
            Ok(0)
        }
    }
    impl Introspect for Spy {
        fn cached_tokens(&self) -> u32 {
            10
        }
        fn prefix_report(&self) -> Option<tachyon_engine::prefix_obs::PrefixReport> {
            use tachyon_engine::prefix_obs::{HitKind, MissReason, PrefixReport, Verdict};
            Some(PrefixReport {
                prompt_tokens: self.prompt_len,
                hit_tokens: 10,
                hit_kind: HitKind::Anchor,
                verdict: Verdict {
                    reason: MissReason::Evicted,
                    lost: 25,
                    candidates: 1,
                },
                store_snapshots: 2,
                store_tokens: 40,
            })
        }
    }

    fn spy_engine(spy: Spy) -> Option<Qwen4Spy> {
        let path = tachyon_model::default_checkpoint_dir().join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(path).ok()?;
        Some(GraphEngine::new(spy, tokenizer))
    }

    type Qwen4Spy = GraphEngine<Spy>;

    fn run(engine: &mut Qwen4Spy, sampling: Sampling, cancel: CancelToken) -> &'static str {
        let req = GenerateRequest {
            prompt: Some("hello".into()),
            max_tokens: 3,
            sampling,
            cancel,
            ..Default::default()
        };
        engine.generate(req, &mut |_| true).unwrap();
        engine.traces.back().expect("trace").path
    }

    fn sampled(t: f32) -> Sampling {
        Sampling {
            temperature: Some(t),
            top_p: Some(0.95),
            top_k: Some(20),
            seed: Some(5),
            ..Default::default()
        }
    }

    #[test]
    fn a_request_records_the_prefix_outcome_in_its_trace() {
        let Some(mut engine) = spy_engine(Spy::default()) else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        run(&mut engine, Sampling::default(), CancelToken::default());
        let t = engine.traces.back().expect("trace");
        assert_eq!(
            (t.hit_kind, t.miss, t.lost_tokens),
            ("anchor", "evicted", 25)
        );
        let json = engine.handle("traces", &json!({})).unwrap();
        assert_eq!(json["traces"][0]["prefix_miss"], "evicted");
        assert_eq!(json["traces"][0]["prefix_hit_kind"], "anchor");
        assert_eq!(json["traces"][0]["prefix_lost_tokens"], 25);
    }

    #[test]
    fn a_graph_without_a_prefix_store_reports_disabled() {
        let Some(mut engine) = spy_engine(Spy::default()) else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        // A stale report (another prompt length) is not trusted.
        engine.graph.prompt_len = 1;
        let (kind, miss, lost) = engine.prefix_fields(99, 1.0, 0.0, 0, "stop", "");
        assert_eq!((kind, miss, lost), ("none", "other", 0));
    }

    #[test]
    fn sampled_requests_take_the_device_path_when_supported() {
        let Some(mut e) = spy_engine(Spy {
            supported: true,
            ..Default::default()
        }) else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        assert_eq!(
            run(&mut e, sampled(0.6), CancelToken::new()),
            "sampled-fast"
        );
        let p = e.graph.sampled.expect("params");
        assert_eq!(
            (p.temperature, p.top_k, p.top_p, p.seed),
            (0.6, 20, 0.95, Some(5))
        );
        assert!(p.vocab > 0);
        assert_eq!(
            e.graph.log,
            vec!["prefill_token_sampled", "decode_token", "decode_token"]
        );

        // Greedy keeps its own entry point and label.
        e.graph.log.clear();
        assert_eq!(
            run(&mut e, Sampling::default(), CancelToken::new()),
            "greedy-fast"
        );
        assert_eq!(e.graph.log[0], "prefill_token");

        // Presence and frequency penalties ride the device sampler.
        e.graph.log.clear();
        let penalised = Sampling {
            presence_penalty: 1.5,
            frequency_penalty: 0.25,
            ..sampled(0.6)
        };
        assert_eq!(run(&mut e, penalised, CancelToken::new()), "sampled-fast");
        let p = e.graph.sampled.expect("params");
        assert_eq!(
            (p.presence_penalty, p.frequency_penalty, p.history),
            (1.5, 0.25, false)
        );

        // Repetition penalty and logit bias need the host sampler.
        let penalised = Sampling {
            repetition_penalty: Some(1.1),
            ..sampled(0.6)
        };
        assert_eq!(run(&mut e, penalised, CancelToken::new()), "logits");
        let biased = Sampling {
            logit_bias: vec![(1, 5.0)],
            ..sampled(0.6)
        };
        assert_eq!(run(&mut e, biased, CancelToken::new()), "logits");
    }

    #[test]
    fn sampled_requests_fall_back_without_device_support_or_when_disabled() {
        let Some(mut e) = spy_engine(Spy::default()) else {
            return;
        };
        assert_eq!(run(&mut e, sampled(0.6), CancelToken::new()), "logits");
        let Some(mut e) = spy_engine(Spy {
            supported: true,
            ..Default::default()
        }) else {
            return;
        };
        e.device_sampling = false;
        assert_eq!(run(&mut e, sampled(0.6), CancelToken::new()), "logits");
    }

    #[test]
    fn local_timestamp_is_iso_with_milliseconds_and_offset() {
        let t = local_timestamp();
        let b = t.as_bytes();
        assert!(b.len() >= 24, "{t}");
        assert_eq!(
            (b[4], b[7], b[10], b[13], b[16], b[19]),
            (b'-', b'-', b'T', b':', b':', b'.')
        );
        if cfg!(unix) {
            assert_eq!(b.len(), 29, "{t}");
            assert!(b[23] == b'+' || b[23] == b'-');
            assert_eq!(b[26], b':');
        } else {
            // Without localtime_r the time is UTC with a Z suffix.
            assert_eq!((b.len(), b[23]), (24, b'Z'), "{t}");
        }
    }

    #[test]
    fn cancelled_prefill_ends_the_request_without_output() {
        let Some(mut e) = spy_engine(Spy {
            cancel_prefill: true,
            ..Default::default()
        }) else {
            return;
        };
        let cancel = CancelToken::new();
        let mut emitted = 0;
        let req = GenerateRequest {
            prompt: Some("hello".into()),
            max_tokens: 3,
            cancel: cancel.clone(),
            ..Default::default()
        };
        e.generate(req, &mut |_| {
            emitted += 1;
            true
        })
        .unwrap();
        assert_eq!(emitted, 0);
        assert_eq!(e.counters.cancelled, 1);
        let t = e.traces.back().unwrap();
        assert_eq!((t.finish, t.output_tokens), ("cancelled", 0));
        // The graph saw the request's flag during prefill and lost it after.
        assert!(e.graph.flag.is_none());
        assert_eq!(e.graph.log, vec!["prefill_token"]);
    }

    #[test]
    fn f16_decodes() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
    }
}
