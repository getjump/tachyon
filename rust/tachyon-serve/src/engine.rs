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

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

use futures_util::StreamExt;

#[cfg(feature = "mlx")]
use tachyon_engine::decode::ModelGraph;
use tachyon_engine::prefix_obs::PrefixReport;
use tachyon_engine::sample::SampleParams;
use tachyon_engine::worker::{DecodeGraph, Feed, MemoryBudget, PrefixUse, SplitPrefill};
use tachyon_model::chat_template::{
    ChatTemplate, Message as TemplateMessage, ReasoningEffort as TemplateEffort,
    Role as TemplateRole, TemplateFamily, ToolCall as TemplateCall, ToolSpec as TemplateTool,
};
use tachyon_model::probe::{CaptureSpec, Edit, EditKind};
use tachyon_model::tokenizer::Tokenizer;

use crate::backend::{
    Backend, BackendError, BoxStream, CancelToken, ControlFuture, ControlRequest, Delta,
    FinishReason, GenerateRequest, Health, Message, Metrics, ReasoningEffort, Role, Thinking,
    TokenLogprob, TopLogprob, Usage,
};
use crate::constraint::{JsonConstraint, ResponseFormat};
use crate::introspect::Introspect;
use crate::loop_guard::{LoopAction, LoopGuard, LoopGuardConfig};
use crate::output::THINK_OPEN;
use crate::sampler::{Sampled, Sampler, SamplerConfig};

mod trajectory;
use trajectory::Search;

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

    /// Longest context this engine can hold (prompt plus generated tokens),
    /// or `None` when it does not know. Read once after the engine loads and
    /// served by [`Backend::context_len`].
    fn context_len(&self) -> Option<usize> {
        None
    }

    /// Take `request` into the requests decoding together in [`Self::step`]
    /// (or finish it at once), or hand it back. Engines without batching hand
    /// every request back as [`Admission::Alone`].
    fn admit(&mut self, request: EngineRequest, sink: Sink) -> Admission {
        Admission::Alone(request, sink)
    }

    /// [`Self::run`] for a request served alone. The engine may move it into
    /// its held requests mid-generation, taking `sink`; a sink left in place
    /// is the caller's to fail with the returned error.
    fn run_alone(
        &mut self,
        request: EngineRequest,
        sink: &mut Option<Sink>,
    ) -> Result<(), BackendError> {
        let s = sink.as_mut().expect("run_alone needs the request's sink");
        self.run(request, &mut |delta| s.emit(delta))
    }

    /// `pending`: the worker's count of generations not started yet, read by
    /// engines that serve a request alone only while nobody waits.
    fn watch_queue(&mut self, _pending: Arc<AtomicUsize>) {}

    /// `retries`: the backend's count of prefill retries after a GPU
    /// command-buffer timeout, read by `/metrics` while this engine runs.
    fn watch_gpu_timeouts(&mut self, _watch: Arc<GpuTimeoutWatch>) {}

    /// One decode step of every held request; finished ones leave.
    fn step(&mut self) {}

    /// Requests decoding together right now.
    fn held(&self) -> usize {
        0
    }

    /// Fail every held request with `err`: the engine panicked and is about
    /// to be dropped.
    fn abandon(&mut self, _err: &BackendError) {}

    /// Answer `request` between two decode steps while requests are held, or
    /// `None` when it must wait until they have finished (it changes what they
    /// would compute, or it would stall them).
    fn control_between_steps(
        &mut self,
        _request: &ControlRequest,
    ) -> Option<Result<Value, BackendError>> {
        None
    }
}

/// What [`Engine::admit`] did with a request.
pub enum Admission {
    /// Held for [`Engine::step`], or already finished (its stream got the end
    /// or an error).
    Taken,
    /// Not now: offer it again once fewer requests are held. Never returned
    /// while none are.
    Wait(EngineRequest, Sink),
    /// It decodes only alone: [`Engine::run`] it once none are held.
    Alone(EngineRequest, Sink),
}

/// The stream of one request: deltas go to its HTTP response until the client
/// is gone or the request is cancelled.
///
/// The channel itself is unbounded, so the engine thread never waits for a
/// client. A sink built by [`EngineBackend`] carries the receiver's count of
/// deltas emitted but not yet polled; at [`SINK_QUEUE_LIMIT`] the request is
/// cancelled with an error instead of buffering a stalled client's output.
pub struct Sink {
    out: StreamSender,
    cancel: CancelToken,
    /// Deltas in the channel, incremented here and decremented by the
    /// receiving stream. `None` when nothing counts (tests, sinks with no
    /// client stream), which leaves the queue unbounded.
    queued: Option<Arc<AtomicUsize>>,
}

/// Deltas one stream may hold for a client that stopped reading. A stalled
/// client with logprobs would otherwise buffer the whole generation.
const SINK_QUEUE_LIMIT: usize = 4096;

/// The engine's end of one request's stream.
pub type StreamSender = mpsc::UnboundedSender<Result<Delta, BackendError>>;

impl Sink {
    pub fn new(out: StreamSender, cancel: CancelToken) -> Self {
        Self {
            out,
            cancel,
            queued: None,
        }
    }

    /// A sink whose queued deltas are counted by the receiving stream.
    fn metered(out: StreamSender, cancel: CancelToken, queued: Arc<AtomicUsize>) -> Self {
        Self {
            out,
            cancel,
            queued: Some(queued),
        }
    }

    /// Send `delta`; `false` once the consumer is gone, cancelled, or too far
    /// behind.
    pub fn emit(&mut self, delta: Delta) -> bool {
        if self.cancel.is_cancelled() {
            return false;
        }
        if let Some(queued) = &self.queued {
            if queued.load(Ordering::SeqCst) >= SINK_QUEUE_LIMIT {
                // Counted before sending, so the receiver cannot outrun the
                // increment; on overflow the request ends with an error.
                self.cancel.cancel();
                let _ = self.out.send(Err(BackendError::Overloaded(format!(
                    "client is not reading: {SINK_QUEUE_LIMIT} deltas are already queued; request cancelled"
                ))));
                return false;
            }
            queued.fetch_add(1, Ordering::SeqCst);
        }
        if self.out.send(Ok(delta)).is_ok() {
            true
        } else {
            if let Some(queued) = &self.queued {
                queued.fetch_sub(1, Ordering::SeqCst);
            }
            false
        }
    }

    /// End the stream with `err`.
    pub fn fail(&mut self, err: BackendError) {
        let _ = self.out.send(Err(err));
    }
}

impl Drop for Sink {
    /// A panic on the engine thread drops the sinks of the requests it was
    /// decoding: their clients get an error instead of a stream that just
    /// ends.
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.out.send(Err(BackendError::Unavailable(
                "engine_dead: the engine panicked".to_string(),
            )));
        }
    }
}

// One message per request, moved through a channel once: boxing the request
// would add an allocation without saving anything.
#[allow(clippy::large_enum_variant)]
enum Command {
    Generate {
        request: EngineRequest,
        out: StreamSender,
        /// The receiver's count of deltas in `out` (see [`Sink`]); carried
        /// across a requeue so the same stream keeps its bound.
        queued: Option<Arc<AtomicUsize>>,
    },
    Control {
        request: ControlRequest,
        out: oneshot::Sender<Result<Value, BackendError>>,
    },
}

/// Generation requests allowed to wait behind the running one before new ones
/// are refused with `429` (`EngineBackend::with_queue_limit`).
pub const DEFAULT_QUEUE_LIMIT: usize = 64;

/// What a crash bundle says about the engine, shared with the inference
/// thread. The supervisor updates `detail` so `/ready` can explain a reload
/// or a give-up.
struct CrashInfo {
    backend: &'static str,
    model_id: String,
    dir: Mutex<PathBuf>,
    settings: Mutex<BTreeMap<String, String>>,
    policy: Mutex<crate::crash::RestartPolicy>,
    log: crate::crash::EngineLog,
    detail: Mutex<String>,
}

impl CrashInfo {
    fn new(backend: &'static str, models: &[String], queue_limit: usize) -> Self {
        let mut settings = crate::crash::env_settings();
        settings.insert("backend".to_string(), backend.to_string());
        settings.insert("queue_limit".to_string(), queue_limit.to_string());
        settings.insert(
            "model_id".to_string(),
            models.first().cloned().unwrap_or_default(),
        );
        Self {
            backend,
            model_id: models.first().cloned().unwrap_or_default(),
            dir: Mutex::new(crate::crash::dir()),
            settings: Mutex::new(settings),
            policy: Mutex::new(crate::crash::RestartPolicy::default()),
            log: crate::crash::EngineLog::default(),
            detail: Mutex::new(String::new()),
        }
    }

    fn set_detail(&self, text: impl Into<String>) {
        *self.detail.lock().unwrap() = text.into();
    }

    fn set_queue_limit(&self, limit: usize) {
        self.settings
            .lock()
            .unwrap()
            .insert("queue_limit".to_string(), limit.to_string());
    }

    /// Write the bundle for one crash and return where it landed. Runs on the
    /// inference thread, after the engine is gone.
    fn record(&self, message: &str) -> Option<PathBuf> {
        let policy = *self.policy.lock().unwrap();
        let settings = self.settings.lock().unwrap().clone();
        let crash = crate::crash::Crash {
            version: crate::crash::VERSION.to_string(),
            backend: self.backend.to_string(),
            model_id: self.model_id.clone(),
            settings,
            panic: crate::crash::clip(message, crate::crash::PANIC_BYTES),
            at: crate::crash::now_secs(),
            log: self.log.tail(),
        };
        let written = crash.write(self.dir.lock().unwrap().as_path());
        match &written {
            Ok(path) => crate::crash::note(
                &self.log,
                format_args!(
                    "{}: {} (restart limit {} in {} s)",
                    crate::crash::WRITTEN_LINE,
                    path.display(),
                    policy.max_failures,
                    policy.window.as_secs()
                ),
            ),
            Err(e) => crate::crash::note(
                &self.log,
                format_args!("tachyon-engine: crash bundle not written: {e}"),
            ),
        }
        written.ok()
    }
}

/// Text of a [`BackendError`] for a bundle and `/ready`.
fn error_text(err: &BackendError) -> String {
    match err {
        BackendError::Unavailable(m) | BackendError::Overloaded(m) | BackendError::Internal(m) => {
            m.clone()
        }
        BackendError::InvalidRequest { message, code } => format!("{message} ({code})"),
    }
}

/// Decide after a crash or a failed load whether to reload: `Some(delay)`
/// means retry after that delay, `None` means stay down. Prunes crashes older
/// than the policy window first. An engine that never served fails fast: a
/// bad checkpoint or a config error does not get better by retrying, and it
/// is not a crash, so it writes no bundle.
///
/// `/ready` is open without a key, so its `detail` carries counters and the
/// bundle's file name only; the panic text and the full path stay in the
/// server log and the bundle.
fn after_crash(
    info: &CrashInfo,
    failures: &mut VecDeque<Instant>,
    message: &str,
    served: bool,
) -> Option<Duration> {
    if !served {
        crate::crash::note(
            &info.log,
            format_args!("tachyon-engine: the model did not load: {message}"),
        );
        info.set_detail("the model did not load; see the server log");
        return None;
    }
    let now = Instant::now();
    let policy = *info.policy.lock().unwrap();
    failures.push_back(now);
    while failures
        .front()
        .is_some_and(|t| now.duration_since(*t) > policy.window)
    {
        failures.pop_front();
    }
    crate::crash::note(
        &info.log,
        format_args!(
            "tachyon-engine: crash {} of {} in {} s: {message}",
            failures.len(),
            policy.max_failures,
            policy.window.as_secs()
        ),
    );
    let bundle = info.record(message);
    let bundle = match bundle.as_ref().and_then(|p| p.file_name()) {
        Some(name) => format!("a crash bundle was written ({})", name.to_string_lossy()),
        None => "no crash bundle could be written".to_string(),
    };
    if failures.len() as u32 >= policy.max_failures {
        info.set_detail(format!(
            "engine gave up after {} crashes in {} s; {bundle}; see the server log",
            failures.len(),
            policy.window.as_secs()
        ));
        return None;
    }
    let delay = policy.delay(failures.len());
    info.set_detail(format!(
        "engine restarting after crash {} of {}; next retry in {} ms; {bundle}",
        failures.len(),
        policy.max_failures,
        delay.as_millis()
    ));
    Some(delay)
}
/// Backend-side counts of GPU command-buffer timeouts in prefill and the
/// retries they took, shared with the engine thread for `/metrics`.
#[derive(Default)]
pub struct GpuTimeoutWatch {
    pub timeouts: AtomicU64,
    pub retries: AtomicU64,
}

/// [`Backend`] that owns a dedicated inference thread.
///
/// Requests queue while the engine loads; `/ready` reports `model_unloaded`
/// until the loader returns. A load failure or a panic while serving drops
/// the engine (its caches are in an unknown state) and writes a crash bundle;
/// the thread reloads it with exponential backoff. A load that fails before
/// the engine ever served is not retried. `/ready` reports the retry in
/// `detail`, without the panic text. A C++ abort or a kill ends the process
/// before any of this runs. After the crash limit inside the policy window it stays
/// down: `/ready` reports `engine_dead` with the reason, and every queued or
/// later request receives an error. At most `queue_limit` generations wait;
/// past that `stream` returns [`BackendError::Overloaded`].
pub struct EngineBackend {
    models: Vec<String>,
    status: Arc<AtomicU8>,
    commands: mpsc::UnboundedSender<Command>,
    next_request: AtomicU64,
    /// Generations sent to the engine thread and not yet started.
    pending: Arc<AtomicUsize>,
    /// Context length the engine reported at load; 0 until it has.
    context: Arc<AtomicUsize>,
    /// GPU command-buffer timeouts in prefill and their retries.
    gpu_timeout_watch: Arc<GpuTimeoutWatch>,
    queue_limit: usize,
    crash: Arc<CrashInfo>,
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
        refuse(command, pending, err);
    }
}

/// Answer one command with `err`; a generation leaves the queue count.
fn refuse(command: Command, pending: &AtomicUsize, err: &BackendError) {
    match command {
        Command::Generate { out, .. } => {
            pending.fetch_sub(1, Ordering::SeqCst);
            let _ = out.send(Err(err.clone()));
        }
        Command::Control { out, .. } => {
            pending.fetch_sub(1, Ordering::SeqCst);
            let _ = out.send(Err(err.clone()));
        }
    }
}

/// Run `f` on the engine thread; a panic becomes the error the requests it
/// hit get and is recorded for the crash bundle. The supervisor decides
/// whether to reload the engine or stay down.
fn guarded<T>(
    log: &crate::crash::EngineLog,
    what: &str,
    f: impl FnOnce() -> T,
) -> Result<T, BackendError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        let message = panic_message(payload.as_ref());
        crate::crash::note(
            log,
            format_args!("tachyon-engine: {what} panicked: {message}"),
        );
        BackendError::Unavailable(format!("engine_dead: {what} panicked: {message}"))
    })
}

impl EngineBackend {
    /// Spawn the inference thread. `make_engine` runs on that thread, so it may
    /// build an MLX graph; it runs again after a crash, so it must be
    /// callable more than once.
    pub fn spawn<E, F>(make_engine: F, models: Vec<String>) -> Self
    where
        E: Engine,
        F: FnMut() -> Result<E, BackendError> + Send + 'static,
    {
        Self::spawn_named("engine", make_engine, models)
    }

    fn spawn_named<E, F>(backend: &'static str, mut make_engine: F, models: Vec<String>) -> Self
    where
        E: Engine,
        F: FnMut() -> Result<E, BackendError> + Send + 'static,
    {
        let (commands, mut rx) = mpsc::unbounded_channel::<Command>();
        let status = Arc::new(AtomicU8::new(STATUS_LOADING));
        let thread_status = Arc::clone(&status);
        let pending = Arc::new(AtomicUsize::new(0));
        let thread_pending = Arc::clone(&pending);
        let context = Arc::new(AtomicUsize::new(0));
        let thread_context = Arc::clone(&context);
        let gpu_timeout_watch = Arc::new(GpuTimeoutWatch::default());
        let thread_gpu_timeout_watch = Arc::clone(&gpu_timeout_watch);
        let crash = Arc::new(CrashInfo::new(backend, &models, DEFAULT_QUEUE_LIMIT));
        let thread_crash = Arc::clone(&crash);

        let spawned = std::thread::Builder::new()
            .name("tachyon-engine".to_string())
            .spawn(move || {
                let mut failures: VecDeque<Instant> = VecDeque::new();
                // Set by the first load that succeeds; a failure before that
                // is a setup error and ends the engine at once.
                let mut served = false;
                loop {
                    // The backend is gone while a backoff waits: stop.
                    if rx.is_closed() {
                        return;
                    }
                    let loaded =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(&mut make_engine))
                            .unwrap_or_else(|payload| {
                                Err(BackendError::Unavailable(format!(
                                    "engine_dead: model load panicked: {}",
                                    panic_message(payload.as_ref())
                                )))
                            });
                    let mut engine = match loaded {
                        Ok(mut engine) => {
                            engine.watch_queue(Arc::clone(&thread_pending));
                            engine.watch_gpu_timeouts(Arc::clone(&thread_gpu_timeout_watch));
                            thread_context
                                .store(engine.context_len().unwrap_or(0), Ordering::SeqCst);
                            if !failures.is_empty() {
                                crate::crash::note(
                                    &thread_crash.log,
                                    format_args!("{}", crate::crash::RELOADED_LINE),
                                );
                            }
                            served = true;
                            thread_crash.set_detail("");
                            thread_status.store(STATUS_READY, Ordering::SeqCst);
                            engine
                        }
                        Err(err) => {
                            if let Some(delay) =
                                after_crash(&thread_crash, &mut failures, &error_text(&err), served)
                            {
                                thread_status.store(STATUS_LOADING, Ordering::SeqCst);
                                std::thread::sleep(delay);
                                continue;
                            }
                            thread_status.store(STATUS_DEAD, Ordering::SeqCst);
                            refuse_all(&mut rx, &thread_pending, &err);
                            return;
                        }
                    };

                    // A panic leaves the graph and its caches in an unknown
                    // state, so the engine is dropped and rebuilt. Its held
                    // requests got errors from the panicking sinks; the rest
                    // of the queue is refused here.
                    match serve_commands(&mut engine, &mut rx, &thread_pending, &thread_crash.log) {
                        Ok(()) => {
                            drop(engine);
                            return;
                        }
                        Err((err, queue)) => {
                            drop(engine);
                            for command in queue {
                                refuse(command, &thread_pending, &err);
                            }
                            if let Some(delay) =
                                after_crash(&thread_crash, &mut failures, &error_text(&err), served)
                            {
                                thread_status.store(STATUS_LOADING, Ordering::SeqCst);
                                std::thread::sleep(delay);
                                continue;
                            }
                            thread_status.store(STATUS_DEAD, Ordering::SeqCst);
                            refuse_all(&mut rx, &thread_pending, &err);
                            return;
                        }
                    }
                }
            });

        if spawned.is_err() {
            status.store(STATUS_DEAD, Ordering::SeqCst);
            crash.set_detail("engine thread could not start");
        }

        Self {
            models,
            status,
            commands,
            next_request: AtomicU64::new(1),
            pending,
            context,
            gpu_timeout_watch,
            queue_limit: DEFAULT_QUEUE_LIMIT,
            crash,
        }
    }

    /// Generations allowed to wait behind the running one; more are refused
    /// with [`BackendError::Overloaded`] (`429`). At least 1.
    pub fn with_queue_limit(mut self, limit: usize) -> Self {
        self.queue_limit = limit.max(1);
        self.crash.set_queue_limit(self.queue_limit);
        self
    }

    /// Crashes allowed inside [`crate::crash::RestartPolicy::window`] before
    /// the engine stays down. With the defaults the third crash within five
    /// minutes is the last: two reloads, after 1 s and 2 s.
    pub fn with_restart_policy(self, policy: crate::crash::RestartPolicy) -> Self {
        *self.crash.policy.lock().unwrap() = policy;
        let mut settings = self.crash.settings.lock().unwrap();
        settings.insert(
            "restart_max_failures".to_string(),
            policy.max_failures.to_string(),
        );
        settings.insert(
            "restart_window_s".to_string(),
            policy.window.as_secs().to_string(),
        );
        settings.insert(
            "restart_backoff_ms".to_string(),
            policy.backoff.as_millis().to_string(),
        );
        settings.insert(
            "restart_max_backoff_ms".to_string(),
            policy.max_backoff.as_millis().to_string(),
        );
        drop(settings);
        self
    }

    /// Where crash bundles go (defaults to [`crate::crash::dir`]).
    pub fn with_crash_dir(self, dir: impl Into<PathBuf>) -> Self {
        *self.crash.dir.lock().unwrap() = dir.into();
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
        Self::spawn_named(
            "mlx",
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
        mut make_graph: F,
        tokenizer_path: impl Into<PathBuf>,
        models: Vec<String>,
    ) -> Self
    where
        G: DecodeGraph + Introspect + 'static,
        F: FnMut() -> Result<G, tachyon_core::Error> + Send + 'static,
    {
        let tokenizer_path = tokenizer_path.into();
        Self::spawn_named(
            "graph",
            move || GraphEngine::load_graph(&tokenizer_path, &mut make_graph),
            models,
        )
    }

    /// [`spawn_graph`](Self::spawn_graph) rendering chats in `template`'s
    /// shape, which the caller takes from the checkpoint's family
    /// (`tachyon_model::family::of(architecture).template`).
    pub fn spawn_graph_for<G, F>(
        template: TemplateFamily,
        make_graph: F,
        tokenizer_path: impl Into<PathBuf>,
        models: Vec<String>,
    ) -> Self
    where
        G: DecodeGraph + Introspect + 'static,
        F: FnMut() -> Result<G, tachyon_core::Error> + Send + 'static,
    {
        Self::spawn_graph_with_eos(
            template,
            Vec::new(),
            None,
            make_graph,
            tokenizer_path,
            models,
        )
    }

    /// [`spawn_graph_for`](Self::spawn_graph_for) stopping on `eos`, the
    /// checkpoint's own end-of-turn ids (the first one ends a constrained
    /// answer); empty keeps the tokenizer's ChatML defaults. `context` is the
    /// longest context the model can hold (see
    /// [`GraphEngine::with_context_limit`]).
    pub fn spawn_graph_with_eos<G, F>(
        template: TemplateFamily,
        eos: Vec<u32>,
        context: Option<usize>,
        mut make_graph: F,
        tokenizer_path: impl Into<PathBuf>,
        models: Vec<String>,
    ) -> Self
    where
        G: DecodeGraph + Introspect + 'static,
        F: FnMut() -> Result<G, tachyon_core::Error> + Send + 'static,
    {
        let tokenizer_path = tokenizer_path.into();
        Self::spawn_named(
            "graph",
            move || {
                GraphEngine::load_graph(&tokenizer_path, &mut make_graph).map(|engine| {
                    engine
                        .with_chat_family(template, eos.clone())
                        .with_context_limit(context)
                })
            },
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
        Self::spawn_named(
            "zaya",
            move || load_zaya(&model_dir, &tokenizer_path),
            vec![model_id.into()],
        )
    }

    /// Spawn a ZAYA engine over any backend's graph: `make_graph` returns the
    /// graph and the checkpoint's end-of-turn ids.
    #[cfg(feature = "torch")]
    pub fn spawn_zaya_graph<G, F>(
        make_graph: F,
        tokenizer_path: impl Into<PathBuf>,
        model_id: impl Into<String>,
    ) -> Self
    where
        G: DecodeGraph + Introspect + 'static,
        F: FnOnce() -> Result<(G, Vec<u32>), tachyon_core::Error> + Send + 'static,
    {
        let tokenizer_path = tokenizer_path.into();
        Self::spawn(
            move || {
                let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(map_core)?;
                let (graph, eos) = make_graph().map_err(map_core)?;
                zaya_engine(graph, tokenizer, eos)
            },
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

    fn health_detail(&self) -> Option<String> {
        let detail = self.crash.detail.lock().unwrap();
        (!detail.is_empty()).then(|| detail.clone())
    }

    fn context_len(&self) -> Option<usize> {
        let len = self.context.load(Ordering::SeqCst);
        (len > 0).then_some(len)
    }

    fn metrics(&self) -> Metrics {
        Metrics {
            queue_depth: self.pending.load(Ordering::SeqCst) as u64,
            gpu_timeouts: self.gpu_timeout_watch.timeouts.load(Ordering::SeqCst),
            gpu_timeout_retries: self.gpu_timeout_watch.retries.load(Ordering::SeqCst),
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
        let (out, rx) = mpsc::unbounded_channel();
        let queued = Arc::new(AtomicUsize::new(0));
        if self
            .commands
            .send(Command::Generate {
                request: req,
                out,
                queued: Some(Arc::clone(&queued)),
            })
            .is_err()
        {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(BackendError::Unavailable(
                "engine worker stopped".to_string(),
            ));
        }
        // The receiver's count of deltas not yet polled bounds the queue (see
        // `Sink`); a terminal error is not counted, so saturate.
        let stream = UnboundedReceiverStream::new(rx).inspect(move |_| {
            let mut n = queued.load(Ordering::SeqCst);
            while n > 0 {
                match queued.compare_exchange_weak(n, n - 1, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(_) => break,
                    Err(seen) => n = seen,
                }
            }
        });
        Ok(Box::pin(stream))
    }

    /// Control operations queue behind running generations on the engine
    /// thread, so they never race a forward pass. They count against the
    /// queue limit like generations and are dropped once their caller is gone.
    fn control(&self, request: ControlRequest) -> ControlFuture {
        let (out, rx) = oneshot::channel();
        let queued = self.pending.fetch_add(1, Ordering::SeqCst);
        if queued >= self.queue_limit {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            let limit = self.queue_limit;
            return Box::pin(async move {
                Err(BackendError::Overloaded(format!(
                    "{queued} requests are already waiting (queue limit {limit}); retry later"
                )))
            });
        }
        if self
            .commands
            .send(Command::Control { request, out })
            .is_err()
        {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Box::pin(async move {
                Err(BackendError::Unavailable(
                    "engine worker stopped".to_string(),
                ))
            });
        }
        Box::pin(async move {
            rx.await
                .map_err(|_| BackendError::Unavailable("engine worker stopped".to_string()))?
        })
    }
}

/// The engine thread's loop: commands in arrival order. A generation is
/// offered to [`Engine::admit`]; one it hands back waits at the head of the
/// queue (nothing overtakes it) until it fits or, for one that runs only
/// alone, until no request is held. A generation whose client left while it
/// waited is dropped. A control runs when nothing is held, or between steps
/// when the engine answers it there. While requests are held, every pass ends
/// with one [`Engine::step`]. `pending` counts generations not started yet.
///
/// A panic in the engine fails the requests it was serving and returns the
/// error with the commands still queued; the supervisor decides whether to
/// reload the engine or stay down.
fn serve_commands<E: Engine>(
    engine: &mut E,
    rx: &mut mpsc::UnboundedReceiver<Command>,
    pending: &AtomicUsize,
    log: &crate::crash::EngineLog,
) -> Result<(), (BackendError, VecDeque<Command>)> {
    use tokio::sync::mpsc::error::TryRecvError;
    let mut queue: VecDeque<Command> = VecDeque::new();
    let mut open = true;
    loop {
        if open && queue.is_empty() && engine.held() == 0 {
            match rx.blocking_recv() {
                Some(command) => queue.push_back(command),
                None => open = false,
            }
        }
        while open {
            match rx.try_recv() {
                Ok(command) => queue.push_back(command),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => open = false,
            }
        }
        if !open && queue.is_empty() && engine.held() == 0 {
            return Ok(());
        }
        while let Some(command) = queue.pop_front() {
            match command {
                Command::Control { request, out } => {
                    if out.is_closed() {
                        // The caller timed out or dropped the future: do not
                        // block the queue on an answer nobody waits for.
                        pending.fetch_sub(1, Ordering::SeqCst);
                        continue;
                    }
                    let held = engine.held() > 0;
                    let answer = guarded(log, "control operation", || {
                        if held {
                            engine.control_between_steps(&request)
                        } else {
                            Some(engine.control(request.clone()))
                        }
                    });
                    match answer {
                        Ok(Some(result)) => {
                            let _ = out.send(result);
                            pending.fetch_sub(1, Ordering::SeqCst);
                        }
                        Ok(None) => {
                            queue.push_front(Command::Control { request, out });
                            break;
                        }
                        Err(err) => {
                            let _ = out.send(Err(err.clone()));
                            pending.fetch_sub(1, Ordering::SeqCst);
                            engine.abandon(&err);
                            return Err((err, queue));
                        }
                    }
                }
                Command::Generate {
                    request,
                    out,
                    queued,
                } => {
                    if request.cancel.is_cancelled() || out.is_closed() {
                        pending.fetch_sub(1, Ordering::SeqCst);
                        continue;
                    }
                    let sink = match queued {
                        Some(queued) => Sink::metered(out, request.cancel.clone(), queued),
                        None => Sink::new(out, request.cancel.clone()),
                    };
                    // A panic in admit drops the request's sink while
                    // unwinding, which tells its client.
                    let admitted = match guarded(log, "generation", || engine.admit(request, sink))
                    {
                        Ok(admitted) => admitted,
                        Err(err) => {
                            pending.fetch_sub(1, Ordering::SeqCst);
                            engine.abandon(&err);
                            return Err((err, queue));
                        }
                    };
                    let alone = match admitted {
                        Admission::Taken => {
                            pending.fetch_sub(1, Ordering::SeqCst);
                            continue;
                        }
                        Admission::Wait(request, sink) | Admission::Alone(request, sink)
                            if engine.held() > 0 =>
                        {
                            let queued = sink.queued.clone();
                            queue.push_front(Command::Generate {
                                request,
                                out: sink.out.clone(),
                                queued,
                            });
                            break;
                        }
                        Admission::Wait(request, sink) | Admission::Alone(request, sink) => {
                            (request, sink)
                        }
                    };
                    pending.fetch_sub(1, Ordering::SeqCst);
                    let (request, sink) = alone;
                    let mut slot = Some(sink);
                    let ran = guarded(log, "generation", || engine.run_alone(request, &mut slot));
                    // A request the engine took into its held ones is failed
                    // by `abandon`, not here.
                    match ran {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => {
                            if let Some(mut sink) = slot {
                                sink.fail(err);
                            }
                        }
                        Err(err) => {
                            if let Some(mut sink) = slot {
                                sink.fail(err.clone());
                            }
                            return Err((err, queue));
                        }
                    }
                }
            }
        }
        if engine.held() > 0
            && let Err(err) = guarded(log, "batched step", || engine.step())
        {
            engine.abandon(&err);
            return Err((err, queue));
        }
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
    gpu_timeout_retries: u64,
    gpu_timeouts: u64,
    preemptions: u64,
}

/// A request's rendered prompt and its tokens.
struct Prepared {
    rendered: String,
    prompt: Vec<u32>,
}

/// One request between its prefill and its last token: what
/// [`GraphEngine::accept`] and [`GraphEngine::finish`] carry across steps.
struct Live {
    req: GenerateRequest,
    started: Instant,
    input_tokens: u32,
    constraint: Option<JsonConstraint>,
    thinking_on: bool,
    budget: Option<u32>,
    top_logprobs: Option<usize>,
    search: Option<Search>,
    greedy_fast: bool,
    sampled_fast: bool,
    request_penalties: (f32, f32),
    sampling_desc: String,
    sampler: Sampler,
    in_reasoning: bool,
    guard: Option<LoopGuard>,
    loop_closed_at: Option<u32>,
    loop_escalated_at: Option<u32>,
    stop_hold: usize,
    /// The sampled token whose logprobs are still to be emitted.
    pending: Option<Sampled>,
    logits: Vec<f32>,
    /// The token to accept next.
    next: u32,
    ttft: std::time::Duration,
    cached: u32,
    /// The graph's prefix report right after this request's prefill.
    report: Option<PrefixReport>,
    generated: Vec<u32>,
    text: String,
    detok: IncrementalDecode,
    emitted: usize,
    first_chunk: bool,
    output_tokens: u32,
    reasoning_tokens: u32,
    finish_reason: FinishReason,
    cancelled: bool,
    graph_time: std::time::Duration,
    emit_time: std::time::Duration,
    /// Tokens accepted so far.
    step: usize,
    /// The graph's id for this request while it decodes in a batch.
    parked: Option<u64>,
    /// The most requests that decoded in one step with this one.
    peak_batch: usize,
    /// Prompt tokens, kept to rebuild graph state after preemption.
    prompt: Vec<u32>,
    /// Split points of that prompt, so a replay prefills the same chunks.
    splits: Vec<usize>,
    /// Device sampler parameters of a fast sampled request, for replay.
    device_params: Option<SampleParams>,
    /// Penalties currently in force for the device sampler (loop guard
    /// escalations included), restored on replay.
    penalties: (f32, f32),
    /// Device-sampler draws made so far, in order, including a drawn token
    /// replaced by a forced think close.
    drawn: Vec<u32>,
    /// The previous step forced the think close on `next`.
    force_close: bool,
    /// Nice mode's mark of a request in progress, from prefill to the end.
    _nice: Option<tachyon_engine::nice::Request>,
}

impl Live {
    /// The graph picks the tokens (greedy or drawn on the device): no
    /// logits come back to the host.
    fn fast(&self) -> bool {
        self.greedy_fast || self.sampled_fast
    }
}

/// Memory one request reserves at its maximum length, including the KV
/// capacity the graph allocates and every state copy it holds.
fn memory_need(report: &MemoryBudget, prompt_len: usize, max_tokens: usize) -> usize {
    report.request_bytes(prompt_len, max_tokens)
}

/// A request that cannot fit even alone under the memory limit: fail closed
/// with the number it needs and the number available.
fn memory_limit_error(
    need: usize,
    available: usize,
    prompt_len: usize,
    max_tokens: usize,
) -> BackendError {
    BackendError::InvalidRequest {
        code: "memory_limit_exceeded".to_string(),
        message: format!(
            "request needs {need} bytes of KV for {} tokens (prompt {prompt_len} + max_tokens \
             {max_tokens}), but only {available} bytes are available under the memory limit \
             (weights, expert cache and prefix snapshots counted); lower max_tokens or raise \
             TACHYON_MEM_BUDGET",
            prompt_len.saturating_add(max_tokens)
        ),
    }
}

/// What a request does after [`GraphEngine::accept`] took its next token.
enum Next {
    /// Decode `token`; the graph's step gives the one after it.
    Feed {
        token: u32,
        /// Replace the model's next token with the think close.
        force_close: bool,
        /// Another token will be asked for after the next one.
        more: bool,
    },
    /// The request is over (end of turn, stop, length or cancellation).
    Stop,
}

/// Exact batching (`TACHYON_BATCH=1`): requests decode together, each getting
/// the tokens it would get alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchConfig {
    /// Most requests decoding at once (`TACHYON_BATCH_MAX`, 1..=16).
    pub max: usize,
    /// Most prompt plus generated tokens held by the requests of one batch
    /// (`TACHYON_BATCH_TOKENS`); a request alone is admitted whatever its size.
    pub tokens: usize,
}

/// `TACHYON_BATCH`: exact batching on (`1`) or off (anything else, default).
pub const BATCH_ENV: &str = "TACHYON_BATCH";
/// `TACHYON_BATCH_MAX`: most requests in one batch (default 4, at most 16).
pub const BATCH_MAX_ENV: &str = "TACHYON_BATCH_MAX";
/// `TACHYON_BATCH_TOKENS`: most tokens held by one batch (default 65536).
pub const BATCH_TOKENS_ENV: &str = "TACHYON_BATCH_TOKENS";

impl BatchConfig {
    pub const DEFAULT: Self = Self {
        max: 4,
        tokens: 65_536,
    };

    /// The configuration from the environment; `None` when batching is off.
    pub fn from_env() -> Option<Self> {
        if std::env::var(BATCH_ENV).map_or(true, |v| v.trim() != "1") {
            return None;
        }
        let num = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(default)
        };
        Some(Self {
            max: num(BATCH_MAX_ENV, Self::DEFAULT.max).clamp(1, 16),
            tokens: num(BATCH_TOKENS_ENV, Self::DEFAULT.tokens).max(1),
        })
    }
}

/// A request decoding in a batch, with the stream its deltas go to.
struct Held {
    live: Live,
    sink: Sink,
    /// Memory charged for this request at its maximum length.
    reserved: usize,
}

/// A preempted request whose replay is in progress.
struct Resuming {
    held: Held,
    timeouts: tachyon_engine::worker::PrefillTimeoutCounts,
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
    /// Exact batching; `None` serves one request at a time.
    batch: Option<BatchConfig>,
    /// The requests decoding together, in admission order.
    held: Vec<Held>,
    /// Requests preempted to stay under the memory limit, oldest first.
    preempted: VecDeque<Held>,
    /// The oldest preempted request being replayed in chunks between steps.
    resuming: Option<Resuming>,
    /// Sum of `reserved` over the held and resuming requests.
    held_reserved: usize,
    /// A prefill is in progress (admission or resume), so a nested step must
    /// not start a resume prefill over the live cache.
    prefill_active: bool,
    /// The in-progress prefill belongs to `admit` and can be suspended for
    /// memory pressure (newest request) instead of preempting older held ones.
    suspendable_prefill: bool,
    /// Set by a step under memory pressure while a suspendable prefill runs.
    suspend_prefill: bool,
    /// A suspended admission: its request and prepared prompt return to the
    /// queue and keep their reservation released.
    suspended_prepare: Option<(GenerateRequest, Prepared)>,
    /// The prompt of the request at the head of the queue that waits for
    /// room in the batch, by request id: rendered once, not every step.
    waiting: Option<(String, Prepared)>,
    /// The worker's count of generations not started yet ([`Engine::watch_queue`]).
    queued: Option<Arc<AtomicUsize>>,
    /// The backend's GPU command-buffer timeout counts for `/metrics`
    /// ([`Engine::watch_gpu_timeouts`]).
    timeout_watch: Option<Arc<GpuTimeoutWatch>>,
    /// Longest context the model can hold (prompt plus generated tokens), from
    /// the checkpoint's config; `None` when it was not read.
    context: Option<usize>,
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
        // The checkpoint's own limit, for rejecting over-long prompts before
        // the prefill allocates a cache that cannot hold them.
        let context = tachyon_core::config::ModelConfig::from_dir(model_dir.as_ref())
            .ok()
            .map(|c| c.max_position_embeddings)
            .filter(|n| *n > 0);
        let mut graph = ModelGraph::load_with_ablation(model_dir, ablation).map_err(map_core)?;
        crate::introspect::remember_fused_default(&graph);
        // A loaded sidecar is on unless the caller asked for a clean default.
        let default =
            ablation_default.unwrap_or(graph.ablation_enabled()) && graph.ablation_available();
        graph.set_ablation_enabled(default).map_err(map_core)?;
        Self::new(graph, tokenizer)
            .with_ablation_default(default)
            .with_context_limit(context)
            .with_env_sampling_defaults()
    }
}

impl<G: DecodeGraph + Introspect + 'static> GraphEngine<G> {
    /// Load the tokenizer, then build the graph: any backend's loader. Call
    /// it on the inference-owner thread (see [`EngineBackend::spawn_graph`]).
    pub fn load_graph(
        tokenizer_path: impl AsRef<Path>,
        mut make_graph: impl FnMut() -> Result<G, tachyon_core::Error>,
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
/// A ZAYA engine on the MLX graph: see [`zaya_engine`].
pub fn load_zaya(
    model_dir: &Path,
    tokenizer_path: &Path,
) -> Result<GraphEngine<tachyon_engine::zaya::ZayaGraph>, BackendError> {
    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(map_core)?;
    let opts = tachyon_engine::zaya::load_options().map_err(map_core)?;
    let graph = tachyon_engine::zaya::ZayaGraph::load(model_dir, &opts).map_err(map_core)?;
    let eos = graph.eos_token_ids().to_vec();
    let context = tachyon_model::zaya::ZayaConfig::from_dir(model_dir)
        .ok()
        .map(|c| c.max_position_embeddings)
        .filter(|n| *n > 0);
    zaya_engine(graph, tokenizer, eos).map(|engine| engine.with_context_limit(context))
}

#[cfg(any(feature = "mlx", feature = "torch"))]
/// A ZAYA engine: ZAYA chat shape, the checkpoint's end-of-turn ids, and the
/// model card's sampling (temperature 0.6, top-p 0.95) unless
/// `TACHYON_SAMPLING_DEFAULTS` says otherwise.
fn zaya_engine<G: DecodeGraph + Introspect + 'static>(
    graph: G,
    tokenizer: Tokenizer,
    eos: Vec<u32>,
) -> Result<GraphEngine<G>, BackendError> {
    // The chat shape comes from the family registry, not a second constant.
    let template =
        tachyon_model::family::of(tachyon_core::architecture::Architecture::Zaya).template;
    let mut engine = GraphEngine::new(graph, tokenizer).with_chat_family(template, eos);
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
            batch: BatchConfig::from_env(),
            held: Vec::new(),
            preempted: VecDeque::new(),
            resuming: None,
            held_reserved: 0,
            prefill_active: false,
            suspendable_prefill: false,
            suspend_prefill: false,
            suspended_prepare: None,
            waiting: None,
            queued: None,
            timeout_watch: None,
            context: None,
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

    /// Exact batching on with `cfg`, off with `None` (the default comes from
    /// [`BatchConfig::from_env`]).
    pub fn with_batching(mut self, cfg: Option<BatchConfig>) -> Self {
        self.batch = cfg;
        self
    }

    /// Longest context the model can hold, from the checkpoint config;
    /// [`Engine::context_len`] reports it and `prepare` rejects prompts that
    /// cannot fit with their output.
    pub fn with_context_limit(mut self, len: Option<usize>) -> Self {
        self.context = len;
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
                let mut messages: Vec<TemplateMessage> = req
                    .messages
                    .iter()
                    .map(template_message)
                    .collect::<Result<_, _>>()?;
                name_tool_results(&req.messages, &mut messages);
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
        &mut self,
        logits: &mut [f32],
        sampler: &mut Sampler,
        constraint: Option<&mut JsonConstraint>,
        top_logprobs: Option<usize>,
        search: Option<&mut Search>,
        step: usize,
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
                let branch = search.filter(|s| s.uncertain(step, logits, vocab.len()));
                let top = if branch.is_some() {
                    Some(crate::chat::MAX_TOP_LOGPROBS as usize)
                } else {
                    top_logprobs
                };
                let mut sampled = sampler
                    .sample(logits, &mut allow, top)
                    .ok_or_else(|| BackendError::Internal("logits are all NaN".into()))?;
                if let Some(search) = branch {
                    search.rerank(&mut self.graph, step, vocab.len(), eos, &mut sampled)?;
                    sampled.top.truncate(top_logprobs.unwrap_or(0));
                }
                sampled
            }
        };
        sampler.observe(sampled.token);
        Ok(sampled)
    }

    /// One request start to end, alone: [`Self::begin`], then one graph step
    /// per [`Self::accept`]ed token, then [`Self::finish`].
    fn generate(
        &mut self,
        req: GenerateRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        self.generate_alone(req, emit, false).map(|_| ())
    }

    /// Generations queued behind the one running ([`Engine::watch_queue`]).
    fn queued(&self) -> usize {
        self.queued.as_ref().map_or(0, |p| p.load(Ordering::SeqCst))
    }

    /// [`Self::generate`]. With `may_yield`, a drafting request that could
    /// batch parks as soon as another generation waits, after the step in
    /// hand, and comes back to be held: drafting serves one request, a batch
    /// serves them all.
    fn generate_alone(
        &mut self,
        req: GenerateRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
        may_yield: bool,
    ) -> Result<Option<Live>, BackendError> {
        let result = self.generate_alone_inner(req, emit, may_yield);
        // Every exit, including an error after prefill or a failed pick in
        // `begin`, leaves the live cache idle; only this request owned it.
        self.graph.release_live();
        result
    }

    fn generate_alone_inner(
        &mut self,
        req: GenerateRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
        may_yield: bool,
    ) -> Result<Option<Live>, BackendError> {
        let may_yield =
            may_yield && self.batch.is_some() && self.graph.drafts() && self.batchable(&req);
        let Some(mut live) = self.begin(req, emit, None)? else {
            return Ok(None);
        };
        while let Next::Feed {
            token,
            force_close,
            more,
        } = self.accept(&mut live, emit)?
        {
            let graph_t0 = Instant::now();
            live.next = if live.fast() {
                let n = if more && !force_close {
                    self.graph.decode_token(token)
                } else {
                    self.graph.decode_token_last(token)
                }
                .map_err(map_core)?;
                if live.sampled_fast {
                    live.drawn.push(n);
                }
                self.close_or(force_close, n)
            } else {
                live.logits = self.graph.decode(token).map_err(map_core)?;
                if let (true, Some(close)) = (force_close, self.think_close) {
                    live.sampler.observe(close);
                    close
                } else {
                    let in_reasoning = live.in_reasoning;
                    let active = live.constraint.as_mut().filter(|_| !in_reasoning);
                    let s = self.pick(
                        &mut live.logits,
                        &mut live.sampler,
                        active,
                        live.top_logprobs,
                        live.search.as_mut(),
                        live.step,
                    )?;
                    let t = s.token;
                    live.pending = Some(s);
                    t
                }
            };
            live.force_close = force_close;
            let step_t = graph_t0.elapsed();
            live.graph_time += step_t;
            self.nice_step(step_t);
            if may_yield && self.queued() > 0 {
                live.parked = Some(self.graph.park().map_err(map_core)?);
                return Ok(Some(live));
            }
        }
        self.finish(live, emit)?;
        Ok(None)
    }

    /// Nice mode after one decode step of `elapsed`: shed memory when due,
    /// then pace or hold.
    fn nice_step(&mut self, elapsed: std::time::Duration) {
        if let Some(deep) = tachyon_engine::nice::shed_due() {
            self.graph.shed_memory(deep);
        }
        tachyon_engine::nice::decode_step(elapsed);
    }

    /// The model's next token `n`, or the think close when the step forced it.
    fn close_or(&self, force_close: bool, n: u32) -> u32 {
        match (force_close, self.think_close) {
            (true, Some(close)) => close,
            _ => n,
        }
    }

    /// The rendered prompt and its tokens.
    fn prepare(&self, req: &GenerateRequest) -> Result<Prepared, BackendError> {
        let rendered = self.render(req)?;
        if let Ok(path) = std::env::var("TACHYON_DUMP_PROMPT") {
            let _ = std::fs::write(path, &rendered);
        }
        let prompt = self.tokenizer.encode(&rendered);
        if let Some(limit) = self.context
            && prompt.len() + req.max_tokens > limit
        {
            return Err(BackendError::InvalidRequest {
                message: format!(
                    "the prompt is {} tokens and max_tokens is {}, but the model context holds at most {limit} tokens",
                    prompt.len(),
                    req.max_tokens
                ),
                code: "context_length_exceeded".to_string(),
            });
        }
        Ok(Prepared { rendered, prompt })
    }

    /// Everything up to the first token: the sampling setup and the prefill.
    /// `None` when the request is already over (no tokens asked for, or
    /// cancelled during the prefill; its trace is recorded).
    fn begin(
        &mut self,
        req: GenerateRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
        prepared: Option<Prepared>,
    ) -> Result<Option<Live>, BackendError> {
        let started = Instant::now();
        if self.graph.ablation_available() {
            let on = req.model.ends_with(ABLITERATED_SUFFIX) || self.ablation_default;
            self.graph
                .set_ablation(on)
                .map_err(|e| BackendError::Internal(format!("ablation: {e}")))?;
        }
        let Prepared { rendered, prompt } = match prepared {
            Some(p) => p,
            None => self.prepare(&req)?,
        };
        let input_tokens = prompt.len() as u32;
        if req.max_tokens == 0 {
            emit(Delta::Done {
                finish_reason: FinishReason::Stop,
                usage: Usage::new(input_tokens, 0),
            });
            return Ok(None);
        }
        if prompt.is_empty() {
            return Err(BackendError::Internal("empty prompt".to_string()));
        }
        self.memory_report_for(prompt.len(), req.max_tokens)?;

        let mut search = Search::new(&req, &self.graph)?;
        let cfg = if search.is_some() {
            SamplerConfig::default()
        } else {
            SamplerConfig::resolve(&req.sampling, self.defaults_for(req.thinking))
        };
        let mut constraint = match &req.response_format {
            Some(value) => ResponseFormat::from_wire(value)
                .and_then(|f| f.constraint())
                .map_err(|e| BackendError::Internal(format!("response_format: {e}")))?,
            None => None,
        };
        // Without a request setting, the family's template decides: Qwen4
        // opens the reasoning block, Qwen3.5 closes it.
        let thinking_on = req.prompt.is_none()
            && self.family.uses_think_tags()
            && req.prefill.is_empty()
            && req
                .thinking
                .map_or(self.family.thinks_by_default(), |t| t.enabled);
        let budget = req.thinking.and_then(|t| t.budget_tokens);
        let top_logprobs = req.logprobs.map(|k| k as usize);
        let plain = search.is_none()
            && top_logprobs.is_none()
            && constraint.is_none()
            && !self.graph.interventions_active();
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
        let in_reasoning = thinking_on;
        let guard = (thinking_on && self.loop_guard.enabled && self.think_close.is_some())
            .then(|| LoopGuard::new(self.loop_guard));

        let stop_hold = req
            .stop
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
        let nice = tachyon_engine::nice::request_start();
        if let Some(deep) = tachyon_engine::nice::shed_due() {
            self.graph.shed_memory(deep);
        }
        // A GPU command-buffer timeout fails only this prefill attempt:
        // the helper halves the graph's chunk, drops its half-prefilled
        // state and runs the same prefill again (#58). Splits and prefix
        // use are re-set per attempt, because the graph consumes them.
        let prefix_use = req.prefix_use;
        let mut timeout_counts = tachyon_engine::worker::PrefillTimeoutCounts::default();
        // While other requests are decoding, a fast prefill advances one
        // chunk per scheduling step and decodes them between chunks, so a
        // long prompt does not stall them (#46). The step's token budget is
        // the prefill chunk: a chunk is never split, so its bits stay those
        // of a solo run.
        let interleave = fast && !self.held.is_empty() && self.graph.split_prefill_supported();
        self.prefill_active = true;
        let mut suspended = false;
        let prefilled = if interleave {
            let mut result = Err(tachyon_core::Error::CommandBufferTimeout(
                "prefill still timing out at the smallest chunk".into(),
            ));
            for _ in 0..32 {
                let budget = self.graph.prefill_chunk().max(1);
                self.graph.set_prefill_splits(prompt.len(), splits.clone());
                self.graph.set_prefix_use(prefix_use);
                let started = if sampled_fast {
                    self.graph
                        .start_split_prefill(&prompt, Some(&device_params))
                } else {
                    self.graph.start_split_prefill(&prompt, None)
                };
                let outcome = match started {
                    Ok(true) => 'chunks: loop {
                        match self.graph.step_split_prefill(budget) {
                            Ok(SplitPrefill::Pending) => {
                                if !self.held.is_empty() {
                                    self.step();
                                    if self.suspend_prefill {
                                        self.suspend_prefill = false;
                                        suspended = true;
                                        break 'chunks Ok(0);
                                    }
                                }
                            }
                            Ok(SplitPrefill::Done(token)) => break 'chunks Ok(token),
                            Err(e) => break 'chunks Err(e),
                        }
                    },
                    Ok(false) if sampled_fast => {
                        self.graph.prefill_token_sampled(&prompt, &device_params)
                    }
                    Ok(false) => self.graph.prefill_token(&prompt),
                    Err(e) => Err(e),
                };
                if suspended {
                    break;
                }
                match outcome {
                    Err(e) if e.is_command_buffer_timeout() => {
                        if tachyon_engine::worker::retry_prefill_after_timeout(
                            &mut self.graph,
                            &mut timeout_counts,
                        ) {
                            continue;
                        }
                        result = Err(e);
                        break;
                    }
                    other => {
                        result = other;
                        break;
                    }
                }
            }
            if suspended {
                self.graph.drop_in_progress();
            }
            self.graph.restore_prefill_chunk();
            result
        } else {
            tachyon_engine::worker::prefill_with_timeout_retry(
                &mut self.graph,
                &mut timeout_counts,
                |graph| {
                    graph.set_prefill_splits(prompt.len(), splits.clone());
                    graph.set_prefix_use(prefix_use);
                    if sampled_fast {
                        graph.prefill_token_sampled(&prompt, &device_params)
                    } else if fast {
                        graph.prefill_token(&prompt)
                    } else {
                        graph.prefill(&prompt).map(|l| {
                            logits = l;
                            0
                        })
                    }
                },
            )
        };
        self.prefill_active = false;
        self.counters.gpu_timeouts += timeout_counts.timeouts;
        self.counters.gpu_timeout_retries += timeout_counts.retries;
        if let Some(watch) = &self.timeout_watch {
            watch
                .timeouts
                .fetch_add(timeout_counts.timeouts, Ordering::SeqCst);
            watch
                .retries
                .fetch_add(timeout_counts.retries, Ordering::SeqCst);
        }
        self.graph.set_cancel(None);
        if suspended {
            self.suspended_prepare = Some((req, Prepared { rendered, prompt }));
            return Ok(None);
        }
        let next = match prefilled {
            Ok(t) if fast => t,
            Ok(_) => {
                let active = constraint.as_mut().filter(|_| !in_reasoning);
                let s = self.pick(
                    &mut logits,
                    &mut sampler,
                    active,
                    top_logprobs,
                    search.as_mut(),
                    0,
                )?;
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
                let report = self.graph.prefix_report();
                let (hit_kind, miss, lost_tokens) = prefix_fields(
                    report.as_ref(),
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
                return Ok(None);
            }
            Err(e) => return Err(map_core(e)),
        };
        let ttft = started.elapsed();
        let cached = self.graph.cached_tokens();
        let report = self.graph.prefix_report();
        // `max_tokens` comes from the client: reserve a bounded amount up front.
        let max_tokens = req.max_tokens.min(4096);
        Ok(Some(Live {
            req,
            started,
            input_tokens,
            constraint,
            thinking_on,
            budget,
            top_logprobs,
            search,
            greedy_fast,
            sampled_fast,
            request_penalties,
            sampling_desc,
            sampler,
            in_reasoning,
            guard,
            loop_closed_at: None,
            loop_escalated_at: None,
            stop_hold,
            pending,
            logits,
            next,
            ttft,
            cached,
            report,
            generated: Vec::with_capacity(max_tokens),
            text: String::new(),
            detok: IncrementalDecode::default(),
            emitted: 0,
            first_chunk: true,
            output_tokens: 0,
            reasoning_tokens: 0,
            finish_reason: FinishReason::Length,
            cancelled: false,
            graph_time: std::time::Duration::ZERO,
            emit_time: std::time::Duration::ZERO,
            step: 0,
            parked: None,
            peak_batch: 0,
            prompt,
            splits,
            device_params: sampled_fast.then_some(device_params),
            penalties: request_penalties,
            drawn: if sampled_fast { vec![next] } else { Vec::new() },
            force_close: false,
            _nice: nice,
        }))
    }

    /// The host side of the request's next token (`live.next`): cancellation,
    /// end of turn, stops, logprobs, text deltas, the reasoning loop guard and
    /// budget. Returns the token to decode, or [`Next::Stop`] once the request
    /// is over.
    fn accept(
        &mut self,
        live: &mut Live,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<Next, BackendError> {
        let mut emit_time = std::time::Duration::ZERO;
        let next = self.accept_timed(live, &mut |delta: Delta| -> bool {
            let t0 = Instant::now();
            let kept = emit(delta);
            emit_time += t0.elapsed();
            kept
        });
        live.emit_time += emit_time;
        next
    }

    fn accept_timed(
        &mut self,
        live: &mut Live,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<Next, BackendError> {
        let step = live.step;
        if live.req.cancel.is_cancelled() {
            live.cancelled = true;
            return Ok(Next::Stop);
        }
        let token = live.next;
        if self.eos.contains(&token) {
            live.finish_reason = FinishReason::Stop;
            return Ok(Next::Stop);
        }
        if let Some(s) = live.pending.take()
            && live.top_logprobs.is_some()
            && !emit(Delta::Logprobs(vec![self.token_logprob(&s)]))
        {
            live.cancelled = true;
            return Ok(Next::Stop);
        }
        live.generated.push(token);
        live.output_tokens += 1;
        let mut looping = false;
        let mut escalate = None;
        if live.in_reasoning {
            live.reasoning_tokens += 1;
            if Some(token) == self.think_close {
                live.in_reasoning = false;
            } else if let Some(g) = live.guard.as_mut() {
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
        let tokenizer = &self.tokenizer;
        let settled = live
            .detok
            .push(&mut live.text, &live.generated, |ids| tokenizer.decode(ids));

        if let Some(pos) = find_from(
            &live.text,
            settled.saturating_sub(IM_END_MARK.len() - 1),
            IM_END_MARK,
        ) {
            live.text.truncate(pos);
            if live.emitted < live.text.len()
                && !emit_text(
                    emit,
                    &mut live.first_chunk,
                    live.thinking_on,
                    &live.text[live.emitted..],
                )
            {
                live.cancelled = true;
                return Ok(Next::Stop);
            }
            live.emitted = live.text.len();
            live.finish_reason = FinishReason::Stop;
            return Ok(Next::Stop);
        }
        if let Some(pos) = earliest_stop(&live.text, live.emitted, &live.req.stop) {
            if pos > live.emitted
                && !emit_text(
                    emit,
                    &mut live.first_chunk,
                    live.thinking_on,
                    &live.text[live.emitted..pos],
                )
            {
                live.cancelled = true;
                return Ok(Next::Stop);
            }
            // The output is truncated at the match, so the adapter cannot name
            // the stop from the text; leave it where the request can read it.
            let matched = live
                .req
                .stop
                .iter()
                .filter(|stop| live.text[pos..].starts_with(stop.as_str()))
                .max_by_key(|stop| stop.len())
                .cloned();
            if let Some(stop) = matched {
                *live.req.stop_matched.lock().expect("stop slot") = Some(stop);
            }
            live.text.truncate(pos);
            live.emitted = pos;
            live.finish_reason = FinishReason::StopSequence;
            return Ok(Next::Stop);
        }
        let safe = safe_prefix(&live.text, live.emitted, live.stop_hold, self.byte_fallback);
        if safe > live.emitted {
            if !emit_text(
                emit,
                &mut live.first_chunk,
                live.thinking_on,
                &live.text[live.emitted..safe],
            ) {
                live.cancelled = true;
                return Ok(Next::Stop);
            }
            live.emitted = safe;
        }

        if step + 1 == live.req.max_tokens {
            live.finish_reason = FinishReason::Length;
            return Ok(Next::Stop);
        }
        if let (Some(e), Some(g)) = (escalate, &live.guard) {
            let presence = live.request_penalties.0.max(e.presence_penalty);
            let frequency = live.request_penalties.1.max(e.frequency_penalty);
            let applied = if live.sampled_fast {
                match live.parked {
                    Some(id) => self.graph.set_parked_penalties(id, presence, frequency),
                    None => self.graph.set_sampling_penalties(presence, frequency),
                }
                .is_ok()
            } else if !live.fast() && live.sampler.config().temperature > 0.0 {
                live.sampler.set_penalties(presence, frequency);
                true
            } else {
                false
            };
            if applied {
                crate::crash::log(format_args!(
                    "{} tachyon: reasoning loop id={} after {} tokens (seen {:.0}% of the last {}), escalating to presence_penalty={presence} frequency_penalty={frequency}",
                    local_timestamp(),
                    live.req.request_id,
                    live.reasoning_tokens,
                    g.fraction() * 100.0,
                    g.window()
                ));
                self.counters.loop_escalated += 1;
                live.loop_escalated_at = Some(live.reasoning_tokens);
                live.penalties = (presence, frequency);
            } else {
                looping = true;
            }
        }
        if looping && let Some(g) = &live.guard {
            crate::crash::log(format_args!(
                "{} tachyon: reasoning loop id={} after {} tokens (seen {:.0}% of the last {}), closing reasoning",
                local_timestamp(),
                live.req.request_id,
                live.reasoning_tokens,
                g.fraction() * 100.0,
                g.window()
            ));
            self.counters.loop_closed += 1;
            live.loop_closed_at = Some(live.reasoning_tokens);
        }
        let force_close = live.in_reasoning
            && (looping || live.budget.is_some_and(|b| live.reasoning_tokens >= b));
        live.step += 1;
        Ok(Next::Feed {
            token,
            force_close,
            more: step + 2 != live.req.max_tokens,
        })
    }

    /// Counters, the trace and the per-request log line, then the text still
    /// held back and [`Delta::Done`].
    fn finish(
        &mut self,
        mut live: Live,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        if let Some(s) = &live.search {
            live.sampling_desc.push_str(&format!(
                " trajectory_width={} forks={} previews={}",
                s.width, s.forks, s.previews
            ));
        }
        let Live {
            req,
            started,
            input_tokens,
            thinking_on,
            top_logprobs,
            greedy_fast,
            sampled_fast,
            sampling_desc,
            loop_closed_at,
            loop_escalated_at,
            ttft,
            cached,
            report,
            text,
            emitted,
            mut first_chunk,
            output_tokens,
            reasoning_tokens,
            finish_reason,
            cancelled,
            graph_time,
            emit_time,
            parked,
            peak_batch,
            ..
        } = live;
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
        let batch = match parked {
            Some(_) => format!(" batch_peak={peak_batch}"),
            None => String::new(),
        };
        let split = format!(
            "id={} use={:?} decode_graph_ms_tok={:.1} decode_host_ms_tok={:.1} emit_ms={:.0}{batch}",
            req.request_id,
            req.prefix_use,
            decode_ms_per_tok - host_ms_per_tok,
            host_ms_per_tok,
            emit_time.as_secs_f64() * 1e3
        );
        let (hit_kind, miss, lost_tokens) = prefix_fields(
            report.as_ref(),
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
            finish: finish_name,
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
                "gpu_timeout_retries": self.counters.gpu_timeout_retries,
                "gpu_timeouts": self.counters.gpu_timeouts,
                "preemptions": self.counters.preemptions,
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

    fn context_len(&self) -> Option<usize> {
        self.context
    }

    fn run_alone(
        &mut self,
        request: EngineRequest,
        slot: &mut Option<Sink>,
    ) -> Result<(), BackendError> {
        let mut sink = slot.take().expect("run_alone needs the request's sink");
        let ran = self.generate_alone(request, &mut |delta| sink.emit(delta), true);
        match ran {
            Ok(Some(live)) => {
                let report = self.graph.memory_budget();
                let reserved =
                    report.request_bytes(live.input_tokens as usize, live.req.max_tokens);
                self.held_reserved += reserved;
                self.held.push(Held {
                    live,
                    sink,
                    reserved,
                });
                Ok(())
            }
            Ok(None) => {
                *slot = Some(sink);
                Ok(())
            }
            Err(err) => {
                *slot = Some(sink);
                Err(err)
            }
        }
    }

    fn watch_queue(&mut self, pending: Arc<AtomicUsize>) {
        self.queued = Some(pending);
    }

    fn watch_gpu_timeouts(&mut self, watch: Arc<GpuTimeoutWatch>) {
        self.timeout_watch = Some(watch);
    }

    fn admit(&mut self, request: EngineRequest, sink: Sink) -> Admission {
        let Some(cfg) = self.batch else {
            return Admission::Alone(request, sink);
        };
        if !self.batchable(&request) {
            return Admission::Alone(request, sink);
        }
        // A drafting graph serves a lone request alone, with its rounds; the
        // request joins a batch only beside held requests or others queued
        // (`queued` still counts this one).
        if self.graph.drafts() && self.held.is_empty() && self.queued() <= 1 {
            return Admission::Alone(request, sink);
        }
        // Older preempted requests get the first claim on memory that freed.
        self.resume_preempted();
        if !self.preempted.is_empty() || self.resuming.is_some() || self.held.len() >= cfg.max {
            return Admission::Wait(request, sink);
        }
        let mut sink = sink;
        let prepared = match self.waiting.take() {
            Some((id, p)) if id == request.request_id => p,
            _ => match self.prepare(&request) {
                Ok(p) => p,
                Err(err) => {
                    sink.fail(err);
                    return Admission::Taken;
                }
            },
        };
        let mut report = match self.memory_report_for(prepared.prompt.len(), request.max_tokens) {
            Ok(report) => report,
            Err(err) => {
                sink.fail(err);
                self.resume_preempted();
                return Admission::Taken;
            }
        };
        let need = memory_need(&report, prepared.prompt.len(), request.max_tokens);
        let held_tokens: usize = self
            .held
            .iter()
            .map(|h| (h.live.input_tokens + h.live.output_tokens) as usize)
            .sum();
        let over_tokens = !self.held.is_empty() && held_tokens + prepared.prompt.len() > cfg.tokens;
        let over_limit = |report: &MemoryBudget, held_reserved: usize| {
            report.limit.is_some_and(|limit| {
                report
                    .committed
                    .saturating_add(held_reserved)
                    .saturating_add(need)
                    > limit
            })
        };
        let mut over_memory = over_limit(&report, self.held_reserved);
        if over_memory && self.graph.evict_snapshots_above_plan() {
            report = self.graph.memory_budget();
            over_memory = over_limit(&report, self.held_reserved);
        }
        if over_tokens || over_memory {
            self.waiting = Some((request.request_id.clone(), prepared));
            return Admission::Wait(request, sink);
        }
        self.held_reserved += need;
        self.suspendable_prefill = true;
        let begun = self.begin(request, &mut |delta| sink.emit(delta), Some(prepared));
        self.suspendable_prefill = false;
        let live = match begun {
            Ok(Some(live)) => live,
            Ok(None) => {
                self.graph.release_live();
                self.held_reserved = self.held_reserved.saturating_sub(need);
                if let Some((req, prepared)) = self.suspended_prepare.take() {
                    self.waiting = Some((req.request_id.clone(), prepared));
                    self.resume_preempted();
                    return Admission::Wait(req, sink);
                }
                self.resume_preempted();
                return Admission::Taken;
            }
            Err(err) => {
                self.graph.release_live();
                self.held_reserved = self.held_reserved.saturating_sub(need);
                sink.fail(err);
                self.resume_preempted();
                return Admission::Taken;
            }
        };
        let mut live = live;
        match self.graph.park() {
            Ok(id) => live.parked = Some(id),
            Err(err) => {
                self.graph.release_live();
                self.held_reserved = self.held_reserved.saturating_sub(need);
                sink.fail(map_core(err));
                self.resume_preempted();
                return Admission::Taken;
            }
        }
        self.held.push(Held {
            live,
            sink,
            reserved: need,
        });
        Admission::Taken
    }

    fn step(&mut self) {
        let held = std::mem::take(&mut self.held);
        // A cancelled request frees its KV before this step's memory check
        // and decode, so another request can use it within the same step.
        let mut live_held = Vec::with_capacity(held.len());
        for mut h in held {
            if h.live.req.cancel.is_cancelled() {
                h.live.cancelled = true;
                self.retire(h);
            } else {
                live_held.push(h);
            }
        }
        // Memory pressure: drop snapshots above the plan's share first, then
        // suspend a newer prefill or preempt the newest held requests until
        // the reservations fit the limit again.
        let mut evicted = false;
        loop {
            let report = self.graph.memory_budget();
            let Some(limit) = report.limit else {
                break;
            };
            if report.committed.saturating_add(self.held_reserved) <= limit {
                break;
            }
            if !evicted {
                evicted = true;
                if self.graph.evict_snapshots_above_plan() {
                    continue;
                }
            }
            if self.prefill_active && self.suspendable_prefill {
                // The incoming request is newer than every held one: suspend
                // it and let admission release its reservation before any
                // older request is preempted.
                self.suspend_prefill = true;
                self.held = live_held;
                return;
            }
            if let Some(r) = self.resuming.take() {
                // A resuming request is newer than every held one (admission
                // waits while one is preempted): drop it back to preempted
                // before preempting an older held request.
                self.graph.drop_in_progress();
                self.graph.restore_prefill_chunk();
                self.note_prefill_timeouts(r.timeouts);
                self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                self.preempted.push_front(r.held);
                continue;
            }
            if let Some(mut h) = live_held.pop() {
                if let Some(id) = h.live.parked.take() {
                    self.graph.release(id);
                }
                self.held_reserved = self.held_reserved.saturating_sub(h.reserved);
                self.counters.preemptions += 1;
                self.preempted.push_front(h);
                continue;
            }
            break;
        }
        let mut stepping = Vec::with_capacity(live_held.len());
        let mut feeds = Vec::with_capacity(live_held.len());
        let mut closes = Vec::with_capacity(live_held.len());
        for mut h in live_held {
            let reserved = h.reserved;
            let Held { live, sink, .. } = &mut h;
            match self.accept(live, &mut |delta| sink.emit(delta)) {
                Ok(Next::Feed {
                    token,
                    force_close,
                    more,
                }) => {
                    let id = live.parked.expect("a held request is parked");
                    let feed = Feed {
                        id,
                        token,
                        more: more && !force_close,
                    };
                    // A request that cannot take the step fails alone, as it
                    // would served alone, instead of failing the batch.
                    if let Err(err) = self.graph.check_parked(&feed) {
                        self.held_reserved = self.held_reserved.saturating_sub(reserved);
                        self.graph.release(id);
                        sink.fail(map_core(err));
                        continue;
                    }
                    feeds.push(feed);
                    closes.push(force_close);
                    stepping.push(h);
                }
                Ok(Next::Stop) => self.retire(h),
                Err(err) => {
                    self.held_reserved = self.held_reserved.saturating_sub(reserved);
                    if let Some(id) = live.parked {
                        self.graph.release(id);
                    }
                    sink.fail(err);
                }
            }
        }
        if !stepping.is_empty() {
            let t0 = Instant::now();
            match self.graph.decode_parked(&feeds) {
                Ok(tokens) => {
                    let dt = t0.elapsed();
                    let rows = stepping.len();
                    for ((h, n), force_close) in stepping.iter_mut().zip(tokens).zip(closes) {
                        if h.live.sampled_fast {
                            h.live.drawn.push(n);
                        }
                        h.live.next = self.close_or(force_close, n);
                        h.live.force_close = force_close;
                        h.live.graph_time += dt;
                        h.live.peak_batch = h.live.peak_batch.max(rows);
                    }
                    self.held = stepping;
                    self.nice_step(dt);
                }
                Err(err) => {
                    let err = map_core(err);
                    crate::crash::log(format_args!(
                        "{} tachyon: batched step of {} requests failed: {err:?}",
                        local_timestamp(),
                        stepping.len()
                    ));
                    for mut h in stepping {
                        self.held_reserved = self.held_reserved.saturating_sub(h.reserved);
                        if let Some(id) = h.live.parked {
                            self.graph.release(id);
                        }
                        h.sink.fail(err.clone());
                    }
                }
            }
        }
        self.advance_resume();
        self.resume_preempted();
    }

    fn held(&self) -> usize {
        self.held.len() + self.preempted.len() + usize::from(self.resuming.is_some())
    }

    fn abandon(&mut self, err: &BackendError) {
        for mut h in std::mem::take(&mut self.held) {
            h.sink.fail(err.clone());
        }
        for mut h in self.preempted.drain(..) {
            h.sink.fail(err.clone());
        }
        if let Some(mut r) = self.resuming.take() {
            self.graph.cancel_resume();
            r.held.sink.fail(err.clone());
        }
        self.held_reserved = 0;
        self.waiting = None;
        self.suspended_prepare = None;
        self.suspend_prefill = false;
        self.suspendable_prefill = false;
    }

    fn control_between_steps(
        &mut self,
        request: &ControlRequest,
    ) -> Option<Result<Value, BackendError>> {
        match request.op.as_str() {
            "runtime_stats"
            | "traces"
            | "tokenize"
            | "get_sampling_defaults"
            | "list_interventions" => Some(
                self.handle(&request.op, &request.args)
                    .map_err(BackendError::Internal),
            ),
            // The idle tick: an export would stall the batch.
            "persist_prefix"
                if !request
                    .args
                    .get("now")
                    .and_then(Value::as_bool)
                    .unwrap_or(false) =>
            {
                Some(Ok(json!({"status": "waiting"})))
            }
            _ => None,
        }
    }
}

impl<G: DecodeGraph + Introspect + 'static> GraphEngine<G> {
    /// The graph's memory report after evicting snapshots above the plan's
    /// share when the request would not fit the limit alone. Fails closed with
    /// the updated numbers when it still cannot fit.
    fn memory_report_for(
        &mut self,
        prompt_len: usize,
        max_tokens: usize,
    ) -> Result<MemoryBudget, BackendError> {
        let mut report = self.graph.memory_budget();
        let need = memory_need(&report, prompt_len, max_tokens);
        if let Some(limit) = report.limit {
            let mut available = limit.saturating_sub(report.committed);
            if need > available && self.graph.evict_snapshots_above_plan() {
                report = self.graph.memory_budget();
                available = limit.saturating_sub(report.committed);
            }
            if need > available {
                return Err(memory_limit_error(need, available, prompt_len, max_tokens));
            }
        }
        Ok(report)
    }

    /// Whether `req` can decode in a batch: the graph batches, the request
    /// draws its tokens on the device (greedy or device-sampled), reads no
    /// logprobs, follows no response format and runs without the
    /// abliteration sidecar (the rows kernels have no ablation projection).
    fn batchable(&self, req: &GenerateRequest) -> bool {
        if req.logprobs.is_some()
            || req.response_format.is_some()
            || req.sampling.trajectory_width.is_some()
        {
            return false;
        }
        if self.graph.interventions_active() || !self.graph.batch_supported() {
            return false;
        }
        if self.graph.ablation_available()
            && (req.model.ends_with(ABLITERATED_SUFFIX) || self.ablation_default)
        {
            return false;
        }
        let cfg = SamplerConfig::resolve(&req.sampling, self.defaults_for(req.thinking));
        cfg.is_plain_greedy()
            || (self.device_sampling
                && cfg.is_plain_sampled()
                && self.graph.device_sampling_supported())
    }

    /// A held request is over: free its cache first, then finish its stream.
    fn retire(&mut self, h: Held) {
        let Held {
            live,
            mut sink,
            reserved,
        } = h;
        self.held_reserved = self.held_reserved.saturating_sub(reserved);
        if let Some(id) = live.parked {
            self.graph.release(id);
        }
        if let Err(err) = self.finish(live, &mut |delta| sink.emit(delta)) {
            sink.fail(err);
        }
    }

    /// Finish a preempted request that is over (cancelled or failed). Its
    /// reservation was already released when it was preempted.
    fn finish_preempted(&mut self, h: Held) {
        let Held { live, mut sink, .. } = h;
        if let Err(err) = self.finish(live, &mut |delta| sink.emit(delta)) {
            sink.fail(err);
        }
    }

    /// Sampling parameters for replay with the penalties currently in force.
    fn resumed_params(live: &Live) -> Option<SampleParams> {
        live.device_params.map(|mut p| {
            p.presence_penalty = live.penalties.0;
            p.frequency_penalty = live.penalties.1;
            p
        })
    }

    fn note_prefill_timeouts(&mut self, counts: tachyon_engine::worker::PrefillTimeoutCounts) {
        self.counters.gpu_timeouts += counts.timeouts;
        self.counters.gpu_timeout_retries += counts.retries;
        if let Some(watch) = &self.timeout_watch {
            watch.timeouts.fetch_add(counts.timeouts, Ordering::SeqCst);
            watch.retries.fetch_add(counts.retries, Ordering::SeqCst);
        }
    }

    /// Start a resumable replay attempt, retrying command-buffer timeouts
    /// with a smaller chunk. `Ok(false)` means the graph has no resumable
    /// replay and the caller should use the synchronous fallback.
    fn start_resume_attempt(
        &mut self,
        h: &mut Held,
        counts: &mut tachyon_engine::worker::PrefillTimeoutCounts,
    ) -> Result<bool, BackendError> {
        loop {
            self.graph.set_cancel(Some(h.live.req.cancel.flag()));
            self.graph
                .set_prefill_splits(h.live.prompt.len(), h.live.splits.clone());
            self.graph.set_prefix_use(PrefixUse::ReadOnly);
            let params = Self::resumed_params(&h.live);
            let started = self.graph.start_resume(
                &h.live.prompt,
                &h.live.generated,
                params.as_ref(),
                &h.live.drawn,
            );
            self.graph.set_cancel(None);
            match started {
                Ok(supported) => return Ok(supported),
                Err(e) if e.is_command_buffer_timeout() => {
                    if tachyon_engine::worker::retry_prefill_after_timeout(&mut self.graph, counts)
                    {
                        continue;
                    }
                    self.graph.restore_prefill_chunk();
                    self.graph.release_live();
                    return Err(map_core(e));
                }
                Err(e) => {
                    self.graph.restore_prefill_chunk();
                    self.graph.release_live();
                    return Err(map_core(e));
                }
            }
        }
    }

    /// Rebuild a preempted request's graph state synchronously (fallback for
    /// graphs without resumable replay), without changing its tokens.
    fn replay_live(
        &mut self,
        live: &mut Live,
        params: Option<&SampleParams>,
    ) -> Result<(), tachyon_core::Error> {
        self.graph.set_cancel(Some(live.req.cancel.flag()));
        self.graph
            .set_prefill_splits(live.prompt.len(), live.splits.clone());
        self.graph.set_prefix_use(PrefixUse::ReadOnly);
        let result = self
            .graph
            .resume_prefill(&live.prompt, &live.generated, params);
        self.graph.set_cancel(None);
        let next = result?;
        live.next = self.close_or(live.force_close, next);
        Ok(())
    }

    /// Advance the replay of a preempted request by one prompt chunk or one
    /// generated token, interleaving it with held requests' decode steps.
    fn advance_resume(&mut self) {
        let Some(mut r) = self.resuming.take() else {
            return;
        };
        if r.held.live.req.cancel.is_cancelled() {
            self.graph.cancel_resume();
            self.graph.restore_prefill_chunk();
            self.note_prefill_timeouts(r.timeouts);
            self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
            r.held.live.cancelled = true;
            self.finish_preempted(r.held);
            return;
        }
        let budget = self.graph.prefill_chunk().max(1);
        self.graph.set_cancel(Some(r.held.live.req.cancel.flag()));
        let outcome = self.graph.step_resume(budget);
        self.graph.set_cancel(None);
        match outcome {
            Ok(tachyon_engine::worker::ResumeStep::Pending) => {
                self.resuming = Some(r);
            }
            Ok(tachyon_engine::worker::ResumeStep::Done) => {
                self.graph.restore_prefill_chunk();
                self.note_prefill_timeouts(r.timeouts);
                match self.graph.park() {
                    Ok(id) => {
                        r.held.live.parked = Some(id);
                        self.held.push(r.held);
                    }
                    Err(err) => {
                        self.graph.release_live();
                        self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                        r.held.sink.fail(map_core(err));
                    }
                }
            }
            Err(e) if e.is_command_buffer_timeout() => {
                let retry = tachyon_engine::worker::retry_prefill_after_timeout(
                    &mut self.graph,
                    &mut r.timeouts,
                );
                if retry {
                    match self.start_resume_attempt(&mut r.held, &mut r.timeouts) {
                        Ok(true) => self.resuming = Some(r),
                        Ok(false) => {
                            self.graph.restore_prefill_chunk();
                            self.note_prefill_timeouts(r.timeouts);
                            self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                            r.held.sink.fail(BackendError::Internal(
                                "resume replay is not supported by this graph".into(),
                            ));
                        }
                        Err(err) => {
                            self.graph.restore_prefill_chunk();
                            self.note_prefill_timeouts(r.timeouts);
                            self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                            r.held.sink.fail(err);
                        }
                    }
                } else {
                    self.graph.restore_prefill_chunk();
                    self.note_prefill_timeouts(r.timeouts);
                    self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                    r.held.sink.fail(map_core(e));
                }
            }
            Err(tachyon_core::Error::Cancelled) => {
                self.graph.cancel_resume();
                self.graph.restore_prefill_chunk();
                self.note_prefill_timeouts(r.timeouts);
                self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                r.held.live.cancelled = true;
                self.finish_preempted(r.held);
            }
            Err(err) => {
                self.graph.cancel_resume();
                self.graph.restore_prefill_chunk();
                self.note_prefill_timeouts(r.timeouts);
                self.held_reserved = self.held_reserved.saturating_sub(r.held.reserved);
                r.held.sink.fail(map_core(err));
            }
        }
    }

    /// Start resuming preempted requests when memory, batch room and token
    /// budget allow, oldest first. A request that cannot fit even alone under
    /// the current committed memory fails closed with the memory error.
    fn resume_preempted(&mut self) {
        if self.prefill_active || self.resuming.is_some() {
            return;
        }
        let Some(cfg) = self.batch else {
            return;
        };
        let mut shed = false;
        let mut evicted = false;
        while let Some(h) = self.preempted.front() {
            let cancel = h.live.req.cancel.is_cancelled();
            let need = h.reserved;
            let prompt_len = h.live.input_tokens as usize;
            let max_tokens = h.live.req.max_tokens;
            let current = h.live.input_tokens as usize + h.live.output_tokens as usize;
            if cancel {
                let mut h = self.preempted.pop_front().expect("front");
                h.live.cancelled = true;
                self.finish_preempted(h);
                continue;
            }
            let report = self.graph.memory_budget();
            if let Some(limit) = report.limit {
                let available = limit.saturating_sub(report.committed);
                if need > available {
                    if !evicted {
                        evicted = true;
                        if self.graph.evict_snapshots_above_plan() {
                            continue;
                        }
                    }
                    if !shed {
                        self.graph.shed_memory(true);
                        shed = true;
                        continue;
                    }
                    let mut h = self.preempted.pop_front().expect("front");
                    h.sink
                        .fail(memory_limit_error(need, available, prompt_len, max_tokens));
                    continue;
                }
                if report
                    .committed
                    .saturating_add(self.held_reserved)
                    .saturating_add(need)
                    > limit
                {
                    break;
                }
            }
            if self.held.len() >= cfg.max {
                break;
            }
            let held_tokens: usize = self
                .held
                .iter()
                .map(|h| (h.live.input_tokens + h.live.output_tokens) as usize)
                .sum();
            if !self.held.is_empty() && held_tokens + current > cfg.tokens {
                break;
            }
            let mut h = self.preempted.pop_front().expect("front");
            let mut counts = tachyon_engine::worker::PrefillTimeoutCounts::default();
            match self.start_resume_attempt(&mut h, &mut counts) {
                Ok(true) => {
                    self.held_reserved += h.reserved;
                    self.resuming = Some(Resuming {
                        held: h,
                        timeouts: counts,
                    });
                    return;
                }
                Ok(false) => {
                    self.graph.restore_prefill_chunk();
                    self.note_prefill_timeouts(counts);
                    let params = Self::resumed_params(&h.live);
                    self.prefill_active = true;
                    let replayed = self.replay_live(&mut h.live, params.as_ref());
                    self.prefill_active = false;
                    match replayed {
                        Ok(()) => match self.graph.park() {
                            Ok(id) => {
                                h.live.parked = Some(id);
                                self.held_reserved += h.reserved;
                                self.held.push(h);
                            }
                            Err(err) => {
                                self.graph.release_live();
                                h.sink.fail(map_core(err));
                            }
                        },
                        Err(tachyon_core::Error::Cancelled) => {
                            h.live.cancelled = true;
                            self.finish_preempted(h);
                            self.graph.release_live();
                        }
                        Err(err) => {
                            self.graph.release_live();
                            h.sink.fail(map_core(err));
                        }
                    }
                }
                Err(err) => {
                    self.note_prefill_timeouts(counts);
                    if h.live.req.cancel.is_cancelled() {
                        h.live.cancelled = true;
                        self.finish_preempted(h);
                    } else {
                        h.sink.fail(err);
                    }
                }
            }
        }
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

/// The prefix-cache fields of a [`Trace`] and the per-request log line:
/// `tachyon: prefix prompt=.. cached=.. hit_kind=.. miss=.. ..` (see
/// `PrefixReport::log_line`, then `extra`), prefixed with [`local_timestamp`].
/// One line per request, cancelled ones too. `report` is the graph's report
/// right after this request's prefill.
fn prefix_fields(
    report: Option<&PrefixReport>,
    input_tokens: u32,
    ttft_ms: f64,
    decode_ms_per_tok: f64,
    output_tokens: u32,
    finish: &str,
    extra: &str,
) -> (&'static str, &'static str, u32) {
    let Some(report) = report else {
        return ("none", "disabled", 0);
    };
    if report.prompt_tokens as u32 != input_tokens {
        // The prefill ended before it judged the store: a stale report.
        return ("none", "other", 0);
    }
    let line = report.log_line(ttft_ms, decode_ms_per_tok, output_tokens, finish);
    crate::crash::log(format_args!("{} {line} {extra}", local_timestamp()));
    (
        report.hit_kind.as_str(),
        report.verdict.reason.as_str(),
        report.verdict.lost as u32,
    )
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

/// A tool message names its function for templates that print it (Muse
/// Glimmer's): the one its `tool_call_id` was issued for.
fn name_tool_results(source: &[Message], messages: &mut [TemplateMessage]) {
    for (m, out) in source.iter().zip(messages.iter_mut()) {
        let Some(id) = m.tool_call_id.as_deref().filter(|_| m.role == Role::Tool) else {
            continue;
        };
        out.name = source
            .iter()
            .flat_map(|earlier| &earlier.tool_calls)
            .find(|call| call.id == id)
            .map(|call| call.name.clone());
    }
}

fn template_effort(effort: ReasoningEffort, family: TemplateFamily) -> TemplateEffort {
    match effort {
        ReasoningEffort::None => TemplateEffort::Off,
        ReasoningEffort::Minimal | ReasoningEffort::Low => TemplateEffort::Low,
        ReasoningEffort::Medium if family == TemplateFamily::Glimmer => TemplateEffort::Medium,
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
            template.reasoning_effort = thinking.effort.map(|e| template_effort(e, family));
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
mod batch_tests;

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
        /// Prefill attempts left that fail with a command-buffer timeout.
        timeouts_left: usize,
        chunk: usize,
        chunk_configured: usize,
        discarded: usize,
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
            if self.timeouts_left > 0 {
                self.timeouts_left -= 1;
                return Err(tachyon_core::Error::CommandBufferTimeout(
                    "kIOGPUCommandBufferCallbackErrorTimeout".into(),
                ));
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

        fn shrink_prefill_chunk(&mut self) -> bool {
            if self.chunk > 1 {
                self.chunk = self.chunk.div_ceil(2);
                true
            } else {
                false
            }
        }

        fn discard_prefill_state(&mut self) {
            self.discarded += 1;
        }

        fn prefill_chunk(&self) -> usize {
            self.chunk
        }

        fn restore_prefill_chunk(&mut self) {
            self.chunk = self.chunk_configured;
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
        let report = engine.graph.prefix_report();
        let (kind, miss, lost) = prefix_fields(report.as_ref(), 99, 1.0, 0.0, 0, "stop", "");
        assert_eq!((kind, miss, lost), ("none", "other", 0));
    }

    #[test]
    fn a_prefill_timeout_is_retried_with_a_smaller_chunk() {
        let Some(mut engine) = spy_engine(Spy {
            chunk: 4,
            chunk_configured: 4,
            timeouts_left: 1,
            ..Default::default()
        }) else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        let watch = Arc::new(GpuTimeoutWatch::default());
        engine.watch_gpu_timeouts(Arc::clone(&watch));
        run(&mut engine, Sampling::default(), CancelToken::default());
        assert_eq!(engine.counters.gpu_timeouts, 1);
        assert_eq!(engine.counters.gpu_timeout_retries, 1);
        assert_eq!(
            watch.timeouts.load(Ordering::SeqCst),
            1,
            "the /metrics timeouts"
        );
        assert_eq!(
            watch.retries.load(Ordering::SeqCst),
            1,
            "the /metrics retries"
        );
        assert_eq!(engine.graph.chunk, 4, "the configured chunk is restored");
        assert_eq!(engine.graph.discarded, 1);
        assert_eq!(
            engine
                .graph
                .log
                .iter()
                .filter(|entry| **entry == "prefill_token")
                .count(),
            2,
            "the failed attempt and the retry"
        );
        let stats = engine.handle("runtime_stats", &json!({})).unwrap();
        assert_eq!(stats["gpu_timeouts"], 1);
        assert_eq!(stats["gpu_timeout_retries"], 1);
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
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.25),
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
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    type Stream = mpsc::UnboundedReceiver<Result<Delta, BackendError>>;

    /// `(pages swapped out, pages swapped in)` from `vm_stat`.
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    fn swap_pages() -> (u64, u64) {
        let vm = std::process::Command::new("vm_stat")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let get = |key: &str| -> u64 {
            vm.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0)
        };
        (get("Swapouts"), get("Swapins"))
    }

    #[cfg(all(feature = "mlx", target_os = "macos"))]
    #[derive(Debug, PartialEq)]
    struct Seen {
        text: String,
        finish: Option<FinishReason>,
        output_tokens: u32,
        error: bool,
    }

    #[cfg(all(feature = "mlx", target_os = "macos"))]
    fn drain_seen(rx: &mut Stream) -> Seen {
        let mut seen = Seen {
            text: String::new(),
            finish: None,
            output_tokens: 0,
            error: false,
        };
        while let Ok(item) = rx.try_recv() {
            match item {
                Ok(Delta::Text(t)) => seen.text.push_str(&t),
                Ok(Delta::Done {
                    finish_reason,
                    usage,
                }) => {
                    seen.finish = Some(finish_reason);
                    seen.output_tokens = usage.output_tokens;
                }
                Ok(_) => {}
                Err(_) => seen.error = true,
            }
        }
        seen
    }

    #[cfg(all(feature = "mlx", target_os = "macos"))]
    fn greedy_request(prompt: &str, max_tokens: usize, id: &str) -> GenerateRequest {
        GenerateRequest {
            prompt: Some(prompt.into()),
            max_tokens,
            request_id: id.into(),
            sampling: Sampling {
                temperature: Some(0.0),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Opt-in on a budgeted MLX run:
    /// `TACHYON_RUN_QWEN4=1 TACHYON_MEM_BUDGET=... cargo test ... --ignored`.
    /// Sends more requests than fit through GraphEngine admission, forces one
    /// preemption, samples peak footprint and swap-outs, and compares every
    /// request's output with a solo run.
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and TACHYON_MEM_BUDGET=..."]
    fn qwen4_memory_budget_preempts_more_requests_than_fit_without_swap() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none()
            || std::env::var_os("TACHYON_MEM_BUDGET").is_none()
        {
            eprintln!(
                "qwen4 memory budget: set TACHYON_RUN_QWEN4=1 and TACHYON_MEM_BUDGET=... to run"
            );
            return;
        }
        let dir = tachyon_model::default_checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 memory budget: checkpoint absent, skipped");
            return;
        }
        let footprint = || tachyon_model::qwen4::budget::process_footprint().unwrap_or(0);
        let swap_start = swap_pages();
        let mut peak_footprint = footprint();
        let mut max_swapouts = swap_start.0;
        let mut e = GraphEngine::<ModelGraph>::load(&dir, dir.join("tokenizer.json"), None, None)
            .expect("load Qwen4 checkpoint")
            .with_batching(Some(BatchConfig {
                max: 16,
                ..BatchConfig::DEFAULT
            }));
        let report = e.graph.memory_budget();
        let limit = report.limit.expect("TACHYON_MEM_BUDGET sets a limit");
        let prompt = "Write a haiku about autumn rain.";
        let max_tokens = 8usize;
        let prompt_len = e.tokenizer.encode(prompt).len();
        let need = memory_need(&report, prompt_len, max_tokens);
        let copies = report.state_copies.max(1);
        let step = report.kv_step.max(1);
        let capacity = (prompt_len + report.kv_headroom).div_ceil(step) * step;
        let floor = report
            .state_bytes
            .saturating_mul(copies)
            .saturating_add(report.kv_bytes_per_token.saturating_mul(capacity));
        assert!(
            need >= floor && report.kv_headroom > 0 && copies >= 2,
            "charge {} bytes must cover the graph's {} state copies and {} KV capacity (floor {} bytes)",
            need,
            copies,
            capacity,
            floor
        );
        let available = limit.saturating_sub(report.committed);
        assert!(
            available / need.max(1) >= 2,
            "budget {} leaves {} bytes; a request needs {} bytes; raise TACHYON_MEM_BUDGET",
            limit,
            available,
            need
        );
        peak_footprint = peak_footprint.max(footprint());

        // Solo reference for the same prompt.
        let solo = {
            let req = greedy_request(prompt, max_tokens, "solo");
            let (tx, mut rx) = mpsc::unbounded_channel();
            let mut sink = Sink::new(tx, req.cancel.clone());
            e.generate(req, &mut |delta| sink.emit(delta))
                .expect("solo generation");
            drop(sink);
            drain_seen(&mut rx)
        };
        e.graph.clear_prefix();
        DecodeGraph::drop_in_progress(&mut e.graph);
        let report = e.graph.memory_budget();
        let available = limit.saturating_sub(report.committed);
        let fits = (available / need.max(1)).max(2);
        assert!(
            fits < 16,
            "batch max is 16; budget {} fits {} requests; lower TACHYON_MEM_BUDGET",
            limit,
            fits
        );
        let n = fits + 1;
        let mut max_held = 0usize;
        let mut waited_for_memory = false;
        let mut pending: VecDeque<(usize, GenerateRequest, Sink, Stream)> = VecDeque::new();
        let mut streams: Vec<Option<Stream>> = (0..n).map(|_| None).collect();
        for i in 0..n {
            let req = greedy_request(prompt, max_tokens, &format!("r{i}"));
            let (tx, rx) = mpsc::unbounded_channel();
            let sink = Sink::new(tx, req.cancel.clone());
            pending.push_back((i, req, sink, rx));
        }
        // Admit two requests, then inject one step of over-limit reservation
        // to force a preemption (MLX Qwen4 evicts excess snapshots before it
        // would preempt, so normal traffic does not reach this path).
        let mut admitted = 0usize;
        while admitted < 2 {
            let (i, req, sink, rx) = pending.pop_front().expect("two requests");
            match e.admit(req, sink) {
                Admission::Taken => {
                    streams[i] = Some(rx);
                    admitted += 1;
                    max_held = max_held.max(e.held());
                }
                Admission::Wait(req, sink) => {
                    waited_for_memory = true;
                    pending.push_front((i, req, sink, rx));
                    e.step();
                    peak_footprint = peak_footprint.max(footprint());
                    max_swapouts = max_swapouts.max(swap_pages().0);
                }
                Admission::Alone(_, _) => panic!("a greedy request must be batchable"),
            }
        }
        assert_eq!(e.held.len(), 2);
        assert_eq!(e.counters.preemptions, 0);
        let report = e.graph.memory_budget();
        let inflate = limit
            .saturating_sub(report.committed)
            .saturating_sub(e.held_reserved)
            + 1;
        e.held_reserved += inflate;
        e.step();
        e.held_reserved -= inflate;
        assert_eq!(
            e.counters.preemptions, 1,
            "the injected overage preempted exactly the newest request"
        );
        peak_footprint = peak_footprint.max(footprint());
        max_swapouts = max_swapouts.max(swap_pages().0);

        let mut steps = 0usize;
        loop {
            while let Some((i, req, sink, rx)) = pending.pop_front() {
                match e.admit(req, sink) {
                    Admission::Taken => {
                        streams[i] = Some(rx);
                        max_held = max_held.max(e.held());
                        assert!(
                            e.held() <= fits,
                            "held {} above memory fits {}",
                            e.held(),
                            fits
                        );
                    }
                    Admission::Wait(req, sink) => {
                        waited_for_memory = true;
                        pending.push_front((i, req, sink, rx));
                        break;
                    }
                    Admission::Alone(_, _) => panic!("a greedy request must be batchable"),
                }
            }
            max_held = max_held.max(e.held());
            assert!(
                e.held() <= fits,
                "held {} above memory fits {}",
                e.held(),
                fits
            );
            peak_footprint = peak_footprint.max(footprint());
            max_swapouts = max_swapouts.max(swap_pages().0);
            if pending.is_empty() && e.held() == 0 {
                break;
            }
            e.step();
            steps += 1;
            assert!(steps < 100_000, "engine did not finish");
        }
        assert_eq!(
            max_held, fits,
            "held requests must reach the memory fits count"
        );
        assert!(
            waited_for_memory,
            "at least one request must wait for memory, not the batch max"
        );
        assert_eq!(e.counters.preemptions, 1);
        for (i, rx) in streams.iter_mut().enumerate() {
            let seen = drain_seen(rx.as_mut().expect("stream"));
            assert_eq!(seen, solo, "request r{i} differs from solo");
        }
        let swap_end = swap_pages();
        assert_eq!(
            max_swapouts, swap_start.0,
            "the budgeted run swapped out pages: {} -> {}",
            swap_start.0, max_swapouts
        );
        assert_eq!(swap_end.0, swap_start.0);
        assert!(
            peak_footprint <= limit + (256 << 20),
            "peak process footprint {} bytes over budget {} bytes (+256 MiB slack)",
            peak_footprint,
            limit
        );
        eprintln!(
            "qwen4 memory budget: limit={} need={} fits={} requests={} max_held={} waited={} preemptions={} peak_footprint={} swapouts={}->{}",
            limit,
            need,
            fits,
            n,
            max_held,
            waited_for_memory,
            e.counters.preemptions,
            peak_footprint,
            swap_start.0,
            swap_end.0
        );
    }
}
